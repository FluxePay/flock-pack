use crate::bn254::{fq12_mul, fq12_square_in_place, fq2_mul};
use crate::Error;
use ark_bn254::{
    Bn254, Config as Bn254Config, Fq, Fq12, Fq12Config, Fq2, Fq6, Fq6Config, G1Affine, G2Affine,
};
#[cfg(test)]
use ark_ec::pairing::MillerLoopOutput;
use ark_ec::{bn::BnConfig, pairing::Pairing};
use ark_ff::{
    fields::{fp12_2over3over2::Fp12Config, fp6_3over2::Fp6Config},
    Field, One, Zero,
};
use rayon::prelude::*;

/// Minimal NAF (LSB to MSB) of `6u + 2 = 29793968203157093288`:
/// 65 entries with only 21 nonzeros in `[0..64]`.
const ATE_LOOP_COUNT_NAF: [i8; 65] = [
    0, 0, 0, 1, 0, 1, 0, -1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, -1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0,
    -1, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0, 1, 0, -1, 0, 0, 0, -1, 0, -1, 0,
    0, 0, 1, 0, 1, 1,
];

/// Number of line evaluations per BN254 G2 point:
/// 64 doublings + 21 nonzero NAF bits in `ATE_LOOP_COUNT_NAF[0..64]` + 2 Frobenius additions.
const NUM_LINES: usize = 87;

/// Maximum chunk size for batched-affine G2 line prep and multi-Miller loop.
/// Keeps step-major line slices hot in L1/L2 while sharing one `Fq12::square` across the chunk.
const MAX_CHUNK: usize = 48;

#[derive(Clone, Copy, Default)]
struct AffineLine {
    slope: Fq2,
    bias: Fq2,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum PointState {
    Normal = 0,
    Infinity = 1,
    Fallback = 2,
}

#[derive(Clone, Copy)]
struct NormalizedG1 {
    neg_x_over_y: Fq,
    inv_y: Fq,
    state: PointState,
}

impl Default for NormalizedG1 {
    fn default() -> Self {
        Self {
            neg_x_over_y: Fq::zero(),
            inv_y: Fq::zero(),
            state: PointState::Infinity,
        }
    }
}

/// Thread-local scratch space reused across chunks in a parallel Miller-loop pass.
struct ChunkScratch {
    /// Step-major affine lines: `lines[(g2_idx * NUM_LINES + step) * m + idx]`.
    lines: Vec<AffineLine>,
    t_x: Vec<Fq2>,
    t_y: Vec<Fq2>,
    q_x: Vec<Fq2>,
    q_y: Vec<Fq2>,
    g2_denoms: Vec<Fq2>,
    g2_prefix: Vec<Fq2>,
    g2_state: Vec<PointState>,
    g1_norm: Vec<NormalizedG1>,
    g1_denoms: Vec<Fq>,
    g1_prefix: Vec<Fq>,
    active_idx: Vec<usize>,
}

impl ChunkScratch {
    fn new(num_g2: usize, num_g1: usize, cap_m: usize) -> Self {
        let total_g2 = num_g2 * cap_m;
        let total_g1 = num_g1 * cap_m;
        Self {
            lines: vec![AffineLine::default(); num_g2 * NUM_LINES * cap_m],
            t_x: vec![Fq2::zero(); total_g2],
            t_y: vec![Fq2::zero(); total_g2],
            q_x: vec![Fq2::zero(); total_g2],
            q_y: vec![Fq2::zero(); total_g2],
            g2_denoms: vec![Fq2::one(); total_g2],
            g2_prefix: vec![Fq2::one(); total_g2],
            g2_state: vec![PointState::Infinity; total_g2],
            g1_norm: vec![NormalizedG1::default(); total_g1],
            g1_denoms: vec![Fq::one(); total_g1],
            g1_prefix: vec![Fq::one(); total_g1],
            active_idx: Vec::with_capacity(cap_m),
        }
    }
}

/// Montgomery batch inversion for a slice of guaranteed-nonzero `Fq` elements.
#[inline]
fn batch_invert_fq(vals: &mut [Fq], prefix: &mut [Fq]) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    prefix[0] = vals[0];
    for i in 1..n {
        prefix[i] = prefix[i - 1] * vals[i];
    }
    let mut inv_acc = prefix[n - 1]
        .inverse()
        .expect("nonzero batch inversion input");
    for i in (1..n).rev() {
        let v = vals[i];
        vals[i] = prefix[i - 1] * inv_acc;
        inv_acc *= v;
    }
    vals[0] = inv_acc;
}

/// Montgomery batch inversion for guaranteed-nonzero `Fq2` elements using `fq2_mul`.
#[inline]
fn batch_invert_fq2(vals: &mut [Fq2], prefix: &mut [Fq2]) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    prefix[0] = vals[0];
    for i in 1..n {
        prefix[i] = fq2_mul(prefix[i - 1], vals[i]);
    }
    let mut inv_acc = prefix[n - 1]
        .inverse()
        .expect("nonzero batch inversion input");
    for i in (1..n).rev() {
        let v = vals[i];
        vals[i] = fq2_mul(prefix[i - 1], inv_acc);
        inv_acc = fq2_mul(inv_acc, v);
    }
    vals[0] = inv_acc;
}

#[inline(always)]
fn mul_by_char(x: Fq2, y: Fq2) -> (Fq2, Fq2) {
    let mut sx = x;
    sx.frobenius_map_in_place(1);
    sx = fq2_mul(sx, Bn254Config::TWIST_MUL_BY_Q_X);
    let mut sy = y;
    sy.frobenius_map_in_place(1);
    sy = fq2_mul(sy, Bn254Config::TWIST_MUL_BY_Q_Y);
    (sx, sy)
}

/// Multiply an `Fq6` element by sparse `c0 + c1*v`, given precomputed `c01 = c0 + c1`,
/// using 5 Karatsuba `fq2_mul` calls (15 BMI2+ADX `Fq` muls).
#[inline(always)]
fn fp6_mul_by_01(x: &Fq6, c0: &Fq2, c1: &Fq2, c01: &Fq2) -> Fq6 {
    let a_a = fq2_mul(x.c0, *c0);
    let b_b = fq2_mul(x.c1, *c1);

    let mut t1 = fq2_mul(*c1, x.c1 + x.c2) - b_b;
    Fq6Config::mul_fp2_by_nonresidue_in_place(&mut t1);
    t1 += a_a;

    let t3 = fq2_mul(*c0, x.c0 + x.c2) - a_a + b_b;
    let t2 = fq2_mul(*c01, x.c0 + x.c1) - a_a - b_b;

    Fq6::new(t1, t2, t3)
}

/// Multiply `f` by the normalized sparse line `1 + (c3 + c4*v)*w` in 10 `Fq2` muls.
#[inline(always)]
fn mul_by_034_unit(f: &mut Fq12, c3: &Fq2, c4: &Fq2) {
    let c34 = *c3 + c4;
    let t0 = fp6_mul_by_01(&f.c0, c3, c4, &c34);
    let mut t1 = fp6_mul_by_01(&f.c1, c3, c4, &c34);
    f.c1 += &t0;
    Fq12Config::mul_fp6_by_nonresidue_in_place(&mut t1);
    f.c0 += &t1;
}

#[inline(always)]
fn eval_line_unit(f: &mut Fq12, line: &AffineLine, p: &NormalizedG1) {
    let mut c3 = line.slope;
    c3.mul_assign_by_fp(&p.neg_x_over_y);
    let mut c4 = line.bias;
    c4.mul_assign_by_fp(&p.inv_y);
    mul_by_034_unit(f, &c3, &c4);
}

/// Choose chunk size adaptively so small GIPA rounds still saturate worker threads.
fn choose_chunk_size(len: usize) -> usize {
    if len <= 16 {
        return len.max(1);
    }
    let threads = rayon::current_num_threads().max(1);
    if len <= 256 {
        len.div_ceil(threads).clamp(8, 32)
    } else {
        len.div_ceil(threads * 2).clamp(16, MAX_CHUNK)
    }
}

/// Pre-normalize all unique G1 slices in `range` using a single `Fq` batch inversion.
/// Returns `true` if every point in every slice is `Normal` (no infinity or `y == 0`).
fn prepare_g1_chunk(
    unique_g1: &[&[G1Affine]],
    range: std::ops::Range<usize>,
    scratch: &mut ChunkScratch,
) -> bool {
    let m = range.len();
    let total = unique_g1.len() * m;
    let mut all_normal = true;
    for (u_idx, slice) in unique_g1.iter().enumerate() {
        let base = u_idx * m;
        for (i, p) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            if p.infinity {
                scratch.g1_norm[slot].state = PointState::Infinity;
                scratch.g1_denoms[slot] = Fq::one();
                all_normal = false;
            } else if p.y.is_zero() {
                scratch.g1_norm[slot].state = PointState::Fallback;
                scratch.g1_denoms[slot] = Fq::one();
                all_normal = false;
            } else {
                scratch.g1_norm[slot].state = PointState::Normal;
                scratch.g1_denoms[slot] = p.y;
            }
        }
    }

    batch_invert_fq(&mut scratch.g1_denoms[..total], &mut scratch.g1_prefix[..total]);

    for (u_idx, slice) in unique_g1.iter().enumerate() {
        let base = u_idx * m;
        for (i, p) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            if scratch.g1_norm[slot].state == PointState::Normal {
                let inv_y = scratch.g1_denoms[slot];
                scratch.g1_norm[slot].inv_y = inv_y;
                scratch.g1_norm[slot].neg_x_over_y = -(p.x * inv_y);
            }
        }
    }
    all_normal
}

/// Prepare affine line coefficients for all `g2` slices over `range` in step-major order.
/// Returns `true` if every G2 point in the chunk is `Normal` (no infinity or zero denom).
fn prepare_g2_chunk(
    g2: &[&[G2Affine]],
    range: std::ops::Range<usize>,
    scratch: &mut ChunkScratch,
) -> bool {
    let m = range.len();
    let num_g2 = g2.len();
    let total = num_g2 * m;
    let mut all_normal = true;

    for (g_idx, slice) in g2.iter().enumerate() {
        let base = g_idx * m;
        for (i, q) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            if q.infinity {
                scratch.g2_state[slot] = PointState::Infinity;
                scratch.t_x[slot] = Fq2::zero();
                scratch.t_y[slot] = Fq2::zero();
                scratch.q_x[slot] = Fq2::zero();
                scratch.q_y[slot] = Fq2::zero();
                all_normal = false;
            } else {
                scratch.g2_state[slot] = PointState::Normal;
                scratch.t_x[slot] = q.x;
                scratch.t_y[slot] = q.y;
                scratch.q_x[slot] = q.x;
                scratch.q_y[slot] = q.y;
            }
        }
    }

    let mut step = 0usize;
    let loop_count = &ATE_LOOP_COUNT_NAF;
    for i in (1..loop_count.len()).rev() {
        // 1. Doubling step across all `num_g2 * m` points.
        for slot in 0..total {
            if scratch.g2_state[slot] == PointState::Normal {
                let denom = scratch.t_y[slot].double();
                if denom.is_zero() {
                    scratch.g2_state[slot] = PointState::Fallback;
                    scratch.g2_denoms[slot] = Fq2::one();
                    all_normal = false;
                } else {
                    scratch.g2_denoms[slot] = denom;
                }
            } else {
                scratch.g2_denoms[slot] = Fq2::one();
            }
        }
        batch_invert_fq2(&mut scratch.g2_denoms[..total], &mut scratch.g2_prefix[..total]);
        for g_idx in 0..num_g2 {
            let base = g_idx * m;
            let line_base = (g_idx * NUM_LINES + step) * m;
            for idx in 0..m {
                let slot = base + idx;
                if scratch.g2_state[slot] == PointState::Normal {
                    let tx = scratch.t_x[slot];
                    let ty = scratch.t_y[slot];
                    let x_sq = tx.square();
                    let three_x_sq = x_sq.double() + x_sq;
                    let slope = fq2_mul(three_x_sq, scratch.g2_denoms[slot]);
                    let bias = fq2_mul(slope, tx) - ty;
                    let new_x = slope.square() - tx.double();
                    let new_y = bias - fq2_mul(slope, new_x);
                    scratch.t_x[slot] = new_x;
                    scratch.t_y[slot] = new_y;
                    scratch.lines[line_base + idx] = AffineLine { slope, bias };
                }
            }
        }
        step += 1;

        // 2. Addition step if `ATE_LOOP_COUNT_NAF[i - 1]` is +1 or -1.
        let bit = loop_count[i - 1];
        if bit != 0 {
            let neg = bit < 0;
            for slot in 0..total {
                if scratch.g2_state[slot] == PointState::Normal {
                    let denom = scratch.t_x[slot] - scratch.q_x[slot];
                    if denom.is_zero() {
                        scratch.g2_state[slot] = PointState::Fallback;
                        scratch.g2_denoms[slot] = Fq2::one();
                        all_normal = false;
                    } else {
                        scratch.g2_denoms[slot] = denom;
                    }
                } else {
                    scratch.g2_denoms[slot] = Fq2::one();
                }
            }
            batch_invert_fq2(&mut scratch.g2_denoms[..total], &mut scratch.g2_prefix[..total]);
            for g_idx in 0..num_g2 {
                let base = g_idx * m;
                let line_base = (g_idx * NUM_LINES + step) * m;
                for idx in 0..m {
                    let slot = base + idx;
                    if scratch.g2_state[slot] == PointState::Normal {
                        let tx = scratch.t_x[slot];
                        let ty = scratch.t_y[slot];
                        let qx = scratch.q_x[slot];
                        let qy = if neg {
                            -scratch.q_y[slot]
                        } else {
                            scratch.q_y[slot]
                        };
                        let slope = fq2_mul(ty - qy, scratch.g2_denoms[slot]);
                        let bias = fq2_mul(slope, qx) - qy;
                        let new_x = slope.square() - tx - qx;
                        let new_y = bias - fq2_mul(slope, new_x);
                        scratch.t_x[slot] = new_x;
                        scratch.t_y[slot] = new_y;
                        scratch.lines[line_base + idx] = AffineLine { slope, bias };
                    }
                }
            }
            step += 1;
        }
    }

    // 3. First Frobenius addition: `T + q1`, where `q1 = psi(Q)`.
    // Overwrite `q_x, q_y` in place with `q1` (we no longer need `Q`).
    for slot in 0..total {
        if scratch.g2_state[slot] == PointState::Normal {
            let (q1x, q1y) = mul_by_char(scratch.q_x[slot], scratch.q_y[slot]);
            scratch.q_x[slot] = q1x;
            scratch.q_y[slot] = q1y;
            let denom = scratch.t_x[slot] - q1x;
            if denom.is_zero() {
                scratch.g2_state[slot] = PointState::Fallback;
                scratch.g2_denoms[slot] = Fq2::one();
                all_normal = false;
            } else {
                scratch.g2_denoms[slot] = denom;
            }
        } else {
            scratch.g2_denoms[slot] = Fq2::one();
        }
    }
    batch_invert_fq2(&mut scratch.g2_denoms[..total], &mut scratch.g2_prefix[..total]);
    for g_idx in 0..num_g2 {
        let base = g_idx * m;
        let line_base = (g_idx * NUM_LINES + step) * m;
        for idx in 0..m {
            let slot = base + idx;
            if scratch.g2_state[slot] == PointState::Normal {
                let tx = scratch.t_x[slot];
                let ty = scratch.t_y[slot];
                let q1x = scratch.q_x[slot];
                let q1y = scratch.q_y[slot];
                let slope = fq2_mul(ty - q1y, scratch.g2_denoms[slot]);
                let bias = fq2_mul(slope, q1x) - q1y;
                let new_x = slope.square() - tx - q1x;
                let new_y = bias - fq2_mul(slope, new_x);
                scratch.t_x[slot] = new_x;
                scratch.t_y[slot] = new_y;
                scratch.lines[line_base + idx] = AffineLine { slope, bias };
            }
        }
    }
    step += 1;

    // 4. Second Frobenius addition: `T + q2`, where `q2 = -psi(q1)` (no need to update `T`).
    for slot in 0..total {
        if scratch.g2_state[slot] == PointState::Normal {
            let (q2x, q2y_pos) = mul_by_char(scratch.q_x[slot], scratch.q_y[slot]);
            let q2y = -q2y_pos;
            scratch.q_x[slot] = q2x;
            scratch.q_y[slot] = q2y;
            let denom = scratch.t_x[slot] - q2x;
            if denom.is_zero() {
                scratch.g2_state[slot] = PointState::Fallback;
                scratch.g2_denoms[slot] = Fq2::one();
                all_normal = false;
            } else {
                scratch.g2_denoms[slot] = denom;
            }
        } else {
            scratch.g2_denoms[slot] = Fq2::one();
        }
    }
    batch_invert_fq2(&mut scratch.g2_denoms[..total], &mut scratch.g2_prefix[..total]);
    for g_idx in 0..num_g2 {
        let base = g_idx * m;
        let line_base = (g_idx * NUM_LINES + step) * m;
        for idx in 0..m {
            let slot = base + idx;
            if scratch.g2_state[slot] == PointState::Normal {
                let ty = scratch.t_y[slot];
                let q2x = scratch.q_x[slot];
                let q2y = scratch.q_y[slot];
                let slope = fq2_mul(ty - q2y, scratch.g2_denoms[slot]);
                let bias = fq2_mul(slope, q2x) - q2y;
                scratch.lines[line_base + idx] = AffineLine { slope, bias };
            }
        }
    }
    debug_assert_eq!(step + 1, NUM_LINES);

    all_normal
}

/// Evaluate one product over a chunk where every G1 and G2 point is `Normal`.
fn eval_product_fast(
    terms: &[(usize, usize)],
    m: usize,
    scratch: &ChunkScratch,
) -> Fq12 {
    if terms.is_empty() || m == 0 {
        return Fq12::one();
    }
    let mut f = Fq12::one();
    let loop_count = &ATE_LOOP_COUNT_NAF;
    let mut step = 0usize;
    for i in (1..loop_count.len()).rev() {
        if i != loop_count.len() - 1 {
            fq12_square_in_place(&mut f);
        }
        for &(g1_u, g2_j) in terms {
            let p_slice = &scratch.g1_norm[g1_u * m..(g1_u + 1) * m];
            let l_slice =
                &scratch.lines[(g2_j * NUM_LINES + step) * m..(g2_j * NUM_LINES + step + 1) * m];
            for idx in 0..m {
                eval_line_unit(&mut f, &l_slice[idx], &p_slice[idx]);
            }
        }
        step += 1;
        if loop_count[i - 1] != 0 {
            for &(g1_u, g2_j) in terms {
                let p_slice = &scratch.g1_norm[g1_u * m..(g1_u + 1) * m];
                let l_slice = &scratch.lines
                    [(g2_j * NUM_LINES + step) * m..(g2_j * NUM_LINES + step + 1) * m];
                for idx in 0..m {
                    eval_line_unit(&mut f, &l_slice[idx], &p_slice[idx]);
                }
            }
            step += 1;
        }
    }
    for frob_step in step..NUM_LINES {
        for &(g1_u, g2_j) in terms {
            let p_slice = &scratch.g1_norm[g1_u * m..(g1_u + 1) * m];
            let l_slice = &scratch.lines
                [(g2_j * NUM_LINES + frob_step) * m..(g2_j * NUM_LINES + frob_step + 1) * m];
            for idx in 0..m {
                eval_line_unit(&mut f, &l_slice[idx], &p_slice[idx]);
            }
        }
    }
    f
}

/// Evaluate one product over a chunk that may contain infinity or fallback points.
fn eval_product_checked(
    terms: &[(usize, usize)],
    unique_g1: &[&[G1Affine]],
    g2: &[&[G2Affine]],
    range: std::ops::Range<usize>,
    scratch: &mut ChunkScratch,
) -> Fq12 {
    let m = range.len();
    if terms.is_empty() || m == 0 {
        return Fq12::one();
    }

    // Collect normal pairs per term and any non-infinity fallback pairs.
    let mut fallback_p = Vec::new();
    let mut fallback_q = Vec::new();
    let mut has_normal = false;
    for &(g1_u, g2_j) in terms {
        let g1_base = g1_u * m;
        let g2_base = g2_j * m;
        for idx in 0..m {
            let ps = scratch.g1_norm[g1_base + idx].state;
            let qs = scratch.g2_state[g2_base + idx];
            match (ps, qs) {
                (PointState::Infinity, _) | (_, PointState::Infinity) => {}
                (PointState::Normal, PointState::Normal) => {
                    has_normal = true;
                }
                _ => {
                    fallback_p.push(unique_g1[g1_u][range.start + idx]);
                    fallback_q.push(g2[g2_j][range.start + idx]);
                }
            }
        }
    }

    let mut f = Fq12::one();
    if has_normal {
        let loop_count = &ATE_LOOP_COUNT_NAF;
        // Precompute active indices per term into a flat buffer.
        scratch.active_idx.clear();
        let mut term_ranges = Vec::with_capacity(terms.len());
        for &(g1_u, g2_j) in terms {
            let start = scratch.active_idx.len();
            let g1_base = g1_u * m;
            let g2_base = g2_j * m;
            for idx in 0..m {
                if scratch.g1_norm[g1_base + idx].state == PointState::Normal
                    && scratch.g2_state[g2_base + idx] == PointState::Normal
                {
                    scratch.active_idx.push(idx);
                }
            }
            term_ranges.push((g1_u, g2_j, start..scratch.active_idx.len()));
        }

        let mut step = 0usize;
        for i in (1..loop_count.len()).rev() {
            if i != loop_count.len() - 1 {
                fq12_square_in_place(&mut f);
            }
            for &(g1_u, g2_j, ref r) in &term_ranges {
                let p_slice = &scratch.g1_norm[g1_u * m..(g1_u + 1) * m];
                let l_slice = &scratch.lines
                    [(g2_j * NUM_LINES + step) * m..(g2_j * NUM_LINES + step + 1) * m];
                for &idx in &scratch.active_idx[r.clone()] {
                    eval_line_unit(&mut f, &l_slice[idx], &p_slice[idx]);
                }
            }
            step += 1;
            if loop_count[i - 1] != 0 {
                for &(g1_u, g2_j, ref r) in &term_ranges {
                    let p_slice = &scratch.g1_norm[g1_u * m..(g1_u + 1) * m];
                    let l_slice = &scratch.lines
                        [(g2_j * NUM_LINES + step) * m..(g2_j * NUM_LINES + step + 1) * m];
                    for &idx in &scratch.active_idx[r.clone()] {
                        eval_line_unit(&mut f, &l_slice[idx], &p_slice[idx]);
                    }
                }
                step += 1;
            }
        }
        for frob_step in step..NUM_LINES {
            for &(g1_u, g2_j, ref r) in &term_ranges {
                let p_slice = &scratch.g1_norm[g1_u * m..(g1_u + 1) * m];
                let l_slice = &scratch.lines
                    [(g2_j * NUM_LINES + frob_step) * m..(g2_j * NUM_LINES + frob_step + 1) * m];
                for &idx in &scratch.active_idx[r.clone()] {
                    eval_line_unit(&mut f, &l_slice[idx], &p_slice[idx]);
                }
            }
        }
    }

    if !fallback_p.is_empty() {
        f *= Bn254::multi_miller_loop(fallback_p, fallback_q).0;
    }
    f
}

/// Computes pre-final-exponentiation BN254 multi-Miller outputs for each product.
/// The outputs equal the standard Miller loop outputs up to a nonzero factor in `Fq6^*`,
/// which is annihilated by `Bn254::final_exponentiation`.
pub(crate) fn miller_products_bn254(
    g2: &[&[G2Affine]],
    products: &[&[(&[G1Affine], usize)]],
) -> Result<Vec<Fq12>, Error> {
    let len = g2.first().map_or(0, |v| v.len());
    if g2.iter().any(|v| v.len() != len)
        || products
            .iter()
            .flat_map(|terms| terms.iter())
            .any(|(g1, j)| g1.len() != len || *j >= g2.len())
    {
        return Err(Error::InvalidIPVectorLength);
    }
    if len == 0 || products.is_empty() {
        return Ok(vec![Fq12::one(); products.len()]);
    }

    // Deduplicate G1 slices by pointer so each distinct slice is normalized once per chunk.
    let mut unique_g1: Vec<&[G1Affine]> = Vec::new();
    let indexed_products: Vec<Vec<(usize, usize)>> = products
        .iter()
        .map(|terms| {
            terms
                .iter()
                .map(|&(g1_slice, g2_idx)| {
                    let g1_u = unique_g1
                        .iter()
                        .position(|s| std::ptr::eq(s.as_ptr(), g1_slice.as_ptr()))
                        .unwrap_or_else(|| {
                            let id = unique_g1.len();
                            unique_g1.push(g1_slice);
                            id
                        });
                    (g1_u, g2_idx)
                })
                .collect()
        })
        .collect();

    let chunk_size = choose_chunk_size(len);
    let num_chunks = len.div_ceil(chunk_size);
    let num_g2 = g2.len();
    let num_g1 = unique_g1.len();
    let num_products = indexed_products.len();

    let miller = (0..num_chunks)
        .into_par_iter()
        .map_init(
            || ChunkScratch::new(num_g2, num_g1, chunk_size),
            |scratch, chunk| {
                let start = chunk * chunk_size;
                let end = len.min(start + chunk_size);
                let range = start..end;
                let m = range.len();

                let g1_all_normal = prepare_g1_chunk(&unique_g1, range.clone(), scratch);
                let g2_all_normal = prepare_g2_chunk(g2, range.clone(), scratch);

                #[cfg(test)]
                crate::ip::PREPARED_G2.with(|c| c.set(c.get() + num_g2 * m));

                let mut out = Vec::with_capacity(num_products);
                if g1_all_normal && g2_all_normal {
                    for terms in &indexed_products {
                        out.push(eval_product_fast(terms, m, scratch));
                    }
                } else {
                    for terms in &indexed_products {
                        out.push(eval_product_checked(
                            terms,
                            &unique_g1,
                            g2,
                            range.clone(),
                            scratch,
                        ));
                    }
                }
                out
            },
        )
        .reduce(
            || vec![Fq12::one(); num_products],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x = fq12_mul(x, &y);
                }
                a
            },
        );

    Ok(miller)
}

/// Computes BN254 pairing products using batched-affine G2 prep and unit-c0 multi-Miller loops.
#[cfg(test)]
pub(crate) fn pairing_products_bn254(
    g2: &[&[G2Affine]],
    products: &[&[(&[G1Affine], usize)]],
) -> Result<Vec<Fq12>, Error> {
    let miller = miller_products_bn254(g2, products)?;
    #[cfg(test)]
    crate::ip::FINAL_EXPONENTIATIONS.with(|c| c.set(c.get() + products.len()));
    miller
        .into_par_iter()
        .map(|f| {
            Bn254::final_exponentiation(MillerLoopOutput(f))
                .map(|out| out.0)
                .ok_or(Error::InvalidPairing)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{G1Projective, G2Projective};
    use ark_ec::{AffineRepr, CurveGroup};
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    fn oracle(terms: &[(&[G1Affine], &[G2Affine])]) -> Fq12 {
        let (p, q): (Vec<G1Affine>, Vec<G2Affine>) = terms
            .iter()
            .flat_map(|(g1, g2)| g1.iter().copied().zip(g2.iter().copied()))
            .unzip();
        Bn254::final_exponentiation(Bn254::multi_miller_loop(p, q))
            .unwrap()
            .0
    }

    #[test]
    fn bn254_pairing_products_matches_ark_across_sizes_identities_and_cancellations() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xB254_0002);
        for len in [0, 1, 2, 7, 15, 16, 31, 32, 33, 47, 48, 49, 96, 129, 257, 300] {
            let mut x: Vec<G1Affine> = (0..len)
                .map(|i| match i % 11 {
                    0 => G1Affine::zero(),
                    _ => G1Projective::rand(&mut rng).into_affine(),
                })
                .collect();
            let mut y: Vec<G1Affine> = (0..len)
                .map(|i| match i % 13 {
                    5 => G1Affine::zero(),
                    _ => G1Projective::rand(&mut rng).into_affine(),
                })
                .collect();
            let p: Vec<G2Affine> = (0..len)
                .map(|i| match i % 7 {
                    2 => G2Affine::zero(),
                    _ => G2Projective::rand(&mut rng).into_affine(),
                })
                .collect();
            let mut q: Vec<G2Affine> = (0..len)
                .map(|i| match i % 9 {
                    4 => G2Affine::zero(),
                    _ => G2Projective::rand(&mut rng).into_affine(),
                })
                .collect();

            // Inject exact cancelling pairs when len >= 4.
            if len >= 4 {
                x[1] = -x[0];
                q[1] = q[0];
                y[3] = y[2];
                q[3] = -q[2];
            }

            let out = pairing_products_bn254(
                &[&p, &q],
                &[
                    &[(&x, 0), (&y, 1)],
                    &[(&x, 1)],
                    &[(&y, 0), (&y, 0)],
                    &[(&x, 0), (&x, 1)],
                    &[],
                ],
            )
            .unwrap();

            assert_eq!(out[0], oracle(&[(&x, &p), (&y, &q)]), "len={len} prod=0");
            assert_eq!(out[1], oracle(&[(&x, &q)]), "len={len} prod=1");
            assert_eq!(out[2], oracle(&[(&y, &p), (&y, &p)]), "len={len} prod=2");
            assert_eq!(out[3], oracle(&[(&x, &p), (&x, &q)]), "len={len} prod=3");
            assert_eq!(out[4], Fq12::one(), "len={len} prod=4");
        }
    }

    #[test]
    fn bn254_pairing_products_handles_y_zero_and_zero_denom_fallbacks() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xB254_E001);
        let g1_normal = G1Projective::rand(&mut rng).into_affine();
        let g2_normal = G2Projective::rand(&mut rng).into_affine();

        // Synthetic G1 point with y == 0 exercises the G1 fallback path without panicking.
        let g1_y_zero = G1Affine::new_unchecked(Fq::from(7u64), Fq::zero());
        // Synthetic G2 point with y == 0 exercises the G2 zero-denominator fallback path.
        let g2_y_zero = G2Affine::new_unchecked(Fq2::from(3u64), Fq2::zero());

        let g1s = [g1_normal, g1_y_zero, G1Affine::zero(), g1_normal];
        let g2s = [g2_normal, g2_normal, g2_y_zero, g2_y_zero];

        // Compare individual pair and combined product against arkworks multi_miller_loop.
        let actual = pairing_products_bn254(&[&g2s[..2]], &[&[(&g1s[..2], 0)]]).unwrap()[0];
        let expected = oracle(&[(&g1s[..2], &g2s[..2])]);
        assert_eq!(actual, expected, "y_P == 0 fallback mismatch");

        // Also test the G2 y==0 fallback directly on Miller output + final_exp (skipping zero Miller output).
        let f_fast = miller_products_bn254(&[&g2s], &[&[(&g1s, 0)]]).unwrap()[0];
        let f_ref = Bn254::multi_miller_loop(g1s, g2s).0;
        assert_eq!(
            Bn254::final_exponentiation(MillerLoopOutput(f_fast)),
            Bn254::final_exponentiation(MillerLoopOutput(f_ref)),
            "G2 zero-denom fallback mismatch"
        );
    }
}
