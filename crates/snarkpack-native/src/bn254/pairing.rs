#[cfg(test)]
use crate::bn254::field::final_exponentiation_bn254;
use crate::bn254::field::{
    fq12_mul, fq12_square_in_place, fq2_add, fq2_double, fq2_inverse, fq2_mul, fq2_mul_by_fp,
    fq2_neg, fq2_square, fq2_sub, fq_mul, fq_neg, mul_by_034_unit,
};
use crate::Error;
use ark_bn254::{Bn254, Config as Bn254Config, Fq, Fq12, Fq2, G1Affine, G2Affine};
use ark_ec::{bn::BnConfig, pairing::Pairing};
use ark_ff::{Field, One, Zero};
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

/// Maximum chunk size for fused L1-resident G2 line prep and multi-Miller loop.
/// At `MAX_CHUNK = 32` and 6 G2 vectors, `cur_lines` is 24 KiB (fits in L1 cache).
const MAX_CHUNK: usize = 32;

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

/// Compact L1-resident scratch space reused across chunks in the fused Miller-loop pass.
/// Stores a single step's affine lines (`num_g2 * cap_m`) in `cur_lines`.
struct FusedScratch {
    cur_lines: Vec<AffineLine>,
    t_x: Vec<Fq2>,
    t_y: Vec<Fq2>,
    q_x: Vec<Fq2>,
    q_y: Vec<Fq2>,
    g2_denoms: Vec<Fq2>,
    g2_prefix: Vec<Fq2>,
    g1_norm: Vec<NormalizedG1>,
    g1_denoms: Vec<Fq>,
    g1_prefix: Vec<Fq>,
}

impl FusedScratch {
    fn new(num_g2: usize, num_g1: usize, cap_m: usize) -> Self {
        let total_g2 = num_g2 * cap_m;
        let total_g1 = num_g1 * cap_m;
        Self {
            cur_lines: vec![AffineLine::default(); total_g2],
            t_x: vec![Fq2::zero(); total_g2],
            t_y: vec![Fq2::zero(); total_g2],
            q_x: vec![Fq2::zero(); total_g2],
            q_y: vec![Fq2::zero(); total_g2],
            g2_denoms: vec![Fq2::one(); total_g2],
            g2_prefix: vec![Fq2::one(); total_g2],
            g1_norm: vec![NormalizedG1::default(); total_g1],
            g1_denoms: vec![Fq::one(); total_g1],
            g1_prefix: vec![Fq::one(); total_g1],
        }
    }
}

/// Scratch space for the rare checked path (chunks containing infinity or zero-denom fallbacks).
struct CheckedScratch {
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

impl CheckedScratch {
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
        prefix[i] = fq_mul(prefix[i - 1], vals[i]);
    }
    let mut inv_acc = prefix[n - 1]
        .inverse()
        .expect("nonzero batch inversion input");
    for i in (1..n).rev() {
        let v = vals[i];
        vals[i] = fq_mul(prefix[i - 1], inv_acc);
        inv_acc = fq_mul(inv_acc, v);
    }
    vals[0] = inv_acc;
}

/// Montgomery batch inversion for guaranteed-nonzero `Fq2` elements using `fq2_mul` and `fq2_inverse`.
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
    let mut inv_acc = fq2_inverse(prefix[n - 1]).expect("nonzero batch inversion input");
    for i in (1..n).rev() {
        let v = vals[i];
        vals[i] = fq2_mul(prefix[i - 1], inv_acc);
        inv_acc = fq2_mul(inv_acc, v);
    }
    vals[0] = inv_acc;
}

#[inline(always)]
fn mul_by_char(x: Fq2, y: Fq2) -> (Fq2, Fq2) {
    let sx = fq2_mul(Fq2::new(x.c0, fq_neg(x.c1)), Bn254Config::TWIST_MUL_BY_Q_X);
    let sy = fq2_mul(Fq2::new(y.c0, fq_neg(y.c1)), Bn254Config::TWIST_MUL_BY_Q_Y);
    (sx, sy)
}

#[inline(always)]
fn eval_line_unit(f: &mut Fq12, line: &AffineLine, p: &NormalizedG1) {
    let c3 = fq2_mul_by_fp(line.slope, p.neg_x_over_y);
    let c4 = fq2_mul_by_fp(line.bias, p.inv_y);
    mul_by_034_unit(f, c3, c4);
}

#[inline(always)]
fn apply_step_lines(
    accumulators: &mut [Fq12],
    indexed_products: &[Vec<(usize, usize)>],
    g1_norm: &[NormalizedG1],
    cur_lines: &[AffineLine],
    m: usize,
) {
    for (acc, terms) in accumulators.iter_mut().zip(indexed_products.iter()) {
        for &(g1_u, g2_j) in terms {
            let p_slice = &g1_norm[g1_u * m..(g1_u + 1) * m];
            let l_slice = &cur_lines[g2_j * m..(g2_j + 1) * m];
            for idx in 0..m {
                eval_line_unit(acc, &l_slice[idx], &p_slice[idx]);
            }
        }
    }
}

/// Fused L1-resident chunk worker for all-normal points.
/// Streams one Miller-loop step at a time across `num_g2 * m` points into `cur_lines`
/// and immediately applies sparse lines to every product accumulator.
/// Returns `None` if any point is infinity, has `y == 0`, or hits a zero slope denominator.
#[inline(never)]
fn eval_chunk_fused(
    unique_g1: &[&[G1Affine]],
    g2: &[&[G2Affine]],
    indexed_products: &[Vec<(usize, usize)>],
    range: std::ops::Range<usize>,
    scratch: &mut FusedScratch,
) -> Option<Vec<Fq12>> {
    let m = range.len();
    let num_g1 = unique_g1.len();
    let num_g2 = g2.len();
    let total_g1 = num_g1 * m;
    let total_g2 = num_g2 * m;

    // 1. Validate and batch-normalize all unique G1 slices in `range`.
    for (u_idx, slice) in unique_g1.iter().enumerate() {
        let base = u_idx * m;
        for (i, p) in slice[range.clone()].iter().enumerate() {
            if p.infinity || p.y.is_zero() {
                return None;
            }
            scratch.g1_denoms[base + i] = p.y;
        }
    }
    batch_invert_fq(
        &mut scratch.g1_denoms[..total_g1],
        &mut scratch.g1_prefix[..total_g1],
    );
    for (u_idx, slice) in unique_g1.iter().enumerate() {
        let base = u_idx * m;
        for (i, p) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            let inv_y = scratch.g1_denoms[slot];
            scratch.g1_norm[slot] = NormalizedG1 {
                neg_x_over_y: fq_neg(fq_mul(p.x, inv_y)),
                inv_y,
                state: PointState::Normal,
            };
        }
    }

    // 2. Validate and initialize G2 accumulators.
    for (g_idx, slice) in g2.iter().enumerate() {
        let base = g_idx * m;
        for (i, q) in slice[range.clone()].iter().enumerate() {
            if q.infinity {
                return None;
            }
            let slot = base + i;
            scratch.t_x[slot] = q.x;
            scratch.t_y[slot] = q.y;
            scratch.q_x[slot] = q.x;
            scratch.q_y[slot] = q.y;
        }
    }

    let mut accs = vec![Fq12::one(); indexed_products.len()];
    let loop_count = &ATE_LOOP_COUNT_NAF;

    // 3. Fused Miller loop: compute one step's affine lines, then immediately update all products.
    for i in (1..loop_count.len()).rev() {
        if i != loop_count.len() - 1 {
            for acc in &mut accs {
                fq12_square_in_place(acc);
            }
        }

        for slot in 0..total_g2 {
            let denom = fq2_double(scratch.t_y[slot]);
            if denom.is_zero() {
                return None;
            }
            scratch.g2_denoms[slot] = denom;
        }
        batch_invert_fq2(
            &mut scratch.g2_denoms[..total_g2],
            &mut scratch.g2_prefix[..total_g2],
        );
        for slot in 0..total_g2 {
            let tx = scratch.t_x[slot];
            let ty = scratch.t_y[slot];
            let x_sq = fq2_square(tx);
            let three_x_sq = fq2_add(fq2_double(x_sq), x_sq);
            let slope = fq2_mul(three_x_sq, scratch.g2_denoms[slot]);
            let bias = fq2_sub(fq2_mul(slope, tx), ty);
            let new_x = fq2_sub(fq2_square(slope), fq2_double(tx));
            let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
            scratch.t_x[slot] = new_x;
            scratch.t_y[slot] = new_y;
            scratch.cur_lines[slot] = AffineLine { slope, bias };
        }
        apply_step_lines(
            &mut accs,
            indexed_products,
            &scratch.g1_norm[..total_g1],
            &scratch.cur_lines[..total_g2],
            m,
        );

        let bit = loop_count[i - 1];
        if bit != 0 {
            let neg = bit < 0;
            for slot in 0..total_g2 {
                let denom = fq2_sub(scratch.t_x[slot], scratch.q_x[slot]);
                if denom.is_zero() {
                    return None;
                }
                scratch.g2_denoms[slot] = denom;
            }
            batch_invert_fq2(
                &mut scratch.g2_denoms[..total_g2],
                &mut scratch.g2_prefix[..total_g2],
            );
            for slot in 0..total_g2 {
                let tx = scratch.t_x[slot];
                let ty = scratch.t_y[slot];
                let qx = scratch.q_x[slot];
                let qy = if neg {
                    fq2_neg(scratch.q_y[slot])
                } else {
                    scratch.q_y[slot]
                };
                let slope = fq2_mul(fq2_sub(ty, qy), scratch.g2_denoms[slot]);
                let bias = fq2_sub(fq2_mul(slope, qx), qy);
                let new_x = fq2_sub(fq2_sub(fq2_square(slope), tx), qx);
                let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
                scratch.t_x[slot] = new_x;
                scratch.t_y[slot] = new_y;
                scratch.cur_lines[slot] = AffineLine { slope, bias };
            }
            apply_step_lines(
                &mut accs,
                indexed_products,
                &scratch.g1_norm[..total_g1],
                &scratch.cur_lines[..total_g2],
                m,
            );
        }
    }

    // 4. First Frobenius addition: `T + q1`, where `q1 = psi(Q)`.
    for slot in 0..total_g2 {
        let (q1x, q1y) = mul_by_char(scratch.q_x[slot], scratch.q_y[slot]);
        scratch.q_x[slot] = q1x;
        scratch.q_y[slot] = q1y;
        let denom = fq2_sub(scratch.t_x[slot], q1x);
        if denom.is_zero() {
            return None;
        }
        scratch.g2_denoms[slot] = denom;
    }
    batch_invert_fq2(
        &mut scratch.g2_denoms[..total_g2],
        &mut scratch.g2_prefix[..total_g2],
    );
    for slot in 0..total_g2 {
        let tx = scratch.t_x[slot];
        let ty = scratch.t_y[slot];
        let q1x = scratch.q_x[slot];
        let q1y = scratch.q_y[slot];
        let slope = fq2_mul(fq2_sub(ty, q1y), scratch.g2_denoms[slot]);
        let bias = fq2_sub(fq2_mul(slope, q1x), q1y);
        let new_x = fq2_sub(fq2_sub(fq2_square(slope), tx), q1x);
        let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
        scratch.t_x[slot] = new_x;
        scratch.t_y[slot] = new_y;
        scratch.cur_lines[slot] = AffineLine { slope, bias };
    }
    apply_step_lines(
        &mut accs,
        indexed_products,
        &scratch.g1_norm[..total_g1],
        &scratch.cur_lines[..total_g2],
        m,
    );

    // 5. Second Frobenius addition: `T + q2`, where `q2 = -psi(q1)`.
    for slot in 0..total_g2 {
        let (q2x, q2y_pos) = mul_by_char(scratch.q_x[slot], scratch.q_y[slot]);
        let q2y = fq2_neg(q2y_pos);
        scratch.q_x[slot] = q2x;
        scratch.q_y[slot] = q2y;
        let denom = fq2_sub(scratch.t_x[slot], q2x);
        if denom.is_zero() {
            return None;
        }
        scratch.g2_denoms[slot] = denom;
    }
    batch_invert_fq2(
        &mut scratch.g2_denoms[..total_g2],
        &mut scratch.g2_prefix[..total_g2],
    );
    for slot in 0..total_g2 {
        let ty = scratch.t_y[slot];
        let q2x = scratch.q_x[slot];
        let q2y = scratch.q_y[slot];
        let slope = fq2_mul(fq2_sub(ty, q2y), scratch.g2_denoms[slot]);
        let bias = fq2_sub(fq2_mul(slope, q2x), q2y);
        scratch.cur_lines[slot] = AffineLine { slope, bias };
    }
    apply_step_lines(
        &mut accs,
        indexed_products,
        &scratch.g1_norm[..total_g1],
        &scratch.cur_lines[..total_g2],
        m,
    );

    Some(accs)
}

/// Prepares all 87 affine line steps for a single slice of normal G2 points in step-major order:
/// `lines[step * m + i]`. Returns `None` if any point hits a zero slope denominator.
#[inline(never)]
fn prepare_g2_slice_normal(points: &[G2Affine]) -> Option<Vec<AffineLine>> {
    let m = points.len();
    let mut lines = vec![AffineLine::default(); NUM_LINES * m];
    let mut t_x = vec![Fq2::zero(); m];
    let mut t_y = vec![Fq2::zero(); m];
    let mut q_x = vec![Fq2::zero(); m];
    let mut q_y = vec![Fq2::zero(); m];
    let mut denoms = vec![Fq2::one(); m];
    let mut prefix = vec![Fq2::one(); m];

    for (i, q) in points.iter().enumerate() {
        if q.infinity {
            return None;
        }
        t_x[i] = q.x;
        t_y[i] = q.y;
        q_x[i] = q.x;
        q_y[i] = q.y;
    }

    let mut step = 0usize;
    let loop_count = &ATE_LOOP_COUNT_NAF;
    for i in (1..loop_count.len()).rev() {
        for slot in 0..m {
            let denom = fq2_double(t_y[slot]);
            if denom.is_zero() {
                return None;
            }
            denoms[slot] = denom;
        }
        batch_invert_fq2(&mut denoms, &mut prefix);
        let line_base = step * m;
        for slot in 0..m {
            let tx = t_x[slot];
            let ty = t_y[slot];
            let x_sq = fq2_square(tx);
            let three_x_sq = fq2_add(fq2_double(x_sq), x_sq);
            let slope = fq2_mul(three_x_sq, denoms[slot]);
            let bias = fq2_sub(fq2_mul(slope, tx), ty);
            let new_x = fq2_sub(fq2_square(slope), fq2_double(tx));
            let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
            t_x[slot] = new_x;
            t_y[slot] = new_y;
            lines[line_base + slot] = AffineLine { slope, bias };
        }
        step += 1;

        let bit = loop_count[i - 1];
        if bit != 0 {
            let neg = bit < 0;
            for slot in 0..m {
                let denom = fq2_sub(t_x[slot], q_x[slot]);
                if denom.is_zero() {
                    return None;
                }
                denoms[slot] = denom;
            }
            batch_invert_fq2(&mut denoms, &mut prefix);
            let line_base = step * m;
            for slot in 0..m {
                let tx = t_x[slot];
                let ty = t_y[slot];
                let qx = q_x[slot];
                let qy = if neg { fq2_neg(q_y[slot]) } else { q_y[slot] };
                let slope = fq2_mul(fq2_sub(ty, qy), denoms[slot]);
                let bias = fq2_sub(fq2_mul(slope, qx), qy);
                let new_x = fq2_sub(fq2_sub(fq2_square(slope), tx), qx);
                let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
                t_x[slot] = new_x;
                t_y[slot] = new_y;
                lines[line_base + slot] = AffineLine { slope, bias };
            }
            step += 1;
        }
    }

    // First Frobenius addition: T + psi(Q)
    for slot in 0..m {
        let (q1x, q1y) = mul_by_char(q_x[slot], q_y[slot]);
        q_x[slot] = q1x;
        q_y[slot] = q1y;
        let denom = fq2_sub(t_x[slot], q1x);
        if denom.is_zero() {
            return None;
        }
        denoms[slot] = denom;
    }
    batch_invert_fq2(&mut denoms, &mut prefix);
    let line_base = step * m;
    for slot in 0..m {
        let tx = t_x[slot];
        let ty = t_y[slot];
        let q1x = q_x[slot];
        let q1y = q_y[slot];
        let slope = fq2_mul(fq2_sub(ty, q1y), denoms[slot]);
        let bias = fq2_sub(fq2_mul(slope, q1x), q1y);
        let new_x = fq2_sub(fq2_sub(fq2_square(slope), tx), q1x);
        let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
        t_x[slot] = new_x;
        t_y[slot] = new_y;
        lines[line_base + slot] = AffineLine { slope, bias };
    }
    step += 1;

    // Second Frobenius addition: T - psi^2(Q)
    for slot in 0..m {
        let (q2x, q2y_pos) = mul_by_char(q_x[slot], q_y[slot]);
        let q2y = fq2_neg(q2y_pos);
        q_x[slot] = q2x;
        q_y[slot] = q2y;
        let denom = fq2_sub(t_x[slot], q2x);
        if denom.is_zero() {
            return None;
        }
        denoms[slot] = denom;
    }
    batch_invert_fq2(&mut denoms, &mut prefix);
    let line_base = step * m;
    for slot in 0..m {
        let ty = t_y[slot];
        let q2x = q_x[slot];
        let q2y = q_y[slot];
        let slope = fq2_mul(fq2_sub(ty, q2y), denoms[slot]);
        let bias = fq2_sub(fq2_mul(slope, q2x), q2y);
        lines[line_base + slot] = AffineLine { slope, bias };
    }
    debug_assert_eq!(step + 1, NUM_LINES);
    Some(lines)
}

/// Evaluates one `(g1, g2)` term over index sub-range `range` using precomputed G2 line blocks.
#[inline(never)]
fn eval_term_range_from_blocks(
    g1_norm: &[NormalizedG1],
    g2_blocks: &[Vec<AffineLine>],
    g2_chunk_size: usize,
    len: usize,
    range: std::ops::Range<usize>,
) -> Fq12 {
    if range.is_empty() {
        return Fq12::one();
    }
    // Precompute block segments intersecting `range` to avoid division/modulo inside the 87-step loop.
    let mut seg_spans: Vec<(usize, usize, std::ops::Range<usize>, usize)> = Vec::new();
    let mut pos = range.start;
    while pos < range.end {
        let blk = pos / g2_chunk_size;
        let blk_start = blk * g2_chunk_size;
        let blk_m = len.min(blk_start + g2_chunk_size) - blk_start;
        let local_start = pos - blk_start;
        let take = (range.end - pos).min(blk_m - local_start);
        seg_spans.push((blk, blk_m, local_start..local_start + take, pos));
        pos += take;
    }

    let mut f = Fq12::one();
    let loop_count = &ATE_LOOP_COUNT_NAF;
    let mut step = 0usize;
    let eval_step = |f: &mut Fq12, s: usize| {
        for &(blk, blk_m, ref local_r, g1_start) in &seg_spans {
            let l_slice = &g2_blocks[blk][s * blk_m + local_r.start..s * blk_m + local_r.end];
            let p_slice = &g1_norm[g1_start..g1_start + local_r.len()];
            for (line, p) in l_slice.iter().zip(p_slice.iter()) {
                eval_line_unit(f, line, p);
            }
        }
    };

    for i in (1..loop_count.len()).rev() {
        if i != loop_count.len() - 1 {
            fq12_square_in_place(&mut f);
        }
        eval_step(&mut f, step);
        step += 1;
        if loop_count[i - 1] != 0 {
            eval_step(&mut f, step);
            step += 1;
        }
    }
    for frob_step in step..NUM_LINES {
        eval_step(&mut f, frob_step);
    }
    f
}

/// Two-phase 2D parallel multi-Miller pass for small/medium `len` (`len <= threads * 8`):
/// parallelizes G2 line prep across `(g2_idx, g2_chunk)` and Miller evaluation across
/// `(product, term, eval_chunk)` so all cores stay saturated even down to `len = 1..256`.
/// Returns `None` if any point is infinity, has `y == 0`, or hits a zero slope denominator.
fn miller_products_bn254_small(
    unique_g1: &[&[G1Affine]],
    g2: &[&[G2Affine]],
    indexed_products: &[Vec<(usize, usize)>],
    len: usize,
    threads: usize,
) -> Option<Vec<Fq12>> {
    // Fast pre-check for infinity or y == 0 (rare; falls back to checked path).
    for slice in unique_g1 {
        if slice.iter().any(|p| p.infinity || p.y.is_zero()) {
            return None;
        }
    }
    for slice in g2 {
        if slice.iter().any(|q| q.infinity) {
            return None;
        }
    }

    let num_g2 = g2.len();
    let num_products = indexed_products.len();
    // Keep each prepared G2 block <= 87 KiB (`87 * 8 * 128 B`) so allocations stay in thread-local
    // glibc arenas without mmap/munmap page-fault churn.
    let g2_chunk_size = (len * num_g2).div_ceil(threads * 3).clamp(4, 8).min(len);
    let num_g2_chunks = len.div_ceil(g2_chunk_size);

    // Phase 1: normalize unique G1 slices and prepare all `(g2_idx, g2_chunk)` blocks concurrently.
    let (g1_norms, g2_blocks_opt) = rayon::join(
        || {
            unique_g1
                .par_iter()
                .map(|slice| {
                    let mut denoms: Vec<Fq> = slice.iter().map(|p| p.y).collect();
                    let mut prefix = vec![Fq::one(); len];
                    batch_invert_fq(&mut denoms, &mut prefix);
                    slice
                        .iter()
                        .zip(denoms.into_iter())
                        .map(|(p, inv_y)| NormalizedG1 {
                            neg_x_over_y: fq_neg(fq_mul(p.x, inv_y)),
                            inv_y,
                            state: PointState::Normal,
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        },
        || {
            (0..num_g2 * num_g2_chunks)
                .into_par_iter()
                .map(|task| {
                    let g_idx = task / num_g2_chunks;
                    let ch = task % num_g2_chunks;
                    let start = ch * g2_chunk_size;
                    let end = len.min(start + g2_chunk_size);
                    prepare_g2_slice_normal(&g2[g_idx][start..end])
                })
                .collect::<Option<Vec<Vec<AffineLine>>>>()
        },
    );
    let g2_blocks = g2_blocks_opt?;

    // Phase 2: flatten every `(product_idx, g1_u, g2_j)` term and fan out across `eval_splits`
    // equal-sized sub-ranges so every task does uniform work.
    let mut flat_terms: Vec<(usize, usize, usize)> = Vec::new();
    for (p_idx, terms) in indexed_products.iter().enumerate() {
        for &(g1_u, g2_j) in terms {
            flat_terms.push((p_idx, g1_u, g2_j));
        }
    }
    let total_terms = flat_terms.len();
    if total_terms == 0 {
        return Some(vec![Fq12::one(); num_products]);
    }
    let max_splits = if len <= 4 {
        len
    } else if len <= 16 {
        len / 2
    } else if len <= 64 {
        len / 4
    } else if len <= 256 {
        len / 8
    } else {
        len / 16
    }
    .max(1);
    let target = (threads * 4).div_ceil(total_terms).clamp(1, max_splits);
    // Choose a split count in `target..=(target * 2).min(max_splits)` that maximizes wave fill.
    let mut eval_splits = target;
    let mut best_num = 0usize;
    let mut best_den = 1usize;
    for s in target..=(target * 2).min(max_splits) {
        let tasks = total_terms * s;
        let waves_cap = tasks.div_ceil(threads) * threads;
        if tasks * best_den > best_num * waves_cap {
            best_num = tasks;
            best_den = waves_cap;
            eval_splits = s;
            if tasks == waves_cap {
                break;
            }
        }
    }

    let partials: Vec<(usize, Fq12)> = (0..total_terms * eval_splits)
        .into_par_iter()
        .map(|task| {
            let t_idx = task / eval_splits;
            let s = task % eval_splits;
            let (p_idx, g1_u, g2_j) = flat_terms[t_idx];
            let start = s * len / eval_splits;
            let end = (s + 1) * len / eval_splits;
            let f = eval_term_range_from_blocks(
                &g1_norms[g1_u],
                &g2_blocks[g2_j * num_g2_chunks..(g2_j + 1) * num_g2_chunks],
                g2_chunk_size,
                len,
                start..end,
            );
            (p_idx, f)
        })
        .collect();

    // Phase 3: multiply each product's partial Miller outputs.
    let mut grouped: Vec<Vec<Fq12>> = (0..num_products).map(|_| Vec::new()).collect();
    for (p_idx, f) in partials {
        grouped[p_idx].push(f);
    }
    let out: Vec<Fq12> = grouped
        .into_par_iter()
        .map(|fs| fs.into_iter().fold(Fq12::one(), |acc, x| fq12_mul(&acc, &x)))
        .collect();
    Some(out)
}

/// Checked fallback path for chunks containing infinity, `y == 0`, or zero slope denominators.
#[inline(never)]
fn eval_chunk_checked(
    unique_g1: &[&[G1Affine]],
    g2: &[&[G2Affine]],
    indexed_products: &[Vec<(usize, usize)>],
    range: std::ops::Range<usize>,
) -> Vec<Fq12> {
    let m = range.len();
    let num_g1 = unique_g1.len();
    let num_g2 = g2.len();
    let total_g1 = num_g1 * m;
    let total_g2 = num_g2 * m;
    let mut scratch = CheckedScratch::new(num_g2, num_g1, m);

    for (u_idx, slice) in unique_g1.iter().enumerate() {
        let base = u_idx * m;
        for (i, p) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            if p.infinity {
                scratch.g1_norm[slot].state = PointState::Infinity;
                scratch.g1_denoms[slot] = Fq::one();
            } else if p.y.is_zero() {
                scratch.g1_norm[slot].state = PointState::Fallback;
                scratch.g1_denoms[slot] = Fq::one();
            } else {
                scratch.g1_norm[slot].state = PointState::Normal;
                scratch.g1_denoms[slot] = p.y;
            }
        }
    }
    batch_invert_fq(
        &mut scratch.g1_denoms[..total_g1],
        &mut scratch.g1_prefix[..total_g1],
    );
    for (u_idx, slice) in unique_g1.iter().enumerate() {
        let base = u_idx * m;
        for (i, p) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            if scratch.g1_norm[slot].state == PointState::Normal {
                let inv_y = scratch.g1_denoms[slot];
                scratch.g1_norm[slot].inv_y = inv_y;
                scratch.g1_norm[slot].neg_x_over_y = fq_neg(fq_mul(p.x, inv_y));
            }
        }
    }

    for (g_idx, slice) in g2.iter().enumerate() {
        let base = g_idx * m;
        for (i, q) in slice[range.clone()].iter().enumerate() {
            let slot = base + i;
            if q.infinity {
                scratch.g2_state[slot] = PointState::Infinity;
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
        for slot in 0..total_g2 {
            if scratch.g2_state[slot] == PointState::Normal {
                let denom = fq2_double(scratch.t_y[slot]);
                if denom.is_zero() {
                    scratch.g2_state[slot] = PointState::Fallback;
                    scratch.g2_denoms[slot] = Fq2::one();
                } else {
                    scratch.g2_denoms[slot] = denom;
                }
            } else {
                scratch.g2_denoms[slot] = Fq2::one();
            }
        }
        batch_invert_fq2(
            &mut scratch.g2_denoms[..total_g2],
            &mut scratch.g2_prefix[..total_g2],
        );
        for g_idx in 0..num_g2 {
            let base = g_idx * m;
            let line_base = (g_idx * NUM_LINES + step) * m;
            for idx in 0..m {
                let slot = base + idx;
                if scratch.g2_state[slot] == PointState::Normal {
                    let tx = scratch.t_x[slot];
                    let ty = scratch.t_y[slot];
                    let x_sq = fq2_square(tx);
                    let three_x_sq = fq2_add(fq2_double(x_sq), x_sq);
                    let slope = fq2_mul(three_x_sq, scratch.g2_denoms[slot]);
                    let bias = fq2_sub(fq2_mul(slope, tx), ty);
                    let new_x = fq2_sub(fq2_square(slope), fq2_double(tx));
                    let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
                    scratch.t_x[slot] = new_x;
                    scratch.t_y[slot] = new_y;
                    scratch.lines[line_base + idx] = AffineLine { slope, bias };
                }
            }
        }
        step += 1;

        let bit = loop_count[i - 1];
        if bit != 0 {
            let neg = bit < 0;
            for slot in 0..total_g2 {
                if scratch.g2_state[slot] == PointState::Normal {
                    let denom = fq2_sub(scratch.t_x[slot], scratch.q_x[slot]);
                    if denom.is_zero() {
                        scratch.g2_state[slot] = PointState::Fallback;
                        scratch.g2_denoms[slot] = Fq2::one();
                    } else {
                        scratch.g2_denoms[slot] = denom;
                    }
                } else {
                    scratch.g2_denoms[slot] = Fq2::one();
                }
            }
            batch_invert_fq2(
                &mut scratch.g2_denoms[..total_g2],
                &mut scratch.g2_prefix[..total_g2],
            );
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
                            fq2_neg(scratch.q_y[slot])
                        } else {
                            scratch.q_y[slot]
                        };
                        let slope = fq2_mul(fq2_sub(ty, qy), scratch.g2_denoms[slot]);
                        let bias = fq2_sub(fq2_mul(slope, qx), qy);
                        let new_x = fq2_sub(fq2_sub(fq2_square(slope), tx), qx);
                        let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
                        scratch.t_x[slot] = new_x;
                        scratch.t_y[slot] = new_y;
                        scratch.lines[line_base + idx] = AffineLine { slope, bias };
                    }
                }
            }
            step += 1;
        }
    }

    for slot in 0..total_g2 {
        if scratch.g2_state[slot] == PointState::Normal {
            let (q1x, q1y) = mul_by_char(scratch.q_x[slot], scratch.q_y[slot]);
            scratch.q_x[slot] = q1x;
            scratch.q_y[slot] = q1y;
            let denom = fq2_sub(scratch.t_x[slot], q1x);
            if denom.is_zero() {
                scratch.g2_state[slot] = PointState::Fallback;
                scratch.g2_denoms[slot] = Fq2::one();
            } else {
                scratch.g2_denoms[slot] = denom;
            }
        } else {
            scratch.g2_denoms[slot] = Fq2::one();
        }
    }
    batch_invert_fq2(
        &mut scratch.g2_denoms[..total_g2],
        &mut scratch.g2_prefix[..total_g2],
    );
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
                let slope = fq2_mul(fq2_sub(ty, q1y), scratch.g2_denoms[slot]);
                let bias = fq2_sub(fq2_mul(slope, q1x), q1y);
                let new_x = fq2_sub(fq2_sub(fq2_square(slope), tx), q1x);
                let new_y = fq2_sub(bias, fq2_mul(slope, new_x));
                scratch.t_x[slot] = new_x;
                scratch.t_y[slot] = new_y;
                scratch.lines[line_base + idx] = AffineLine { slope, bias };
            }
        }
    }
    step += 1;

    for slot in 0..total_g2 {
        if scratch.g2_state[slot] == PointState::Normal {
            let (q2x, q2y_pos) = mul_by_char(scratch.q_x[slot], scratch.q_y[slot]);
            let q2y = fq2_neg(q2y_pos);
            scratch.q_x[slot] = q2x;
            scratch.q_y[slot] = q2y;
            let denom = fq2_sub(scratch.t_x[slot], q2x);
            if denom.is_zero() {
                scratch.g2_state[slot] = PointState::Fallback;
                scratch.g2_denoms[slot] = Fq2::one();
            } else {
                scratch.g2_denoms[slot] = denom;
            }
        } else {
            scratch.g2_denoms[slot] = Fq2::one();
        }
    }
    batch_invert_fq2(
        &mut scratch.g2_denoms[..total_g2],
        &mut scratch.g2_prefix[..total_g2],
    );
    for g_idx in 0..num_g2 {
        let base = g_idx * m;
        let line_base = (g_idx * NUM_LINES + step) * m;
        for idx in 0..m {
            let slot = base + idx;
            if scratch.g2_state[slot] == PointState::Normal {
                let ty = scratch.t_y[slot];
                let q2x = scratch.q_x[slot];
                let q2y = scratch.q_y[slot];
                let slope = fq2_mul(fq2_sub(ty, q2y), scratch.g2_denoms[slot]);
                let bias = fq2_sub(fq2_mul(slope, q2x), q2y);
                scratch.lines[line_base + idx] = AffineLine { slope, bias };
            }
        }
    }

    indexed_products
        .iter()
        .map(|terms| eval_product_checked(terms, unique_g1, g2, range.clone(), &mut scratch))
        .collect()
}

/// Evaluate one product over a chunk that may contain infinity or fallback points.
fn eval_product_checked(
    terms: &[(usize, usize)],
    unique_g1: &[&[G1Affine]],
    g2: &[&[G2Affine]],
    range: std::ops::Range<usize>,
    scratch: &mut CheckedScratch,
) -> Fq12 {
    let m = range.len();
    if terms.is_empty() || m == 0 {
        return Fq12::one();
    }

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
        f = fq12_mul(&f, &Bn254::multi_miller_loop(fallback_p, fallback_q).0);
    }
    f
}

/// Choose a wave-balanced chunk count (multiple of `threads`) so every parallel wave fills
/// all workers while keeping chunk sizes in `[8, MAX_CHUNK]`.
fn choose_num_chunks(len: usize, threads: usize) -> usize {
    if len <= 16 || threads <= 1 {
        return len.div_ceil(MAX_CHUNK).max(1);
    }
    let min_chunks = len.div_ceil(MAX_CHUNK);
    let target = min_chunks.max(threads * 4);
    let max_chunks = (len / 8).max(1);
    if target <= max_chunks {
        target.div_ceil(threads) * threads
    } else if max_chunks >= threads {
        (max_chunks / threads) * threads
    } else {
        max_chunks
    }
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

    let threads = rayon::current_num_threads().max(1);
    let num_g2 = g2.len();
    let num_g1 = unique_g1.len();
    let num_products = indexed_products.len();

    // For small/medium rounds (`len <= threads * 16`), parallelize across both G2 vectors and
    // `(product, term, sub-range)` so all cores stay busy down to `len = 1`.
    if threads > 1 && len <= threads * 16 {
        if let Some(out) =
            miller_products_bn254_small(&unique_g1, g2, &indexed_products, len, threads)
        {
            #[cfg(test)]
            crate::ip::PREPARED_G2.with(|c| c.set(c.get() + num_g2 * len));
            return Ok(out);
        }
    }

    let num_chunks = choose_num_chunks(len, threads);
    let max_m = len.div_ceil(num_chunks);

    let miller = (0..num_chunks)
        .into_par_iter()
        .map_init(
            || FusedScratch::new(num_g2, num_g1, max_m),
            |scratch, chunk| {
                let start = chunk * len / num_chunks;
                let end = (chunk + 1) * len / num_chunks;
                let range = start..end;

                #[cfg(test)]
                crate::ip::PREPARED_G2.with(|c| c.set(c.get() + num_g2 * range.len()));

                if let Some(out) =
                    eval_chunk_fused(&unique_g1, g2, &indexed_products, range.clone(), scratch)
                {
                    out
                } else {
                    eval_chunk_checked(&unique_g1, g2, &indexed_products, range)
                }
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

/// Computes BN254 pairing products using batched-affine G2 prep and interleaved-CIOS multi-Miller loops.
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
        .map(|f| final_exponentiation_bn254(f).ok_or(Error::InvalidPairing))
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

        // Also test all-normal inputs across small/medium sizes to exercise `miller_products_bn254_small`.
        for len in [1, 2, 3, 4, 7, 8, 15, 16, 32, 64, 128] {
            let x: Vec<G1Affine> = (0..len)
                .map(|_| G1Projective::rand(&mut rng).into_affine())
                .collect();
            let y: Vec<G1Affine> = (0..len)
                .map(|_| G1Projective::rand(&mut rng).into_affine())
                .collect();
            let p: Vec<G2Affine> = (0..len)
                .map(|_| G2Projective::rand(&mut rng).into_affine())
                .collect();
            let q: Vec<G2Affine> = (0..len)
                .map(|_| G2Projective::rand(&mut rng).into_affine())
                .collect();
            let out = pairing_products_bn254(
                &[&p, &q],
                &[&[(&x, 0), (&y, 1)], &[(&x, 1)], &[(&y, 0)]],
            )
            .unwrap();
            assert_eq!(out[0], oracle(&[(&x, &p), (&y, &q)]), "normal len={len} prod=0");
            assert_eq!(out[1], oracle(&[(&x, &q)]), "normal len={len} prod=1");
            assert_eq!(out[2], oracle(&[(&y, &p)]), "normal len={len} prod=2");
        }
    }

    #[test]
    fn bn254_pairing_products_handles_y_zero_and_zero_denom_fallbacks() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xB254_E001);
        let g1_normal = G1Projective::rand(&mut rng).into_affine();
        let g2_normal = G2Projective::rand(&mut rng).into_affine();

        let g1_y_zero = G1Affine::new_unchecked(Fq::from(7u64), Fq::zero());
        let g1s = [g1_normal, g1_y_zero, g1_normal];
        let g2s = [g2_normal, g2_normal, G2Affine::new_unchecked(g2_normal.x, Fq2::zero())];

        let expected = oracle(&[(&g1s[..2], &g2s[..2])]);
        let actual = pairing_products_bn254(&[&g2s[..2]], &[&[(&g1s[..2], 0)]]).unwrap()[0];
        assert_eq!(actual, expected);

        let f_fast = miller_products_bn254(&[&g2s], &[&[(&g1s, 0)]]).unwrap()[0];
        let f_ref = Bn254::multi_miller_loop(g1s, g2s).0;
        assert_eq!(
            Bn254::final_exponentiation(ark_ec::pairing::MillerLoopOutput(f_fast)),
            Bn254::final_exponentiation(ark_ec::pairing::MillerLoopOutput(f_ref))
        );
    }
}
