//! Affine F128 folds for the Ligerito ladder (docs/affine-fold-f128.tex).
//!
//! The inner opening of the `FastAffine`/`SlimAffine` profiles, and so of
//! every recursion-tower proof. L0 comes in two layouts ([`AffineL0`]): a
//! dense table with a materialized basis, or a lane-major commitment whose
//! first rounds fold the lanes. It replaces the F256 fold challenges and the
//! coordinate split of [`super::extension`] with one F128 affine fold per
//! round:
//!
//! `f' = f_0 + α f_1 + β X f_1`, `W' = W_0 + r (W_0 + W_1)`.
//!
//! The prover sends the 2x3 grid `G[u][b] = <u, W_b>` for `u ∈ {f_0, f_1,
//! X f_1}`. The claim fixes `G[f_1][1]`, so five values go on the wire. The
//! folded message gains one coefficient per round. At a code switch the low
//! `2^c` coefficients are committed and the `k` overflow coefficients are
//! sent in the clear. Each committed table is native: a level removes `k`
//! variables, not `k - 1`.
//!
//! Layout: a level's table has `rows = 2^k` rows of `width` coefficients,
//! stored `f[row + rows * col]` (rows on the low bits, as `ligero_commit`
//! expects). The weight `W` keeps `2^c` columns for the whole level and is
//! zero on the overflow columns.

// NOTE: `FastAffine` is certified at 128-bit security for `m = 24..=44` (including `m = 37`) via
// upstream `scripts/affine_fold_params.py` Lemma 3.1. Per upstream's `docs/affine-fold-f128.tex`,
// Lemma 2 (subfield challenges) and the combined agreement-loss + OOD list-reduction accounting
// remain draft/open formalization items.

use std::{
    env::var,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};

use crate::{
    merkle::cap_layer,
    pcs::{
        ligerito::{
            AdditiveNttF128, Challenger, F128, Hash, LigeritoProfile, LigeroWitness, ProverConfig,
            RecursiveProof, VerifierConfig, build_eq_table, ceil_log2, eval_sk_at_vks,
            grind_and_sample_queries, induce_sumcheck_poly_auto_untruncated, ligero_commit,
            merkle_paths_for, next_s, verify_and_sample_queries, verify_level_opens,
        },
        ring_switch::{build_eq_scaled_parallel, build_eq_split},
    },
};

/// The affine opening's transcript domain label.
pub const LABEL: &[u8] = b"flock-ligerito-affine-f128-v0";

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq"
))]
mod avx2 {
    use core::arch::x86_64::_mm256_xor_si256;

    use flock_field::{
        F128,
        gf2_128::x86_64::{
            WideGhashX2, f128x2_broadcast, f128x2_loadu, f128x2_set, f128x2_storeu, ghash_mul_x2,
        },
    };

    use super::RoundCoefs;

    /// `dst[i] += scalar * src[i]` using 2-wide AVX2+VPCLMULQDQ.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn axpy_f128(dst: &mut [F128], src: &[F128], scalar: F128) {
        debug_assert_eq!(dst.len(), src.len());
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 2 <= n` bounds both `dst` and `src`.
        unsafe {
            let vs = f128x2_broadcast(scalar);
            while i + 2 <= n {
                let prod = ghash_mul_x2(f128x2_loadu(sp.add(i)), vs);
                let cur = f128x2_loadu(dp.add(i));
                f128x2_storeu(dp.add(i), _mm256_xor_si256(cur, prod));
                i += 2;
            }
            while i < n {
                *dst.get_unchecked_mut(i) += scalar * *src.get_unchecked(i);
                i += 1;
            }
        }
    }

    /// `Σ a[i] * b[i]` via 2x-unrolled `WideGhashX2` deferred reduction.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn dot_f128(a: &[F128], b: &[F128]) -> F128 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` and `i + 2 <= n` bound both slices.
        unsafe {
            let mut acc0 = WideGhashX2::zero();
            let mut acc1 = WideGhashX2::zero();
            while i + 4 <= n {
                acc0.mul_acc(f128x2_loadu(ap.add(i)), f128x2_loadu(bp.add(i)));
                acc1.mul_acc(f128x2_loadu(ap.add(i + 2)), f128x2_loadu(bp.add(i + 2)));
                i += 4;
            }
            if i + 2 <= n {
                acc0.mul_acc(f128x2_loadu(ap.add(i)), f128x2_loadu(bp.add(i)));
                i += 2;
            }
            let mut res = (acc0.fold() ^ acc1.fold()).reduce();
            while i < n {
                res += *a.get_unchecked(i) * *b.get_unchecked(i);
                i += 1;
            }
            res
        }
    }

    /// Four deferred-reduction inner products `Σ x[i] * b_k[i]` sharing one pass over `x`.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn dot4_f128(
        x: &[F128],
        b0: &[F128],
        b1: &[F128],
        b2: &[F128],
        b3: &[F128],
    ) -> [F128; 4] {
        let n = x.len();
        debug_assert_eq!(b0.len(), n);
        debug_assert_eq!(b1.len(), n);
        debug_assert_eq!(b2.len(), n);
        debug_assert_eq!(b3.len(), n);
        let xp = x.as_ptr();
        let p0 = b0.as_ptr();
        let p1 = b1.as_ptr();
        let p2 = b2.as_ptr();
        let p3 = b3.as_ptr();
        let mut i = 0usize;
        // SAFETY: `i + 2 <= n` bounds all five slices.
        unsafe {
            let mut a0 = WideGhashX2::zero();
            let mut a1 = WideGhashX2::zero();
            let mut a2 = WideGhashX2::zero();
            let mut a3 = WideGhashX2::zero();
            while i + 2 <= n {
                let xv = f128x2_loadu(xp.add(i));
                a0.mul_acc(xv, f128x2_loadu(p0.add(i)));
                a1.mul_acc(xv, f128x2_loadu(p1.add(i)));
                a2.mul_acc(xv, f128x2_loadu(p2.add(i)));
                a3.mul_acc(xv, f128x2_loadu(p3.add(i)));
                i += 2;
            }
            let mut out = [
                a0.fold().reduce(),
                a1.fold().reduce(),
                a2.fold().reduce(),
                a3.fold().reduce(),
            ];
            while i < n {
                let xv = *x.get_unchecked(i);
                out[0] += xv * *b0.get_unchecked(i);
                out[1] += xv * *b1.get_unchecked(i);
                out[2] += xv * *b2.get_unchecked(i);
                out[3] += xv * *b3.get_unchecked(i);
                i += 1;
            }
            out
        }
    }

    /// Evaluate 4 queries across a block of `num_chunks` contiguous `chunk`-element
    /// `q` chunks using a single L1-resident packed `tab0` buffer:
    /// `packed_tab0[(pair * 4 + u) * 2 .. +2] = tab0[q_u][2 * pair .. 2 * pair + 2]`,
    /// `packed_hi[c_rel * 4 + u] = tab1[q_u][hi1] * tab2[q_u][hi2]`.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn recompute_l0_group4_block(
        q_lane: &[F128],
        chunk: usize,
        chunk_start: usize,
        chunk_end: usize,
        packed_tab0: &[F128],
        tab1_4: [&[F128]; 4],
        tab2_4: [&[F128]; 4],
        c_mid: usize,
        mid_mask: usize,
        acc: &mut [F128; 4],
    ) {
        debug_assert!(chunk >= 4 && chunk.is_multiple_of(4));
        debug_assert_eq!(packed_tab0.len(), 4 * chunk);
        let pairs = chunk >> 1;
        let tp = packed_tab0.as_ptr();
        let qp_base = q_lane.as_ptr();
        for chunk_idx in chunk_start..chunk_end {
            // SAFETY: `chunk_idx < num_chunks` so `chunk_idx * chunk + chunk <= q_lane.len()`,
            // `pair < pairs` bounds `2 * pair + 1 < chunk` and `pair * 8 + 7 < 4 * chunk`,
            // and `hi1`, `hi2` are in bounds of `tab1_4`, `tab2_4`.
            unsafe {
                let qp = qp_base.add(chunk_idx * chunk);
                let mut a0 = WideGhashX2::zero();
                let mut a1 = WideGhashX2::zero();
                let mut a2 = WideGhashX2::zero();
                let mut a3 = WideGhashX2::zero();
                for pair in 0..pairs {
                    let xv = f128x2_loadu(qp.add(2 * pair));
                    let t_base = tp.add(pair * 8);
                    a0.mul_acc(xv, f128x2_loadu(t_base));
                    a1.mul_acc(xv, f128x2_loadu(t_base.add(2)));
                    a2.mul_acc(xv, f128x2_loadu(t_base.add(4)));
                    a3.mul_acc(xv, f128x2_loadu(t_base.add(6)));
                }
                let hi1 = chunk_idx & mid_mask;
                let hi2 = chunk_idx >> c_mid;
                let d0 = a0.fold().reduce();
                let d1 = a1.fold().reduce();
                let d2 = a2.fold().reduce();
                let d3 = a3.fold().reduce();
                acc[0] += d0 * (*tab1_4[0].get_unchecked(hi1) * *tab2_4[0].get_unchecked(hi2));
                acc[1] += d1 * (*tab1_4[1].get_unchecked(hi1) * *tab2_4[1].get_unchecked(hi2));
                acc[2] += d2 * (*tab1_4[2].get_unchecked(hi1) * *tab2_4[2].get_unchecked(hi2));
                acc[3] += d3 * (*tab1_4[3].get_unchecked(hi1) * *tab2_4[3].get_unchecked(hi2));
            }
        }
    }

    /// Interior loop of `fold_lane_pair` for indices `1..n` (pairs `(odd j, even e = j+1)`).
    /// Replaces 4 scalar F128 muls per pair with 2 `ghash_mul_x2` calls and 256-bit loads/stores.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn fold_lane_pair_interior(
        x0: &[F128],
        x1: &[F128],
        out: &mut [F128],
        rc: &RoundCoefs,
    ) {
        let n = out.len();
        debug_assert!(x0.len() >= n && x1.len() >= n);
        let x0p = x0.as_ptr();
        let x1p = x1.as_ptr();
        let op = out.as_mut_ptr();
        let mut j = 1usize;
        // SAFETY: `j + 1 < n` guarantees `j, j + 1 < n` and `e + (1 << tz) - 1 < n`
        // because `n` is a power of two and `e < n` is nonzero even.
        unsafe {
            let c_ab_a = f128x2_set(rc.alpha_beta, rc.alpha);
            while j + 1 < n {
                let e = j + 1;
                let tz = e.trailing_zeros() as usize;
                let far = e + (1usize << tz) - 1;
                let v_x0 = f128x2_loadu(x0p.add(j));
                let v_x1 = f128x2_loadu(x1p.add(j));
                let p_main = ghash_mul_x2(v_x1, c_ab_a);
                let v_shift = f128x2_set(
                    *x1.get_unchecked(j - 1),
                    *x1.get_unchecked(j) + *x1.get_unchecked(far),
                );
                let c_shift = f128x2_set(rc.beta, *rc.beta_p.get_unchecked(tz));
                let p_shift = ghash_mul_x2(v_shift, c_shift);
                let res = _mm256_xor_si256(_mm256_xor_si256(v_x0, p_main), p_shift);
                f128x2_storeu(op.add(j), res);
                j += 2;
            }
            if j < n {
                *out.get_unchecked_mut(j) = *x0.get_unchecked(j)
                    + rc.alpha_beta * *x1.get_unchecked(j)
                    + rc.beta * *x1.get_unchecked(j - 1);
            }
        }
    }

    /// Deferred-reduction chunk worker for `Level::grid`.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn grid_chunk(f: &[F128], w: &[F128], xf1: &[F128]) -> [F128; 6] {
        let pairs = xf1.len();
        debug_assert!(f.len() >= 2 * pairs && w.len() >= 2 * pairs);
        let mut q = 0usize;
        // SAFETY: `2 * (q + 1) + 1 < 2 * pairs` whenever `q + 2 <= pairs`.
        unsafe {
            let mut a0 = WideGhashX2::zero();
            let mut a1 = WideGhashX2::zero();
            let mut a2 = WideGhashX2::zero();
            let mut a3 = WideGhashX2::zero();
            let mut a4 = WideGhashX2::zero();
            let mut a5 = WideGhashX2::zero();
            let tp = xf1.as_ptr();
            while q + 2 <= pairs {
                let f0 = f128x2_set(*f.get_unchecked(2 * q), *f.get_unchecked(2 * q + 2));
                let f1 = f128x2_set(*f.get_unchecked(2 * q + 1), *f.get_unchecked(2 * q + 3));
                let w0 = f128x2_set(*w.get_unchecked(2 * q), *w.get_unchecked(2 * q + 2));
                let w1 = f128x2_set(*w.get_unchecked(2 * q + 1), *w.get_unchecked(2 * q + 3));
                let t = f128x2_loadu(tp.add(q));
                a0.mul_acc(f0, w0);
                a1.mul_acc(f0, w1);
                a2.mul_acc(f1, w0);
                a3.mul_acc(f1, w1);
                a4.mul_acc(t, w0);
                a5.mul_acc(t, w1);
                q += 2;
            }
            let mut out = [
                a0.fold().reduce(),
                a1.fold().reduce(),
                a2.fold().reduce(),
                a3.fold().reduce(),
                a4.fold().reduce(),
                a5.fold().reduce(),
            ];
            while q < pairs {
                let (f0, f1, t) = (
                    *f.get_unchecked(2 * q),
                    *f.get_unchecked(2 * q + 1),
                    *xf1.get_unchecked(q),
                );
                let (w0, w1) = (*w.get_unchecked(2 * q), *w.get_unchecked(2 * q + 1));
                out[0] += f0 * w0;
                out[1] += f0 * w1;
                out[2] += f1 * w0;
                out[3] += f1 * w1;
                out[4] += t * w0;
                out[5] += t * w1;
                q += 1;
            }
            out
        }
    }
}

/// Proof of the affine ladder. Every vector is in transcript order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AffineProof {
    /// L0 cap (`2^c₀` nodes at the schedule's cap depth).
    pub initial_cap: Vec<Hash>,
    /// Caps of the committed tables L1..L_r.
    pub recursive_caps: Vec<Vec<Hash>>,
    /// Opened rows + capped paths for L0..L_r (one entry per level).
    pub openings: Vec<RecursiveProof>,
    /// One grid per fold round: `[G00, G01, G10, G20, G21]` with `G[u][b]`,
    /// `u = 0, 1, 2` for `f_0, f_1, X f_1`. `G11 = v - G00` is implied.
    pub grids: Vec<[F128; 5]>,
    /// Per code switch (L0..L_{r-1}): the `k` overflow coefficients.
    pub overflows: Vec<Vec<F128>>,
    /// The final folded message, `2^{c_r} + k_r` coefficients.
    pub yr: Vec<F128>,
    pub ood_values: Vec<F128>,
    pub fold_grinding_nonces: Vec<u64>,
    pub claim_batch_grinding_nonces: Vec<u64>,
    pub consistency_batch_grinding_nonces: Vec<u64>,
    pub grinding_nonces: Vec<u64>,
}

impl AffineProof {
    pub fn size_bytes(&self) -> usize {
        const ELEM: usize = size_of::<F128>();
        let caps: usize =
            self.recursive_caps.iter().map(Vec::len).sum::<usize>() + self.initial_cap.len();
        let opened: usize = self
            .openings
            .iter()
            .map(|p| {
                p.opened_rows.iter().map(Vec::len).sum::<usize>() * ELEM + p.merkle_proof.len() * 32
            })
            .sum();
        let words = self.grids.len() * 5
            + self.overflows.iter().map(Vec::len).sum::<usize>()
            + self.yr.len()
            + self.ood_values.len();
        let nonces = self.fold_grinding_nonces.len()
            + self.claim_batch_grinding_nonces.len()
            + self.consistency_batch_grinding_nonces.len()
            + self.grinding_nonces.len();
        caps * 32 + opened + words * ELEM + nonces * 8
    }
}

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

/// Per-level `(k, c)`: level ℓ's table has `2^k` rows of `2^c` columns.
/// Level 0 is the L0 commitment; level ℓ+1's table is level ℓ's folded
/// message, so `k_{ℓ+1} + c_{ℓ+1} = c_ℓ`.
fn level_shapes(log_n: usize, initial_k: usize, recursive_ks: &[usize]) -> Vec<(usize, usize)> {
    assert!(initial_k >= 1 && log_n > initial_k);
    let mut out = vec![(initial_k, log_n - initial_k)];
    for &k in recursive_ks {
        let d = out.last().expect("nonempty").1;
        assert!(
            k >= 1 && d > k,
            "affine level needs c >= 1 (d = {d}, k = {k})"
        );
        out.push((k, d - k));
    }
    for &(k, c) in &out {
        // The overflow coefficients sit on X_{2^c + s}, s < k.
        assert!(
            k <= 1usize << c,
            "overflow k = {k} exceeds 2^c = {}",
            1usize << c
        );
    }
    out
}

/// The affine ladder for a split (F256) config: the same ks, rates and
/// queries per level, with native table shapes. Levels that no longer fit
/// (`c < 1` or `k > 2^c`) are dropped from the tail, since each native level
/// is one variable smaller than its split twin. `fold_grinding_bits` gives
/// the per-level fold grinding (docs/affine-fold-f128.tex, §Parameters).
/// At m32_fast the last native level has 8 columns, and
/// `scripts/affine_fold_params.py` finds no fold bound for two of its
/// rounds; use [`affine_ladder`] with three recursive levels there.
pub fn affine_configs(
    split: &ProverConfig,
    log_n: usize,
    fold_grinding_bits: &[usize],
) -> (ProverConfig, VerifierConfig) {
    let ks = native_ks(split, log_n, usize::MAX);
    let levels = ks.len() + 1;
    build_ladder(
        split,
        log_n,
        &ks,
        &split.log_inv_rates[..levels],
        &split.queries[..levels],
        fold_grinding_bits,
    )
}

/// Johnson radius slack of the Fast profile (`η` in the level TOMLs).
const LADDER_ETA: f64 = 0.02;

/// An affine ladder with its own rate schedule: `rates.len()` levels (L0
/// and `rates.len() - 1` recursive levels, the native ks of `split`), the
/// split config's grinding and OOD schedules, and Johnson query counts
/// recomputed for the new rates. Level ℓ takes the fewest queries `t` with
/// `t · log2(1/(√ρ + η)) + grinding_bits ≥ 128` after paying the fold's
/// agreement loss `t · log2(1 + k/(a n))`, `a = √ρ + η`.
pub fn affine_ladder(
    split: &ProverConfig,
    log_n: usize,
    rates: &[usize],
    fold_grinding_bits: &[usize],
) -> (ProverConfig, VerifierConfig) {
    let ks = native_ks(split, log_n, rates.len() - 1);
    assert_eq!(
        ks.len() + 1,
        rates.len(),
        "ladder deeper than the native shapes"
    );
    let shapes = level_shapes(log_n, split.initial_k, &ks);
    let queries: Vec<usize> = shapes
        .iter()
        .zip(rates)
        .enumerate()
        .map(|(li, (&(k, c), &rate))| {
            let a = (-(rate as f64)).exp2().sqrt() + LADDER_ETA;
            let per_query = -a.log2();
            let n = ((c + rate) as f64).exp2();
            let loss = (1.0 + k as f64 / (a * n)).log2();
            let need = 128.0 - split.grinding_bits[li] as f64;
            (need / (per_query - loss) - 1e-9).ceil() as usize
        })
        .collect();
    build_ladder(split, log_n, &ks, rates, &queries, fold_grinding_bits)
}

/// The registered affine ladders: `(base profile, log_n, initial_k) ->
/// (rates, fold grinding bits)`, each certified round by round by
/// `scripts/affine_fold_params.py` at 128-bit security (`eta = 0.02`,
/// Lemma 3.1 + `2/q` grid transport) on top of the base profile's config of
/// the same shape ([`super::LigeritoProfile::FastAffine`] -> `Fast`,
/// [`super::LigeritoProfile::SlimAffine`] -> `Slim`).
const AFFINE_LADDERS: &[((LigeritoProfile, usize, usize), &[usize], &[usize])] = &[
    ((LigeritoProfile::Fast, 17, 6), &[1, 5], &[4, 5]),
    ((LigeritoProfile::Fast, 18, 6), &[1, 3], &[4, 5]),
    ((LigeritoProfile::Fast, 19, 6), &[1, 3, 7], &[4, 5, 6]),
    ((LigeritoProfile::Fast, 20, 6), &[1, 3, 7], &[4, 5, 5]),
    ((LigeritoProfile::Fast, 21, 4), &[1, 3, 5, 7], &[4, 5, 5, 6]),
    ((LigeritoProfile::Fast, 22, 5), &[1, 3, 5, 7], &[4, 5, 5, 6]),
    ((LigeritoProfile::Fast, 23, 6), &[1, 3, 5, 7], &[4, 5, 5, 6]),
    ((LigeritoProfile::Fast, 24, 6), &[1, 3, 5, 7], &[4, 5, 5, 5]),
    ((LigeritoProfile::Fast, 25, 6), &[1, 3, 5, 7], &[4, 5, 5, 5]),
    (
        (LigeritoProfile::Fast, 26, 6),
        &[1, 3, 5, 7, 9],
        &[4, 5, 5, 5, 6],
    ),
    (
        (LigeritoProfile::Fast, 27, 6),
        &[1, 3, 5, 7, 9],
        &[4, 5, 5, 5, 6],
    ),
    (
        (LigeritoProfile::Fast, 28, 6),
        &[1, 3, 5, 7, 9],
        &[4, 5, 5, 5, 5],
    ),
    (
        (LigeritoProfile::Fast, 29, 6),
        &[1, 3, 5, 7, 9],
        &[4, 5, 5, 5, 5],
    ),
    (
        (LigeritoProfile::Fast, 30, 6),
        &[1, 3, 5, 7, 9, 11],
        &[4, 5, 5, 5, 5, 5],
    ),
    (
        (LigeritoProfile::Fast, 31, 6),
        &[1, 3, 5, 7, 9, 11],
        &[4, 5, 5, 5, 5, 5],
    ),
    (
        (LigeritoProfile::Fast, 32, 6),
        &[1, 3, 5, 7, 9, 11],
        &[4, 5, 5, 5, 5, 5],
    ),
    (
        (LigeritoProfile::Fast, 33, 6),
        &[1, 3, 5, 7, 9, 11],
        &[4, 5, 5, 5, 5, 5],
    ),
    (
        (LigeritoProfile::Fast, 34, 6),
        &[1, 3, 5, 7, 9, 11, 13],
        &[4, 5, 5, 5, 5, 5, 6],
    ),
    (
        (LigeritoProfile::Fast, 35, 6),
        &[1, 3, 5, 7, 9, 11, 13],
        &[4, 5, 5, 5, 5, 5, 6],
    ),
    (
        (LigeritoProfile::Fast, 36, 6),
        &[1, 3, 5, 7, 9, 11, 13],
        &[4, 5, 5, 5, 5, 5, 6],
    ),
    (
        (LigeritoProfile::Fast, 37, 6),
        &[1, 3, 5, 7, 9, 11, 13],
        &[4, 5, 5, 5, 5, 5, 6],
    ),
    ((LigeritoProfile::Slim, 22, 5), &[2, 4, 6, 8], &[4, 5, 5, 5]),
];

/// The configs of an affine profile at a shape, or an error if none is
/// registered.
pub fn affine_ladder_for(
    profile: LigeritoProfile,
    log_n: usize,
    initial_k: usize,
) -> Result<(ProverConfig, VerifierConfig), String> {
    let base = profile.base();
    let (_, rates, fold) = AFFINE_LADDERS
        .iter()
        .find(|(shape, _, _)| *shape == (base, log_n, initial_k))
        .ok_or_else(|| {
            format!(
                "no affine ladder registered for ({}, log_n={log_n}, initial_k={initial_k}); \
                 add one to AFFINE_LADDERS after running scripts/affine_fold_params.py",
                profile.as_str()
            )
        })?;
    let split = super::prover_config_for(log_n, initial_k, base)?;
    Ok(affine_ladder(&split, log_n, rates, fold))
}

/// The native recursive ks of `split`, at most `max_levels` of them.
fn native_ks(split: &ProverConfig, log_n: usize, max_levels: usize) -> Vec<usize> {
    let mut c = log_n - split.initial_k;
    let mut ks = Vec::new();
    for &k in split.recursive_ks.iter().take(max_levels) {
        if c <= k || k > 1usize << (c - k) {
            break;
        }
        c -= k;
        ks.push(k);
    }
    ks
}

fn build_ladder(
    split: &ProverConfig,
    log_n: usize,
    ks: &[usize],
    rates: &[usize],
    queries: &[usize],
    fold_grinding_bits: &[usize],
) -> (ProverConfig, VerifierConfig) {
    let levels = ks.len() + 1;
    assert!(
        levels >= 2,
        "affine ladder needs at least one recursive level"
    );
    assert!(fold_grinding_bits.len() >= levels);
    let cols = level_shapes(log_n, split.initial_k, ks)[1..]
        .iter()
        .map(|s| s.1)
        .collect();
    let cut = |v: &[usize]| v[..levels].to_vec();
    // The claim- and consistency-batch grindings depend on the level's own
    // rate (the Johnson list size) and query count (the consistency
    // degree), so they are computed for THIS ladder's levels rather than
    // copied from `split`, whose levels may sit at other rates (the Fast
    // schedule climbs +1 per level; the registered ladders climb +2).
    let (claim_batch, consistency_batch): (Vec<usize>, Vec<usize>) = (0..levels)
        .map(|li| {
            let (claim, _, consistency, ..) =
                super::algebraic_grinding_schedule(rates[li], Some(LADDER_ETA), queries[li]);
            (claim, consistency)
        })
        .unzip();
    let prover = ProverConfig {
        log_inv_rates: cut(rates),
        recursive_steps: ks.len(),
        initial_log_msg_cols: log_n - split.initial_k,
        initial_log_num_interleaved: split.initial_k,
        initial_k: split.initial_k,
        recursive_log_msg_cols: cols,
        recursive_ks: ks.to_vec(),
        queries: cut(queries),
        grinding_bits: cut(&split.grinding_bits),
        fold_grinding_bits: cut(fold_grinding_bits),
        claim_batch_grinding_bits: claim_batch,
        consistency_batch_grinding_bits: consistency_batch,
        ood_samples: cut(&split.ood_samples),
        merkle_hash: split.merkle_hash,
        stratified: vec![],
    }
    .with_default_stratified();
    let verifier = VerifierConfig {
        log_inv_rates: prover.log_inv_rates.clone(),
        recursive_steps: prover.recursive_steps,
        initial_log_msg_cols: prover.initial_log_msg_cols,
        initial_log_num_interleaved: prover.initial_log_num_interleaved,
        initial_k: prover.initial_k,
        recursive_log_msg_cols: prover.recursive_log_msg_cols.clone(),
        recursive_ks: prover.recursive_ks.clone(),
        queries: prover.queries.clone(),
        grinding_bits: prover.grinding_bits.clone(),
        fold_grinding_bits: prover.fold_grinding_bits.clone(),
        claim_batch_grinding_bits: prover.claim_batch_grinding_bits.clone(),
        consistency_batch_grinding_bits: prover.consistency_batch_grinding_bits.clone(),
        ood_samples: prover.ood_samples.clone(),
        merkle_hash: prover.merkle_hash,
        stratified: prover.stratified.clone(),
    };
    (prover, verifier)
}

// ---------------------------------------------------------------------------
// Novel-basis helpers
// ---------------------------------------------------------------------------

/// Prefix products `P_i = a_0 ⋯ a_{i-1}` of the novel-basis squaring
/// constants `a_i = W_{i+1}(v_{i+1}) / W_i(v_i)^2` for the standard basis
/// `v_i = x^i`. `P` has `dim + 1` entries.
pub fn carry_products(dim: usize) -> Vec<F128> {
    let mut w: Vec<F128> = (0..=dim).map(|i| F128::new(1u64 << i, 0)).collect();
    let mut c = Vec::with_capacity(dim + 1);
    for i in 0..=dim {
        let ci = w[i];
        c.push(ci);
        for wj in w.iter_mut() {
            *wj = *wj * (*wj + ci);
        }
    }
    // `t_at` relies on `P_0 = 1`.
    let mut p = vec![F128::ONE];
    for i in 0..dim {
        let a = c[i + 1] * (c[i] * c[i]).inv();
        p.push(p[i] * a);
    }
    p
}

/// `(T g)_m` for a message `g` of length `len` (the output has `len + 1`
/// coefficients): `P_{t(m-1)} g_{m-1} + P_{z(m)} g_{m + 2^{z(m)} - 1}`, with
/// `t` the trailing ones and `z` the trailing zeros. The second term is
/// present when its index is in range. `g(j)` reads coefficient `j`.
/// Since `P_0 = 1` and `t(m-1) = z(m)` for even `m`, this is `g_{m-1} +
/// g_m` for odd `m` and `P_{z(m)} (g_{m-1} + g_{m+2^{z(m)}-1})` for even
/// `m`: one multiplication per two coefficients.
#[inline(always)]
fn t_at(g: impl Fn(usize) -> F128, len: usize, m: usize, p: &[F128]) -> F128 {
    if m == 0 {
        return F128::ZERO;
    }
    let tz = m.trailing_zeros() as usize;
    let j = m + (1usize << tz) - 1;
    let sum = if j < len { g(m - 1) + g(j) } else { g(m - 1) };
    if tz == 0 { sum } else { p[tz] * sum }
}

/// `F_s(g) = <(X^s g)_{<2^c}, eq(z)>` for `s = 0..=max_s`, where `g` has
/// `2^c` coefficients and `z ∈ F^c` (LSB first). This is what the L0 grid
/// needs from each lane: the weight's column factor against `X^s` times the
/// row.
///
/// One top-down fold of `g` gives all of them. Split `g = g_L + Ŵ_{c-1} g_H`.
/// `X` raises a coefficient index by at most one, and coefficients at
/// `2^c` and above never flow back down, so
/// `F_s(g) = F'_s(g_L + z_{c-1}(g_L + g_H)) + z_{c-1} <B_s(g_L + g_H), eq(z')>`,
/// where `B_s(h)` is the overflow of `X^s h` past `2^{c-1}`. It depends only
/// on the top `s` coefficients of `h`. The cost is the fold (`2^c`
/// multiplications) plus `O(c · max_s^2)`, the same as computing `F_0` alone.
pub fn shifted_eq_functionals(g: &[F128], z: &[F128], max_s: usize, p: &[F128]) -> Vec<F128> {
    let c = z.len();
    assert_eq!(g.len(), 1usize << c);
    let mut cur = g.to_vec();
    let mut out = vec![F128::ZERO; max_s + 1];
    // The split identity needs `s <= 2^b`; the last few levels (at most
    // `2 max_s` coefficients) are finished by brute force.
    let mut b = c;
    while b > 0 && (1usize << (b - 1)) >= max_s.max(1) {
        b -= 1;
        let half = 1usize << b;
        let zb = z[b];
        let lo = half - max_s;
        let win: Vec<F128> = (lo..half).map(|j| cur[j] + cur[j + half]).collect();
        split_correction(win, b, z, p, &mut out);
        let (l, h) = cur.split_at(half);
        cur = l.iter().zip(h).map(|(&a, &hh)| a + zb * (a + hh)).collect();
    }
    let eq = build_eq_table(&z[..b]);
    let mut xs = cur;
    for o in out.iter_mut() {
        *o += xs
            .iter()
            .zip(&eq)
            .fold(F128::ZERO, |acc, (&a, &e)| acc + a * e);
        let len = xs.len();
        xs = (0..=len).map(|m| t_at(|j| xs[j], len, m, p)).collect();
    }
    out
}

/// The level-`b` term of [`shifted_eq_functionals`]: `win` holds the top
/// `max_s = out.len() - 1` coefficients of `g_L + g_H` (indices
/// `[2^b - max_s, 2^b)`; inputs below cannot reach `2^b` in `max_s` steps).
/// Adds `z_b <B_s, eq(z_0..z_{b-1})>` to `out[s]` for `s >= 1`.
fn split_correction(mut win: Vec<F128>, b: usize, z: &[F128], p: &[F128], out: &mut [F128]) {
    let max_s = out.len() - 1;
    let half = 1usize << b;
    debug_assert!(half >= max_s && win.len() == max_s);
    let lo = half - max_s;
    let low_eq: Vec<F128> = (0..max_s)
        .map(|j| {
            (0..b).fold(F128::ONE, |e, i| {
                e * if (j >> i) & 1 == 1 {
                    z[i]
                } else {
                    F128::ONE + z[i]
                }
            })
        })
        .collect();
    for s in 1..=max_s {
        let len = lo + win.len();
        let cur = &win;
        win = (lo..=len)
            .map(|m| {
                t_at(
                    |j| if j >= lo { cur[j - lo] } else { F128::ZERO },
                    len,
                    m,
                    p,
                )
            })
            .collect();
        // Overflow coefficient half + j (j < s) carries eq(z_0..z_{b-1}; j).
        let overflow =
            (half..lo + win.len()).fold(F128::ZERO, |acc, j| acc + win[j - lo] * low_eq[j - half]);
        out[s] += z[b] * overflow;
    }
}

/// [`shifted_eq_functionals`] for every live lane of a lane-major witness
/// (`witness[lane · d + col]`) and several column points, in one sweep.
/// The top `c - low_bits` column bits are folded in a single pass against
/// their eq table; the split corrections of those levels need only the
/// `max_s` coefficients below each block boundary, which are gathered
/// directly. The remaining `2^low_bits` vector goes through the recursion.
/// Returns `[term][lane][s]`; lanes `num_lanes..lanes` are zero.
#[allow(clippy::too_many_arguments)]
fn lane_statistics_fused(
    witness: &[F128],
    d: usize,
    lanes: usize,
    num_lanes: usize,
    points: &[&[F128]],
    max_s: usize,
    p: &[F128],
    low_bits: usize,
) -> Vec<Vec<Vec<F128>>> {
    let c = d.trailing_zeros() as usize;
    let low = c.min(low_bits.max(ceil_log2(max_s.max(1)) + 1));
    let blk = 1usize << low;
    let eq_tops: Vec<Vec<F128>> = points.iter().map(|z| build_eq_table(&z[low..])).collect();
    let n_h = 1usize << (c - low);
    const H_CHUNK: usize = 8;
    let terms = points.len();
    let zero = || vec![F128::ZERO; terms * blk];
    let per_lane: Vec<Vec<Vec<F128>>> = (0..num_lanes)
        .into_par_iter()
        .map(|lane| {
            let row = &witness[lane * d..(lane + 1) * d];
            let v = if num_lanes >= 16 || n_h <= H_CHUNK {
                let mut acc = zero();
                for h in 0..n_h {
                    let src = &row[h * blk..(h + 1) * blk];
                    for (t, eq_top) in eq_tops.iter().enumerate() {
                        let w = eq_top[h];
                        let dst = &mut acc[t * blk..(t + 1) * blk];
                        #[cfg(all(
                            target_arch = "x86_64",
                            target_feature = "avx2",
                            target_feature = "vpclmulqdq"
                        ))]
                        // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                        unsafe {
                            avx2::axpy_f128(dst, src, w);
                        }
                        #[cfg(not(all(
                            target_arch = "x86_64",
                            target_feature = "avx2",
                            target_feature = "vpclmulqdq"
                        )))]
                        for (a, &x) in dst.iter_mut().zip(src) {
                            *a += w * x;
                        }
                    }
                }
                acc
            } else {
                (0..n_h.div_ceil(H_CHUNK))
                    .into_par_iter()
                    .fold(zero, |mut acc, hc| {
                        for h in hc * H_CHUNK..((hc + 1) * H_CHUNK).min(n_h) {
                            let src = &row[h * blk..(h + 1) * blk];
                            for (t, eq_top) in eq_tops.iter().enumerate() {
                                let w = eq_top[h];
                                let dst = &mut acc[t * blk..(t + 1) * blk];
                                #[cfg(all(
                                    target_arch = "x86_64",
                                    target_feature = "avx2",
                                    target_feature = "vpclmulqdq"
                                ))]
                                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                                unsafe {
                                    avx2::axpy_f128(dst, src, w);
                                }
                                #[cfg(not(all(
                                    target_arch = "x86_64",
                                    target_feature = "avx2",
                                    target_feature = "vpclmulqdq"
                                )))]
                                for (a, &x) in dst.iter_mut().zip(src) {
                                    *a += w * x;
                                }
                            }
                        }
                        acc
                    })
                    .reduce(zero, |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    })
            };
            points
                .iter()
                .enumerate()
                .map(|(t, z)| {
                    let mut out = vec![F128::ZERO; max_s + 1];
                    if max_s > 0 {
                        for b in (low..c).rev() {
                            let half = 1usize << b;
                            let eq_above = build_eq_table(&z[b + 1..c]);
                            let win = (half - max_s..half)
                                .map(|j| {
                                    eq_above
                                        .iter()
                                        .enumerate()
                                        .fold(F128::ZERO, |acc, (h, &e)| {
                                            let base = h << (b + 1);
                                            acc + e * (row[base + j] + row[base + half + j])
                                        })
                                })
                                .collect();
                            split_correction(win, b, z, p, &mut out);
                        }
                    }
                    let tail =
                        shifted_eq_functionals(&v[t * blk..(t + 1) * blk], &z[..low], max_s, p);
                    for (o, x) in out.iter_mut().zip(tail) {
                        *o += x;
                    }
                    out
                })
                .collect()
        })
        .collect();
    (0..terms)
        .map(|t| {
            let mut stats: Vec<Vec<F128>> = per_lane.iter().map(|l| l[t].clone()).collect();
            stats.resize(lanes, vec![F128::ZERO; max_s + 1]);
            stats
        })
        .collect()
}

/// Largest subspace-polynomial index the cached tables cover.
const SUBSPACE_TABLE: usize = 48;

/// `(s_k(v_k), 1 / s_k(v_k))` for `k < SUBSPACE_TABLE`. The values do not
/// depend on the domain size, so one table serves every level.
fn subspace_constants() -> &'static (Vec<F128>, Vec<F128>) {
    static TABLE: std::sync::OnceLock<(Vec<F128>, Vec<F128>)> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let v = eval_sk_at_vks(SUBSPACE_TABLE);
        let inv = v.iter().map(|x| x.inv()).collect();
        (v, inv)
    })
}

/// Normalized subspace polynomials `Ŵ_0(x), …, Ŵ_{count-1}(x)`.
fn subspace_evals(x: F128, count: usize) -> Vec<F128> {
    assert!(count <= SUBSPACE_TABLE);
    let (sks_vks, inv) = subspace_constants();
    let mut w = Vec::with_capacity(count);
    let mut s = x;
    for k in 0..count {
        if k > 0 {
            s = next_s(s, sks_vks[k - 1]);
        }
        w.push(s * inv[k]);
    }
    w
}

/// Novel-basis evaluations over a precomputed slice of normalized subspace
/// evaluations `w = [Ŵ_0(x), …, Ŵ_{b-1}(x)]`.
fn novel_basis_evals_from_w(w: &[F128]) -> Vec<F128> {
    let mut tab = Vec::with_capacity(1usize << w.len());
    tab.push(F128::ONE);
    for &wb in w {
        let len = tab.len();
        for i in 0..len {
            let v = tab[i] * wb;
            tab.push(v);
        }
    }
    tab
}

/// Novel-basis evaluations `X_0(x), …, X_{len-1}(x)`, `X_j = Π_{b: j_b} Ŵ_b`.
fn novel_basis_evals(x: F128, len: usize) -> Vec<F128> {
    let bits = ceil_log2(len.max(1));
    let w = subspace_evals(x, bits);
    let mut tab = novel_basis_evals_from_w(&w);
    tab.truncate(len);
    tab
}

#[inline]
fn dot_f128_slice(a: &[F128], b: &[F128]) -> F128 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
    unsafe {
        avx2::dot_f128(a, b)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    {
        a.iter().zip(b).fold(F128::ZERO, |acc, (&x, &y)| acc + x * y)
    }
}

#[inline]
fn dot4_f128_slice(x: &[F128], b0: &[F128], b1: &[F128], b2: &[F128], b3: &[F128]) -> [F128; 4] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
    unsafe {
        avx2::dot4_f128(x, b0, b1, b2, b3)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    {
        let mut out = [F128::ZERO; 4];
        for i in 0..x.len() {
            let xv = x[i];
            out[0] += xv * b0[i];
            out[1] += xv * b1[i];
            out[2] += xv * b2[i];
            out[3] += xv * b3[i];
        }
        out
    }
}

/// Recompute the L0 queried codeword rows on demand from the lane-major
/// witness `q` (`q[lane * d .. (lane + 1) * d]`, `d = 2^c0`) at query indices
/// `queries`, using chunked L1-resident novel-basis evaluation (`< 8 MiB`
/// scratch across all ~148 queries).
fn recompute_l0_query_rows(
    q: &[F128],
    (k0, c0): (usize, usize),
    log_inv_rate: usize,
    num_lanes: usize,
    queries: &[usize],
) -> Vec<Vec<F128>> {
    if c0 >= 10 && queries.len() > 8 {
        let d = 1usize << c0;
        let mut live = num_lanes;
        if std::env::var_os("FLOCK_NTT_NO_SKIP").is_none() {
            while live > 0 && q[(live - 1) * d..live * d].iter().all(|w| w.is_zero()) {
                live -= 1;
            }
        }
        if live == 0 {
            return vec![vec![F128::ZERO; num_lanes]; queries.len()];
        }
        let ntt = AdditiveNttF128::standard(c0 + log_inv_rate);
        return ntt.eval_positions_from_lane_major(q, num_lanes, live, d, log_inv_rate, queries);
    }
    recompute_l0_query_rows_direct(q, (k0, c0), num_lanes, queries)
}

fn recompute_l0_query_rows_direct(
    q: &[F128],
    (k0, c0): (usize, usize),
    num_lanes: usize,
    queries: &[usize],
) -> Vec<Vec<F128>> {
    let d = 1usize << c0;
    debug_assert!(q.len() >= num_lanes * d && q.len() <= (1usize << k0) * d);
    debug_assert!(num_lanes <= (1usize << k0));
    if queries.is_empty() || num_lanes == 0 {
        return vec![vec![F128::ZERO; num_lanes]; queries.len()];
    }

    let mut live = num_lanes;
    if std::env::var_os("FLOCK_NTT_NO_SKIP").is_none() {
        while live > 0 && q[(live - 1) * d..live * d].iter().all(|w| w.is_zero()) {
            live -= 1;
        }
    }
    if live == 0 {
        return vec![vec![F128::ZERO; num_lanes]; queries.len()];
    }

    // `c_lo = 8` (`chunk = 256` words = 4 KiB): per 4-query group `packed_tab0`
    // is `16 KiB` (fits in 32 KiB L1d) and `32` chunks of `q` = `128 KiB`
    // (fits in private L2 across all query groups).
    let c_lo = 8.min(c0);
    let chunk = 1usize << c_lo;
    let c_rem = c0 - c_lo;
    let c_mid = 8.min(c_rem);
    let mid_mask = (1usize << c_mid) - 1;
    let num_chunks = 1usize << c_rem;

    let n_q = queries.len();
    let per_q_tabs: Vec<(Vec<F128>, Vec<F128>, Vec<F128>)> = queries
        .par_iter()
        .map(|&pos| {
            let x = query_point(pos);
            let w = subspace_evals(x, c0);
            (
                novel_basis_evals_from_w(&w[..c_lo]),
                novel_basis_evals_from_w(&w[c_lo..c_lo + c_mid]),
                novel_basis_evals_from_w(&w[c_lo + c_mid..]),
            )
        })
        .collect();
    let tab0: Vec<&[F128]> = per_q_tabs.iter().map(|t| t.0.as_slice()).collect();
    let tab1: Vec<&[F128]> = per_q_tabs.iter().map(|t| t.1.as_slice()).collect();
    let tab2: Vec<&[F128]> = per_q_tabs.iter().map(|t| t.2.as_slice()).collect();

    let n_groups = n_q / 4;
    let pairs = chunk >> 1;
    #[allow(unused_variables)]
    let packed_groups: Vec<Vec<F128>> = if pairs > 0 {
        (0..n_groups)
            .map(|g| {
                let qi = g * 4;
                let mut packed = vec![F128::ZERO; 4 * chunk];
                for pair in 0..pairs {
                    for u in 0..4 {
                        let dst = (pair * 4 + u) * 2;
                        packed[dst] = tab0[qi + u][2 * pair];
                        packed[dst + 1] = tab0[qi + u][2 * pair + 1];
                    }
                }
                packed
            })
            .collect()
    } else {
        Vec::new()
    };

    // Trim trailing zero words on the last live lane so partial lanes skip dead chunks.
    let last_lane_nz_chunks = {
        let last = &q[(live - 1) * d..live * d];
        let mut nz = d;
        while nz > 0 && last[nz - 1].is_zero() {
            nz -= 1;
        }
        nz.div_ceil(chunk)
    };

    const CHUNKS_PER_BLOCK: usize = 32;
    let threads = rayon::current_num_threads().max(1);
    let target_tasks = (8 * threads).max(live);
    let splits_per_lane = target_tasks.div_ceil(live).min(num_chunks).max(1);
    let chunks_per_task = num_chunks
        .div_ceil(splits_per_lane)
        .next_multiple_of(CHUNKS_PER_BLOCK.min(num_chunks));
    let tasks_per_lane = num_chunks.div_ceil(chunks_per_task);
    let total_tasks = live * tasks_per_lane;

    let partials: Vec<Vec<F128>> = (0..total_tasks)
        .into_par_iter()
        .map(|task_id| {
            let lane = task_id / tasks_per_lane;
            let block = task_id % tasks_per_lane;
            let lane_chunks = if lane + 1 == live {
                last_lane_nz_chunks
            } else {
                num_chunks
            };
            let chunk_start = block * chunks_per_task;
            let chunk_end = (chunk_start + chunks_per_task).min(lane_chunks);
            let mut acc = vec![F128::ZERO; n_q];
            if chunk_start >= chunk_end {
                return acc;
            }
            let q_lane = &q[lane * d..(lane + 1) * d];

            let mut blk_start = chunk_start;
            while blk_start < chunk_end {
                let blk_end = (blk_start + CHUNKS_PER_BLOCK).min(chunk_end);
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                if chunk >= 4 {
                    for g in 0..n_groups {
                        let qi = g * 4;
                        let mut g_acc = [F128::ZERO; 4];
                        // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq; bounds hold by construction.
                        unsafe {
                            avx2::recompute_l0_group4_block(
                                q_lane,
                                chunk,
                                blk_start,
                                blk_end,
                                &packed_groups[g],
                                [tab1[qi], tab1[qi + 1], tab1[qi + 2], tab1[qi + 3]],
                                [tab2[qi], tab2[qi + 1], tab2[qi + 2], tab2[qi + 3]],
                                c_mid,
                                mid_mask,
                                &mut g_acc,
                            );
                        }
                        for u in 0..4 {
                            acc[qi + u] += g_acc[u];
                        }
                    }
                    for chunk_idx in blk_start..blk_end {
                        let q_chunk = &q_lane[chunk_idx * chunk..(chunk_idx + 1) * chunk];
                        let hi1 = chunk_idx & mid_mask;
                        let hi2 = chunk_idx >> c_mid;
                        for qi in (n_groups * 4)..n_q {
                            let dot = dot_f128_slice(q_chunk, tab0[qi]);
                            acc[qi] += dot * (tab1[qi][hi1] * tab2[qi][hi2]);
                        }
                    }
                    blk_start = blk_end;
                    continue;
                }
                for chunk_idx in blk_start..blk_end {
                    let q_chunk = &q_lane[chunk_idx * chunk..(chunk_idx + 1) * chunk];
                    let hi1 = chunk_idx & mid_mask;
                    let hi2 = chunk_idx >> c_mid;
                    let mut qi = 0usize;
                    while qi + 4 <= n_q {
                        let dots = dot4_f128_slice(
                            q_chunk,
                            tab0[qi],
                            tab0[qi + 1],
                            tab0[qi + 2],
                            tab0[qi + 3],
                        );
                        for u in 0..4 {
                            let qj = qi + u;
                            acc[qj] += dots[u] * (tab1[qj][hi1] * tab2[qj][hi2]);
                        }
                        qi += 4;
                    }
                    while qi < n_q {
                        let dot = dot_f128_slice(q_chunk, tab0[qi]);
                        acc[qi] += dot * (tab1[qi][hi1] * tab2[qi][hi2]);
                        qi += 1;
                    }
                }
                blk_start = blk_end;
            }
            acc
        })
        .collect();

    let mut rows = vec![vec![F128::ZERO; num_lanes]; n_q];
    for lane in 0..live {
        for block in 0..tasks_per_lane {
            let p = &partials[lane * tasks_per_lane + block];
            for (row, &val) in rows.iter_mut().zip(p.iter()) {
                row[lane] += val;
            }
        }
    }
    rows
}

/// The fold weights `ω_i(x) = Π_j (α_j + β_j x)^{i_j}` of one level's
/// `2^k` rows (round `j` binds row bit `j`).
fn row_weights(gammas: &[(F128, F128)], x: F128) -> Vec<F128> {
    let mut tab = vec![F128::ONE];
    for &(alpha, beta) in gammas {
        let g = alpha + beta * x;
        let ext: Vec<F128> = tab.iter().map(|&t| t * g).collect();
        tab.extend(ext);
    }
    tab
}

fn query_point(q: usize) -> F128 {
    F128::new(q as u64, 0)
}

/// The value the committed low part `f'_lo` must take at the query point:
/// `Σ_i ω_i(x) leaf_i − Σ_s τ_s X_{2^c + s}(x)`. With no overflow it is
/// `Enc(f')(x)` itself.
fn consistency_value(
    row: &[F128],
    q: usize,
    gammas: &[(F128, F128)],
    overflow: &[F128],
    log_cols: usize,
) -> F128 {
    let x = query_point(q);
    let omega = row_weights(gammas, x);
    debug_assert!(row.len() <= omega.len(), "dead lanes are zero and omitted");
    let folded = row
        .iter()
        .zip(&omega)
        .fold(F128::ZERO, |acc, (&v, &w)| acc + v * w);
    if overflow.is_empty() {
        return folded;
    }
    // X_{2^c + s}(x) = Ŵ_c(x) · X_s(x) for s < k <= 2^c.
    let w = subspace_evals(x, log_cols + 1);
    let low = novel_basis_evals(x, overflow.len());
    let tail = overflow
        .iter()
        .zip(&low)
        .fold(F128::ZERO, |acc, (&t, &b)| acc + t * b);
    folded + w[log_cols] * tail
}

// ---------------------------------------------------------------------------
// Prover state
// ---------------------------------------------------------------------------

const PAR_MIN: usize = 1 << 12;

struct Level {
    f: Vec<F128>,
    rows: usize,
    width: usize,
    w: Vec<F128>,
    claim: F128,
}

impl Drop for Level {
    fn drop(&mut self) {
        if self.f.capacity() > 0 {
            crate::scratch::give_f128(std::mem::take(&mut self.f));
        }
        if self.w.capacity() > 0 {
            crate::scratch::give_f128(std::mem::take(&mut self.w));
        }
    }
}

impl Level {
    fn new(f: Vec<F128>, w: Vec<F128>, log_rows: usize, claim: F128) -> Self {
        let rows = 1usize << log_rows;
        assert_eq!(f.len(), w.len());
        assert!(f.len().is_power_of_two() && f.len() >= rows);
        let width = f.len() / rows;
        Self {
            f,
            rows,
            width,
            w,
            claim,
        }
    }

    /// `W += β B`, `v += β e`.
    fn add_weight(&mut self, basis: &[F128], beta: F128, value: F128) {
        assert_eq!(basis.len(), self.w.len());
        let chunk = PAR_MIN.min(self.w.len()).max(1);
        self.w
            .par_chunks_mut(chunk)
            .zip(basis.par_chunks(chunk))
            .for_each(|(dst, src)| {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                unsafe {
                    avx2::axpy_f128(dst, src, beta);
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                )))]
                for (d, &b) in dst.iter_mut().zip(src) {
                    *d += beta * b;
                }
            });
        self.claim += beta * value;
    }

    fn dot(&self, basis: &[F128]) -> F128 {
        let live = self.w.len();
        let chunk = PAR_MIN.min(live).max(1);
        self.f[..live]
            .par_chunks(chunk)
            .zip(basis.par_chunks(chunk))
            .map(|(fc, bc)| {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                unsafe {
                    avx2::dot_f128(fc, bc)
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                )))]
                fc.iter()
                    .zip(bc)
                    .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b)
            })
            .reduce(|| F128::ZERO, |a, b| a + b)
    }

    /// `<f, eq(z)>` from the eq tensor's factors, without the full table.
    fn dot_eq(&self, eq: &EqFactors) -> F128 {
        assert_eq!(eq.len(), self.w.len());
        self.f[..eq.len()]
            .par_chunks(eq.lo.len())
            .zip(eq.hi.par_iter())
            .map(|(block, &h)| {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                let inner = unsafe { avx2::dot_f128(block, &eq.lo) };
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                )))]
                let inner = block
                    .iter()
                    .zip(&eq.lo)
                    .fold(F128::ZERO, |acc, (&a, &l)| acc + a * l);
                h * inner
            })
            .reduce(|| F128::ZERO, |a, b| a + b)
    }

    /// [`Self::add_weight`] for `basis = eq(z)`, from its factors.
    fn add_eq_weight(&mut self, eq: &EqFactors, beta: F128, value: F128) {
        assert_eq!(eq.len(), self.w.len());
        self.w
            .par_chunks_mut(eq.lo.len())
            .zip(eq.hi.par_iter())
            .for_each(|(block, &h)| {
                let bh = beta * h;
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                unsafe {
                    avx2::axpy_f128(block, &eq.lo, bh);
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                )))]
                for (dst, &l) in block.iter_mut().zip(&eq.lo) {
                    *dst += bh * l;
                }
            });
        self.claim += beta * value;
    }

    /// `X f_1` for every row pair: `half * (width + 1)` coefficients.
    fn shifted_odd_rows(&self, p: &[F128]) -> Vec<F128> {
        let half = self.rows / 2;
        let width = self.width;
        let total = half * (width + 1);
        let f = &self.f;
        let mut out = crate::scratch::take_f128(total);
        out.par_chunks_mut(PAR_MIN)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let base = ci * PAR_MIN;
                for (i, slot) in chunk.iter_mut().enumerate() {
                    let q = base + i;
                    let (m, col) = (q % half, q / half);
                    *slot = t_at(|j| f[2 * (m + half * j) + 1], width, col, p);
                }
            });
        out
    }

    /// The 2x3 grid `[G00, G01, G10, G11, G20, G21]` against `X f_1`.
    fn grid(&self, xf1: &[F128]) -> [F128; 6] {
        let live = self.w.len() / 2;
        let (f, w) = (&self.f, &self.w);
        let chunk = PAR_MIN.min(live).max(1);
        (0..live.div_ceil(chunk))
            .into_par_iter()
            .map(|ci| {
                let lo = ci * chunk;
                let hi = (lo + chunk).min(live);
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                unsafe {
                    avx2::grid_chunk(&f[2 * lo..2 * hi], &w[2 * lo..2 * hi], &xf1[lo..hi])
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                )))]
                {
                    let mut acc = [F128::ZERO; 6];
                    for q in lo..hi {
                        let (f0, f1, t) = (f[2 * q], f[2 * q + 1], xf1[q]);
                        let (w0, w1) = (w[2 * q], w[2 * q + 1]);
                        acc[0] += f0 * w0;
                        acc[1] += f0 * w1;
                        acc[2] += f1 * w0;
                        acc[3] += f1 * w1;
                        acc[4] += t * w0;
                        acc[5] += t * w1;
                    }
                    acc
                }
            })
            .reduce(
                || [F128::ZERO; 6],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            )
    }

    /// Fold one round in place of `xf1`, which becomes the new table.
    fn fold(&mut self, mut xf1: Vec<F128>, grid: &[F128; 6], alpha: F128, beta: F128, r: F128) {
        let half = self.rows / 2;
        let base_len = half * self.width;
        let f = &self.f;
        xf1.as_mut_slice()
            .into_par_iter()
            .enumerate()
            .with_min_len(PAR_MIN)
            .for_each(|(q, t)| {
                let base = if q < base_len {
                    f[2 * q] + alpha * f[2 * q + 1]
                } else {
                    F128::ZERO
                };
                *t = base + beta * *t;
            });
        let w = &self.w;
        let half_w = w.len() / 2;
        let mut next_w = crate::scratch::take_f128(half_w);
        next_w
            .par_chunks_mut(PAR_MIN)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let base = ci * PAR_MIN;
                for (i, slot) in chunk.iter_mut().enumerate() {
                    let q = base + i;
                    *slot = w[2 * q] + r * (w[2 * q] + w[2 * q + 1]);
                }
            });
        self.claim = fold_claim(grid, alpha, beta, r);
        let old_f = std::mem::replace(&mut self.f, xf1);
        let old_w = std::mem::replace(&mut self.w, next_w);
        crate::scratch::give_f128(old_f);
        crate::scratch::give_f128(old_w);
        self.rows = half;
        self.width += 1;
    }
}

/// `eq(z)` as its low and high tensor factors: `eq(z)[i] = lo[i mod
/// 2^{n_lo}] · hi[i >> n_lo]`, with `n_lo` about half of `z`.
struct EqFactors {
    lo: Vec<F128>,
    hi: Vec<F128>,
}

impl EqFactors {
    fn new(z: &[F128]) -> Self {
        let (lo, hi) = build_eq_split(z, z.len().div_ceil(2));
        Self { lo, hi }
    }

    fn len(&self) -> usize {
        self.lo.len() * self.hi.len()
    }
}

/// `v' = Σ_{u,b} a_u e_b G[u][b]`, `a = (1, α, β)`, `e = (1 + r, r)`.
pub fn fold_claim(g: &[F128; 6], alpha: F128, beta: F128, r: F128) -> F128 {
    let e0 = F128::ONE + r;
    let pair = |x: F128, y: F128| e0 * x + r * y;
    pair(g[0], g[1]) + alpha * pair(g[2], g[3]) + beta * pair(g[4], g[5])
}

struct Commitment<'a> {
    mat: &'a [F128],
    tree: &'a [Hash],
    block_len: usize,
    lanes: usize,
}

impl Commitment<'_> {
    fn row(&self, q: usize) -> &[F128] {
        &self.mat[q * self.lanes..(q + 1) * self.lanes]
    }
}

fn view(w: &LigeroWitness) -> Commitment<'_> {
    Commitment {
        mat: &w.mat,
        tree: &w.tree,
        block_len: w.block_len,
        lanes: w.num_interleaved,
    }
}

// ---------------------------------------------------------------------------
// Prover
// ---------------------------------------------------------------------------

/// The L0 input of the affine ladder.
pub enum AffineL0 {
    /// LSB-lane layout (`ligero_commit`): `witness[col · 2^k0 + lane]`, with a
    /// dense basis in the same layout.
    Dense {
        witness: Vec<F128>,
        basis: Vec<F128>,
    },
    /// Lane-major integer-lane commit (`commit_lane_major`):
    /// `witness[lane · 2^c0 + col]`, lanes `>= num_lanes` zero. The basis is
    /// `gamma · eq(point, ·)` in the same index order, never materialized.
    /// `seeded_stats`, when given, are the per-lane `<lane, eq(point_lo)>`.
    ///
    /// The L0 OOD points reuse `point_lo` (the column coordinates) and draw
    /// only the row coordinates, so every L0 term has the same per-lane
    /// statistics. This keeps the OOD bound only if `point_lo` is sampled
    /// uniformly after the L0 commitment: the list of codewords is fixed by
    /// the commitment, and two distinct list members then differ at
    /// `(point_lo, z_hi)` except with probability `log_n / |F|`, as for a
    /// fresh point.
    Lanes {
        witness: Vec<F128>,
        point: Vec<F128>,
        gamma: F128,
        seeded_stats: Option<Vec<F128>>,
        num_lanes: usize,
    },
}

/// Prove `Σ_x witness[x] · basis[x] = target` against an L0 commitment of
/// `witness` built by `ligero_commit(witness, log_n - initial_k, initial_k,
/// log_inv_rates[0], …)`. `config` must be an affine ladder
/// ([`affine_configs`]).
pub fn prove_affine<Ch: Challenger>(
    config: &ProverConfig,
    witness: Vec<F128>,
    basis: Vec<F128>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    challenger: &mut Ch,
) -> AffineProof {
    prove_affine_l0(
        config,
        AffineL0::Dense { witness, basis },
        target,
        l0_codeword,
        l0_tree,
        challenger,
    )
}

/// [`prove_affine`] for either L0 layout ([`AffineL0`]).
pub fn prove_affine_l0<Ch: Challenger>(
    config: &ProverConfig,
    l0: AffineL0,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    challenger: &mut Ch,
) -> AffineProof {
    let log_n = config.initial_k + config.initial_log_msg_cols;
    match &l0 {
        AffineL0::Dense { witness, .. } => {
            assert_eq!(witness.len(), 1usize << log_n);
        }
        AffineL0::Lanes {
            witness, num_lanes, ..
        } => {
            let d = 1usize << config.initial_log_msg_cols;
            assert!(
                witness.len() >= num_lanes * d
                    && witness.len() <= (1usize << log_n)
                    && witness.len().is_multiple_of(d),
                "affine L0 witness length {} invalid for num_lanes={num_lanes}, d={d}",
                witness.len()
            );
        }
    }
    let r = config.recursive_steps;
    let shapes = level_shapes(log_n, config.initial_k, &config.recursive_ks);
    assert_eq!(
        config.recursive_log_msg_cols,
        shapes[1..].iter().map(|s| s.1).collect::<Vec<_>>()
    );
    config
        .validate_stratified()
        .expect("stratified schedules invalid (affine prover)");
    let strat = |level: usize| &config.stratified[level];
    let claim_bits = |level: usize| config.claim_batch_grinding_bits[level] as u32;
    let consistency_bits = |level: usize| config.consistency_batch_grinding_bits[level] as u32;

    let trace = var("LIG_PROVE_TRACE").is_ok();
    let t_total = Instant::now();
    let (mut t_ood, mut t_folds, mut t_commits, mut t_grind, mut t_opens, mut t_induce) = (
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
    );

    challenger.observe_label(LABEL);
    challenger.observe_f128(target);
    let block_len_0 = 1usize << (shapes[0].1 + config.log_inv_rates[0]);
    let lanes_0 = match &l0 {
        AffineL0::Dense { .. } => 1usize << shapes[0].0,
        AffineL0::Lanes { num_lanes, .. } => *num_lanes,
    };
    let streamed_l0 = match &l0 {
        AffineL0::Dense { .. } => {
            assert_eq!(l0_codeword.len(), block_len_0 * lanes_0);
            false
        }
        AffineL0::Lanes { .. } => {
            if l0_codeword.is_empty() {
                true
            } else {
                assert_eq!(l0_codeword.len(), block_len_0 * lanes_0);
                false
            }
        }
    };
    let initial_cap = cap_layer(l0_tree, block_len_0, strat(0).cap_depth()).to_vec();
    challenger.observe_bytes(initial_cap.as_flattened());

    let p = carry_products(log_n + 1);
    let mut proof = AffineProof {
        initial_cap,
        recursive_caps: Vec::new(),
        openings: Vec::new(),
        grids: Vec::new(),
        overflows: Vec::new(),
        yr: Vec::new(),
        ood_values: Vec::new(),
        fold_grinding_nonces: Vec::new(),
        claim_batch_grinding_nonces: Vec::new(),
        consistency_batch_grinding_nonces: Vec::new(),
        grinding_nonces: Vec::new(),
    };

    let t = Instant::now();
    let mut deferred_l0_witness: Option<Vec<F128>> = None;
    let (mut level, mut l0_gammas) = match l0 {
        AffineL0::Dense { witness, basis } => {
            let mut level = Level::new(witness, basis, shapes[0].0, target);
            for _ in 0..config.ood_samples[0] {
                let z = challenger.sample_f128_vec(log_n);
                let eq_z = EqFactors::new(&z);
                let y = level.dot_eq(&eq_z);
                challenger.observe_f128(y);
                proof.ood_values.push(y);
                let (nonce, beta) = challenger.grind_pow_and_sample_f128(claim_bits(0));
                proof.claim_batch_grinding_nonces.push(nonce);
                level.add_eq_weight(&eq_z, beta, y);
            }
            t_ood += t.elapsed();
            (level, None)
        }
        AffineL0::Lanes {
            witness,
            point,
            gamma,
            seeded_stats,
            num_lanes,
        } => {
            let (level, gammas) = lane_rounds(
                config,
                &witness,
                shapes[0],
                num_lanes,
                (point, gamma, seeded_stats),
                target,
                &p,
                &mut proof,
                challenger,
                trace,
            );
            if streamed_l0 {
                deferred_l0_witness = Some(witness);
            } else {
                crate::scratch::give_f128_persistent(witness);
            }
            t_folds += t.elapsed();
            (level, Some(gammas))
        }
    };

    // Hold only the immediately preceding level's commitment (used once for
    // query opening), dropping earlier levels immediately so their codeword
    // buffers return to `crate::scratch` without stacking up across the ladder.
    let mut prev_committed: Option<LigeroWitness> = None;
    for li in 0..=r {
        let (k, c) = shapes[li];
        let t = Instant::now();
        let mut gammas = l0_gammas.take().unwrap_or_default();
        if gammas.is_empty() {
            assert_eq!(level.rows, 1usize << k);
            assert_eq!(level.width, 1usize << c);
        }
        while gammas.len() < k {
            let xf1 = level.shifted_odd_rows(&p);
            let g = level.grid(&xf1);
            debug_assert_eq!(g[0] + g[3], level.claim, "grid must split the claim");
            let sent = [g[0], g[1], g[2], g[4], g[5]];
            challenger.observe_f128_slice(&sent);
            proof.grids.push(sent);
            let (nonce, ch) =
                challenger.grind_pow_and_sample_f128_vec(config.fold_grinding_bits[li] as u32, 3);
            proof.fold_grinding_nonces.push(nonce);
            let (alpha, beta, rr) = (ch[0], ch[1], ch[2]);
            level.fold(xf1, &g, alpha, beta, rr);
            gammas.push((alpha, beta));
        }
        t_folds += t.elapsed();
        let prev = if li == 0 {
            Commitment {
                mat: l0_codeword,
                tree: l0_tree,
                block_len: block_len_0,
                lanes: lanes_0,
            }
        } else {
            view(prev_committed.as_ref().expect("previous level committed"))
        };

        if li == r {
            proof.yr = level.f.to_vec();
            challenger.observe_f128_slice(&proof.yr);
            let t = Instant::now();
            let (nonce, queries) = grind_and_sample_queries(
                challenger,
                config.grinding_bits[li] as u32,
                prev.block_len,
                config.queries[li],
                strat(li),
            );
            proof.grinding_nonces.push(nonce);
            t_grind += t.elapsed();
            let t = Instant::now();
            let opened_rows = if li == 0 && streamed_l0 {
                let w = deferred_l0_witness
                    .take()
                    .expect("deferred L0 witness missing for streamed L0 query opening");
                let rows = recompute_l0_query_rows(
                    &w,
                    shapes[0],
                    config.log_inv_rates[0],
                    lanes_0,
                    &queries,
                );
                crate::scratch::give_f128_persistent(w);
                rows
            } else {
                queries.iter().map(|&q| prev.row(q).to_vec()).collect()
            };
            proof.openings.push(RecursiveProof {
                opened_rows,
                merkle_proof: merkle_paths_for(prev.tree, prev.block_len, &queries, strat(li)),
            });
            t_opens += t.elapsed();
            break;
        }

        // Code switch: commit the low 2^c coefficients, send the overflow.
        let mut f = std::mem::take(&mut level.f);
        let overflow = f.split_off(1usize << c);
        challenger.observe_f128_slice(&overflow);
        let (k_next, c_next) = shapes[li + 1];
        let rate = config.log_inv_rates[li + 1];
        let t = Instant::now();
        let ntt = AdditiveNttF128::standard(c_next + rate);
        let next = ligero_commit(&f, c_next, k_next, rate, &ntt, config.merkle_hash);
        t_commits += t.elapsed();
        let cap = next.cap(strat(li + 1).cap_depth()).to_vec();
        challenger.observe_bytes(cap.as_flattened());
        proof.recursive_caps.push(cap);
        let w = std::mem::take(&mut level.w);
        level = Level::new(f, w, k_next, level.claim);

        let t = Instant::now();
        for _ in 0..config.ood_samples[li + 1] {
            let z = challenger.sample_f128_vec(c);
            let eq_z = EqFactors::new(&z);
            let y = level.dot_eq(&eq_z);
            challenger.observe_f128(y);
            proof.ood_values.push(y);
            let (nonce, beta) = challenger.grind_pow_and_sample_f128(claim_bits(li + 1));
            proof.claim_batch_grinding_nonces.push(nonce);
            level.add_eq_weight(&eq_z, beta, y);
        }
        t_ood += t.elapsed();

        let t = Instant::now();
        let (nonce, queries) = grind_and_sample_queries(
            challenger,
            config.grinding_bits[li] as u32,
            prev.block_len,
            config.queries[li],
            strat(li),
        );
        proof.grinding_nonces.push(nonce);
        let (nonce, alpha) = challenger
            .grind_pow_and_sample_f128_vec(consistency_bits(li), ceil_log2(config.queries[li]));
        proof.consistency_batch_grinding_nonces.push(nonce);
        t_grind += t.elapsed();
        let t = Instant::now();
        let opened_rows: Vec<Vec<F128>> = if li == 0 && streamed_l0 {
            let w = deferred_l0_witness
                .take()
                .expect("deferred L0 witness missing for streamed L0 query opening");
            let rows = recompute_l0_query_rows(
                &w,
                shapes[0],
                config.log_inv_rates[0],
                lanes_0,
                &queries,
            );
            crate::scratch::give_f128_persistent(w);
            rows
        } else {
            queries.iter().map(|&q| prev.row(q).to_vec()).collect()
        };
        proof.openings.push(RecursiveProof {
            merkle_proof: merkle_paths_for(prev.tree, prev.block_len, &queries, strat(li)),
            opened_rows,
        });
        t_opens += t.elapsed();
        // `prev` is no longer borrowed; release the prior level's witness
        // (returning its codeword matrix to the scratch pool) before `induce`.
        prev_committed = Some(next);
        let t = Instant::now();
        let rows = &proof.openings.last().expect("just pushed").opened_rows;
        let ti = Instant::now();
        let enforced = batched_consistency(rows, &queries, &gammas, &overflow, c, &alpha);
        let t_enf = ti.elapsed();
        let (basis, basis_len, _) = induce_sumcheck_poly_auto_untruncated(
            c,
            config.log_inv_rates[li],
            &eval_sk_at_vks(c),
            &vec![Vec::new(); queries.len()],
            &[],
            &queries,
            &alpha,
        );
        debug_assert_eq!(
            level.dot(&basis[..basis_len]),
            enforced,
            "consistency claim must hold"
        );
        let (nonce, beta) = challenger.grind_pow_and_sample_f128(claim_bits(li + 1));
        proof.claim_batch_grinding_nonces.push(nonce);
        level.add_weight(&basis[..basis_len], beta, enforced);
        crate::scratch::give_f128(basis);
        if trace {
            eprintln!(
                "  induce L{li}: enforced {:.2} ms, basis+glue {:.2} ms",
                t_enf.as_secs_f64() * 1e3,
                (ti.elapsed() - t_enf).as_secs_f64() * 1e3
            );
        }
        t_induce += t.elapsed();
        proof.overflows.push(overflow);
    }

    if trace {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        eprintln!("[lig-prove-affine] total = {:.2} ms", ms(t_total.elapsed()));
        eprintln!("  OODs (eq build + eval + fold-in):  {:.2} ms", ms(t_ood));
        eprintln!("  folds (X f1 + grid + fold):        {:.2} ms", ms(t_folds));
        eprintln!(
            "  recursive commits (NTT + merkle):  {:.2} ms",
            ms(t_commits)
        );
        eprintln!("  grinding (query + consistency):    {:.2} ms", ms(t_grind));
        eprintln!("  opens (rows + merkle paths):       {:.2} ms", ms(t_opens));
        eprintln!(
            "  induce (basis + enforced + glue):  {:.2} ms",
            ms(t_induce)
        );
    }
    proof
}

/// One eq term of the L0 weight on the lane-major path:
/// `scale · eq(point_hi, row) · eq(point_lo, col)`, with the per-row
/// statistics `stats[row][s] = <(X^s f[row])_{<2^c}, eq(point_lo)>`.
struct LaneTerm {
    scale: F128,
    col_point: Vec<F128>,
    rows: Vec<F128>,
    stats: Vec<Vec<F128>>,
}

/// Column bits the lane statistics leave to the recursion (`2^10` words =
/// 16 KiB per lane and term, L1d-resident on x86_64).
const LANE_LOW_BITS: usize = 10;

/// One L0 round's constants for [`fold_lane_pair`]: `f_0 + α f_1 + β T f_1`
/// is `f_0 + (α + β) f_1[m] + β f_1[m-1]` at odd `m` and `f_0 + α f_1[m] +
/// β P_z (f_1[m-1] + f_1[m+2^z-1])` at even `m`, two multiplications per
/// coefficient either way.
struct RoundCoefs {
    alpha: F128,
    beta: F128,
    alpha_beta: F128,
    beta_p: Vec<F128>,
}

/// Fold one lane pair over the columns `col0..col0 + out.len()`, where
/// `col0` is a multiple of `out.len()` (a power of two). Inside the block
/// `T` reads only the block, except at its first column, which reads
/// `f_1[col0 - 1]` (`left`) and `f_1[col0 + 2^z - 1]` (`far`, when outside).
#[inline(always)]
fn fold_lane_pair(
    x0: &[F128],
    x1: &[F128],
    out: &mut [F128],
    col0: usize,
    rc: &RoundCoefs,
    left: F128,
    far: impl FnOnce(usize) -> F128,
) {
    let n = out.len();
    debug_assert!(n.is_power_of_two() && col0.is_multiple_of(n));
    let t0 = if col0 == 0 {
        F128::ZERO
    } else {
        let tz = col0.trailing_zeros() as usize;
        let fi = (1usize << tz) - 1;
        let fv = if fi < n { x1[fi] } else { far(col0 + fi) };
        rc.beta_p[tz] * (left + fv)
    };
    out[0] = x0[0] + rc.alpha * x1[0] + t0;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
    unsafe {
        avx2::fold_lane_pair_interior(x0, x1, out, rc);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    {
        let mut j = 1;
        while j + 1 < n {
            out[j] = x0[j] + rc.alpha_beta * x1[j] + rc.beta * x1[j - 1];
            let e = j + 1;
            let tz = e.trailing_zeros() as usize;
            out[e] =
                x0[e] + rc.alpha * x1[e] + rc.beta_p[tz] * (x1[j] + x1[e + (1usize << tz) - 1]);
            j += 2;
        }
        if j < n {
            out[j] = x0[j] + rc.alpha_beta * x1[j] + rc.beta * x1[j - 1];
        }
    }
}

/// One round over a block of `n` columns at `col0`: `src(i)` is input lane
/// `i` of `lanes_in`, output lane `m` goes to `dst[m n..(m + 1) n]`, and
/// `edge(i, col0)` gives lane `i`'s `left` and `far` edge values.
fn fold_round<'s>(
    src: impl Fn(usize) -> &'s [F128],
    dst: &mut [F128],
    n: usize,
    col0: usize,
    lanes_in: usize,
    rc: &RoundCoefs,
    edge: impl Fn(usize, usize) -> (F128, F128),
) {
    for (m, out) in dst.chunks_mut(n).take(lanes_in.div_ceil(2)).enumerate() {
        if 2 * m + 1 < lanes_in {
            let (left, far) = edge(2 * m + 1, col0);
            fold_lane_pair(src(2 * m), src(2 * m + 1), out, col0, rc, left, |_| far);
        } else {
            out.copy_from_slice(src(2 * m));
        }
    }
}

/// Columns of the window that computes a chunk's last column through all
/// rounds: an error at the window's first column moves right one column
/// per round, so 8 columns cover up to 7 rounds.
const TAIL_COLS: usize = 8;

/// The folded L0 message `Σ_i ω_i(X) lane_i` for lane-major lanes, folded
/// round by round (`f_0 + α f_1 + β T f_1` on lane pairs) in column chunks
/// of `COLS`, so the intermediate lanes stay in cache. A chunk's first
/// column needs the round inputs at the last column of two other chunks;
/// a first pass computes those from an 8-column window per chunk. The
/// `rounds` overflow coefficients past `d` are folded last, on their own.
/// This is `2 (num_lanes - 1)` multiplications per column (90 over 46
/// lanes).
#[doc(hidden)]
pub fn materialize_lanes<const COLS: usize>(
    witness: &[F128],
    d: usize,
    num_lanes: usize,
    gammas: &[(F128, F128)],
    p: &[F128],
) -> Vec<F128> {
    let rounds = gammas.len();
    // Chunks of COLS columns, or one chunk when the lanes are shorter.
    let cols = COLS.min(d);
    assert!(cols.is_power_of_two() && cols >= TAIL_COLS && d.is_multiple_of(cols));
    assert!(rounds < TAIL_COLS && num_lanes <= 1usize << rounds);
    assert_eq!(witness.len() % d, 0);
    let coefs: Vec<RoundCoefs> = gammas
        .iter()
        .map(|&(alpha, beta)| RoundCoefs {
            alpha,
            beta,
            alpha_beta: alpha + beta,
            beta_p: p.iter().map(|&pz| beta * pz).collect(),
        })
        .collect();
    let lane = |i: usize, lo: usize, len: usize| &witness[i * d + lo..i * d + lo + len];
    // Lane counts entering each round.
    let counts: Vec<usize> = (0..=rounds)
        .scan(num_lanes, |n, _| {
            let cur = *n;
            *n = n.div_ceil(2);
            Some(cur)
        })
        .collect();
    let half = num_lanes.div_ceil(2);

    // Pass 1: tails[c][j][i] = round-j input lane i at chunk c's last column.
    let chunks = d / cols;
    let tails: Vec<Vec<Vec<F128>>> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let w0 = (c + 1) * cols - TAIL_COLS;
            let mut cur: Vec<F128> = (0..num_lanes)
                .flat_map(|i| lane(i, w0, TAIL_COLS).iter().copied())
                .collect();
            let mut next = vec![F128::ZERO; half * TAIL_COLS];
            let mut out = Vec::with_capacity(rounds);
            for (j, rc) in coefs.iter().enumerate() {
                out.push(
                    (0..counts[j])
                        .map(|i| cur[i * TAIL_COLS + TAIL_COLS - 1])
                        .collect::<Vec<_>>(),
                );
                let src = |i: usize| &cur[i * TAIL_COLS..(i + 1) * TAIL_COLS];
                fold_round(src, &mut next, TAIL_COLS, w0, counts[j], rc, |_, _| {
                    (F128::ZERO, F128::ZERO)
                });
                std::mem::swap(&mut cur, &mut next);
            }
            out
        })
        .collect();
    let tail_at = |j: usize, i: usize, col: usize| {
        debug_assert_eq!(col % cols, cols - 1);
        tails[col / cols][j][i]
    };

    // Pass 2: every chunk through all rounds, edges from the tails.
    // Reuse per-worker scratch buffers so chunks stay in L2 with zero per-chunk malloc.
    // Allocate `d + rounds` from the global scratch pool so appending the `rounds`
    // overflow coefficients below never reallocates.
    let mut f = crate::scratch::take_f128(d + rounds);
    f[..d].par_chunks_mut(cols).enumerate().for_each_init(
        || {
            (
                vec![F128::ZERO; half * cols],
                vec![F128::ZERO; half.div_ceil(2).max(1) * cols],
            )
        },
        |(a, b), (c, f_chunk)| {
            if a.len() < b.len() {
                std::mem::swap(a, b);
            }
            let col0 = c * cols;
            for (j, rc) in coefs.iter().enumerate() {
                let edge = |i: usize, col0: usize| {
                    if col0 == 0 {
                        return (F128::ZERO, F128::ZERO);
                    }
                    let tz = col0.trailing_zeros() as usize;
                    (
                        tail_at(j, i, col0 - 1),
                        tail_at(j, i, col0 + (1usize << tz) - 1),
                    )
                };
                if j == 0 {
                    let src = |i: usize| lane(i, col0, cols);
                    fold_round(src, a, cols, col0, counts[0], rc, edge);
                } else {
                    let src = |i: usize| &a[i * cols..(i + 1) * cols];
                    fold_round(src, b, cols, col0, counts[j], rc, edge);
                    std::mem::swap(a, b);
                }
            }
            f_chunk.copy_from_slice(&a[..cols]);
        },
    );

    // The overflow coefficients past d: round j's inputs have j of them.
    let last = chunks - 1;
    let mut ov: Vec<Vec<F128>> = vec![Vec::new(); num_lanes];
    for (j, rc) in coefs.iter().enumerate() {
        let len = d + j;
        ov = (0..counts[j].div_ceil(2))
            .map(|m| {
                let (x0, x1) = (2 * m, 2 * m + 1);
                (d..=len)
                    .map(|pos| {
                        let at = |i: usize, q: usize| {
                            if q == d - 1 {
                                tails[last][j][i]
                            } else {
                                ov[i].get(q - d).copied().unwrap_or(F128::ZERO)
                            }
                        };
                        let v0 = if pos < len { at(x0, pos) } else { F128::ZERO };
                        if x1 >= counts[j] {
                            return v0;
                        }
                        let v1 = if pos < len { at(x1, pos) } else { F128::ZERO };
                        v0 + rc.alpha * v1 + rc.beta * t_at(|q| at(x1, q), len, pos, p)
                    })
                    .collect()
            })
            .collect();
    }
    let ov_len = ov[0].len();
    f[d..d + ov_len].copy_from_slice(&ov[0]);
    f.truncate(d + ov_len);
    f
}

/// Column chunk of the L0 materialize pass (`512` columns keeps the
/// per-worker intermediate lanes ~352 KiB, L2-resident on x86_64).
const MATERIALIZE_COLS: usize = 1 << 9;

/// The L0 rounds on the lane-major path, from per-lane statistics only:
/// the grid of round j is a combination of `stats` and the row weights, and
/// the fold maps `S'[m][s] = S[2m][s] + α S[2m+1][s] + β S[2m+1][s+1]`.
/// The witness is read once per term (the statistics) and once more to
/// materialize the folded message `Σ_i ω_i(X) lane_i` for the L1 commit.
#[allow(clippy::too_many_arguments)]
fn lane_rounds<Ch: Challenger>(
    config: &ProverConfig,
    witness: &[F128],
    (k, c): (usize, usize),
    num_lanes: usize,
    (point, gamma, seeded_stats): (Vec<F128>, F128, Option<Vec<F128>>),
    target: F128,
    p: &[F128],
    proof: &mut AffineProof,
    challenger: &mut Ch,
    trace: bool,
) -> (Level, Vec<(F128, F128)>) {
    let (lanes, d) = (1usize << k, 1usize << c);
    assert!(
        witness.len() >= num_lanes * d && witness.len() <= lanes * d && witness.len().is_multiple_of(d),
        "lane_rounds witness length {} invalid for num_lanes={num_lanes}, lanes={lanes}, d={d}",
        witness.len()
    );
    assert_eq!(point.len(), k + c);
    let claim_bits = config.claim_batch_grinding_bits[0] as u32;
    let t0 = Instant::now();
    // Every L0 OOD point reuses the seeded point's column coordinates and
    // draws only fresh row coordinates, so all terms share one statistics
    // vector and one sweep. The terms then merge into one, whose row
    // weight is `γ eq(point_hi) + Σ_t β_t eq(z_t)`.
    let mut stats = lane_statistics_fused(
        witness,
        d,
        lanes,
        num_lanes,
        &[&point[..c]],
        k,
        p,
        LANE_LOW_BITS,
    )
    .remove(0);
    if let Some(given) = &seeded_stats {
        debug_assert!(
            given.iter().zip(&stats).all(|(&a, s)| a == s[0]),
            "seeded statistics disagree with the witness"
        );
    }
    let mut rows = build_eq_table(&point[c..]);
    rows.iter_mut().for_each(|w| *w *= gamma);
    let mut claim = target;
    for _ in 0..config.ood_samples[0] {
        let ood_rows = build_eq_table(&challenger.sample_f128_vec(k));
        let y = ood_rows
            .iter()
            .zip(&stats)
            .fold(F128::ZERO, |acc, (&w, s)| acc + w * s[0]);
        challenger.observe_f128(y);
        proof.ood_values.push(y);
        let (nonce, beta) = challenger.grind_pow_and_sample_f128(claim_bits);
        proof.claim_batch_grinding_nonces.push(nonce);
        claim += beta * y;
        rows.iter_mut()
            .zip(&ood_rows)
            .for_each(|(w, &o)| *w += beta * o);
    }
    let mut terms = vec![LaneTerm {
        scale: F128::ONE,
        col_point: point[..c].to_vec(),
        rows,
        stats: std::mem::take(&mut stats),
    }];
    let t_stats = t0.elapsed();

    let mut gammas = Vec::with_capacity(k);
    for _ in 0..k {
        let mut g = [F128::ZERO; 6];
        for term in &terms {
            let mut tg = [F128::ZERO; 6];
            for m in 0..term.rows.len() / 2 {
                let (w0, w1) = (term.rows[2 * m], term.rows[2 * m + 1]);
                let (s0, s1) = (&term.stats[2 * m], &term.stats[2 * m + 1]);
                let us = [s0[0], s1[0], s1[1]];
                for (u, &v) in us.iter().enumerate() {
                    tg[2 * u] += w0 * v;
                    tg[2 * u + 1] += w1 * v;
                }
            }
            for (a, b) in g.iter_mut().zip(tg) {
                *a += term.scale * b;
            }
        }
        debug_assert_eq!(g[0] + g[3], claim, "grid must split the claim");
        let sent = [g[0], g[1], g[2], g[4], g[5]];
        challenger.observe_f128_slice(&sent);
        proof.grids.push(sent);
        let (nonce, ch) =
            challenger.grind_pow_and_sample_f128_vec(config.fold_grinding_bits[0] as u32, 3);
        proof.fold_grinding_nonces.push(nonce);
        let (alpha, beta, r) = (ch[0], ch[1], ch[2]);
        for term in &mut terms {
            let half = term.rows.len() / 2;
            term.stats = (0..half)
                .map(|m| {
                    let (s0, s1) = (&term.stats[2 * m], &term.stats[2 * m + 1]);
                    (0..s0.len() - 1)
                        .map(|s| s0[s] + alpha * s1[s] + beta * s1[s + 1])
                        .collect()
                })
                .collect();
            term.rows = (0..half)
                .map(|m| {
                    let (w0, w1) = (term.rows[2 * m], term.rows[2 * m + 1]);
                    w0 + r * (w0 + w1)
                })
                .collect();
        }
        claim = fold_claim(&g, alpha, beta, r);
        gammas.push((alpha, beta));
    }

    // The folded message Σ_i ω_i(X) lane_i, ω_i = Π_{j: i_j} (α_j + β_j X).
    let t1 = Instant::now();
    let mut f = materialize_lanes::<MATERIALIZE_COLS>(witness, d, num_lanes, &gammas, p);
    f.resize(d + k, F128::ZERO);
    let t_mat = t1.elapsed();
    // W = Σ_terms scale · row weight · eq(col_point), from the eq tensor's
    // low and high factors in one pass.
    let lo_bits = c / 2;
    let factors: Vec<(Vec<F128>, Vec<F128>)> = terms
        .iter()
        .map(|term| {
            let (lo, mut hi) = build_eq_split(&term.col_point, lo_bits);
            let scale = term.scale * term.rows[0];
            hi.iter_mut().for_each(|h| *h *= scale);
            (lo, hi)
        })
        .collect();
    let mut w = crate::scratch::take_f128(d);
    w.par_chunks_mut(1 << lo_bits)
        .enumerate()
        .for_each(|(h, block)| {
            block.fill(F128::ZERO);
            for (lo, hi) in &factors {
                let hv = hi[h];
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                ))]
                // SAFETY: target_feature cfg guarantees avx2+vpclmulqdq.
                unsafe {
                    avx2::axpy_f128(block, lo, hv);
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq"
                )))]
                for (dst, &l) in block.iter_mut().zip(lo) {
                    *dst += hv * l;
                }
            }
        });
    if trace {
        eprintln!(
            "  L0 lanes: statistics {:.2} ms, materialize {:.2} ms, weight {:.2} ms",
            t_stats.as_secs_f64() * 1e3,
            t_mat.as_secs_f64() * 1e3,
            (t1.elapsed() - t_mat).as_secs_f64() * 1e3
        );
    }
    let level = Level {
        f,
        rows: 1,
        width: d + k,
        w,
        claim,
    };
    (level, gammas)
}

/// `Σ_q eq(α)_q · (Enc(f')(x_q) − overflow(x_q))`.
fn batched_consistency(
    rows: &[Vec<F128>],
    queries: &[usize],
    gammas: &[(F128, F128)],
    overflow: &[F128],
    log_cols: usize,
    alpha: &[F128],
) -> F128 {
    let weights = build_eq_table(alpha);
    rows.par_iter()
        .zip(queries.par_iter())
        .zip(weights.par_iter())
        .map(|((row, &q), &wt)| wt * consistency_value(row, q, gammas, overflow, log_cols))
        .reduce(|| F128::ZERO, |a, b| a + b)
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

/// A weight introduced on the table of dimension `dim`: bound by the last
/// `dim - residual_log` fold challenges.
enum Context {
    Ood {
        point: Vec<F128>,
        beta: F128,
    },
    Consistency {
        log_cols: usize,
        queries: Vec<usize>,
        alpha: Vec<F128>,
        beta: F128,
    },
}

/// `scale · eq(point, (fixed, y))` for every residual `y`.
fn eq_at_residual(point: &[F128], fixed: &[F128], residual_log: usize, scale: F128) -> Vec<F128> {
    assert_eq!(fixed.len() + residual_log, point.len());
    let prefix = point
        .iter()
        .zip(fixed)
        .fold(scale, |acc, (&z, &r)| acc * (F128::ONE + z + r));
    build_eq_scaled_parallel(&point[fixed.len()..], prefix)
}

/// The batched query basis `Σ_q eq(α)_q X_·(x_q)` at `(fixed, y)`.
fn induced_at_residual(
    log_cols: usize,
    queries: &[usize],
    alpha: &[F128],
    fixed: &[F128],
    residual_log: usize,
    scale: F128,
) -> Vec<F128> {
    assert_eq!(fixed.len() + residual_log, log_cols);
    let weights = build_eq_table(alpha);
    let mut out = vec![F128::ZERO; 1usize << residual_log];
    for (&q, &wt) in queries.iter().zip(&weights) {
        let w = subspace_evals(query_point(q), log_cols);
        let prefix = fixed.iter().zip(&w).fold(scale * wt, |acc, (&r, &wk)| {
            acc * (F128::ONE + r * (F128::ONE + wk))
        });
        let mut tab = vec![prefix];
        for &wk in &w[fixed.len()..] {
            let ext: Vec<F128> = tab.iter().map(|&t| t * wk).collect();
            tab.extend(ext);
        }
        for (dst, v) in out.iter_mut().zip(tab) {
            *dst += v;
        }
    }
    out
}

/// Verify an [`AffineProof`] for the LSB-lane L0 ([`AffineL0::Dense`]).
/// `eval_b_residual(rs, residual_log)` returns the caller's basis bound at the
/// fold challenges `rs` (in binding order), as a table over the
/// `residual_log` remaining variables.
pub fn verify_affine<Ch, F>(
    config: &VerifierConfig,
    proof: &AffineProof,
    log_n: usize,
    target: F128,
    expected_initial_cap: &[Hash],
    eval_b_residual: F,
    challenger: &mut Ch,
) -> bool
where
    Ch: Challenger,
    F: Fn(&[F128], usize) -> Vec<F128>,
{
    let lanes = 1usize << config.initial_k;
    verify_affine_l0(
        config,
        proof,
        log_n,
        target,
        expected_initial_cap,
        (lanes, None),
        eval_b_residual,
        challenger,
    )
}

/// [`verify_affine`] for either L0 layout: `(l0_num_lanes, lane_cols)`,
/// with `lane_cols = Some(column point)` on the lane-major path. There the
/// L0 rounds bind the lane (high) variables first, so the binding order of
/// a lane-major index is its coordinates rotated left by `log_n -
/// initial_k`; `eval_b_residual` receives the challenges in that order.
/// The L0 OOD points take their column coordinates from the opening point
/// (`lane_cols`, its low `log_n - initial_k` coordinates) and only their
/// row coordinates from the transcript (see [`AffineL0::Lanes`]).
#[allow(clippy::too_many_arguments)]
pub fn verify_affine_l0<Ch, F>(
    config: &VerifierConfig,
    proof: &AffineProof,
    log_n: usize,
    target: F128,
    expected_initial_cap: &[Hash],
    lanes: (usize, Option<&[F128]>),
    eval_b_residual: F,
    challenger: &mut Ch,
) -> bool
where
    Ch: Challenger,
    F: Fn(&[F128], usize) -> Vec<F128>,
{
    verify_affine_l0_core(
        config,
        proof,
        log_n,
        target,
        expected_initial_cap,
        lanes,
        eval_b_residual,
        challenger,
        false,
    )
    .is_some()
}

/// What an accepting [`verify_affine_l0_traced`] saw: the running claim at
/// the end (it equals the final residual), and each non-final level's
/// batched consistency value, in level order. The recursion tower's native
/// claim replay is checked against these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineVerifyTrace {
    pub final_claim: F128,
    pub enforced: Vec<F128>,
    /// Every level's sampled query positions, in level order.
    pub queries: Vec<Vec<usize>>,
}

/// [`verify_affine_l0`], returning the [`AffineVerifyTrace`] on accept.
#[allow(clippy::too_many_arguments)]
pub fn verify_affine_l0_traced<Ch, F>(
    config: &VerifierConfig,
    proof: &AffineProof,
    log_n: usize,
    target: F128,
    expected_initial_cap: &[Hash],
    lanes: (usize, Option<&[F128]>),
    eval_b_residual: F,
    challenger: &mut Ch,
) -> Option<AffineVerifyTrace>
where
    Ch: Challenger,
    F: Fn(&[F128], usize) -> Vec<F128>,
{
    verify_affine_l0_core(
        config,
        proof,
        log_n,
        target,
        expected_initial_cap,
        lanes,
        eval_b_residual,
        challenger,
        true,
    )
}

/// The affine verifier. `log_queries` keeps each level's query positions
/// in the trace (the traced entry point); the plain verifier skips the
/// copies and returns a trace with no queries.
#[allow(clippy::too_many_arguments)]
fn verify_affine_l0_core<Ch, F>(
    config: &VerifierConfig,
    proof: &AffineProof,
    log_n: usize,
    target: F128,
    expected_initial_cap: &[Hash],
    (l0_num_lanes, lane_cols): (usize, Option<&[F128]>),
    eval_b_residual: F,
    challenger: &mut Ch,
    log_queries: bool,
) -> Option<AffineVerifyTrace>
where
    Ch: Challenger,
    F: Fn(&[F128], usize) -> Vec<F128>,
{
    let r = config.recursive_steps;
    if r < 1
        || config.recursive_ks.len() != r
        || proof.initial_cap != expected_initial_cap
        || config.validate_stratified().is_err()
    {
        return None;
    }
    let shapes = level_shapes(log_n, config.initial_k, &config.recursive_ks);
    if config.recursive_log_msg_cols != shapes[1..].iter().map(|s| s.1).collect::<Vec<_>>() {
        return None;
    }
    let strat = |level: usize| &config.stratified[level];
    let claim_bits = |level: usize| config.claim_batch_grinding_bits[level] as u32;
    let consistency_bits = |level: usize| config.consistency_batch_grinding_bits[level] as u32;

    challenger.observe_label(LABEL);
    challenger.observe_f128(target);
    challenger.observe_bytes(proof.initial_cap.as_flattened());

    let mut claim = target;
    let mut enforced_log: Vec<F128> = Vec::with_capacity(r);
    let mut query_log: Vec<Vec<usize>> = Vec::with_capacity(r + 1);
    let mut contexts: Vec<(usize, Context)> = Vec::new();
    let mut all_rs: Vec<F128> = Vec::with_capacity(log_n);
    let (mut ood_i, mut claim_i, mut grid_i) = (0usize, 0usize, 0usize);

    macro_rules! next {
        ($v:expr, $i:ident) => {{
            let x = $v.get($i)?;
            $i += 1;
            x
        }};
    }

    if l0_num_lanes == 0 || l0_num_lanes > 1usize << config.initial_k {
        return None;
    }
    if lane_cols.is_some_and(|cols| cols.len() != log_n - config.initial_k) {
        return None;
    }
    for _ in 0..config.ood_samples[0] {
        let point = match lane_cols {
            // Binding order: the fresh row coordinates, then the columns.
            Some(cols) => {
                let mut point = challenger.sample_f128_vec(config.initial_k);
                point.extend_from_slice(cols);
                point
            }
            None => challenger.sample_f128_vec(log_n),
        };
        let y = *next!(proof.ood_values, ood_i);
        challenger.observe_f128(y);
        let nonce = *next!(proof.claim_batch_grinding_nonces, claim_i);
        let beta = challenger.verify_pow_and_sample_f128(nonce, claim_bits(0))?;
        claim += beta * y;
        contexts.push((log_n, Context::Ood { point, beta }));
    }

    let mut prev_cap: &[Hash] = &proof.initial_cap;
    for li in 0..=r {
        let (k, c) = shapes[li];
        let mut gammas = Vec::with_capacity(k);
        for _ in 0..k {
            let sent = *next!(proof.grids, grid_i);
            challenger.observe_f128_slice(&sent);
            let g = [sent[0], sent[1], sent[2], claim + sent[0], sent[3], sent[4]];
            let &nonce = proof.fold_grinding_nonces.get(grid_i - 1)?;
            let ch = challenger.verify_pow_and_sample_f128_vec(
                nonce,
                config.fold_grinding_bits[li] as u32,
                3,
            )?;
            claim = fold_claim(&g, ch[0], ch[1], ch[2]);
            gammas.push((ch[0], ch[1]));
            all_rs.push(ch[2]);
        }
        let block_len = 1usize << (c + config.log_inv_rates[li]);
        let opening = proof.openings.get(li)?;
        let &query_nonce = proof.grinding_nonces.get(li)?;

        if li == r {
            if proof.yr.len() != (1usize << c) + k {
                return None;
            }
            challenger.observe_f128_slice(&proof.yr);
            let queries = verify_and_sample_queries(
                challenger,
                query_nonce,
                config.grinding_bits[li] as u32,
                block_len,
                config.queries[li],
                strat(li),
            )?;
            if !verify_level_opens(
                prev_cap,
                block_len,
                &queries,
                &opening.opened_rows,
                if li == 0 { l0_num_lanes } else { 1usize << k },
                &opening.merkle_proof,
                config.merkle_hash,
                strat(li),
            ) {
                return None;
            }
            // Direct consistency: Enc(yr)(x) against the folded leaf.
            for (row, &q) in opening.opened_rows.iter().zip(&queries) {
                let x = query_point(q);
                let enc = proof
                    .yr
                    .iter()
                    .zip(novel_basis_evals(x, proof.yr.len()))
                    .fold(F128::ZERO, |acc, (&y, b)| acc + y * b);
                if enc != consistency_value(row, q, &gammas, &[], c) {
                    return None;
                }
            }
            // Final claim: <yr_lo, W_final> = v.
            let residual_log = c;
            if all_rs.len() + residual_log != log_n {
                return None;
            }
            let mut w = eval_b_residual(&all_rs, residual_log);
            if w.len() != 1usize << residual_log {
                return None;
            }
            for (dim, ctx) in &contexts {
                let fixed = &all_rs[log_n - dim..];
                let values = match ctx {
                    Context::Ood { point, beta } => {
                        eq_at_residual(point, fixed, residual_log, *beta)
                    }
                    Context::Consistency {
                        log_cols,
                        queries,
                        alpha,
                        beta,
                    } => induced_at_residual(*log_cols, queries, alpha, fixed, residual_log, *beta),
                };
                for (dst, v) in w.iter_mut().zip(values) {
                    *dst += v;
                }
            }
            let residual_claim = proof.yr[..1usize << c]
                .iter()
                .zip(&w)
                .fold(F128::ZERO, |acc, (&y, &b)| acc + y * b);
            let accepted = residual_claim == claim
                && ood_i == proof.ood_values.len()
                && claim_i == proof.claim_batch_grinding_nonces.len()
                && grid_i == proof.grids.len()
                && grid_i == proof.fold_grinding_nonces.len()
                && li + 1 == proof.openings.len()
                && li + 1 == proof.grinding_nonces.len()
                && li == proof.overflows.len()
                && li == proof.recursive_caps.len()
                && li == proof.consistency_batch_grinding_nonces.len();
            if log_queries {
                query_log.push(queries);
            }
            return accepted.then_some(AffineVerifyTrace {
                final_claim: claim,
                enforced: enforced_log,
                queries: query_log,
            });
        }

        let overflow = proof.overflows.get(li)?;
        if overflow.len() != k {
            return None;
        }
        challenger.observe_f128_slice(overflow);
        let cap = proof.recursive_caps.get(li)?;
        challenger.observe_bytes(cap.as_flattened());

        for _ in 0..config.ood_samples[li + 1] {
            let point = challenger.sample_f128_vec(c);
            let y = *next!(proof.ood_values, ood_i);
            challenger.observe_f128(y);
            let nonce = *next!(proof.claim_batch_grinding_nonces, claim_i);
            let beta = challenger.verify_pow_and_sample_f128(nonce, claim_bits(li + 1))?;
            claim += beta * y;
            contexts.push((c, Context::Ood { point, beta }));
        }

        let queries = verify_and_sample_queries(
            challenger,
            query_nonce,
            config.grinding_bits[li] as u32,
            block_len,
            config.queries[li],
            strat(li),
        )?;
        let &nonce = proof.consistency_batch_grinding_nonces.get(li)?;
        let alpha = challenger.verify_pow_and_sample_f128_vec(
            nonce,
            consistency_bits(li),
            ceil_log2(config.queries[li]),
        )?;
        if !verify_level_opens(
            prev_cap,
            block_len,
            &queries,
            &opening.opened_rows,
            if li == 0 { l0_num_lanes } else { 1usize << k },
            &opening.merkle_proof,
            config.merkle_hash,
            strat(li),
        ) {
            return None;
        }
        let enforced =
            batched_consistency(&opening.opened_rows, &queries, &gammas, overflow, c, &alpha);
        let nonce = *next!(proof.claim_batch_grinding_nonces, claim_i);
        let beta = challenger.verify_pow_and_sample_f128(nonce, claim_bits(li + 1))?;
        claim += beta * enforced;
        enforced_log.push(enforced);
        if log_queries {
            query_log.push(queries.clone());
        }
        contexts.push((
            c,
            Context::Consistency {
                log_cols: c,
                queries,
                alpha,
                beta,
            },
        ));
        prev_cap = cap;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        AffineL0, AffineProof, F128, affine_configs, affine_ladder, carry_products,
        novel_basis_evals, prove_affine, prove_affine_l0, t_at, verify_affine, verify_affine_l0,
    };
    use crate::{
        challenger::{Challenger, FsChallenger, RandomChallenger},
        lincheck::build_eq_table,
        merkle::HashKind,
        ntt::additive_ntt_f128::AdditiveNttF128,
        pcs::ligerito::{ProverConfig, VerifierConfig, ligero_commit, partial_eval_lsb},
    };

    fn random_vec(rng: &mut RandomChallenger, len: usize) -> Vec<F128> {
        (0..len).map(|_| rng.sample_f128()).collect()
    }

    /// `Enc(T g)(x) = x · Enc(g)(x)` on the commit's NTT domain, and the
    /// verifier's novel-basis evaluation matches the NTT.
    #[test]
    fn multiply_by_x_matches_ntt() {
        let mut rng = RandomChallenger::new(0xAFF1_0001);
        for c in 1..8 {
            let len = 1usize << c;
            let p = carry_products(c + 2);
            let g = random_vec(&mut rng, len);
            let tg: Vec<F128> = (0..=len).map(|m| t_at(|j| g[j], len, m, &p)).collect();
            let log_dom = c + 2;
            let ntt = AdditiveNttF128::standard(log_dom);
            let encode = |v: &[F128]| {
                let mut e = v.to_vec();
                e.resize(1 << log_dom, F128::ZERO);
                ntt.forward_transform(&mut e);
                e
            };
            let (eg, etg) = (encode(&g), encode(&tg));
            for i in 0..1usize << log_dom {
                let x = F128::new(i as u64, 0);
                assert_eq!(etg[i], x * eg[i], "c = {c}, point {i}");
                let direct = tg
                    .iter()
                    .zip(novel_basis_evals(x, tg.len()))
                    .fold(F128::ZERO, |acc, (&a, b)| acc + a * b);
                assert_eq!(direct, etg[i], "novel basis eval, c = {c}, point {i}");
            }
        }
    }

    /// The one-fold recursion for `<(X^s g)_{<2^c}, eq(z)>` matches applying
    /// `T` s times and taking the eq inner product.
    #[test]
    fn shifted_eq_functionals_match_brute_force() {
        let mut rng = RandomChallenger::new(0xAFF1_0003);
        let max_s = 7;
        for c in 0..10 {
            let len = 1usize << c;
            let p = carry_products(c + 4);
            let g = random_vec(&mut rng, len);
            let z = random_vec(&mut rng, c);
            let eq = build_eq_table(&z);
            let got = super::shifted_eq_functionals(&g, &z, max_s, &p);
            let mut xs = g.clone();
            for s in 0..=max_s {
                let want = xs
                    .iter()
                    .zip(&eq)
                    .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);
                assert_eq!(got[s], want, "c = {c}, s = {s}");
                let l = xs.len();
                xs = (0..=l).map(|m| t_at(|j| xs[j], l, m, &p)).collect();
            }
        }
    }

    /// The fused lane sweep matches per-lane [`super::shifted_eq_functionals`].
    #[test]
    fn fused_lane_statistics_match_per_lane() {
        let mut rng = RandomChallenger::new(0xAFF1_0005);
        for (c, low_bits) in [(8usize, 3usize), (9, 4), (6, 12), (13, 12)] {
            let d = 1usize << c;
            let (lanes, live) = (8usize, 5usize);
            let mut w = random_vec(&mut rng, live * d);
            w.resize(lanes * d, F128::ZERO);
            let z1 = random_vec(&mut rng, c);
            let z2 = random_vec(&mut rng, c);
            let p = carry_products(c + 4);
            let got =
                super::lane_statistics_fused(&w, d, lanes, live, &[&z1, &z2], 6, &p, low_bits);
            for (t, z) in [&z1, &z2].iter().enumerate() {
                for lane in 0..lanes {
                    let want =
                        super::shifted_eq_functionals(&w[lane * d..(lane + 1) * d], z, 6, &p);
                    assert_eq!(
                        got[t][lane], want,
                        "c {c}, low {low_bits}, term {t}, lane {lane}"
                    );
                }
            }
        }
    }

    /// The L0 materialize equals the sequential affine folds of the lanes,
    /// for chunk sizes below and above the lane length.
    #[test]
    fn materialize_lanes_matches_sequential_folds() {
        let mut rng = RandomChallenger::new(0xAFF1_0006);
        let (c, k, live) = (9usize, 6usize, 46usize);
        let d = 1usize << c;
        let w = random_vec(&mut rng, live * d);
        let gammas: Vec<(F128, F128)> = (0..k)
            .map(|_| (rng.sample_f128(), rng.sample_f128()))
            .collect();
        let p = carry_products(c + 4);
        // Reference: fold row pairs round by round, f0 + α f1 + β T f1.
        let mut rows: Vec<Vec<F128>> = (0..1 << k)
            .map(|i| {
                if i < live {
                    w[i * d..(i + 1) * d].to_vec()
                } else {
                    vec![F128::ZERO; d]
                }
            })
            .collect();
        for &(alpha, beta) in &gammas {
            rows = rows
                .chunks(2)
                .map(|pair| {
                    let (a, b) = (&pair[0], &pair[1]);
                    let len = a.len();
                    (0..=len)
                        .map(|m| {
                            let base = if m < len {
                                a[m] + alpha * b[m]
                            } else {
                                F128::ZERO
                            };
                            base + beta * t_at(|j| b[j], len, m, &p)
                        })
                        .collect()
                })
                .collect();
        }
        for got in [
            super::materialize_lanes::<8>(&w, d, live, &gammas, &p),
            super::materialize_lanes::<64>(&w, d, live, &gammas, &p),
            super::materialize_lanes::<512>(&w, d, live, &gammas, &p),
            super::materialize_lanes::<4096>(&w, d, live, &gammas, &p),
        ] {
            let mut got = got;
            got.resize(d + k, F128::ZERO);
            assert_eq!(got, rows[0]);
        }
    }

    struct Fixture {
        prover: ProverConfig,
        verifier: VerifierConfig,
        log_n: usize,
        basis: Vec<F128>,
        target: F128,
        cap: Vec<crate::merkle::Hash>,
        proof: AffineProof,
    }

    fn fixture(ood: usize) -> Fixture {
        let log_n = 14;
        let initial_k = 3;
        let ks = vec![2, 2, 2];
        let levels = ks.len() + 1;
        let split = ProverConfig {
            log_inv_rates: vec![1, 2, 2, 3],
            recursive_steps: ks.len(),
            initial_log_msg_cols: log_n - initial_k,
            initial_log_num_interleaved: initial_k,
            initial_k,
            recursive_log_msg_cols: vec![0; ks.len()],
            recursive_ks: ks,
            queries: vec![23, 17, 13, 11],
            grinding_bits: vec![2; levels],
            fold_grinding_bits: vec![0; levels],
            claim_batch_grinding_bits: vec![1; levels],
            consistency_batch_grinding_bits: vec![1; levels],
            ood_samples: vec![ood; levels],
            merkle_hash: HashKind::Blake3,
            stratified: vec![],
        };
        let (prover, verifier) = affine_configs(&split, log_n, &[2, 3, 3, 3]);
        assert_eq!(prover.recursive_log_msg_cols, vec![9, 7, 5]);

        let mut rng = RandomChallenger::new(0xAFF1_0002);
        let witness = random_vec(&mut rng, 1 << log_n);
        let z1 = random_vec(&mut rng, log_n);
        let z2 = random_vec(&mut rng, log_n);
        let gamma = rng.sample_f128();
        let basis: Vec<F128> = build_eq_table(&z1)
            .into_iter()
            .zip(build_eq_table(&z2))
            .map(|(a, b)| a + gamma * b)
            .collect();
        let target = witness
            .iter()
            .zip(&basis)
            .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);

        let rate = prover.log_inv_rates[0];
        let ntt = AdditiveNttF128::standard(log_n - initial_k + rate);
        let l0 = ligero_commit(
            &witness,
            log_n - initial_k,
            initial_k,
            rate,
            &ntt,
            HashKind::Blake3,
        );
        let cap = l0.cap(prover.level_zero_cap_depth()).to_vec();
        let mut ch = FsChallenger::new(b"affine-test");
        let proof = prove_affine(
            &prover,
            witness,
            basis.clone(),
            target,
            &l0.mat,
            &l0.tree,
            &mut ch,
        );
        Fixture {
            prover,
            verifier,
            log_n,
            basis,
            target,
            cap,
            proof,
        }
    }

    fn verifies(fx: &Fixture, proof: &AffineProof, target: F128) -> bool {
        let mut ch = FsChallenger::new(b"affine-test");
        verify_affine(
            &fx.verifier,
            proof,
            fx.log_n,
            target,
            &fx.cap,
            |rs, residual_log| {
                let out = partial_eval_lsb(&fx.basis, rs);
                assert_eq!(out.len(), 1usize << residual_log);
                out
            },
            &mut ch,
        )
    }

    /// The lane-major L0 (integer lanes, factored eq basis, statistics-only
    /// rounds) against a real `commit_lane_major` commitment.
    #[test]
    fn lane_major_roundtrip_and_tamper() {
        use crate::{
            merkle::cap_layer,
            pcs::{
                commit::{PcsParams, commit_lane_major},
                ligerito::LigeritoProfile,
            },
        };
        // live = 2^initial_k is the full-lane commitment, which is
        // byte-identical to the power-of-two (`num_lanes = None`) commit.
        let (log_n, initial_k) = (14usize, 3usize);
        let c0 = log_n - initial_k;
        let d = 1usize << c0;
        for (live, ood) in [(5usize, 0usize), (5, 1), (5, 2), (8, 0), (8, 1)] {
            let levels = 4;
            let split = ProverConfig {
                log_inv_rates: vec![1, 2, 2, 3],
                recursive_steps: 3,
                initial_log_msg_cols: c0,
                initial_log_num_interleaved: initial_k,
                initial_k,
                recursive_log_msg_cols: vec![0; 3],
                recursive_ks: vec![2, 2, 2],
                queries: vec![23, 17, 13, 11],
                grinding_bits: vec![2; levels],
                fold_grinding_bits: vec![0; levels],
                claim_batch_grinding_bits: vec![1; levels],
                consistency_batch_grinding_bits: vec![1; levels],
                ood_samples: vec![ood; levels],
                merkle_hash: HashKind::Blake3,
                stratified: vec![],
            };
            let (prover, verifier) = affine_configs(&split, log_n, &[2, 3, 3, 3]);
            let mut rng = RandomChallenger::new(0xAFF1_0004 + (ood + 4 * live) as u64);
            let mut q = random_vec(&mut rng, live * d);
            q.resize(1 << log_n, F128::ZERO);
            let point = random_vec(&mut rng, log_n);
            let gamma = rng.sample_f128();
            let eq = build_eq_table(&point);
            let target = q
                .iter()
                .zip(&eq)
                .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b)
                * gamma;
            let low = build_eq_table(&point[..c0]);
            let seeded: Vec<F128> = (0..live)
                .map(|l| {
                    q[l * d..(l + 1) * d]
                        .iter()
                        .zip(&low)
                        .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b)
                })
                .collect();
            let params = PcsParams {
                m: log_n + 7,
                log_inv_rate: 1,
                log_batch_size: initial_k,
                profile: LigeritoProfile::Fast,
                num_lanes: Some(live),
                merkle_hash: HashKind::Blake3,
            };
            let (_, pd) = commit_lane_major(&q, &params);
            let cap = cap_layer(
                &pd.merkle_tree,
                params.n_leaves(),
                prover.level_zero_cap_depth(),
            )
            .to_vec();
            let mut ch = FsChallenger::new(b"affine-lanes");
            let proof = prove_affine_l0(
                &prover,
                AffineL0::Lanes {
                    witness: q.clone(),
                    point: point.clone(),
                    gamma,
                    seeded_stats: Some(seeded),
                    num_lanes: live,
                },
                target,
                &pd.codeword,
                &pd.merkle_tree,
                &mut ch,
            );
            assert_eq!(proof.openings[0].opened_rows[0].len(), live);
            let mut rotated = point.clone();
            rotated.rotate_left(c0);
            let check_cols = |proof: &AffineProof, target: F128, cols: &[F128]| {
                let mut ch = FsChallenger::new(b"affine-lanes");
                verify_affine_l0(
                    &verifier,
                    proof,
                    log_n,
                    target,
                    &cap,
                    (live, Some(cols)),
                    |rs, residual_log| {
                        let prefix = rotated
                            .iter()
                            .zip(rs)
                            .fold(gamma, |acc, (&z, &r)| acc * (F128::ONE + z + r));
                        let out: Vec<F128> = build_eq_table(&rotated[rs.len()..])
                            .into_iter()
                            .map(|v| v * prefix)
                            .collect();
                        assert_eq!(out.len(), 1usize << residual_log);
                        out
                    },
                    &mut ch,
                )
            };
            let check = |proof: &AffineProof, target: F128| check_cols(proof, target, &point[..c0]);
            assert!(check(&proof, target), "lane-major roundtrip, ood = {ood}");
            if ood > 0 {
                let mut cols = point[..c0].to_vec();
                cols[0] += F128::ONE;
                assert!(!check_cols(&proof, target, &cols), "OOD column point");
            }
            assert!(!check(&proof, target + F128::ONE), "wrong target");
            for e in 0..5 {
                let mut bad = proof.clone();
                bad.grids[1][e] += F128::ONE;
                assert!(!check(&bad, target), "L0 grid entry {e}");
            }
            let mut bad = proof.clone();
            bad.openings[0].opened_rows[3][live - 1] += F128::ONE;
            assert!(!check(&bad, target), "L0 opened row");
            let mut bad = proof.clone();
            bad.overflows[0][2] += F128::ONE;
            assert!(!check(&bad, target), "L0 overflow");
        }
    }

    #[test]
    fn roundtrip_with_and_without_ood() {
        for ood in [0, 1, 2] {
            let fx = fixture(ood);
            assert_eq!(fx.proof.grids.len(), 3 + 2 + 2 + 2);
            assert_eq!(fx.proof.overflows.len(), fx.prover.recursive_steps);
            assert_eq!(fx.proof.yr.len(), (1 << 5) + 2);
            assert!(verifies(&fx, &fx.proof, fx.target), "ood = {ood}");
        }
    }

    /// At the split ladder's rates (Fast climbs +1 per level), the
    /// At the split ladder's rates (+2 per level), the recomputed Johnson
    /// queries match the shipped m32_fast counts on L0..L3; at L1 rate 1/4
    /// the queries are 119.
    #[test]
    fn ladder_queries_match_the_shipped_analysis() {
        let split = crate::pcs::ligerito::prover_config_for(
            25,
            6,
            crate::pcs::ligerito::LigeritoProfile::Fast,
        )
        .expect("m32 fast");
        assert_eq!(split.log_inv_rates[..4], [1, 3, 5, 7]);
        let (same, _) = affine_ladder(&split, 25, &split.log_inv_rates[..4], &[0; 4]);
        assert_eq!(same.queries, split.queries[..4]);
        assert_eq!(same.recursive_ks, [4, 4, 4]);
        let (fast, _) = affine_ladder(&split, 25, &[1, 2, 5, 7], &[4, 4, 5, 5]);
        assert_eq!(fast.queries, [244, 119, 48, 35]);
        assert_eq!(fast.recursive_log_msg_cols, [15, 11, 7]);
    }

    #[test]
    fn fast_affine_m33_and_m37_ladders_are_registered() {
        let (cfg33, _) = super::affine_ladder_for(super::LigeritoProfile::FastAffine, 26, 6)
            .expect("m33 fast-affine");
        assert_eq!(cfg33.log_inv_rates, [1, 3, 5, 7, 9]);
        assert_eq!(cfg33.recursive_ks, [4, 4, 4, 4]);
        assert_eq!(cfg33.recursive_log_msg_cols, [16, 12, 8, 4]);
        assert_eq!(cfg33.fold_grinding_bits, [4, 5, 5, 5, 6]);

        let (cfg37, _) = super::affine_ladder_for(super::LigeritoProfile::FastAffine, 30, 6)
            .expect("m37 fast-affine");
        assert_eq!(cfg37.log_inv_rates, [1, 3, 5, 7, 9, 11]);
        assert_eq!(cfg37.recursive_ks, [4, 4, 4, 4, 4]);
        assert_eq!(cfg37.recursive_log_msg_cols, [20, 16, 12, 8, 4]);
        assert_eq!(cfg37.fold_grinding_bits, [4, 5, 5, 5, 5, 5]);
    }

    /// Batch grindings are computed at each affine level's own rate and query count.
    #[test]
    fn registered_ladders_batch_grinding() {
        use super::LigeritoProfile::{FastAffine, SlimAffine};
        for (profile, log_n, k, claim, consistency) in [
            (FastAffine, 17, 6, &[6, 8][..], &[9, 10][..]),
            (FastAffine, 25, 6, &[6, 7, 8, 9], &[9, 9, 10, 11]),
            (FastAffine, 26, 6, &[6, 7, 8, 9, 10], &[9, 9, 10, 11, 12]),
            (FastAffine, 30, 6, &[6, 7, 8, 9, 10, 11], &[9, 9, 10, 11, 12, 13]),
            (SlimAffine, 22, 5, &[6, 7, 8, 9], &[9, 10, 11, 11]),
        ] {
            let (cfg, _) = super::affine_ladder_for(profile, log_n, k).expect("registered");
            assert_eq!(cfg.claim_batch_grinding_bits, claim, "{profile:?} {log_n}");
            assert_eq!(
                cfg.consistency_batch_grinding_bits, consistency,
                "{profile:?} {log_n}"
            );
        }
    }

    #[test]
    fn slim_affine_ladder_is_registered() {
        let (cfg, _) = super::affine_ladder_for(super::LigeritoProfile::SlimAffine, 22, 5)
            .expect("m29 slim-affine");
        assert_eq!(cfg.log_inv_rates, [2, 4, 6, 8]);
        assert_eq!(cfg.queries, [119, 60, 41, 32]);
        assert_eq!(cfg.recursive_ks, [4, 4, 4]);
        assert_eq!(cfg.recursive_log_msg_cols, [13, 9, 5]);
        assert_eq!(cfg.fold_grinding_bits, [4, 5, 5, 5]);
        assert!(super::affine_ladder_for(super::LigeritoProfile::FastAffine, 15, 6).is_err());
        assert!(super::affine_ladder_for(super::LigeritoProfile::SlimAffine, 25, 6).is_err());
    }

    #[test]
    fn ligerito_proof_affine_packing_roundtrip_and_non_malleability() {
        use crate::pcs::ligerito::LigeritoProof;
        let fx = fixture(1);
        let packed = LigeritoProof::from_affine(fx.proof.clone());
        let unpacked = packed
            .try_into_affine(&fx.verifier)
            .expect("packed affine proof must unpack");
        assert_eq!(unpacked, fx.proof);
        assert!(verifies(&fx, &unpacked, fx.target));

        // Non-zero trailing padding (when n_grids + n_ov is odd) or wrong lengths must reject.
        let mut extra = packed.clone();
        extra.sumcheck_transcript.push(crate::pcs::ligerito::SumcheckMessage {
            u_0: F128::ZERO,
            u_2: F128::ZERO,
        });
        assert!(extra.try_into_affine(&fx.verifier).is_none());

        let mut bad_rec = packed.clone();
        bad_rec.recursive_proofs.pop();
        assert!(bad_rec.try_into_affine(&fx.verifier).is_none());

        let n_grids: usize = fx.verifier.initial_k + fx.verifier.recursive_ks.iter().sum::<usize>();
        let r = fx.verifier.recursive_steps;
        let n_ov: usize =
            fx.verifier.initial_k + fx.verifier.recursive_ks[..r - 1].iter().sum::<usize>();
        if (n_grids + n_ov) % 2 == 1 {
            let mut pad = packed.clone();
            pad.sumcheck_transcript.last_mut().unwrap().u_2 = F128::ONE;
            assert!(pad.try_into_affine(&fx.verifier).is_none());
        }
    }

    #[test]
    #[ignore = "microbenchmark: run explicitly with --ignored --nocapture"]
    fn bench_affine_vs_f256_m26_m32() {
        use std::time::Instant;

        use crate::{
            merkle::cap_layer,
            pcs::{
                commit::{PcsParams, commit_lane_major},
                ligerito::{LigeritoProfile, LigeritoProof, prover_config_for, verifier_config_for},
                ring_switch::build_eq_scaled_parallel,
            },
        };
        for &(m, log_n, initial_k, live_lanes) in &[
            (26usize, 19usize, 6usize, 58usize),
            (27, 20, 6, 58),
            (28, 21, 4, 14),
            (32, 25, 6, 58),
        ] {
            let cfg_aff = prover_config_for(log_n, initial_k, LigeritoProfile::FastAffine)
                .expect("fast-affine config");
            let vcfg_aff = verifier_config_for(log_n, initial_k, LigeritoProfile::FastAffine)
                .expect("fast-affine verifier config");
            let c0 = log_n - initial_k;
            let d = 1usize << c0;
            let mut rng = RandomChallenger::new(0xBEEF_0000 + m as u64);
            let mut q = vec![F128::ZERO; 1usize << log_n];
            for v in &mut q[..live_lanes * d] {
                *v = rng.sample_f128();
            }
            let point: Vec<F128> = (0..log_n).map(|_| rng.sample_f128()).collect();
            let low = build_eq_scaled_parallel(&point[..c0], F128::ONE);
            let blk = build_eq_scaled_parallel(&point[c0..], F128::ONE);
            let seeded: Vec<F128> = (0..live_lanes)
                .map(|l| {
                    q[l * d..(l + 1) * d]
                        .iter()
                        .zip(&low)
                        .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b)
                })
                .collect();
            let target = seeded
                .iter()
                .zip(&blk)
                .fold(F128::ZERO, |acc, (&s, &b)| acc + s * b);
            let params = PcsParams {
                m,
                log_inv_rate: 1,
                log_batch_size: initial_k,
                profile: LigeritoProfile::FastAffine,
                num_lanes: Some(live_lanes),
                merkle_hash: HashKind::Blake3,
            };
            let (_, pd) = commit_lane_major(&q, &params);
            let cap = cap_layer(&pd.merkle_tree, params.n_leaves(), cfg_aff.level_zero_cap_depth())
                .to_vec();
            let mut times = Vec::new();
            let mut proof_bytes = 0usize;
            let mut last_proof = None;
            for _ in 0..5 {
                let mut ch = FsChallenger::new(b"bench-affine");
                let q_run = q.clone();
                let seeded_run = seeded.clone();
                let t0 = Instant::now();
                let proof = prove_affine_l0(
                    &cfg_aff,
                    AffineL0::Lanes {
                        witness: q_run,
                        point: point.clone(),
                        gamma: F128::ONE,
                        seeded_stats: Some(seeded_run),
                        num_lanes: live_lanes,
                    },
                    target,
                    &pd.codeword,
                    &pd.merkle_tree,
                    &mut ch,
                );
                times.push(t0.elapsed().as_secs_f64() * 1e3);
                let packed = LigeritoProof::from_affine(proof.clone());
                proof_bytes = bincode::serialize(&packed).expect("serialize").len();
                last_proof = Some(proof);
            }
            let mut rotated = point.clone();
            rotated.rotate_left(c0);
            let mut ch_v = FsChallenger::new(b"bench-affine");
            let tv = Instant::now();
            let ok = verify_affine_l0(
                &vcfg_aff,
                last_proof.as_ref().unwrap(),
                log_n,
                target,
                &cap,
                (live_lanes, Some(&point[..c0])),
                |rs, _| {
                    let prefix = rotated
                        .iter()
                        .zip(rs)
                        .fold(F128::ONE, |acc, (&z, &r)| acc * (F128::ONE + z + r));
                    build_eq_scaled_parallel(&rotated[rs.len()..], prefix)
                },
                &mut ch_v,
            );
            let v_ms = tv.elapsed().as_secs_f64() * 1e3;
            assert!(ok, "m={m} fast-affine must verify");
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "[bench-affine] m={m} (log_n={log_n}, lanes={live_lanes}): median {:.2} ms (min {:.2} ms), verify {:.2} ms, proof {} B ({:.1} KiB)",
                times[2],
                times[0],
                v_ms,
                proof_bytes,
                proof_bytes as f64 / 1024.0
            );
        }
    }

    #[test]
    fn tampered_proofs_reject() {
        let fx = fixture(1);
        let one = F128::ONE;
        assert!(!verifies(&fx, &fx.proof, fx.target + one), "wrong target");
        let mut cases: Vec<(&str, AffineProof)> = Vec::new();
        for gi in [0, 4, 8] {
            for e in 0..5 {
                let mut p = fx.proof.clone();
                p.grids[gi][e] += one;
                cases.push(("grid", p));
            }
        }
        for (li, s) in [(0, 0), (0, 2), (1, 1), (2, 1)] {
            let mut p = fx.proof.clone();
            p.overflows[li][s] += one;
            cases.push(("overflow", p));
        }
        for i in [0, 31, 32, 33] {
            let mut p = fx.proof.clone();
            p.yr[i] += one;
            cases.push(("yr", p));
        }
        for li in 0..fx.proof.openings.len() {
            let mut p = fx.proof.clone();
            p.openings[li].opened_rows[0][0] += one;
            cases.push(("opened row", p));
        }
        for i in 0..fx.proof.ood_values.len() {
            let mut p = fx.proof.clone();
            p.ood_values[i] += one;
            cases.push(("ood value", p));
        }
        let mut p = fx.proof.clone();
        p.grids.pop();
        cases.push(("truncated grids", p));
        for (what, p) in &cases {
            assert!(!verifies(&fx, p, fx.target), "tampered {what} must reject");
        }
    }

    #[test]
    fn merged_open_fast_affine_roundtrip_and_tamper() {
        use crate::pcs::{
            DirectEqInd, OpeningGrinding, PackedDirectClaim, PackedDirectClaimRef, PaddingSpec,
            SkipPoint,
            commit::{PcsParams, commit_lane_major},
            ligerito::{LigeritoProfile, prover_config_for, verifier_config_for},
            open_batch_merged, verify_batch_merged,
        };
        let (m, log_n, initial_k, live_lanes) = (24usize, 17usize, 6usize, 46usize);
        let d = 1usize << (log_n - initial_k);
        let mut rng = RandomChallenger::new(0xAFF1_2424);
        let mut q = random_vec(&mut rng, live_lanes * d);
        q.resize(1usize << log_n, F128::ZERO);

        let params = PcsParams {
            m,
            log_inv_rate: 1,
            log_batch_size: initial_k,
            profile: LigeritoProfile::FastAffine,
            num_lanes: Some(live_lanes),
            merkle_hash: HashKind::Blake3,
        };
        let (commitment, pd) = commit_lane_major(&q, &params);
        let lig_p = prover_config_for(log_n, initial_k, LigeritoProfile::FastAffine)
            .expect("m24 fast-affine prover config");
        let lig_v = verifier_config_for(log_n, initial_k, LigeritoProfile::FastAffine)
            .expect("m24 fast-affine verifier config");
        let grinding = OpeningGrinding::per_challenge_128();

        let n_log = 12usize;
        let k_cols = 1usize << (log_n - n_log);
        let live_cols = (live_lanes * d) / (1usize << n_log);
        let mut heights = vec![1u64 << n_log; live_cols];
        heights.resize(k_cols, 0);
        let pt: Vec<F128> = (0..n_log).map(|_| rng.sample_f128()).collect();
        let mut full_pt = pt;
        full_pt.extend(std::iter::repeat_n(F128::ZERO, log_n - n_log));
        let eq = build_eq_table(&full_pt);
        let val = q
            .iter()
            .zip(&eq)
            .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);
        let pd_claim_owned = PackedDirectClaim {
            point: full_pt.clone(),
            value: val,
            eq_ind: DirectEqInd::EqPoint(full_pt.clone()),
        };
        let pd_claim = PackedDirectClaimRef {
            point: &full_pt,
            value: val,
        };

        let mut ch_p = FsChallenger::new(b"merged-fast-affine-test");
        let proof = open_batch_merged(
            q,
            None,
            &pd,
            &commitment,
            &[],
            &[],
            &[],
            &[pd_claim_owned],
            &PaddingSpec::dense(m),
            &heights,
            n_log,
            &lig_p,
            grinding,
            &mut ch_p,
        );

        let verify_with = |pr: &crate::pcs::MergedOpenProof, comm: &crate::pcs::Commitment| {
            let mut ch_v = FsChallenger::new(b"merged-fast-affine-test");
            verify_batch_merged(
                comm,
                &[],
                &[] as &[SkipPoint],
                &[],
                &[pd_claim],
                &heights,
                n_log,
                pr,
                &lig_v,
                grinding,
                &mut ch_v,
            )
        };
        verify_with(&proof, &commitment).expect("merged fast-affine must verify");

        // Non-empty split wrapper fields must reject.
        let mut bad_nonces = proof.clone();
        bad_nonces.inner.batching_nonces.push(0);
        assert!(verify_with(&bad_nonces, &commitment).is_err());

        // Tampered affine grid / overflow / yr / OOD must reject.
        let mut bad_grid = proof.clone();
        bad_grid.inner.ligerito.sumcheck_transcript_f256[0].u_0.c0 += F128::ONE;
        assert!(verify_with(&bad_grid, &commitment).is_err());

        let mut bad_tail = proof.clone();
        bad_tail.inner.ligerito.sumcheck_transcript[0].u_0 += F128::ONE;
        assert!(verify_with(&bad_tail, &commitment).is_err());

        let mut bad_yr = proof.clone();
        bad_yr.inner.ligerito.final_proof.yr[0] += F128::ONE;
        assert!(verify_with(&bad_yr, &commitment).is_err());

        // Cross-profile commitment mismatch (Fast vs FastAffine) must reject.
        let mut fast_comm = commitment.clone();
        fast_comm.params.profile = LigeritoProfile::Fast;
        let fast_v = verifier_config_for(log_n, initial_k, LigeritoProfile::Fast).unwrap();
        let mut ch_bad = FsChallenger::new(b"merged-fast-affine-test");
        assert!(
            verify_batch_merged(
                &fast_comm,
                &[],
                &[] as &[SkipPoint],
                &[],
                &[pd_claim],
                &heights,
                n_log,
                &proof,
                &fast_v,
                grinding,
                &mut ch_bad,
            )
            .is_err()
        );
    }

    #[test]
    fn streamed_l0_recompute_and_proof_match_codeword_bit_identical() {
        use super::recompute_l0_query_rows;
        use crate::{
            challenger::FsChallenger,
            pcs::{
                DirectEqInd, OpeningGrinding, PackedDirectClaim, PaddingSpec,
                commit::{PcsParams, commit_lane_major, commit_lane_major_streaming},
                ligerito::LigeritoProfile,
                open_batch_merged,
            },
        };
        for &(m, log_inv_rate, log_batch_size, lane_opt) in &[
            (15usize, 1usize, 3usize, None),
            (16, 2, 4, Some(11)),
            (24, 1, 6, Some(58)), // Slim/FastAffine regime (r > 0)
            (24, 1, 6, None),     // full 64 lanes (r > 0)
        ] {
            let params = PcsParams {
                m,
                log_inv_rate,
                log_batch_size,
                profile: LigeritoProfile::FastAffine,
                num_lanes: lane_opt,
                merkle_hash: crate::merkle::HashKind::Blake3,
            };
            let q_len = 1usize << params.log_msg_len();
            let d = 1usize << params.log_dim();
            let t = params.num_ntts();
            let mut q = vec![F128::ZERO; q_len];
            let live = if t > 4 { t - 2 } else { t };
            for lane in 0..live {
                for p in 0..d {
                    let x = ((lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ 3;
                    q[lane * d + p] = F128::new(x, x.rotate_left(13) ^ 0x1357);
                }
            }
            let (c_ref, pd_ref) = commit_lane_major(&q, &params);
            let (c_stream, pd_stream) = commit_lane_major_streaming(&q, &params);
            assert_eq!(c_ref.cap, c_stream.cap);
            assert_eq!(pd_ref.merkle_tree, pd_stream.merkle_tree);
            assert!(pd_stream.codeword.is_empty());

            // Check direct query recomputation against `pd_ref.codeword`.
            let queries: Vec<usize> = (0..17)
                .map(|i| (i * 7919 + 17) % params.n_positions())
                .collect();
            let recomputed = recompute_l0_query_rows(
                &q,
                (log_batch_size, params.log_dim()),
                log_inv_rate,
                t,
                &queries,
            );
            for (&pos, row) in queries.iter().zip(&recomputed) {
                assert_eq!(
                    row.as_slice(),
                    &pd_ref.codeword[pos * t..(pos + 1) * t],
                    "L0 query row mismatch m={m} t={t} pos={pos}"
                );
            }

            if m >= 24 {
                let log_n = params.log_msg_len();
                let n_log = 12usize;
                let k_cols = 1usize << (log_n - n_log);
                let live_cols = (t * d) / (1usize << n_log);
                let mut heights = vec![1u64 << n_log; live_cols];
                heights.resize(k_cols, 0);
                let full_pt: Vec<F128> = (0..log_n)
                    .map(|i| F128::new(0x1111_0000 + i as u64, 0x2222_0000 + i as u64))
                    .collect();
                let eq = build_eq_table(&full_pt);
                let val = q
                    .iter()
                    .zip(&eq)
                    .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);
                let pd_claim = PackedDirectClaim {
                    point: full_pt.clone(),
                    value: val,
                    eq_ind: DirectEqInd::EqPoint(full_pt),
                };
                let lig_c = params.ligerito_prover_config().unwrap();
                let mut ch_ref = FsChallenger::new(b"streamed-l0-test");
                let mut ch_stream = FsChallenger::new(b"streamed-l0-test");
                let pf_ref = open_batch_merged(
                    q.clone(),
                    None,
                    &pd_ref,
                    &c_ref,
                    &[],
                    &[],
                    &[],
                    &[pd_claim.clone()],
                    &PaddingSpec::dense(m),
                    &heights,
                    n_log,
                    &lig_c,
                    OpeningGrinding::disabled(),
                    &mut ch_ref,
                );
                let pf_stream = open_batch_merged(
                    q,
                    None,
                    &pd_stream,
                    &c_stream,
                    &[],
                    &[],
                    &[],
                    &[pd_claim],
                    &PaddingSpec::dense(m),
                    &heights,
                    n_log,
                    &lig_c,
                    OpeningGrinding::disabled(),
                    &mut ch_stream,
                );
                assert_eq!(
                    pf_ref.inner.ligerito, pf_stream.inner.ligerito,
                    "affine proof diverged for streamed L0 (m={m} t={t})"
                );
            }
        }
    }

    #[test]
    fn streamed_l0_r0_open_batch_merged_and_verify_bit_identical() {
        use super::{AffineL0, ProverConfig, VerifierConfig, prove_affine_l0};
        use crate::{
            challenger::FsChallenger,
            pcs::{
                DirectEqInd, OpeningGrinding, PackedDirectClaim, PackedDirectClaimRef,
                PaddingSpec,
                commit::{PcsParams, commit_lane_major, commit_lane_major_streaming},
                ligerito::LigeritoProfile,
                open_batch_merged, verify_batch_merged,
            },
        };
        let (m, log_inv_rate, log_batch_size, t, live) = (16usize, 2usize, 4usize, 11usize, 9usize);
        let params = PcsParams {
            m,
            log_inv_rate,
            log_batch_size,
            profile: LigeritoProfile::FastAffine,
            num_lanes: Some(t),
            merkle_hash: crate::merkle::HashKind::Blake3,
        };
        let log_n = params.log_msg_len(); // 9
        let c0 = params.log_dim(); // 5
        let d = 1usize << c0;
        let mut q = vec![F128::ZERO; 1usize << log_n];
        for lane in 0..live {
            for p in 0..d {
                let x = ((lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    ^ 7;
                q[lane * d + p] = F128::new(x, x.rotate_left(17) ^ 0x2468);
            }
        }

        let (c_ref, pd_ref) = commit_lane_major(&q, &params);
        let (c_stream, pd_stream) = commit_lane_major_streaming(&q, &params);
        assert_eq!(c_ref.cap, c_stream.cap);
        assert_eq!(pd_ref.merkle_tree, pd_stream.merkle_tree);
        assert!(pd_stream.codeword.is_empty());

        let q0 = crate::pcs::ligerito::udr_queries(log_inv_rate);

        // 1. Direct `prove_affine_l0` with `r == 0`: covers `li == r == 0` streamed L0 opening.
        let r0_cfg = ProverConfig {
            log_inv_rates: vec![log_inv_rate],
            recursive_steps: 0,
            initial_log_msg_cols: c0,
            initial_log_num_interleaved: log_batch_size,
            initial_k: log_batch_size,
            recursive_log_msg_cols: vec![],
            recursive_ks: vec![],
            queries: vec![q0],
            grinding_bits: vec![0],
            fold_grinding_bits: vec![0],
            claim_batch_grinding_bits: vec![0],
            consistency_batch_grinding_bits: vec![0],
            ood_samples: vec![1],
            merkle_hash: params.merkle_hash,
            stratified: vec![],
        }
        .with_default_stratified();
        let point: Vec<F128> = (0..log_n)
            .map(|i| F128::new(0x1111_0000 + i as u64, 0x2222_0000 + i as u64))
            .collect();
        let gamma = F128::new(0xDEAD_BEEF, 0xCAFE_BABE);
        let eq_r0 = build_eq_table(&point);
        let target_r0 = gamma
            * q.iter()
                .zip(&eq_r0)
                .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);
        let mut ch_r0_ref = FsChallenger::new(b"streamed-l0-r0-direct");
        let mut ch_r0_stream = FsChallenger::new(b"streamed-l0-r0-direct");
        let apf_ref = prove_affine_l0(
            &r0_cfg,
            AffineL0::Lanes {
                witness: q.clone(),
                point: point.clone(),
                gamma,
                seeded_stats: None,
                num_lanes: t,
            },
            target_r0,
            &pd_ref.codeword,
            &pd_ref.merkle_tree,
            &mut ch_r0_ref,
        );
        let apf_stream = prove_affine_l0(
            &r0_cfg,
            AffineL0::Lanes {
                witness: q.clone(),
                point,
                gamma,
                seeded_stats: None,
                num_lanes: t,
            },
            target_r0,
            &pd_stream.codeword,
            &pd_stream.merkle_tree,
            &mut ch_r0_stream,
        );
        assert_eq!(apf_ref.yr, apf_stream.yr);
        assert_eq!(apf_ref.openings.len(), 1);
        assert_eq!(apf_stream.openings.len(), 1);
        assert_eq!(
            apf_ref.openings[0].opened_rows, apf_stream.openings[0].opened_rows,
            "r == 0 streamed L0 opened rows diverged"
        );
        assert_eq!(
            apf_ref.openings[0].merkle_proof, apf_stream.openings[0].merkle_proof,
            "r == 0 streamed L0 merkle proof diverged"
        );

        // 2. Full `open_batch_merged` + `verify_batch_merged` at `m = 16` (`r == 1`, minimal merged affine).
        let lig_p = ProverConfig {
            log_inv_rates: vec![log_inv_rate, log_inv_rate + 2],
            recursive_steps: 1,
            initial_log_msg_cols: c0,
            initial_log_num_interleaved: log_batch_size,
            initial_k: log_batch_size,
            recursive_log_msg_cols: vec![c0 - 2],
            recursive_ks: vec![2],
            queries: vec![q0, crate::pcs::ligerito::udr_queries(log_inv_rate + 2)],
            grinding_bits: vec![0, 0],
            fold_grinding_bits: vec![0, 0],
            claim_batch_grinding_bits: vec![0, 0],
            consistency_batch_grinding_bits: vec![0, 0],
            ood_samples: vec![1, 1],
            merkle_hash: params.merkle_hash,
            stratified: vec![],
        }
        .with_default_stratified();
        let lig_v = VerifierConfig {
            log_inv_rates: lig_p.log_inv_rates.clone(),
            recursive_steps: lig_p.recursive_steps,
            initial_log_msg_cols: lig_p.initial_log_msg_cols,
            initial_log_num_interleaved: lig_p.initial_log_num_interleaved,
            initial_k: lig_p.initial_k,
            recursive_log_msg_cols: lig_p.recursive_log_msg_cols.clone(),
            recursive_ks: lig_p.recursive_ks.clone(),
            queries: lig_p.queries.clone(),
            grinding_bits: lig_p.grinding_bits.clone(),
            fold_grinding_bits: lig_p.fold_grinding_bits.clone(),
            claim_batch_grinding_bits: lig_p.claim_batch_grinding_bits.clone(),
            consistency_batch_grinding_bits: lig_p.consistency_batch_grinding_bits.clone(),
            ood_samples: lig_p.ood_samples.clone(),
            merkle_hash: lig_p.merkle_hash,
            stratified: lig_p.stratified.clone(),
        };

        let n_log = 5usize;
        let k_cols = 1usize << (log_n - n_log);
        let live_cols = (t * d) / (1usize << n_log);
        let mut heights = vec![1u64 << n_log; live_cols];
        heights.resize(k_cols, 0);
        let full_pt: Vec<F128> = (0..log_n)
            .map(|i| F128::new(0x1111_0000 + i as u64, 0x2222_0000 + i as u64))
            .collect();
        let eq = build_eq_table(&full_pt);
        let val = q
            .iter()
            .zip(&eq)
            .fold(F128::ZERO, |acc, (&a, &b)| acc + a * b);
        let pd_claim = PackedDirectClaim {
            point: full_pt.clone(),
            value: val,
            eq_ind: DirectEqInd::EqPoint(full_pt.clone()),
        };
        let pd_claim_ref = PackedDirectClaimRef {
            point: &full_pt,
            value: val,
        };

        let mut ch_ref = FsChallenger::new(b"streamed-l0-m16-test");
        let mut ch_stream = FsChallenger::new(b"streamed-l0-m16-test");
        let pf_ref = open_batch_merged(
            q.clone(),
            None,
            &pd_ref,
            &c_ref,
            &[],
            &[],
            &[],
            &[pd_claim.clone()],
            &PaddingSpec::dense(m),
            &heights,
            n_log,
            &lig_p,
            OpeningGrinding::disabled(),
            &mut ch_ref,
        );
        let pf_stream = open_batch_merged(
            q.clone(),
            None,
            &pd_stream,
            &c_stream,
            &[],
            &[],
            &[],
            &[pd_claim.clone()],
            &PaddingSpec::dense(m),
            &heights,
            n_log,
            &lig_p,
            OpeningGrinding::disabled(),
            &mut ch_stream,
        );
        assert_eq!(
            pf_ref.inner.ligerito, pf_stream.inner.ligerito,
            "m=16 streamed L0 affine proof diverged from materialized codeword"
        );

        let q_live = q[..t * d].to_vec();
        let (c_live, pd_live) = commit_lane_major_streaming(&q_live, &params);
        let mut ch_live = FsChallenger::new(b"streamed-l0-m16-test");
        let pf_live = open_batch_merged(
            q_live,
            None,
            &pd_live,
            &c_live,
            &[],
            &[],
            &[],
            &[pd_claim],
            &PaddingSpec::dense(m),
            &heights,
            n_log,
            &lig_p,
            OpeningGrinding::disabled(),
            &mut ch_live,
        );
        assert_eq!(
            pf_live, pf_stream,
            "live-lane-only q proof diverged from full-q proof"
        );

        let mut ch_v = FsChallenger::new(b"streamed-l0-m16-test");
        verify_batch_merged(
            &c_stream,
            &[],
            &[] as &[crate::pcs::SkipPoint],
            &[],
            &[pd_claim_ref],
            &heights,
            n_log,
            &pf_stream,
            &lig_v,
            OpeningGrinding::disabled(),
            &mut ch_v,
        )
        .expect("m=16 streamed L0 affine proof must verify");
    }
}
