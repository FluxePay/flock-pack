//! Grand-product permutation check via a **product-circuit GKR**.
//!
//! Proves that `f, g` over `B_μ` (`N = 2^μ`) are related by a permutation `σ`
//! through the grand-product identity
//!
//!   ∏_i (f_i + α·s_id(i) + β)  =  ∏_i (g_i + α·s_σ(i) + β)
//!
//! for random `α, β`, where `s_id` is the injective index tag and
//! `s_σ(i) = s_id(σ(i))`. (Plonk copy-constraints are the `f = g = w` case —
//! the relation the recursive-verifier wiring uses, `∏(w_i + α·i + β) =
//! ∏(w_i + α·σ(i) + β)`.) The two products are equal as polynomials in `α, β`
//! iff the multisets `{(f_i, s_id(i))} = {(g_i, s_σ(i))}` match.
//!
//! ## The GKR circuit (difference from the siblings)
//!
//! The retired `permutation` PIOP proved one grand product by committing the
//! product tree as a multilinear `v` and opening it. This module proves each grand
//! **product** with the classic product-tree GKR: a binary tree of plain
//! multiplication gates, with **no committed oracle and no field inversions**.
//! For an input vector `V_μ` of `2^μ` values,
//!
//!   V_k[i] = V_{k+1}[i] · V_{k+1}[i + 2^k]   (high-bit pairing),
//!
//! so `V_0` is the total product. Two such circuits are run — one for the LHS
//! vector `lhs_i = f_i + α·s_id(i) + β`, one for the RHS `rhs_i = g_i +
//! α·s_σ(i) + β` — and the verifier checks their roots are equal.
//!
//! ## Protocol
//!
//! Standard GKR, per product circuit. Reduce a claim `V_k(r_k)` (point `r_k ∈
//! F^k`) to a claim at layer `k+1`:
//!
//!   1. `V_k(r_k) = Σ_{x∈B_k} eq(r_k,x)·V_{k+1}(x,0)·V_{k+1}(x,1)` — a `k`-round
//!      eq-weighted **degree-2** sumcheck (Gruen eq-trick, Convention A: send
//!      bare core `(G(1), G(∞))`), reducing to a random `r' ∈ F^k`;
//!   2. the prover sends the two boundary values `V_{k+1}(r',0), V_{k+1}(r',1)`;
//!      the verifier checks the sumcheck's final value equals their product;
//!   3. sample `c_k`; collapse `(r',0),(r',1)` to `(r', c_k)` by linear
//!      interpolation — the next layer's point and claim `V_{k+1}(r', c_k)`.
//!
//! After `μ` layers the claim lands on `V_μ(ρ)` at `ρ ∈ F^μ`, checked against
//! the input value reconstructed from `f(ρ)` (resp. `g(ρ), s_σ(ρ)`) — affine in
//! the witness, so the verifier rebuilds it from the surfaced evals plus the
//! closed-form `s_id(ρ)` (resp. the verifier-known `s_σ(ρ)`).
//!
//! ## Scope & cost
//!
//! PIOP for the witness side, same contract as the retired `permutation`
//! PIOP: reduces
//! to MLE eval claims on the witness, returned in the claim type. **No PCS
//! commitment, no PCS opening, no inversions** — the proof is just the GKR
//! transcript (`O(μ²)` field elements) plus the witness evals, and the prover
//! is `O(N)` field multiplications.
//!
//! ## Which entry point
//!
//! Prefer [`prove_batched`] / [`verify_batched`]. It runs both circuits in
//! lockstep under one λ-combined sumcheck per layer instead of two independent
//! chains: half the rounds, half the round messages on the wire, and — the part
//! that matters downstream — a **single** reduction point `ρ`, so the witness
//! PCS opens `f, g, s_σ` at one point. [`prove`] keeps the two circuits
//! separate and lands `f` at `ρ_lhs` with `g, s_σ` at `ρ_rhs`. Measured at
//! μ=20 on an M4 Max: batched 7.6 ms vs 15.1 ms, proof 7.4 KiB vs 13.5 KiB.
//!
//! [`prove_batched`] additionally fuses each fold with the next round's message
//! (`fold_and_message`) and reconstructs `f(ρ)`/`g(ρ)` in closed form from the
//! final layer's collapse, so only `s_σ` — which has no closed form — costs an
//! `O(N)` MLE evaluation. [`prove`] does neither.
//!
//! (A sibling `logup_gkr` — a fractional **sum** GKR with an `a/b ⊕ c/d` gate —
//! exists on the `recursive-verifier` branch of `flock-dev`, not ported here.)

use std::{
    array::from_fn,
    env::var,
    mem::{replace, swap, take},
    sync::OnceLock,
    time::{Duration, Instant},
};

use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator, ParallelSliceMut,
};
use serde::{Deserialize, Serialize};

use crate::{
    challenger::{Challenger, grinding_target_for_degree, pow_target_for_bits},
    field::{F128, f128_slice::fold_pairs},
    fold_min_len,
    scratch::{give_f128, take_f128},
    sumcheck_round_min_len,
    zerocheck::univariate_skip::{SplitEqGhash, build_eq},
};

/// Permutation index type accepted by Product-GKR (`u32` for compact circuit
/// storage, `usize` for general callers and tests).
pub trait SigmaIndex: Copy + Sync {
    fn as_usize(self) -> usize;
}

impl SigmaIndex for usize {
    #[inline]
    fn as_usize(self) -> usize {
        self
    }
}

impl SigmaIndex for u32 {
    #[inline]
    fn as_usize(self) -> usize {
        self as usize
    }
}

// ---------------------------------------------------------------------------
// Proof / claim / error types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProductGkrError {
    /// `∏ lhs ≠ ∏ rhs`: the two grand products differ, so the witnesses are
    /// not a valid permuted pair.
    ProductMismatch,
    /// The two grand products agree but are zero. One zero leaf zeroes its
    /// product whatever the other leaves hold, so `0 = 0` says nothing about
    /// the multisets. A masked dead leaf is `w + 1` ([`LiveMask`]), which a
    /// committed dead word of `1` zeroes on both sides at once. An honest
    /// product is zero only when a fingerprint vanishes at the sampled
    /// challenges, an event the Schwartz–Zippel bound already counts.
    ZeroProduct,
    /// A per-layer sumcheck's final value disagreed with the product of the
    /// claimed boundary values.
    LayerCheckFailed,
    /// A final layer claim disagreed with the witness-derived input value.
    InputMismatch,
    /// The proof is not shaped for this `μ`: wrong number of layers, or a layer
    /// carrying the wrong number of sumcheck rounds. Returned rather than
    /// panicked so an untrusted proof cannot take the verifier down.
    MalformedProof,
    /// A Fiat--Shamir grinding witness was missing, superfluous, or did not
    /// satisfy the configured leading-zero predicate.
    InvalidGrinding,
}

// ---------------------------------------------------------------------------
// Field / polynomial helpers (shared shape with the sibling GKR module)
// ---------------------------------------------------------------------------

/// Basis for the identity tag `s_id`: `basis[i]` is the field element with bit
/// `i` set (requires `μ ≤ 128`).
/// `pub`: the recursion circuit's GKR replay computes `s_id(ρ)` from the same
/// closed form the verifier uses, so the two cannot drift.
pub fn s_id_basis(mu: usize) -> Vec<F128> {
    assert!(mu <= 128, "s_id needs μ ≤ 128 distinct bit positions");
    (0..mu)
        .map(|i| {
            if i < 64 {
                F128::new(1u64 << i, 0)
            } else {
                F128::new(0, 1u64 << (i - 64))
            }
        })
        .collect()
}

/// `s_id` on the hypercube: the field element whose bit pattern equals `idx`.
#[cfg(test)]
fn s_id_value(idx: usize, basis: &[F128]) -> F128 {
    let mut acc = F128::ZERO;
    for (i, b) in basis.iter().enumerate() {
        if (idx >> i) & 1 == 1 {
            acc += *b;
        }
    }
    acc
}

/// Closed-form MLE of `s_id` at `ρ`: `Σ_i basis_i · ρ_i`.
/// `pub`: see [`s_id_basis`].
pub fn s_id_eval(basis: &[F128], rho: &[F128]) -> F128 {
    let mut acc = F128::ZERO;
    for (b, r) in basis.iter().zip(rho) {
        acc += *b * *r;
    }
    acc
}

/// The whole `s_id` table over `B_μ`, built by doubling in `O(N)`.
fn build_s_id_vec(mu: usize, basis: &[F128]) -> Vec<F128> {
    let n = 1usize << mu;
    let mut v = vec![F128::ZERO; n];
    for (k, &bk) in basis.iter().enumerate() {
        let half = 1usize << k;
        let (lo, hi) = v.split_at_mut(half);
        if half >= (1 << 12) {
            hi[..half]
                .par_iter_mut()
                .zip(lo.par_iter())
                .for_each(|(dst, src)| *dst = *src + bk);
        } else {
            for (dst, src) in hi.iter_mut().zip(lo.iter()) {
                *dst = *src + bk;
            }
        }
    }
    v
}

/// Threshold for the embarrassingly-parallel gate loop. Overridable via
/// `FLOCK_GKR_GATE` for tuning.
///
/// At μ=20 this keeps the four widest layers — ~94% of the gate work — on the
/// pool while the geometrically shrinking tail runs serial instead of paying a
/// rayon dispatch per layer. Measured best-of-3 on an M4 Max: 0.86 ms here
/// against 1.22 ms at the previous `1<<12`.
const PAR_THRESHOLD_DEFAULT: usize = 1 << 16;

fn par_threshold() -> usize {
    static GATE: OnceLock<usize> = OnceLock::new();
    *GATE.get_or_init(|| {
        var("FLOCK_GKR_GATE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PAR_THRESHOLD_DEFAULT)
    })
}

/// Phase tracing, enabled by `GKR_TRACE=1`. Read once.
fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| var("GKR_TRACE").is_ok())
}

/// Print `label` with the elapsed time since `t`, then reset `t`. No-op unless
/// [`trace_on`].
fn tp(t: &mut Instant, label: &str) {
    if trace_on() {
        eprintln!(
            "  [prod-gkr] {label:<16} {:8.3} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        *t = Instant::now();
    }
}

/// Bind the low variable at `ρ`: `u[x] ← u[2x] + (u[2x] + u[2x+1])·ρ`, halving `u`.
fn fold_in_place(u: &mut Vec<F128>, rho: F128) {
    let half = u.len() / 2;
    match fold_min_len(half) {
        Some(min_len) => {
            const CH: usize = 1 << 14;
            let mut out = take_f128(half);
            out.par_chunks_mut(CH)
                .enumerate()
                .with_min_len(min_len.div_ceil(CH).max(1))
                .for_each(|(ci, oc)| {
                    fold_pairs(u, ci * CH, oc, rho);
                });
            let old = replace(u, out);
            give_f128(old);
        }
        None => {
            for x in 0..half {
                let a = u[2 * x];
                u[x] = a + (a + u[2 * x + 1]) * rho;
            }
            u.truncate(half);
        }
    }
}

/// Bind the low variable of a **borrowed** slice at `ρ`, returning the folded
/// half — the fold *is* the copy (no separate clone of a layer half).
fn fold_borrowed(src: &[F128], rho: F128) -> Vec<F128> {
    let half = src.len() / 2;
    // Pooled: every slot is written below, so the recycled buffer's stale
    // contents are overwritten.
    let mut out = take_f128(half);
    match fold_min_len(half) {
        Some(min_len) => {
            const CH: usize = 1 << 14;
            out.par_chunks_mut(CH)
                .enumerate()
                .with_min_len(min_len.div_ceil(CH).max(1))
                .for_each(|(ci, oc)| {
                    fold_pairs(src, ci * CH, oc, rho);
                });
        }
        None => {
            fold_pairs(src, 0, &mut out, rho);
        }
    }
    out
}

/// Bind the low variable of `src` at `ρ`, writing the folded half into
/// `dst[..src.len()/2]` — a caller-owned destination instead of a fresh
/// allocation.
fn fold_into(src: &[F128], rho: F128, dst: &mut [F128]) {
    let half = src.len() / 2;
    let out = &mut dst[..half];
    match fold_min_len(half) {
        Some(min_len) => {
            const CH: usize = 1 << 14;
            out.par_chunks_mut(CH)
                .enumerate()
                .with_min_len(min_len.div_ceil(CH).max(1))
                .for_each(|(ci, oc)| {
                    fold_pairs(src, ci * CH, oc, rho);
                });
        }
        None => {
            fold_pairs(src, 0, out, rho);
        }
    }
}

/// Fold four half-slices at `ρ` into `dst`, **and in the same pass** compute the
/// *next* round's λ-combined message over the values just folded.
fn fold_and_message(
    src: [&[F128]; 4],
    rho: F128,
    dst: [&mut [F128]; 4],
    lambda: F128,
    eq_next: Option<&SplitEqGhash>,
) -> Option<(F128, F128)> {
    let half = src[0].len() / 2;
    let [s0, s1, s2, s3] = src;
    let [d0, d1, d2, d3] = dst;

    let Some(eq) = eq_next else {
        for (s, d) in [s0, s1, s2, s3].into_iter().zip([d0, d1, d2, d3]) {
            fold_into(s, rho, d);
        }
        return None;
    };

    let lo = &eq.lo;
    let hi = &eq.hi;
    let block = lo.len();
    let n_blocks = hi.len();
    debug_assert_eq!(block * n_blocks, half / 2);
    // One hi-block owns `block` pairs of folded values, i.e. `2·block` outputs.
    let chunk = 2 * block;

    let body = |x_hi: usize, c: [&mut [F128]; 4]| -> (F128, F128) {
        let base = x_hi * chunk;
        let [c0, c1, c2, c3] = c;
        fold_pairs(s0, base, c0, rho);
        fold_pairs(s1, base, c1, rho);
        fold_pairs(s2, base, c2, rho);
        fold_pairs(s3, base, c3, rho);
        // Next round's message over this block's freshly folded values.
        let (mut acc1, mut acc_inf) = (F128::ZERO, F128::ZERO);
        for x_lo in 0..block {
            let (i0, i1) = (2 * x_lo, 2 * x_lo + 1);
            let v_one = c0[i1] * c1[i1] + lambda * (c2[i1] * c3[i1]);
            let v_inf = (c0[i0] + c0[i1]) * (c1[i0] + c1[i1])
                + lambda * ((c2[i0] + c2[i1]) * (c3[i0] + c3[i1]));
            let el = lo[x_lo];
            acc1 += el * v_one;
            acc_inf += el * v_inf;
        }
        let eh = hi[x_hi];
        (eh * acc1, eh * acc_inf)
    };

    let msg = match sumcheck_round_min_len(block * n_blocks, n_blocks) {
        Some(min_len) => d0[..half]
            .par_chunks_mut(chunk)
            .zip(d1[..half].par_chunks_mut(chunk))
            .zip(d2[..half].par_chunks_mut(chunk))
            .zip(d3[..half].par_chunks_mut(chunk))
            .with_min_len(min_len)
            .enumerate()
            .map(|(x_hi, (((c0, c1), c2), c3))| body(x_hi, [c0, c1, c2, c3]))
            .reduce(|| (F128::ZERO, F128::ZERO), |(a, b), (c, d)| (a + c, b + d)),
        None => {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for (x_hi, (((c0, c1), c2), c3)) in d0[..half]
                .chunks_mut(chunk)
                .zip(d1[..half].chunks_mut(chunk))
                .zip(d2[..half].chunks_mut(chunk))
                .zip(d3[..half].chunks_mut(chunk))
                .enumerate()
            {
                let (o, i) = body(x_hi, [c0, c1, c2, c3]);
                g_one += o;
                g_inf += i;
            }
            (g_one, g_inf)
        }
    };
    Some(msg)
}

/// Direct MLE evaluation of `table` (length `2^k`) at `point` (length `k`),
/// binding the low variable first.
fn mle_eval(table: &[F128], point: &[F128]) -> F128 {
    let Some((&first, rest)) = point.split_first() else {
        return table[0];
    };
    let mut t = fold_borrowed(table, first);
    for &r in rest {
        fold_in_place(&mut t, r);
    }
    t[0]
}

// ---------------------------------------------------------------------------
// The live mask: identity-padded dead cells (the SP1-style 0/1 padding)
// ---------------------------------------------------------------------------

/// The live-row structure of the batched product's leaf space: `counts[ι]`
/// live rows in slot ι's aligned `2^ν`-row subtree (the cell space's row-low
/// layout: leaf `x` lives in slot `x >> ν`, row `x & (2^ν − 1)`).
///
/// With a mask, a DEAD leaf becomes the multiplicative identity —
/// `leaf = live·(w + α·s + β) + (1 − live)` — so the grand product ranges
/// over the live fingerprint multiset only and the prover may skip dead
/// regions outright (each slot subtree is a live prefix over an all-ones
/// tail). σ must fix every dead cell (checked in debug). Soundness is the
/// same permutation argument restricted to the live set; the mask is
/// statement-derived (the declared counts), so no prover freedom enters.
///
/// The input checks stay CLOSED FORM because `w` is already zero on dead
/// cells and the selector multiplies only structural terms (char 2,
/// `−1 = +1`):
///
///   leaf = w + α·(live ⊙ s_id) + (β + 1)·live + 1
///   v̂(ρ) = ŵ(ρ) + α·M̂(ρ) + (β + 1)·livê(ρ) + 1
///
/// with `livê` ([`Self::live_eval`]) and `M̂` ([`Self::masked_id_eval`])
/// evaluated by O(#slots·ν) / O(#slots·ν²) prefix eq-sums over the aligned
/// live prefixes. On the σ side the deferred table becomes `live ⊙ s_σ`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveMask {
    pub nu: usize,
    /// Live rows per slot, `counts.len() = 2^(μ − ν)`.
    pub counts: Vec<usize>,
}

impl LiveMask {
    pub fn is_live(&self, x: usize) -> bool {
        (x & ((1usize << self.nu) - 1)) < self.counts[x >> self.nu]
    }

    /// `Σ_{i<n} eq(p, i)` over `|p|` LSB-first coordinates — the
    /// count-binding prefix sum, O(|p|). The prefix `[0, n)` decomposes
    /// into one aligned subcube per set bit of `n`; partition of unity
    /// makes each subcube's low part contribute exactly 1.
    pub fn eq_prefix_sum(p: &[F128], n: usize) -> F128 {
        if n >= 1usize << p.len() {
            return F128::ONE;
        }
        let mut acc = F128::ZERO;
        let mut run = F128::ONE;
        for j in (0..p.len()).rev() {
            if (n >> j) & 1 == 1 {
                acc += run * (F128::ONE + p[j]);
                run *= p[j];
            } else {
                run *= F128::ONE + p[j];
            }
        }
        acc
    }

    /// `Σ_{i<n} eq(p, i)·(Σ_j basis_j·i_j)` — the prefix eq-sum weighted by
    /// the identity tag's ROW part. Per subcube `C_t` of the prefix
    /// decomposition: bits above `t` are `n`'s (fixed), bit `t` is 0, bits
    /// below are free (contributing `p_j` each by partition of unity).
    fn eq_prefix_id_sum(p: &[F128], n: usize, basis: &[F128]) -> F128 {
        let nv = p.len();
        if n >= 1usize << nv {
            return basis
                .iter()
                .zip(p)
                .fold(F128::ZERO, |acc, (b, x)| acc + *b * *x);
        }
        let mut acc = F128::ZERO;
        let mut run = F128::ONE;
        for t in (0..nv).rev() {
            if (n >> t) & 1 == 1 {
                let cube = run * (F128::ONE + p[t]);
                let mut idsum = F128::ZERO;
                for (j, b) in basis.iter().enumerate().take(nv) {
                    if j > t {
                        if (n >> j) & 1 == 1 {
                            idsum += *b;
                        }
                    } else if j < t {
                        idsum += *b * p[j];
                    }
                }
                acc += cube * idsum;
                run *= p[t];
            } else {
                run *= F128::ONE + p[t];
            }
        }
        acc
    }

    /// `livê(ρ)` — the MLE of the live indicator at `ρ` (`|ρ| = μ`).
    pub fn live_eval(&self, rho: &[F128]) -> F128 {
        let (lo, hi) = rho.split_at(self.nu);
        let eq_hi = build_eq(hi);
        self.counts
            .iter()
            .zip(&eq_hi)
            .fold(F128::ZERO, |acc, (&n, &e)| {
                acc + e * Self::eq_prefix_sum(lo, n)
            })
    }

    /// `M̂(ρ)` — the MLE of `live ⊙ s_id` at `ρ`.
    pub fn masked_id_eval(&self, basis: &[F128], rho: &[F128]) -> F128 {
        let (lo, hi) = rho.split_at(self.nu);
        let eq_hi = build_eq(hi);
        let hi_basis = &basis[self.nu..];
        self.counts
            .iter()
            .enumerate()
            .zip(&eq_hi)
            .map(|((iota, &n), &e)| {
                let mut tag_hi = F128::ZERO;
                for (j, b) in hi_basis.iter().enumerate() {
                    if (iota >> j) & 1 == 1 {
                        tag_hi += *b;
                    }
                }
                e * (tag_hi * Self::eq_prefix_sum(lo, n)
                    + Self::eq_prefix_id_sum(lo, n, &basis[..self.nu]))
            })
            .fold(F128::ZERO, |acc, v| acc + v)
    }
}

// ---------------------------------------------------------------------------
// The grouped (live-prefix) layer pipeline — the live mask's phase 2b.
// ---------------------------------------------------------------------------
//
// Under a mask, every leaf beyond a slot's live prefix is EXACTLY 1, and
// constant-1 regions are invariant under both the product-layer build
// (1·1 = 1) and the sumcheck fold (1·(1+ρ) + 1·ρ = 1). So a layer is stored
// as per-group live prefixes over an implicit all-ones tail, and every pass
// touches live-proportional data: the layer build multiplies prefixes
// (merged length = max of the pair), folds halve prefixes, and round
// messages add a closed-form tail term — all-dead pairs contribute
// `(1 + λ)` to `G(1)` (and 0 to `G(∞)`, since `1 + 1 = 0` in char 2),
// weighted by the eq-mass of the tail range (prefix-sum arrays over the
// split eq tables). This is SP1's `padding_adjustment`, adapted to
// per-group tails. Values are IDENTICAL to the dense pipeline (XOR
// addition is exact), pinned by `grouped_matches_dense_masked`.

/// Build prefix sums of `lens` (length `lens.len() + 1`, last entry = total).
#[inline]
fn prefix_offsets(lens: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(lens.len() + 1);
    let mut acc = 0usize;
    offsets.push(0);
    for &l in lens {
        acc += l;
        offsets.push(acc);
    }
    offsets
}

/// Inner flat chunk size (in elements or pairs) for Rayon dispatch.
const GKR_PAR_CHUNK: usize = 1 << 14;

/// Element-wise GF(2^128) product `out[i] = a[i] * b[i]`.
#[inline(never)]
fn mul_slices(a: &[F128], b: &[F128], out: &mut [F128]) {
    let n = out.len();
    debug_assert!(a.len() >= n && b.len() >= n);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    {
        use crate::field::gf2_128::x86_64::{f128x2_loadu, f128x2_storeu, ghash_mul_x2};
        // SAFETY: target_feature gate guarantees avx2+vpclmulqdq; loop bounds
        // ensure all loads/stores stay within `n <= a.len(), b.len(), out.len()`.
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            let mut i = 0usize;
            let n4 = n & !3;
            while i < n4 {
                let a0 = f128x2_loadu(ap.add(i));
                let b0 = f128x2_loadu(bp.add(i));
                let a1 = f128x2_loadu(ap.add(i + 2));
                let b1 = f128x2_loadu(bp.add(i + 2));
                f128x2_storeu(op.add(i), ghash_mul_x2(a0, b0));
                f128x2_storeu(op.add(i + 2), ghash_mul_x2(a1, b1));
                i += 4;
            }
            let n2 = n & !1;
            while i < n2 {
                let a0 = f128x2_loadu(ap.add(i));
                let b0 = f128x2_loadu(bp.add(i));
                f128x2_storeu(op.add(i), ghash_mul_x2(a0, b0));
                i += 2;
            }
            if i < n {
                out[i] = a[i] * b[i];
            }
        }
        return;
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    for i in 0..n {
        out[i] = a[i] * b[i];
    }
}

/// Materialize one contiguous live leaf run:
/// `lhs[i] = f[i] + alpha * tag(start_x + i) + beta`
/// `rhs[i] = g[i] + alpha * tag(sigma[i]) + beta`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_leaves_run<S: SigmaIndex>(
    f: &[F128],
    g: &[F128],
    sigma: &[S],
    start_x: usize,
    alpha: F128,
    beta: F128,
    lhs: &mut [F128],
    rhs: &mut [F128],
) {
    let n = lhs.len();
    debug_assert!(f.len() >= n && g.len() >= n && sigma.len() >= n && rhs.len() >= n);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    {
        use core::arch::x86_64::{_mm256_set_epi64x, _mm256_xor_si256};

        use crate::field::gf2_128::x86_64::{
            f128x2_broadcast, f128x2_loadu, f128x2_storeu, ghash_mul_small_x2,
        };
        // SAFETY: target_feature gate guarantees avx2+vpclmulqdq; tags have hi == 0
        // as required by `ghash_mul_small_x2`; loop bounds stay strictly in slice bounds.
        unsafe {
            let alpha_x2 = f128x2_broadcast(alpha);
            let beta_x2 = f128x2_broadcast(beta);
            let fp = f.as_ptr();
            let gp = g.as_ptr();
            let lp = lhs.as_mut_ptr();
            let rp = rhs.as_mut_ptr();
            let mut i = 0usize;
            let n2 = n & !1;
            while i < n2 {
                let tx = _mm256_set_epi64x(
                    0,
                    (start_x + i + 1) as u64 as i64,
                    0,
                    (start_x + i) as u64 as i64,
                );
                let ts = _mm256_set_epi64x(
                    0,
                    sigma[i + 1].as_usize() as u64 as i64,
                    0,
                    sigma[i].as_usize() as u64 as i64,
                );
                let lf = f128x2_loadu(fp.add(i));
                let rg = f128x2_loadu(gp.add(i));
                let lv = _mm256_xor_si256(
                    _mm256_xor_si256(lf, beta_x2),
                    ghash_mul_small_x2(alpha_x2, tx),
                );
                let rv = _mm256_xor_si256(
                    _mm256_xor_si256(rg, beta_x2),
                    ghash_mul_small_x2(alpha_x2, ts),
                );
                f128x2_storeu(lp.add(i), lv);
                f128x2_storeu(rp.add(i), rv);
                i += 2;
            }
            if i < n {
                lhs[i] = f[i] + alpha * F128::new((start_x + i) as u64, 0) + beta;
                rhs[i] = g[i] + alpha * F128::new(sigma[i].as_usize() as u64, 0) + beta;
            }
        }
        return;
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    for i in 0..n {
        lhs[i] = f[i] + alpha * F128::new((start_x + i) as u64, 0) + beta;
        rhs[i] = g[i] + alpha * F128::new(sigma[i].as_usize() as u64, 0) + beta;
    }
}

/// Inner product `Σ_i eq_lo[i] * F128::new(sigma[i], 0)` with deferred
/// reduction on AVX2+VPCLMULQDQ (1 CLMUL per element since tags have `hi == 0`).
#[inline(never)]
fn sparse_sigma_dot<S: SigmaIndex>(eq_lo: &[F128], sigma: &[S]) -> F128 {
    let n = eq_lo.len();
    debug_assert_eq!(sigma.len(), n);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    {
        use core::arch::x86_64::{
            _mm_cvtsi128_si64, _mm_extract_epi64, _mm_xor_si128, _mm256_clmulepi64_epi128,
            _mm256_extracti128_si256, _mm256_set_epi64x, _mm256_setzero_si256, _mm256_xor_si256,
        };

        use crate::field::gf2_128::{F256Unreduced, x86_64::f128x2_loadu};
        // SAFETY: target_feature gate guarantees avx2+vpclmulqdq (which implies
        // sse4.1); loop stays strictly within slice bounds.
        unsafe {
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let ep = eq_lo.as_ptr();
            let mut i = 0usize;
            let n2 = n & !1;
            while i < n2 {
                let ex = f128x2_loadu(ep.add(i));
                let sy = _mm256_set_epi64x(
                    0,
                    sigma[i + 1].as_usize() as u64 as i64,
                    0,
                    sigma[i].as_usize() as u64 as i64,
                );
                acc0 = _mm256_xor_si256(acc0, _mm256_clmulepi64_epi128::<0x00>(ex, sy));
                acc1 = _mm256_xor_si256(acc1, _mm256_clmulepi64_epi128::<0x01>(ex, sy));
                i += 2;
            }
            let d0 = _mm_xor_si128(
                _mm256_extracti128_si256::<0>(acc0),
                _mm256_extracti128_si256::<1>(acc0),
            );
            let d1 = _mm_xor_si128(
                _mm256_extracti128_si256::<0>(acc1),
                _mm256_extracti128_si256::<1>(acc1),
            );
            let mut out = F256Unreduced {
                r0: _mm_cvtsi128_si64(d0) as u64,
                r1: (_mm_extract_epi64::<1>(d0) as u64) ^ (_mm_cvtsi128_si64(d1) as u64),
                r2: _mm_extract_epi64::<1>(d1) as u64,
                r3: 0,
            }
            .reduce();
            if i < n {
                out += eq_lo[i] * F128::new(sigma[i].as_usize() as u64, 0);
            }
            return out;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    {
        let mut acc = F128::ZERO;
        for i in 0..n {
            acc += eq_lo[i] * F128::new(sigma[i].as_usize() as u64, 0);
        }
        acc
    }
}

/// Inner product `Σ_i a[i] * b[i]` over `F128`, using `WideGhashX2` deferred
/// reduction on AVX2+VPCLMULQDQ. Bit-identical to scalar XOR accumulation.
#[inline(never)]
pub(crate) fn f128_dot_product(a: &[F128], b: &[F128]) -> F128 {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    {
        use crate::field::gf2_128::x86_64::{WideGhashX2, f128x2_loadu};
        // SAFETY: target_feature gate guarantees avx2+vpclmulqdq; loop stays in bounds.
        unsafe {
            let mut acc = WideGhashX2::zero();
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let mut i = 0usize;
            let n4 = n & !3;
            while i < n4 {
                acc.mul_acc(f128x2_loadu(ap.add(i)), f128x2_loadu(bp.add(i)));
                acc.mul_acc(f128x2_loadu(ap.add(i + 2)), f128x2_loadu(bp.add(i + 2)));
                i += 4;
            }
            let n2 = n & !1;
            while i < n2 {
                acc.mul_acc(f128x2_loadu(ap.add(i)), f128x2_loadu(bp.add(i)));
                i += 2;
            }
            let mut out = acc.fold().reduce();
            if i < n {
                out += a[i] * b[i];
            }
            return out;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    {
        let mut acc = F128::ZERO;
        for (&x, &y) in a.iter().zip(b) {
            acc += x * y;
        }
        acc
    }
}

/// Branch-free bulk message accumulation for pairs `x in x_start..x_end`
/// within a single `eq.hi` block (`lo[lo_start..lo_start + run]`), returning
/// `(one_l, inf_l, one_r, inf_r)` before multiplying by `hi[blk]` or `lambda`.
#[inline(never)]
fn gv_message_bulk_block(
    s0: &[F128],
    s1: &[F128],
    s2: &[F128],
    s3: &[F128],
    lo: &[F128],
    x_start: usize,
    lo_start: usize,
    run: usize,
) -> (F128, F128, F128, F128) {
    debug_assert!(2 * (x_start + run) <= s0.len());
    debug_assert!(2 * (x_start + run) <= s1.len());
    debug_assert!(2 * (x_start + run) <= s2.len());
    debug_assert!(2 * (x_start + run) <= s3.len());
    debug_assert!(lo_start + run <= lo.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    ))]
    {
        use core::arch::x86_64::{_mm256_permute2x128_si256, _mm256_xor_si256};

        use crate::field::gf2_128::x86_64::{WideGhashX2, f128x2_loadu, ghash_mul_x2};
        // SAFETY: target_feature gate guarantees avx2+vpclmulqdq; bounds checked above.
        unsafe {
            let p0 = s0.as_ptr();
            let p1 = s1.as_ptr();
            let p2 = s2.as_ptr();
            let p3 = s3.as_ptr();
            let pl = lo.as_ptr();
            let mut acc_one_l = WideGhashX2::zero();
            let mut acc_inf_l = WideGhashX2::zero();
            let mut acc_one_r = WideGhashX2::zero();
            let mut acc_inf_r = WideGhashX2::zero();
            let mut t = 0usize;
            let run2 = run & !1;
            while t < run2 {
                let x = x_start + t;
                let el = f128x2_loadu(pl.add(lo_start + t));

                let a_lo = f128x2_loadu(p0.add(2 * x));
                let a_hi = f128x2_loadu(p0.add(2 * x + 2));
                let a0 = _mm256_permute2x128_si256::<0x20>(a_lo, a_hi);
                let a1 = _mm256_permute2x128_si256::<0x31>(a_lo, a_hi);
                let a01 = _mm256_xor_si256(a0, a1);

                let b_lo = f128x2_loadu(p1.add(2 * x));
                let b_hi = f128x2_loadu(p1.add(2 * x + 2));
                let b0 = _mm256_permute2x128_si256::<0x20>(b_lo, b_hi);
                let b1 = _mm256_permute2x128_si256::<0x31>(b_lo, b_hi);
                let b01 = _mm256_xor_si256(b0, b1);

                acc_one_l.mul_acc(el, ghash_mul_x2(a1, b1));
                acc_inf_l.mul_acc(el, ghash_mul_x2(a01, b01));

                let c_lo = f128x2_loadu(p2.add(2 * x));
                let c_hi = f128x2_loadu(p2.add(2 * x + 2));
                let c0 = _mm256_permute2x128_si256::<0x20>(c_lo, c_hi);
                let c1 = _mm256_permute2x128_si256::<0x31>(c_lo, c_hi);
                let c01 = _mm256_xor_si256(c0, c1);

                let d_lo = f128x2_loadu(p3.add(2 * x));
                let d_hi = f128x2_loadu(p3.add(2 * x + 2));
                let d0 = _mm256_permute2x128_si256::<0x20>(d_lo, d_hi);
                let d1 = _mm256_permute2x128_si256::<0x31>(d_lo, d_hi);
                let d01 = _mm256_xor_si256(d0, d1);

                acc_one_r.mul_acc(el, ghash_mul_x2(c1, d1));
                acc_inf_r.mul_acc(el, ghash_mul_x2(c01, d01));
                t += 2;
            }
            let mut one_l = acc_one_l.fold().reduce();
            let mut inf_l = acc_inf_l.fold().reduce();
            let mut one_r = acc_one_r.fold().reduce();
            let mut inf_r = acc_inf_r.fold().reduce();
            if t < run {
                let x = x_start + t;
                let el = lo[lo_start + t];
                let (a0, a1) = (s0[2 * x], s0[2 * x + 1]);
                let (b0, b1) = (s1[2 * x], s1[2 * x + 1]);
                let (c0, c1) = (s2[2 * x], s2[2 * x + 1]);
                let (d0, d1) = (s3[2 * x], s3[2 * x + 1]);
                one_l += el * (a1 * b1);
                inf_l += el * ((a0 + a1) * (b0 + b1));
                one_r += el * (c1 * d1);
                inf_r += el * ((c0 + c1) * (d0 + d1));
            }
            return (one_l, inf_l, one_r, inf_r);
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq"
    )))]
    {
        let (mut one_l, mut inf_l, mut one_r, mut inf_r) =
            (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);
        for t in 0..run {
            let x = x_start + t;
            let el = lo[lo_start + t];
            let (a0, a1) = (s0[2 * x], s0[2 * x + 1]);
            let (b0, b1) = (s1[2 * x], s1[2 * x + 1]);
            let (c0, c1) = (s2[2 * x], s2[2 * x + 1]);
            let (d0, d1) = (s3[2 * x], s3[2 * x + 1]);
            one_l += el * (a1 * b1);
            inf_l += el * ((a0 + a1) * (b0 + b1));
            one_r += el * (c1 * d1);
            inf_r += el * ((c0 + c1) * (d0 + d1));
        }
        (one_l, inf_l, one_r, inf_r)
    }
}

/// A layer in compact grouped form: group `g`'s live prefix lives contiguously
/// at `buf[offsets[g]..offsets[g + 1]]` (`offsets[g + 1] - offsets[g] == lens[g]`);
/// entries beyond a prefix are implicitly `1` and are neither allocated nor read.
/// When `rows == 1`, a group IS one entry and `lens[g] ∈ {0, 1}` encodes
/// ones-vs-real.
struct GVec {
    buf: Vec<F128>,
    lens: Vec<usize>,
    offsets: Vec<usize>,
    rows: usize,
}

impl GVec {
    #[inline]
    fn val(&self, x: usize) -> F128 {
        let (g, r) = (x / self.rows, x % self.rows);
        if r < self.lens[g] {
            self.buf[self.offsets[g] + r]
        } else {
            F128::ONE
        }
    }

    #[inline]
    fn group(&self, g: usize) -> &[F128] {
        &self.buf[self.offsets[g]..self.offsets[g + 1]]
    }

    fn view(&self) -> GView<'_> {
        let total = *self.offsets.last().unwrap_or(&0);
        GView {
            buf: &self.buf[..total],
            meta: GViewMeta::Borrowed {
                lens: &self.lens,
                offsets: &self.offsets,
                off_base: 0,
            },
            rows: self.rows,
        }
    }

    /// The top-bit split into two halves (the batched sumcheck's `V(·,0)`,
    /// `V(·,1)`): multi-group layers split on the top GROUP bit; a
    /// single-group layer splits its rows. Zero-copy and zero-allocation.
    fn split(&self) -> (GView<'_>, GView<'_>) {
        if self.lens.len() >= 2 {
            let gh = self.lens.len() / 2;
            let mid = self.offsets[gh];
            let total = *self.offsets.last().unwrap();
            (
                GView {
                    buf: &self.buf[..mid],
                    meta: GViewMeta::Borrowed {
                        lens: &self.lens[..gh],
                        offsets: &self.offsets[..=gh],
                        off_base: 0,
                    },
                    rows: self.rows,
                },
                GView {
                    buf: &self.buf[mid..total],
                    meta: GViewMeta::Borrowed {
                        lens: &self.lens[gh..],
                        offsets: &self.offsets[gh..],
                        off_base: mid,
                    },
                    rows: self.rows,
                },
            )
        } else {
            let h = self.rows / 2;
            let len = self.lens[0];
            let lo_len = len.min(h);
            let hi_len = len.saturating_sub(h).min(h);
            (
                GView {
                    buf: &self.buf[..lo_len],
                    meta: GViewMeta::Single { len: [lo_len] },
                    rows: h,
                },
                GView {
                    buf: &self.buf[lo_len..lo_len + hi_len],
                    meta: GViewMeta::Single { len: [hi_len] },
                    rows: h,
                },
            )
        }
    }
}

enum GViewMeta<'a> {
    Borrowed {
        lens: &'a [usize],
        offsets: &'a [usize],
        off_base: usize,
    },
    Single {
        len: [usize; 1],
    },
}

/// A borrowed compact grouped slice (a split half, or a folded working vector
/// seen through its owner), with zero heap allocation.
struct GView<'a> {
    buf: &'a [F128],
    meta: GViewMeta<'a>,
    rows: usize,
}

impl GView<'_> {
    #[inline]
    fn lens(&self) -> &[usize] {
        match &self.meta {
            GViewMeta::Borrowed { lens, .. } => lens,
            GViewMeta::Single { len } => len,
        }
    }

    #[inline]
    fn val(&self, x: usize) -> F128 {
        let (g, r) = (x / self.rows, x % self.rows);
        let slice = self.group(g);
        if r < slice.len() {
            slice[r]
        } else {
            F128::ONE
        }
    }

    #[inline]
    fn group(&self, g: usize) -> &[F128] {
        match &self.meta {
            GViewMeta::Borrowed {
                offsets, off_base, ..
            } => &self.buf[offsets[g] - *off_base..offsets[g + 1] - *off_base],
            GViewMeta::Single { len } => {
                debug_assert_eq!(g, 0);
                &self.buf[..len[0]]
            }
        }
    }
}

/// Build one flat chunk `[chunk_start..chunk_start + lc.len())` of the
/// multi-group product layer below `(l, r)`, which share `lens` and `offsets`.
#[inline(never)]
fn gv_build_prev_pair_chunk(
    l: &GVec,
    r: &GVec,
    offsets: &[usize],
    chunk_start: usize,
    lc: &mut [F128],
    rc: &mut [F128],
) {
    let gh = l.lens.len() / 2;
    let chunk_end = chunk_start + lc.len();
    let mut pos = chunk_start;
    let mut out_off = 0usize;
    let mut g = offsets.partition_point(|&o| o <= pos) - 1;
    while pos < chunk_end {
        while offsets[g + 1] <= pos {
            g += 1;
        }
        let in_g_start = pos - offsets[g];
        let take = (offsets[g + 1] - pos).min(chunk_end - pos);
        let in_g_end = in_g_start + take;

        let (la_len, lb_len) = (l.lens[g], l.lens[g + gh]);
        let lo = la_len.min(lb_len);
        let la = l.group(g);
        let lb = l.group(g + gh);
        let ra = r.group(g);
        let rb = r.group(g + gh);

        let m_end = in_g_end.min(lo);
        if in_g_start < m_end {
            let m_len = m_end - in_g_start;
            mul_slices(
                &la[in_g_start..m_end],
                &lb[in_g_start..m_end],
                &mut lc[out_off..out_off + m_len],
            );
            mul_slices(
                &ra[in_g_start..m_end],
                &rb[in_g_start..m_end],
                &mut rc[out_off..out_off + m_len],
            );
        }
        let c_start = in_g_start.max(lo);
        if c_start < in_g_end {
            let c_off = out_off + (c_start - in_g_start);
            let c_len = in_g_end - c_start;
            let l_longer = if la_len >= lb_len { la } else { lb };
            let r_longer = if la_len >= lb_len { ra } else { rb };
            lc[c_off..c_off + c_len].copy_from_slice(&l_longer[c_start..in_g_end]);
            rc[c_off..c_off + c_len].copy_from_slice(&r_longer[c_start..in_g_end]);
        }

        pos += take;
        out_off += take;
        g += 1;
    }
}

/// Build the product layer below a matched pair of grouped layers `(l, r)`
/// (high-bit pairing) in a single flat parallel pass. Small layers run
/// sequentially with zero Rayon dispatch.
fn gv_build_prev_pair(l: &GVec, r: &GVec) -> (GVec, GVec) {
    debug_assert_eq!(l.lens, r.lens);
    debug_assert_eq!(l.rows, r.rows);
    if l.lens.len() >= 2 {
        let gh = l.lens.len() / 2;
        let rows = l.rows;
        let lens: Vec<usize> = (0..gh).map(|g| l.lens[g].max(l.lens[g + gh])).collect();
        let offsets = prefix_offsets(&lens);
        let total = offsets[gh];
        if total == 0 {
            return (
                GVec {
                    buf: Vec::new(),
                    lens: lens.clone(),
                    offsets: offsets.clone(),
                    rows,
                },
                GVec {
                    buf: Vec::new(),
                    lens,
                    offsets,
                    rows,
                },
            );
        }
        let mut l_buf = take_f128(total);
        let mut r_buf = take_f128(total);
        if total >= par_threshold() {
            l_buf[..total]
                .par_chunks_mut(GKR_PAR_CHUNK)
                .zip(r_buf[..total].par_chunks_mut(GKR_PAR_CHUNK))
                .enumerate()
                .for_each(|(ci, (lc, rc))| {
                    gv_build_prev_pair_chunk(l, r, &offsets, ci * GKR_PAR_CHUNK, lc, rc);
                });
        } else {
            gv_build_prev_pair_chunk(l, r, &offsets, 0, &mut l_buf[..total], &mut r_buf[..total]);
        }
        (
            GVec {
                buf: l_buf,
                lens: lens.clone(),
                offsets: offsets.clone(),
                rows,
            },
            GVec {
                buf: r_buf,
                lens,
                offsets,
                rows,
            },
        )
    } else {
        let h = l.rows / 2;
        let len = l.lens[0];
        let lp = len.min(h);
        let over = len.saturating_sub(h);
        let lens = vec![lp];
        let offsets = vec![0, lp];
        if lp == 0 {
            return (
                GVec {
                    buf: Vec::new(),
                    lens: lens.clone(),
                    offsets: offsets.clone(),
                    rows: h,
                },
                GVec {
                    buf: Vec::new(),
                    lens,
                    offsets,
                    rows: h,
                },
            );
        }
        let mut l_buf = take_f128(lp);
        let mut r_buf = take_f128(lp);
        if over > 0 {
            if over >= par_threshold() {
                l_buf[..over]
                    .par_chunks_mut(GKR_PAR_CHUNK)
                    .zip(r_buf[..over].par_chunks_mut(GKR_PAR_CHUNK))
                    .enumerate()
                    .for_each(|(ci, (lc, rc))| {
                        let base = ci * GKR_PAR_CHUNK;
                        let cnt = lc.len();
                        mul_slices(&l.buf[base..base + cnt], &l.buf[base + h..base + h + cnt], lc);
                        mul_slices(&r.buf[base..base + cnt], &r.buf[base + h..base + h + cnt], rc);
                    });
            } else {
                mul_slices(&l.buf[..over], &l.buf[h..h + over], &mut l_buf[..over]);
                mul_slices(&r.buf[..over], &r.buf[h..h + over], &mut r_buf[..over]);
            }
        }
        if over < lp {
            l_buf[over..lp].copy_from_slice(&l.buf[over..lp]);
            r_buf[over..lp].copy_from_slice(&r.buf[over..lp]);
        }
        (
            GVec {
                buf: l_buf,
                lens: lens.clone(),
                offsets: offsets.clone(),
                rows: h,
            },
            GVec {
                buf: r_buf,
                lens,
                offsets,
                rows: h,
            },
        )
    }
}

/// Fold one flat output chunk `[chunk_start..chunk_start + dst.len())` of a
/// compact grouped view at `rho`.
#[inline(never)]
fn fold_compact_chunk(
    v: &GView<'_>,
    offsets_out: &[usize],
    chunk_start: usize,
    dst: &mut [F128],
    rho: F128,
) {
    let chunk_end = chunk_start + dst.len();
    let mut pos = chunk_start;
    let mut out_off = 0usize;
    let mut g = offsets_out.partition_point(|&o| o <= pos) - 1;
    while pos < chunk_end {
        while offsets_out[g + 1] <= pos {
            g += 1;
        }
        let in_g_start = pos - offsets_out[g];
        let take = (offsets_out[g + 1] - pos).min(chunk_end - pos);
        let in_g_end = in_g_start + take;

        let len = v.lens()[g];
        let full = len / 2;
        let src = v.group(g);
        let p_end = in_g_end.min(full);
        if in_g_start < p_end {
            fold_pairs(src, in_g_start, &mut dst[out_off..out_off + (p_end - in_g_start)], rho);
        }
        if in_g_end > full {
            let a = src[len - 1];
            dst[out_off + (full - in_g_start)] = a + (a + F128::ONE) * rho;
        }

        pos += take;
        out_off += take;
        g += 1;
    }
}

/// Fold all FOUR compact grouped views at `rho` in one flat dispatch (or
/// sequentially below `par_threshold()`).
fn gv_fold4(vs: [&GView<'_>; 4], rho: F128) -> [GVec; 4] {
    let rows = vs[0].rows;
    debug_assert!(rows >= 2 && vs.iter().all(|v| v.rows == rows));
    let rows_out = rows / 2;
    let ng = vs[0].lens().len();
    let lens_out: [Vec<usize>; 4] =
        from_fn(|j| vs[j].lens().iter().map(|l| l.div_ceil(2)).collect());
    let offsets_out: [Vec<usize>; 4] = from_fn(|j| prefix_offsets(&lens_out[j]));
    let totals: [usize; 4] = from_fn(|j| offsets_out[j][ng]);
    let mut bufs: [Vec<F128>; 4] = from_fn(|j| {
        if totals[j] == 0 {
            Vec::new()
        } else {
            take_f128(totals[j])
        }
    });
    let work: usize = totals.iter().sum();
    if work >= par_threshold() {
        let mut tasks: Vec<(usize, usize, &mut [F128])> =
            Vec::with_capacity(work.div_ceil(GKR_PAR_CHUNK) + 4);
        for (j, buf) in bufs.iter_mut().enumerate() {
            for (ci, chunk) in buf[..totals[j]].chunks_mut(GKR_PAR_CHUNK).enumerate() {
                tasks.push((j, ci * GKR_PAR_CHUNK, chunk));
            }
        }
        tasks
            .into_par_iter()
            .for_each(|(j, chunk_start, chunk)| {
                fold_compact_chunk(vs[j], &offsets_out[j], chunk_start, chunk, rho);
            });
    } else {
        for (j, buf) in bufs.iter_mut().enumerate() {
            if totals[j] > 0 {
                fold_compact_chunk(vs[j], &offsets_out[j], 0, &mut buf[..totals[j]], rho);
            }
        }
    }
    let [b0, b1, b2, b3] = bufs;
    let [l0, l1, l2, l3] = lens_out;
    let [o0, o1, o2, o3] = offsets_out;
    [
        GVec {
            buf: b0,
            lens: l0,
            offsets: o0,
            rows: rows_out,
        },
        GVec {
            buf: b1,
            lens: l1,
            offsets: o1,
            rows: rows_out,
        },
        GVec {
            buf: b2,
            lens: l2,
            offsets: o2,
            rows: rows_out,
        },
        GVec {
            buf: b3,
            lens: l3,
            offsets: o3,
            rows: rows_out,
        },
    ]
}

fn gv_fold(v: &GView<'_>, rho: F128) -> GVec {
    let vlens = v.lens();
    if v.rows >= 2 {
        let rows = v.rows / 2;
        let ng = vlens.len();
        let lens: Vec<usize> = vlens.iter().map(|l| l.div_ceil(2)).collect();
        let offsets = prefix_offsets(&lens);
        let total = offsets[ng];
        if total == 0 {
            return GVec {
                buf: Vec::new(),
                lens,
                offsets,
                rows,
            };
        }
        let mut buf = take_f128(total);
        if total >= par_threshold() {
            buf[..total]
                .par_chunks_mut(GKR_PAR_CHUNK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    fold_compact_chunk(v, &offsets, ci * GKR_PAR_CHUNK, chunk, rho);
                });
        } else {
            fold_compact_chunk(v, &offsets, 0, &mut buf[..total], rho);
        }
        GVec {
            buf,
            lens,
            offsets,
            rows,
        }
    } else {
        let gh = vlens.len() / 2;
        let mut lens = Vec::with_capacity(gh);
        let mut buf = Vec::with_capacity(gh);
        for j in 0..gh {
            if vlens[2 * j] == 0 && vlens[2 * j + 1] == 0 {
                lens.push(0);
            } else {
                let a = v.val(2 * j);
                buf.push(a + (a + v.val(2 * j + 1)) * rho);
                lens.push(1);
            }
        }
        let offsets = prefix_offsets(&lens);
        GVec {
            buf,
            lens,
            offsets,
            rows: 1,
        }
    }
}

/// `Σ_{x ∈ [a, b)} lo[x mod B]·hi[x div B]` in O(1) from prefix-sum arrays
/// (`plo[i] = Σ_{j<i} lo[j]`, likewise `phi`; char 2: suffix = total + prefix).
fn range_eq_sum(lo: &[F128], hi: &[F128], plo: &[F128], phi: &[F128], a: usize, b: usize) -> F128 {
    if a >= b {
        return F128::ZERO;
    }
    let bsz = lo.len();
    let lo_total = plo[bsz];
    let (ba, ra) = (a / bsz, a % bsz);
    let (bb, rb) = (b / bsz, b % bsz);
    if ba == bb {
        return hi[ba] * (plo[rb] + plo[ra]);
    }
    let mut acc = hi[ba] * (lo_total + plo[ra]);
    acc += (phi[bb] + phi[ba + 1]) * lo_total;
    if rb > 0 {
        acc += hi[bb] * plo[rb];
    }
    acc
}

/// Evaluate one flat pair-space chunk `[chunk_start..chunk_end)` of `gv_message`,
/// returning `(one_l, inf_l, one_r, inf_r)` with `eq.hi` already applied and
/// `lambda` still factored out.
#[inline(never)]
fn gv_message_chunk(
    vs: [&GView<'_>; 4],
    pair_offsets: &[usize],
    pr: usize,
    lo: &[F128],
    hi: &[F128],
    chunk_start: usize,
    chunk_end: usize,
) -> (F128, F128, F128, F128) {
    let bsz = lo.len();
    debug_assert!(bsz.is_power_of_two());
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
    #[inline]
    fn rd(s: &[F128], r: usize) -> F128 {
        if r < s.len() { s[r] } else { F128::ONE }
    }

    let (mut p_one_l, mut p_inf_l, mut p_one_r, mut p_inf_r) =
        (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);
    let mut pos = chunk_start;
    let mut g = pair_offsets.partition_point(|&o| o <= pos) - 1;
    while pos < chunk_end {
        while pair_offsets[g + 1] <= pos {
            g += 1;
        }
        let x_start = pos - pair_offsets[g];
        let take = (pair_offsets[g + 1] - pos).min(chunk_end - pos);
        let x_end = x_start + take;

        let s0 = vs[0].group(g);
        let s1 = vs[1].group(g);
        let s2 = vs[2].group(g);
        let s3 = vs[3].group(g);
        let bulk_end = (s0.len().min(s1.len()).min(s2.len()).min(s3.len()) / 2).min(x_end);

        // Bulk [x_start..bulk_end): all four slices in bounds, branch-free,
        // split by eq.hi block so `hi[blk]` is applied once per block.
        let mut x = x_start;
        while x < bulk_end {
            let flat = g * pr + x;
            let blk = flat >> bshift;
            let lo_start = flat & bmask;
            let run = (bsz - lo_start).min(bulk_end - x);
            let (ol, il, or_, ir) =
                gv_message_bulk_block(s0, s1, s2, s3, lo, x, lo_start, run);
            let eh = hi[blk];
            p_one_l += eh * ol;
            p_inf_l += eh * il;
            p_one_r += eh * or_;
            p_inf_r += eh * ir;
            x += run;
        }

        // Tail [x..x_end): at least one slice ended (implicit 1s), still
        // factoring out `hi[blk]` and `lambda`.
        while x < x_end {
            let flat = g * pr + x;
            let blk = flat >> bshift;
            let lo_start = flat & bmask;
            let run = (bsz - lo_start).min(x_end - x);
            let (mut ol, mut il, mut or_, mut ir) =
                (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);
            for t in 0..run {
                let xt = x + t;
                let (r0, r1) = (2 * xt, 2 * xt + 1);
                let (a0, a1) = (rd(s0, r0), rd(s0, r1));
                let (b0, b1) = (rd(s1, r0), rd(s1, r1));
                let (c0, c1) = (rd(s2, r0), rd(s2, r1));
                let (d0, d1) = (rd(s3, r0), rd(s3, r1));
                let el = lo[lo_start + t];
                ol += el * (a1 * b1);
                il += el * ((a0 + a1) * (b0 + b1));
                or_ += el * (c1 * d1);
                ir += el * ((c0 + c1) * (d0 + d1));
            }
            let eh = hi[blk];
            p_one_l += eh * ol;
            p_inf_l += eh * il;
            p_one_r += eh * or_;
            p_inf_r += eh * ir;
            x += run;
        }

        pos += take;
        g += 1;
    }
    (p_one_l, p_inf_l, p_one_r, p_inf_r)
}

/// The batched round message over four compact grouped views (Convention A —
/// `G(1)`, `G(∞)` of `l0·l1 + λ·r0·r1` under the eq weights). Live pair
/// prefixes are summed directly; all-ones tail ranges contribute
/// `(1 + λ)·eq-mass` to `G(1)` only.
fn gv_message(
    vs: [&GView<'_>; 4],
    lambda: F128,
    eq: &SplitEqGhash,
    plo: &[F128],
    phi: &[F128],
) -> (F128, F128) {
    let (lo, hi) = (&eq.lo, &eq.hi);
    let rows = vs[0].rows;
    let ng = vs[0].lens().len();
    let one_plus_lambda = F128::ONE + lambda;
    if rows >= 2 {
        let pr = rows / 2;
        let mut pair_offsets = Vec::with_capacity(ng + 1);
        let mut total_pairs = 0usize;
        let mut tail_mass = F128::ZERO;
        pair_offsets.push(0);
        for g in 0..ng {
            let lmax = vs[0].lens()[g]
                .max(vs[1].lens()[g])
                .max(vs[2].lens()[g])
                .max(vs[3].lens()[g]);
            let lp = lmax.div_ceil(2).min(pr);
            total_pairs += lp;
            pair_offsets.push(total_pairs);
            tail_mass += range_eq_sum(lo, hi, plo, phi, g * pr + lp, (g + 1) * pr);
        }
        let (one_l, inf_l, one_r, inf_r) = if total_pairs == 0 {
            (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO)
        } else if total_pairs >= par_threshold() {
            (0..total_pairs.div_ceil(GKR_PAR_CHUNK))
                .into_par_iter()
                .map(|ci| {
                    let a = ci * GKR_PAR_CHUNK;
                    let b = (a + GKR_PAR_CHUNK).min(total_pairs);
                    gv_message_chunk(vs, &pair_offsets, pr, lo, hi, a, b)
                })
                .reduce(
                    || (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO),
                    |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
                )
        } else {
            gv_message_chunk(vs, &pair_offsets, pr, lo, hi, 0, total_pairs)
        };
        let g_one = one_l + lambda * one_r + one_plus_lambda * tail_mass;
        let g_inf = inf_l + lambda * inf_r;
        (g_one, g_inf)
    } else {
        // Group-pair space: at most 2^c pairs — iterate densely.
        let (mut one_l, mut inf_l, mut one_r, mut inf_r) =
            (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);
        for x in 0..ng / 2 {
            let (a0, a1) = (vs[0].val(2 * x), vs[0].val(2 * x + 1));
            let (b0, b1) = (vs[1].val(2 * x), vs[1].val(2 * x + 1));
            let (c0, c1) = (vs[2].val(2 * x), vs[2].val(2 * x + 1));
            let (d0, d1) = (vs[3].val(2 * x), vs[3].val(2 * x + 1));
            let el = lo[x % lo.len()] * hi[x / lo.len()];
            one_l += el * (a1 * b1);
            inf_l += el * ((a0 + a1) * (b0 + b1));
            one_r += el * (c1 * d1);
            inf_r += el * ((c0 + c1) * (d0 + d1));
        }
        (one_l + lambda * one_r, inf_l + lambda * inf_r)
    }
}

/// Fused chunk kernel for `gv_fold4_and_message`: folds all four compact
/// grouped views across output pair range `[pair_start..pair_end)` into
/// disjoint L2-hot output slices `dst[0..4]`, and immediately accumulates the
/// next round's `(one_l, inf_l, one_r, inf_r)` message from those freshly
/// folded slices without re-reading them from DRAM.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gv_fold4_and_message_chunk(
    vs: [&GView<'_>; 4],
    lens_out: &[Vec<usize>; 4],
    pair_offsets: &[usize],
    pr_out: usize,
    rho: F128,
    lo: &[F128],
    hi: &[F128],
    pair_start: usize,
    pair_end: usize,
    dst: [&mut [F128]; 4],
) -> (F128, F128, F128, F128) {
    let bsz = lo.len();
    debug_assert!(bsz.is_power_of_two());
    let (bmask, bshift) = (bsz - 1, bsz.trailing_zeros() as usize);
    #[inline]
    fn rd(s: &[F128], r: usize) -> F128 {
        if r < s.len() { s[r] } else { F128::ONE }
    }

    let (mut p_one_l, mut p_inf_l, mut p_one_r, mut p_inf_r) =
        (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);
    let mut out_off = [0usize; 4];
    let mut pos = pair_start;
    let mut g = pair_offsets.partition_point(|&o| o <= pos) - 1;
    while pos < pair_end {
        while pair_offsets[g + 1] <= pos {
            g += 1;
        }
        let x_start = pos - pair_offsets[g];
        let take = (pair_offsets[g + 1] - pos).min(pair_end - pos);
        let x_end = x_start + take;

        let mut slice_ranges = [(0usize, 0usize); 4];
        for j in 0..4usize {
            let len_out = lens_out[j][g];
            let e_start = (2 * x_start).min(len_out);
            let e_end = (2 * x_end).min(len_out);
            let e_cnt = e_end - e_start;
            let base_out = out_off[j];
            if e_cnt > 0 {
                let src = vs[j].group(g);
                let src_len = src.len();
                let full_pairs = src_len / 2;
                let p_end = e_end.min(full_pairs);
                if e_start < p_end {
                    fold_pairs(
                        src,
                        e_start,
                        &mut dst[j][base_out..base_out + (p_end - e_start)],
                        rho,
                    );
                }
                if e_end > full_pairs {
                    let a = src[src_len - 1];
                    dst[j][base_out + (full_pairs - e_start)] = a + (a + F128::ONE) * rho;
                }
            }
            slice_ranges[j] = (base_out, base_out + e_cnt);
            out_off[j] += e_cnt;
        }

        let s0 = &dst[0][slice_ranges[0].0..slice_ranges[0].1];
        let s1 = &dst[1][slice_ranges[1].0..slice_ranges[1].1];
        let s2 = &dst[2][slice_ranges[2].0..slice_ranges[2].1];
        let s3 = &dst[3][slice_ranges[3].0..slice_ranges[3].1];
        let bulk_end = (s0.len().min(s1.len()).min(s2.len()).min(s3.len()) / 2).min(take);

        let mut lx = 0usize;
        while lx < bulk_end {
            let flat = g * pr_out + (x_start + lx);
            let blk = flat >> bshift;
            let lo_start = flat & bmask;
            let run = (bsz - lo_start).min(bulk_end - lx);
            let (ol, il, or_, ir) = gv_message_bulk_block(s0, s1, s2, s3, lo, lx, lo_start, run);
            let eh = hi[blk];
            p_one_l += eh * ol;
            p_inf_l += eh * il;
            p_one_r += eh * or_;
            p_inf_r += eh * ir;
            lx += run;
        }

        while lx < take {
            let flat = g * pr_out + (x_start + lx);
            let blk = flat >> bshift;
            let lo_start = flat & bmask;
            let run = (bsz - lo_start).min(take - lx);
            let (mut ol, mut il, mut or_, mut ir) =
                (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO);
            for t in 0..run {
                let xt = lx + t;
                let (r0, r1) = (2 * xt, 2 * xt + 1);
                let (a0, a1) = (rd(s0, r0), rd(s0, r1));
                let (b0, b1) = (rd(s1, r0), rd(s1, r1));
                let (c0, c1) = (rd(s2, r0), rd(s2, r1));
                let (d0, d1) = (rd(s3, r0), rd(s3, r1));
                let el = lo[lo_start + t];
                ol += el * (a1 * b1);
                il += el * ((a0 + a1) * (b0 + b1));
                or_ += el * (c1 * d1);
                ir += el * ((c0 + c1) * (d0 + d1));
            }
            let eh = hi[blk];
            p_one_l += eh * ol;
            p_inf_l += eh * il;
            p_one_r += eh * or_;
            p_inf_r += eh * ir;
            lx += run;
        }

        pos += take;
        g += 1;
    }
    for j in 0..4 {
        debug_assert_eq!(out_off[j], dst[j].len());
    }
    (p_one_l, p_inf_l, p_one_r, p_inf_r)
}

/// Fused fold + next-round message for four compact grouped views (`rows >= 4`,
/// so folded `rows_out = rows / 2 >= 2`). Halves DRAM reads and Rayon barriers
/// across `prove_batched_grouped` layer sumchecks; bit-identical to separate
/// `gv_fold4` + `gv_message`.
fn gv_fold4_and_message(
    vs: [&GView<'_>; 4],
    rho: F128,
    lambda: F128,
    eq_next: &SplitEqGhash,
    plo_next: &[F128],
    phi_next: &[F128],
) -> ([GVec; 4], (F128, F128)) {
    let rows = vs[0].rows;
    debug_assert!(rows >= 4 && vs.iter().all(|v| v.rows == rows));
    let rows_out = rows / 2;
    let pr_out = rows_out / 2;
    let ng = vs[0].lens().len();
    let lens_out: [Vec<usize>; 4] =
        from_fn(|j| vs[j].lens().iter().map(|l| l.div_ceil(2)).collect());
    let offsets_out: [Vec<usize>; 4] = from_fn(|j| prefix_offsets(&lens_out[j]));
    let totals: [usize; 4] = from_fn(|j| offsets_out[j][ng]);
    let mut bufs: [Vec<F128>; 4] = from_fn(|j| {
        if totals[j] == 0 {
            Vec::new()
        } else {
            take_f128(totals[j])
        }
    });

    let (lo, hi) = (&eq_next.lo, &eq_next.hi);
    let one_plus_lambda = F128::ONE + lambda;
    let mut pair_offsets = Vec::with_capacity(ng + 1);
    let mut total_pairs = 0usize;
    let mut tail_mass = F128::ZERO;
    pair_offsets.push(0);
    for g in 0..ng {
        let lmax = lens_out[0][g]
            .max(lens_out[1][g])
            .max(lens_out[2][g])
            .max(lens_out[3][g]);
        let lp = lmax.div_ceil(2).min(pr_out);
        total_pairs += lp;
        pair_offsets.push(total_pairs);
        tail_mass += range_eq_sum(lo, hi, plo_next, phi_next, g * pr_out + lp, (g + 1) * pr_out);
    }

    let (one_l, inf_l, one_r, inf_r) = if total_pairs == 0 {
        (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO)
    } else if total_pairs >= par_threshold() {
        // 8192 pairs -> at most 16384 elements (256 KiB/buf), L2-hot per core.
        const CHUNK_PAIRS: usize = GKR_PAR_CHUNK / 2;
        let elem_bound = |j: usize, pos: usize| -> usize {
            if pos >= total_pairs {
                totals[j]
            } else {
                let g = pair_offsets.partition_point(|&o| o <= pos) - 1;
                let x = pos - pair_offsets[g];
                offsets_out[j][g] + (2 * x).min(lens_out[j][g])
            }
        };
        let n_chunks = total_pairs.div_ceil(CHUNK_PAIRS);
        let [b0, b1, b2, b3] = &mut bufs;
        let mut rem: [&mut [F128]; 4] = [
            &mut b0[..totals[0]],
            &mut b1[..totals[1]],
            &mut b2[..totals[2]],
            &mut b3[..totals[3]],
        ];
        let mut prev_bounds = [0usize; 4];
        let mut tasks: Vec<(usize, usize, [&mut [F128]; 4])> = Vec::with_capacity(n_chunks);
        for ci in 0..n_chunks {
            let pair_a = ci * CHUNK_PAIRS;
            let pair_b = (pair_a + CHUNK_PAIRS).min(total_pairs);
            let next_bounds: [usize; 4] = from_fn(|j| elem_bound(j, pair_b));
            let [r0, r1, r2, r3] = &mut rem;
            let (c0, t0) = take(r0).split_at_mut(next_bounds[0] - prev_bounds[0]);
            let (c1, t1) = take(r1).split_at_mut(next_bounds[1] - prev_bounds[1]);
            let (c2, t2) = take(r2).split_at_mut(next_bounds[2] - prev_bounds[2]);
            let (c3, t3) = take(r3).split_at_mut(next_bounds[3] - prev_bounds[3]);
            rem = [t0, t1, t2, t3];
            prev_bounds = next_bounds;
            tasks.push((pair_a, pair_b, [c0, c1, c2, c3]));
        }
        tasks
            .into_par_iter()
            .map(|(pair_a, pair_b, dst)| {
                gv_fold4_and_message_chunk(
                    vs,
                    &lens_out,
                    &pair_offsets,
                    pr_out,
                    rho,
                    lo,
                    hi,
                    pair_a,
                    pair_b,
                    dst,
                )
            })
            .reduce(
                || (F128::ZERO, F128::ZERO, F128::ZERO, F128::ZERO),
                |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 + b0, a1 + b1, a2 + b2, a3 + b3),
            )
    } else {
        let [b0, b1, b2, b3] = &mut bufs;
        gv_fold4_and_message_chunk(
            vs,
            &lens_out,
            &pair_offsets,
            pr_out,
            rho,
            lo,
            hi,
            0,
            total_pairs,
            [
                &mut b0[..totals[0]],
                &mut b1[..totals[1]],
                &mut b2[..totals[2]],
                &mut b3[..totals[3]],
            ],
        )
    };

    let msg = (
        one_l + lambda * one_r + one_plus_lambda * tail_mass,
        inf_l + lambda * inf_r,
    );
    let [b0, b1, b2, b3] = bufs;
    let [l0, l1, l2, l3] = lens_out;
    let [o0, o1, o2, o3] = offsets_out;
    (
        [
            GVec {
                buf: b0,
                lens: l0,
                offsets: o0,
                rows: rows_out,
            },
            GVec {
                buf: b1,
                lens: l1,
                offsets: o1,
                rows: rows_out,
            },
            GVec {
                buf: b2,
                lens: l2,
                offsets: o2,
                rows: rows_out,
            },
            GVec {
                buf: b3,
                lens: l3,
                offsets: o3,
                rows: rows_out,
            },
        ],
        msg,
    )
}

// ---------------------------------------------------------------------------
// Product circuit build + layer sumcheck round message
// ---------------------------------------------------------------------------

/// Build a product-circuit layer from the one below it (high-bit pairing): for
/// `i` in `[0, h)` with `h = 2^k`, `V_k[i] = V_{k+1}[i] · V_{k+1}[i + h]`.
fn build_layer(v_next: &[F128]) -> Vec<F128> {
    let h = v_next.len() / 2;
    let gate = |i: usize| v_next[i] * v_next[i + h];
    if h >= par_threshold() {
        (0..h).into_par_iter().map(gate).collect()
    } else {
        (0..h).map(gate).collect()
    }
}

// ---------------------------------------------------------------------------
// Single product-circuit GKR (prover + verifier halves)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Prover / Verifier (the permutation check)
// ---------------------------------------------------------------------------

fn observe_evals<C: Challenger>(ch: &mut C, evals: &[F128; 3]) {
    for e in evals {
        ch.observe_f128(*e);
    }
}

// ---------------------------------------------------------------------------
// Batched (shared-point) variant: run the two product circuits in lockstep, so
// both reduce to the SAME point ρ and the witness is opened ONCE.
// ---------------------------------------------------------------------------
//
// Each layer combines the two circuits' claims with a fresh `λ_k`:
//   V^L_k(r_k) ⊕ λ_k·V^R_k(r_k)
//     = Σ_x eq(r_k,x)·[V^L(x,0)V^L(x,1) ⊕ λ_k·V^R(x,0)V^R(x,1)],
// one `k`-round eq-weighted degree-2 sumcheck (Convention A). The pairing bit is
// shared, so after `μ` layers both circuits land on the same `ρ ∈ F^μ`, and
// `lhs(ρ) = w(ρ)+α·s_id(ρ)+β`, `rhs(ρ) = w(ρ)+α·s_σ(ρ)+β` share the single
// witness eval `w(ρ)` (= `f(ρ) = g(ρ)` for the copy-constraint `f=g=w` case).
// The verifier therefore needs just ONE evaluation of the committed witness —
// batchable as a single `PackedDirectClaim` into flock's opening.

const DOMAIN_BATCHED: &[u8] = b"flock-product-gkr-batched-v0";

/// One batched layer reduction (`layer k → k+1`): the `k`-round sumcheck
/// messages `(G(1), G(∞))` and the four boundary values
/// `V^L(r',0), V^L(r',1), V^R(r',0), V^R(r',1)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchedLayerProof {
    pub rounds: Vec<(F128, F128)>,
    pub vl0: F128,
    pub vl1: F128,
    pub vr0: F128,
    pub vr1: F128,
}

/// Batched product-GKR proof: both grand products' roots, the shared per-layer
/// reductions, and the (single-point) witness evals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrBatchedProof {
    pub top_lhs: F128,
    pub top_rhs: F128,
    pub layers: Vec<BatchedLayerProof>,
    pub f_eval: F128,       // f(ρ)
    pub g_eval: F128,       // g(ρ)
    pub s_sigma_eval: F128, // s_σ(ρ)
    /// PoW witnesses in transcript order: the initial product fingerprint,
    /// then for every layer its lambda, round, and closing challenges.
    #[serde(default)]
    pub grinding_nonces: Vec<u64>,
}

/// Fiat--Shamir grinding for the batched product-GKR permutation argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedGrinding {
    /// Nonzero enables the initial `(alpha, beta)` product fingerprint grind.
    /// Its actual target is lowered to cover the live product degree
    /// ([`Self::fingerprint_target_for`]).
    pub fingerprint_bits: u32,
    /// Linear batching challenge combining the two product circuits.
    pub lambda_bits: u32,
    /// Quadratic sumcheck challenge in each layer round.
    pub round_bits: u32,
    /// Linear challenge that collapses a layer's two boundary values.
    pub close_bits: u32,
}

impl BatchedGrinding {
    pub const fn disabled() -> Self {
        Self {
            fingerprint_bits: 0,
            lambda_bits: 0,
            round_bits: 0,
            close_bits: 0,
        }
    }

    pub const fn per_challenge_128() -> Self {
        Self {
            fingerprint_bits: 1,
            lambda_bits: 1,
            round_bits: 2,
            close_bits: 1,
        }
    }

    /// The fingerprint grind's PoW target
    /// ([`Challenger::grind_pow_below_and_sample_f128`]), `None` when disabled:
    /// the policy's `2^-fingerprint_bits`, lowered to cover the fingerprint's
    /// degree `L - 1` for `L` live leaves. Expected work is linear in `L`
    /// rather than rounding up to the next power of two; a transcript without
    /// targets grinds the covering bit count.
    #[inline]
    pub(crate) fn fingerprint_target_for(self, live_entries: usize) -> Option<u64> {
        (self.fingerprint_bits != 0).then(|| {
            pow_target_for_bits(self.fingerprint_bits)
                .min(grinding_target_for_degree(live_entries.saturating_sub(1)))
        })
    }

    #[inline]
    fn nonce_count(self, mu: usize, live_entries: usize) -> usize {
        usize::from(self.fingerprint_target_for(live_entries).is_some())
            + mu * usize::from(self.lambda_bits != 0)
            + (mu * mu.saturating_sub(1) / 2) * usize::from(self.round_bits != 0)
            + mu * usize::from(self.close_bits != 0)
    }
}

#[inline]
fn grind_sample<C: Challenger>(ch: &mut C, nonces: &mut Vec<u64>, bits: u32) -> F128 {
    if bits != 0 {
        let (nonce, challenge) = ch.grind_pow_and_sample_f128(bits);
        nonces.push(nonce);
        challenge
    } else {
        ch.sample_f128()
    }
}

/// Evaluation claims at the SINGLE shared point `ρ`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductGkrBatchedClaim {
    pub rho: Vec<F128>,
    pub f_eval: F128,
    pub g_eval: F128,
    pub s_sigma_eval: F128,
}

/// One eq-weighted degree-2 round for the λ-combined pair of product gates
/// `V^L(·,0)·V^L(·,1) ⊕ λ·V^R(·,0)·V^R(·,1)`, Convention A. `l0,l1` and `r0,r1`
/// are the (partially folded) half-slices of the two circuits.
fn batched_round_message(
    l0: &[F128],
    l1: &[F128],
    r0: &[F128],
    r1: &[F128],
    lambda: F128,
    eq: &SplitEqGhash,
) -> (F128, F128) {
    let lo = &eq.lo;
    let hi = &eq.hi;
    let block = lo.len();
    let n_blocks = hi.len();
    debug_assert_eq!(block * n_blocks, l0.len() / 2);

    let block_fn = |x_hi: usize| -> (F128, F128) {
        let x_base = x_hi * block;
        let (mut s1, mut s_inf) = (F128::ZERO, F128::ZERO);
        for x_lo in 0..block {
            let xp = x_base + x_lo;
            let (i0, i1) = (2 * xp, 2 * xp + 1);
            let v_one = l0[i1] * l1[i1] + lambda * (r0[i1] * r1[i1]);
            let v_inf = (l0[i0] + l0[i1]) * (l1[i0] + l1[i1])
                + lambda * ((r0[i0] + r0[i1]) * (r1[i0] + r1[i1]));
            let el = lo[x_lo];
            s1 += el * v_one;
            s_inf += el * v_inf;
        }
        let eh = hi[x_hi];
        (eh * s1, eh * s_inf)
    };

    match sumcheck_round_min_len(block * n_blocks, n_blocks) {
        Some(min_len) => (0..n_blocks)
            .into_par_iter()
            .with_min_len(min_len)
            .map(block_fn)
            .reduce(
                || (F128::ZERO, F128::ZERO),
                |(o0, i0), (o1, i1)| (o0 + o1, i0 + i1),
            ),
        None => {
            let (mut g_one, mut g_inf) = (F128::ZERO, F128::ZERO);
            for x_hi in 0..n_blocks {
                let (o, i) = block_fn(x_hi);
                g_one += o;
                g_inf += i;
            }
            (g_one, g_inf)
        }
    }
}

/// Input tables for [`prove_batched_impl`]: borrowed `(f, g)` slices, an owned
/// single table `w` (`f = g = w`), or per-GKR-slot live slices (`f = g`) that
/// avoid materializing a full `2^μ` buffer before leaf construction.
enum GkrInputs<'a> {
    Borrowed(&'a [F128], &'a [F128]),
    OwnedSame(Vec<F128>),
    SlotSlicesSame(Vec<&'a [F128]>),
}

impl<'a> GkrInputs<'a> {
    #[inline]
    fn len(&self, live: Option<&LiveMask>) -> usize {
        match self {
            Self::Borrowed(f, g) => {
                assert_eq!(g.len(), f.len());
                f.len()
            }
            Self::OwnedSame(w) => w.len(),
            Self::SlotSlicesSame(slots) => {
                let m = live.expect("SlotSlicesSame requires a LiveMask");
                assert_eq!(slots.len(), m.counts.len());
                slots.len() << m.nu
            }
        }
    }

    #[inline]
    fn slices(&self) -> (&[F128], &[F128]) {
        match self {
            Self::Borrowed(f, g) => (f, g),
            Self::OwnedSame(w) => (w.as_slice(), w.as_slice()),
            Self::SlotSlicesSame(_) => unreachable!("dense path does not use SlotSlicesSame"),
        }
    }

    #[inline]
    fn slot_slices(&self, iota: usize, base: usize, cnt: usize) -> (&[F128], &[F128]) {
        match self {
            Self::Borrowed(f, g) => (&f[base..base + cnt], &g[base..base + cnt]),
            Self::OwnedSame(w) => (&w[base..base + cnt], &w[base..base + cnt]),
            Self::SlotSlicesSame(slots) => {
                let s = &slots[iota][..cnt];
                (s, s)
            }
        }
    }

    #[inline]
    fn release(self) {
        if let Self::OwnedSame(w) = self {
            give_f128(w);
        }
    }
}

/// Batched prover: proves `f, g` related by `σ` with both product circuits run
/// in lockstep, reducing to a SINGLE point `ρ`. The caller must have absorbed
/// `f, g, σ` into `ch`.
pub fn prove_batched<C: Challenger, S: SigmaIndex>(
    f: &[F128],
    g: &[F128],
    sigma: &[S],
    live: Option<&LiveMask>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_with_grinding(f, g, sigma, live, BatchedGrinding::disabled(), ch)
}

/// [`prove_batched`] with an explicit Fiat--Shamir grinding policy.
pub fn prove_batched_with_grinding<C: Challenger, S: SigmaIndex>(
    f: &[F128],
    g: &[F128],
    sigma: &[S],
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_impl(
        GkrInputs::Borrowed(f, g),
        sigma,
        live,
        false,
        grinding,
        ch,
    )
}

/// Owned `f = g = w` twin of [`prove_batched_with_grinding`]: releases `w`
/// immediately after materializing the leaf layer (`L0`/`R0`) rather than
/// holding it live across all `μ` product layers and sumchecks.
pub fn prove_batched_self_owned_with_grinding<C: Challenger, S: SigmaIndex>(
    w: Vec<F128>,
    sigma: &[S],
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_impl(GkrInputs::OwnedSame(w), sigma, live, false, grinding, ch)
}

/// Masked `f = g` prover reading live entries directly from per-slot slices
/// (`slot_slices[q][..live.counts[q]]`), avoiding a `2^μ` intermediate buffer.
pub(crate) fn prove_batched_from_slot_slices_with_grinding<C: Challenger, S: SigmaIndex>(
    slot_slices: Vec<&[F128]>,
    sigma: &[S],
    live: &LiveMask,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_impl(
        GkrInputs::SlotSlicesSame(slot_slices),
        sigma,
        Some(live),
        false,
        grinding,
        ch,
    )
}

/// The DENSE pipeline forced under a mask — the grouped pipeline's
/// permanent differential oracle (`grouped_matches_dense_masked`).
#[cfg(test)]
pub(crate) fn prove_batched_dense_masked_for_tests<C: Challenger, S: SigmaIndex>(
    f: &[F128],
    g: &[F128],
    sigma: &[S],
    live: Option<&LiveMask>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    prove_batched_impl(
        GkrInputs::Borrowed(f, g),
        sigma,
        live,
        true,
        BatchedGrinding::disabled(),
        ch,
    )
}

/// A cheating prover's masked batched proof at `f = g = w` (no grinding):
/// the GKR runs over the leaves the verifier's input check actually
/// reconstructs, `w + α·s + β` on live cells and `w + 1` on dead ones —
/// where the honest prover writes `1`, because it takes dead words to be
/// zero. With every dead word zero the two agree; a dead word of `1`
/// zeroes both products. Every input claim is the true MLE at `ρ`, so the
/// proof passes every check except a product check. Returns the proof and
/// `ρ`.
#[cfg(test)]
pub(crate) fn forge_masked_batched_for_tests<C: Challenger, S: SigmaIndex>(
    w: &[F128],
    sigma: &[S],
    live: &LiveMask,
    ch: &mut C,
) -> (ProductGkrBatchedProof, Vec<F128>) {
    let n = w.len();
    let mu = n.trailing_zeros() as usize;
    ch.observe_label(DOMAIN_BATCHED);
    let alpha = ch.sample_f128();
    let beta = ch.sample_f128();
    let tag = |i: usize| F128::new(i as u64, 0);
    let leaves = |id: &dyn Fn(usize) -> usize| -> Vec<F128> {
        (0..n)
            .map(|x| {
                if live.is_live(x) {
                    w[x] + alpha * tag(id(x)) + beta
                } else {
                    w[x] + F128::ONE
                }
            })
            .collect()
    };
    let lhs = leaves(&|x| x);
    let rhs = leaves(&|x| sigma[x].as_usize());

    let mut l_layers: Vec<Vec<F128>> = vec![Vec::new(); mu + 1];
    let mut r_layers: Vec<Vec<F128>> = vec![Vec::new(); mu + 1];
    l_layers[mu] = lhs;
    r_layers[mu] = rhs;
    for k in (0..mu).rev() {
        l_layers[k] = build_layer(&l_layers[k + 1]);
        r_layers[k] = build_layer(&r_layers[k + 1]);
    }
    let top_lhs = l_layers[0][0];
    let top_rhs = r_layers[0][0];
    ch.observe_f128(top_lhs);
    ch.observe_f128(top_rhs);

    let mut r_pt: Vec<F128> = Vec::new();
    let mut layers = Vec::with_capacity(mu);
    let cap = 1usize << mu.saturating_sub(2);
    let mut cur: [Vec<F128>; 4] = from_fn(|_| vec![F128::ZERO; cap]);
    let mut nxt: [Vec<F128>; 4] = from_fn(|_| vec![F128::ZERO; cap]);
    for k in 0..mu {
        let lambda = ch.sample_f128();
        let h = 1usize << k;
        let mut len = 0usize;
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k + 1);
        let mut pending = if k > 0 {
            let (l0s, l1s) = l_layers[k + 1].split_at(h);
            let (r0s, r1s) = r_layers[k + 1].split_at(h);
            let eq = SplitEqGhash::new(&r_pt[1..k]);
            Some(batched_round_message(l0s, l1s, r0s, r1s, lambda, &eq))
        } else {
            None
        };
        for i in 0..k {
            let (g1, g_inf) = pending.expect("round message produced");
            ch.observe_f128(g1);
            ch.observe_f128(g_inf);
            let rho = ch.sample_f128();
            rounds.push((g1, g_inf));
            r_prime.push(rho);
            let eq_next = (i + 1 < k).then(|| SplitEqGhash::new(&r_pt[i + 2..k]));
            if i == 0 {
                let (l0s, l1s) = l_layers[k + 1].split_at(h);
                let (r0s, r1s) = r_layers[k + 1].split_at(h);
                let [d0, d1, d2, d3] = &mut cur;
                pending = fold_and_message(
                    [l0s, l1s, r0s, r1s],
                    rho,
                    [d0, d1, d2, d3].map(|d| d.as_mut_slice()),
                    lambda,
                    eq_next.as_ref(),
                );
                len = h / 2;
            } else {
                let src = [
                    &cur[0][..len],
                    &cur[1][..len],
                    &cur[2][..len],
                    &cur[3][..len],
                ];
                let [d0, d1, d2, d3] = &mut nxt;
                pending = fold_and_message(
                    src,
                    rho,
                    [d0, d1, d2, d3].map(|d| d.as_mut_slice()),
                    lambda,
                    eq_next.as_ref(),
                );
                len /= 2;
                swap(&mut cur, &mut nxt);
            }
        }
        let (vl0, vl1, vr0, vr1) = if k == 0 {
            (
                l_layers[1][0],
                l_layers[1][1],
                r_layers[1][0],
                r_layers[1][1],
            )
        } else {
            (cur[0][0], cur[1][0], cur[2][0], cur[3][0])
        };
        for v in [vl0, vl1, vr0, vr1] {
            ch.observe_f128(v);
        }
        layers.push(BatchedLayerProof {
            rounds,
            vl0,
            vl1,
            vr0,
            vr1,
        });
        let c_k = ch.sample_f128();
        r_prime.push(c_k);
        r_pt = r_prime;
    }

    let w_eval = mle_eval(w, &r_pt);
    let s_sigma_eval = sparse_sigma_eval(sigma, live, &r_pt);
    observe_evals(ch, &[w_eval, w_eval, s_sigma_eval]);
    let proof = ProductGkrBatchedProof {
        top_lhs,
        top_rhs,
        layers,
        f_eval: w_eval,
        g_eval: w_eval,
        s_sigma_eval,
        grinding_nonces: Vec::new(),
    };
    (proof, r_pt)
}

/// Evaluate one flat live-element chunk `[chunk_start..chunk_end)` of the
/// sparse masked σ MLE `Σ eq_hi(slot) * eq_lo(row) * tag(σ(x))`.
#[inline(never)]
fn sparse_sigma_eval_chunk<S: SigmaIndex>(
    sigma: &[S],
    offsets: &[usize],
    nu: usize,
    eq_lo: &[F128],
    eq_hi: &[F128],
    chunk_start: usize,
    chunk_end: usize,
) -> F128 {
    let mut total = F128::ZERO;
    let mut pos = chunk_start;
    let mut g = offsets.partition_point(|&o| o <= pos) - 1;
    while pos < chunk_end {
        while offsets[g + 1] <= pos {
            g += 1;
        }
        let r_start = pos - offsets[g];
        let take = (offsets[g + 1] - pos).min(chunk_end - pos);
        let base = (g << nu) + r_start;
        let dot = sparse_sigma_dot(&eq_lo[r_start..r_start + take], &sigma[base..base + take]);
        total += eq_hi[g] * dot;
        pos += take;
        g += 1;
    }
    total
}

/// The sparse masked σ evaluation: `Σ_live eq_lo(row)·eq_hi(slot)·tag(σ(x))`
/// — O(live + 2^ν + 2^c), exact under XOR addition, identical to the dense
/// masked-table MLE.
fn sparse_sigma_eval<S: SigmaIndex>(sigma: &[S], m: &LiveMask, rho: &[F128]) -> F128 {
    let (lo, hi) = rho.split_at(m.nu);
    let eq_lo = build_eq(lo);
    let eq_hi = build_eq(hi);
    let offsets = prefix_offsets(&m.counts);
    let live_total = *offsets.last().unwrap_or(&0);
    if live_total == 0 {
        return F128::ZERO;
    }
    if live_total >= par_threshold() {
        (0..live_total.div_ceil(GKR_PAR_CHUNK))
            .into_par_iter()
            .map(|ci| {
                let a = ci * GKR_PAR_CHUNK;
                let b = (a + GKR_PAR_CHUNK).min(live_total);
                sparse_sigma_eval_chunk(sigma, &offsets, m.nu, &eq_lo, &eq_hi, a, b)
            })
            .reduce(|| F128::ZERO, |a, b| a + b)
    } else {
        sparse_sigma_eval_chunk(sigma, &offsets, m.nu, &eq_lo, &eq_hi, 0, live_total)
    }
}

/// Fill one flat live-element chunk `[chunk_start..chunk_start + lc.len())` of
/// the compact leaf buffers `(lhs_buf, rhs_buf)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_leaves_chunk<S: SigmaIndex>(
    inputs: &GkrInputs<'_>,
    sigma: &[S],
    counts: &[usize],
    offsets: &[usize],
    rows: usize,
    alpha: F128,
    beta: F128,
    chunk_start: usize,
    lc: &mut [F128],
    rc: &mut [F128],
) {
    let chunk_end = chunk_start + lc.len();
    let mut pos = chunk_start;
    let mut out_off = 0usize;
    let mut g = offsets.partition_point(|&o| o <= pos) - 1;
    while pos < chunk_end {
        while offsets[g + 1] <= pos {
            g += 1;
        }
        let r_start = pos - offsets[g];
        let take = (offsets[g + 1] - pos).min(chunk_end - pos);
        let base = g * rows;
        let (f_slot, g_slot) = inputs.slot_slices(g, base, counts[g]);
        build_leaves_run(
            &f_slot[r_start..r_start + take],
            &g_slot[r_start..r_start + take],
            &sigma[base + r_start..base + r_start + take],
            base + r_start,
            alpha,
            beta,
            &mut lc[out_off..out_off + take],
            &mut rc[out_off..out_off + take],
        );
        pos += take;
        out_off += take;
        g += 1;
    }
}

/// The GROUPED masked pipeline: compact live-prefix leaves, prefix-only
/// layer building and folds, flat Rayon dispatch, and round messages with
/// closed-form all-ones tails. Transcript-identical to the dense masked
/// pipeline (the `grouped_matches_dense_masked` oracle).
fn prove_batched_grouped<C: Challenger, S: SigmaIndex>(
    inputs: GkrInputs<'_>,
    sigma: &[S],
    m: &LiveMask,
    alpha: F128,
    beta: F128,
    grinding: BatchedGrinding,
    grinding_nonces: &mut Vec<u64>,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    let n = inputs.len(Some(m));
    let mu = n.trailing_zeros() as usize;
    assert!(mu <= 64, "s_id-as-index needs μ ≤ 64");
    let rows = 1usize << m.nu;
    let offsets = prefix_offsets(&m.counts);
    let live_total = *offsets.last().unwrap_or(&0);
    let mut t = Instant::now();

    // Compact leaves: allocate and write only the `live_total` live cells;
    // tails are implicit 1s. Single flat chunk dispatch, zero nested Rayon.
    let (mut lhs_buf, mut rhs_buf) = if live_total == 0 {
        (Vec::new(), Vec::new())
    } else {
        (take_f128(live_total), take_f128(live_total))
    };
    if live_total > 0 {
        if live_total >= par_threshold() {
            lhs_buf[..live_total]
                .par_chunks_mut(GKR_PAR_CHUNK)
                .zip(rhs_buf[..live_total].par_chunks_mut(GKR_PAR_CHUNK))
                .enumerate()
                .for_each(|(ci, (lc, rc))| {
                    build_leaves_chunk(
                        &inputs,
                        sigma,
                        &m.counts,
                        &offsets,
                        rows,
                        alpha,
                        beta,
                        ci * GKR_PAR_CHUNK,
                        lc,
                        rc,
                    );
                });
        } else {
            build_leaves_chunk(
                &inputs,
                sigma,
                &m.counts,
                &offsets,
                rows,
                alpha,
                beta,
                0,
                &mut lhs_buf[..live_total],
                &mut rhs_buf[..live_total],
            );
        }
    }
    // Inputs are consumed; release owned `w` (if any) before allocating layers.
    inputs.release();
    let lhs = GVec {
        buf: lhs_buf,
        lens: m.counts.clone(),
        offsets: offsets.clone(),
        rows,
    };
    let rhs = GVec {
        buf: rhs_buf,
        lens: m.counts.clone(),
        offsets,
        rows,
    };
    tp(&mut t, "  leaves(grouped)");

    // Layer stack, built downward: stack[d] is layer `mu - d`.
    let mut l_layers: Vec<GVec> = Vec::with_capacity(mu + 1);
    let mut r_layers: Vec<GVec> = Vec::with_capacity(mu + 1);
    l_layers.push(lhs);
    r_layers.push(rhs);
    for d in 0..mu {
        let (nl, nr) = gv_build_prev_pair(&l_layers[d], &r_layers[d]);
        l_layers.push(nl);
        r_layers.push(nr);
    }
    let top_l = l_layers.pop().unwrap();
    let top_r = r_layers.pop().unwrap();
    let top_lhs = top_l.val(0);
    let top_rhs = top_r.val(0);
    if !top_l.buf.is_empty() {
        give_f128(top_l.buf);
    }
    if !top_r.buf.is_empty() {
        give_f128(top_r.buf);
    }
    ch.observe_f128(top_lhs);
    ch.observe_f128(top_rhs);
    tp(&mut t, "  build-layers(grouped)");

    let mut r_pt: Vec<F128> = Vec::new();
    let mut layers = Vec::with_capacity(mu);
    let (mut claim_l, mut claim_r) = (F128::ZERO, F128::ZERO);
    let (mut d_eq, mut d_msg, mut d_fold) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let t_sc_total = Instant::now();
    let build_eq_prefix = |pt: &[F128]| -> (SplitEqGhash, Vec<F128>, Vec<F128>) {
        let eq = SplitEqGhash::new(pt);
        let mut plo = Vec::with_capacity(eq.lo.len() + 1);
        plo.push(F128::ZERO);
        for &e in &eq.lo {
            let last = *plo.last().unwrap();
            plo.push(last + e);
        }
        let mut phi = Vec::with_capacity(eq.hi.len() + 1);
        phi.push(F128::ZERO);
        for &e in &eq.hi {
            let last = *phi.last().unwrap();
            phi.push(last + e);
        }
        (eq, plo, phi)
    };
    for k in 0..mu {
        let lambda = grind_sample(ch, grinding_nonces, grinding.lambda_bits);
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k + 1);
        let layer_l = l_layers.pop().unwrap();
        let layer_r = r_layers.pop().unwrap();
        let (l0v, l1v) = layer_l.split();
        let (r0v, r1v) = layer_r.split();
        let mut cur: Option<[GVec; 4]> = None;
        let mut pending = if k > 0 {
            let t_ph = Instant::now();
            let (eq, plo, phi) = build_eq_prefix(&r_pt[1..k]);
            d_eq += t_ph.elapsed();
            let t_ph = Instant::now();
            let msg = gv_message([&l0v, &l1v, &r0v, &r1v], lambda, &eq, &plo, &phi);
            d_msg += t_ph.elapsed();
            Some(msg)
        } else {
            None
        };
        for i in 0..k {
            let msg = match pending.take() {
                Some(m) => m,
                None => {
                    let t_ph = Instant::now();
                    let (eq, plo, phi) = build_eq_prefix(&r_pt[i + 1..k]);
                    d_eq += t_ph.elapsed();
                    let t_ph = Instant::now();
                    let m = match &cur {
                        None => gv_message([&l0v, &l1v, &r0v, &r1v], lambda, &eq, &plo, &phi),
                        Some([a, b, c, d]) => gv_message(
                            [&a.view(), &b.view(), &c.view(), &d.view()],
                            lambda,
                            &eq,
                            &plo,
                            &phi,
                        ),
                    };
                    d_msg += t_ph.elapsed();
                    m
                }
            };
            let t_ph = Instant::now();
            ch.observe_f128(msg.0);
            ch.observe_f128(msg.1);
            let rho = grind_sample(ch, grinding_nonces, grinding.round_bits);
            rounds.push(msg);
            r_prime.push(rho);
            let cur_rows = match &cur {
                None => l0v.rows,
                Some([a, ..]) => a.rows,
            };
            let next = if i + 1 < k && cur_rows >= 4 {
                let t_eq = Instant::now();
                let (eq_next, plo_next, phi_next) = build_eq_prefix(&r_pt[i + 2..k]);
                d_eq += t_eq.elapsed();
                let (nxt, nxt_msg) = match &cur {
                    None => gv_fold4_and_message(
                        [&l0v, &l1v, &r0v, &r1v],
                        rho,
                        lambda,
                        &eq_next,
                        &plo_next,
                        &phi_next,
                    ),
                    Some([a, b, c, d]) => gv_fold4_and_message(
                        [&a.view(), &b.view(), &c.view(), &d.view()],
                        rho,
                        lambda,
                        &eq_next,
                        &plo_next,
                        &phi_next,
                    ),
                };
                pending = Some(nxt_msg);
                nxt
            } else if cur_rows >= 2 {
                match &cur {
                    None => gv_fold4([&l0v, &l1v, &r0v, &r1v], rho),
                    Some([a, b, c, d]) => {
                        gv_fold4([&a.view(), &b.view(), &c.view(), &d.view()], rho)
                    }
                }
            } else {
                match &cur {
                    None => [
                        gv_fold(&l0v, rho),
                        gv_fold(&l1v, rho),
                        gv_fold(&r0v, rho),
                        gv_fold(&r1v, rho),
                    ],
                    Some([a, b, c, d]) => [
                        gv_fold(&a.view(), rho),
                        gv_fold(&b.view(), rho),
                        gv_fold(&c.view(), rho),
                        gv_fold(&d.view(), rho),
                    ],
                }
            };
            if let Some(old) = cur.take() {
                for v in old {
                    if !v.buf.is_empty() {
                        give_f128(v.buf);
                    }
                }
            }
            cur = Some(next);
            d_fold += t_ph.elapsed();
        }
        let (vl0, vl1, vr0, vr1) = match &cur {
            None => (l0v.val(0), l1v.val(0), r0v.val(0), r1v.val(0)),
            Some([a, b, c, d]) => (a.val(0), b.val(0), c.val(0), d.val(0)),
        };
        if let Some(old) = cur.take() {
            for v in old {
                if !v.buf.is_empty() {
                    give_f128(v.buf);
                }
            }
        }
        // Release this layer's buffers immediately so subsequent layers reuse them warm.
        drop((l0v, l1v, r0v, r1v));
        if !layer_l.buf.is_empty() {
            give_f128(layer_l.buf);
        }
        if !layer_r.buf.is_empty() {
            give_f128(layer_r.buf);
        }
        for v in [vl0, vl1, vr0, vr1] {
            ch.observe_f128(v);
        }
        layers.push(BatchedLayerProof {
            rounds,
            vl0,
            vl1,
            vr0,
            vr1,
        });
        let c_k = grind_sample(ch, grinding_nonces, grinding.close_bits);
        claim_l = vl0 + (vl0 + vl1) * c_k;
        claim_r = vr0 + (vr0 + vr1) * c_k;
        r_prime.push(c_k);
        r_pt = r_prime;
    }
    if trace_on() {
        let tot = t_sc_total.elapsed();
        eprintln!(
            "  [prod-gkr]     sumcheck split: eq-prep {:7.3} ms | messages {:7.3} | \
             folds+fs {:7.3} | layer misc {:7.3}",
            d_eq.as_secs_f64() * 1e3,
            d_msg.as_secs_f64() * 1e3,
            d_fold.as_secs_f64() * 1e3,
            (tot.saturating_sub(d_eq + d_msg + d_fold)).as_secs_f64() * 1e3,
        );
    }
    tp(&mut t, "layer-sumchecks(grouped)");

    let rho = r_pt;
    let basis = s_id_basis(mu);
    let s_sigma_eval = sparse_sigma_eval(sigma, m, &rho);
    let lv = m.live_eval(&rho);
    let tail = (beta + F128::ONE) * lv + F128::ONE;
    let f_eval = claim_l + alpha * m.masked_id_eval(&basis, &rho) + tail;
    let g_eval = claim_r + alpha * s_sigma_eval + tail;
    observe_evals(ch, &[f_eval, g_eval, s_sigma_eval]);
    tp(&mut t, "evals(grouped)");

    let proof = ProductGkrBatchedProof {
        top_lhs,
        top_rhs,
        layers,
        f_eval,
        g_eval,
        s_sigma_eval,
        grinding_nonces: take(grinding_nonces),
    };
    let claim = ProductGkrBatchedClaim {
        rho,
        f_eval,
        g_eval,
        s_sigma_eval,
    };
    (proof, claim)
}

fn prove_batched_impl<C: Challenger, S: SigmaIndex>(
    inputs: GkrInputs<'_>,
    sigma: &[S],
    live: Option<&LiveMask>,
    force_dense: bool,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> (ProductGkrBatchedProof, ProductGkrBatchedClaim) {
    let n = inputs.len(live);
    assert_eq!(sigma.len(), n);
    assert!(n.is_power_of_two() && n >= 2, "need N = 2^μ ≥ 2");
    let mu = n.trailing_zeros() as usize;
    if let Some(m) = live {
        debug_assert_eq!(m.counts.len() << m.nu, n, "mask spans the leaf space");
        // Dead cells must be σ-fixed. Their f/g entries are NEVER READ
        // under a mask (semantically zero) — the caller may leave them
        // unwritten in a pooled buffer, so no value check here.
        debug_assert!(
            (0..n).all(|x| m.is_live(x) || sigma[x].as_usize() == x),
            "dead cells must be σ-fixed"
        );
    }
    let mut t = Instant::now();
    ch.observe_label(DOMAIN_BATCHED);
    let live_entries = live.map_or(n, |m| m.counts.iter().sum());
    let mut grinding_nonces = Vec::with_capacity(grinding.nonce_count(mu, live_entries));
    let alpha = match grinding.fingerprint_target_for(live_entries) {
        Some(target) => {
            let (nonce, alpha) = ch.grind_pow_below_and_sample_f128(target);
            grinding_nonces.push(nonce);
            alpha
        }
        None => ch.sample_f128(),
    };
    tp(&mut t, "fingerprint grind");
    let beta = ch.sample_f128();

    if !force_dense && let Some(m) = live {
        return prove_batched_grouped(
            inputs,
            sigma,
            m,
            alpha,
            beta,
            grinding,
            &mut grinding_nonces,
            ch,
        );
    }

    let basis = s_id_basis(mu);
    // `s_id(x)` is the field element whose bit pattern *is* `x`, so it needs no
    // table: `n = 2^μ` must fit a `usize`, hence μ ≤ 64 and every tag is just
    // the index widened. That drops the `O(N)` `s_id` build outright, and turns
    // `s_σ` from a random-access gather through that table into a linear map.
    // (`tag_matches_basis_expansion` pins this against `s_id_value`.)
    //
    // A hard assert, not a debug one: past μ = 64 the `tag` below silently
    // stops being `s_id`, so a release build would produce a proof of the wrong
    // statement rather than fail. (Unreachable in practice — `2^μ` field
    // elements would not fit memory — which is exactly why it must not be the
    // check that is compiled out.)
    assert!(mu <= 64, "s_id-as-index needs μ ≤ 64");
    let tag = |i: usize| F128::new(i as u64, 0);
    // With a mask, the σ fingerprint table is never MATERIALIZED: the rhs
    // leaves read `tag(σ(x))` inline on live cells, and the deferred
    // `live ⊙ s_σ` evaluation happens SPARSELY over the live cells after
    // ρ is known (the dead entries are zero by definition).
    let s_sig_vec: Vec<F128> = if live.is_some() {
        Vec::new()
    } else {
        sigma
            .par_iter()
            .with_min_len(par_threshold())
            .map(|&sx| tag(sx.as_usize()))
            .collect()
    };
    tp(&mut t, "  s_sigma");
    let (lhs, rhs) = {
        let (f, g) = inputs.slices();
        let lhs: Vec<F128> = f
            .par_iter()
            .enumerate()
            .with_min_len(par_threshold())
            .map(|(x, fx)| match live {
                Some(m) if !m.is_live(x) => F128::ONE,
                _ => *fx + alpha * tag(x) + beta,
            })
            .collect();
        let rhs: Vec<F128> = g
            .par_iter()
            .enumerate()
            .with_min_len(par_threshold())
            .map(|(x, gx)| match live {
                Some(m) if !m.is_live(x) => F128::ONE,
                _ => *gx + alpha * tag(sigma[x].as_usize()) + beta,
            })
            .collect();
        (lhs, rhs)
    };
    inputs.release();
    tp(&mut t, "  lhs,rhs");

    // Build both circuits' layers (index k has 2^k entries; k = mu is input).
    let mut l_layers: Vec<Vec<F128>> = vec![Vec::new(); mu + 1];
    let mut r_layers: Vec<Vec<F128>> = vec![Vec::new(); mu + 1];
    l_layers[mu] = lhs;
    r_layers[mu] = rhs;
    for k in (0..mu).rev() {
        l_layers[k] = build_layer(&l_layers[k + 1]);
        r_layers[k] = build_layer(&r_layers[k + 1]);
    }
    let top_lhs = l_layers[0][0];
    let top_rhs = r_layers[0][0];
    ch.observe_f128(top_lhs);
    ch.observe_f128(top_rhs);
    tp(&mut t, "  build-layers");

    let mut r_pt: Vec<F128> = Vec::new();
    let mut layers = Vec::with_capacity(mu);
    // Mirror the verifier's per-layer collapse so the final values are
    // `lhs(ρ)` and `rhs(ρ)` — see the eval reconstruction after the loop.
    let (mut claim_l, mut claim_r) = (F128::ZERO, F128::ZERO);
    // GKR_TRACE accumulators: eq build vs round message vs fold, summed over
    // every layer's every round.
    let (mut eq_ns, mut msg_ns, mut fold_ns) = (0u128, 0u128, 0u128);
    // Eight working buffers, hoisted for the whole prove and ping-ponged
    // (`cur` folds into `nxt`, then they swap). The widest fold output is the
    // top layer's round 0, `2^(μ-2)`, so that capacity serves every layer and
    // round. Pages are faulted at most once per prove — and across proves the
    // scratch pool hands the same resident buffers straight back.
    let cap = 1usize << mu.saturating_sub(2);
    let mut cur: [Vec<F128>; 4] = from_fn(|_| take_f128(cap));
    let mut nxt: [Vec<F128>; 4] = from_fn(|_| take_f128(cap));
    for k in 0..mu {
        let lambda = grind_sample(ch, &mut grinding_nonces, grinding.lambda_bits);
        let h = 1usize << k;
        // Live prefix length of each `cur` buffer; set at round 0, halved after.
        let mut len = 0usize;
        let mut rounds = Vec::with_capacity(k);
        let mut r_prime = Vec::with_capacity(k + 1);
        // Round 0's message is the one read that cannot be fused: nothing has
        // been folded yet, so it comes straight off the layer. Every later
        // round's message is produced by the preceding fold.
        let mut pending = if k > 0 {
            let tr = Instant::now();
            let (l0s, l1s) = l_layers[k + 1].split_at(h);
            let (r0s, r1s) = r_layers[k + 1].split_at(h);
            let eq = SplitEqGhash::new(&r_pt[1..k]);
            let m = batched_round_message(l0s, l1s, r0s, r1s, lambda, &eq);
            if trace_on() {
                msg_ns += tr.elapsed().as_nanos();
            }
            Some(m)
        } else {
            None
        };

        for i in 0..k {
            let (g1, g_inf) = pending.expect("round i's message was produced already");
            ch.observe_f128(g1);
            ch.observe_f128(g_inf);
            let rho = grind_sample(ch, &mut grinding_nonces, grinding.round_bits);
            rounds.push((g1, g_inf));
            r_prime.push(rho);

            let mut tr = Instant::now();
            // eq for round i+1; `None` on the last round, where the fold has no
            // successor message to emit.
            let eq_next = (i + 1 < k).then(|| SplitEqGhash::new(&r_pt[i + 2..k]));
            if trace_on() {
                eq_ns += tr.elapsed().as_nanos();
                tr = Instant::now();
            }
            if i == 0 {
                let (l0s, l1s) = l_layers[k + 1].split_at(h);
                let (r0s, r1s) = r_layers[k + 1].split_at(h);
                let [d0, d1, d2, d3] = &mut cur;
                pending = fold_and_message(
                    [l0s, l1s, r0s, r1s],
                    rho,
                    [d0, d1, d2, d3].map(|d| d.as_mut_slice()),
                    lambda,
                    eq_next.as_ref(),
                );
                len = h / 2;
            } else {
                let src = [
                    &cur[0][..len],
                    &cur[1][..len],
                    &cur[2][..len],
                    &cur[3][..len],
                ];
                let [d0, d1, d2, d3] = &mut nxt;
                pending = fold_and_message(
                    src,
                    rho,
                    [d0, d1, d2, d3].map(|d| d.as_mut_slice()),
                    lambda,
                    eq_next.as_ref(),
                );
                len /= 2;
                swap(&mut cur, &mut nxt);
            }
            if trace_on() {
                fold_ns += tr.elapsed().as_nanos();
            }
        }
        let (vl0, vl1, vr0, vr1) = if k == 0 {
            (
                l_layers[1][0],
                l_layers[1][1],
                r_layers[1][0],
                r_layers[1][1],
            )
        } else {
            debug_assert_eq!(len, 1, "layer {k}: folds must reduce to one element");
            (cur[0][0], cur[1][0], cur[2][0], cur[3][0])
        };
        for v in [vl0, vl1, vr0, vr1] {
            ch.observe_f128(v);
        }
        layers.push(BatchedLayerProof {
            rounds,
            vl0,
            vl1,
            vr0,
            vr1,
        });
        let c_k = grind_sample(ch, &mut grinding_nonces, grinding.close_bits);
        claim_l = vl0 + (vl0 + vl1) * c_k;
        claim_r = vr0 + (vr0 + vr1) * c_k;
        r_prime.push(c_k);
        r_pt = r_prime;
    }
    tp(&mut t, "layer-sumchecks");
    if trace_on() {
        eprintln!(
            "  [prod-gkr]   ├ eq-build       {:8.3} ms\n  \
             [prod-gkr]   ├ round-messages {:8.3} ms\n  \
             [prod-gkr]   └ folds          {:8.3} ms",
            eq_ns as f64 / 1e6,
            msg_ns as f64 / 1e6,
            fold_ns as f64 / 1e6,
        );
    }

    let rho = r_pt;
    // After the last layer, `claim_l = lhs(ρ)` and `claim_r = rhs(ρ)` — the same
    // collapse the verifier performs. The witness evals follow in closed form:
    // `lhs = f + α·s_id + β` pointwise, MLE is linear in the table, and `s_id`'s
    // MLE is closed-form, so `f(ρ) = lhs(ρ) + α·s_id(ρ) + β` (char 2:
    // subtraction is addition). Same for `g` via `s_σ`. Only `s_σ` — a permuted
    // table with no closed form — still needs an `O(N)` MLE evaluation, so this
    // is one such pass instead of three.
    // The deferred σ evaluation: dense MLE without a mask; with one, the
    // SPARSE sum over live cells only ([`sparse_sigma_eval`]).
    let s_sigma_eval = match live {
        None => mle_eval(&s_sig_vec, &rho),
        Some(m) => sparse_sigma_eval(sigma, m, &rho),
    };
    // Reconstruct the witness evals from the collapsed claims (char 2:
    // subtraction is addition). With a mask, the leaf's affine form is
    // `w + α·(live⊙s_id) + (β+1)·live + 1` — see [`LiveMask`].
    let (f_eval, g_eval) = match live {
        None => (
            claim_l + alpha * s_id_eval(&basis, &rho) + beta,
            claim_r + alpha * s_sigma_eval + beta,
        ),
        Some(m) => {
            let lv = m.live_eval(&rho);
            let tail = (beta + F128::ONE) * lv + F128::ONE;
            (
                claim_l + alpha * m.masked_id_eval(&basis, &rho) + tail,
                claim_r + alpha * s_sigma_eval + tail,
            )
        }
    };
    observe_evals(ch, &[f_eval, g_eval, s_sigma_eval]);
    // Hand the ping-pong buffers back so the next prove reuses resident pages.
    for u in cur.into_iter().chain(nxt) {
        give_f128(u);
    }
    tp(&mut t, "evals");

    let proof = ProductGkrBatchedProof {
        top_lhs,
        top_rhs,
        layers,
        f_eval,
        g_eval,
        s_sigma_eval,
        grinding_nonces,
    };
    let claim = ProductGkrBatchedClaim {
        rho,
        f_eval,
        g_eval,
        s_sigma_eval,
    };
    (proof, claim)
}

/// Verify a batched product-GKR proof for `N = 2^mu`, **trusting
/// `proof.s_sigma_eval`** (sound only if `s_σ` is pinned downstream). Returns
/// the shared claim point `ρ` and the witness evals. The caller must have
/// absorbed the same `f, g, σ` binding into `ch`.
pub fn verify_batched<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    live: Option<&LiveMask>,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    verify_batched_with_grinding(mu, proof, live, BatchedGrinding::disabled(), ch)
}

/// [`verify_batched`] with an explicit Fiat--Shamir grinding policy.
pub fn verify_batched_with_grinding<C: Challenger>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    verify_batched_core::<C, usize>(mu, proof, None, live, grinding, ch)
}

/// Verify a batched product-GKR proof where **σ is verifier-known**: the
/// verifier computes `s_σ(ρ)` itself from `sigma` and uses it in the final
/// relation instead of trusting `proof.s_sigma_eval` (the recursion / hookup
/// setting). `sigma.len()` must be `2^mu`.
/// The sigma table as the F128 vector the verifier's `s_sigma(rho)` is the
/// MLE of: `s_sig[x] = s_id_vec[sigma[x]]`. `pub` for sigma v2 route B
/// (circuit-wiring-design.tex §sigma): the accumulator's sigma claims are
/// MatrixClaims on this vector reshaped `2^nu × 2^c`, and the root
/// discharge evaluates it once — sourced from here so the encoding cannot
/// drift from the verifier's.
pub fn build_s_sigma_vec<S: SigmaIndex>(mu: usize, sigma: &[S]) -> Vec<F128> {
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    let basis = s_id_basis(mu);
    let s_id_vec = build_s_id_vec(mu, &basis);
    sigma.iter().map(|&sx| s_id_vec[sx.as_usize()]).collect()
}

pub fn verify_batched_with_sigma<C: Challenger, S: SigmaIndex>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma: &[S],
    live: Option<&LiveMask>,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    verify_batched_with_sigma_and_grinding(mu, proof, sigma, live, BatchedGrinding::disabled(), ch)
}

/// [`verify_batched_with_sigma`] with an explicit grinding policy.
pub fn verify_batched_with_sigma_and_grinding<C: Challenger, S: SigmaIndex>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma: &[S],
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    assert_eq!(sigma.len(), 1usize << mu, "σ length must be 2^mu");
    verify_batched_core(mu, proof, Some(sigma), live, grinding, ch)
}

fn verify_batched_core<C: Challenger, S: SigmaIndex>(
    mu: usize,
    proof: &ProductGkrBatchedProof,
    sigma_opt: Option<&[S]>,
    live: Option<&LiveMask>,
    grinding: BatchedGrinding,
    ch: &mut C,
) -> Result<ProductGkrBatchedClaim, ProductGkrError> {
    if proof.layers.len() != mu {
        return Err(ProductGkrError::MalformedProof);
    }
    let n = 1usize << mu;
    let live_entries = live.map_or(n, |m| m.counts.iter().sum());
    if proof.grinding_nonces.len() != grinding.nonce_count(mu, live_entries) {
        return Err(ProductGkrError::InvalidGrinding);
    }
    let mut nonce_idx = 0usize;
    ch.observe_label(DOMAIN_BATCHED);
    let alpha = match grinding.fingerprint_target_for(live_entries) {
        Some(target) => {
            let nonce = proof.grinding_nonces[nonce_idx];
            nonce_idx += 1;
            ch.verify_pow_below_and_sample_f128(nonce, target)
                .ok_or(ProductGkrError::InvalidGrinding)?
        }
        None => ch.sample_f128(),
    };
    let beta = ch.sample_f128();

    let mut verify_grind_sample = |ch: &mut C, bits: u32| -> Result<F128, ProductGkrError> {
        if bits != 0 {
            let nonce = proof.grinding_nonces[nonce_idx];
            nonce_idx += 1;
            ch.verify_pow_and_sample_f128(nonce, bits)
                .ok_or(ProductGkrError::InvalidGrinding)
        } else {
            Ok(ch.sample_f128())
        }
    };

    ch.observe_f128(proof.top_lhs);
    ch.observe_f128(proof.top_rhs);
    if proof.top_lhs != proof.top_rhs {
        return Err(ProductGkrError::ProductMismatch);
    }
    if proof.top_lhs == F128::ZERO {
        return Err(ProductGkrError::ZeroProduct);
    }

    let mut claim_l = proof.top_lhs;
    let mut claim_r = proof.top_rhs;
    let mut r_pt: Vec<F128> = Vec::new();
    for (k, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != k {
            return Err(ProductGkrError::MalformedProof);
        }
        let lambda = verify_grind_sample(ch, grinding.lambda_bits)?;
        let mut c_run = claim_l + lambda * claim_r;
        let mut r_prime = Vec::with_capacity(k + 1);
        for i in 0..k {
            let (g1, g_inf) = layer.rounds[i];
            let r_eq = r_pt[i];
            let one_plus_r_eq = F128::ONE + r_eq;
            let g0 = (c_run + r_eq * g1) * one_plus_r_eq.inv();
            ch.observe_f128(g1);
            ch.observe_f128(g_inf);
            let rho = verify_grind_sample(ch, grinding.round_bits)?;
            r_prime.push(rho);
            let one_plus_rho = F128::ONE + rho;
            c_run = g0 * one_plus_rho + g1 * rho + g_inf * rho * one_plus_rho;
        }
        let (vl0, vl1, vr0, vr1) = (layer.vl0, layer.vl1, layer.vr0, layer.vr1);
        for v in [vl0, vl1, vr0, vr1] {
            ch.observe_f128(v);
        }
        let gate = vl0 * vl1 + lambda * (vr0 * vr1);
        if c_run != gate {
            return Err(ProductGkrError::LayerCheckFailed);
        }
        let c_k = verify_grind_sample(ch, grinding.close_bits)?;
        claim_l = vl0 + (vl0 + vl1) * c_k;
        claim_r = vr0 + (vr0 + vr1) * c_k;
        r_prime.push(c_k);
        r_pt = r_prime;
    }

    // Input-layer checks at the shared ρ: both reconstructed affinely, sharing
    // the single witness eval (f_eval = g_eval = w(ρ) when f = g = w). With a
    // mask, the leaf's affine form is `w + α·(live⊙s_id) + (β+1)·live + 1`
    // and the σ table is the MASKED `live ⊙ s_σ` — see [`LiveMask`].
    let basis = s_id_basis(mu);
    // s_σ(ρ): verifier-computed when σ is known (not trusting the proof), else
    // the proof's claimed value.
    let s_sigma = match (sigma_opt, live) {
        (Some(sigma), Some(m)) => {
            // Sparse masked evaluation over live cells only, using the SIMD
            // inner-product kernel (exact under XOR addition).
            let (lo, hi) = r_pt.split_at(m.nu);
            let eq_lo = build_eq(lo);
            let eq_hi = build_eq(hi);
            let mut acc = F128::ZERO;
            for (iota, &cnt) in m.counts.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let base = iota << m.nu;
                acc += eq_hi[iota] * sparse_sigma_dot(&eq_lo[..cnt], &sigma[base..base + cnt]);
            }
            acc
        }
        (Some(sigma), None) => {
            let s_id_vec = build_s_id_vec(mu, &basis);
            let s_sig: Vec<F128> = sigma.iter().map(|&sx| s_id_vec[sx.as_usize()]).collect();
            mle_eval(&s_sig, &r_pt)
        }
        (None, _) => proof.s_sigma_eval,
    };
    let (lhs_in, rhs_in) = match live {
        None => (
            proof.f_eval + alpha * s_id_eval(&basis, &r_pt) + beta,
            proof.g_eval + alpha * s_sigma + beta,
        ),
        Some(m) => {
            let lv = m.live_eval(&r_pt);
            let tail = (beta + F128::ONE) * lv + F128::ONE;
            (
                proof.f_eval + alpha * m.masked_id_eval(&basis, &r_pt) + tail,
                proof.g_eval + alpha * s_sigma + tail,
            )
        }
    };
    if claim_l != lhs_in || claim_r != rhs_in {
        return Err(ProductGkrError::InputMismatch);
    }

    observe_evals(ch, &[proof.f_eval, proof.g_eval, s_sigma]);
    debug_assert_eq!(nonce_idx, proof.grinding_nonces.len());

    Ok(ProductGkrBatchedClaim {
        rho: r_pt,
        f_eval: proof.f_eval,
        g_eval: proof.g_eval,
        s_sigma_eval: s_sigma,
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        challenger::FsChallenger,
        ntt::AdditiveNttF128,
        product_gkr::{
            BatchedGrinding, Challenger, DOMAIN_BATCHED, F128, LiveMask, ProductGkrBatchedProof,
            ProductGkrError, build_s_id_vec, forge_masked_batched_for_tests, mle_eval,
            prove_batched, prove_batched_dense_masked_for_tests, prove_batched_with_grinding,
            s_id_basis, s_id_value, verify_batched, verify_batched_with_grinding,
            verify_batched_with_sigma,
        },
        test_rng::Rng,
    };
    /// The GROUPED pipeline is transcript-identical to the dense masked
    /// pipeline — proof and claim byte-equal on random (f, g, σ, mask),
    /// validity not required. The permanent differential oracle for the
    /// live-prefix layer machinery.
    #[test]
    fn grouped_matches_dense_masked() {
        let mut rng = Rng::new(0x6B0B_2026);
        for (nu, c, seed_counts) in [
            (4usize, 3usize, [5usize, 16, 0, 9, 1, 13, 7, 3].as_slice()),
            (
                3,
                4,
                [8, 0, 3, 1, 7, 2, 5, 4, 0, 8, 6, 1, 2, 3, 0, 5].as_slice(),
            ),
            (5, 2, [31, 0, 17, 32].as_slice()),
        ] {
            let mu = nu + c;
            let n = 1usize << mu;
            let mask = LiveMask {
                nu,
                counts: seed_counts.to_vec(),
            };
            // Random live values, zero dead; σ permutes live cells only.
            let f: Vec<F128> = (0..n)
                .map(|x| {
                    if mask.is_live(x) {
                        rng.f128()
                    } else {
                        F128::ZERO
                    }
                })
                .collect();
            let g: Vec<F128> = (0..n)
                .map(|x| {
                    if mask.is_live(x) {
                        rng.f128()
                    } else {
                        F128::ZERO
                    }
                })
                .collect();
            let live_ix: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
            let perm = rng.permutation(live_ix.len());
            let mut sigma: Vec<usize> = (0..n).collect();
            for (a, &pb) in perm.iter().enumerate() {
                sigma[live_ix[a]] = live_ix[pb];
            }
            let mut ch1 = FsChallenger::new(b"grouped-oracle");
            let (p1, c1) = prove_batched(&f, &g, &sigma, Some(&mask), &mut ch1);
            let mut ch2 = FsChallenger::new(b"grouped-oracle");
            let (p2, c2) =
                prove_batched_dense_masked_for_tests(&f, &g, &sigma, Some(&mask), &mut ch2);
            assert_eq!(p1, p2, "grouped == dense masked (proof), nu {nu} c {c}");
            assert_eq!(c1, c2, "grouped == dense masked (claim), nu {nu} c {c}");
        }
    }

    /// The live mask's closed forms match the explicit tables, and a masked
    /// batched roundtrip accepts on BOTH verify arms with dead cells as
    /// identity leaves — the SP1-style padding contract.
    #[test]
    fn live_mask_closed_forms_and_masked_roundtrip() {
        let mut rng = Rng::new(0x11FE_2026);
        let (nu, c) = (4usize, 3usize);
        let mu = nu + c;
        let n = 1usize << mu;
        let counts: Vec<usize> = vec![5, 16, 0, 9, 1, 13, 7, 3];
        let mask = LiveMask {
            nu,
            counts: counts.clone(),
        };
        let basis = s_id_basis(mu);
        let live_vec: Vec<F128> = (0..n)
            .map(|x| {
                if mask.is_live(x) {
                    F128::ONE
                } else {
                    F128::ZERO
                }
            })
            .collect();
        let mid_vec: Vec<F128> = (0..n)
            .map(|x| {
                if mask.is_live(x) {
                    s_id_value(x, &basis)
                } else {
                    F128::ZERO
                }
            })
            .collect();
        for _ in 0..4 {
            let rho: Vec<F128> = (0..mu).map(|_| rng.f128()).collect();
            assert_eq!(
                mask.live_eval(&rho),
                mle_eval(&live_vec, &rho),
                "livê closed form"
            );
            assert_eq!(
                mask.masked_id_eval(&basis, &rho),
                mle_eval(&mid_vec, &rho),
                "M̂ closed form"
            );
        }
        // A live-only permutation (dead cells σ-fixed) over a witness that
        // is constant on live cells and zero on dead — honest for f = g = w.
        let live_ix: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
        let perm = rng.permutation(live_ix.len());
        let mut sigma: Vec<usize> = (0..n).collect();
        for (a, &pb) in perm.iter().enumerate() {
            sigma[live_ix[a]] = live_ix[pb];
        }
        let w: Vec<F128> = (0..n)
            .map(|x| {
                if mask.is_live(x) {
                    F128::new(0xD00D, 7)
                } else {
                    F128::ZERO
                }
            })
            .collect();
        let mut chp = FsChallenger::new(b"live-mask-test");
        let (proof, claim_p) = prove_batched(&w, &w, &sigma, Some(&mask), &mut chp);
        // The top product covers ONLY the live multiset (dead leaves = 1).
        let mut chv = FsChallenger::new(b"live-mask-test");
        let claim_v = verify_batched_with_sigma(mu, &proof, &sigma, Some(&mask), &mut chv)
            .expect("masked sigma-aware verify accepts");
        assert_eq!(claim_p, claim_v, "prover and verifier agree on the claim");
        let mut chv2 = FsChallenger::new(b"live-mask-test");
        let claim_t = verify_batched(mu, &proof, Some(&mask), &mut chv2)
            .expect("masked trusting verify accepts");
        assert_eq!(claim_p, claim_t, "the trusting arm agrees");
        // A mask disagreement is caught: verifying with a different count
        // fails the input checks.
        let mut wrong = mask.clone();
        wrong.counts[0] += 1;
        let mut chv3 = FsChallenger::new(b"live-mask-test");
        assert!(
            verify_batched_with_sigma(mu, &proof, &sigma, Some(&wrong), &mut chv3).is_err(),
            "a drifted mask fails"
        );
    }

    fn invert(sigma: &[usize]) -> Vec<usize> {
        let mut inv = vec![0usize; sigma.len()];
        for (x, &sx) in sigma.iter().enumerate() {
            inv[sx] = x;
        }
        inv
    }

    /// Honest instance: random `g`, permutation `σ`, `f(x) = g(σ⁻¹(x))` so the
    /// multiset `{(f, s_id)} = {(g, s_σ)}` holds and the products match.
    fn honest_instance(mu: usize, seed: u64) -> (Vec<F128>, Vec<F128>, Vec<usize>) {
        let n = 1usize << mu;
        let mut rng = Rng::new(seed);
        let g: Vec<F128> = (0..n).map(|_| rng.f128()).collect();
        let sigma = rng.permutation(n);
        let sinv = invert(&sigma);
        let f: Vec<F128> = (0..n).map(|x| g[sinv[x]]).collect();
        (f, g, sigma)
    }

    fn bind<C: Challenger>(ch: &mut C, f: &[F128], g: &[F128], sigma: &[usize]) {
        ch.observe_f128_slice(f);
        ch.observe_f128_slice(g);
        for &s in sigma {
            ch.observe_f128(F128::new(s as u64, 0));
        }
    }

    /// `prove_batched` builds its `s_id` tags by widening the index instead of
    /// expanding the basis into an `O(N)` table. Pin the two against each other,
    /// including the `build_s_id_vec` table `prove` still uses.
    #[test]
    fn tag_matches_basis_expansion() {
        for mu in 1..=12 {
            let basis = s_id_basis(mu);
            let table = build_s_id_vec(mu, &basis);
            for x in 0..(1usize << mu) {
                let tag = F128::new(x as u64, 0);
                assert_eq!(tag, s_id_value(x, &basis), "μ={mu}, x={x}: basis");
                assert_eq!(tag, table[x], "μ={mu}, x={x}: table");
            }
        }
    }

    /// `prove_batched` reconstructs `f_eval`/`g_eval` in closed form from the
    /// final collapsed layer claims instead of evaluating them directly. The
    /// roundtrip test cannot catch an error there — the verifier rebuilds
    /// `lhs(ρ)` *from* `f_eval`, so a wrong `f_eval` still satisfies its own
    /// check. Pin all three evals against honest `O(N)` MLE evaluations at the
    /// shared point, across sizes.
    #[test]
    fn batched_claim_matches_direct_mle() {
        for mu in 1..=10 {
            let (f, g, sigma) = honest_instance(mu, 0x5EED ^ mu as u64);
            let mut ch = FsChallenger::new(b"prod-gkr-batched-mle-test");
            bind(&mut ch, &f, &g, &sigma);
            let (_proof, claim) = prove_batched(&f, &g, &sigma, None, &mut ch);
            let basis = s_id_basis(mu);
            let s_sig: Vec<F128> = (0..f.len()).map(|x| s_id_value(sigma[x], &basis)).collect();
            assert_eq!(claim.f_eval, mle_eval(&f, &claim.rho), "μ={mu}: f");
            assert_eq!(claim.g_eval, mle_eval(&g, &claim.rho), "μ={mu}: g");
            assert_eq!(
                claim.s_sigma_eval,
                mle_eval(&s_sig, &claim.rho),
                "μ={mu}: s_σ"
            );
        }
    }

    /// A witness constant on every σ-cycle (so the two grand products match).
    fn cycle_constant_witness(sigma: &[usize], seed: u64) -> Vec<F128> {
        let n = sigma.len();
        let mut rng = Rng::new(seed);
        let mut w = vec![F128::ZERO; n];
        let mut seen = vec![false; n];
        for start in 0..n {
            if seen[start] {
                continue;
            }
            let val = rng.f128();
            let mut i = start;
            loop {
                w[i] = val;
                seen[i] = true;
                i = sigma[i];
                if i == start {
                    break;
                }
            }
        }
        w
    }

    #[test]
    fn batched_honest_roundtrip_shared_point() {
        for mu in 1..=10 {
            let (f, g, sigma) = honest_instance(mu, 0xBA7C ^ mu as u64);
            let mut chp = FsChallenger::new(b"prod-gkr-batched-test");
            bind(&mut chp, &f, &g, &sigma);
            let (proof, claim_p) = prove_batched(&f, &g, &sigma, None, &mut chp);
            assert_eq!(proof.top_lhs, proof.top_rhs, "μ={mu}: ∏lhs ≠ ∏rhs");
            let mut chv = FsChallenger::new(b"prod-gkr-batched-test");
            bind(&mut chv, &f, &g, &sigma);
            let claim_v = verify_batched(mu, &proof, None, &mut chv).expect("verify");
            assert_eq!(claim_p, claim_v, "μ={mu}");
            assert_eq!(claim_v.rho.len(), mu, "single shared reduction point");
        }
    }

    #[test]
    fn batched_grinding_roundtrip_and_rejects_bad_nonce_shape() {
        let mu = 5;
        let (f, g, sigma) = honest_instance(mu, 0x1280_B17);
        let policy = BatchedGrinding::per_challenge_128();
        let mut chp = FsChallenger::new(b"prod-gkr-batched-grinding-test");
        bind(&mut chp, &f, &g, &sigma);
        let (proof, claim_p) = prove_batched_with_grinding(&f, &g, &sigma, None, policy, &mut chp);
        assert_eq!(proof.grinding_nonces.len(), policy.nonce_count(mu, 1 << mu));

        let mut chv = FsChallenger::new(b"prod-gkr-batched-grinding-test");
        bind(&mut chv, &f, &g, &sigma);
        let claim_v = verify_batched_with_grinding(mu, &proof, None, policy, &mut chv)
            .expect("grinded product-GKR verifies");
        assert_eq!(claim_p, claim_v);

        let mut missing = proof;
        missing.grinding_nonces.pop();
        let mut chv = FsChallenger::new(b"prod-gkr-batched-grinding-test");
        bind(&mut chv, &f, &g, &sigma);
        assert_eq!(
            verify_batched_with_grinding(mu, &missing, None, policy, &mut chv),
            Err(ProductGkrError::InvalidGrinding)
        );
    }

    #[test]
    fn batched_copy_constraint_single_witness() {
        // f = g = w constant on σ-cycles ⇒ the two evals coincide at the shared
        // point, so ONE witness opening suffices (the hookup's case).
        let mu = 8;
        let n = 1usize << mu;
        let mut rng = Rng::new(0xC0C0);
        let sigma = rng.permutation(n);
        let w = cycle_constant_witness(&sigma, 0xD00D);
        let mut chp = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chp, &w, &w, &sigma);
        let (proof, claim) = prove_batched(&w, &w, &sigma, None, &mut chp);
        assert_eq!(proof.top_lhs, proof.top_rhs);
        assert_eq!(claim.f_eval, claim.g_eval, "f=g=w ⇒ one witness eval at ρ");
        let mut chv = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chv, &w, &w, &sigma);
        verify_batched(mu, &proof, None, &mut chv).expect("verify");
    }

    #[test]
    fn batched_rejects_broken_copy_constraint() {
        let mu = 7;
        let n = 1usize << mu;
        let mut rng = Rng::new(0x9999);
        let sigma = rng.permutation(n);
        let mut w = cycle_constant_witness(&sigma, 0x4242);
        w[3] += F128::ONE; // break constancy on a cycle
        let mut chp = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chp, &w, &w, &sigma);
        let (proof, _) = prove_batched(&w, &w, &sigma, None, &mut chp);
        let mut chv = FsChallenger::new(b"prod-gkr-batched-test");
        bind(&mut chv, &w, &w, &sigma);
        assert!(verify_batched(mu, &proof, None, &mut chv).is_err());
    }

    /// A proof of the wrong shape must be rejected, not panicked on — matching
    /// `zerocheck::verify_rejects_shape_errors`. These used to be `assert_eq!`,
    /// so a malformed proof from an untrusted source took the verifier down.
    #[test]
    fn verify_rejects_shape_errors() {
        let mu = 6;
        let (f, g, sigma) = honest_instance(mu, 0x5111);

        let mut chp = FsChallenger::new(b"prod-gkr-shape");
        bind(&mut chp, &f, &g, &sigma);
        let (batched, _) = prove_batched(&f, &g, &sigma, None, &mut chp);

        let verify_shape = |p: &ProductGkrBatchedProof, mu: usize| {
            let mut ch = FsChallenger::new(b"prod-gkr-shape");
            bind(&mut ch, &f, &g, &sigma);
            verify_batched(mu, p, None, &mut ch)
        };
        // Wrong layer count (both directions).
        let mut short = batched.clone();
        short.layers.pop();
        assert_eq!(
            verify_shape(&short, mu),
            Err(ProductGkrError::MalformedProof)
        );
        assert_eq!(
            verify_shape(&batched, mu - 1),
            Err(ProductGkrError::MalformedProof)
        );
        // Right layer count, wrong round count inside a layer.
        let mut bad_rounds = batched.clone();
        bad_rounds.layers[mu - 1].rounds.pop();
        assert_eq!(
            verify_shape(&bad_rounds, mu),
            Err(ProductGkrError::MalformedProof)
        );
    }

    /// **Transcript tamper matrix.** Every field of a batched proof is bound:
    /// flipping any one of them must be REJECTED (never accepted, never
    /// panicked on) by the σ-aware verifier — the only one callers may use.
    ///
    /// The single exception is `s_sigma_eval`, which that verifier recomputes
    /// from its own σ and therefore ignores; the assertion below pins that
    /// meaning (and that the returned claim carries the RECOMPUTED value, not
    /// the proof's), which is the whole difference from the trusting variant.
    #[test]
    fn batched_rejects_transcript_tampering() {
        const DOMAIN_TEST: &[u8] = b"prod-gkr-tamper";
        let mu = 5;
        let (f, g, sigma) = honest_instance(mu, 0x7A47);
        let mut chp = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chp, &f, &g, &sigma);
        let (proof, claim) = prove_batched(&f, &g, &sigma, None, &mut chp);

        let check = |p: &ProductGkrBatchedProof| {
            let mut ch = FsChallenger::new(DOMAIN_TEST);
            bind(&mut ch, &f, &g, &sigma);
            verify_batched_with_sigma(mu, p, &sigma, None, &mut ch)
        };
        assert!(check(&proof).is_ok(), "the honest proof must verify");

        // Every scalar of the transcript, one at a time.
        let mut mutations: Vec<(String, ProductGkrBatchedProof)> = Vec::new();
        let mut push = |name: String, p: ProductGkrBatchedProof| mutations.push((name, p));
        for (name, sel) in [
            ("top_lhs", 0usize),
            ("top_rhs", 1),
            ("both tops", 2),
            ("f_eval", 3),
            ("g_eval", 4),
        ] {
            let mut p = proof.clone();
            match sel {
                0 => p.top_lhs += F128::ONE,
                1 => p.top_rhs += F128::ONE,
                2 => {
                    p.top_lhs += F128::ONE;
                    p.top_rhs += F128::ONE;
                }
                3 => p.f_eval += F128::ONE,
                _ => p.g_eval += F128::ONE,
            }
            push(name.to_string(), p);
        }
        for k in 0..mu {
            for (name, sel) in [("vl0", 0usize), ("vl1", 1), ("vr0", 2), ("vr1", 3)] {
                let mut p = proof.clone();
                let layer = &mut p.layers[k];
                match sel {
                    0 => layer.vl0 += F128::ONE,
                    1 => layer.vl1 += F128::ONE,
                    2 => layer.vr0 += F128::ONE,
                    _ => layer.vr1 += F128::ONE,
                }
                push(format!("layer {k} {name}"), p);
            }
            for i in 0..proof.layers[k].rounds.len() {
                for half in 0..2 {
                    let mut p = proof.clone();
                    let r = &mut p.layers[k].rounds[i];
                    if half == 0 {
                        r.0 += F128::ONE;
                    } else {
                        r.1 += F128::ONE;
                    }
                    push(format!("layer {k} round {i}.{half}"), p);
                }
            }
        }
        for (name, p) in &mutations {
            assert!(check(p).is_err(), "tampered {name} verified");
        }

        // `s_sigma_eval` is verifier-recomputed under a known σ, so the field is
        // inert there — and the claim reports the honest value.
        let mut inert = proof.clone();
        inert.s_sigma_eval += F128::ONE;
        let out = check(&inert).expect("σ-aware verify ignores the proof's s_σ(ρ)");
        assert_eq!(out.s_sigma_eval, claim.s_sigma_eval);
    }

    /// `verify_batched` reads `s_σ(ρ)` out of the proof, so its input check
    /// `claim_r = g(ρ) + α·s_σ(ρ) + β` has **two** prover-supplied unknowns and
    /// is satisfied by a one-parameter family: shift `g_eval` by δ and
    /// `s_sigma_eval` by `δ/α` and it still holds (char 2, so the two δ's
    /// cancel). Nothing else in the transcript pins either value — the evals are
    /// observed only after every challenge is drawn.
    ///
    /// That is the documented precondition ("sound only if `s_σ` is pinned
    /// downstream"), pinned here as behaviour so it cannot regress silently, and
    /// paired with the demonstration that `verify_batched_with_sigma` — which
    /// recomputes `s_σ(ρ)` from a verifier-known σ — rejects the same forgery.
    #[test]
    fn batched_verify_trusts_s_sigma_unless_sigma_is_known() {
        const DOMAIN_TEST: &[u8] = b"prod-gkr-forge";
        let mu = 7;
        let (f, g, sigma) = honest_instance(mu, 0xD00D);
        let mut chp = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chp, &f, &g, &sigma);
        let (proof, _) = prove_batched(&f, &g, &sigma, None, &mut chp);

        // Replay the transcript prefix to recover α, exactly as a prover would.
        let mut cha = FsChallenger::new(DOMAIN_TEST);
        bind(&mut cha, &f, &g, &sigma);
        cha.observe_label(DOMAIN_BATCHED);
        let alpha = cha.sample_f128();

        let delta = F128::new(0xDEAD_BEEF, 0x1234);
        let mut forged = proof.clone();
        forged.g_eval += delta;
        forged.s_sigma_eval += delta * alpha.inv();

        // Trusting verifier: accepts, and hands back the forged evals.
        let mut chv = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chv, &f, &g, &sigma);
        let claim = verify_batched(mu, &forged, None, &mut chv).expect("trusting verifier accepts");
        assert_eq!(claim.g_eval, proof.g_eval + delta);
        assert_ne!(claim.g_eval, proof.g_eval, "forgery really did change g(ρ)");

        // σ-aware verifier: recomputes s_σ(ρ), so the shift no longer cancels.
        let mut chv = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chv, &f, &g, &sigma);
        assert_eq!(
            verify_batched_with_sigma(mu, &forged, &sigma, None, &mut chv),
            Err(ProductGkrError::InputMismatch),
        );

        // ...and still accepts the honest proof.
        let mut chv = FsChallenger::new(DOMAIN_TEST);
        bind(&mut chv, &f, &g, &sigma);
        verify_batched_with_sigma(mu, &proof, &sigma, None, &mut chv)
            .expect("honest proof verifies");
    }

    /// The F128 additive-NTT PREFIX-EXTENSION property that a GKR univariate
    /// skip would stand on: inv-NTT(dim 6) of 64 evaluations gives LCH
    /// coefficients whose zero-padded fwd-NTT(dim 7) reproduces the original
    /// 64 values as the first half — the 6-dim basis is a prefix of the
    /// 7-dim one, so the degree-<64 interpolant extends to the 128-point
    /// domain by padding alone.
    #[test]
    fn f128_ntt_prefix_extension_roundtrip() {
        let ntt6 = AdditiveNttF128::standard(6);
        let ntt7 = AdditiveNttF128::standard(7);
        let mut rng = Rng::new(0x1717_5C1F);
        let vals: Vec<F128> = (0..64).map(|_| rng.f128()).collect();
        // Roundtrip under dim 6.
        let mut c = vals.clone();
        ntt6.inverse_transform_scalar(&mut c);
        let mut back = c.clone();
        ntt6.forward_transform_scalar(&mut back);
        assert_eq!(back, vals, "inv is the inverse of fwd (dim 6)");
        // Prefix extension: pad coefficients, evaluate on the 128 domain.
        let mut padded = c;
        padded.resize(128, F128::ZERO);
        ntt7.forward_transform_scalar(&mut padded);
        assert_eq!(&padded[..64], &vals[..], "prefix basis: S evals reproduced");
    }

    /// A masked dead leaf is `w + 1`, so a dead word of `1` zeroes BOTH
    /// products, and `0 = 0` hides whatever the live cells hold. A forger
    /// whose live cells break the permutation then passes every check but a
    /// product check; only the zero-product check rejects. The same forger
    /// is accepted with a dead word other than `1` and an honest
    /// permutation: that word scales both products alike.
    #[test]
    fn a_zero_product_is_rejected() {
        let (nu, c) = (3usize, 2usize);
        let mu = nu + c;
        let n = 1usize << mu;
        let mask = LiveMask {
            nu,
            counts: vec![5, 8, 0, 3],
        };
        let mut rng = Rng::new(0x2E80_0001);
        let live_ix: Vec<usize> = (0..n).filter(|&x| mask.is_live(x)).collect();
        let perm = rng.permutation(live_ix.len());
        let mut sigma: Vec<usize> = (0..n).collect();
        for (a, &pb) in perm.iter().enumerate() {
            sigma[live_ix[a]] = live_ix[pb];
        }
        // `w` constant on σ's orbits, zero on dead cells.
        let mut w = vec![F128::ZERO; n];
        let mut seen = vec![false; n];
        for &x in &live_ix {
            let v = rng.f128();
            let mut y = x;
            while !seen[y] {
                seen[y] = true;
                w[y] = v;
                y = sigma[y];
            }
        }
        let dead = 6; // slot 0, past its 5 live rows
        assert!(!mask.is_live(dead));
        let moved = *live_ix.iter().find(|&&x| sigma[x] != x).unwrap();
        let check = |w: &[F128]| {
            let mut chp = FsChallenger::new(b"prod-gkr-zero");
            let (proof, _) = forge_masked_batched_for_tests(w, &sigma, &mask, &mut chp);
            let mut chv = FsChallenger::new(b"prod-gkr-zero");
            let verdict = verify_batched_with_sigma(mu, &proof, &sigma, Some(&mask), &mut chv);
            (proof.top_lhs, verdict)
        };

        let (top, verdict) = check(&w);
        assert_ne!(top, F128::ZERO);
        verdict.expect("the forger's proof of an honest w verifies");
        let mut junk = w.clone();
        junk[dead] = F128::new(5, 0);
        check(&junk)
            .1
            .expect("a dead word other than 1 scales both products alike");

        let mut broken = w.clone();
        broken[moved] += F128::ONE;
        assert_eq!(check(&broken).1, Err(ProductGkrError::ProductMismatch));
        broken[dead] = F128::ONE;
        let (top, verdict) = check(&broken);
        assert_eq!(top, F128::ZERO, "the dead word zeroes the products");
        assert_eq!(verdict, Err(ProductGkrError::ZeroProduct));
    }

    /// Exercises the compact grouped pipeline and AVX2 kernels above
    /// `par_threshold()` (flat chunk parallelism across mixed odd/even/empty
    /// slot lengths), asserting byte-identical proof & claim against the dense
    /// masked oracle and exact `BatchedGrinding::per_challenge_128()` roundtrip.
    #[test]
    fn grouped_parallel_matches_dense_masked() {
        let nu = 14usize;
        let c = 4usize;
        let mu = nu + c;
        let n = 1usize << mu;
        let counts = vec![
            16_384, 0, 11_111, 7_777, 1, 16_383, 0, 12_345, 5_432, 0, 9_999, 16_384, 3, 0, 8_191,
            4_097,
        ];
        let mask = LiveMask { nu, counts };
        let mut rng = Rng::new(0x9A8A_2026);
        let mut f = vec![F128::ZERO; n];
        let mut sigma: Vec<u32> = (0..n as u32).collect();
        let mut live_ix = Vec::new();
        for (iota, &cnt) in mask.counts.iter().enumerate() {
            let base = iota << nu;
            for r in 0..cnt {
                let x = base + r;
                f[x] = rng.f128();
                live_ix.push(x);
            }
        }
        // Rotate live indices in cycles of 3 so σ permutes live cells only.
        for chunk in live_ix.chunks(3) {
            for k in 0..chunk.len() {
                sigma[chunk[k]] = chunk[(k + 1) % chunk.len()] as u32;
            }
        }
        let mut g = vec![F128::ZERO; n];
        for &x in &live_ix {
            g[x] = f[sigma[x] as usize];
        }

        let mut ch_g = FsChallenger::new(b"par-grouped-oracle");
        let (pg, cg) = prove_batched(&f, &g, &sigma, Some(&mask), &mut ch_g);
        let mut ch_d = FsChallenger::new(b"par-grouped-oracle");
        let (pd, cd) = prove_batched_dense_masked_for_tests(&f, &g, &sigma, Some(&mask), &mut ch_d);
        assert_eq!(pg, pd, "parallel compact grouped proof must match dense");
        assert_eq!(cg, cd, "parallel compact grouped claim must match dense");

        // Also check slot-slices entry point + target grinding roundtrip (f = g = w).
        let mut w = vec![F128::ZERO; n];
        for chunk in live_ix.chunks(3) {
            let v = rng.f128();
            for &x in chunk {
                w[x] = v;
            }
        }
        let rows = 1usize << nu;
        let slot_slices: Vec<&[F128]> = mask
            .counts
            .iter()
            .enumerate()
            .map(|(iota, &cnt)| &w[iota * rows..iota * rows + cnt])
            .collect();
        let grinding = BatchedGrinding::per_challenge_128();
        let mut ch_p = FsChallenger::new(b"par-slot-grind");
        let (ps, cs) = super::prove_batched_from_slot_slices_with_grinding(
            slot_slices,
            &sigma,
            &mask,
            grinding,
            &mut ch_p,
        );
        let mut ch_o = FsChallenger::new(b"par-slot-grind");
        let (po, co) = prove_batched_with_grinding(&w, &w, &sigma, Some(&mask), grinding, &mut ch_o);
        assert_eq!(ps, po, "slot-slices proof must match borrowed proof");
        assert_eq!(cs, co);
        let mut ch_v = FsChallenger::new(b"par-slot-grind");
        let cv = super::verify_batched_with_sigma_and_grinding(
            mu,
            &ps,
            &sigma,
            Some(&mask),
            grinding,
            &mut ch_v,
        )
        .expect("verified under target grinding");
        assert_eq!(cv, cs);
    }

    /// Wall-time & RSS microbenchmark on BN254-shaped sparse wiring instances:
    /// - `mu = 26` (`nu = 17`, `512` slots, ~8.7M live = 13% live, BN254 n=2)
    /// - `mu = 28` (`nu = 19`, `512` slots, ~37.5M live = 14% live, BN254 N=4096)
    /// Compares unpacked vs bit-reversed packed slot layouts, both without and
    /// with production `BatchedGrinding::per_challenge_128()`.
    #[test]
    #[ignore]
    fn bench_bn254_wiring_gkr() {
        fn vm_rss_mib() -> f64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines().find_map(|l| {
                        l.strip_prefix("VmRSS:")
                            .and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok())
                            .map(|kb| kb / 1024.0)
                    })
                })
                .unwrap_or(0.0)
        }
        fn vm_hwm_mib() -> f64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines().find_map(|l| {
                        l.strip_prefix("VmHWM:")
                            .and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok())
                            .map(|kb| kb / 1024.0)
                    })
                })
                .unwrap_or(0.0)
        }

        // Representative BN254 slot distribution (scaled by `scale` for mu=26 vs mu=28).
        for (nu, scale) in [(17usize, 1usize), (19usize, 4usize)] {
            let c = 9usize;
            let mu = nu + c;
            let n = 1usize << mu;
            let rows = 1usize << nu;
            let mut counts = Vec::with_capacity(1 << c);
            for &(n_slots, cnt) in &[
                (24usize, 81_373usize),
                (12, 31_042),
                (12, 48),
                (64, 10_432),
                (48, 17_104),
                (48, 7_000),
                (48, 3_500),
                (72, 8_814),
                (32, 10_500),
                (11, 198),
                (12, 2),
                (16, 4_866),
                (12, 94_027),
                (12, 85_170),
                (12, 41),
                (8, 95_763),
                (3, 55_216),
                (3, 46_692),
                (3, 11_012),
                (3, 5_360),
                (3, 2_544),
                (3, 2_178),
                (2, 2_031),
                (2, 1_390),
                (4, 218),
                (3, 76),
                (4, 9),
                (1, 20_000),
            ] {
                counts.extend(std::iter::repeat_n((cnt * scale).min(rows), n_slots));
            }
            counts.resize(1 << c, 0);
            let live_total: usize = counts.iter().sum();

            let mut order: Vec<usize> = (0..counts.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
            let mut packed_counts = vec![0usize; counts.len()];
            for (k, &iota) in order.iter().enumerate() {
                let q = k.reverse_bits() >> (usize::BITS as usize - c);
                packed_counts[q] = counts[iota];
            }

            let mut sigma: Vec<u32> = (0..n as u32).collect();
            let live_vals: Vec<F128> = (0..rows).map(|i| F128::new((i / 2) as u64 + 1, 7)).collect();

            for (label, mask_counts) in [("unpacked", counts), ("packed", packed_counts)] {
                let mask = LiveMask {
                    nu,
                    counts: mask_counts,
                };
                for (iota, &cnt) in mask.counts.iter().enumerate() {
                    let base = iota << nu;
                    let mut r = 0;
                    while r + 1 < cnt {
                        sigma[base + r] = (base + r + 1) as u32;
                        sigma[base + r + 1] = (base + r) as u32;
                        r += 2;
                    }
                }
                let slot_slices: Vec<&[F128]> = mask
                    .counts
                    .iter()
                    .map(|&cnt| &live_vals[..cnt])
                    .collect();

                for (glabel, grinding) in [
                    ("no-grind", BatchedGrinding::disabled()),
                    ("grind-128", BatchedGrinding::per_challenge_128()),
                ] {
                    let t0 = std::time::Instant::now();
                    let mut ch = FsChallenger::new(b"bench-bn254-gkr");
                    let (proof, _) = super::prove_batched_from_slot_slices_with_grinding(
                        slot_slices.clone(),
                        &sigma,
                        &mask,
                        grinding,
                        &mut ch,
                    );
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    let mut chv = FsChallenger::new(b"bench-bn254-gkr");
                    super::verify_batched_with_sigma_and_grinding(
                        mu,
                        &proof,
                        &sigma,
                        Some(&mask),
                        grinding,
                        &mut chv,
                    )
                    .expect("bench proof verifies");
                    eprintln!(
                        "BENCH_GKR mu={mu} live={live_total} layout={label:<8} mode={glabel:<9} prove={dt:7.2} ms rss={:.0} MiB hwm={:.0} MiB",
                        vm_rss_mib(),
                        vm_hwm_mib(),
                    );
                }
                for (iota, &cnt) in mask.counts.iter().enumerate() {
                    let base = iota << nu;
                    for r in 0..cnt {
                        sigma[base + r] = (base + r) as u32;
                    }
                }
            }
        }
    }
}
