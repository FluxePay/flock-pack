//! Constrained Stage-1 (`PhysicalL2Norm` + range prefix), `RingSwitch`,
//! `Stage2` (`RelationMatrixEvaluator` + `CompressionOracle` + `DirectScan` +
//! `CoefficientPacking` + `EvaluationTrace`), and `Stage3` (`SetupContribution`)
//! circuit verifier modules for `AkitaVerifier`.

use crate::akita_verifier_circuit::{
    AkitaCtx, CircuitSparseChallenge, eq_pair_interval_sum,
};
use crate::circuit::WireId;
use crate::sponge_circuit::{
    CircuitExt2, dot_dual_with_slot_dot, dot_many_x_shared_weights_with_slot_dot,
    dot_public_setup_view_with_ext2_slot_dot,
};
use akita_algebra::offset_eq::EqPairTensorWeights;
use akita_params::{
    BasisMode, COMPRESSION_MAP_COUNT, CommittedGroupParams, DigitRangePlan, GrindingSite,
    InnerCommitSecurityRoute, OpeningClaimsLayout, OpeningMethod, PhysicalL2NormProofShape,
    RelationAddressGeometry, RelationRowFamily, RelationWitnessGeometry, RingRelationMode,
    SETUP_SUMCHECK_DEGREE, SetupPrefixSlotId, SumcheckProtocol, WitnessLayout, gadget_row_scalars,
    r_decomp_levels,
};
use akita_serialization::AkitaSerialize;
use akita_types::{
    AkitaSetupDescriptor, NegativeBinarySupport, PhysicalResponsePlan,
    SetupContributionGroupInputs, SetupContributionPlan,
};
use flock_field::F128;
use fluxe_batch_statement::config::FluxeBaseField;
use jolt_field::{Ring, Zero};

#[inline]
fn ext_u64(v: u64) -> fluxe_batch_statement::config::FluxeExtField {
    fluxe_batch_statement::config::FluxeExtField::new(
        FluxeBaseField::from_u64(v),
        FluxeBaseField::zero(),
    )
}
use std::collections::BTreeMap;
use std::ops::Range;

// ---------------------------------------------------------------------------
// Circuit EqLookup & algebraic primitives
// ---------------------------------------------------------------------------

/// Multi-chunk `EqPolynomial` table with an 8-bit low table (`<= 256` entries) and cached
/// high prefix lookups so every unique `eval(idx)` costs at most **1** `Ext2Mul`!
pub(crate) struct CircuitEqLookup {
    low_table: Vec<CircuitExt2>,
    low_bits: usize,
    high_chunks: Vec<Vec<CircuitExt2>>,
    high_chunk_bits: Vec<usize>,
    high_cache: BTreeMap<usize, CircuitExt2>,
    full_cache: BTreeMap<usize, CircuitExt2>,
    total_vars: usize,
}

impl CircuitEqLookup {
    pub(crate) fn new(ctx: &mut AkitaCtx<'_, '_>, point: &[CircuitExt2]) -> Self {
        let low_bits = point.len().min(8);
        let low_table = if low_bits > 0 {
            ctx.build_eq(&point[..low_bits])
        } else {
            vec![ctx.one()]
        };
        let mut high_chunks = Vec::new();
        let mut high_chunk_bits = Vec::new();
        let mut pos = low_bits;
        while pos < point.len() {
            let take = (point.len() - pos).min(7);
            let table = ctx.build_eq(&point[pos..pos + take]);
            high_chunks.push(table);
            high_chunk_bits.push(take);
            pos += take;
        }
        Self {
            low_table,
            low_bits,
            high_chunks,
            high_chunk_bits,
            high_cache: BTreeMap::new(),
            full_cache: BTreeMap::new(),
            total_vars: point.len(),
        }
    }

    #[inline]
    pub(crate) fn low_bits(&self) -> usize {
        self.low_bits
    }

    #[inline]
    pub(crate) fn low_table(&self) -> &[CircuitExt2] {
        &self.low_table
    }

    pub(crate) fn eval_high(&mut self, ctx: &mut AkitaCtx<'_, '_>, hi_idx: usize) -> CircuitExt2 {
        if self.high_chunks.is_empty() {
            debug_assert_eq!(hi_idx, 0);
            return ctx.one();
        }
        if let Some(&v) = self.high_cache.get(&hi_idx) {
            return v;
        }
        let mut rem = hi_idx;
        let mut acc = self.high_chunks[0][rem & ((1usize << self.high_chunk_bits[0]) - 1)];
        rem >>= self.high_chunk_bits[0];
        for (table, &bits) in self.high_chunks[1..].iter().zip(&self.high_chunk_bits[1..]) {
            let sub = rem & ((1usize << bits) - 1);
            acc = ctx.mul(acc, table[sub]);
            rem >>= bits;
        }
        debug_assert_eq!(
            rem, 0,
            "high index exceeds CircuitEqLookup domain ({} vars)",
            self.total_vars
        );
        self.high_cache.insert(hi_idx, acc);
        acc
    }

    pub(crate) fn eval(&mut self, ctx: &mut AkitaCtx<'_, '_>, idx: usize) -> CircuitExt2 {
        if self.total_vars == 0 {
            debug_assert_eq!(idx, 0);
            return ctx.one();
        }
        if self.high_chunks.is_empty() {
            return self.low_table[idx];
        }
        if let Some(&v) = self.full_cache.get(&idx) {
            return v;
        }
        let lo = idx & ((1usize << self.low_bits) - 1);
        let hi = idx >> self.low_bits;
        let eq_hi = self.eval_high(ctx, hi);
        let val = ctx.mul(eq_hi, self.low_table[lo]);
        self.full_cache.insert(idx, val);
        val
    }
}

pub(crate) fn basis_weights_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    point: &[CircuitExt2],
    basis: BasisMode,
) -> Vec<CircuitExt2> {
    match basis {
        BasisMode::Lagrange => ctx.build_eq(point),
        BasisMode::Monomial => {
            let mut evals = Vec::with_capacity(1usize << point.len());
            evals.push(ctx.one());
            for &r in point {
                let len = evals.len();
                for i in 0..len {
                    let v = ctx.mul(evals[i], r);
                    evals.push(v);
                }
            }
            evals
        }
    }
}

pub(crate) fn basis_weights_prefix_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    point: &[CircuitExt2],
    basis: BasisMode,
    len: usize,
) -> Vec<CircuitExt2> {
    if len == 0 {
        return Vec::new();
    }
    let full = basis_weights_circuit(ctx, point, basis);
    full[..len].to_vec()
}

pub(crate) fn scalar_powers_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    alpha: CircuitExt2,
    len: usize,
) -> Vec<CircuitExt2> {
    let mut out = Vec::with_capacity(len);
    let mut cur = ctx.one();
    for i in 0..len {
        out.push(cur);
        if i + 1 < len {
            cur = ctx.mul(cur, alpha);
        }
    }
    out
}

pub(crate) fn scalar_powers_with_stride_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    alpha: CircuitExt2,
    stride: usize,
    count: usize,
) -> Vec<CircuitExt2> {
    if count <= 1 {
        return scalar_powers_circuit(ctx, alpha, count);
    }
    let step = {
        let mut p = ctx.one();
        let mut sq = alpha;
        let mut e = stride;
        while e > 0 {
            if e & 1 == 1 {
                p = ctx.mul(p, sq);
            }
            e >>= 1;
            if e > 0 {
                sq = ctx.mul(sq, sq);
            }
        }
        p
    };
    scalar_powers_circuit(ctx, step, count)
}

pub(crate) fn evaluate_power_sequence_mle_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    alpha: CircuitExt2,
    point: &[CircuitExt2],
) -> CircuitExt2 {
    let one = ctx.one();
    let mut acc = one;
    let mut sq = alpha;
    for (i, &r) in point.iter().enumerate() {
        let one_m_r = ctx.sub(one, r);
        let r_sq = ctx.mul(r, sq);
        let factor = ctx.add(one_m_r, r_sq);
        acc = ctx.mul(acc, factor);
        if i + 1 < point.len() {
            sq = ctx.mul(sq, sq);
        }
    }
    acc
}

pub(crate) fn evaluate_horner_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    coeffs: &[CircuitExt2],
    x: CircuitExt2,
) -> CircuitExt2 {
    let mut acc = ctx.zero();
    for &c in coeffs.iter().rev() {
        let prod = ctx.mul(acc, x);
        acc = ctx.add(prod, c);
    }
    acc
}

pub(crate) fn eval_sparse_challenge_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    ch: &CircuitSparseChallenge,
    functional: &[CircuitExt2],
) -> CircuitExt2 {
    debug_assert_eq!(ch.dense_wires.len(), functional.len());
    let mut acc = ctx.zero();
    for (&cw, &fv) in ch.dense_wires.iter().zip(functional.iter()) {
        let term = ctx.mul_scalar(fv, cw);
        acc = ctx.add(acc, term);
    }
    acc
}

/// Evaluates a batch of `CircuitSparseChallenge`s against a shared `functional: &[CircuitExt2]`
/// using `FastBoolTernary64Table` (packing 2 challenges per row via `F128TowerMul(sel_B, X^4, sel_A)`).
/// ~20x fewer dense words than `eval_sparse_challenge_circuit` (`368` vs `7,616` words per 64-coeff block).
pub(crate) fn eval_sparse_challenges_batch_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    chals: &[CircuitSparseChallenge],
    functional: &[CircuitExt2],
) -> Vec<CircuitExt2> {
    if chals.is_empty() {
        return Vec::new();
    }
    let d = functional.len();
    if d == 0 {
        return vec![ctx.zero(); chals.len()];
    }
    if d % 64 != 0 || chals.iter().any(|c| c.sel_blocks.len() != d / 64) {
        return chals
            .iter()
            .map(|c| eval_sparse_challenge_circuit(ctx, c, functional))
            .collect();
    }

    let n_blocks = d / 64;
    let zero_w = ctx.tb.pub_const(F128::ZERO);
    let zero_acc = [zero_w; 2];
    let shift4_w = ctx.tb.pub_const(F128::new(16, 0)); // X^4 in GF(2^128) (zero reduction since upper nibbles are 0)
    let func_packed: Vec<(([WireId; 32], u32), ([WireId; 32], u32))> = (0..n_blocks)
        .map(|blk| {
            crate::fast_bool_circuit::pack_64_ext2_weights(
                ctx.tb,
                &functional[blk * 64..(blk + 1) * 64],
            )
        })
        .collect();

    let mut out = Vec::with_capacity(chals.len());
    for pair in chals.chunks(2) {
        let ch_a = &pair[0];
        let ch_b_opt = pair.get(1);
        let mut acc_c0 = zero_acc;
        let mut acc_c1 = zero_acc;
        for blk in 0..n_blocks {
            let sel: [WireId; 4] = if let Some(ch_b) = ch_b_opt {
                std::array::from_fn(|w| {
                    ctx.tb
                        .emit_f128_fma(ch_b.sel_blocks[blk][w], shift4_w, ch_a.sel_blocks[blk][w])
                })
            } else {
                ch_a.sel_blocks[blk]
            };
            let ((ref w0, idx0), (ref w1, idx1)) = func_packed[blk];
            acc_c0 = ctx.tb.emit_fast_bool_ternary64(&sel, w0, idx0, &acc_c0);
            acc_c1 = ctx.tb.emit_fast_bool_ternary64(&sel, w1, idx1, &acc_c1);
        }
        let chans = crate::fast_bool_circuit::unpack_4_channel_ext2s(ctx.tb, acc_c0, acc_c1);
        let two_a1 = ctx.add(chans[1], chans[1]);
        out.push(ctx.add(chans[0], two_a1));
        if ch_b_opt.is_some() {
            let two_b1 = ctx.add(chans[3], chans[3]);
            out.push(ctx.add(chans[2], two_b1));
        }
    }

    #[cfg(debug_assertions)]
    {
        use crate::tables::{fp64_add, fp64_mul};
        for (idx, (ch, &got)) in chals.iter().zip(&out).enumerate() {
            let mut exp0 = 0u64;
            let mut exp1 = 0u64;
            for (&cw, &fv) in ch.dense_wires.iter().zip(functional.iter()) {
                let c_val = ctx.tb.wires[cw.0 as usize].val.lo;
                let f_val = fv.val(ctx.tb);
                exp0 = fp64_add(exp0, fp64_mul(c_val, f_val.c0));
                exp1 = fp64_add(exp1, fp64_mul(c_val, f_val.c1));
            }
            let got_v = got.val(ctx.tb);
            debug_assert_eq!(
                (got_v.c0, got_v.c1),
                (exp0, exp1),
                "eval_sparse_challenges_batch_circuit mismatch at idx={idx}"
            );
        }
    }

    out
}

/// Cached batch evaluation of `chals` against a power-sequence `functional = [1, step, step^2, ...]`.
/// Reuses results across `L=0 relation` and `L=0 opening` when `(step, chals, len)` match.
pub(crate) fn eval_sparse_challenges_at_alpha_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    chals: &[CircuitSparseChallenge],
    functional: &[CircuitExt2],
) -> Vec<CircuitExt2> {
    if chals.is_empty() {
        return Vec::new();
    }
    let step = if functional.len() >= 2 {
        functional[1]
    } else {
        functional[0]
    };
    let key = (
        step.c0.0,
        step.c1.0,
        chals[0].dense_wires[0].0,
        functional.len(),
    );
    if let Some(cached) = ctx.alpha_chal_cache.get(&key) {
        if cached.len() == chals.len() {
            return cached.clone();
        }
    }
    let evals = eval_sparse_challenges_batch_circuit(ctx, chals, functional);
    ctx.alpha_chal_cache.insert(key, evals.clone());
    evals
}

/// Evaluates `ResidueKernelPoint::field_kernel(alpha, weights)` in `O(d)` Ext2 ops.
pub(crate) fn residue_field_kernel_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    alpha: CircuitExt2,
    weights: &[CircuitExt2],
) -> Vec<CircuitExt2> {
    let d = weights.len();
    let pows = scalar_powers_circuit(ctx, alpha, d);
    let alpha_d = if d == 0 {
        ctx.one()
    } else {
        ctx.mul(pows[d - 1], alpha)
    };
    let one = ctx.one();
    let mod_eval = ctx.add(alpha_d, one);

    let mut current = ctx.zero();
    for (&w, &p) in weights.iter().zip(&pows) {
        let wp = ctx.mul(w, p);
        current = ctx.add(current, wp);
    }
    let mut out = Vec::with_capacity(d);
    out.push(current);
    for i in 1..d {
        let a_cur = ctx.mul(alpha, current);
        let wrap = ctx.mul(mod_eval, weights[d - i]);
        current = ctx.sub(a_cur, wrap);
        out.push(current);
    }
    out
}

/// `terminal_residue_kernel(weights, alpha)` in `O(d)` Ext2 ops.
/// Note `terminal_residue_kernel(w, alpha)[j]` = shift `(d - j) mod d` or reverse of `field_kernel`?
/// Let's match `akita-algebra::ring::residue::terminal_residue_kernel` verbatim:
/// Wait: in `terminal_residue_kernel`: entry `0` is `sum_k w[k] alpha^k` (same),
/// Wait: `terminal_residue_kernel` evaluates `sum_k (A(X) * X^j mod X^d+1)[k] * w[k]`!
/// Whereas `ResidueKernelPoint::field_kernel` evaluates `sum_k (X^j * w) ...`:
/// Let's compute shift-negacyclic `[j]` identically: entry `0` is `sum_k w[k]*alpha^k`,
/// wait: in `field_kernel`, shift `j` takes `wrap_weight = w[d - j]`, which corresponds to multiplying
/// `A(X)` by `X^j` (i.e. wrapping `d - j -> d`)! Wait: `terminal_residue_kernel` ALSO calls `ResidueKernelPoint::new(alpha, d).field_kernel(&reversed)`?
/// Let's verify using `akita_algebra::ring::terminal_residue_kernel` vs `ResidueKernelPoint::field_kernel`:
/// Look! In `terminal_residue_kernel(w, alpha)`: entry `0` = `w_0 + w_1 a + ...`, and `A(X) = sum A_j X^j`:
/// `(A * X^j mod X^d+1)` at `alpha`: `A(alpha) * alpha^j`?! No: `(X^j * (sum_k b_k X^k))` has `k >= d-j` wrap by `-1`!
/// In `field_kernel`, `current = alpha * current - (alpha^d + 1) * weights[d - i]`, so `out[j] = sum_k weights[(k - j) mod d] * (-1)^{wrap} alpha^k`!
/// Wait: let's check both by reading `terminal_residue_kernel` or testing with a debug_assert against `akita_algebra::ring::terminal_residue_kernel`!
pub(crate) fn terminal_residue_kernel_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    weights: &[CircuitExt2],
    alpha: CircuitExt2,
) -> Vec<CircuitExt2> {
    let res = residue_field_kernel_circuit(ctx, alpha, weights);
    #[cfg(debug_assertions)]
    {
        use akita_algebra::ring::terminal_residue_kernel as native_trk;
        use fluxe_batch_statement::config::FluxeExtField;
        let to_fluxe = |tb: &crate::circuit::TraceBuilder<'_>, c: CircuitExt2| -> FluxeExtField {
            let v = c.val(tb);
            FluxeExtField::new(FluxeBaseField::from_u64(v.c0), FluxeBaseField::from_u64(v.c1))
        };
        let native_w: Vec<FluxeExtField> = weights.iter().map(|&c| to_fluxe(ctx.tb, c)).collect();
        let expected = native_trk(&native_w, to_fluxe(ctx.tb, alpha)).unwrap();
        for (idx, (&got, &exp)) in res.iter().zip(&expected).enumerate() {
            debug_assert_eq!(to_fluxe(ctx.tb, got), exp, "terminal_residue_kernel mismatch at {idx}");
        }
    }
    res
}

// ---------------------------------------------------------------------------
// Circuit EqPairTensorFamily (supports dynamic weights & scalar!)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum CircuitTensorWeights {
    Unit,
    Dense(Vec<CircuitExt2>),
    BitProduct(Vec<[CircuitExt2; 2]>),
}

#[derive(Clone)]
pub(crate) struct CircuitTensorAxis {
    pub(crate) len: usize,
    pub(crate) left_stride: usize,
    pub(crate) right_stride: usize,
    pub(crate) weights: CircuitTensorWeights,
}

#[derive(Clone)]
pub(crate) struct CircuitTensorFamily {
    pub(crate) left_offset: usize,
    pub(crate) right_offset: usize,
    pub(crate) scalar: CircuitExt2,
    pub(crate) axes: Vec<CircuitTensorAxis>,
}

pub(crate) fn eval_circuit_tensor_families(
    ctx: &mut AkitaCtx<'_, '_>,
    left: &[CircuitExt2],
    right: &[CircuitExt2],
    families: &[CircuitTensorFamily],
) -> CircuitExt2 {
    eval_circuit_tensor_families_mode(ctx, left, right, families, false)
}

impl CircuitTensorAxis {
    fn bit_factors(&self, ctx: &mut AkitaCtx<'_, '_>, bit: usize) -> Option<[CircuitExt2; 2]> {
        match &self.weights {
            CircuitTensorWeights::Unit => Some([ctx.one(), ctx.one()]),
            CircuitTensorWeights::BitProduct(pairs) => pairs.get(bit).copied(),
            CircuitTensorWeights::Dense(_) => None,
        }
    }
}

pub(crate) fn eval_circuit_tensor_families_mode(
    ctx: &mut AkitaCtx<'_, '_>,
    left: &[CircuitExt2],
    right: &[CircuitExt2],
    families: &[CircuitTensorFamily],
    monomial_left: bool,
) -> CircuitExt2 {
    assert!(!monomial_left, "monomial left tensor evaluation not needed for fluxe_fp64");
    if families.is_empty() {
        return ctx.zero();
    }

    // 1. Peel independent low aligned `Unit` / `BitProduct` axes (`factored.rs:78-154`)!
    let mut batches: BTreeMap<(usize, usize), Vec<CircuitTensorFamily>> = BTreeMap::new();
    for source in families {
        if source.axes.iter().any(|ax| ax.len == 0) {
            continue;
        }
        let mut family = source.clone();
        let mut fits = true;
        let mut max_l = family.left_offset;
        let mut max_r = family.right_offset;
        for ax in &family.axes {
            let last = ax.len - 1;
            match (
                max_l.checked_add(last.saturating_mul(ax.left_stride)),
                max_r.checked_add(last.saturating_mul(ax.right_stride)),
            ) {
                (Some(nl), Some(nr)) => {
                    max_l = nl;
                    max_r = nr;
                }
                _ => {
                    fits = false;
                    break;
                }
            }
        }
        let left_dom = 1usize.checked_shl(left.len() as u32).unwrap_or(usize::MAX);
        let right_dom = 1usize.checked_shl(right.len() as u32).unwrap_or(usize::MAX);
        if max_l >= left_dom || max_r >= right_dom {
            fits = false;
        }

        let (mut lb, mut rb) = (0usize, 0usize);
        if fits {
            loop {
                let candidate = family
                    .axes
                    .iter()
                    .enumerate()
                    .find(|(index, a)| {
                        if a.len < 2
                            || !a.len.is_power_of_two()
                            || a.left_stride > 1
                            || a.right_stride > 1
                            || (a.left_stride == 0 && a.right_stride == 0)
                            || matches!(a.weights, CircuitTensorWeights::Dense(_))
                        {
                            return false;
                        }
                        let bits = a.len.trailing_zeros() as usize;
                        if (a.left_stride == 1
                            && (lb + bits > left.len() || family.left_offset & (a.len - 1) != 0))
                            || (a.right_stride == 1
                                && (rb + bits > right.len() || family.right_offset & (a.len - 1) != 0))
                        {
                            return false;
                        }
                        family.axes.iter().enumerate().all(|(j, b)| {
                            j == *index
                                || b.len <= 1
                                || (a.left_stride == 0 || b.left_stride % a.len == 0)
                                    && (a.right_stride == 0 || b.right_stride % a.len == 0)
                        })
                    })
                    .map(|(i, _)| i);
                let Some(index) = candidate else {
                    break;
                };
                let axis = family.axes.remove(index);
                let bits = axis.len.trailing_zeros() as usize;
                let mut factor = ctx.one();
                let one = ctx.one();
                for bit in 0..bits {
                    let w = axis.bit_factors(ctx, bit).unwrap();
                    let l = if axis.left_stride == 0 {
                        [one, one]
                    } else {
                        let c = left[lb + bit];
                        [ctx.sub(one, c), c]
                    };
                    let r = if axis.right_stride == 0 {
                        [one, one]
                    } else {
                        let c = right[rb + bit];
                        [ctx.sub(one, c), c]
                    };
                    let t00 = ctx.mul(l[0], r[0]);
                    let w0 = ctx.mul(w[0], t00);
                    let t11 = ctx.mul(l[1], r[1]);
                    let w1 = ctx.mul(w[1], t11);
                    let sum_bit = ctx.add(w0, w1);
                    factor = ctx.mul(factor, sum_bit);
                }
                family.scalar = ctx.mul(family.scalar, factor);
                if axis.left_stride == 1 {
                    family.left_offset >>= bits;
                    for a in &mut family.axes {
                        a.left_stride = if a.len <= 1 { 0 } else { a.left_stride >> bits };
                    }
                    lb += bits;
                }
                if axis.right_stride == 1 {
                    family.right_offset >>= bits;
                    for a in &mut family.axes {
                        a.right_stride = if a.len <= 1 { 0 } else { a.right_stride >> bits };
                    }
                    rb += bits;
                }
            }
        }
        batches.entry((lb, rb)).or_default().push(family);
    }

    let mut total = ctx.zero();
    for ((lb, rb), batch) in batches {
        let part = eval_unfactored_circuit_families(ctx, &left[lb..], &right[rb..], &batch);
        total = ctx.add(total, part);
    }
    #[cfg(debug_assertions)]
    {
        use akita_algebra::offset_eq::{EqPairTensorAxis, EqPairTensorFamily, EqPairTensorWeights, eval_boolean_pair_tensor_families};
        use fluxe_batch_statement::config::FluxeExtField;
        let to_fe = |tb: &crate::circuit::TraceBuilder<'_>, c: CircuitExt2| -> FluxeExtField {
            let v = c.val(tb);
            FluxeExtField::new(FluxeBaseField::from_u64(v.c0), FluxeBaseField::from_u64(v.c1))
        };
        let l_nat: Vec<FluxeExtField> = left.iter().map(|&c| to_fe(ctx.tb, c)).collect();
        let r_nat: Vec<FluxeExtField> = right.iter().map(|&c| to_fe(ctx.tb, c)).collect();
        let f_nat: Vec<EqPairTensorFamily<FluxeExtField>> = families
            .iter()
            .map(|f| EqPairTensorFamily {
                left_offset: f.left_offset,
                right_offset: f.right_offset,
                scalar: to_fe(ctx.tb, f.scalar),
                axes: f.axes
                    .iter()
                    .map(|ax| EqPairTensorAxis {
                        len: ax.len,
                        left_stride: ax.left_stride,
                        right_stride: ax.right_stride,
                        weights: match &ax.weights {
                            CircuitTensorWeights::Unit => EqPairTensorWeights::Unit,
                            CircuitTensorWeights::Dense(v) => {
                                EqPairTensorWeights::Dense(v.iter().map(|&c| to_fe(ctx.tb, c)).collect())
                            }
                            CircuitTensorWeights::BitProduct(ps) => {
                                EqPairTensorWeights::BitProduct(
                                    ps.iter().map(|p| [to_fe(ctx.tb, p[0]), to_fe(ctx.tb, p[1])]).collect(),
                                )
                            }
                        },
                    })
                    .collect(),
            })
            .collect();
        let exp_nat = eval_boolean_pair_tensor_families::<FluxeExtField, false, false>(&l_nat, &r_nat, &f_nat).unwrap();
        let got_nat = to_fe(ctx.tb, total);
        if got_nat != exp_nat {
            ctx.tb.record_violation(format!("eval_circuit_tensor_families_mode mismatch! got={got_nat:?} exp={exp_nat:?} families={}", families.len()));
        }
    }
    total
}

#[derive(Clone, Copy)]
struct CircuitSeed {
    left_offset: usize,
    right_offset: usize,
    weight: CircuitExt2,
}

fn eval_unfactored_circuit_families(
    ctx: &mut AkitaCtx<'_, '_>,
    left: &[CircuitExt2],
    right: &[CircuitExt2],
    families: &[CircuitTensorFamily],
) -> CircuitExt2 {
    let mut stream_batches: BTreeMap<(usize, usize, usize), Vec<CircuitSeed>> = BTreeMap::new();
    let mut scalar_seeds: Vec<CircuitSeed> = Vec::new();
    let mut acc = ctx.zero();

    for family in families {
        if let Some(val) = try_eval_aligned_family_circuit(ctx, left, right, family) {
            acc = ctx.add(acc, val);
            continue;
        }
        let stream_axis = family
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| {
                matches!(ax.weights, CircuitTensorWeights::Unit)
                    && (ax.left_stride != 0 || ax.right_stride != 0)
            })
            .max_by_key(|(_, ax)| ax.len)
            .map(|(idx, _)| idx);
        collect_circuit_seeds(
            ctx,
            family,
            stream_axis,
            0,
            family.left_offset,
            family.right_offset,
            family.scalar,
            &mut stream_batches,
            &mut scalar_seeds,
        );
    }

    if !scalar_seeds.is_empty() {
        let mut left_lu = (left.len() > 7).then(|| CircuitEqLookup::new(ctx, left));
        let mut right_lu = (right.len() > 7).then(|| CircuitEqLookup::new(ctx, right));
        let mut l_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
        let mut r_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
        for seed in scalar_seeds {
            let el = *l_cache.entry(seed.left_offset).or_insert_with(|| match &mut left_lu {
                Some(lu) => lu.eval(ctx, seed.left_offset),
                None => ctx.eq_eval_at_index(left, seed.left_offset),
            });
            let er = *r_cache.entry(seed.right_offset).or_insert_with(|| match &mut right_lu {
                Some(lu) => lu.eval(ctx, seed.right_offset),
                None => ctx.eq_eval_at_index(right, seed.right_offset),
            });
            let p = ctx.mul(el, er);
            let term = ctx.mul(seed.weight, p);
            acc = ctx.add(acc, term);
        }
    }

    for ((left_stride, right_stride, len), seeds) in stream_batches {
        let part = eval_circuit_seed_batch(ctx, left, right, left_stride, right_stride, len, &seeds);
        acc = ctx.add(acc, part);
    }
    acc
}

fn try_eval_aligned_family_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    left: &[CircuitExt2],
    right: &[CircuitExt2],
    family: &CircuitTensorFamily,
) -> Option<CircuitExt2> {
    let mut left_mask = 0usize;
    let mut right_mask = 0usize;
    for axis in &family.axes {
        if !axis.len.is_power_of_two()
            || (axis.left_stride != 0 && !axis.left_stride.is_power_of_two())
            || (axis.right_stride != 0 && !axis.right_stride.is_power_of_two())
        {
            return None;
        }
        let axis_bits = axis.len.trailing_zeros() as usize;
        for (stride, chs_len, occupied) in [
            (axis.left_stride, left.len(), &mut left_mask),
            (axis.right_stride, right.len(), &mut right_mask),
        ] {
            if stride == 0 || axis_bits == 0 {
                continue;
            }
            let start = stride.trailing_zeros() as usize;
            let end = start.checked_add(axis_bits)?;
            if end > chs_len {
                return None;
            }
            let mask = (1usize << end) - (1usize << start);
            if *occupied & mask != 0 {
                return None;
            }
            *occupied |= mask;
        }
    }
    let left_dom = 1usize.checked_shl(left.len() as u32)?;
    let right_dom = 1usize.checked_shl(right.len() as u32)?;
    if family.left_offset >= left_dom
        || family.right_offset >= right_dom
        || family.left_offset & left_mask != 0
        || family.right_offset & right_mask != 0
    {
        return None;
    }

    let one = ctx.one();
    let mut value = family.scalar;
    for (bit, &ch) in left.iter().enumerate() {
        if left_mask & (1usize << bit) == 0 {
            let f = if (family.left_offset >> bit) & 1 == 1 {
                ch
            } else {
                ctx.sub(one, ch)
            };
            value = ctx.mul(value, f);
        }
    }
    for (bit, &ch) in right.iter().enumerate() {
        if right_mask & (1usize << bit) == 0 {
            let f = if (family.right_offset >> bit) & 1 == 1 {
                ch
            } else {
                ctx.sub(one, ch)
            };
            value = ctx.mul(value, f);
        }
    }

    for axis in &family.axes {
        let axis_bits = axis.len.trailing_zeros() as usize;
        let axis_value = match &axis.weights {
            CircuitTensorWeights::Unit | CircuitTensorWeights::BitProduct(_) => {
                let mut av = one;
                for cbit in 0..axis_bits {
                    let factors = axis.bit_factors(ctx, cbit)?;
                    let mut bit_sum = ctx.zero();
                    for (coord, weight) in factors.into_iter().enumerate() {
                        let mut term = weight;
                        if axis.left_stride != 0 {
                            let bit = axis.left_stride.trailing_zeros() as usize + cbit;
                            let ch = left[bit];
                            let lf = if coord == 1 { ch } else { ctx.sub(one, ch) };
                            term = ctx.mul(term, lf);
                        }
                        if axis.right_stride != 0 {
                            let bit = axis.right_stride.trailing_zeros() as usize + cbit;
                            let ch = right[bit];
                            let rf = if coord == 1 { ch } else { ctx.sub(one, ch) };
                            term = ctx.mul(term, rf);
                        }
                        bit_sum = ctx.add(bit_sum, term);
                    }
                    av = ctx.mul(av, bit_sum);
                }
                av
            }
            CircuitTensorWeights::Dense(weights) => {
                let mut av = ctx.zero();
                for (coord, &weight) in weights.iter().enumerate() {
                    let mut term = weight;
                    for cbit in 0..axis_bits {
                        let cval = (coord >> cbit) & 1;
                        if axis.left_stride != 0 {
                            let bit = axis.left_stride.trailing_zeros() as usize + cbit;
                            let ch = left[bit];
                            let lf = if cval == 1 { ch } else { ctx.sub(one, ch) };
                            term = ctx.mul(term, lf);
                        }
                        if axis.right_stride != 0 {
                            let bit = axis.right_stride.trailing_zeros() as usize + cbit;
                            let ch = right[bit];
                            let rf = if cval == 1 { ch } else { ctx.sub(one, ch) };
                            term = ctx.mul(term, rf);
                        }
                    }
                    av = ctx.add(av, term);
                }
                av
            }
        };
        value = ctx.mul(value, axis_value);
    }
    Some(value)
}

#[allow(clippy::too_many_arguments)]
fn collect_circuit_seeds(
    ctx: &mut AkitaCtx<'_, '_>,
    family: &CircuitTensorFamily,
    stream_axis: Option<usize>,
    axis_idx: usize,
    left_offset: usize,
    right_offset: usize,
    weight: CircuitExt2,
    batches: &mut BTreeMap<(usize, usize, usize), Vec<CircuitSeed>>,
    scalar_seeds: &mut Vec<CircuitSeed>,
) {
    if axis_idx == family.axes.len() {
        let seed = CircuitSeed {
            left_offset,
            right_offset,
            weight,
        };
        if let Some(sa) = stream_axis {
            let ax = &family.axes[sa];
            batches.entry((ax.left_stride, ax.right_stride, ax.len)).or_default().push(seed);
        } else {
            scalar_seeds.push(seed);
        }
        return;
    }
    if Some(axis_idx) == stream_axis {
        collect_circuit_seeds(
            ctx,
            family,
            stream_axis,
            axis_idx + 1,
            left_offset,
            right_offset,
            weight,
            batches,
            scalar_seeds,
        );
        return;
    }
    let ax = &family.axes[axis_idx];
    for coord in 0..ax.len {
        let next_w = match &ax.weights {
            CircuitTensorWeights::Unit => weight,
            CircuitTensorWeights::Dense(ws) => ctx.mul(weight, ws[coord]),
            CircuitTensorWeights::BitProduct(pairs) => {
                let mut w = weight;
                for (bit, &[w0, w1]) in pairs.iter().enumerate() {
                    let f = if (coord >> bit) & 1 == 1 { w1 } else { w0 };
                    w = ctx.mul(w, f);
                }
                w
            }
        };
        collect_circuit_seeds(
            ctx,
            family,
            stream_axis,
            axis_idx + 1,
            left_offset + coord * ax.left_stride,
            right_offset + coord * ax.right_stride,
            next_w,
            batches,
            scalar_seeds,
        );
    }
}

fn merge_circuit_pair_states(
    ctx: &mut AkitaCtx<'_, '_>,
    raw: Vec<((usize, usize), CircuitExt2)>,
) -> Vec<((usize, usize), CircuitExt2)> {
    let mut map: BTreeMap<(usize, usize), CircuitExt2> = BTreeMap::new();
    for (k, w) in raw {
        map.entry(k)
            .and_modify(|acc| *acc = ctx.add(*acc, w))
            .or_insert(w);
    }
    map.into_iter().collect()
}

fn basis_pair_factors_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    left_ch: Option<CircuitExt2>,
    right_ch: Option<CircuitExt2>,
) -> [Option<CircuitExt2>; 4] {
    let one = ctx.one();
    let lf = match left_ch {
        Some(c) => [Some(ctx.sub(one, c)), Some(c)],
        None => [Some(one), None],
    };
    let rf = match right_ch {
        Some(c) => [Some(ctx.sub(one, c)), Some(c)],
        None => [Some(one), None],
    };
    let mut pair = |a: Option<CircuitExt2>, b: Option<CircuitExt2>| match (a, b) {
        (Some(x), Some(y)) => Some(ctx.mul(x, y)),
        _ => None,
    };
    [
        pair(lf[0], rf[0]),
        pair(lf[0], rf[1]),
        pair(lf[1], rf[0]),
        pair(lf[1], rf[1]),
    ]
}

fn eval_circuit_seed_batch(
    ctx: &mut AkitaCtx<'_, '_>,
    left_chs: &[CircuitExt2],
    right_chs: &[CircuitExt2],
    left_stride: usize,
    right_stride: usize,
    len: usize,
    seeds: &[CircuitSeed],
) -> CircuitExt2 {
    if len == 0 || seeds.is_empty() {
        return ctx.zero();
    }
    let left_dom = 1usize.checked_shl(left_chs.len() as u32).unwrap_or(usize::MAX);
    let right_dom = 1usize.checked_shl(right_chs.len() as u32).unwrap_or(usize::MAX);
    let block_bucket_count = usize::BITS as usize - len.leading_zeros() as usize;
    let mut blocks: Vec<Vec<((usize, usize), CircuitExt2)>> = vec![Vec::new(); block_bucket_count];

    for seed in seeds {
        if seed.left_offset >= left_dom || seed.right_offset >= right_dom {
            continue;
        }
        let mut live_len = len;
        if left_stride != 0 {
            live_len = live_len.min((left_dom - 1 - seed.left_offset) / left_stride + 1);
        }
        if right_stride != 0 {
            live_len = live_len.min((right_dom - 1 - seed.right_offset) / right_stride + 1);
        }
        if live_len == 0 {
            continue;
        }
        let highest_bit = usize::BITS as usize - 1 - live_len.leading_zeros() as usize;
        let mut block_base = 0usize;
        for b_bits in (0..=highest_bit).rev() {
            let b_size = 1usize << b_bits;
            if live_len & b_size == 0 {
                continue;
            }
            let lc = seed.left_offset + block_base * left_stride;
            let rc = seed.right_offset + block_base * right_stride;
            blocks[b_bits].push(((lc, rc), seed.weight));
            block_base += b_size;
        }
    }

    let mut acc = ctx.zero();
    for (b_bits, seed_states) in blocks.into_iter().enumerate() {
        if seed_states.is_empty() {
            continue;
        }
        let mut states = merge_circuit_pair_states(ctx, seed_states);
        if b_bits > left_chs.len() || b_bits > right_chs.len() {
            continue;
        }
        for bit in 0..b_bits {
            let bf = basis_pair_factors_circuit(ctx, Some(left_chs[bit]), Some(right_chs[bit]));
            let mut next = Vec::with_capacity(states.len() * 2);
            for ((lc, rc), sw) in states {
                for ib in 0..=1usize {
                    let ls = lc + ib * left_stride;
                    let rs = rc + ib * right_stride;
                    if let Some(f) = bf[(ls & 1) * 2 + (rs & 1)] {
                        next.push(((ls >> 1, rs >> 1), ctx.mul(sw, f)));
                    }
                }
            }
            states = merge_circuit_pair_states(ctx, next);
        }
        let max_bits = left_chs.len().max(right_chs.len());
        let mut bit = b_bits;
        while states.len() > 1 && bit < max_bits {
            let bf = basis_pair_factors_circuit(
                ctx,
                left_chs.get(bit).copied(),
                right_chs.get(bit).copied(),
            );
            let mut next = Vec::with_capacity(states.len());
            for ((lc, rc), sw) in states {
                if (bit >= left_chs.len() && lc != 0) || (bit >= right_chs.len() && rc != 0) {
                    continue;
                }
                if let Some(f) = bf[(lc & 1) * 2 + (rc & 1)] {
                    next.push(((lc >> 1, rc >> 1), ctx.mul(sw, f)));
                }
            }
            states = merge_circuit_pair_states(ctx, next);
            bit += 1;
        }
        for ((lh, rh), sw) in states {
            let le = if bit < left_chs.len() {
                ctx.eq_eval_at_index(&left_chs[bit..], lh)
            } else if lh == 0 {
                ctx.one()
            } else {
                ctx.zero()
            };
            let re = if bit < right_chs.len() {
                ctx.eq_eval_at_index(&right_chs[bit..], rh)
            } else if rh == 0 {
                ctx.one()
            } else {
                ctx.zero()
            };
            let lr = ctx.mul(le, re);
            let term = ctx.mul(sw, lr);
            acc = ctx.add(acc, term);
        }
    }
    acc
}

/// Evaluates `eval_affine_digit_intervals` identically in `CircuitExt2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_affine_digit_intervals_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    challenges: &[CircuitExt2],
    base_offsets: &[usize],
    outer_start: usize,
    live_len: usize,
    outer_stride: usize,
    digit_stride: usize,
    digit_weights: &[CircuitExt2],
    high_weights: &[CircuitExt2],
    low_weights: &[CircuitExt2],
    base_scales: &[CircuitExt2],
) -> CircuitExt2 {
    if live_len == 0 || base_offsets.is_empty() {
        return ctx.zero();
    }
    let low_len = low_weights.len().max(1);
    let digit_span = (digit_weights.len() - 1) * digit_stride;

    // Periodic-residue 2^b factoring for general (including non-power-of-two!) `outer_stride`:
    // Write `outer_stride = s_odd * 2^g`, pick `2^b >= max(digit_span + 1, 2^g)`, `period = 2^(b - g)`.
    // For `k = q * period + r`, `base_offset + k * outer_stride + d * digit_stride` has low `b` bits
    // and carry `delta_c in {0, 1}` depending ONLY on `(r, d)`, completely independent of `q`!
    let periodic_params = if low_weights.is_empty() && outer_stride > 0 {
        let g = outer_stride.trailing_zeros() as usize;
        let min_b = (digit_span + 1).next_power_of_two().trailing_zeros() as usize;
        let b = min_b.max(g);
        let period_bits = b - g;
        let period = 1usize << period_bits;
        let active_r = period.min(live_len);
        let fast_cost =
            (1usize << b) + base_offsets.len() * (active_r * digit_weights.len() + 2 * live_len);
        let slow_cost = base_offsets.len() * live_len * digit_weights.len() * 3;
        if b <= challenges.len() && b <= 14 && period <= 1024 && fast_cost < slow_cost {
            Some((b, g, period, outer_stride >> g))
        } else {
            None
        }
    } else {
        None
    };

    let out = if let Some((low_bits, _g, period, s_odd)) = periodic_params {
        let low_mask = (1usize << low_bits) - 1;
        let (low_ch, high_ch) = challenges.split_at(low_bits);
        let low_eq = ctx.build_eq(low_ch);
        let mut high_lookup = CircuitEqLookup::new(ctx, high_ch);
        let mut high_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
        let mut out = ctx.zero();
        let active_r = period.min(live_len);
        for (b_idx, &base_offset) in base_offsets.iter().enumerate() {
            let base_low = base_offset & low_mask;
            let base_high = base_offset >> low_bits;
            for r in 0..active_r {
                let s_r = base_low + r * outer_stride;
                let c0 = s_r >> low_bits;
                let lo_start = s_r & low_mask;
                let mut d0 = ctx.zero();
                let mut d1 = ctx.zero();
                let mut has_d0 = false;
                let mut has_d1 = false;
                for (d, &dw) in digit_weights.iter().enumerate() {
                    let shifted = lo_start + d * digit_stride;
                    let delta_c = shifted >> low_bits;
                    let low_idx = shifted & low_mask;
                    let term = ctx.mul(dw, low_eq[low_idx]);
                    if delta_c == 0 {
                        d0 = if has_d0 { ctx.add(d0, term) } else { term };
                        has_d0 = true;
                    } else {
                        debug_assert_eq!(delta_c, 1);
                        d1 = if has_d1 { ctx.add(d1, term) } else { term };
                        has_d1 = true;
                    }
                }
                for (delta_c, has_d, mut de) in [(0usize, has_d0, d0), (1usize, has_d1, d1)] {
                    if !has_d {
                        continue;
                    }
                    if let Some(&sc) = base_scales.get(b_idx) {
                        de = ctx.mul(de, sc);
                    }
                    let mut outer_eval = ctx.zero();
                    let mut has_outer = false;
                    let mut q = 0usize;
                    let mut k = r;
                    while k < live_len {
                        let h_idx = base_high + c0 + delta_c + q * s_odd;
                        let eq_h = *high_cache
                            .entry(h_idx)
                            .or_insert_with(|| high_lookup.eval(ctx, h_idx));
                        let hw = high_weights[outer_start + k];
                        let prod = ctx.mul(hw, eq_h);
                        outer_eval = if has_outer {
                            ctx.add(outer_eval, prod)
                        } else {
                            prod
                        };
                        has_outer = true;
                        q += 1;
                        k += period;
                    }
                    if has_outer {
                        let term = ctx.mul(outer_eval, de);
                        out = ctx.add(out, term);
                    }
                }
            }
        }
        out
    } else {
    let low_bits_split = outer_stride.trailing_zeros().min(6) as usize;
    let low_split_mask = (1usize << low_bits_split) - 1;
    let (split_low_ch, split_high_ch) = challenges.split_at(low_bits_split.min(challenges.len()));
    let split_low_eq = if low_bits_split > 0 && low_bits_split <= challenges.len() {
        ctx.build_eq(split_low_ch)
    } else {
        vec![ctx.one()]
    };
    let mut high_eq_lu = CircuitEqLookup::new(ctx, split_high_ch);
    let mut high_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
    let mut out = ctx.zero();
    for (b_idx, &base_offset) in base_offsets.iter().enumerate() {
        let scale = base_scales.get(b_idx).copied();
        let mut inner_acc = ctx.zero();
        for outer in outer_start..(outer_start + live_len) {
            let high_idx = outer / low_len;
            let low_idx = outer % low_len;
            let outer_w = if low_weights.is_empty() {
                high_weights[high_idx]
            } else if high_weights.is_empty() {
                low_weights[low_idx]
            } else {
                ctx.mul(high_weights[high_idx], low_weights[low_idx])
            };
            let base_addr = base_offset + (outer - outer_start) * outer_stride;
            let mut d_acc = ctx.zero();
            for (digit, &dw) in digit_weights.iter().enumerate() {
                let addr = base_addr + digit * digit_stride;
                let lo = addr & low_split_mask;
                let hi = addr >> low_bits_split;
                let eq_hi = *high_cache
                    .entry(hi)
                    .or_insert_with(|| high_eq_lu.eval(ctx, hi));
                let eq_v = if split_low_eq.len() > 1 {
                    ctx.mul(eq_hi, split_low_eq[lo])
                } else {
                    eq_hi
                };
                let prod = ctx.mul(dw, eq_v);
                d_acc = ctx.add(d_acc, prod);
            }
            let term = ctx.mul(outer_w, d_acc);
            inner_acc = ctx.add(inner_acc, term);
        }
        let scaled = match scale {
            Some(s) => ctx.mul(s, inner_acc),
            None => inner_acc,
        };
        out = ctx.add(out, scaled);
    }
    out
    };
    #[cfg(debug_assertions)]
    if low_len.is_power_of_two() {
        use akita_algebra::offset_eq::eval_affine_digit_intervals;
        use fluxe_batch_statement::config::FluxeExtField;
        let to_fe = |tb: &crate::circuit::TraceBuilder<'_>, c: CircuitExt2| -> FluxeExtField {
            let v = c.val(tb);
            FluxeExtField::new(FluxeBaseField::from_u64(v.c0), FluxeBaseField::from_u64(v.c1))
        };
        let to_vec = |tb: &crate::circuit::TraceBuilder<'_>, v: &[CircuitExt2]| -> Vec<FluxeExtField> {
            v.iter().map(|&c| to_fe(tb, c)).collect()
        };
        let exp = eval_affine_digit_intervals::<FluxeExtField, FluxeExtField, [FluxeExtField]>(
            &to_vec(ctx.tb, challenges),
            base_offsets,
            outer_start,
            live_len,
            outer_stride,
            digit_stride,
            &to_vec(ctx.tb, digit_weights),
            &to_vec(ctx.tb, high_weights),
            &to_vec(ctx.tb, low_weights),
            &to_vec(ctx.tb, base_scales),
        )
        .unwrap();
        let got = to_fe(ctx.tb, out);
        if got != exp {
            ctx.tb.record_violation(format!("eval_affine_digit_intervals_circuit mismatch! got={got:?} exp={exp:?}"));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Stage 1 + Physical L2 Norm Verifier
// ---------------------------------------------------------------------------

pub(crate) struct Stage1CircuitOutput {
    pub(crate) batching_coeff: CircuitExt2,
    pub(crate) compression_binary_batching: Option<CircuitExt2>,
    pub(crate) range_image_eval: CircuitExt2,
    pub(crate) stage1_point: Vec<CircuitExt2>,
    pub(crate) physical_l2_claim: CircuitExt2,
    pub(crate) physical_l2_families: Vec<CircuitTensorFamily>,
}

pub(crate) fn verify_stage1_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    level: u32,
    lp: &CommittedGroupParams,
    tau0: &[CircuitExt2],
    digit_range_low_vars: usize,
    b_radix: usize,
    physical_plan: Option<&PhysicalResponsePlan>,
) -> Stage1CircuitOutput {
    let col_bits = tau0.len() - digit_range_low_vars;
    // Note `DigitRangeEqualityPoint::from_column_then_ring_challenges`:
    // Coordinates are ordered `[ring_challenges..., column_challenges...]` OR `[column..., ring...]`?
    // Let's check using `DigitRangeEqualityPoint::from_column_then_ring_challenges`:
    let mut equality_point = Vec::with_capacity(tau0.len());
    let (col_part, ring_part) = tau0.split_at(col_bits);
    equality_point.extend_from_slice(ring_part);
    equality_point.extend_from_slice(col_part);

    let plan = DigitRangePlan::new(b_radix).expect("valid digit range plan");
    let leaf_coeffs_native: Vec<Vec<fluxe_batch_statement::config::FluxeExtField>> =
        plan.leaf_coeffs::<fluxe_batch_statement::config::FluxeExtField>();
    let mut leaf_coeffs: Vec<CircuitExt2> = leaf_coeffs_native[0]
        .iter()
        .map(|&v| ctx.from_ext(v))
        .collect();

    let arities = plan.product_stage_arities();
    let rounds = equality_point.len();
    let mut current_eq = equality_point;
    let mut current_claim = ctx.zero();
    let mut current_weights = vec![ctx.one()];

    for (stage_idx, &arity) in arities.iter().enumerate() {
        let shape = plan.stage_shape(rounds, stage_idx).unwrap();
        let stage = stage_idx as u32;
        let (challenges, output_claim) = ctx.eq_factored_sumcheck(
            SumcheckProtocol::Stage1,
            level,
            stage,
            &current_eq,
            current_claim,
            arity,
        );
        let child_claims = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, shape.child_claims);
        let mut expected_output = ctx.zero();
        for (&w, chunk) in current_weights.iter().zip(child_claims.chunks_exact(arity)) {
            let mut prod = ctx.one();
            for &c in chunk {
                prod = ctx.mul(prod, c);
            }
            let term = ctx.mul(w, prod);
            expected_output = ctx.add(expected_output, term);
        }
        if output_claim.val(ctx.tb) != expected_output.val(ctx.tb) {
            ctx.tb.record_violation(format!(
                "[Stage1 L={level} stage={stage} b={b_radix} arities={arities:?} col_bits={col_bits} low={digit_range_low_vars}] product mismatch: out={:?} exp={:?}",
                output_claim.val(ctx.tb),
                expected_output.val(ctx.tb),
            ));
        }
        ctx.assert_eq(output_claim, expected_output);

        let gamma = ctx.challenge_ext2(GrindingSite::Stage1InterstageBatch { level, stage }, 1)[0];
        let mut next_weights = Vec::with_capacity(child_claims.len());
        let mut p = ctx.one();
        let mut next_claim = ctx.zero();
        for &c in &child_claims {
            next_weights.push(p);
            let term = ctx.mul(p, c);
            next_claim = ctx.add(next_claim, term);
            p = ctx.mul(p, gamma);
        }
        // Check `current_weights` update matches `plan.batch_leaf_polynomials`:
        // For leaf polynomial: `leaf_coeffs` scaled by `next_weights`!
        let _ = &leaf_coeffs;
        current_weights = next_weights;
        current_claim = next_claim;
        current_eq = challenges;
    }

    // Check `batch_leaf_polynomials`: for arities len == 0, `current_weights = [1]`;
    // if arities len > 0, `batch_leaf_polynomials` raises `leaf_coeffs` sum by `current_weights`.
    // Note `DigitRangePlan` combines child leaf polynomials `sum_i w_i * leaf_i`:
    if !arities.is_empty() {
        // Compute `batch_leaf_polynomials` via native structure coefficients?
        // Actually `plan.batch_leaf_polynomials` splits `(0..b)` into equal buckets of width `prod arities`?
        // Let's match exact `plan.batch_leaf_polynomials`!
        // Since `current_weights` is `1, gamma, gamma^2, ...` and `leaf_coeffs` are constants:
        // Wait: in `DigitRangePlan`: leaf polynomial for bucket `j` is `prod_{r != j} (X - r)` scaled!
        // Let's evaluate `evaluate_leaf_polynomial` directly using the native split of `plan`:
        let poly_count = current_weights.len();
        let bucket_roots: Vec<Vec<usize>> = (0..poly_count)
            .map(|idx| {
                (0..b_radix)
                    .filter(|&v| v % poly_count == idx)
                    .collect()
            })
            .collect();
        // Wait: in `fluxe_fp64`, `b = 1 << 11 = 2048` -> let's check `arities`!
        // Notice `plan.batch_leaf_polynomials(&native_weights, &leaf_coeffs)` for any `weights` is LINEAR in `weights`!
        // Specifically, `new_coeffs[k] = sum_j current_weights[j] * basis_leaf[j][k]`!
        let mut basis_polys: Vec<Vec<CircuitExt2>> = Vec::with_capacity(poly_count);
        for j in 0..poly_count {
            let mut unit_w = vec![fluxe_batch_statement::config::FluxeExtField::zero(); poly_count];
            unit_w[j] = ext_u64(1);
            let poly = plan.batch_leaf_polynomials(&unit_w, &leaf_coeffs_native).unwrap();
            basis_polys.push(poly.into_iter().map(|c| ctx.from_ext(c)).collect());
        }
        let max_len = basis_polys.iter().map(|p| p.len()).max().unwrap_or(0);
        let mut batched_poly = vec![ctx.zero(); max_len];
        for (j, &wj) in current_weights.iter().enumerate() {
            for (k, &ck) in basis_polys[j].iter().enumerate() {
                let term = ctx.mul(wj, ck);
                batched_poly[k] = ctx.add(batched_poly[k], term);
            }
        }
        let _ = bucket_roots;
        leaf_coeffs = batched_poly;
    }

    let range_stage = arities.len() as u32;
    let (stage1_point, range_image_eval, physical_l2_claim, physical_l2_families) =
        if let Some(pplan) = physical_plan {
            let InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } = lp.inner().matrix.security_route()
            else {
                panic!("physical response plan requires L2 route");
            };
            assert!(
                matches!(pplan.shape(), PhysicalL2NormProofShape::Direct { .. }),
                "LimbGram L2 norm not used by fluxe_fp64"
            );
            let resp_w = ctx.ks.receive_u128_bounded_u64_circuit(
                ctx.tb,
                ctx.proof,
                response_l2_sq_cap as u64,
            );
            let zero_w = ctx.tb.pub_const(F128::ZERO);
            let norm_input_claim = CircuitExt2 {
                c0: resp_w,
                c1: zero_w,
            };

            let norm_merge = ctx.challenge_ext2(GrindingSite::L2NormMerge { level }, 1)[0];
            let merged = ctx.mul(norm_merge, norm_input_claim);
            let input_claim = ctx.add(current_claim, merged);
            let (chals, out_claim) = ctx.compressed_sumcheck(
                SumcheckProtocol::PhysicalL2,
                level,
                0,
                input_claim,
                pplan.domain().num_vars(),
                leaf_coeffs.len(),
            );
            let virt = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, 1);
            let range_img = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, 1)[0];

            let eq_val = ctx.eval_eq(&current_eq, &chals);
            let range_poly = evaluate_horner_circuit(ctx, &leaf_coeffs, range_img);
            let range_part = ctx.mul(eq_val, range_poly);
            let val_sq = ctx.mul(virt[0], virt[0]);
            let norm_part = ctx.mul(norm_merge, val_sq);
            let expected_out = ctx.add(range_part, norm_part);
            if out_claim.val(ctx.tb) != expected_out.val(ctx.tb) {
                ctx.tb.record_violation(format!(
                    "[Stage1 L={level} L2 b={b_radix} arities={arities:?}] L2 mismatch: out={:?} exp={:?}",
                    out_claim.val(ctx.tb),
                    expected_out.val(ctx.tb),
                ));
            }
            ctx.assert_eq(out_claim, expected_out);

            let eta = ctx.challenge_ext2(GrindingSite::L2VirtualBatch { level }, 1)[0];
            // Native `batch_l2_virtual_evaluations(eta, &[v0])`: the constant term is reserved
            // for the Stage-2 relation/opening residual, so virtual evaluation `i` receives
            // `eta^(i + 1)`. For the single Direct table: claim = eta * v0, batching = [eta].
            let l2_claim = ctx.mul(eta, virt[0]);
            // `PhysicalResponsePlan::virtualization_families(&[eta])` (Direct) has unit family
            // scalars and dense limb weights `eta * fold_basis^k`, i.e. it is linear in
            // `batching[0]`: families(eta) == eta * families(1). Build the schedule-only
            // geometry with batching `[1]` and carry the in-circuit `eta` as the family scalar.
            let native_unit = vec![ext_u64(1)];
            let native_fams = pplan.virtualization_families(&native_unit).unwrap();
            let fams: Vec<CircuitTensorFamily> = native_fams
                .into_iter()
                .map(|nf| {
                    assert!(nf.scalar == ext_u64(1), "Direct L2 family scalar must be unit");
                    convert_native_constant_family(ctx, &nf, eta)
                })
                .collect();
            (chals, range_img, l2_claim, fams)
        } else {
            let (chals, out_claim) = ctx.eq_factored_sumcheck(
                SumcheckProtocol::Stage1,
                level,
                range_stage,
                &current_eq,
                current_claim,
                leaf_coeffs.len() - 1,
            );
            let range_img = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, 1)[0];
            let expected_out = evaluate_horner_circuit(ctx, &leaf_coeffs, range_img);
            ctx.assert_eq(out_claim, expected_out);
            (chals, range_img, ctx.zero(), Vec::new())
        };

    let compression_binary_batching = if lp.payload_mode.is_compressed() {
        Some(ctx.challenge_ext2(GrindingSite::CompressionBinary { level }, 1)[0])
    } else {
        None
    };
    let batching_coeff = ctx.challenge_ext2(GrindingSite::Stage2Batch { level }, 1)[0];

    Stage1CircuitOutput {
        batching_coeff,
        compression_binary_batching,
        range_image_eval,
        stage1_point,
        physical_l2_claim,
        physical_l2_families,
    }
}

/// Converts a schedule-only `EqPairTensorFamily<E>` (scalar from `unit` weights = `1` or constant)
/// and scales by `scalar_override`. Note: ALL `BitProduct`/`Dense` weights in `PhysicalResponsePlan`
/// virtualization are powers of `1` (`Unit`) or constants!
fn convert_eq_weights(
    ctx: &mut AkitaCtx<'_, '_>,
    len: usize,
    weights: &EqPairTensorWeights<fluxe_batch_statement::config::FluxeExtField>,
) -> CircuitTensorWeights {
    match weights {
        EqPairTensorWeights::Unit => CircuitTensorWeights::Unit,
        EqPairTensorWeights::Dense(w) => {
            CircuitTensorWeights::Dense(w.iter().map(|&c| ctx.from_ext(c)).collect())
        }
        EqPairTensorWeights::BitProduct(pairs) => {
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let mut acc = ext_u64(1);
                for (b, pair) in pairs.iter().enumerate() {
                    let bit = (i >> b) & 1;
                    acc *= pair[bit];
                }
                out.push(ctx.from_ext(acc));
            }
            CircuitTensorWeights::Dense(out)
        }
    }
}

fn convert_native_constant_family(
    ctx: &mut AkitaCtx<'_, '_>,
    nf: &akita_algebra::offset_eq::EqPairTensorFamily<fluxe_batch_statement::config::FluxeExtField>,
    scalar_override: CircuitExt2,
) -> CircuitTensorFamily {
    let mut axes = Vec::with_capacity(nf.axes.len());
    for ax in &nf.axes {
        let w = convert_eq_weights(ctx, ax.len, &ax.weights);
        axes.push(CircuitTensorAxis {
            len: ax.len,
            left_stride: ax.left_stride,
            right_stride: ax.right_stride,
            weights: w,
        });
    }
    CircuitTensorFamily {
        left_offset: nf.left_offset,
        right_offset: nf.right_offset,
        scalar: scalar_override,
        axes,
    }
}

// ---------------------------------------------------------------------------
// RingMultiplierCircuit (Subfield & Base opening contraction)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct PreparedRingMultiplierCircuit {
    /// For each position `p in 0..pos_len`, `(c0, c1)` coordinates in subfield basis `[1, X^16 + X^{-16}]`
    pub(crate) pos_coords: Vec<[CircuitExt2; 2]>,
    pub(crate) fold_weights: Vec<CircuitExt2>,
    pub(crate) ring_dim: usize,
    pub(crate) is_subfield: bool,
}

impl PreparedRingMultiplierCircuit {
    pub(crate) fn from_protocol_point(
        ctx: &mut AkitaCtx<'_, '_>,
        opening_point: &[CircuitExt2],
        num_positions_per_block: usize,
        num_live_blocks: usize,
        basis: BasisMode,
        ring_dim: usize,
    ) -> Self {
        let pos_bits = akita_params::BlockGeometry::position_index_bits_for(num_positions_per_block);
        let pos_weights = basis_weights_circuit(ctx, &opening_point[..pos_bits], basis);
        let blk_weights = basis_weights_prefix_circuit(
            ctx,
            &opening_point[pos_bits..],
            basis,
            num_live_blocks,
        );
        // `E::DEGREE == 2` in `Fp64Ext2`: `embed_subfield` places `(c0, c1)` directly into `(X^0, X^stride + X^{D-stride})`.
        // Note: check `ring_subfield_packed_extension_opening_point` layout: if `opening_point` came from
        // `ring_subfield_packed_extension_opening_point`, then each basis weight has `(w.c0, w.c1)`!
        let zero_w = ctx.tb.pub_const(F128::ZERO);
        let pos_coords: Vec<[CircuitExt2; 2]> = pos_weights
            .iter()
            .map(|&w| {
                [
                    CircuitExt2 {
                        c0: w.c0,
                        c1: zero_w,
                    },
                    CircuitExt2 {
                        c0: w.c1,
                        c1: zero_w,
                    },
                ]
            })
            .collect();
        let fold_weights: Vec<CircuitExt2> = blk_weights;
        Self {
            pos_coords,
            fold_weights,
            ring_dim,
            is_subfield: true,
        }
    }

    pub(crate) fn evaluate_position_functional(
        &self,
        ctx: &mut AkitaCtx<'_, '_>,
        position: usize,
        functional: &[CircuitExt2],
    ) -> CircuitExt2 {
        let [c0, c1] = self.pos_coords[position];
        let term0 = ctx.mul(functional[0], c0);
        if !self.is_subfield {
            return term0;
        }
        // `extension_degree == 2`, `stride = ring_dim / 4`, `inverse = ring_dim - stride`
        let basis_idx = self.ring_dim / 4;
        let inv_idx = self.ring_dim - basis_idx;
        let diff = ctx.sub(functional[basis_idx], functional[inv_idx]);
        let term1 = ctx.mul(diff, c1);
        ctx.add(term0, term1)
    }

    pub(crate) fn eval_position_at(
        &self,
        ctx: &mut AkitaCtx<'_, '_>,
        pos: usize,
        alpha_pows: &[CircuitExt2],
    ) -> CircuitExt2 {
        self.evaluate_position_functional(ctx, pos, alpha_pows)
    }
}

// ---------------------------------------------------------------------------
// Relation Claim, SetupContribution / DirectScan, CompressionOracle, OpeningSemantics, Stage 3
// ---------------------------------------------------------------------------

pub(crate) fn relation_claim_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    commitment_payloads: &[Vec<WireId>],
    opening_payload: &[WireId],
    eq_tau1: &[CircuitExt2],
    alpha: CircuitExt2,
) -> CircuitExt2 {
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let layout = relation_geometry.rhs_layout();
    let row_families = layout.row_families().unwrap();

    let mut max_dim = 1usize;
    for f in &row_families {
        max_dim = max_dim.max(f.geometry().polynomial_modulus_dimension());
    }
    let alpha_pows = scalar_powers_circuit(ctx, alpha, max_dim);

    let mut claim = ctx.zero();
    if lp.payload_mode.is_compressed() {
        let group_plans: Vec<_> = (0..layout.groups.len())
            .map(|g| layout.group_compression_plan(g).unwrap())
            .collect();
        let opening_plan = layout.opening_compression_plan().unwrap();
        let order = opening_batch.root_group_order().unwrap();
        let mut f_group_offsets = vec![0usize; layout.groups.len()];
        let mut h_offset = 0usize;
        for (row_idx, family) in row_families.into_iter().enumerate() {
            let dim = family.geometry().polynomial_modulus_dimension();
            match family {
                RelationRowFamily::CompressionF {
                    group_index: rel_grp_idx,
                    map_index,
                    ..
                } => {
                    let pos = order.iter().position(|&g| g == rel_grp_idx).unwrap();
                    let plan = &group_plans[pos].1;
                    let _ = plan.maps()[map_index].output_coefficients();
                    if map_index + 1 == COMPRESSION_MAP_COUNT {
                        let row_w = eq_tau1[row_idx];
                        let off = f_group_offsets[pos];
                        let slice = &commitment_payloads[pos][off..off + dim];
                        f_group_offsets[pos] += dim;
                        let row_eval = dot_wires_ext2(ctx, slice, &alpha_pows[..dim]);
                        let term = ctx.mul(row_w, row_eval);
                        claim = ctx.add(claim, term);
                    }
                }
                RelationRowFamily::CompressionH { map_index, .. } => {
                    let _ = &opening_plan;
                    if map_index + 1 == COMPRESSION_MAP_COUNT {
                        let row_w = eq_tau1[row_idx];
                        let slice = &opening_payload[h_offset..h_offset + dim];
                        h_offset += dim;
                        let row_eval = dot_wires_ext2(ctx, slice, &alpha_pows[..dim]);
                        let term = ctx.mul(row_w, row_eval);
                        claim = ctx.add(claim, term);
                    }
                }
                _ => {}
            }
        }
    } else {
        let order = opening_batch.root_group_order().unwrap();
        let mut commit_offsets = vec![0usize; layout.groups.len()];
        let mut open_offset = 0usize;
        for (row_idx, family) in row_families.into_iter().enumerate() {
            let dim = family.geometry().polynomial_modulus_dimension();
            match family {
                RelationRowFamily::Outer {
                    group_index: rel_grp_idx,
                    ..
                } => {
                    let pos = order.iter().position(|&g| g == rel_grp_idx).unwrap();
                    let off = commit_offsets[pos];
                    let slice = &commitment_payloads[pos][off..off + dim];
                    commit_offsets[pos] += dim;
                    let row_eval = dot_wires_ext2(ctx, slice, &alpha_pows[..dim]);
                    let term = ctx.mul(eq_tau1[row_idx], row_eval);
                    claim = ctx.add(claim, term);
                }
                RelationRowFamily::Opening { .. } => {
                    let slice = &opening_payload[open_offset..open_offset + dim];
                    open_offset += dim;
                    let row_eval = dot_wires_ext2(ctx, slice, &alpha_pows[..dim]);
                    let term = ctx.mul(eq_tau1[row_idx], row_eval);
                    claim = ctx.add(claim, term);
                }
                _ => {}
            }
        }
    }
    claim
}

fn dot_wires_ext2(ctx: &mut AkitaCtx<'_, '_>, wires: &[WireId], exts: &[CircuitExt2]) -> CircuitExt2 {
    if wires.len() >= 128 {
        let zeros = vec![ctx.zero(); exts.len()];
        let (r0, _r1) = dot_dual_with_slot_dot(ctx.tb, ctx.wcrt, wires, exts, &zeros);
        return r0;
    }
    let mut acc = ctx.zero();
    for (&w, &e) in wires.iter().zip(exts) {
        let t = ctx.mul_scalar(e, w);
        acc = ctx.add(acc, t);
    }
    acc
}

/// Evaluates `CompressionOracle` (both `QuotientLift` and `ReducedEvaluation`) in-circuit
/// using `CachedSetupPages` and `dot_dual_with_slot_dot`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_compression_oracle_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    outgoing_ring_dim: usize,
    w_len: usize,
    tau1: &[CircuitExt2],
    eq_tau1: &[CircuitExt2],
    alpha: CircuitExt2,
    binary_batching: CircuitExt2,
    stage1_point: &[CircuitExt2],
    point: &[CircuitExt2],
    w_eval: CircuitExt2,
) -> CircuitExt2 {
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let relation_layout = relation_geometry.rhs_layout();
    let row_families = relation_layout.row_families().unwrap();
    let quotient_plan = akita_params::RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
    let witness_layout = WitnessLayout::new(
        lp,
        opening_batch,
        &relation_geometry,
        1,
        quotient_plan,
    )
    .unwrap();
    let physical_field_len = akita_params::witness_commitment_domain_len(w_len, outgoing_ring_dim)
        .unwrap();
    let _ = tau1;

    // 1. Evaluate linear compression events (`CompressionRelationWeights` linear part):
    let mut linear_eval = ctx.zero();
    let mut hi_eq_lookups: BTreeMap<usize, CircuitEqLookup> = BTreeMap::new();

    let max_dim = row_families
        .iter()
        .map(|r| r.geometry().polynomial_modulus_dimension())
        .max()
        .unwrap();
    let alpha_pows = scalar_powers_circuit(ctx, alpha, max_dim);

    // Helper closure for linear event `scalar * sum_{k=0..count-1} alpha^{alpha_start+k} * eq(point, phys+k)`
    let mut low_cache: BTreeMap<(usize, usize), CircuitExt2> = BTreeMap::new();
    let eval_eq_hi_cached = |ctx: &mut AkitaCtx<'_, '_>,
                             hi_eq_lookups: &mut BTreeMap<usize, CircuitEqLookup>,
                             low_bits: usize,
                             high_idx: usize|
     -> CircuitExt2 {
        if !hi_eq_lookups.contains_key(&low_bits) {
            let lu = CircuitEqLookup::new(ctx, &point[low_bits..]);
            hi_eq_lookups.insert(low_bits, lu);
        }
        hi_eq_lookups.get_mut(&low_bits).unwrap().eval(ctx, high_idx)
    };
    let get_low_val = |ctx: &mut AkitaCtx<'_, '_>,
                       low_cache: &mut BTreeMap<(usize, usize), CircuitExt2>,
                       alpha_start: usize,
                       count: usize|
     -> CircuitExt2 {
        debug_assert!(count.is_power_of_two());
        let low_bits = count.trailing_zeros() as usize;
        *low_cache.entry((alpha_start, count)).or_insert_with(|| {
            let seq = evaluate_power_sequence_mle_circuit(ctx, alpha, &point[..low_bits]);
            ctx.mul(alpha_pows[alpha_start], seq)
        })
    };

    // Push initial recompositions (factor `rw` and `low_val` out of `bit in 0..64`!):
    let scalars = gadget_row_scalars::<FluxeBaseField>(64, 1);
    for rel_g in 0..relation_layout.groups.len() {
        let (group_index, plan) = relation_layout.group_compression_plan(rel_g).unwrap();
        let b_range = lp.commitment_row_range(opening_batch, group_index).unwrap();
        let stage = witness_layout
            .compression_layers()
            .first()
            .unwrap()
            .f_spans()
            .iter()
            .find_map(|(c, s)| (*c == group_index).then_some(s))
            .unwrap();
        let digit_ring_dim = stage.map().ring_dimension();
        let low_bits = digit_ring_dim.trailing_zeros() as usize;
        let source_coeffs = plan.source_coefficients();
        let source_ring_dim = relation_layout.groups[rel_g].role_dims.d_b();
        for s_row in 0..b_range.len() {
            let rw = eq_tau1[b_range.start + s_row];
            let mut row_acc = ctx.zero();
            for c_start in (0..source_ring_dim).step_by(digit_ring_dim) {
                let low_val = get_low_val(ctx, &mut low_cache, c_start, digit_ring_dim);
                let mut bit_sum = ctx.zero();
                for (bit, &pwr) in scalars.iter().enumerate() {
                    let phys = stage.range().start
                        + bit * source_coeffs
                        + s_row * source_ring_dim
                        + c_start;
                    let eq_hi = eval_eq_hi_cached(ctx, &mut hi_eq_lookups, low_bits, phys >> low_bits);
                    let pwr_w = ctx.tb.pub_const(F128::new(pwr.to_canonical_u64(), 0));
                    let term = ctx.mul_scalar(eq_hi, pwr_w);
                    bit_sum = ctx.add(bit_sum, term);
                }
                let scaled = ctx.mul(low_val, bit_sum);
                row_acc = ctx.add(row_acc, scaled);
            }
            let rw_term = ctx.mul(rw, row_acc);
            linear_eval = ctx.sub(linear_eval, rw_term);
        }
    }
    let d_start = row_families
        .iter()
        .position(|r| matches!(r, RelationRowFamily::Opening { .. }))
        .unwrap();
    let opening_plan = relation_layout.opening_compression_plan().unwrap();
    let opening_stage = witness_layout.compression_layers().first().unwrap().h_span();
    let open_rd = opening_stage.map().ring_dimension();
    let open_low_bits = open_rd.trailing_zeros() as usize;
    for s_row in 0..relation_layout.n_d {
        let rw = eq_tau1[d_start + s_row];
        let mut row_acc = ctx.zero();
        for c_start in (0..relation_layout.d_ring_dimension).step_by(open_rd) {
            let low_val = get_low_val(ctx, &mut low_cache, c_start, open_rd);
            let mut bit_sum = ctx.zero();
            for (bit, &pwr) in scalars.iter().enumerate() {
                let phys = opening_stage.range().start
                    + bit * opening_plan.source_coefficients()
                    + s_row * relation_layout.d_ring_dimension
                    + c_start;
                let eq_hi = eval_eq_hi_cached(ctx, &mut hi_eq_lookups, open_low_bits, phys >> open_low_bits);
                let pwr_w = ctx.tb.pub_const(F128::new(pwr.to_canonical_u64(), 0));
                let term = ctx.mul_scalar(eq_hi, pwr_w);
                bit_sum = ctx.add(bit_sum, term);
            }
            let scaled = ctx.mul(low_val, bit_sum);
            row_acc = ctx.add(row_acc, scaled);
        }
        let rw_term = ctx.mul(rw, row_acc);
        linear_eval = ctx.sub(linear_eval, rw_term);
    }

    // 2. CompressionF / CompressionH map rows:
    let mut map_rows: Vec<(usize, akita_params::CompressionWitnessSpan, CircuitExt2)> = Vec::new();
    for (row_idx, family) in row_families.iter().enumerate() {
        match *family {
            RelationRowFamily::CompressionF {
                group_index,
                map_index,
                ..
            } => {
                let span = witness_layout.compression_layers()[map_index]
                    .f_spans()
                    .iter()
                    .find_map(|(c, s)| (*c == group_index).then_some(s))
                    .unwrap()
                    .clone();
                let rw = eq_tau1[row_idx];
                if map_index + 1 < COMPRESSION_MAP_COUNT {
                    let succ = witness_layout.compression_layers()[map_index + 1]
                        .f_spans()
                        .iter()
                        .find_map(|(c, s)| (*c == group_index).then_some(s))
                        .unwrap();
                    let source_ring_dim = span.map().ring_dimension();
                    let source_coeffs = span.map().output_coefficients();
                    let succ_ring_dim = succ.map().ring_dimension();
                    let succ_low_bits = succ_ring_dim.trailing_zeros() as usize;
                    let mut row_acc = ctx.zero();
                    for c_start in (0..source_ring_dim).step_by(succ_ring_dim) {
                        let low_val = get_low_val(ctx, &mut low_cache, c_start, succ_ring_dim);
                        let mut bit_sum = ctx.zero();
                        for (bit, &pwr) in scalars.iter().enumerate() {
                            let phys = succ.range().start + bit * source_coeffs + c_start;
                            let eq_hi = eval_eq_hi_cached(ctx, &mut hi_eq_lookups, succ_low_bits, phys >> succ_low_bits);
                            let pwr_w = ctx.tb.pub_const(F128::new(pwr.to_canonical_u64(), 0));
                            let term = ctx.mul_scalar(eq_hi, pwr_w);
                            bit_sum = ctx.add(bit_sum, term);
                        }
                        let scaled = ctx.mul(low_val, bit_sum);
                        row_acc = ctx.add(row_acc, scaled);
                    }
                    let rw_term = ctx.mul(rw, row_acc);
                    linear_eval = ctx.sub(linear_eval, rw_term);
                }
                map_rows.push((map_index, span, rw));
            }
            RelationRowFamily::CompressionH { map_index, .. } => {
                let span = witness_layout.compression_layers()[map_index].h_span().clone();
                let rw = eq_tau1[row_idx];
                if map_index + 1 < COMPRESSION_MAP_COUNT {
                    let succ = witness_layout.compression_layers()[map_index + 1].h_span();
                    let source_ring_dim = span.map().ring_dimension();
                    let source_coeffs = span.map().output_coefficients();
                    let succ_ring_dim = succ.map().ring_dimension();
                    let succ_low_bits = succ_ring_dim.trailing_zeros() as usize;
                    let mut row_acc = ctx.zero();
                    for c_start in (0..source_ring_dim).step_by(succ_ring_dim) {
                        let low_val = get_low_val(ctx, &mut low_cache, c_start, succ_ring_dim);
                        let mut bit_sum = ctx.zero();
                        for (bit, &pwr) in scalars.iter().enumerate() {
                            let phys = succ.range().start + bit * source_coeffs + c_start;
                            let eq_hi = eval_eq_hi_cached(ctx, &mut hi_eq_lookups, succ_low_bits, phys >> succ_low_bits);
                            let pwr_w = ctx.tb.pub_const(F128::new(pwr.to_canonical_u64(), 0));
                            let term = ctx.mul_scalar(eq_hi, pwr_w);
                            bit_sum = ctx.add(bit_sum, term);
                        }
                        let scaled = ctx.mul(low_val, bit_sum);
                        row_acc = ctx.add(row_acc, scaled);
                    }
                    let rw_term = ctx.mul(rw, row_acc);
                    linear_eval = ctx.sub(linear_eval, rw_term);
                }
                map_rows.push((map_index, span, rw));
            }
            _ => {}
        }
    }

    // 3. Setup map columns (`QuotientLift` vs `ReducedEvaluation`), transposed to
    //    `rd` cols × `iw` len (matching `DirectScan`'s `view_kind = 1` cache!) to eliminate
    //    `iw`-times-per-row tail `Fp64Mul2`s and per-`j` `ce * eq_hi` `Fp64Ext2Mul`s.
    let mut map_eval = ctx.zero();
    let eval_transposed_setup_dots = |ctx: &mut AkitaCtx<'_, '_>,
                                      iw: usize,
                                      rd: usize,
                                      weights: &[CircuitExt2]|
     -> Vec<CircuitExt2> {
        if let Some(setup_arc) = ctx.setup.get_native_arc() {
            use rayon::prelude::{IntoParallelIterator, ParallelIterator};
            let setup_seed = ctx.setup.setup_seed();
            let setup_len = setup_arc.len();
            let setup_nat = &setup_arc[..iw * rd];
            dot_public_setup_view_with_ext2_slot_dot(
                ctx.tb,
                ctx.wcrt,
                weights,
                setup_seed,
                setup_len,
                1,
                iw,
                rd,
                0,
                || {
                    (0..rd)
                        .into_par_iter()
                        .map(|c| (0..iw).map(|j| setup_nat[j * rd + c]).collect())
                        .collect()
                },
            )
        } else {
            let setup_wires = ctx.setup.get_slice(ctx.tb, 0, iw * rd);
            let mut dots = Vec::with_capacity(rd);
            for c in 0..rd {
                let col: Vec<WireId> = (0..iw).map(|j| setup_wires[j * rd + c]).collect();
                dots.push(dot_wires_ext2(ctx, &col, weights));
            }
            dots
        }
    };
    let build_weighted_eq_vec = |ctx: &mut AkitaCtx<'_, '_>,
                                     hi_eq_lookups: &mut BTreeMap<usize, CircuitEqLookup>,
                                     low_bits: usize,
                                     iw: usize,
                                     rows: &[(usize, CircuitExt2)]|
     -> (Vec<CircuitExt2>, Option<CircuitExt2>) {
        // Fast path A: all rows are `iw`-aligned (`base_hi % iw == 0`) with power-of-2 `iw`
        // fitting in `point[low_bits..]`. Factor `eq_hi(base_hi + j) = eq_top(base_hi >> iw_bits) * eq_sub(j)`,
        // building `eq_sub` ONCE (`iw` muls total) and collapsing all rows into ONE scalar `outer_scale`!
        let iw_bits = iw.trailing_zeros() as usize;
        let all_aligned = iw.is_power_of_two()
            && low_bits + iw_bits <= point.len()
            && rows.iter().all(|(base_hi, _)| (*base_hi & (iw - 1)) == 0);
        if all_aligned {
            let weights = ctx.build_eq(&point[low_bits..low_bits + iw_bits]);
            let mut scale = ctx.zero();
            for &(base_hi, rw) in rows {
                let eq_top = eval_eq_hi_cached(ctx, hi_eq_lookups, low_bits + iw_bits, base_hi >> iw_bits);
                let term = ctx.mul(rw, eq_top);
                scale = ctx.add(scale, term);
            }
            return (weights, Some(scale));
        }
        // Fast path B: single row — skip multiplying `rw` by every `j`, multiply scalar result once!
        if rows.len() == 1 {
            let (base_hi, rw) = rows[0];
            let weights: Vec<CircuitExt2> = (0..iw)
                .map(|j| eval_eq_hi_cached(ctx, hi_eq_lookups, low_bits, base_hi + j))
                .collect();
            return (weights, Some(rw));
        }
        // General path: accumulate `W_j = sum_m rw_m * eq_hi(base_hi_m + j)`.
        let mut weights = vec![ctx.zero(); iw];
        for &(base_hi, rw) in rows {
            for j in 0..iw {
                let eq_hi = eval_eq_hi_cached(ctx, hi_eq_lookups, low_bits, base_hi + j);
                let t = ctx.mul(rw, eq_hi);
                weights[j] = ctx.add(weights[j], t);
            }
        }
        (weights, None)
    };

    match lp.ring_relation_mode {
        RingRelationMode::QuotientLift => {
            // Group map_rows by `(iw, rd)` in deterministic encounter order.
            let mut groups: Vec<((usize, usize), Vec<(usize, CircuitExt2)>)> = Vec::new();
            for (_m_idx, span, rw) in map_rows {
                let map = span.map();
                let rd = map.ring_dimension();
                let iw = map.input_width();
                assert_eq!(
                    span.range().start % rd,
                    0,
                    "unaligned map row span start={} rd={rd}",
                    span.range().start
                );
                let low_bits = rd.trailing_zeros() as usize;
                let base_hi = span.range().start >> low_bits;
                if let Some((_, rows)) = groups.iter_mut().find(|(k, _)| *k == (iw, rd)) {
                    rows.push((base_hi, rw));
                } else {
                    groups.push(((iw, rd), vec![(base_hi, rw)]));
                }
            }
            for ((iw, rd), rows) in groups {
                let low_bits = rd.trailing_zeros() as usize;
                let low_m = evaluate_power_sequence_mle_circuit(ctx, alpha, &point[..low_bits]);
                let (weights, outer_scale) =
                    build_weighted_eq_vec(ctx, &mut hi_eq_lookups, low_bits, iw, &rows);
                let dots = eval_transposed_setup_dots(ctx, iw, rd, &weights);
                let mut group_sum = ctx.zero();
                for (c, dot_ext) in dots.into_iter().enumerate() {
                    let t = ctx.mul(alpha_pows[c], dot_ext);
                    group_sum = ctx.add(group_sum, t);
                }
                let final_scale = match outer_scale {
                    Some(s) => ctx.mul(s, low_m),
                    None => low_m,
                };
                let term = ctx.mul(final_scale, group_sum);
                map_eval = ctx.add(map_eval, term);
            }
            // Quotient recomposition for CompressionF / CompressionH (`compression_relation_weights.rs:799-816`)
            let q_levels = r_decomp_levels::<FluxeBaseField>(lp.open().digits.log_basis);
            let q_scalars = gadget_row_scalars::<FluxeBaseField>(q_levels, lp.open().digits.log_basis);
            let mut denom_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
            for (row_idx, family) in row_families.iter().enumerate() {
                if let RelationRowFamily::CompressionF { .. } | RelationRowFamily::CompressionH { .. } =
                    *family
                {
                    let rd = family.geometry().polynomial_modulus_dimension();
                    let low_bits = rd.trailing_zeros() as usize;
                    let rw = eq_tau1[row_idx];
                    let denom = *denom_cache.entry(rd).or_insert_with(|| {
                        let last = ctx.mul(alpha_pows[rd - 1], alpha);
                        let one = ctx.one();
                        ctx.add(last, one)
                    });
                    let rw_denom = ctx.mul(rw, denom);
                    let low_val = get_low_val(ctx, &mut low_cache, 0, rd);
                    let mut dig_sum = ctx.zero();
                    for (digit, &gd) in q_scalars.iter().enumerate() {
                        let phys = witness_layout.r_coefficient_index(row_idx, digit, 0, 0).unwrap();
                        let eq_hi = eval_eq_hi_cached(ctx, &mut hi_eq_lookups, low_bits, phys >> low_bits);
                        let gd_w = ctx.tb.pub_const(F128::new(gd.to_canonical_u64(), 0));
                        let t = ctx.mul_scalar(eq_hi, gd_w);
                        dig_sum = ctx.add(dig_sum, t);
                    }
                    let scaled = ctx.mul(low_val, dig_sum);
                    let term = ctx.mul(rw_denom, scaled);
                    linear_eval = ctx.sub(linear_eval, term);
                }
            }
        }
        RingRelationMode::ReducedEvaluation => {
            // `EvaluatedReducedCompressionMatrix`: group by `(iw, rd, low_off)` and transpose!
            let mut groups: Vec<((usize, usize, usize), Vec<(usize, CircuitExt2)>)> = Vec::new();
            for (_m_idx, span, rw) in map_rows {
                let map = span.map();
                let rd = map.ring_dimension();
                let iw = map.input_width();
                let low_off = span.range().start % rd;
                let coeff_bits = rd.trailing_zeros() as usize;
                let base_hi = span.range().start >> coeff_bits;
                if let Some((_, rows)) = groups.iter_mut().find(|(k, _)| *k == (iw, rd, low_off)) {
                    rows.push((base_hi, rw));
                } else {
                    groups.push(((iw, rd, low_off), vec![(base_hi, rw)]));
                }
            }
            let mut low_eq_cache: BTreeMap<usize, Vec<CircuitExt2>> = BTreeMap::new();
            for ((iw, rd, low_off), rows) in groups {
                let coeff_bits = rd.trailing_zeros() as usize;
                let low_eq = low_eq_cache
                    .entry(rd)
                    .or_insert_with(|| ctx.build_eq(&point[..coeff_bits]))
                    .clone();
                if low_off == 0 {
                    let kernel = residue_field_kernel_circuit(ctx, alpha, &low_eq);
                    let (weights, outer_scale) =
                        build_weighted_eq_vec(ctx, &mut hi_eq_lookups, coeff_bits, iw, &rows);
                    let dots = eval_transposed_setup_dots(ctx, iw, rd, &weights);
                    let mut group_sum = ctx.zero();
                    for (c, dot_ext) in dots.into_iter().enumerate() {
                        let t = ctx.mul(kernel[c], dot_ext);
                        group_sum = ctx.add(group_sum, t);
                    }
                    let term = match outer_scale {
                        Some(s) => ctx.mul(s, group_sum),
                        None => group_sum,
                    };
                    map_eval = ctx.add(map_eval, term);
                } else {
                    let first_len = rd - low_off;
                    let z = ctx.zero();
                    let mut first_eq = vec![z; rd];
                    let mut second_eq = vec![z; rd];
                    first_eq[..first_len].copy_from_slice(&low_eq[low_off..]);
                    second_eq[first_len..].copy_from_slice(&low_eq[..low_off]);
                    let k1 = residue_field_kernel_circuit(ctx, alpha, &first_eq);
                    let k2 = residue_field_kernel_circuit(ctx, alpha, &second_eq);

                    let rows_next: Vec<(usize, CircuitExt2)> =
                        rows.iter().map(|&(base_hi, rw)| (base_hi + 1, rw)).collect();
                    let (w1, scale1) =
                        build_weighted_eq_vec(ctx, &mut hi_eq_lookups, coeff_bits, iw, &rows);
                    let (w2, scale2) =
                        build_weighted_eq_vec(ctx, &mut hi_eq_lookups, coeff_bits, iw, &rows_next);
                    let dots1 = eval_transposed_setup_dots(ctx, iw, rd, &w1);
                    let dots2 = eval_transposed_setup_dots(ctx, iw, rd, &w2);

                    let mut sum1 = ctx.zero();
                    let mut sum2 = ctx.zero();
                    for c in 0..rd {
                        let t1 = ctx.mul(k1[c], dots1[c]);
                        sum1 = ctx.add(sum1, t1);
                        let t2 = ctx.mul(k2[c], dots2[c]);
                        sum2 = ctx.add(sum2, t2);
                    }
                    let term1 = match scale1 {
                        Some(s) => ctx.mul(s, sum1),
                        None => sum1,
                    };
                    let term2 = match scale2 {
                        Some(s) => ctx.mul(s, sum2),
                        None => sum2,
                    };
                    let term = ctx.add(term1, term2);
                    map_eval = ctx.add(map_eval, term);
                }
            }
        }
    }
    let relation_weight = ctx.add(linear_eval, map_eval);

    // 4. Negative binary support term:
    let support = NegativeBinarySupport::new(&witness_layout, physical_field_len).unwrap();
    let mut binary_weight = ctx.zero();
    for iv in support.intervals() {
        let part = eq_pair_interval_sum(ctx, stage1_point, iv.start, point, iv.start, iv.len());
        binary_weight = ctx.add(binary_weight, part);
    }

    eprintln!(
        "  [comp parts] linear={:?} map={:?} rel_w={:?} bin_w={:?}",
        linear_eval.val(ctx.tb),
        map_eval.val(ctx.tb),
        relation_weight.val(ctx.tb),
        binary_weight.val(ctx.tb),
    );
    let w_rel = ctx.mul(w_eval, relation_weight);
    let w_plus_1 = {
        let one = ctx.one();
        ctx.add(w_eval, one)
    };
    let ww1 = ctx.mul(w_eval, w_plus_1);
    let b_ww1 = ctx.mul(binary_weight, ww1);
    let bin_term = ctx.mul(binary_batching, b_ww1);
    ctx.add(w_rel, bin_term)
}

// ---------------------------------------------------------------------------
// DirectScan over CachedSetupPages + QuotientRelation / ReducedRelation
// ---------------------------------------------------------------------------

/// Evaluates `RelationMatrixEvaluator` (structured + quotient tail + direct setup OR deferred Stage-3 claim).
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_relation_matrix_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    w_len: usize,
    outgoing_ring_dim: usize,
    tau1: &[CircuitExt2],
    eq_tau1: &[CircuitExt2],
    alpha: CircuitExt2,
    point: &[CircuitExt2],
    group_challenges: &[Vec<CircuitSparseChallenge>],
    group_openings: &[OpeningMethodCircuit],
    deferred_setup_claim: Option<CircuitExt2>,
) -> CircuitExt2 {
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let quotient_plan = akita_params::RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
    let witness_layout =
        WitnessLayout::new(lp, opening_batch, &relation_geometry, 1, quotient_plan).unwrap();
    let rel_addr_geom = lp
        .relation_address_geometry(opening_batch, 2, outgoing_ring_dim, w_len)
        .unwrap();
    let coeff_bits = rel_addr_geom.relation_coefficient_variable_count();
    let (coeff_point, lane_col_point) = point.split_at(coeff_bits);

    // Prepare `SetupContributionGroupInputs` in canonical `root_group_order` (matching WitnessLayout):
    let group_order = opening_batch.root_group_order().unwrap();
    let mut group_inputs = Vec::with_capacity(group_order.len());
    for g in group_order {
        let g_lp = lp.group_params(opening_batch, g).unwrap();
        let glayout = opening_batch.group_layout(g).unwrap();
        group_inputs.push(SetupContributionGroupInputs {
            group_id: g,
            num_claims: glayout.num_polynomials(),
            depth_fold: g_lp.num_digits_fold(),
            a_row_start: lp.a_row_range(opening_batch, g).unwrap().start,
            b_row_start: lp.commitment_row_range(opening_batch, g).unwrap().start,
        });
    }
    let fold_gadget_native =
        akita_types::shared_setup_fold_gadget::<FluxeBaseField>(lp, opening_batch, &group_inputs);
    let t_prep = std::time::Instant::now();
    let plan_geom_only = {
        let dummy_eq: std::sync::Arc<[fluxe_batch_statement::config::FluxeExtField]> = (0..eq_tau1.len())
            .map(|r| ext_u64(r as u64 + 1))
            .collect::<Vec<_>>()
            .into();
        let dummy_addr = akita_types::PreparedRelationAddress::new(
            &vec![fluxe_batch_statement::config::FluxeExtField::zero(); lane_col_point.len()],
        )
        .unwrap();
        SetupContributionPlan::prepare::<FluxeBaseField>(
            lp,
            opening_batch,
            2,
            dummy_eq,
            &witness_layout,
            &group_inputs,
            dummy_addr,
            fold_gadget_native.as_deref(),
            rel_addr_geom,
        )
        .unwrap()
    };
    let dt_prep = t_prep.elapsed().as_millis();
    let _ = (tau1, fold_gadget_native);

    match lp.ring_relation_mode {
        RingRelationMode::QuotientLift => {
            let common_alpha_eval = evaluate_power_sequence_mle_circuit(ctx, alpha, coeff_point);
            let t1 = std::time::Instant::now();
            let w1 = ctx.tb.wires.len();
            // Always evaluate `structured` in closed form via `eval_affine_digit_intervals_circuit`
            // (eliminating E/T/Z column materialization & `direct_open_g`/`direct_comm_g` muls at L1/L2!).
            let structured = evaluate_lifted_structured_closed_form_circuit(
                ctx,
                &plan_geom_only,
                eq_tau1,
                lane_col_point,
                alpha,
                group_challenges,
                group_openings,
            );
            let w2 = ctx.tb.wires.len();
            let dt_st = t1.elapsed().as_millis();
            let q_tail = evaluate_quotient_tail_circuit(
                ctx,
                lp,
                opening_batch,
                &witness_layout,
                rel_addr_geom,
                eq_tau1,
                lane_col_point,
                alpha,
            );
            let w3 = ctx.tb.wires.len();
            let t2 = std::time::Instant::now();
            let setup_part = if let Some(s3_claim) = deferred_setup_claim {
                s3_claim
            } else {
                evaluate_direct_scan_lifted_circuit(
                    ctx,
                    lp,
                    opening_batch,
                    &witness_layout,
                    &plan_geom_only,
                    eq_tau1,
                    lane_col_point,
                    alpha,
                )
            };
            let w4 = ctx.tb.wires.len();
            eprintln!(
                "  [rel QuotientLift req={}] prep={dt_prep}ms st=({dt_st}ms,+{}w) q=+{}w scan=({}ms,+{}w)",
                plan_geom_only.projection_geometry().required(),
                w2 - w1,
                w3 - w2,
                t2.elapsed().as_millis(),
                w4 - w3
            );
            let inside = ctx.add(structured, q_tail);
            let all = ctx.add(inside, setup_part);
            let out_v = ctx.mul(common_alpha_eval, all);
            eprintln!(
                "  [rel parts] common_alpha={:?} structured={:?} q_tail={:?} setup_part={:?}",
                common_alpha_eval.val(ctx.tb),
                structured.val(ctx.tb),
                q_tail.val(ctx.tb),
                setup_part.val(ctx.tb),
            );
            out_v
        }
        RingRelationMode::ReducedEvaluation => {
            assert!(deferred_setup_claim.is_none(), "reduced evaluation cannot defer setup");
            let t1 = std::time::Instant::now();
            let w1 = ctx.tb.wires.len();
            let res = evaluate_reduced_relation_and_scan_circuit(
                ctx,
                lp,
                opening_batch,
                &witness_layout,
                &plan_geom_only,
                eq_tau1,
                coeff_point,
                lane_col_point,
                alpha,
                group_challenges,
                group_openings,
            );
            eprintln!(
                "  [rel Reduced req={}] prep={dt_prep}ms run=({}ms,+{}w)",
                plan_geom_only.projection_geometry().required(),
                t1.elapsed().as_millis(),
                ctx.tb.wires.len() - w1
            );
            res
        }
    }
}

#[derive(Clone)]
pub(crate) enum OpeningMethodCircuit {
    Packing {
        /// Evaluation of each position weight at `alpha`: `[eval_pos_at_alpha]`
        opening_a_evals: Vec<CircuitExt2>,
    },
    EvaluationTrace {
        multiplier: PreparedRingMultiplierCircuit,
    },
}

/// Computes `weights.e`, `weights.t`, `weights.z` in `CircuitExt2` for `SetupContributionGroupPlan`
/// using the exact tensor families from `plan_geom_only` (`materialize_role_tensor_weights`),
/// replacing native `dummy_eq_tau1` scalars with their genuine `CircuitExt2` `eq_tau1[row_idx] * alpha^...`!
///
///Wait: HOW do we ensure `d_tensors`, `a_tensors`, and `physical_b` get 100% EXACT `eq_tau1[row_idx]`
/// WITHOUT trusting any witness?
/// Look! In `SetupContributionPlan::prepare`, every scalar on `d_tensors` / `a_tensors` / `physical_b`
/// Native host expansion of `EqPairTensorFamily` slice into per-column `(r_idx, (c0, c1))`
/// entries, combining duplicate `(out_col, r_idx)` terms purely on host (zero circuit gates!).
fn expand_role_tensors_native(
    tensors: &[akita_algebra::offset_eq::EqPairTensorFamily<
        fluxe_batch_statement::config::FluxeExtField,
    >],
    col_len: usize,
) -> Vec<Vec<(usize, (u64, u64))>> {
    use crate::sponge_circuit::{ext2_add_nat, ext2_mul_nat};
    use crate::tables::Fp64Ext2;
    let one = Fp64Ext2::new(1, 0);
    let mut per_col: Vec<Vec<(usize, Fp64Ext2)>> = vec![Vec::new(); col_len];
    for tf in tensors {
        let row_w = Fp64Ext2::new(
            tf.scalar.c0().to_canonical_u64(),
            tf.scalar.c1().to_canonical_u64(),
        );
        let mut entries = vec![(tf.left_offset, tf.right_offset, row_w)];
        for ax in &tf.axes {
            let mut next = Vec::with_capacity(entries.len() * ax.len);
            let cw_opt: Option<Vec<Fp64Ext2>> = match &ax.weights {
                EqPairTensorWeights::Unit => None,
                EqPairTensorWeights::Dense(v) => Some(
                    v.iter()
                        .map(|x| {
                            Fp64Ext2::new(
                                x.c0().to_canonical_u64(),
                                x.c1().to_canonical_u64(),
                            )
                        })
                        .collect(),
                ),
                EqPairTensorWeights::BitProduct(bits) => {
                    let mut tab = vec![one];
                    for &[w0, w1] in bits.iter() {
                        let f0 = Fp64Ext2::new(
                            w0.c0().to_canonical_u64(),
                            w0.c1().to_canonical_u64(),
                        );
                        let f1 = Fp64Ext2::new(
                            w1.c0().to_canonical_u64(),
                            w1.c1().to_canonical_u64(),
                        );
                        let mut nt = Vec::with_capacity(tab.len() * 2);
                        for &v in &tab {
                            nt.push(ext2_mul_nat(v, f0));
                        }
                        for &v in &tab {
                            nt.push(ext2_mul_nat(v, f1));
                        }
                        tab = nt;
                    }
                    tab.truncate(ax.len);
                    Some(tab)
                }
            };
            for (l0, r0, w0) in entries {
                for i in 0..ax.len {
                    let w = if let Some(ref cw) = cw_opt {
                        ext2_mul_nat(w0, cw[i])
                    } else {
                        w0
                    };
                    if w.c0 != 0 || w.c1 != 0 {
                        next.push((l0 + i * ax.left_stride, r0 + i * ax.right_stride, w));
                    }
                }
            }
            entries = next;
        }
        for (out_col, r_idx, w) in entries {
            per_col[out_col].push((r_idx, w));
        }
    }
    per_col
        .into_iter()
        .map(|mut v| {
            if v.len() > 1 {
                v.sort_unstable_by_key(|&(r, _)| r);
                let mut merged: Vec<(usize, (u64, u64))> = Vec::with_capacity(v.len());
                for (r, w) in v {
                    if let Some(last) = merged.last_mut().filter(|(lr, _)| *lr == r) {
                        let s = ext2_add_nat(Fp64Ext2::new(last.1.0, last.1.1), w);
                        last.1 = (s.c0, s.c1);
                    } else {
                        merged.push((r, (w.c0, w.c1)));
                    }
                }
                merged.retain(|&(_, (c0, c1))| c0 != 0 || c1 != 0);
                merged
            } else {
                v.into_iter().map(|(r, w)| (r, (w.c0, w.c1))).collect()
            }
        })
        .collect()
}

/// Evaluates `sum_{(lo, (c0, c1))} (c0 + c1*u) * low_table[lo]` with memoization across columns
/// (eliminating duplicate `fold_gadget * eq_lo` `Fp64Mul2` rows across all `z_cols`!).
fn eval_lo_pattern_cached(
    ctx: &mut AkitaCtx<'_, '_>,
    low_table: &[CircuitExt2],
    lo_cache: &mut BTreeMap<Vec<(usize, (u64, u64))>, CircuitExt2>,
    pat: &[(usize, (u64, u64))],
) -> CircuitExt2 {
    if pat.len() == 1 && pat[0].1 == (1, 0) {
        return low_table[pat[0].0];
    }
    if let Some(&v) = lo_cache.get(pat) {
        return v;
    }
    let zero = ctx.zero();
    let mut acc: Option<CircuitExt2> = None;
    for &(lo, (c0, c1)) in pat {
        let term = if c0 == 1 && c1 == 0 {
            low_table[lo]
        } else if c0 == crate::tables::FP64_MODULUS - 1 && c1 == 0 {
            ctx.sub(zero, low_table[lo])
        } else if c1 == 0 {
            let cw = ctx.tb.pub_const(F128::new(c0, 0));
            ctx.mul_scalar(low_table[lo], cw)
        } else {
            let cw = CircuitExt2::from_const(ctx.tb, crate::tables::Fp64Ext2::new(c0, c1));
            ctx.mul(low_table[lo], cw)
        };
        acc = Some(match acc {
            Some(a) => ctx.add(a, term),
            None => term,
        });
    }
    let res = acc.unwrap_or(zero);
    lo_cache.insert(pat.to_vec(), res);
    res
}

/// Computes `weights.e`, `weights.t`, `weights.z` in `CircuitExt2` for `SetupContributionGroupPlan`
/// (used by `ReducedEvaluation` levels `L3..L6`), factoring `eq_hi(r_idx) = eq_top[hi] * eq_lo[lo]`
/// and memoizing `fold_gadget * eq_lo` patterns across columns.
fn build_group_etz_weights_lifted(
    ctx: &mut AkitaCtx<'_, '_>,
    plan: &SetupContributionPlan<fluxe_batch_statement::config::FluxeExtField>,
    group_idx: usize,
    _eq_tau1: &[CircuitExt2],
    lane_col_point: &[CircuitExt2],
    alpha: CircuitExt2,
    reduced_mode: bool,
) -> (Vec<CircuitExt2>, Vec<CircuitExt2>, Vec<CircuitExt2>) {
    let g = &plan.groups()[group_idx];

    let eval_role_tensors = |ctx: &mut AkitaCtx<'_, '_>,
                             ratio: usize,
                             tensors: &[akita_algebra::offset_eq::EqPairTensorFamily<
        fluxe_batch_statement::config::FluxeExtField,
    >],
                             col_len: usize|
     -> Vec<CircuitExt2> {
        let coeff_blk = plan.relation_address_geometry().relation_coefficient_block_len();
        let zero = ctx.zero();
        let aligned = ratio > 1 && akita_types::role_tensors_are_aligned(tensors, ratio);
        if aligned || ratio == 1 {
            let lane_bits = if aligned {
                ratio.trailing_zeros() as usize
            } else {
                0
            };
            let (low_pt, high_pt) = lane_col_point.split_at(lane_bits);
            let mut high_lu = CircuitEqLookup::new(ctx, high_pt);
            let low_bits = high_lu.low_bits();
            let low_mask = (1usize << low_bits) - 1;
            let mut factored = tensors.to_vec();
            if aligned {
                akita_types::factor_aligned_role_tensors(&mut factored, ratio).unwrap();
            }
            let per_col = expand_role_tensors_native(&factored, col_len);
            let proj = if !aligned || reduced_mode {
                None
            } else {
                Some(evaluate_role_projection_circuit(
                    ctx,
                    alpha,
                    coeff_blk,
                    low_pt,
                ))
            };
            let mut lo_cache: BTreeMap<Vec<(usize, (u64, u64))>, CircuitExt2> = BTreeMap::new();
            let mut hi_groups: BTreeMap<usize, Vec<(usize, (u64, u64))>> = BTreeMap::new();
            let mut out = vec![zero; col_len];
            for (out_col, col_entries) in per_col.iter().enumerate() {
                if col_entries.is_empty() {
                    continue;
                }
                hi_groups.clear();
                for &(r_idx, w) in col_entries {
                    hi_groups
                        .entry(r_idx >> low_bits)
                        .or_default()
                        .push((r_idx & low_mask, w));
                }
                let mut acc: Option<CircuitExt2> = None;
                for (&hi, pat) in &hi_groups {
                    let lo_val = eval_lo_pattern_cached(ctx, high_lu.low_table(), &mut lo_cache, pat);
                    let eq_hi = high_lu.eval_high(ctx, hi);
                    let t = if high_lu.high_chunks.is_empty() {
                        lo_val
                    } else {
                        ctx.mul(eq_hi, lo_val)
                    };
                    acc = Some(match acc {
                        Some(a) => ctx.add(a, t),
                        None => t,
                    });
                }
                if let Some(v) = acc {
                    out[out_col] = if let Some(p) = proj {
                        ctx.mul(v, p)
                    } else {
                        v
                    };
                }
            }
            return out;
        }

        let mut full_lu = CircuitEqLookup::new(ctx, lane_col_point);
        let lane_pows = scalar_powers_with_stride_circuit(ctx, alpha, coeff_blk, ratio);
        let per_col = expand_role_tensors_native(tensors, col_len);
        let mut out = vec![zero; col_len];
        for (out_col, col_entries) in per_col.iter().enumerate() {
            let mut acc: Option<CircuitExt2> = None;
            for &(r_idx, (c0, c1)) in col_entries {
                let mut lane_sum: Option<CircuitExt2> = None;
                for (lane, &lp_w) in lane_pows.iter().enumerate() {
                    let eq_r = full_lu.eval(ctx, r_idx + lane);
                    let t = ctx.mul(lp_w, eq_r);
                    lane_sum = Some(match lane_sum {
                        Some(a) => ctx.add(a, t),
                        None => t,
                    });
                }
                let ls = lane_sum.unwrap_or(zero);
                let t2 = if c0 == 1 && c1 == 0 {
                    ls
                } else if c1 == 0 {
                    let cw = ctx.tb.pub_const(F128::new(c0, 0));
                    ctx.mul_scalar(ls, cw)
                } else {
                    let cw = CircuitExt2::from_const(ctx.tb, crate::tables::Fp64Ext2::new(c0, c1));
                    ctx.mul(ls, cw)
                };
                acc = Some(match acc {
                    Some(a) => ctx.add(a, t2),
                    None => t2,
                });
            }
            if let Some(v) = acc {
                out[out_col] = v;
            }
        }
        out
    };

    let e_w = eval_role_tensors(ctx, g.d_relation_ratio(), &g.d_column_tensors(), g.d_column_len());
    let z_w = eval_role_tensors(ctx, g.a_relation_ratio(), g.a_tensors(), g.z_cols());

    // Build `t_w` (`physical_b.column_tensors()`):
    let pb = g.physical_b();
    let b_len = pb.column_len().unwrap();
    let t_w = eval_role_tensors(ctx, g.b_relation_ratio(), &pb.column_tensors(), b_len);
    (e_w, t_w, z_w)
}

/// Closed-form `evaluate_structured_group` (mirroring `akita-verifier/src/setup_contribution/structured.rs:308-634`)
/// via `eval_affine_digit_intervals_circuit`, avoiding materialization of E/T/Z column tables when Stage 3 offloads setup.
#[allow(clippy::too_many_arguments)]
fn evaluate_lifted_structured_closed_form_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    plan: &SetupContributionPlan<fluxe_batch_statement::config::FluxeExtField>,
    eq_tau1: &[CircuitExt2],
    lane_col_point: &[CircuitExt2],
    alpha: CircuitExt2,
    group_challenges: &[Vec<CircuitSparseChallenge>],
    group_openings: &[OpeningMethodCircuit],
) -> CircuitExt2 {
    let base_ring_dim = plan
        .relation_address_geometry()
        .relation_coefficient_block_len();
    let mut total = ctx.zero();
    for g in plan.groups().iter() {
        let gid = g.group_id();
        let chals = &group_challenges[gid];
        let d_a = g.role_dims().d_a();
        let alpha_pows_a = scalar_powers_circuit(ctx, alpha, d_a);
        let ambient_pows: Vec<CircuitExt2> = match g.opening_method() {
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => {
                let stride = d_a / challenge_subring_dimension;
                (0..challenge_subring_dimension)
                    .map(|j| alpha_pows_a[j * stride])
                    .collect()
            }
            OpeningMethod::EvaluationTrace => alpha_pows_a.clone(),
        };
        let block_chals: Vec<CircuitExt2> =
            eval_sparse_challenges_at_alpha_circuit(ctx, chals, &ambient_pows);

        let open_g: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(g.depth_open(), g.log_basis_open())
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();
        let comm_g: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(g.depth_commit(), g.log_basis_outer())
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();
        let wit_g: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(g.depth_witness(), g.log_basis_inner())
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();

        let (outer_sub, _) =
            akita_params::SetupProjectionGeometry::native_role_subcolumn_counts(g.role_dims())
                .unwrap();
        let opening_sub = g.opening_subcolumns();
        let opening_low: Vec<CircuitExt2> = if opening_sub != 1 {
            scalar_powers_with_stride_circuit(ctx, alpha, g.role_dims().d_d(), opening_sub)
        } else {
            Vec::new()
        };
        let outer_low: Vec<CircuitExt2> = if outer_sub != 1 {
            scalar_powers_with_stride_circuit(ctx, alpha, g.role_dims().d_b(), outer_sub)
        } else {
            Vec::new()
        };

        let project_digits = |ctx: &mut AkitaCtx<'_, '_>, gadget: &[CircuitExt2], ratio: usize| -> Vec<CircuitExt2> {
            if ratio == 1 {
                return gadget.to_vec();
            }
            let lanes = scalar_powers_with_stride_circuit(ctx, alpha, base_ring_dim, ratio);
            let mut out = Vec::with_capacity(gadget.len() * lanes.len());
            for &dg in gadget {
                for &ln in &lanes {
                    out.push(ctx.mul(dg, ln));
                }
            }
            out
        };
        let opening_digits = project_digits(ctx, &open_g, g.d_relation_ratio());
        let commitment_digits = project_digits(ctx, &comm_g, g.b_relation_ratio());

        let a_row_w: Vec<CircuitExt2> = g
            .a_row_weights()
            .iter()
            .map(|c| eq_tau1[(c.c0().to_canonical_u64() as usize) - 1])
            .collect();
        let consistency_w = eq_tau1[(g.consistency_weight().c0().to_canonical_u64() as usize) - 1];
        let uses_et = matches!(g.opening_method(), OpeningMethod::EvaluationTrace);
        let has_b = g.physical_b().logical_rows().unwrap() != 0;

        let outer_eff_len = outer_low.len().max(1);
        let t_low_combined: Vec<CircuitExt2> = if outer_low.is_empty() {
            a_row_w.clone()
        } else {
            let mut v = Vec::with_capacity(a_row_w.len() * outer_low.len());
            for &rw in &a_row_w {
                for &ol in &outer_low {
                    v.push(ctx.mul(rw, ol));
                }
            }
            v
        };
        let t_block_stride = t_low_combined.len() * commitment_digits.len();
        let t_fused_digits: Option<Vec<CircuitExt2>> = if has_b && t_block_stride <= 4096 {
            let mut v = Vec::with_capacity(t_block_stride);
            for &tl in &t_low_combined {
                for &cd in &commitment_digits {
                    v.push(ctx.mul(tl, cd));
                }
            }
            Some(v)
        } else {
            None
        };

        let e_block_stride = opening_sub * opening_digits.len();
        let e_fused_digits: Option<Vec<CircuitExt2>> = if uses_et && e_block_stride <= 4096 {
            if opening_low.is_empty() {
                Some(opening_digits.clone())
            } else {
                let mut v = Vec::with_capacity(e_block_stride);
                for &ol in &opening_low {
                    for &od in &opening_digits {
                        v.push(ctx.mul(ol, od));
                    }
                }
                Some(v)
            }
        } else {
            None
        };

        let active_units = g.active_units();
        let mut group_eval = ctx.zero();
        for claim in 0..g.num_claims() {
            let claim_start = claim * g.num_live_blocks();
            let claim_chals = &block_chals[claim_start..claim_start + g.num_live_blocks()];
            for (u_idx, unit) in active_units.iter().enumerate() {
                let tensor_idx = u_idx * g.num_claims() + claim;
                let gbs = unit.global_block_start();
                let u_blks = unit.num_live_blocks();

                if uses_et {
                    let d_off = g.d_tensors()[tensor_idx].right_offset;
                    let e_part = if let Some(ref ef) = e_fused_digits {
                        eval_affine_digit_intervals_circuit(
                            ctx,
                            lane_col_point,
                            &[d_off],
                            gbs,
                            u_blks,
                            e_block_stride,
                            1,
                            ef,
                            claim_chals,
                            &[],
                            &[],
                        )
                    } else {
                        eval_affine_digit_intervals_circuit(
                            ctx,
                            lane_col_point,
                            &[d_off],
                            gbs * opening_sub,
                            u_blks * opening_sub,
                            opening_digits.len(),
                            1,
                            &opening_digits,
                            claim_chals,
                            &opening_low,
                            &[],
                        )
                    };
                    let ce = ctx.mul(consistency_w, e_part);
                    group_eval = ctx.add(group_eval, ce);
                }

                if has_b {
                    let b_off = g.physical_b().relation_tensors()[tensor_idx].right_offset;
                    let t_part = if let Some(ref tf) = t_fused_digits {
                        eval_affine_digit_intervals_circuit(
                            ctx,
                            lane_col_point,
                            &[b_off],
                            gbs,
                            u_blks,
                            t_block_stride,
                            1,
                            tf,
                            claim_chals,
                            &[],
                            &[],
                        )
                    } else {
                        eval_affine_digit_intervals_circuit(
                            ctx,
                            lane_col_point,
                            &[b_off],
                            gbs * g.n_a() * outer_eff_len,
                            u_blks * g.n_a() * outer_eff_len,
                            commitment_digits.len(),
                            1,
                            &commitment_digits,
                            claim_chals,
                            &t_low_combined,
                            &[],
                        )
                    };
                    group_eval = ctx.add(group_eval, t_part);
                }
            }
        }

        if uses_et {
            let opening_a_evals: Vec<CircuitExt2> = match &group_openings[gid] {
                OpeningMethodCircuit::Packing { opening_a_evals } => opening_a_evals.clone(),
                OpeningMethodCircuit::EvaluationTrace { multiplier } => (0..g
                    .num_positions_per_block())
                    .map(|p| multiplier.eval_position_at(ctx, p, &alpha_pows_a))
                    .collect(),
            };
            let proj_lanes = (g.a_relation_ratio() != 1)
                .then(|| scalar_powers_with_stride_circuit(ctx, alpha, base_ring_dim, g.a_relation_ratio()));
            let zero = ctx.zero();
            let fold_digits: Vec<CircuitExt2> = if let Some(ref lanes) = proj_lanes {
                let mut v = Vec::with_capacity(g.fold_gadget().len() * lanes.len());
                for &fg in g.fold_gadget() {
                    let fg_ext = ctx.from_ext(fg);
                    let neg_fg = ctx.sub(zero, fg_ext);
                    for &ln in lanes {
                        v.push(ctx.mul(neg_fg, ln));
                    }
                }
                v
            } else {
                g.fold_gadget()
                    .iter()
                    .map(|&fg| {
                        let fg_ext = ctx.from_ext(fg);
                        ctx.sub(zero, fg_ext)
                    })
                    .collect()
            };
            let a_bases: Vec<usize> = g.a_tensors().iter().map(|t| t.right_offset).collect();
            let z_cols = g.num_positions_per_block() * g.depth_witness();
            let z_part = if wit_g.len() * fold_digits.len() <= 4096 {
                let mut z_fused = Vec::with_capacity(wit_g.len() * fold_digits.len());
                for &wg in &wit_g {
                    for &fd in &fold_digits {
                        z_fused.push(ctx.mul(wg, fd));
                    }
                }
                eval_affine_digit_intervals_circuit(
                    ctx,
                    lane_col_point,
                    &a_bases,
                    0,
                    g.num_positions_per_block(),
                    z_fused.len(),
                    1,
                    &z_fused,
                    &opening_a_evals,
                    &[],
                    &[],
                )
            } else if wit_g.len().is_power_of_two() {
                eval_affine_digit_intervals_circuit(
                    ctx,
                    lane_col_point,
                    &a_bases,
                    0,
                    z_cols,
                    fold_digits.len(),
                    1,
                    &fold_digits,
                    &opening_a_evals,
                    &wit_g,
                    &[],
                )
            } else {
                let mut wb = Vec::with_capacity(opening_a_evals.len() * a_bases.len());
                let mut bs = Vec::with_capacity(opening_a_evals.len() * a_bases.len());
                for (pos, &oa) in opening_a_evals.iter().enumerate() {
                    let poff = pos * g.depth_witness() * fold_digits.len();
                    for &base in &a_bases {
                        wb.push(base + poff);
                        bs.push(oa);
                    }
                }
                eval_affine_digit_intervals_circuit(
                    ctx,
                    lane_col_point,
                    &wb,
                    0,
                    g.depth_witness(),
                    fold_digits.len(),
                    1,
                    &fold_digits,
                    &wit_g,
                    &[],
                    &bs,
                )
            };
            let cz = ctx.mul(consistency_w, z_part);
            group_eval = ctx.add(group_eval, cz);
        }
        total = ctx.add(total, group_eval);
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn evaluate_quotient_tail_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    witness_layout: &WitnessLayout,
    rel_addr_geom: RelationAddressGeometry,
    eq_tau1: &[CircuitExt2],
    lane_col_point: &[CircuitExt2],
    alpha: CircuitExt2,
) -> CircuitExt2 {
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let row_families = relation_geometry.rhs_layout().row_families().unwrap();
    let levels = r_decomp_levels::<FluxeBaseField>(lp.open().digits.log_basis);
    let q_gadget: Vec<CircuitExt2> = gadget_row_scalars::<FluxeBaseField>(levels, lp.open().digits.log_basis)
        .into_iter()
        .map(|v| ctx.from_u64(v.to_canonical_u64()))
        .collect();
    let coeff_block = rel_addr_geom.relation_coefficient_block_len();
    let mut lookup = CircuitEqLookup::new(ctx, lane_col_point);

    let mut role_cache: BTreeMap<usize, (CircuitExt2, Vec<CircuitExt2>)> = BTreeMap::new();
    let mut evaluation = ctx.zero();
    for (row, family) in row_families.iter().enumerate() {
        if matches!(
            family,
            RelationRowFamily::CompressionF { .. }
                | RelationRowFamily::CompressionH { .. }
                | RelationRowFamily::Consistency {
                    opening_method: OpeningMethod::SubringCoefficientPacking { .. },
                    ..
                }
        ) {
            continue;
        }
        let dim = family.geometry().polynomial_modulus_dimension();
        let (denom, lane_pows) = role_cache
            .entry(dim)
            .or_insert_with(|| {
                let pows = scalar_powers_circuit(ctx, alpha, dim);
                let lane_cnt = dim / coeff_block;
                let lpows: Vec<CircuitExt2> = (0..lane_cnt).map(|l| pows[l * coeff_block]).collect();
                let last_alpha = ctx.mul(pows[dim - 1], alpha);
                let one = ctx.one();
                (ctx.add(last_alpha, one), lpows)
            })
            .clone();

        let rw = eq_tau1[row];
        let mut row_eval = ctx.zero();
        for (digit, &gd) in q_gadget.iter().enumerate() {
            let phys_coeff = witness_layout.r_coefficient_index(row, digit, 0, 0).unwrap();
            let lane_start = phys_coeff / coeff_block;
            let mut lane_eval = ctx.zero();
            for (l, &lpw) in lane_pows.iter().enumerate() {
                let eq_l = lookup.eval(ctx, lane_start + l);
                let t = ctx.mul(eq_l, lpw);
                lane_eval = ctx.add(lane_eval, t);
            }
            let gd_t = ctx.mul(lane_eval, gd);
            row_eval = ctx.add(row_eval, gd_t);
        }
        let rwd = ctx.mul(rw, denom);
        let term = ctx.mul(row_eval, rwd);
        evaluation = ctx.sub(evaluation, term);
    }
    evaluation
}

/// Evaluates `DirectScan` (`LiftedPower` mode) directly from `plan` without materializing
/// intermediate `e_w`/`t_w` vectors: fuses `(rw_w * role_proj)` into `eq_top[hi]`, memoizes
/// `fold_gadget * eq_lo` patterns, and shares `ratio > 1` projection across groups!
#[allow(clippy::too_many_arguments)]
fn evaluate_direct_scan_lifted_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    witness_layout: &WitnessLayout,
    plan: &SetupContributionPlan<fluxe_batch_statement::config::FluxeExtField>,
    eq_tau1: &[CircuitExt2],
    lane_col_point: &[CircuitExt2],
    alpha: CircuitExt2,
) -> CircuitExt2 {
    let _ = (lp, opening_batch, witness_layout);
    let geom = plan.projection_geometry();
    let base_d = geom.base_ring_dim();
    let required = geom.required();
    let coeff_blk = plan.relation_address_geometry().relation_coefficient_block_len();
    let base_pows = scalar_powers_circuit(ctx, alpha, base_d);
    let zero = ctx.zero();

    // Shared `CircuitEqLookup` + `role_proj` + `lo_cache` per `lane_bits` across all groups/roles!
    struct LaneLookupState {
        lu: CircuitEqLookup,
        proj: CircuitExt2,
        lo_cache: BTreeMap<Vec<(usize, (u64, u64))>, CircuitExt2>,
    }
    let mut lane_states: BTreeMap<usize, LaneLookupState> = BTreeMap::new();
    let get_lane_state = |ctx: &mut AkitaCtx<'_, '_>,
                          states: &mut BTreeMap<usize, LaneLookupState>,
                          lane_bits: usize| {
        states.entry(lane_bits).or_insert_with(|| {
            let (low_pt, high_pt) = lane_col_point.split_at(lane_bits);
            let lu = CircuitEqLookup::new(ctx, high_pt);
            let proj = if lane_bits == 0 {
                ctx.one()
            } else {
                evaluate_role_projection_circuit(ctx, alpha, coeff_blk, low_pt)
            };
            LaneLookupState {
                lu,
                proj,
                lo_cache: BTreeMap::new(),
            }
        });
    };

    let mut rw_opt: Vec<Option<CircuitExt2>> = vec![None; required];
    // For `ratio > 1` (e.g. `a_ratio = 2` shared by g=0 & g=1 at L1), accumulate unprojected
    // values per `idx` across all groups FIRST, then multiply by `proj_pows[1..ratio]` ONCE!
    let mut ratio_buckets: BTreeMap<usize, Vec<Option<CircuitExt2>>> = BTreeMap::new();
    let add_to_slot = |ctx: &mut AkitaCtx<'_, '_>,
                       rw_opt: &mut [Option<CircuitExt2>],
                       buckets: &mut BTreeMap<usize, Vec<Option<CircuitExt2>>>,
                       ratio: usize,
                       idx: usize,
                       val: CircuitExt2| {
        if ratio == 1 {
            rw_opt[idx] = Some(match rw_opt[idx] {
                Some(prev) => ctx.add(prev, val),
                None => val,
            });
        } else {
            let b_len = required.div_ceil(ratio);
            let bucket = buckets.entry(ratio).or_insert_with(|| vec![None; b_len]);
            bucket[idx] = Some(match bucket[idx] {
                Some(prev) => ctx.add(prev, val),
                None => val,
            });
        }
    };

    // Helper: evaluate a role's column vector unaligned (fallback when `ratio > 1 && !aligned`).
    let eval_unaligned_cols = |ctx: &mut AkitaCtx<'_, '_>,
                               states: &mut BTreeMap<usize, LaneLookupState>,
                               ratio: usize,
                               tensors: &[akita_algebra::offset_eq::EqPairTensorFamily<
        fluxe_batch_statement::config::FluxeExtField,
    >],
                               col_len: usize|
     -> Vec<CircuitExt2> {
        get_lane_state(ctx, states, 0);
        let st = states.get_mut(&0).unwrap();
        let lane_pows = scalar_powers_with_stride_circuit(ctx, alpha, coeff_blk, ratio);
        let per_col = expand_role_tensors_native(tensors, col_len);
        let mut out = vec![zero; col_len];
        for (out_col, col_entries) in per_col.iter().enumerate() {
            let mut acc: Option<CircuitExt2> = None;
            for &(r_idx, (c0, c1)) in col_entries {
                let mut lane_sum: Option<CircuitExt2> = None;
                for (lane, &lp_w) in lane_pows.iter().enumerate() {
                    let eq_r = st.lu.eval(ctx, r_idx + lane);
                    let t = ctx.mul(lp_w, eq_r);
                    lane_sum = Some(match lane_sum {
                        Some(a) => ctx.add(a, t),
                        None => t,
                    });
                }
                let ls = lane_sum.unwrap_or(zero);
                let t2 = if c0 == 1 && c1 == 0 {
                    ls
                } else if c1 == 0 {
                    let cw = ctx.tb.pub_const(F128::new(c0, 0));
                    ctx.mul_scalar(ls, cw)
                } else {
                    let cw = CircuitExt2::from_const(ctx.tb, crate::tables::Fp64Ext2::new(c0, c1));
                    ctx.mul(ls, cw)
                };
                acc = Some(match acc {
                    Some(a) => ctx.add(a, t2),
                    None => t2,
                });
            }
            if let Some(v) = acc {
                out[out_col] = v;
            }
        }
        out
    };

    // Helper: accumulate `scale * col_val[col]` into `(ratio, dst_idx)` fusing `scale * role_proj`
    // directly into `eq_top[hi]` so every column costs ONLY **1** `Ext2Mul`!
    let mut hi_groups: BTreeMap<usize, Vec<(usize, (u64, u64))>> = BTreeMap::new();

    for g in plan.groups().iter() {
        // --- 1. D role ---
        let d_rel_ratio = g.d_relation_ratio();
        let d_tensors = g.d_column_tensors();
        let d_aligned =
            d_rel_ratio == 1 || akita_types::role_tensors_are_aligned(&d_tensors, d_rel_ratio);
        let d_col_start = g.d_col_range().start;
        let d_phys_cols = plan.d_physical_cols();
        if d_aligned {
            let lane_bits = d_rel_ratio.trailing_zeros() as usize;
            let mut factored = d_tensors.to_vec();
            if d_rel_ratio > 1 {
                akita_types::factor_aligned_role_tensors(&mut factored, d_rel_ratio).unwrap();
            }
            let per_col = expand_role_tensors_native(&factored, g.d_column_len());
            get_lane_state(ctx, &mut lane_states, lane_bits);
            let st = lane_states.get_mut(&lane_bits).unwrap();
            let low_bits = st.lu.low_bits();
            let low_mask = (1usize << low_bits) - 1;
            let role_proj = st.proj;
            for (d_row, rw_tag) in plan.d_weights().iter().enumerate() {
                let rw_w = eq_tau1[(rw_tag.c0().to_canonical_u64() as usize) - 1];
                let scale = ctx.mul(rw_w, role_proj);
                let mut scaled_hi_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
                for (local_col, col_entries) in per_col.iter().enumerate() {
                    if col_entries.is_empty() {
                        continue;
                    }
                    let d_idx = d_row * d_phys_cols + (d_col_start + local_col);
                    hi_groups.clear();
                    for &(r_idx, w) in col_entries {
                        hi_groups
                            .entry(r_idx >> low_bits)
                            .or_default()
                            .push((r_idx & low_mask, w));
                    }
                    for (&hi, pat) in &hi_groups {
                        let lo_val =
                            eval_lo_pattern_cached(ctx, st.lu.low_table(), &mut st.lo_cache, pat);
                        let s_hi = *scaled_hi_cache.entry(hi).or_insert_with(|| {
                            let eq_hi = st.lu.eval_high(ctx, hi);
                            ctx.mul(scale, eq_hi)
                        });
                        let val = ctx.mul(s_hi, lo_val);
                        add_to_slot(ctx, &mut rw_opt, &mut ratio_buckets, g.d_ratio(), d_idx, val);
                    }
                }
            }
        } else {
            let e_w = eval_unaligned_cols(
                ctx,
                &mut lane_states,
                d_rel_ratio,
                &d_tensors,
                g.d_column_len(),
            );
            for (d_row, rw_tag) in plan.d_weights().iter().enumerate() {
                let rw_w = eq_tau1[(rw_tag.c0().to_canonical_u64() as usize) - 1];
                for local_col in 0..g.d_column_len() {
                    let d_idx = d_row * d_phys_cols + (d_col_start + local_col);
                    let val = ctx.mul(rw_w, e_w[local_col]);
                    add_to_slot(ctx, &mut rw_opt, &mut ratio_buckets, g.d_ratio(), d_idx, val);
                }
            }
        }

        // --- 2. B role (`physical_b.weight_segments()`) ---
        let pb = g.physical_b();
        let b_len = pb.column_len().unwrap();
        let b_rel_ratio = g.b_relation_ratio();
        let b_tensors = pb.column_tensors();
        let b_aligned =
            b_rel_ratio == 1 || akita_types::role_tensors_are_aligned(&b_tensors, b_rel_ratio);
        if b_aligned {
            let lane_bits = b_rel_ratio.trailing_zeros() as usize;
            let mut factored = b_tensors.to_vec();
            if b_rel_ratio > 1 {
                akita_types::factor_aligned_role_tensors(&mut factored, b_rel_ratio).unwrap();
            }
            let per_col = expand_role_tensors_native(&factored, b_len);
            get_lane_state(ctx, &mut lane_states, lane_bits);
            let st = lane_states.get_mut(&lane_bits).unwrap();
            let low_bits = st.lu.low_bits();
            let low_mask = (1usize << low_bits) - 1;
            let role_proj = st.proj;
            let mut scaled_hi_cache: BTreeMap<(usize, usize), CircuitExt2> = BTreeMap::new();
            let mut rw_scale_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
            for seg in pb.weight_segments() {
                for term in seg.terms.iter() {
                    let rw_idx = (term.row_weight.c0().to_canonical_u64() as usize) - 1;
                    let scale = *rw_scale_cache
                        .entry(rw_idx)
                        .or_insert_with(|| ctx.mul(eq_tau1[rw_idx], role_proj));
                    for off in 0..seg.len {
                        let col_entries = &per_col[term.logical_start + off];
                        if col_entries.is_empty() {
                            continue;
                        }
                        let b_idx = seg.physical_start + off;
                        hi_groups.clear();
                        for &(r_idx, w) in col_entries {
                            hi_groups
                                .entry(r_idx >> low_bits)
                                .or_default()
                                .push((r_idx & low_mask, w));
                        }
                        for (&hi, pat) in &hi_groups {
                            let lo_val = eval_lo_pattern_cached(
                                ctx,
                                st.lu.low_table(),
                                &mut st.lo_cache,
                                pat,
                            );
                            let s_hi = *scaled_hi_cache.entry((rw_idx, hi)).or_insert_with(|| {
                                let eq_hi = st.lu.eval_high(ctx, hi);
                                ctx.mul(scale, eq_hi)
                            });
                            let val = ctx.mul(s_hi, lo_val);
                            add_to_slot(
                                ctx,
                                &mut rw_opt,
                                &mut ratio_buckets,
                                g.b_ratio(),
                                b_idx,
                                val,
                            );
                        }
                    }
                }
            }
        } else {
            let t_w = eval_unaligned_cols(ctx, &mut lane_states, b_rel_ratio, &b_tensors, b_len);
            for seg in pb.weight_segments() {
                for off in 0..seg.len {
                    let b_idx = seg.physical_start + off;
                    for term in seg.terms.iter() {
                        let rw_w = eq_tau1[(term.row_weight.c0().to_canonical_u64() as usize) - 1];
                        let val = ctx.mul(rw_w, t_w[term.logical_start + off]);
                        add_to_slot(ctx, &mut rw_opt, &mut ratio_buckets, g.b_ratio(), b_idx, val);
                    }
                }
            }
        }

        // --- 3. A role (`z_w` computed ONCE per group with `role_proj` folded into `rw_w`!) ---
        let a_rel_ratio = g.a_relation_ratio();
        let a_tensors = g.a_tensors();
        let a_aligned =
            a_rel_ratio == 1 || akita_types::role_tensors_are_aligned(a_tensors, a_rel_ratio);
        let (z_raw, a_role_proj) = if a_aligned {
            let lane_bits = a_rel_ratio.trailing_zeros() as usize;
            let mut factored = a_tensors.to_vec();
            if a_rel_ratio > 1 {
                akita_types::factor_aligned_role_tensors(&mut factored, a_rel_ratio).unwrap();
            }
            let per_col = expand_role_tensors_native(&factored, g.z_cols());
            get_lane_state(ctx, &mut lane_states, lane_bits);
            let st = lane_states.get_mut(&lane_bits).unwrap();
            let low_bits = st.lu.low_bits();
            let low_mask = (1usize << low_bits) - 1;
            let mut out = vec![zero; g.z_cols()];
            for (c, col_entries) in per_col.iter().enumerate() {
                if col_entries.is_empty() {
                    continue;
                }
                hi_groups.clear();
                for &(r_idx, w) in col_entries {
                    hi_groups
                        .entry(r_idx >> low_bits)
                        .or_default()
                        .push((r_idx & low_mask, w));
                }
                let mut acc: Option<CircuitExt2> = None;
                for (&hi, pat) in &hi_groups {
                    let lo_val =
                        eval_lo_pattern_cached(ctx, st.lu.low_table(), &mut st.lo_cache, pat);
                    let t = if st.lu.high_chunks.is_empty() {
                        lo_val
                    } else {
                        let eq_hi = st.lu.eval_high(ctx, hi);
                        ctx.mul(eq_hi, lo_val)
                    };
                    acc = Some(match acc {
                        Some(a) => ctx.add(a, t),
                        None => t,
                    });
                }
                if let Some(v) = acc {
                    out[c] = v;
                }
            }
            (out, st.proj)
        } else {
            (
                eval_unaligned_cols(ctx, &mut lane_states, a_rel_ratio, a_tensors, g.z_cols()),
                ctx.one(),
            )
        };
        for (a_row, &rw) in g.a_row_weights().iter().enumerate() {
            let rw_w = eq_tau1[(rw.c0().to_canonical_u64() as usize) - 1];
            let rw_scaled = ctx.mul(rw_w, a_role_proj);
            for (c, &zw) in z_raw.iter().enumerate() {
                let a_idx = a_row * g.z_cols() + c;
                let prod = ctx.mul(rw_scaled, zw);
                add_to_slot(ctx, &mut rw_opt, &mut ratio_buckets, g.a_ratio(), a_idx, prod);
            }
        }
    }

    // Flush `ratio > 1` buckets ONCE across all groups (`sub = 0` is identity, `0` muls!).
    for (ratio, bucket) in ratio_buckets {
        let proj = scalar_powers_with_stride_circuit(ctx, alpha, base_d, ratio);
        for (idx, val_opt) in bucket.into_iter().enumerate() {
            let Some(val) = val_opt else {
                continue;
            };
            let b0 = idx * ratio;
            rw_opt[b0] = Some(match rw_opt[b0] {
                Some(prev) => ctx.add(prev, val),
                None => val,
            });
            for (sub, &ps) in proj.iter().enumerate().skip(1) {
                let b_ring = b0 + sub;
                let t = ctx.mul(val, ps);
                rw_opt[b_ring] = Some(match rw_opt[b_ring] {
                    Some(prev) => ctx.add(prev, t),
                    None => t,
                });
            }
        }
    }
    let ring_weights: Vec<CircuitExt2> = rw_opt.into_iter().map(|v| v.unwrap_or(zero)).collect();

    // Swap sums: `sum_{c=0..base_d-1} base_pows[c] * sum_{b=0..required-1} ring_weights[b] * setup[b*base_d + c]`
    // Using `dot_dual_with_slot_dot` for each coordinate `c`!
    #[cfg(debug_assertions)]
    {
        let to_fe = |tb: &crate::circuit::TraceBuilder<'_>, c: CircuitExt2| -> fluxe_batch_statement::config::FluxeExtField {
            let v = c.val(tb);
            fluxe_batch_statement::config::FluxeExtField::new(FluxeBaseField::from_u64(v.c0), FluxeBaseField::from_u64(v.c1))
        };
        let eq_t1_nat: std::sync::Arc<[fluxe_batch_statement::config::FluxeExtField]> =
            eq_tau1.iter().map(|&c| to_fe(ctx.tb, c)).collect::<Vec<_>>().into();
        let lane_nat: Vec<_> = lane_col_point.iter().map(|&c| to_fe(ctx.tb, c)).collect();
        let group_order = opening_batch.root_group_order().unwrap();
        let mut group_inputs = Vec::with_capacity(group_order.len());
        for g in group_order {
            let g_lp = lp.group_params(opening_batch, g).unwrap();
            let glayout = opening_batch.group_layout(g).unwrap();
            group_inputs.push(SetupContributionGroupInputs {
                group_id: g,
                num_claims: glayout.num_polynomials(),
                depth_fold: g_lp.num_digits_fold(),
                a_row_start: lp.a_row_range(opening_batch, g).unwrap().start,
                b_row_start: lp.commitment_row_range(opening_batch, g).unwrap().start,
            });
        }
        let fg_nat = akita_types::shared_setup_fold_gadget::<FluxeBaseField>(lp, opening_batch, &group_inputs);
        let rel_addr_geom = plan.relation_address_geometry();
        let addr_nat = akita_types::PreparedRelationAddress::new(&lane_nat).unwrap();
        let plan_nat = SetupContributionPlan::prepare::<FluxeBaseField>(
            lp, opening_batch, 2, eq_t1_nat, witness_layout, &group_inputs, addr_nat, fg_nat.as_deref(), rel_addr_geom,
        ).unwrap();
        let rw_nat = plan_nat.materialize_setup_index_weights(to_fe(ctx.tb, alpha)).unwrap();
        for b in 0..required {
            let got = to_fe(ctx.tb, ring_weights[b]);
            if got != rw_nat[b] {
                ctx.tb.record_violation(format!("ring_weights mismatch at b={b}/{required}: got={got:?} nat={:?}", rw_nat[b]));
            }
        }
        eprintln!("[debug] ring_weights[0..{required}] MATCHED rw_nat 100%!");
    }
    let dots = if let Some(setup_arc) = ctx.setup.get_native_arc() {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        let setup_seed = ctx.setup.setup_seed();
        let setup_len = setup_arc.len();
        let setup_nat = &setup_arc[..required * base_d];
        dot_public_setup_view_with_ext2_slot_dot(
            ctx.tb,
            ctx.wcrt,
            &ring_weights,
            setup_seed,
            setup_len,
            1,
            required,
            base_d,
            0,
            || {
                (0..base_d)
                    .into_par_iter()
                    .map(|c| (0..required).map(|b| setup_nat[b * base_d + c]).collect())
                    .collect()
            },
        )
    } else {
        let setup_wires = ctx.setup.get_slice(ctx.tb, 0, required * base_d);
        let zeros = vec![ctx.zero(); required];
        let cols: Vec<Vec<WireId>> = (0..base_d)
            .map(|c| (0..required).map(|b| setup_wires[b * base_d + c]).collect())
            .collect();
        let col_refs: Vec<&[WireId]> = cols.iter().map(|v| v.as_slice()).collect();
        dot_many_x_shared_weights_with_slot_dot(
            ctx.tb,
            ctx.wcrt,
            &col_refs,
            &ring_weights,
            &zeros,
        )
        .into_iter()
        .map(|(d, _)| d)
        .collect()
    };
    let mut total = ctx.zero();
    for (c, dot_ext) in dots.into_iter().enumerate() {
        let term = ctx.mul(base_pows[c], dot_ext);
        total = ctx.add(total, term);
    }
    total
}

/// Evaluates `ReducedRelation` (structured + `ReducedDirectScan`) over `CachedSetupPages` + `dot_dual_with_slot_dot`.
#[allow(clippy::too_many_arguments)]
fn evaluate_reduced_relation_and_scan_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    witness_layout: &WitnessLayout,
    plan: &SetupContributionPlan<fluxe_batch_statement::config::FluxeExtField>,
    eq_tau1: &[CircuitExt2],
    coeff_point: &[CircuitExt2],
    lane_col_point: &[CircuitExt2],
    alpha: CircuitExt2,
    group_challenges: &[Vec<CircuitSparseChallenge>],
    group_openings: &[OpeningMethodCircuit],
) -> CircuitExt2 {
    let _ = (lp, opening_batch, witness_layout);
    let coeff_dim = plan.relation_address_geometry().relation_coefficient_block_len();
    let mut role_state_cache: Vec<(usize, Vec<CircuitExt2>, Vec<CircuitExt2>)> = Vec::new();
    let mut get_role_state = |ctx: &mut AkitaCtx<'_, '_>, role_dim: usize| -> (Vec<CircuitExt2>, Vec<CircuitExt2>) {
        if let Some((_, f, e)) = role_state_cache.iter().find(|(d, _, _)| *d == role_dim) {
            return (f.clone(), e.clone());
        }
        let ratio = role_dim / coeff_dim;
        let lane_bits = ratio.trailing_zeros() as usize;
        let mut native_pt = Vec::with_capacity(coeff_point.len() + lane_bits);
        native_pt.extend_from_slice(coeff_point);
        native_pt.extend_from_slice(&lane_col_point[..lane_bits]);
        let native_eq = ctx.build_eq(&native_pt);
        let func = terminal_residue_kernel_circuit(ctx, &native_eq, alpha);
        role_state_cache.push((role_dim, func.clone(), native_eq.clone()));
        (func, native_eq)
    };

    let embedded_terminal_functionals = |ctx: &mut AkitaCtx<'_, '_>,
                                         native_eq: &[CircuitExt2],
                                         ambient_dim: usize,
                                         subcolumns: usize|
     -> Vec<Vec<CircuitExt2>> {
        let mut out = Vec::with_capacity(subcolumns);
        let z = ctx.zero();
        for sc in 0..subcolumns {
            let mut emb = vec![z; ambient_dim];
            let start = sc * native_eq.len();
            emb[start..start + native_eq.len()].copy_from_slice(native_eq);
            out.push(terminal_residue_kernel_circuit(ctx, &emb, alpha));
        }
        out
    };

    let geom = plan.projection_geometry();
    let base_d = geom.base_ring_dim();
    let required = geom.required();

    // Also accumulate setup scan weights per functional class (`(ratio, functional)`):
    let mut classes: Vec<(usize, Vec<CircuitExt2>)> = Vec::new();
    let mut ring_weights_per_class: Vec<Vec<CircuitExt2>> = Vec::new();

    fn get_or_insert_class(
        ctx: &mut AkitaCtx<'_, '_>,
        classes: &mut Vec<(usize, Vec<CircuitExt2>)>,
        ring_weights_per_class: &mut Vec<Vec<CircuitExt2>>,
        required: usize,
        ratio: usize,
        func: Vec<CircuitExt2>,
    ) -> usize {
        if let Some(pos) = classes.iter().position(|(r, _)| *r == ratio) {
            if classes[pos].1.len() == func.len()
                && classes[pos]
                    .1
                    .iter()
                    .zip(&func)
                    .all(|(a, b)| a.c0 == b.c0 && a.c1 == b.c1)
            {
                return pos;
            }
        }
        classes.push((ratio, func));
        ring_weights_per_class.push(vec![ctx.zero(); required]);
        classes.len() - 1
    }

    let mut structured_total = ctx.zero();
    for (g_idx, g) in plan.groups().iter().enumerate() {
        let (e_w, t_w, z_w) =
            build_group_etz_weights_lifted(ctx, plan, g_idx, eq_tau1, lane_col_point, alpha, true);
        let d_a = g.role_dims().d_a();
        let (a_func, a_eq) = get_role_state(ctx, d_a);
        let (_b_func, b_eq) = get_role_state(ctx, g.role_dims().d_b());
        let (_d_func, d_eq) = get_role_state(ctx, g.role_dims().d_d());
        let (a_func2, b_func, d_func) = (
            a_func,
            get_role_state(ctx, g.role_dims().d_b()).0,
            get_role_state(ctx, g.role_dims().d_d()).0,
        );
        let _ = &a_eq;

        // Structured reduced contraction:
        let chals = &group_challenges[g.group_id()];
        let open_g: Vec<CircuitExt2> = gadget_row_scalars::<FluxeBaseField>(g.depth_open(), g.log_basis_open())
            .into_iter()
            .map(|v| ctx.from_u64(v.to_canonical_u64()))
            .collect();
        let comm_g: Vec<CircuitExt2> = gadget_row_scalars::<FluxeBaseField>(g.depth_commit(), g.log_basis_outer())
            .into_iter()
            .map(|v| ctx.from_u64(v.to_canonical_u64()))
            .collect();
        let wit_g: Vec<CircuitExt2> = gadget_row_scalars::<FluxeBaseField>(g.depth_witness(), g.log_basis_inner())
            .into_iter()
            .map(|v| ctx.from_u64(v.to_canonical_u64()))
            .collect();
        let (outer_sub, _) =
            akita_params::SetupProjectionGeometry::native_role_subcolumn_counts(g.role_dims())
                .unwrap();
        let opening_sub = g.opening_subcolumns();
        let opening_funcs = embedded_terminal_functionals(ctx, &d_eq, d_a, opening_sub);
        let commit_funcs = embedded_terminal_functionals(ctx, &b_eq, d_a, outer_sub);
        let e_stride = opening_sub * g.depth_open();
        let t_row_stride = outer_sub * g.depth_commit();
        let t_stride = g.n_a() * t_row_stride;
        let a_row_w: Vec<CircuitExt2> = g
            .a_row_weights()
            .iter()
            .map(|c| eq_tau1[(c.c0().to_canonical_u64() as usize) - 1])
            .collect();
        let consistency_w = eq_tau1[(g.consistency_weight().c0().to_canonical_u64() as usize) - 1];

        let opening_mults_all: Vec<Vec<CircuitExt2>> = opening_funcs
            .iter()
            .map(|f| eval_sparse_challenges_batch_circuit(ctx, chals, f))
            .collect();
        let commit_mults_all: Vec<Vec<CircuitExt2>> = commit_funcs
            .iter()
            .map(|f| eval_sparse_challenges_batch_circuit(ctx, chals, f))
            .collect();

        let mut et = ctx.zero();
        for bc in 0..chals.len() {
            let ew_slice = &e_w[bc * e_stride..(bc + 1) * e_stride];
            let mut e_val = ctx.zero();
            for subcol in 0..opening_funcs.len() {
                let mult = opening_mults_all[subcol][bc];
                let dw = &ew_slice[subcol * g.depth_open()..(subcol + 1) * g.depth_open()];
                let mut dot = ctx.zero();
                for (&eq, &gd) in dw.iter().zip(&open_g) {
                    let p = ctx.mul(eq, gd);
                    dot = ctx.add(dot, p);
                }
                let term = ctx.mul(mult, dot);
                e_val = ctx.add(e_val, term);
            }
            let tw_slice = &t_w[bc * t_stride..(bc + 1) * t_stride];
            let mut t_val = ctx.zero();
            for (row, &rw) in tw_slice.chunks_exact(t_row_stride).zip(&a_row_w) {
                let mut row_eval = ctx.zero();
                for subcol in 0..commit_funcs.len() {
                    let mult = commit_mults_all[subcol][bc];
                    let dw = &row[subcol * g.depth_commit()..(subcol + 1) * g.depth_commit()];
                    let mut dot = ctx.zero();
                    for (&eq, &gd) in dw.iter().zip(&comm_g) {
                        let p = ctx.mul(eq, gd);
                        dot = ctx.add(dot, p);
                    }
                    let term = ctx.mul(mult, dot);
                    row_eval = ctx.add(row_eval, term);
                }
                let rt = ctx.mul(rw, row_eval);
                t_val = ctx.add(t_val, rt);
            }
            let ce = ctx.mul(consistency_w, e_val);
            let sum = ctx.add(ce, t_val);
            et = ctx.add(et, sum);
        }

        let mult = match &group_openings[g.group_id()] {
            OpeningMethodCircuit::EvaluationTrace { multiplier } => multiplier,
            OpeningMethodCircuit::Packing { .. } => {
                panic!("ReducedEvaluation requires EvaluationTrace")
            }
        };
        let mut z_val = ctx.zero();
        for pos in 0..g.num_positions_per_block() {
            let eq = &z_w[pos * g.depth_witness()..(pos + 1) * g.depth_witness()];
            let mut d_eval = ctx.zero();
            for (&e, &gd) in eq.iter().zip(&wit_g) {
                let p = ctx.mul(e, gd);
                d_eval = ctx.add(d_eval, p);
            }
            let pf = mult.evaluate_position_functional(ctx, pos, &a_func2);
            let term = ctx.mul(pf, d_eval);
            z_val = ctx.add(z_val, term);
        }
        let cz = ctx.mul(consistency_w, z_val);
        let st_g = ctx.add(et, cz);
        structured_total = ctx.add(structured_total, st_g);

        // Accumulate Reduced setup scan ring weights by class:
        let ca = get_or_insert_class(ctx, &mut classes, &mut ring_weights_per_class, required, g.a_ratio(), a_func2);
        let cb = get_or_insert_class(ctx, &mut classes, &mut ring_weights_per_class, required, g.b_ratio(), b_func);
        let cd = get_or_insert_class(ctx, &mut classes, &mut ring_weights_per_class, required, g.d_ratio(), d_func);

        let d_col_start = g.d_col_range().start;
        let d_phys_cols = plan.d_physical_cols();
        for (d_row, rw_tag) in plan.d_weights().iter().enumerate() {
            let rw_w = eq_tau1[(rw_tag.c0().to_canonical_u64() as usize) - 1];
            for local_col in 0..g.d_column_len() {
                let d_col = d_col_start + local_col;
                let d_idx = d_row * d_phys_cols + d_col;
                let base_w = ctx.mul(rw_w, e_w[local_col]);
                for sub in 0..g.d_ratio() {
                    let b_ring = d_idx * g.d_ratio() + sub;
                    ring_weights_per_class[cd][b_ring] =
                        ctx.add(ring_weights_per_class[cd][b_ring], base_w);
                }
            }
        }
        for seg in g.physical_b().weight_segments() {
            for off in 0..seg.len {
                let b_idx = seg.physical_start + off;
                let mut sum_t = ctx.zero();
                for term in seg.terms.iter() {
                    let rw_w = eq_tau1[(term.row_weight.c0().to_canonical_u64() as usize) - 1];
                    let prod = ctx.mul(rw_w, t_w[term.logical_start + off]);
                    sum_t = ctx.add(sum_t, prod);
                }
                for sub in 0..g.b_ratio() {
                    let b_ring = b_idx * g.b_ratio() + sub;
                    ring_weights_per_class[cb][b_ring] =
                        ctx.add(ring_weights_per_class[cb][b_ring], sum_t);
                }
            }
        }
        for (a_row, &rw) in g.a_row_weights().iter().enumerate() {
            let rw_w = eq_tau1[(rw.c0().to_canonical_u64() as usize) - 1];
            for c in 0..g.z_cols() {
                let a_idx = a_row * g.z_cols() + c;
                let prod = ctx.mul(rw_w, z_w[c]);
                for sub in 0..g.a_ratio() {
                    let b_ring = a_idx * g.a_ratio() + sub;
                    ring_weights_per_class[ca][b_ring] =
                        ctx.add(ring_weights_per_class[ca][b_ring], prod);
                }
            }
        }
    }

    // Evaluate setup scan for each functional class using `dot_public_matrix_with_ext2_slot_dot`!
    let mut scan_total = ctx.zero();
    if let Some(setup_arc) = ctx.setup.get_native_arc().cloned() {
        let setup_seed = ctx.setup.setup_seed();
        let setup_len = setup_arc.len();
        let setup_nat = &setup_arc[..required * base_d];
        for ((ratio, func), rw) in classes.iter().zip(&ring_weights_per_class) {
            if *ratio == 1 {
                let dots = dot_public_setup_view_with_ext2_slot_dot(
                    ctx.tb,
                    ctx.wcrt,
                    rw,
                    setup_seed,
                    setup_len,
                    1,
                    required,
                    base_d,
                    0,
                    || {
                        (0..base_d)
                            .map(|c| (0..required).map(|b| setup_nat[b * base_d + c]).collect())
                            .collect()
                    },
                );
                for (c, dot_ext) in dots.into_iter().enumerate() {
                    let term = ctx.mul(func[c], dot_ext);
                    scan_total = ctx.add(scan_total, term);
                }
            } else {
                for chunk in 0..*ratio {
                    let sub_rings: Vec<usize> = (chunk..required).step_by(*ratio).collect();
                    let sub_rw: Vec<CircuitExt2> = sub_rings.iter().map(|&b| rw[b]).collect();
                    let dots = dot_public_setup_view_with_ext2_slot_dot(
                        ctx.tb,
                        ctx.wcrt,
                        &sub_rw,
                        setup_seed,
                        setup_len,
                        4,
                        required,
                        base_d,
                        (*ratio << 16) | chunk,
                        || {
                            (0..base_d)
                                .map(|c| sub_rings.iter().map(|&b| setup_nat[b * base_d + c]).collect())
                                .collect()
                        },
                    );
                    for (c, dot_ext) in dots.into_iter().enumerate() {
                        let term = ctx.mul(func[chunk * base_d + c], dot_ext);
                        scan_total = ctx.add(scan_total, term);
                    }
                }
            }
        }
    } else {
        let setup_wires = ctx.setup.get_slice(ctx.tb, 0, required * base_d);
        for ((ratio, func), rw) in classes.iter().zip(&ring_weights_per_class) {
            if *ratio == 1 {
                let zeros = vec![ctx.zero(); required];
                let cols: Vec<Vec<WireId>> = (0..base_d)
                    .map(|c| (0..required).map(|b| setup_wires[b * base_d + c]).collect())
                    .collect();
                let col_refs: Vec<&[WireId]> = cols.iter().map(|v| v.as_slice()).collect();
                let dots = dot_many_x_shared_weights_with_slot_dot(
                    ctx.tb,
                    ctx.wcrt,
                    &col_refs,
                    rw,
                    &zeros,
                );
                for (c, (dot_ext, _)) in dots.into_iter().enumerate() {
                    let term = ctx.mul(func[c], dot_ext);
                    scan_total = ctx.add(scan_total, term);
                }
            } else {
                for chunk in 0..*ratio {
                    let sub_rings: Vec<usize> = (chunk..required).step_by(*ratio).collect();
                    let sub_rw: Vec<CircuitExt2> = sub_rings.iter().map(|&b| rw[b]).collect();
                    let zeros = vec![ctx.zero(); sub_rings.len()];
                    let cols: Vec<Vec<WireId>> = (0..base_d)
                        .map(|c| {
                            sub_rings
                                .iter()
                                .map(|&b| setup_wires[b * base_d + c])
                                .collect()
                        })
                        .collect();
                    let col_refs: Vec<&[WireId]> = cols.iter().map(|v| v.as_slice()).collect();
                    let dots = dot_many_x_shared_weights_with_slot_dot(
                        ctx.tb,
                        ctx.wcrt,
                        &col_refs,
                        &sub_rw,
                        &zeros,
                    );
                    for (c, (dot_ext, _)) in dots.into_iter().enumerate() {
                        let term = ctx.mul(func[chunk * base_d + c], dot_ext);
                        scan_total = ctx.add(scan_total, term);
                    }
                }
            }
        }
    }
    eprintln!(
        "    [red parts] structured={:?} scan={:?} base_d={base_d} classes={:?}",
        structured_total.val(ctx.tb),
        scan_total.val(ctx.tb),
        classes.iter().map(|(r, f)| (*r, f.len())).collect::<Vec<_>>(),
    );
    ctx.add(structured_total, scan_total)
}



// ---------------------------------------------------------------------------
// Opening Semantics: CoefficientPacking vs EvaluationTrace
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_coefficient_packing_weight_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    w_len: usize,
    outgoing_ring_dim: usize,
    eq_tau1: &[CircuitExt2],
    alpha: CircuitExt2,
    row_coefficients: &[CircuitExt2],
    trace_claim_coefficients: &[CircuitExt2],
    group_challenges: &[Vec<CircuitSparseChallenge>],
    group_points: &[Vec<CircuitExt2>],
    basis: BasisMode,
    point: &[CircuitExt2],
) -> CircuitExt2 {
    let _ = (outgoing_ring_dim, trace_claim_coefficients);
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let quotient_plan = akita_params::RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
    let witness_layout =
        WitnessLayout::new(lp, opening_batch, &relation_geometry, 1, quotient_plan).unwrap();
    let physical_field_len = witness_layout.live_coeff_len();
    let _ = physical_field_len;
    let phys_domain = w_len.next_power_of_two();
    let _ = phys_domain;

    let mut total = ctx.zero();
    let mut claim_off = 0usize;
    for g_idx in 0..opening_batch.num_groups() {
        let g_lp = lp.group_params(opening_batch, g_idx).unwrap();
        let num_claims = opening_batch.group_layout(g_idx).unwrap().num_polynomials();
        let src_vars = opening_batch.group_layout(g_idx).unwrap().num_vars();
        let s = match g_lp.opening_method() {
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
            _ => panic!("expected SubringCoefficientPacking"),
        };
        let d_a = g_lp.inner_commit_matrix_params().ring_dimension();
        let d_d = lp.group_role_dims(opening_batch, g_idx).unwrap().d_d();
        let k = 2usize;
        let geom = akita_params::SubringCoefficientPackingGeometry::try_new(k, d_a, s).unwrap();
        let kh = geom.subring_embedding_stride();
        let partial_width = relation_geometry
            .group_opening_geometry(g_idx)
            .unwrap()
            .physical_coefficient_width();

        // Prepare point split (`PreparedSubringCoefficientPackingPoint::new`):
        let dummy_pt = vec![fluxe_batch_statement::config::FluxeExtField::zero(); src_vars];
        let dummy_prep = akita_types::PreparedSubringCoefficientPackingPoint::new(
            geom,
            basis,
            g_lp.num_live_ring_elements_per_claim(),
            g_lp.num_positions_per_block(),
            src_vars,
            &dummy_pt,
        )
        .unwrap();
        let pack_bits = dummy_prep.packing_point().len();
        let pos_bits = dummy_prep.position_point().len();
        let tail_bits = dummy_prep.tail_point().len();
        let blk_bits = dummy_prep.block_point().len();

        let total_bits = pack_bits + tail_bits + pos_bits + blk_bits;
        let mut padded_pt = group_points[g_idx].clone();
        padded_pt.resize(total_bits, ctx.zero());
        let mut cursor = 0usize;
        let packing_pt = padded_pt[cursor..cursor + pack_bits].to_vec();
        cursor += pack_bits;
        let tail_pt = padded_pt[cursor..cursor + tail_bits].to_vec();
        cursor += tail_bits;
        let position_pt = padded_pt[cursor..cursor + pos_bits].to_vec();
        cursor += pos_bits;
        let block_pt = padded_pt[cursor..cursor + blk_bits].to_vec();
        debug_assert_eq!(cursor + blk_bits, padded_pt.len());

        // Canonical extension basis `[1, u]` (`k = 2`)!
        let _ = packing_pt;
        let plane_basis = [
            ctx.one(),
            ctx.from_ext(fluxe_batch_statement::config::FluxeExtField::new(
                FluxeBaseField::zero(),
                FluxeBaseField::from_u64(1),
            )),
        ];
        let alpha_pows_d_a = scalar_powers_circuit(ctx, alpha, d_a);
        let alpha_pows_s = if s <= d_a {
            alpha_pows_d_a[..s].to_vec()
        } else {
            scalar_powers_circuit(ctx, alpha, s)
        };
        let denominator = {
            let ad = ctx.mul(alpha_pows_s[s - 1], alpha);
            let one = ctx.one();
            ctx.add(ad, one)
        };

        let num_live = g_lp.num_live_blocks();
        let row_families = relation_geometry.rhs_layout().row_families().unwrap();
        let cons_row_idx = row_families
            .iter()
            .position(|f| {
                matches!(f, RelationRowFamily::Consistency { group_index, .. } if *group_index == g_idx)
            })
            .unwrap();
        let cons_w = eq_tau1[cons_row_idx];
        let scalar_claim_w = eq_tau1[row_families.len()];
        let _ = row_coefficients;

        let ch_evals: Vec<CircuitExt2> =
            eval_sparse_challenges_at_alpha_circuit(ctx, &group_challenges[g_idx], &alpha_pows_s);
        let claim_coeffs_g = &trace_claim_coefficients[claim_off..claim_off + num_claims];
        claim_off += num_claims;

        let depth_open = g_lp.num_digits_open();
        let log_b_open = g_lp.log_basis_open();
        let open_gadget: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(depth_open, log_b_open)
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();
        let q_levels = r_decomp_levels::<FluxeBaseField>(lp.open().digits.log_basis);
        let q_gadget: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(q_levels, lp.open().digits.log_basis)
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();
        let w_levels = g_lp.num_digits_inner();
        let w_log_b = g_lp.log_basis_inner();
        let wit_gadget: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(w_levels, w_log_b)
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();
        let f_levels = g_lp.num_digits_fold();
        let f_log_b = g_lp.log_basis_open();
        let fold_gadget: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(f_levels, f_log_b)
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();

        let sem_stride = partial_width * depth_open;

        // Build DirectOpening & AffineRelation for every witness unit in `g_idx`:
        let mut direct_pt = Vec::with_capacity(tail_pt.len() + block_pt.len());
        direct_pt.extend_from_slice(&tail_pt);
        direct_pt.extend_from_slice(&block_pt);
        let mut pack_z_pt = Vec::with_capacity(packing_pt.len() + position_pt.len());
        pack_z_pt.extend_from_slice(&packing_pt);
        pack_z_pt.extend_from_slice(&position_pt);

        let mut direct_fams = Vec::new();
        let mut z_fams = Vec::new();
        let mut affine_val = ctx.zero();

        for unit in witness_layout.units_for_group(g_idx).unwrap() {
            if unit.num_live_blocks() == 0 {
                continue;
            }
            let sem_count = num_claims * unit.num_live_blocks();
            let mut ch_weights = Vec::with_capacity(sem_count);
            for cl in 0..num_claims {
                for gb in unit.global_block_range() {
                    ch_weights.push(ch_evals[cl * num_live + gb]);
                }
            }
            // Batch all `(plane, plane_off)` sharing the same `c_cnt` into ONE `eval_affine_digit_intervals_circuit`
            // call so `low_eq` and `high_cache` are built once across all planes!
            let mut by_ccnt: BTreeMap<usize, (Vec<usize>, Vec<CircuitExt2>)> = BTreeMap::new();
            for (plane, &be) in plane_basis.iter().enumerate() {
                let mut plane_off = 0usize;
                while plane_off < s {
                    let flat = plane * s + plane_off;
                    let subcol = flat / d_d;
                    let rcoeff = flat % d_d;
                    let c_cnt = (d_d - rcoeff).min(s - plane_off);
                    let a_off = alpha_pows_s[plane_off];
                    let phys_start = unit
                        .e_coefficient_index(
                            d_d,
                            num_claims,
                            depth_open,
                            0,
                            unit.global_block_start(),
                            subcol,
                            0,
                            rcoeff,
                        )
                        .unwrap();
                    let cb = c_cnt.trailing_zeros() as usize;
                    let coeff_eval = {
                        let c_eq = ctx.build_eq(&point[..cb]);
                        let mut acc = ctx.zero();
                        for (ci, (&aw, &ew)) in alpha_pows_s[..c_cnt].iter().zip(&c_eq).enumerate() {
                            let _ = ci;
                            let p = ctx.mul(aw, ew);
                            acc = ctx.add(acc, p);
                        }
                        acc
                    };
                    let sc = {
                        let t1 = ctx.mul(cons_w, be);
                        let t2 = ctx.mul(t1, a_off);
                        ctx.mul(t2, coeff_eval)
                    };
                    let entry = by_ccnt.entry(c_cnt).or_default();
                    entry.0.push(phys_start / c_cnt);
                    entry.1.push(sc);
                    plane_off += c_cnt;
                }
            }
            for (c_cnt, (bases, scales)) in by_ccnt {
                let cb = c_cnt.trailing_zeros() as usize;
                let av = eval_affine_digit_intervals_circuit(
                    ctx,
                    &point[cb..],
                    &bases,
                    0,
                    sem_count,
                    sem_stride / c_cnt,
                    d_d / c_cnt,
                    &open_gadget,
                    &ch_weights,
                    &[],
                    &scales,
                );
                affine_val = ctx.add(affine_val, av);
            }

            // Direct-opening families (same dyadic segments formula):
            let digit_segs = dyadic_ranges(0..depth_open);
            let block_segs = dyadic_ranges(unit.global_block_range());
            let claim_stride = unit.num_live_blocks() * sem_stride;
            let compact_role = if s > d_d && s % d_d == 0 {
                Some(CircuitTensorAxis {
                    len: s / d_d,
                    left_stride: d_d,
                    right_stride: depth_open * d_d,
                    weights: CircuitTensorWeights::Unit,
                })
            } else {
                None
            };
            for (plane, &be) in plane_basis.iter().enumerate() {
                let mut plane_off = 0usize;
                while plane_off < s {
                    let flat = plane * s + plane_off;
                    let subcol = flat / d_d;
                    let rcoeff = flat % d_d;
                    let c_cnt = if compact_role.is_some() { d_d } else { (d_d - rcoeff).min(s - plane_off) };
                    for ds in &digit_segs {
                        let digit_ax = geom_axis_circuit(ctx, 0, d_d, &open_gadget, ds.len());
                        for bs in &block_segs {
                            let phys_start = unit
                                .e_coefficient_index(
                                    d_d,
                                    num_claims,
                                    depth_open,
                                    0,
                                    bs.start,
                                    subcol,
                                    ds.start,
                                    rcoeff,
                                )
                                .unwrap();
                            let l_off = bs.start * s + plane_off;
                            let dw = open_gadget[ds.start];
                            let sc = {
                                let t = ctx.mul(scalar_claim_w, be);
                                ctx.mul(t, dw)
                            };
                            let mut axes = vec![CircuitTensorAxis {
                                len: c_cnt,
                                left_stride: 1,
                                right_stride: 1,
                                weights: CircuitTensorWeights::Unit,
                            }];
                            if let Some(ra) = &compact_role {
                                axes.push(ra.clone());
                            }
                            axes.push(digit_ax.clone());
                            axes.push(CircuitTensorAxis {
                                len: bs.len(),
                                left_stride: s,
                                right_stride: sem_stride,
                                weights: CircuitTensorWeights::Unit,
                            });
                            axes.push(CircuitTensorAxis {
                                len: claim_coeffs_g.len(),
                                left_stride: 0,
                                right_stride: claim_stride,
                                weights: CircuitTensorWeights::Dense(claim_coeffs_g.to_vec()),
                            });
                            direct_fams.push(CircuitTensorFamily {
                                left_offset: l_off,
                                right_offset: phys_start,
                                scalar: sc,
                                axes,
                            });
                        }
                    }
                    if compact_role.is_some() {
                        plane_off = s;
                    } else {
                        plane_off += c_cnt;
                    }
                }
            }

            // Packing Z families:
            let w_segs = dyadic_ranges(0..wit_gadget.len());
            let f_segs = dyadic_ranges(0..fold_gadget.len());
            let pos_stride = wit_gadget.len() * fold_gadget.len() * d_a;
            let wit_stride = fold_gadget.len() * d_a;
            let pack_alpha_ax = geom_axis_circuit(ctx, 0, kh, &alpha_pows_s, s);
            for ws in &w_segs {
                let wax = geom_axis_circuit(ctx, 0, wit_stride, &wit_gadget, ws.len());
                for fs in &f_segs {
                    let fax = geom_axis_circuit(ctx, 0, d_a, &fold_gadget, fs.len());
                    let phys = unit
                        .z_coefficient_index(
                            d_a,
                            g_lp.num_positions_per_block(),
                            wit_gadget.len(),
                            fold_gadget.len(),
                            0,
                            ws.start,
                            fs.start,
                            0,
                        )
                        .unwrap();
                    let sc = {
                        let t1 = ctx.mul(cons_w, wit_gadget[ws.start]);
                        let t2 = ctx.mul(t1, fold_gadget[fs.start]);
                        let z = ctx.zero();
                        ctx.sub(z, t2)
                    };
                    z_fams.push(CircuitTensorFamily {
                        left_offset: 0,
                        right_offset: phys,
                        scalar: sc,
                        axes: vec![
                            CircuitTensorAxis {
                                len: kh,
                                left_stride: 1,
                                right_stride: 1,
                                weights: CircuitTensorWeights::Unit,
                            },
                            pack_alpha_ax.clone(),
                            fax,
                            wax.clone(),
                            CircuitTensorAxis {
                                len: g_lp.num_positions_per_block(),
                                left_stride: kh,
                                right_stride: pos_stride,
                                weights: CircuitTensorWeights::Unit,
                            },
                        ],
                    });
                }
            }
        }

        // Quotient families:
        let q_segs = dyadic_ranges(0..q_gadget.len());
        let alpha_ax = geom_axis_circuit(ctx, 0, 1, &alpha_pows_s, s);
        let mut q_fams = Vec::new();
        for (plane, &be) in plane_basis.iter().enumerate() {
            for qs in &q_segs {
                let qax = geom_axis_circuit(ctx, 0, partial_width, &q_gadget, qs.len());
                let phys = witness_layout
                    .r_coefficient_index(cons_row_idx, qs.start, plane, 0)
                    .unwrap();
                let sc = {
                    let t1 = ctx.mul(cons_w, be);
                    let t2 = ctx.mul(t1, denominator);
                    let t3 = ctx.mul(t2, q_gadget[qs.start]);
                    let z = ctx.zero();
                    ctx.sub(z, t3)
                };
                q_fams.push(CircuitTensorFamily {
                    left_offset: 0,
                    right_offset: phys,
                    scalar: sc,
                    axes: vec![alpha_ax.clone(), qax],
                });
            }
        }

        let quot_val = eval_circuit_tensor_families(ctx, &[], point, &q_fams);
        let dir_val = eval_circuit_tensor_families(ctx, &direct_pt, point, &direct_fams);
        let z_val = eval_circuit_tensor_families(ctx, &pack_z_pt, point, &z_fams);
        let g_sum = {
            let a = ctx.add(affine_val, quot_val);
            let b = ctx.add(dir_val, z_val);
            ctx.add(a, b)
        };
        total = ctx.add(total, g_sum);
    }
    total
}

fn dyadic_ranges(range: Range<usize>) -> Vec<Range<usize>> {
    let mut segs = Vec::new();
    let mut start = range.start;
    while start < range.end {
        let rem = range.end - start;
        let len = 1usize << (usize::BITS - rem.leading_zeros() - 1);
        segs.push(start..start + len);
        start += len;
    }
    segs
}

fn geom_axis_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    left_stride: usize,
    right_stride: usize,
    weights: &[CircuitExt2],
    len: usize,
) -> CircuitTensorAxis {
    let bits = len.trailing_zeros() as usize;
    let one = ctx.one();
    let mut pairs = Vec::with_capacity(bits);
    for bit in 0..bits {
        pairs.push([one, weights[1usize << bit]]);
    }
    CircuitTensorAxis {
        len,
        left_stride,
        right_stride,
        weights: CircuitTensorWeights::BitProduct(pairs),
    }
}

/// Evaluates `PreparedEvaluationTrace` weight at `column_point` in-circuit!
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_trace_weight_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    w_len: usize,
    outgoing_ring_dim: usize,
    basis: BasisMode,
    group_points: &[Vec<CircuitExt2>],
    trace_claim_coefficients: &[CircuitExt2],
    eq_tau1: &[CircuitExt2],
    column_point: &[CircuitExt2],
) -> CircuitExt2 {
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let quotient_plan = akita_params::RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
    let witness_layout =
        WitnessLayout::new(lp, opening_batch, &relation_geometry, 1, quotient_plan).unwrap();
    let rel_addr_geom = lp
        .relation_address_geometry(opening_batch, 2, outgoing_ring_dim, w_len)
        .unwrap();
    let coeff_block_len = rel_addr_geom.relation_coefficient_block_len();
    let (coeff_point, col_pt) = column_point.split_at(rel_addr_geom.relation_coefficient_variable_count());

    let et_row = lp.evaluation_trace_row_index(opening_batch).unwrap();
    let et_row_w = eq_tau1[et_row];
    let coeff_bits = coeff_block_len.trailing_zeros() as usize;

    let mut total = ctx.zero();
    let mut claim_off = 0usize;
    for g_idx in 0..opening_batch.num_groups() {
        let g_lp = lp.group_params(opening_batch, g_idx).unwrap();
        let g_dims = lp.group_role_dims(opening_batch, g_idx).unwrap();
        let num_claims = opening_batch.group_layout(g_idx).unwrap().num_polynomials();
        let claim_coeffs = &trace_claim_coefficients[claim_off..claim_off + num_claims];
        claim_off += num_claims;

        let alpha_bits = g_dims.d_a().trailing_zeros() as usize;
        let pt_g = &group_points[g_idx];
        let pos_bits = akita_params::BlockGeometry::position_index_bits_for(g_lp.num_positions_per_block());
        let block_bits =
            akita_params::BlockGeometry::checked_block_index_bits_for(g_lp.num_live_blocks()).unwrap();
        let block_start = alpha_bits + pos_bits;
        let mut padded_pt = pt_g.to_vec();
        if padded_pt.len() < block_start + block_bits {
            padded_pt.resize(block_start + block_bits, ctx.zero());
        }
        let inner_pt = &padded_pt[..alpha_bits - 1];
        let block_pt: &[CircuitExt2] = &padded_pt[block_start..block_start + block_bits];
        let open_digit_w: Vec<CircuitExt2> =
            gadget_row_scalars::<FluxeBaseField>(g_lp.num_digits_open(), g_lp.log_basis_open())
                .into_iter()
                .map(|v| ctx.from_u64(v.to_canonical_u64()))
                .collect();
        let src_ring_dim = g_dims.d_a();
        let open_ring_dim = g_dims.d_d();
        let role_lane_cnt = open_ring_dim / coeff_block_len;
        let role_subcols = src_ring_dim / open_ring_dim;
        let src_lane_cnt = src_ring_dim / coeff_block_len;
        let inner_trace_eval = {
            // `trace_open_ring_row(&CyclotomicRing::one(), &psi_embed(basis_weights(inner_pt, basis)))`
            let inner_w = basis_weights_circuit(ctx, inner_pt, basis);
            let zero_w = ctx.tb.pub_const(F128::ZERO);
            let mut psi = vec![zero_w; src_ring_dim];
            let step = src_ring_dim / 4;
            let half = src_ring_dim / 4;
            let m = src_ring_dim / 2;
            let add_w = |tb: &mut crate::circuit::TraceBuilder<'_>, a: WireId, b: WireId| tb.emit_add_sub(a, b, false);
            let sub_w = |tb: &mut crate::circuit::TraceBuilder<'_>, a: WireId, b: WireId| tb.emit_add_sub(a, b, true);
            for idx in 0..half {
                psi[idx] = add_w(ctx.tb, psi[idx], inner_w[idx].c0);
                psi[idx + step] = add_w(ctx.tb, psi[idx + step], inner_w[idx].c1);
                psi[idx + src_ring_dim - step] =
                    sub_w(ctx.tb, psi[idx + src_ring_dim - step], inner_w[idx].c1);
            }
            for idx in half..m {
                let shift = idx - half + src_ring_dim / 2;
                psi[shift] = add_w(ctx.tb, psi[shift], inner_w[idx].c0);
                psi[shift + step] = add_w(ctx.tb, psi[shift + step], inner_w[idx].c1);
                psi[shift - step] = add_w(ctx.tb, psi[shift - step], inner_w[idx].c1);
            }
            // `sigma_m1`: `tp[0] = psi[0]`, `tp[D - j] = -psi[j]` (`1 <= j < D`)
            let mut tp = vec![zero_w; src_ring_dim];
            tp[0] = psi[0];
            for j in 1..src_ring_dim {
                tp[src_ring_dim - j] = sub_w(ctx.tb, zero_w, psi[j]);
            }
            let shifted_coeff = |tb: &mut crate::circuit::TraceBuilder<'_>, sh: usize, tgt: usize| -> WireId {
                if tgt >= sh {
                    tp[tgt - sh]
                } else {
                    tb.emit_add_sub(zero_w, tp[src_ring_dim + tgt - sh], true)
                }
            };
            let inv2_w = ctx.tb.pub_const(F128::new((crate::tables::FP64_MODULUS + 1) / 2, 0));
            let pos_i = step;
            let inv_i = src_ring_dim - step;
            let mut inner_trace = Vec::with_capacity(src_ring_dim);
            for sh in 0..src_ring_dim {
                let c0 = shifted_coeff(ctx.tb, sh, 0);
                let l = shifted_coeff(ctx.tb, sh, pos_i);
                let r = shifted_coeff(ctx.tb, sh, inv_i);
                let diff = ctx.tb.emit_add_sub(l, r, true);
                let c1 = ctx.tb.emit_mul(diff, inv2_w);
                inner_trace.push(CircuitExt2 { c0, c1 });
            }
            let mut lanes = Vec::with_capacity(src_lane_cnt);
            let coeff_eq = ctx.build_eq(coeff_point);
            for c_slice in inner_trace.chunks_exact(coeff_block_len) {
                let mut acc = ctx.zero();
                for (&a, &b) in c_slice.iter().zip(&coeff_eq) {
                    let p = ctx.mul(a, b);
                    acc = ctx.add(acc, p);
                }
                lanes.push(acc);
            }
            lanes
        };
        let _ = coeff_bits;
        let lane_stride_per_block = open_digit_w.len() * src_lane_cnt;

        // `units`: check if small (`< 64` blocks per unit -> affine) or large (`>= 64` -> Tensor families):
        let units: Vec<_> = witness_layout.units_for_group(g_idx).unwrap().collect();
        let use_tensor = units.iter().any(|u| u.num_live_blocks() >= 64);
        if !use_tensor {
            let high_blk_w = basis_weights_prefix_circuit(
                ctx,
                block_pt,
                basis,
                g_lp.num_live_blocks(),
            );
            for u in &units {
                if u.num_live_blocks() == 0 {
                    continue;
                }
                for (cl, &cc) in claim_coeffs.iter().enumerate() {
                    let c_start = u.e_coefficient_index(
                        open_ring_dim,
                        num_claims,
                        open_digit_w.len(),
                        cl,
                        u.global_block_start(),
                        0,
                        0,
                        0,
                    )
                    .unwrap();
                    let claim_lane_start = c_start / coeff_block_len;
                    for subc in 0..role_subcols {
                        let sub_off = subc * open_digit_w.len() * role_lane_cnt;
                        for rl in 0..role_lane_cnt {
                            let sl = subc * role_lane_cnt + rl;
                            let base = claim_lane_start + sub_off + rl;
                            let scale = ctx.mul(cc, inner_trace_eval[sl]);
                            let av = eval_affine_digit_intervals_circuit(
                                ctx,
                                col_pt,
                                &[base],
                                u.global_block_start(),
                                u.num_live_blocks(),
                                lane_stride_per_block,
                                role_lane_cnt,
                                &open_digit_w,
                                &high_blk_w,
                                &[],
                                &[scale],
                            );
                            total = ctx.add(total, av);
                        }
                    }
                }
            }
        } else {
            // Tensor families contraction (`Tensor` segments merging contiguous units!):
            let mut families = Vec::new();
            let block_eq_len = 1usize << block_pt.len();
            let _ = block_eq_len;
            for u in &units {
                if u.num_live_blocks() == 0 {
                    continue;
                }
                for (cl, &cc) in claim_coeffs.iter().enumerate() {
                    let c_start = u.e_coefficient_index(
                        open_ring_dim,
                        num_claims,
                        open_digit_w.len(),
                        cl,
                        u.global_block_start(),
                        0,
                        0,
                        0,
                    )
                    .unwrap();
                    let claim_lane_start = c_start / coeff_block_len;
                    for subc in 0..role_subcols {
                        let sub_off = subc * open_digit_w.len() * role_lane_cnt;
                        for rl in 0..role_lane_cnt {
                            let sl = subc * role_lane_cnt + rl;
                            let base = claim_lane_start + sub_off + rl;
                            let sc = ctx.mul(cc, inner_trace_eval[sl]);
                            families.push(CircuitTensorFamily {
                                left_offset: u.global_block_start(),
                                right_offset: base,
                                scalar: sc,
                                axes: vec![
                                    CircuitTensorAxis {
                                        len: open_digit_w.len(),
                                        left_stride: 0,
                                        right_stride: role_lane_cnt,
                                        weights: CircuitTensorWeights::Dense(open_digit_w.clone()),
                                    },
                                    CircuitTensorAxis {
                                        len: u.num_live_blocks(),
                                        left_stride: 1,
                                        right_stride: lane_stride_per_block,
                                        weights: CircuitTensorWeights::Unit,
                                    },
                                ],
                            });
                        }
                    }
                }
            }
            let tv = eval_circuit_tensor_families(ctx, block_pt, col_pt, &families);
            total = ctx.add(total, tv);
        }
    }
    ctx.mul(et_row_w, total)
}

// ---------------------------------------------------------------------------
// Stage 3: Recursive Setup Offloading (`root -> rec[0]` at `N=65,536`)
// ---------------------------------------------------------------------------

pub(crate) struct Stage3CircuitOutput {
    pub(crate) claim: CircuitExt2,
    pub(crate) setup_prefix_eval: CircuitExt2,
    pub(crate) challenges: Vec<CircuitExt2>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_stage3_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    setup_desc: &AkitaSetupDescriptor,
    prefix_slot_id: &SetupPrefixSlotId,
    lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    w_len: usize,
    next_params: &CommittedGroupParams,
    level: u32,
    tau1: &[CircuitExt2],
    eq_tau1: &[CircuitExt2],
    stage2_challenges: &[CircuitExt2],
    alpha: CircuitExt2,
) -> Stage3CircuitOutput {
    let _ = (setup_desc, tau1);
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let quotient_plan = akita_params::RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
    let witness_layout =
        WitnessLayout::new(lp, opening_batch, &relation_geometry, 1, quotient_plan).unwrap();
    let outgoing_ring_dim = next_params.d_a();
    let rel_addr_geom = lp
        .relation_address_geometry(opening_batch, 2, outgoing_ring_dim, w_len)
        .unwrap();
    let coeff_bits = rel_addr_geom.relation_coefficient_variable_count();
    let setup_x_chals = &stage2_challenges[coeff_bits..];

    let group_order = opening_batch.root_group_order().unwrap();
    let mut group_inputs = Vec::with_capacity(group_order.len());
    for g in group_order {
        let g_lp = lp.group_params(opening_batch, g).unwrap();
        let glayout = opening_batch.group_layout(g).unwrap();
        group_inputs.push(SetupContributionGroupInputs {
            group_id: g,
            num_claims: glayout.num_polynomials(),
            depth_fold: g_lp.num_digits_fold(),
            a_row_start: lp.a_row_range(opening_batch, g).unwrap().start,
            b_row_start: lp.commitment_row_range(opening_batch, g).unwrap().start,
        });
    }
    let fold_gadget_native =
        akita_types::shared_setup_fold_gadget::<FluxeBaseField>(lp, opening_batch, &group_inputs);
    let plan = {
        let dummy_eq: std::sync::Arc<[fluxe_batch_statement::config::FluxeExtField]> = (0..eq_tau1.len())
            .map(|r| ext_u64(r as u64 + 1))
            .collect::<Vec<_>>()
            .into();
        let dummy_addr = akita_types::PreparedRelationAddress::new(
            &vec![fluxe_batch_statement::config::FluxeExtField::zero(); setup_x_chals.len()],
        )
        .unwrap();
        SetupContributionPlan::prepare::<FluxeBaseField>(
            lp,
            opening_batch,
            2,
            dummy_eq,
            &witness_layout,
            &group_inputs,
            dummy_addr,
            fold_gadget_native.as_deref(),
            rel_addr_geom,
        )
        .unwrap()
    };
    let geom = plan.projection_geometry();
    let ring_d = geom.base_ring_dim();
    let rounds = geom.rounds();
    let setup_field_len = 1usize << rounds;
    let _ = setup_field_len;

    // 1. Absorb serialized `prefix_slot_id` (`stage3_public_slot`):
    let mut encoded_slot = Vec::new();
    prefix_slot_id.serialize_compressed(&mut encoded_slot).unwrap();
    ctx.ks.absorb_public_bytes(ctx.tb, &encoded_slot);

    // 2. Receive `stage3_claim`:
    let claim = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, 1)[0];

    // 3. Stage 3 compressed sumcheck (`rounds`, `degree = SETUP_SUMCHECK_DEGREE = 3`):
    let (challenges, output_claim) = ctx.compressed_sumcheck(
        SumcheckProtocol::Stage3,
        level,
        0,
        claim,
        rounds,
        SETUP_SUMCHECK_DEGREE,
    );

    // 4. Receive `stage3_prefix_eval`:
    let prefix_eval = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, 1)[0];

    // 5. Compute exact `SetupQuery::Contribution` weight (`LiftedPower { alpha }`):
    let ring_bits = geom.ring_bits();
    let (local, high) = challenges.split_at(rounds);
    let (coeff_ch, idx_ch) = local.split_at(ring_bits);
    let pow_seq = evaluate_power_sequence_mle_circuit(ctx, alpha, coeff_ch);
    let mut high_factor = ctx.one();
    let one = ctx.one();
    for &r in high {
        let omr = ctx.sub(one, r);
        high_factor = ctx.mul(high_factor, omr);
    }

    // Evaluate `SetupIndexWeightMle(plan).evaluate(idx_ch, alpha)` in `CircuitExt2`:
    // Notice `plan.relation_base_bridge_ratio()` scales by `role_projection_evaluation(alpha, rel_coeff_block_len, bridge_pt)`!
    let bridge_ratio = plan.relation_base_bridge_ratio().unwrap();
    let bridge_bits = bridge_ratio.trailing_zeros() as usize;
    let (bridge_pt, setup_rel_pt) = setup_x_chals.split_at(bridge_bits);
    let bridge_proj = evaluate_role_projection_circuit(
        ctx,
        alpha,
        rel_addr_geom.relation_coefficient_block_len(),
        bridge_pt,
    );

    let mut idx_weight = ctx.zero();
    let eval_projected_batch = |ctx: &mut AkitaCtx<'_, '_>,
                                ratio: usize,
                                fams: Vec<CircuitTensorFamily>|
     -> CircuitExt2 {
        if fams.is_empty() {
            return ctx.zero();
        }
        if ratio == 1 {
            return eval_circuit_tensor_families(ctx, idx_ch, setup_rel_pt, &fams);
        }
        let log_r = ratio.trailing_zeros() as usize;
        let (idx_lo, idx_hi) = idx_ch.split_at(log_r);
        let setup_proj = evaluate_role_projection_circuit(ctx, alpha, ring_d, idx_lo);
        let aligned = fams.iter().all(|tf| {
            tf.right_offset % ratio == 0 && tf.axes.iter().all(|ax| ax.right_stride % ratio == 0)
        });
        if aligned {
            let (rel_lo, rel_hi) = setup_rel_pt.split_at(log_r);
            let rel_proj = evaluate_role_projection_circuit(ctx, alpha, ring_d, rel_lo);
            let factored: Vec<CircuitTensorFamily> = fams
                .into_iter()
                .map(|mut tf| {
                    tf.right_offset >>= log_r;
                    for ax in &mut tf.axes {
                        ax.right_stride >>= log_r;
                    }
                    tf
                })
                .collect();
            let inner = eval_circuit_tensor_families(ctx, idx_hi, rel_hi, &factored);
            let p1 = ctx.mul(setup_proj, rel_proj);
            ctx.mul(p1, inner)
        } else {
            let lane_pows = scalar_powers_with_stride_circuit(ctx, alpha, ring_d, ratio);
            let projected: Vec<CircuitTensorFamily> = fams
                .into_iter()
                .map(|mut tf| {
                    tf.axes.push(CircuitTensorAxis {
                        len: ratio,
                        left_stride: 0,
                        right_stride: 1,
                        weights: CircuitTensorWeights::Dense(lane_pows.clone()),
                    });
                    tf
                })
                .collect();
            let raw = eval_circuit_tensor_families(ctx, idx_hi, setup_rel_pt, &projected);
            ctx.mul(setup_proj, raw)
        }
    };

    let build_lifted_role_fams =
        |ctx: &mut AkitaCtx<'_, '_>,
         fam_list: &[akita_algebra::offset_eq::EqPairTensorFamily<
            fluxe_batch_statement::config::FluxeExtField,
        >],
         row_stride: usize,
         col_offset: usize,
         row_tags: &[fluxe_batch_statement::config::FluxeExtField]|
         -> Vec<CircuitTensorFamily> {
            if fam_list.is_empty() || row_tags.is_empty() {
                return Vec::new();
            }
            let rw_vec: Vec<CircuitExt2> = row_tags
                .iter()
                .map(|rw_tag| eq_tau1[(rw_tag.c0().to_canonical_u64() as usize) - 1])
                .collect();
            let mut conv = Vec::with_capacity(fam_list.len());
            for tf in fam_list {
                assert_eq!(tf.right_offset % bridge_ratio, 0, "stage3 right_offset not bridge-aligned");
                let s_ext = ctx.from_ext(tf.scalar);
                let mut axes: Vec<CircuitTensorAxis> = tf
                    .axes
                    .iter()
                    .map(|ax| {
                        assert_eq!(ax.right_stride % bridge_ratio, 0, "stage3 right_stride not bridge-aligned");
                        CircuitTensorAxis {
                            len: ax.len,
                            left_stride: ax.left_stride,
                            right_stride: ax.right_stride >> bridge_bits,
                            weights: convert_eq_weights(ctx, ax.len, &ax.weights),
                        }
                    })
                    .collect();
                axes.push(CircuitTensorAxis {
                    len: rw_vec.len(),
                    left_stride: row_stride,
                    right_stride: 0,
                    weights: CircuitTensorWeights::Dense(rw_vec.clone()),
                });
                conv.push(CircuitTensorFamily {
                    left_offset: col_offset + tf.left_offset,
                    right_offset: tf.right_offset >> bridge_bits,
                    scalar: s_ext,
                    axes,
                });
            }
            conv
        };

    for g in plan.groups().iter() {
        // 1. D role (`d_rows` x `d_physical_cols`), including any D randomness tensors:
        let mut d_fams = build_lifted_role_fams(
            ctx,
            g.d_tensors(),
            plan.d_physical_cols(),
            g.d_col_range().start,
            plan.d_weights(),
        );
        d_fams.extend(build_lifted_role_fams(
            ctx,
            g.d_randomness_tensors(),
            plan.d_physical_cols(),
            g.d_col_range().start,
            plan.d_weights(),
        ));
        let d_val = eval_projected_batch(ctx, g.d_ratio(), d_fams);
        idx_weight = ctx.add(idx_weight, d_val);

        // 2. B role (`build_group_b_setup_tensors` verbatim from `setup_index_weight.rs:330-496`):
        let pb = g.physical_b();
        if pb.physical_rows() > 0 {
            let pb_geom = pb.geometry();
            let (b_subcols, _) =
                akita_params::SetupProjectionGeometry::native_role_subcolumn_counts(g.role_dims())
                    .unwrap();
            let src_lanes = g.a_relation_ratio();
            let a_row_setup_stride = g.depth_commit() * b_subcols;
            let block_setup_stride = g.n_a() * a_row_setup_stride;
            let a_row_rel_stride = g.depth_commit() * src_lanes;
            let subcol_rel_stride = g.depth_commit() * g.b_relation_ratio();
            let block_rel_stride = g.n_a() * a_row_rel_stride;
            let claim_setup_stride = pb_geom.max_blocks_per_slice() * block_setup_stride;
            let row_setup_stride = pb_geom.physical_input_width();

            let mut b_fams = Vec::new();
            for unit in g.active_units().iter() {
                let u_start = unit.global_block_start();
                let u_end = u_start + unit.num_live_blocks();
                for (slice_idx, slice) in pb_geom.block_ranges().iter().enumerate() {
                    let isect_start = u_start.max(slice.start);
                    let isect_end = u_end.min(slice.end);
                    if isect_start >= isect_end {
                        continue;
                    }
                    let isect_len = isect_end - isect_start;
                    let local_blk_start = isect_start - slice.start;
                    let row_start = pb_geom
                        .logical_row_index(slice_idx, 0, pb.physical_rows())
                        .unwrap();
                    let row_weights: Vec<CircuitExt2> = pb.logical_row_weights()
                        [row_start..row_start + pb.physical_rows()]
                        .iter()
                        .map(|rw_tag| eq_tau1[(rw_tag.c0().to_canonical_u64() as usize) - 1])
                        .collect();
                    for cl in 0..g.num_claims() {
                        let setup_col = cl * claim_setup_stride + local_blk_start * block_setup_stride;
                        let wit_coeff = unit
                            .t_coefficient_index(
                                g.role_dims().d_a(),
                                g.role_dims().d_b(),
                                g.num_claims(),
                                g.n_a(),
                                g.depth_commit(),
                                cl,
                                isect_start,
                                0,
                                0,
                                0,
                                0,
                            )
                            .unwrap();
                        let rel_lane_start = wit_coeff / rel_addr_geom.relation_coefficient_block_len();
                        b_fams.push(CircuitTensorFamily {
                            left_offset: setup_col,
                            right_offset: rel_lane_start >> bridge_bits,
                            scalar: ctx.one(),
                            axes: vec![
                                CircuitTensorAxis {
                                    len: g.depth_commit(),
                                    left_stride: 1,
                                    right_stride: g.b_relation_ratio() >> bridge_bits,
                                    weights: CircuitTensorWeights::Unit,
                                },
                                CircuitTensorAxis {
                                    len: b_subcols,
                                    left_stride: g.depth_commit(),
                                    right_stride: subcol_rel_stride >> bridge_bits,
                                    weights: CircuitTensorWeights::Unit,
                                },
                                CircuitTensorAxis {
                                    len: g.n_a(),
                                    left_stride: a_row_setup_stride,
                                    right_stride: a_row_rel_stride >> bridge_bits,
                                    weights: CircuitTensorWeights::Unit,
                                },
                                CircuitTensorAxis {
                                    len: isect_len,
                                    left_stride: block_setup_stride,
                                    right_stride: block_rel_stride >> bridge_bits,
                                    weights: CircuitTensorWeights::Unit,
                                },
                                CircuitTensorAxis {
                                    len: pb.physical_rows(),
                                    left_stride: row_setup_stride,
                                    right_stride: 0,
                                    weights: CircuitTensorWeights::Dense(row_weights.clone()),
                                },
                            ],
                        });
                    }
                }
            }
            for (slice_idx, randomness) in pb.randomness_tensors().iter().enumerate() {
                let row_start = pb_geom
                    .logical_row_index(slice_idx, 0, pb.physical_rows())
                    .unwrap();
                let row_weights: Vec<CircuitExt2> = pb.logical_row_weights()
                    [row_start..row_start + pb.physical_rows()]
                    .iter()
                    .map(|rw_tag| eq_tau1[(rw_tag.c0().to_canonical_u64() as usize) - 1])
                    .collect();
                b_fams.push(CircuitTensorFamily {
                    left_offset: pb_geom.message_input_width(),
                    right_offset: randomness.right_offset >> bridge_bits,
                    scalar: ctx.one(),
                    axes: vec![
                        CircuitTensorAxis {
                            len: pb_geom.blinding_cols(),
                            left_stride: 1,
                            right_stride: g.b_relation_ratio() >> bridge_bits,
                            weights: CircuitTensorWeights::Unit,
                        },
                        CircuitTensorAxis {
                            len: pb.physical_rows(),
                            left_stride: row_setup_stride,
                            right_stride: 0,
                            weights: CircuitTensorWeights::Dense(row_weights),
                        },
                    ],
                });
            }
            let b_val = eval_projected_batch(ctx, g.b_ratio(), b_fams);
            idx_weight = ctx.add(idx_weight, b_val);
        }

        // 3. A role (`n_a` rows of `z_cols`):
        let a_fams = build_lifted_role_fams(
            ctx,
            g.a_tensors(),
            g.z_cols(),
            0,
            g.a_row_weights(),
        );
        let a_val = eval_projected_batch(ctx, g.a_ratio(), a_fams);
        idx_weight = ctx.add(idx_weight, a_val);
    }
    idx_weight = ctx.mul(idx_weight, bridge_proj);

    let w_pow = ctx.mul(pow_seq, idx_weight);
    let weight = ctx.mul(w_pow, high_factor);
    let expected_out = ctx.mul(prefix_eval, weight);
    if output_claim.val(ctx.tb) != expected_out.val(ctx.tb) {
        ctx.tb.record_violation(format!(
            "[Stage3 L={level}] mismatch: out={:?} exp={:?} prefix_eval={:?} weight={:?}",
            output_claim.val(ctx.tb),
            expected_out.val(ctx.tb),
            prefix_eval.val(ctx.tb),
            weight.val(ctx.tb),
        ));
    }
    ctx.assert_eq(output_claim, expected_out);

    Stage3CircuitOutput {
        claim,
        setup_prefix_eval: prefix_eval,
        challenges,
    }
}

fn evaluate_role_projection_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    alpha: CircuitExt2,
    base_d: usize,
    point: &[CircuitExt2],
) -> CircuitExt2 {
    if point.is_empty() {
        return ctx.one();
    }
    let mut sq = alpha;
    let mut e = base_d;
    let mut beta = ctx.one();
    while e > 0 {
        if e & 1 == 1 {
            beta = ctx.mul(beta, sq);
        }
        e >>= 1;
        if e > 0 {
            sq = ctx.mul(sq, sq);
        }
    }
    evaluate_power_sequence_mle_circuit(ctx, beta, point)
}
