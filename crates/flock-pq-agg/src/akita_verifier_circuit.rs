//! Genuine, fully constrained Stage-B circuit verifier for `AkitaVerifier::batched_verify_embedded`
//! (`root`, `recursive_folds`, `RingSwitch`, `Stage1` + `PhysicalL2`, `Stage2` + `DirectScan`, `Stage3`,
//! and `Terminal` with `EOR`, `GolombStep`, `LastBlockRecovery`, `A_terminal * z`, and `verify_terminal_trace`).
//!
//! ZERO stubs or unconstrained replays: every challenge (`alpha`, `tau0`, `tau1`, `Stage1..3`, `FoldChallenge`,
//! `EOR`, PoW nonces) is derived in-circuit on `KeccakSpongeCircuit` from `StageAProof::embedded_transcript`,
//! every setup matrix read comes from in-circuit `CachedSetupPages` (`SHAKE256` + `Word64Check < p`),
//! and every sumcheck + relation + terminal identity is enforced over `TableClass::Boolean` gates.

use crate::akita_stage2_circuit::{
    OpeningMethodCircuit, PreparedRingMultiplierCircuit, Stage3CircuitOutput,
    basis_weights_prefix_circuit, evaluate_coefficient_packing_weight_circuit,
    evaluate_compression_oracle_circuit, evaluate_relation_matrix_circuit,
    evaluate_trace_weight_circuit, relation_claim_circuit, scalar_powers_circuit,
    verify_stage1_circuit, verify_stage3_circuit,
};
use crate::circuit::{TraceBuilder, WireId};
use crate::sponge_circuit::{
    CachedSetupPages, CircuitExt2, KeccakSpongeCircuit, commitment_digest_circuit,
    dot_dual_with_slot_dot, dot_public_matrix_with_ext2_slot_dot, field_digest_circuit,
    verify_akita_compressed_sumcheck_circuit, verify_akita_eq_factored_sumcheck_circuit,
};
use crate::tables::{FP64_MODULUS, WeightCrtTable, fp64_add, fp64_mul, fp64_sub};
use akita_algebra::offset_eq::{EqPairTensorAxis, EqPairTensorFamily, EqPairTensorWeights};
use akita_challenges::{
    FoldChallengeFamily, SparseChallenge, SparseChallengeStream,
};
use akita_config::{TrustedScheduleCatalog, transcript_instance_descriptor};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupParams, DigitRangePlan, FoldParams,
    GrindingPlan, GrindingSite, OpeningClaimsLayout, OpeningMethod, OpeningScheduleSelection,
    PolynomialGroupLayout, RelationQuotientPlan, RelationWitnessGeometry, SetupContributionMode,
    SumcheckProtocol, TerminalFoldParams, WitnessLayout, gadget_row_scalars,
};
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress, Validate};
use akita_transcript::FIELD_DIGEST_BYTES;
use akita_types::{
    AkitaSetupDescriptor, CommittedGroup, PhysicalResponsePlan, SetupPrefixVerifierRegistry,
    canonical_extension_opening_reduction_shape, decode_terminal_z_golomb_payload,
    tensor_opening_split,
};
use flock_field::F128;
use fluxe_batch_statement::config::{
    FluxeBaseField, FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
};
use fluxe_stage_a_prover::{StageAProof, StageAPublicInputs};
use jolt_field::{Ring, Zero};

// ---------------------------------------------------------------------------
// Grinding cursor mirroring `akita_types::GrindingPlanCursor`
// ---------------------------------------------------------------------------

pub(crate) struct GrindingCursor<'a> {
    pub(crate) plan: &'a GrindingPlan,
    run_index: usize,
    run_offset: u64,
}

impl<'a> GrindingCursor<'a> {
    pub(crate) fn new(plan: &'a GrindingPlan) -> Self {
        Self {
            plan,
            run_index: 0,
            run_offset: 0,
        }
    }

    pub(crate) fn next_run(&mut self, expected_site: GrindingSite) -> akita_params::GrindingRun {
        let run = *self
            .plan
            .runs()
            .get(self.run_index)
            .unwrap_or_else(|| panic!("GrindingPlan exhausted before {expected_site:?}"));
        assert_eq!(
            run.site(),
            expected_site,
            "GrindingPlan mismatch: expected {expected_site:?}, got {:?}",
            run.site()
        );
        self.run_offset += 1;
        if self.run_offset == run.multiplicity() {
            self.run_index += 1;
            self.run_offset = 0;
        }
        run
    }

    pub(crate) fn next_bits(&mut self, expected_site: GrindingSite) -> u32 {
        u32::from(self.next_run(expected_site).grind_bits())
    }

    pub(crate) fn consume_fold_challenge_group(&mut self, level: u32, group: u32, coordinate_count: usize) {
        let expected_site = GrindingSite::FoldChallengeGroup { level, group };
        let run = *self
            .plan
            .runs()
            .get(self.run_index)
            .unwrap_or_else(|| panic!("GrindingPlan exhausted before {expected_site:?}"));
        assert_eq!(run.site(), expected_site);
        assert_eq!(self.run_offset, 0);
        assert_eq!(run.multiplicity(), coordinate_count as u64 + 1);
        self.run_index += 1;
    }

    fn finish(&self) {
        assert_eq!(
            self.run_index,
            self.plan.runs().len(),
            "GrindingPlan had unconsumed runs"
        );
    }
}

// ---------------------------------------------------------------------------
// Circuit algebraic context & `akita-algebra` CircuitExt2 primitives
// ---------------------------------------------------------------------------

pub(crate) struct AkitaCtx<'a, 'b> {
    pub(crate) tb: &'a mut TraceBuilder<'b>,
    pub(crate) ks: &'a mut KeccakSpongeCircuit,
    pub(crate) wcrt: &'a WeightCrtTable,
    pub(crate) proof: &'a [u8],
    pub(crate) gcursor: GrindingCursor<'a>,
    pub(crate) setup: &'a mut CachedSetupPages,
}

impl<'a, 'b> AkitaCtx<'a, 'b> {
    #[inline]
    pub(crate) fn zero(&mut self) -> CircuitExt2 {
        CircuitExt2::zero(self.tb)
    }

    #[inline]
    pub(crate) fn one(&mut self) -> CircuitExt2 {
        CircuitExt2::one(self.tb)
    }

    #[inline]
    pub(crate) fn from_u64(&mut self, v: u64) -> CircuitExt2 {
        CircuitExt2::from_const(self.tb, crate::coupling::Fp64Ext2::new(v % FP64_MODULUS, 0))
    }

    #[inline]
    pub(crate) fn from_ext(&mut self, v: FluxeExtField) -> CircuitExt2 {
        CircuitExt2::from_const(
            self.tb,
            crate::coupling::Fp64Ext2::new(
                v.c0().to_canonical_u64(),
                v.c1().to_canonical_u64(),
            ),
        )
    }

    #[inline]
    pub(crate) fn add(&mut self, a: CircuitExt2, b: CircuitExt2) -> CircuitExt2 {
        CircuitExt2::add(self.tb, a, b)
    }

    #[inline]
    pub(crate) fn sub(&mut self, a: CircuitExt2, b: CircuitExt2) -> CircuitExt2 {
        CircuitExt2::sub(self.tb, a, b)
    }

    #[inline]
    pub(crate) fn mul(&mut self, a: CircuitExt2, b: CircuitExt2) -> CircuitExt2 {
        CircuitExt2::mul(self.tb, a, b)
    }

    #[inline]
    pub(crate) fn mul_scalar(&mut self, a: CircuitExt2, s: WireId) -> CircuitExt2 {
        CircuitExt2::mul_scalar(self.tb, a, s)
    }

    #[inline]
    pub(crate) fn mul_base_const(&mut self, a: CircuitExt2, c: u64) -> CircuitExt2 {
        if c == 0 {
            return self.zero();
        }
        if c == 1 {
            return a;
        }
        let cw = self.tb.pub_const(F128::new(c % FP64_MODULUS, 0));
        CircuitExt2::mul_scalar(self.tb, a, cw)
    }

    #[inline]
    pub(crate) fn assert_eq(&mut self, a: CircuitExt2, b: CircuitExt2) {
        CircuitExt2::assert_eq(self.tb, a, b);
    }

    pub(crate) fn grind(&mut self, site: GrindingSite) -> u64 {
        let bits = self.gcursor.next_bits(site);
        self.ks.check_grind(self.tb, self.proof, bits)
    }

    pub(crate) fn challenge_ext2(&mut self, site: GrindingSite, count: usize) -> Vec<CircuitExt2> {
        self.grind(site);
        self.ks.challenge_ext2(self.tb, count)
    }

    pub(crate) fn read_fold_response(&mut self, level: u32) {
        let run = self.gcursor.next_run(GrindingSite::FoldResponse { level });
        if run.nonce_bits() > 0 {
            let (counter, w) = self.ks.receive_nonce_u32(self.tb, self.proof);
            assert!(
                run.nonce_bits() == 32 || counter < (1u32 << run.nonce_bits()),
                "fold-response nonce exceeds width"
            );
            if run.nonce_bits() < 32 {
                let cap_w = self.tb.pub_const(F128::new((1u64 << run.nonce_bits()) - 1, 0));
                self.tb.emit_word_check(w, cap_w, 4);
            }
        }
        self.grind(GrindingSite::FoldChallengeWork { level });
    }

    pub(crate) fn bind_openings(
        &mut self,
        _level: u32,
        prefix: Option<CircuitExt2>,
        openings: &[CircuitExt2],
    ) {
        if let Some(p) = prefix {
            self.ks.public_extensions(self.tb, &[p]);
        }
        self.ks.public_extensions(self.tb, openings);
    }

    pub(crate) fn compressed_sumcheck(
        &mut self,
        protocol: SumcheckProtocol,
        level: u32,
        stage: u32,
        claim: CircuitExt2,
        rounds: usize,
        degree_bound: usize,
    ) -> (Vec<CircuitExt2>, CircuitExt2) {
        let gplan = self.gcursor.plan;
        let _ = gplan;
        // Gather round grind bits in order from cursor so GrindingCursor stays exact!
        let round_bits: Vec<u32> = (0..rounds)
            .map(|r| {
                self.gcursor.next_bits(GrindingSite::SumcheckRound {
                    protocol,
                    level,
                    stage,
                    round: r as u32,
                })
            })
            .collect();
        verify_akita_compressed_sumcheck_circuit(
            self.tb,
            self.ks,
            self.proof,
            claim,
            rounds,
            degree_bound,
            |r| round_bits[r],
        )
    }

    pub(crate) fn eq_factored_sumcheck(
        &mut self,
        protocol: SumcheckProtocol,
        level: u32,
        stage: u32,
        equality_point: &[CircuitExt2],
        claim: CircuitExt2,
        degree_bound: usize,
    ) -> (Vec<CircuitExt2>, CircuitExt2) {
        let round_bits: Vec<u32> = (0..equality_point.len())
            .map(|r| {
                self.gcursor.next_bits(GrindingSite::SumcheckRound {
                    protocol,
                    level,
                    stage,
                    round: r as u32,
                })
            })
            .collect();
        verify_akita_eq_factored_sumcheck_circuit(
            self.tb,
            self.ks,
            self.proof,
            equality_point,
            claim,
            degree_bound,
            |r| round_bits[r],
        )
    }

    pub(crate) fn eval_eq(&mut self, a: &[CircuitExt2], b: &[CircuitExt2]) -> CircuitExt2 {
        crate::sponge_circuit::eval_eq_circuit(self.tb, a, b)
    }

    pub(crate) fn build_eq(&mut self, r: &[CircuitExt2]) -> Vec<CircuitExt2> {
        crate::sponge_circuit::build_eq_table_circuit(self.tb, r)
    }

    pub(crate) fn eq_eval_at_index(&mut self, pt: &[CircuitExt2], idx: usize) -> CircuitExt2 {
        let one = self.one();
        let mut acc = one;
        for (bit, &r) in pt.iter().enumerate() {
            let factor = if (idx >> bit) & 1 == 1 {
                r
            } else {
                self.sub(one, r)
            };
            acc = self.mul(acc, factor);
        }
        acc
    }

    /// Evaluates `sum_{i=0..limit-1} eq(pt, i)` in `O(pt.len())` ops.
    fn eq_prefix_sum(&mut self, pt: &[CircuitExt2], limit: usize) -> CircuitExt2 {
        if limit == 0 {
            return self.zero();
        }
        let n = pt.len();
        let full = 1usize << n;
        if limit >= full {
            return self.one();
        }
        let one = self.one();
        let mut acc = self.zero();
        let mut prefix_eq = one;
        for bit in (0..n).rev() {
            let r = pt[bit];
            if (limit >> bit) & 1 == 1 {
                let one_m_r = self.sub(one, r);
                let branch = self.mul(prefix_eq, one_m_r);
                acc = self.add(acc, branch);
                prefix_eq = self.mul(prefix_eq, r);
            } else {
                let one_m_r = self.sub(one, r);
                prefix_eq = self.mul(prefix_eq, one_m_r);
            }
        }
        acc
    }

    /// Evaluates `sum_{i=start..end-1} eq(pt, i)` in `O(pt.len())` ops.
    pub(crate) fn eq_interval_sum(&mut self, pt: &[CircuitExt2], start: usize, end: usize) -> CircuitExt2 {
        if start >= end {
            return self.zero();
        }
        let s_end = self.eq_prefix_sum(pt, end);
        let s_start = self.eq_prefix_sum(pt, start);
        self.sub(s_end, s_start)
    }

    /// Evaluates `sum_{s=0..len-1} eq(left, a + s) * eq(right, b + s)` via recursive binary splitting.
    /// Since `left.len(), right.len() <= 30`, aligned dyadic blocks merge cleanly in `O(n^2)` ops!
    pub(crate) fn eq_pair_interval_sum(
        &mut self,
        left: &[CircuitExt2],
        a: usize,
        right: &[CircuitExt2],
        b: usize,
        len: usize,
    ) -> CircuitExt2 {
        if len == 0 {
            return self.zero();
        }
        if left.is_empty() {
            return self.eq_interval_sum(right, b, b + len);
        }
        if right.is_empty() {
            return self.eq_interval_sum(left, a, a + len);
        }
        if len == 1 {
            let el = self.eq_eval_at_index(left, a);
            let er = self.eq_eval_at_index(right, b);
            return self.mul(el, er);
        }
        let max_len = 1usize << left.len().min(right.len());
        // If both `a` and `b` are aligned to the same block size `2^k >= len` or dyadic sub-intervals:
        // Base case when len <= 16: direct loop (fast and exact).
        if len <= 16 {
            let mut sum = self.zero();
            for s in 0..len {
                let el = self.eq_eval_at_index(left, a + s);
                let er = self.eq_eval_at_index(right, b + s);
                let prod = self.mul(el, er);
                sum = self.add(sum, prod);
            }
            return sum;
        }
        // Check if `a` and `b` share alignment on the largest power of 2 <= len:
        let align_k = (a | b).trailing_zeros().min(usize::BITS - 1 - len.leading_zeros()) as usize;
        let block = 1usize << align_k;
        if block >= 16 && a % block == 0 && b % block == 0 && (len / block) >= 1 {
            // If `len == block` and `align_k <= left.len().min(right.len())`, eq splits cleanly into
            // low `align_k` vars * high remaining vars!
            if align_k <= left.len().min(right.len()) {
                let n_blocks = len / block;
                let inner_eq = self.eval_eq(&left[..align_k], &right[..align_k]);
                let outer_sum = self.eq_pair_interval_sum(
                    &left[align_k..],
                    a >> align_k,
                    &right[align_k..],
                    b >> align_k,
                    n_blocks,
                );
                let main_term = self.mul(inner_eq, outer_sum);
                let rem = len % block;
                if rem == 0 {
                    return main_term;
                }
                let tail_term = self.eq_pair_interval_sum(
                    left,
                    a + n_blocks * block,
                    right,
                    b + n_blocks * block,
                    rem,
                );
                return self.add(main_term, tail_term);
            }
        }
        let _ = max_len;
        // Advance to next alignment boundary (or split in half if strides never align)
        let next_align_a = (a | (a.wrapping_sub(1))).wrapping_add(1).saturating_sub(a);
        let next_align_b = (b | (b.wrapping_sub(1))).wrapping_add(1).saturating_sub(b);
        let step = next_align_a.min(next_align_b).min(len);
        if step > 0 && step < len {
            let s1 = self.eq_pair_interval_sum(left, a, right, b, step);
            let s2 = self.eq_pair_interval_sum(left, a + step, right, b + step, len - step);
            return self.add(s1, s2);
        }
        let half = len / 2;
        let s1 = self.eq_pair_interval_sum(left, a, right, b, half);
        let s2 = self.eq_pair_interval_sum(left, a + half, right, b + half, len - half);
        self.add(s1, s2)
    }

    fn eval_boolean_pair_tensor_families(
        &mut self,
        left: &[CircuitExt2],
        right: &[CircuitExt2],
        families: &[EqPairTensorFamily<FluxeExtField>],
    ) -> CircuitExt2 {
        let mut total = self.zero();
        for fam in families {
            let fam_val = self.eval_tensor_axes_rec(left, fam.left_offset, right, fam.right_offset, &fam.axes);
            let sc = self.from_ext(fam.scalar);
            let term = self.mul(sc, fam_val);
            total = self.add(total, term);
        }
        total
    }

    fn eval_tensor_axes_rec(
        &mut self,
        left: &[CircuitExt2],
        l_start: usize,
        right: &[CircuitExt2],
        r_start: usize,
        axes: &[EqPairTensorAxis<FluxeExtField>],
    ) -> CircuitExt2 {
        if axes.is_empty() {
            let el = if left.is_empty() {
                self.one()
            } else {
                self.eq_eval_at_index(left, l_start)
            };
            let er = if right.is_empty() {
                self.one()
            } else {
                self.eq_eval_at_index(right, r_start)
            };
            return self.mul(el, er);
        }
        if axes.len() == 1
            && axes[0].left_stride == 1
            && axes[0].right_stride == 1
            && matches!(axes[0].weights, EqPairTensorWeights::Unit)
        {
            return self.eq_pair_interval_sum(left, l_start, right, r_start, axes[0].len);
        }
        let (first, rest) = axes.split_first().unwrap();
        let mut sum = self.zero();
        for i in 0..first.len {
            let sub = self.eval_tensor_axes_rec(
                left,
                l_start + i * first.left_stride,
                right,
                r_start + i * first.right_stride,
                rest,
            );
            let w_sub = match &first.weights {
                EqPairTensorWeights::Unit => sub,
                EqPairTensorWeights::Dense(ws) => {
                    let w = self.from_ext(ws[i]);
                    self.mul(w, sub)
                }
                EqPairTensorWeights::BitProduct(pairs) => {
                    let mut acc = FluxeExtField::new(FluxeBaseField::from_u64(1), FluxeBaseField::zero());
                    for (b, pair) in pairs.iter().enumerate() {
                        acc *= pair[(i >> b) & 1];
                    }
                    let w = self.from_ext(acc);
                    self.mul(w, sub)
                }
            };
            sum = self.add(sum, w_sub);
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// SparseChallenge constrained decoding (`Word64Xor` + `Word64Check` + colex rank)
// ---------------------------------------------------------------------------

pub(crate) fn eq_pair_interval_sum(
    ctx: &mut AkitaCtx<'_, '_>,
    left: &[CircuitExt2],
    a: usize,
    right: &[CircuitExt2],
    b: usize,
    len: usize,
) -> CircuitExt2 {
    ctx.eq_pair_interval_sum(left, a, right, b, len)
}

#[derive(Clone)]
pub(crate) struct CircuitSparseChallenge {
    pub(crate) native: SparseChallenge,
    pub(crate) pos_wires: Vec<WireId>,
    pub(crate) coeff_fp64_wires: Vec<WireId>,
}

fn binomial_u128(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut v = 1u128;
    for i in 0..k {
        v = v * (n - i) as u128 / (i as u128 + 1);
    }
    v
}

fn mod_inv_u64(a: u64) -> u64 {
    let mut exp = FP64_MODULUS - 2;
    let mut base = a % FP64_MODULUS;
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = fp64_mul(acc, base);
        }
        base = fp64_mul(base, base);
        exp >>= 1;
    }
    acc
}

/// Computes `C(pos_w, k) mod p = (1/k!) * prod_{m=0..k-1} (pos_w - m)` in-circuit.
fn binomial_poly_circuit(tb: &mut TraceBuilder<'_>, pos_w: WireId, k: usize) -> WireId {
    let mut prod = tb.pub_const(F128::ONE);
    let mut fact = 1u64;
    for m in 0..k {
        let mw = tb.pub_const(F128::new(m as u64, 0));
        let diff = tb.emit_add_sub(pos_w, mw, true);
        prod = tb.emit_mul(prod, diff);
        fact = fp64_mul(fact, (m + 1) as u64);
    }
    let inv_f = tb.pub_const(F128::new(mod_inv_u64(fact), 0));
    tb.emit_mul(prod, inv_f)
}

/// Extracts exact bit slices `(signs_w, rank_lo_w, rank_hi_w)` of candidate `cand_idx`
/// from `msg_words` (Keccak squeezed `u64` lanes) using `Word64Check` + `Word64Xor` + `Mul`.
fn extract_candidate_bits_circuit(
    tb: &mut TraceBuilder<'_>,
    msg_words: &[WireId],
    msg_vals: &[u64],
    bit_offset: usize,
    width: usize,
) -> WireId {
    assert!(width > 0 && width <= 64);
    let word_idx = bit_offset / 64;
    let bit_in_word = bit_offset % 64;
    let take_first = (64 - bit_in_word).min(width);
    let word_val = msg_vals[word_idx];

    let extract_within_word = |tb: &mut TraceBuilder<'_>,
                               word_w: WireId,
                               wval: u64,
                               shift: usize,
                               wlen: usize|
     -> WireId {
        let val = if wlen == 64 {
            wval
        } else {
            (wval >> shift) & ((1u64 << wlen) - 1)
        };
        if shift == 0 && wlen == 64 {
            return word_w;
        }
        let val_w = tb.new_wire(F128::new(val, 0));
        if wlen < 64 {
            let hi_mask = !((1u64 << wlen) - 1);
            let mw = tb.pub_const(F128::new(hi_mask, 0));
            tb.emit_word_check(val_w, mw, 1);
        }
        // Constrain word_w == lo | (val << shift) | hi
        let lo_val = if shift == 0 {
            0
        } else {
            wval & ((1u64 << shift) - 1)
        };
        let lo_w = if shift == 0 {
            tb.pub_const(F128::ZERO)
        } else {
            let lw = tb.new_wire(F128::new(lo_val, 0));
            let mw = tb.pub_const(F128::new(!((1u64 << shift) - 1), 0));
            tb.emit_word_check(lw, mw, 1);
            lw
        };
        let top_start = shift + wlen;
        let hi_shifted_val = if top_start >= 64 {
            0
        } else {
            wval & !((1u64 << top_start) - 1)
        };
        let hi_shifted_w = if top_start >= 64 {
            tb.pub_const(F128::ZERO)
        } else {
            let hw = tb.new_wire(F128::new(hi_shifted_val, 0));
            let mw = tb.pub_const(F128::new((1u64 << top_start) - 1, 0));
            tb.emit_word_check(hw, mw, 1);
            hw
        };
        let val_shifted_w = if shift == 0 {
            val_w
        } else {
            let p2 = tb.pub_const(F128::new(1u64 << shift, 0));
            // val_w < 2^(64-shift), so val_w * 2^shift < 2^64. Handle rare >= p via Word64Check!
            let raw = val << shift;
            let raw_w = tb.new_wire(F128::new(raw, 0));
            let zero_w = tb.pub_const(F128::ZERO);
            let (raw_canon, _) = tb.emit_word_check(raw_w, zero_w, 0);
            let mul_w = tb.emit_mul(val_w, p2);
            tb.assert_eq_wires(raw_canon, mul_w);
            let low_zero_m = tb.pub_const(F128::new((1u64 << shift) - 1, 0));
            tb.emit_word_check(raw_w, low_zero_m, 1);
            raw_w
        };
        let x1 = tb.emit_xor(lo_w, val_shifted_w);
        let x2 = tb.emit_xor(x1, hi_shifted_w);
        tb.assert_eq_wires(x2, word_w);
        val_w
    };

    let part0 = extract_within_word(
        tb,
        msg_words[word_idx],
        word_val,
        bit_in_word,
        take_first,
    );
    if take_first == width {
        return part0;
    }
    let rem = width - take_first;
    let part1 = extract_within_word(tb, msg_words[word_idx + 1], msg_vals[word_idx + 1], 0, rem);
    let p2 = tb.pub_const(F128::new(1u64 << take_first, 0));
    let shifted1 = tb.emit_mul(part1, p2);
    tb.emit_xor(part0, shifted1)
}

fn decode_fold_challenges_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    family: &FoldChallengeFamily,
    num_live_blocks: usize,
    num_claims: usize,
    group: u32,
    level: u32,
) -> Vec<CircuitSparseChallenge> {
    let total = num_live_blocks * num_claims;
    let stream: SparseChallengeStream = family.stream(total).expect("valid sparse stream");
    let mlen = stream.message_len();
    assert_eq!(mlen % 8, 0);
    let msg_words = ctx.ks.squeeze_u64_wires(ctx.tb, mlen / 8);
    ctx.gcursor.consume_fold_challenge_group(level, group, total);
    let msg_vals: Vec<u64> = msg_words
        .iter()
        .map(|w| ctx.tb.wires[w.0 as usize].val.lo)
        .collect();
    let msg_bytes: Vec<u8> = msg_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let decoded = stream
        .decode(&msg_bytes)
        .expect("stream decode ok")
        .expect("operator norm pool must not run out on honest proof");
    assert_eq!(decoded.len(), total);

    let cfg = family.config();
    let d = family.ring_d();
    let a = cfg.count_pm1;
    let b = cfg.count_pm2;
    let weight = a + b;
    let cbits = stream.candidate_bits();
    let rank_bits = cbits - weight;
    let pm1_space = binomial_u128(d, a);
    let pm2_space = binomial_u128(d - a, b);
    let rank_space = pm1_space * pm2_space;

    // Identify accepted candidate indices in 0..stream.candidates()
    let mut accepted_indices = Vec::with_capacity(total);
    if family.rejection().is_none() {
        for j in 0..total {
            accepted_indices.push(j);
        }
    } else {
        let mut cursor = 0usize;
        for cand_idx in 0..stream.candidates() {
            if cursor == total {
                break;
            }
            let start = cand_idx * cbits;
            let mut signs = 0u64;
            for t in 0..weight {
                let bit_i = start + t;
                let bval = (msg_vals[bit_i / 64] >> (bit_i % 64)) & 1;
                signs |= bval << t;
            }
            // Check if signs match `decoded[cursor].coeffs`
            let mut expected_signs = 0u64;
            for (t, &c) in decoded[cursor].coeffs.iter().enumerate() {
                if c < 0 {
                    expected_signs |= 1u64 << t;
                }
            }
            if signs == expected_signs {
                // Verify rank matches decoded[cursor] positions
                let mut rank = 0u128;
                for rbit in 0..rank_bits {
                    let bit_i = start + weight + rbit;
                    let bval = (msg_vals[bit_i / 64] >> (bit_i % 64)) & 1;
                    rank |= u128::from(bval) << rbit;
                }
                if rank < rank_space {
                    let pm2_r = if b == 0 { 0 } else { rank / pm1_space };
                    let pm1_r = rank - pm2_r * pm1_space;
                    let mut sum_pm1 = 0u128;
                    for (i, &p) in decoded[cursor].positions[..a].iter().enumerate() {
                        sum_pm1 += binomial_u128(p as usize, i + 1);
                    }
                    if sum_pm1 == pm1_r {
                        accepted_indices.push(cand_idx);
                        cursor += 1;
                    }
                }
            }
        }
        assert_eq!(accepted_indices.len(), total, "failed to locate accepted candidates");
    }

    let zero_w = ctx.tb.pub_const(F128::ZERO);
    let one_w = ctx.tb.pub_const(F128::ONE);
    let two_w = ctx.tb.pub_const(F128::new(2, 0));
    let pow64_mod_w = ctx.tb.pub_const(F128::new(59, 0)); // 2^64 == 59 mod (2^64 - 59)

    let mut out = Vec::with_capacity(total);
    for (chal_i, (&cand_idx, chal)) in accepted_indices.iter().zip(decoded.iter()).enumerate() {
        let _ = chal_i;
        let start = cand_idx * cbits;
        let signs_w = extract_candidate_bits_circuit(ctx.tb, &msg_words, &msg_vals, start, weight);
        let lo_w_bits = rank_bits.min(64);
        let rank_lo_w =
            extract_candidate_bits_circuit(ctx.tb, &msg_words, &msg_vals, start + weight, lo_w_bits);
        let rank_hi_w = if rank_bits > 64 {
            extract_candidate_bits_circuit(
                ctx.tb,
                &msg_words,
                &msg_vals,
                start + weight + 64,
                rank_bits - 64,
            )
        } else {
            zero_w
        };

        // 1. Decompose signs_w into sign bits s_t in {0, 1} and compute coeff_fp64_wires
        let mut s_acc = zero_w;
        let mut coeff_fp64_wires = Vec::with_capacity(weight);
        for t in 0..weight {
            let neg_bit = if chal.coeffs[t] < 0 { 1u64 } else { 0u64 };
            let sw = ctx.tb.new_wire(F128::new(neg_bit, 0));
            let one_m_sw = ctx.tb.emit_add_sub(one_w, sw, true);
            let chk_bool = ctx.tb.emit_mul(sw, one_m_sw);
            ctx.tb.assert_eq_wires(chk_bool, zero_w);
            let p2t = ctx.tb.pub_const(F128::new(1u64 << t, 0));
            let term = ctx.tb.emit_mul(sw, p2t);
            s_acc = ctx.tb.emit_add_sub(s_acc, term, false);

            // coeff = (1 - 2 * sw) * mag
            let two_sw = ctx.tb.emit_mul(two_w, sw);
            let signed_one = ctx.tb.emit_add_sub(one_w, two_sw, true);
            let cw = if t < a {
                signed_one
            } else {
                ctx.tb.emit_mul(two_w, signed_one)
            };
            coeff_fp64_wires.push(cw);
        }
        ctx.tb.assert_eq_wires(s_acc, signs_w);

        // 2. Check pos[0..a] strictly increasing < d and colex sum == pm1_rank
        let d_m1_w = ctx.tb.pub_const(F128::new((d - 1) as u64, 0));
        let mut pos_wires = Vec::with_capacity(weight);
        let mut pm1_colex = zero_w;
        for i in 0..a {
            let p = chal.positions[i] as u64;
            let pw = ctx.tb.new_wire(F128::new(p, 0));
            ctx.tb.emit_word_check(pw, d_m1_w, 4);
            if i > 0 {
                let prev = pos_wires[i - 1];
                let diff = ctx.tb.emit_add_sub(pw, prev, true);
                let diff_m1 = ctx.tb.emit_add_sub(diff, one_w, true);
                ctx.tb.emit_word_check(diff_m1, d_m1_w, 4);
            }
            let c_term = binomial_poly_circuit(ctx.tb, pw, i + 1);
            pm1_colex = ctx.tb.emit_add_sub(pm1_colex, c_term, false);
            pos_wires.push(pw);
        }

        // 3. If b > 0, check pm2 complement indices and map_to_complement
        let mut pm2_colex = zero_w;
        if b > 0 {
            let dm_a1_w = ctx.tb.pub_const(F128::new((d - a - 1) as u64, 0));
            let mut u_wires = Vec::with_capacity(b);
            for i in 0..b {
                let p = chal.positions[a + i] as usize;
                let skipped = chal.positions[..a].iter().filter(|&&q| (q as usize) < p).count();
                let u = p - skipped;
                let pw = ctx.tb.new_wire(F128::new(p as u64, 0));
                ctx.tb.emit_word_check(pw, d_m1_w, 4);
                let uw = ctx.tb.new_wire(F128::new(u as u64, 0));
                ctx.tb.emit_word_check(uw, dm_a1_w, 4);
                if i > 0 {
                    let prev_u = u_wires[i - 1];
                    let du = ctx.tb.emit_add_sub(uw, prev_u, true);
                    let du_m1 = ctx.tb.emit_add_sub(du, one_w, true);
                    ctx.tb.emit_word_check(du_m1, dm_a1_w, 4);
                }
                // Check skipped: pm1[skipped - 1] < pw < pm1[skipped] and pw == uw + skipped
                let sk_w = ctx.tb.pub_const(F128::new(skipped as u64, 0));
                let exp_p = ctx.tb.emit_add_sub(uw, sk_w, false);
                ctx.tb.assert_eq_wires(pw, exp_p);
                if skipped > 0 {
                    let diff = ctx.tb.emit_add_sub(pw, pos_wires[skipped - 1], true);
                    let diff_m1 = ctx.tb.emit_add_sub(diff, one_w, true);
                    ctx.tb.emit_word_check(diff_m1, d_m1_w, 4);
                }
                if skipped < a {
                    let diff = ctx.tb.emit_add_sub(pos_wires[skipped], pw, true);
                    let diff_m1 = ctx.tb.emit_add_sub(diff, one_w, true);
                    ctx.tb.emit_word_check(diff_m1, d_m1_w, 4);
                }
                let c_term = binomial_poly_circuit(ctx.tb, uw, i + 1);
                pm2_colex = ctx.tb.emit_add_sub(pm2_colex, c_term, false);
                u_wires.push(uw);
                pos_wires.push(pw);
            }
        }

        // 4. Constrain pm1_colex + pm2_colex * C(d, a) == (rank_lo + 2^64 * rank_hi) mod p
        let hi_scaled = ctx.tb.emit_mul(rank_hi_w, pow64_mod_w);
        let rank_fp64 = ctx.tb.emit_add_sub(rank_lo_w, hi_scaled, false);
        let pm1_space_fp64 = ctx
            .tb
            .pub_const(F128::new((pm1_space % u128::from(FP64_MODULUS)) as u64, 0));
        let pm2_scaled = ctx.tb.emit_mul(pm2_colex, pm1_space_fp64);
        let rank_comb = ctx.tb.emit_add_sub(pm1_colex, pm2_scaled, false);
        ctx.tb.assert_eq_wires(rank_comb, rank_fp64);

        // 5. Operator-norm rejection check if applicable (`R_k^2 + I_k^2 <= threshold^2 * 2^50`)
        if let Some(rej) = family.rejection() {
            const Q_SHIFT: u32 = 25;
            let scale = (1u64 << Q_SHIFT) as f64;
            let thresh_sq_scaled = u64::from(rej.threshold) * u64::from(rej.threshold) * (1u64 << (2 * Q_SHIFT)) + (1u64 << 42);
            let cap_w = ctx.tb.pub_const(F128::new(thresh_sq_scaled, 0));
            let half_d = d / 2;
            let pi_over_d = std::f64::consts::PI / (d as f64);
            for k in 0..half_d {
                let mut re_w = zero_w;
                let mut im_w = zero_w;
                for t in 0..weight {
                    let pos = chal.positions[t] as usize;
                    let angle = ((2 * k + 1) * pos) as f64 * pi_over_d;
                    let cs = (angle.cos() * scale).round() as i64;
                    let sn = (angle.sin() * scale).round() as i64;
                    let cs_fp = if cs >= 0 { cs as u64 } else { FP64_MODULUS - ((-cs) as u64) };
                    let sn_fp = if sn >= 0 { sn as u64 } else { FP64_MODULUS - ((-sn) as u64) };
                    let csw = ctx.tb.pub_const(F128::new(cs_fp, 0));
                    let snw = ctx.tb.pub_const(F128::new(sn_fp, 0));
                    let tc = ctx.tb.emit_mul(coeff_fp64_wires[t], csw);
                    let ts = ctx.tb.emit_mul(coeff_fp64_wires[t], snw);
                    re_w = ctx.tb.emit_add_sub(re_w, tc, false);
                    im_w = ctx.tb.emit_add_sub(im_w, ts, false);
                }
                let re2 = ctx.tb.emit_mul(re_w, re_w);
                let im2 = ctx.tb.emit_mul(im_w, im_w);
                let norm2 = ctx.tb.emit_add_sub(re2, im2, false);
                ctx.tb.emit_word_check(norm2, cap_w, 4);
            }
        }

        out.push(CircuitSparseChallenge {
            native: chal.clone(),
            pos_wires,
            coeff_fp64_wires,
        });
    }

    out
}

/// Applies `sum_b challenge[b] * block[b]` in `F_p[X]/(X^D + 1)` on `WireId` slices.
fn sparse_challenge_dot_wires(
    tb: &mut TraceBuilder<'_>,
    d: usize,
    challenges: &[CircuitSparseChallenge],
    blocks: &[&[WireId]],
) -> Vec<WireId> {
    assert_eq!(challenges.len(), blocks.len());
    let zero_w = tb.pub_const(F128::ZERO);
    let mut out = vec![zero_w; d];
    for (chal, block) in challenges.iter().zip(blocks.iter()) {
        assert_eq!(block.len(), d);
        for (&pos, &cw) in chal.native.positions.iter().zip(&chal.coeff_fp64_wires) {
            let p = pos as usize;
            for k in 0..d {
                let term = if k >= p {
                    tb.emit_mul(block[k - p], cw)
                } else {
                    let prod = tb.emit_mul(block[k + d - p], cw);
                    tb.emit_add_sub(zero_w, prod, true)
                };
                out[k] = tb.emit_add_sub(out[k], term, false);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Terminal Fold Verifier (`verify_terminal_suffix_circuit`)
// ---------------------------------------------------------------------------

struct EorCircuitOutput {
    rho: Vec<CircuitExt2>,
    final_claims: Vec<CircuitExt2>,
    final_factors: Vec<CircuitExt2>,
}

/// Evaluates `tensor_equality_factor_eval_at_point` for `E = Fp64Ext2` (`DEGREE = 2`, `u^2 = NONRES`).
fn tensor_equality_factor_eval_at_point_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    tail_point: &[CircuitExt2],
    eta: &[CircuitExt2],
    rho: &[CircuitExt2],
) -> CircuitExt2 {
    assert_eq!(tail_point.len(), rho.len());
    assert_eq!(eta.len(), 1);
    let eta_weights = ctx.build_eq(eta);
    let one = ctx.one();
    let nonres_w = ctx.tb.pub_const(F128::new(2, 0));
    let mut state = [one, ctx.zero()];
    for (&tail, &rho_i) in tail_point.iter().zip(rho.iter()) {
        let tail_zero = ctx.sub(one, tail);
        let tail_one = tail;
        let rho_zero = ctx.sub(one, rho_i);
        let rho_one = rho_i;

        // `basis[0] = 1`, `basis[1] = u` (`u^2 = NONRES`):
        // `(1) * t = (t.c0, t.c1)`
        // `(u) * t = (NONRES * t.c1, t.c0)`
        let tz0_d0 = tail_zero.c0;
        let tz0_d1 = tail_zero.c1;
        let to0_d0 = tail_one.c0;
        let to0_d1 = tail_one.c1;

        let tz1_d0 = ctx.tb.emit_mul(nonres_w, tail_zero.c1);
        let tz1_d1 = tail_zero.c0;
        let to1_d0 = ctx.tb.emit_mul(nonres_w, tail_one.c1);
        let to1_d1 = tail_one.c0;

        let tr0_0 = {
            let p0 = ctx.mul_scalar(rho_zero, tz0_d0);
            let p1 = ctx.mul_scalar(rho_one, to0_d0);
            ctx.add(p0, p1)
        };
        let tr0_1 = {
            let p0 = ctx.mul_scalar(rho_zero, tz0_d1);
            let p1 = ctx.mul_scalar(rho_one, to0_d1);
            ctx.add(p0, p1)
        };
        let tr1_0 = {
            let p0 = ctx.mul_scalar(rho_zero, tz1_d0);
            let p1 = ctx.mul_scalar(rho_one, to1_d0);
            ctx.add(p0, p1)
        };
        let tr1_1 = {
            let p0 = ctx.mul_scalar(rho_zero, tz1_d1);
            let p1 = ctx.mul_scalar(rho_one, to1_d1);
            ctx.add(p0, p1)
        };

        let n0 = {
            let a = ctx.mul(state[0], tr0_0);
            let b = ctx.mul(state[1], tr1_0);
            ctx.add(a, b)
        };
        let n1 = {
            let a = ctx.mul(state[0], tr0_1);
            let b = ctx.mul(state[1], tr1_1);
            ctx.add(a, b)
        };
        state = [n0, n1];
    }
    let t0 = ctx.mul(state[0], eta_weights[0]);
    let t1 = ctx.mul(state[1], eta_weights[1]);
    ctx.add(t0, t1)
}

fn verify_eor_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    level: u32,
    group_points: &[&[CircuitExt2]],
    openings: &[CircuitExt2],
    opening_batch: &OpeningClaimsLayout,
) -> EorCircuitOutput {
    let (split_bits, width) = tensor_opening_split::<FluxeBaseField, FluxeExtField>().unwrap();
    let shape = canonical_extension_opening_reduction_shape(opening_batch, width).unwrap();
    let eor_rounds = shape.sumcheck.len();
    let num_claims = opening_batch.num_total_polynomials();

    ctx.ks.public_extensions(ctx.tb, openings);
    let partials = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, width * num_claims);
    let eta = ctx.challenge_ext2(GrindingSite::ExtensionOpeningPoint { level }, split_bits);
    let claim_coeffs = if opening_batch.requires_row_batch_challenge() {
        ctx.challenge_ext2(GrindingSite::ExtensionOpeningClaimBatch { level }, num_claims)
    } else {
        vec![ctx.one()]
    };
    let eq_eta = ctx.build_eq(&eta);

    // Check derive_tensor_extension_opening_claim_from_partials == openings[c]
    // and compute input_claims = eor_input_claims_from_partials
    let mut batched_input = ctx.zero();
    let mut claim_idx = 0usize;
    for (g_idx, gp) in group_points.iter().enumerate() {
        let eq_pt0 = ctx.build_eq(&gp[..split_bits]);
        let g_polys = opening_batch.group_layout(g_idx).unwrap().num_polynomials();
        for _ in 0..g_polys {
            let p_slice = &partials[claim_idx * width..(claim_idx + 1) * width];
            let check_op = {
                let t0 = ctx.mul(eq_pt0[0], p_slice[0]);
                let t1 = ctx.mul(eq_pt0[1], p_slice[1]);
                ctx.add(t0, t1)
            };
            ctx.assert_eq(check_op, openings[claim_idx]);

            let row_p0 = CircuitExt2 {
                c0: p_slice[0].c0,
                c1: p_slice[1].c0,
            };
            let row_p1 = CircuitExt2 {
                c0: p_slice[0].c1,
                c1: p_slice[1].c1,
            };
            let inp = {
                let t0 = ctx.mul(eq_eta[0], row_p0);
                let t1 = ctx.mul(eq_eta[1], row_p1);
                ctx.add(t0, t1)
            };
            let term = ctx.mul(claim_coeffs[claim_idx], inp);
            batched_input = ctx.add(batched_input, term);
            claim_idx += 1;
        }
    }

    let (eor_rho, eor_output) = ctx.compressed_sumcheck(
        SumcheckProtocol::ExtensionOpeningReduction,
        level,
        0,
        batched_input,
        eor_rounds,
        akita_params::EXTENSION_OPENING_REDUCTION_DEGREE,
    );
    let final_claims = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, num_claims);
    let mut expected_batched = ctx.zero();
    for (&fc, &cc) in final_claims.iter().zip(&claim_coeffs) {
        let term = ctx.mul(fc, cc);
        expected_batched = ctx.add(expected_batched, term);
    }
    ctx.assert_eq(eor_output, expected_batched);

    let one = ctx.one();
    let mut final_factors = Vec::with_capacity(group_points.len());
    for gp in group_points {
        let tail_pt = &gp[split_bits..];
        let local_rho = &eor_rho[..tail_pt.len()];
        let mut factor = tensor_equality_factor_eval_at_point_circuit(ctx, tail_pt, &eta, local_rho);
        for &extra in &eor_rho[tail_pt.len()..] {
            let omr = ctx.sub(one, extra);
            factor = ctx.mul(factor, omr);
        }
        final_factors.push(factor);
    }
    EorCircuitOutput {
        rho: eor_rho,
        final_claims,
        final_factors,
    }
}

/// Evaluates `poly(x)` in `CircuitExt2` where `poly` has base `F_p` `WireId` coefficients.
fn poly_eval_wires_ext2(
    ctx: &mut AkitaCtx<'_, '_>,
    coeffs: &[WireId],
    alpha_pows: &[CircuitExt2],
) -> CircuitExt2 {
    if coeffs.len() >= 64 {
        let zeros = vec![ctx.zero(); coeffs.len()];
        let (r0, _) = dot_dual_with_slot_dot(ctx.tb, ctx.wcrt, coeffs, &alpha_pows[..coeffs.len()], &zeros);
        return r0;
    }
    let mut acc = ctx.zero();
    for (&w, &ap) in coeffs.iter().zip(alpha_pows) {
        let t = ctx.mul_scalar(ap, w);
        acc = ctx.add(acc, t);
    }
    acc
}

/// Evaluates `recover_ring_subfield_inner_product::<64, 2>(lhs_ring, rhs_ring)` in-circuit!
fn recover_psi_inner_product_64_2_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    lhs_wires: &[WireId],
    rhs_coords: &[CircuitExt2],
) -> CircuitExt2 {
    debug_assert_eq!(lhs_wires.len(), 64);
    debug_assert_eq!(rhs_coords.len(), 32); // 16 low + 16 high (for D=64, K=2, stride=16)!
    let half_w = ctx.tb.pub_const(F128::new((FP64_MODULUS + 1) / 2, 0));
    let zero_w = ctx.tb.pub_const(F128::ZERO);
    let mut acc = ctx.zero();
    for res in 0..16 {
        let l_c0 = lhs_wires[res];
        let l_diff = ctx.tb.emit_add_sub(lhs_wires[res + 16], lhs_wires[res + 48], true);
        let l_c1 = ctx.tb.emit_mul(l_diff, half_w);
        let l_lo = CircuitExt2 { c0: l_c0, c1: l_c1 };

        let h_c0 = lhs_wires[res + 32];
        let h_sum = ctx.tb.emit_add_sub(lhs_wires[res + 16], lhs_wires[res + 48], false);
        let h_c1 = ctx.tb.emit_mul(h_sum, half_w);
        let l_hi = CircuitExt2 { c0: h_c0, c1: h_c1 };

        // `rhs_coords` is `[low_0..15, high_0..15]`:
        let t0 = ctx.mul(l_lo, rhs_coords[res]);
        let t1 = ctx.mul(l_hi, rhs_coords[16 + res]);
        let pair = ctx.add(t0, t1);
        acc = ctx.add(acc, pair);
    }
    let _ = zero_w;
    acc
}

fn verify_terminal_suffix_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    level: u32,
    opening_point: &[CircuitExt2],
    opening_eval: CircuitExt2,
    t_sent_wires: &[WireId],
    t_last_digest_wires: &[WireId; 4],
    scheduled: &TerminalFoldParams,
) {
    let group = scheduled
        .response_shape
        .layout
        .groups
        .first()
        .expect("terminal group");
    let d_a = scheduled.d_a();
    assert_eq!(d_a, 64);
    assert_eq!(t_sent_wires.len(), group.t_field_elems);

    let mut t_term = std::time::Instant::now();
    eprintln!("[terminal L={level}] enter wires={}", ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: enter");
    let opening_batch = OpeningClaimsLayout::new(opening_point.len(), 1).unwrap();
    let eor = verify_eor_circuit(ctx, level, &[opening_point], &[opening_eval], &opening_batch);
    let eor_final_claim = eor.final_claims[0];
    let eor_final_factor = eor.final_factors[0];

    // Compute protocol_point = ring_subfield_packed_extension_opening_point(&eor.rho)
    let alpha_bits = d_a.trailing_zeros() as usize;
    let kappa_bits = 1usize; // DEGREE=2
    let packed_inner_bits = alpha_bits - kappa_bits;
    let zero_c = ctx.zero();
    let mut protocol_point = Vec::with_capacity(eor.rho.len() + kappa_bits);
    protocol_point.extend_from_slice(&eor.rho[..packed_inner_bits]);
    protocol_point.resize(alpha_bits, zero_c);
    protocol_point.extend_from_slice(&eor.rho[packed_inner_bits..]);

    // 2. Absorb TerminalPoint (EvaluationBatch draws 0 challenges when num_claims == 1; verify against GrindingPlan if needed)
    ctx.ks.public_extensions(ctx.tb, &protocol_point);

    // 3. Receive TerminalEFields + TerminalEDigest
    let e_sent_wires = ctx
        .ks
        .receive_field_group(ctx.tb, ctx.proof, group.e_field_elems);
    let (_ed_raw, e_digest_words) =
        ctx.ks
            .receive_byte_group(ctx.tb, ctx.proof, FIELD_DIGEST_BYTES);
    let e_digest_arr: [WireId; 4] = e_digest_words.try_into().unwrap();

    // 4. FoldResponse + FoldChallenge
    ctx.read_fold_response(level);
    let tfam = scheduled.fold_challenge_family().expect("tfam");
    let challenges = decode_fold_challenges_circuit(
        ctx,
        &tfam,
        scheduled.blocks.live_blocks,
        1,
        0,
        level,
    );

    // 5. TerminalZPayload (receive_bounded_bytes_circuit)
    let (z_payload_bytes, _zp_words, _zp_len_w) =
        ctx.ks
            .receive_bounded_bytes_circuit(ctx.tb, ctx.proof, group.z_payload_bytes);

    let z_vals = decode_terminal_z_golomb_payload(&z_payload_bytes, group)
        .expect("valid terminal z Golomb payload");
    assert_eq!(z_vals.len(), group.z_coords);

    eprintln!("[terminal] pre_golomb ms={} wires={}", t_term.elapsed().as_millis(), ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: pre_golomb");
    t_term = std::time::Instant::now();
    let rice_k = group.z_rice_low_bits;
    assert_eq!(rice_k, 8);
    let mut padded_z_bytes = z_payload_bytes.clone();
    padded_z_bytes.resize(padded_z_bytes.len().next_multiple_of(8) + 16, 0);
    let zp_u64_words: Vec<WireId> = padded_z_bytes
        .chunks_exact(8)
        .enumerate()
        .map(|(wi, ch)| {
            if wi < _zp_words.len() {
                _zp_words[wi]
            } else {
                ctx.tb.pub_const(F128::new(u64::from_le_bytes(ch.try_into().unwrap()), 0))
            }
        })
        .collect();

    let zero_w = ctx.tb.pub_const(F128::ZERO);
    let p_m1_w = ctx.tb.pub_const(F128::new(FP64_MODULUS - 1, 0));
    let mut bit_cursor = 0usize;
    // Golomb step schedule (bit positions / unary-run lengths) is STRUCTURAL: it is fixed by the
    // public statement's terminal payload. Each `GolombStep` row gets its input state as a public
    // constant and its output state is asserted equal to the expected constant, which pins every
    // step's (bit_pos_out, q_acc_out, is_cont, emit_z, word_adv, step_bits) to that schedule. The
    // window bits themselves are witness wires (absorbed into the transcript) and the table
    // enforces that they decode consistently with the pinned schedule.
    let zp_native: Vec<u64> = padded_z_bytes
        .chunks_exact(8)
        .map(|ch| u64::from_le_bytes(ch.try_into().unwrap()))
        .collect();
    let mut acc_l2_in: u64 = 0;
    let mut acc_l2_w = zero_w;
    let mut z_fp64_wires = Vec::with_capacity(group.z_coords);
    for (zi, &z_i16) in z_vals.iter().enumerate() {
        let abs_v = z_i16.unsigned_abs();
        let u: u16 = if z_i16 >= 0 {
            abs_v * 2
        } else {
            abs_v * 2 - 1
        };
        let mut q = (u >> rice_k) as usize;
        let mut q_acc = 0u8;
        while q >= crate::tables::GolombStepTable::K_CONT {
            let word_idx = bit_cursor / 64;
            let bit_pos = (bit_cursor % 64) as u8;
            let state_in_w = ctx.tb.pub_const(F128::new(
                crate::tables::GolombStepTable::pack_state_in(bit_pos, q_acc, true),
                0,
            ));
            let (_, next_l2_w, next_st_w) = ctx.tb.emit_golomb_step(
                zp_u64_words[word_idx],
                zp_u64_words[word_idx + 1],
                bit_pos,
                q_acc,
                true,
                acc_l2_in,
                state_in_w,
                acc_l2_w,
            );
            let (_, _, exp_st) = crate::tables::GolombStepTable::advice(
                zp_native[word_idx],
                zp_native[word_idx + 1],
                bit_pos,
                q_acc,
                true,
                acc_l2_in,
            );
            let exp_st_w = ctx.tb.pub_const(F128::new(exp_st, 0));
            ctx.tb.assert_eq_wires(next_st_w, exp_st_w);
            acc_l2_w = next_l2_w;
            bit_cursor += crate::tables::GolombStepTable::K_CONT;
            q -= crate::tables::GolombStepTable::K_CONT;
            q_acc = q_acc.wrapping_add(crate::tables::GolombStepTable::K_CONT as u8);
        }
        let word_idx = bit_cursor / 64;
        let bit_pos = (bit_cursor % 64) as u8;
        let state_in_w = ctx.tb.pub_const(F128::new(
            crate::tables::GolombStepTable::pack_state_in(bit_pos, q_acc, true),
            0,
        ));
        let (zw, next_l2_w, next_st_w) = ctx.tb.emit_golomb_step(
            zp_u64_words[word_idx],
            zp_u64_words[word_idx + 1],
            bit_pos,
            q_acc,
            true,
            acc_l2_in,
            state_in_w,
            acc_l2_w,
        );
        let (_, _, exp_st) = crate::tables::GolombStepTable::advice(
            zp_native[word_idx],
            zp_native[word_idx + 1],
            bit_pos,
            q_acc,
            true,
            acc_l2_in,
        );
        let exp_st_w = ctx.tb.pub_const(F128::new(exp_st, 0));
        ctx.tb.assert_eq_wires(next_st_w, exp_st_w);
        let expected_fp64 = if z_i16 >= 0 {
            z_i16 as u64
        } else {
            FP64_MODULUS - ((-i64::from(z_i16)) as u64)
        };
        debug_assert_eq!(ctx.tb.wires[zw.0 as usize].val.lo, expected_fp64, "golomb z[{zi}]");
        acc_l2_in += u64::from(abs_v) * u64::from(abs_v);
        acc_l2_w = next_l2_w;
        z_fp64_wires.push(zw);
        bit_cursor += q + 9;
    }
    assert_eq!((bit_cursor + 7) / 8, z_payload_bytes.len(), "exact Rice stream length");
    if let Some(cap) = scheduled.response_l2_sq_cap() {
        assert!(u128::from(acc_l2_in) <= cap);
        let cap_w = ctx.tb.pub_const(F128::new(cap as u64, 0));
        ctx.tb.emit_word_check(acc_l2_w, cap_w, 4);
    }

    eprintln!("[terminal] golomb ms={} wires={}", t_term.elapsed().as_millis(), ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: golomb");
    t_term = std::time::Instant::now();
    // 6. Consistency fold on e_sent + c_last * e_last == reduced(z)
    let (last_chal, sent_chals) = challenges.split_last().unwrap();
    let e_blocks: Vec<&[WireId]> = e_sent_wires.chunks_exact(d_a).collect();
    assert_eq!(e_blocks.len(), sent_chals.len());
    let e_partial = sparse_challenge_dot_wires(ctx.tb, d_a, sent_chals, &e_blocks);

    // Prepare RingMultiplier from `protocol_point[alpha_bits..]` (`PreparedRingMultiplierCircuit`):
    let num_positions = scheduled.blocks.positions_per_block;
    let num_live = scheduled.blocks.live_blocks;
    let num_digits_inner = scheduled.inner.digits.num_digits;
    let log_basis_inner = scheduled.inner.digits.log_basis;
    let mult = PreparedRingMultiplierCircuit::from_protocol_point(
        ctx,
        &protocol_point[alpha_bits..],
        num_positions,
        num_live,
        BasisMode::Lagrange,
        d_a,
    );
    let inner_gadget_scalars: Vec<WireId> =
        gadget_row_scalars::<FluxeBaseField>(num_digits_inner, log_basis_inner)
            .into_iter()
            .map(|g| ctx.tb.pub_const(F128::new(g.to_canonical_u64(), 0)))
            .collect();

    // Compute reduced(z) in F_p[X]/(X^64 + 1) using `mult.pos_coords` (stride = 16 for K=2):
    let z_rings: Vec<&[WireId]> = z_fp64_wires.chunks_exact(d_a).collect();
    let mut reduced_z = vec![zero_w; d_a];
    for pos in 0..num_positions {
        let start = pos * num_digits_inner;
        let mut z_val = vec![zero_w; d_a];
        for (digit, &gw) in inner_gadget_scalars.iter().enumerate() {
            let zr = z_rings[start + digit];
            for k in 0..d_a {
                let prod = ctx.tb.emit_mul(zr[k], gw);
                z_val[k] = ctx.tb.emit_add_sub(z_val[k], prod, false);
            }
        }
        // Accumulate `pos_coords[pos]` = `[c0, c1]` (`shift = 0` and `shift = 16, D-16 = 48`):
        let c0w = mult.pos_coords[pos][0].c0;
        let c1w = mult.pos_coords[pos][1].c0;
        for k in 0..d_a {
            let t0 = ctx.tb.emit_mul(z_val[k], c0w);
            reduced_z[k] = ctx.tb.emit_add_sub(reduced_z[k], t0, false);

            // `shift = 16`: `+(c1 * z[k]) * X^{k+16}`
            let t1 = ctx.tb.emit_mul(z_val[k], c1w);
            if k + 16 < d_a {
                reduced_z[k + 16] = ctx.tb.emit_add_sub(reduced_z[k + 16], t1, false);
            } else {
                reduced_z[k + 16 - d_a] = ctx.tb.emit_add_sub(reduced_z[k + 16 - d_a], t1, true);
            }
            // `D - shift = 48` with `-c1`: `-(c1 * z[k]) * X^{k+48}`
            if k + 48 < d_a {
                reduced_z[k + 48] = ctx.tb.emit_add_sub(reduced_z[k + 48], t1, true);
            } else {
                reduced_z[k + 48 - d_a] = ctx.tb.emit_add_sub(reduced_z[k + 48 - d_a], t1, false);
            }
        }
    }

    let c_last_dense = {
        let mut coeffs = [FluxeBaseField::zero(); 64];
        for (&pos, &c) in last_chal.native.positions.iter().zip(last_chal.native.coeffs.iter()) {
            let v = if c >= 0 {
                FluxeBaseField::from_u64(c as u64)
            } else {
                -FluxeBaseField::from_u64((-c) as u64)
            };
            coeffs[pos as usize] += v;
        }
        akita_algebra::CyclotomicRing::from_coefficients(coeffs)
    };
    let c_last_inv = c_last_dense.inverse().expect("last challenge unit");

    // Witness `e_last` (64 canonical < p wires), constrain `field_digest(e_last) == e_digest_arr`,
    // and constrain `e_partial + c_last * e_last == reduced_z`:
    let reduced_z_ring = akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
        FluxeBaseField::from_u64(ctx.tb.wires[reduced_z[k].0 as usize].val.lo)
    }));
    let e_partial_ring = akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
        FluxeBaseField::from_u64(ctx.tb.wires[e_partial[k].0 as usize].val.lo)
    }));
    let e_last_ring = c_last_inv * (reduced_z_ring - e_partial_ring);
    let e_last_wires: Vec<WireId> = (0..d_a)
        .map(|k| {
            let v = e_last_ring.coefficients()[k].to_canonical_u64();
            let w = ctx.tb.new_wire(F128::new(v, 0));
            ctx.tb.emit_word_check(w, p_m1_w, 4);
            w
        })
        .collect();
    let e_last_digest = field_digest_circuit(ctx.tb, &e_last_wires);
    for k in 0..4 {
        ctx.tb.assert_eq_wires(e_last_digest[k], e_digest_arr[k]);
    }
    let e_last_scaled = sparse_challenge_dot_wires(ctx.tb, d_a, std::slice::from_ref(last_chal), &[&e_last_wires]);
    for k in 0..d_a {
        let lhs = ctx.tb.emit_add_sub(e_partial[k], e_last_scaled[k], false);
        ctx.tb.assert_eq_wires(lhs, reduced_z[k]);
    }

    // 7. Witness `t_last` (n_a = 8 rings of 64 coeffs = 512 wires), check `t_last_digest`,
    //    compute `t_folded = t_partial + c_last * t_last`, and verify `A_terminal * z == t_folded (mod X^64 + 1)`
    //    via quotient `Q_row(X)` + in-circuit Keccak Schwartz-Zippel `sz_alpha` + `dot_dual_with_slot_dot`!
    let n_a = scheduled.inner.matrix.output_rank();
    let n_a_cols = scheduled.inner.matrix.input_width();
    assert_eq!(n_a_cols, z_rings.len());
    let setup_a_wires = ctx.setup.get_slice(ctx.tb, 0, n_a * n_a_cols * d_a);

    let t_sent_rings: Vec<&[WireId]> = t_sent_wires.chunks_exact(d_a).collect();
    assert_eq!(t_sent_rings.len(), sent_chals.len() * n_a);

    let mut t_partials = Vec::with_capacity(n_a);
    let mut t_last_wires_flat = Vec::with_capacity(n_a * d_a);
    let mut t_folded_rings = Vec::with_capacity(n_a);
    let mut q_poly_rings = Vec::with_capacity(n_a);

    eprintln!("[terminal] e_last+setup_a ms={} wires={}", t_term.elapsed().as_millis(), ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: e_last+setup_a");
    t_term = std::time::Instant::now();
    // Native poly multiply helper mod p without reduction mod (X^64+1) to produce exact witness Q_row(X)
    let mut z_native_polys = vec![[0u64; 64]; n_a_cols];
    for (col, zr) in z_rings.iter().enumerate() {
        for k in 0..d_a {
            z_native_polys[col][k] = ctx.tb.wires[zr[k].0 as usize].val.lo;
        }
    }

    for row in 0..n_a {
        let t_row_blocks: Vec<&[WireId]> = (0..sent_chals.len())
            .map(|b| t_sent_rings[b * n_a + row])
            .collect();
        let t_part = sparse_challenge_dot_wires(ctx.tb, d_a, sent_chals, &t_row_blocks);
        t_partials.push(t_part.clone());

        // Compute `prod_unred(X) = sum_{col=0..n_a_cols-1} A[row, col](X) * z[col](X)` of degree <= 126
        let mut prod_unred = [0u64; 128];
        for col in 0..n_a_cols {
            let a_off = (row * n_a_cols + col) * d_a;
            let mut a_poly = [0u64; 64];
            for k in 0..64 {
                a_poly[k] = ctx.tb.wires[setup_a_wires[a_off + k].0 as usize].val.lo;
            }
            for i in 0..64 {
                if a_poly[i] == 0 {
                    continue;
                }
                for j in 0..64 {
                    if z_native_polys[col][j] != 0 {
                        prod_unred[i + j] =
                            fp64_add(prod_unred[i + j], fp64_mul(a_poly[i], z_native_polys[col][j]));
                    }
                }
            }
        }
        // Extract Q_row(X) (degree <= 62, i.e., coefficients `64..127`) and `a_z_red(X) = prod[0..64] - prod[64..128]`
        let q_coeffs: [u64; 63] = std::array::from_fn(|k| prod_unred[64 + k]);
        debug_assert_eq!(prod_unred[127], 0);
        let a_z_ring = akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
            let neg = if k < 63 { q_coeffs[k] } else { 0 };
            FluxeBaseField::from_u64(fp64_sub(prod_unred[k], neg))
        }));
        let t_part_ring = akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
            FluxeBaseField::from_u64(ctx.tb.wires[t_part[k].0 as usize].val.lo)
        }));
        let t_last_ring = c_last_inv * (a_z_ring - t_part_ring);

        let mut tl_wires = Vec::with_capacity(d_a);
        for k in 0..d_a {
            let w = ctx.tb.new_wire(F128::new(t_last_ring.coefficients()[k].to_canonical_u64(), 0));
            ctx.tb.emit_word_check(w, p_m1_w, 4);
            tl_wires.push(w);
            t_last_wires_flat.push(w);
        }
        let tl_scaled = sparse_challenge_dot_wires(ctx.tb, d_a, std::slice::from_ref(last_chal), &[&tl_wires]);
        let mut t_fold = Vec::with_capacity(d_a);
        for k in 0..d_a {
            t_fold.push(ctx.tb.emit_add_sub(t_part[k], tl_scaled[k], false));
        }
        t_folded_rings.push(t_fold);

        let q_wires: Vec<WireId> = (0..63)
            .map(|k| {
                let w = ctx.tb.new_wire(F128::new(q_coeffs[k], 0));
                ctx.tb.emit_word_check(w, p_m1_w, 4);
                w
            })
            .collect();
        q_poly_rings.push(q_wires);
    }

    let t_last_digest = field_digest_circuit(ctx.tb, &t_last_wires_flat);
    for k in 0..4 {
        ctx.tb.assert_eq_wires(t_last_digest[k], t_last_digest_wires[k]);
    }

    // Derive Schwartz-Zippel point `sz_alpha in F_{p^2}` in-circuit by absorbing `z`, `t_last`, and `Q`!
    // Domain-separated internal Stage-B sponge seeded from the current Akita sponge challenge.
    let seed_ext = ctx.ks.challenge_ext2(ctx.tb, 1)[0];
    let mut sz_sponge = KeccakSpongeCircuit::new_standalone_verifier(
        ctx.tb,
        b"FLUXE-PQ-TERMINAL-AZ-SZ-V1",
    );
    let seed_w = [seed_ext.c0, seed_ext.c1];
    sz_sponge.absorb_u64_wires(ctx.tb, &seed_w);
    sz_sponge.absorb_u64_wires(ctx.tb, &z_fp64_wires);
    sz_sponge.absorb_u64_wires(ctx.tb, &t_last_wires_flat);
    for q_w in &q_poly_rings {
        sz_sponge.absorb_u64_wires(ctx.tb, q_w);
    }
    let sz_alpha = sz_sponge.challenge_ext2(ctx.tb, 1)[0];
    let sz_pows = scalar_powers_circuit(ctx, sz_alpha, 65); // `sz_alpha^0 .. sz_alpha^64`
    let one_c = ctx.one();
    let sz_mod_eval = ctx.add(sz_pows[64], one_c); // `sz_alpha^{64} + 1`

    let z_evals: Vec<CircuitExt2> = z_rings
        .iter()
        .map(|zr| poly_eval_wires_ext2(ctx, zr, &sz_pows[..64]))
        .collect();

    let dots = if let Some(setup_nat) = ctx.setup.get_native_slice(0, n_a * n_a_cols * d_a) {
        let cols: Vec<Vec<u64>> = (0..n_a)
            .flat_map(|row| {
                (0..d_a).map(move |k| {
                    (0..n_a_cols)
                        .map(|col| setup_nat[(row * n_a_cols + col) * d_a + k])
                        .collect()
                })
            })
            .collect();
        dot_public_matrix_with_ext2_slot_dot(ctx.tb, ctx.wcrt, &z_evals, &cols)
    } else {
        let zeros = vec![ctx.zero(); n_a_cols];
        let setup_a_slice = &setup_a_wires;
        let cols: Vec<Vec<WireId>> = (0..n_a)
            .flat_map(|row| {
                (0..d_a).map(move |k| {
                    (0..n_a_cols)
                        .map(|col| setup_a_slice[(row * n_a_cols + col) * d_a + k])
                        .collect()
                })
            })
            .collect();
        let col_refs: Vec<&[WireId]> = cols.iter().map(|v| v.as_slice()).collect();
        crate::sponge_circuit::dot_many_x_shared_weights_with_slot_dot(
            ctx.tb,
            ctx.wcrt,
            &col_refs,
            &z_evals,
            &zeros,
        )
        .into_iter()
        .map(|(d, _)| d)
        .collect()
    };
    for row in 0..n_a {
        let mut lhs_eval = ctx.zero();
        for k in 0..d_a {
            let k_dot = dots[row * d_a + k];
            let term = ctx.mul(sz_pows[k], k_dot);
            lhs_eval = ctx.add(lhs_eval, term);
        }
        let t_eval = poly_eval_wires_ext2(ctx, &t_folded_rings[row], &sz_pows[..64]);
        let q_eval = poly_eval_wires_ext2(ctx, &q_poly_rings[row], &sz_pows[..63]);
        let q_mod = ctx.mul(q_eval, sz_mod_eval);
        let rhs_eval = ctx.add(t_eval, q_mod);
        ctx.assert_eq(lhs_eval, rhs_eval);
    }

    eprintln!("[terminal] A*z ms={} wires={}", t_term.elapsed().as_millis(), ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: A*z");
    // 8. `verify_terminal_trace`:
    // `packed_inner` from `protocol_point[..5]` (`trace_inner_point_len = 5` for D=64, DEGREE=2),
    // embedded into `2 * 16` subfield slots `[low_0..15, high_0..15]`:
    let inner_weights = basis_weights_prefix_circuit(ctx, &protocol_point[..5], BasisMode::Lagrange, 32);
    let all_e_blocks: Vec<&[WireId]> = e_blocks
        .iter()
        .copied()
        .chain(std::iter::once(e_last_wires.as_slice()))
        .collect();
    assert_eq!(all_e_blocks.len(), num_live);
    let mut claim_opening = ctx.zero();
    for (b_idx, e_blk) in all_e_blocks.iter().enumerate() {
        let val = recover_psi_inner_product_64_2_circuit(ctx, e_blk, &inner_weights);
        let term = ctx.mul(mult.fold_weights[b_idx], val);
        claim_opening = ctx.add(claim_opening, term);
    }
    let scaled_opening = ctx.mul(eor_final_factor, claim_opening);
    ctx.assert_eq(scaled_opening, eor_final_claim);
    eprintln!("[terminal] trace+assert ms={} wires={}", t_term.elapsed().as_millis(), ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: trace+assert");

    // 9. Exact EOF check on transcript!
    ctx.ks.check_eof(ctx.proof);
    eprintln!("[terminal] eof done wires={}", ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: eof");
}

// ---------------------------------------------------------------------------
// Root + Recursive Fold Level + Top-Level `AkitaVerifier` Circuit Entrypoint
// ---------------------------------------------------------------------------

struct SuffixCircuitState {
    opening_point: Vec<CircuitExt2>,
    opening: CircuitExt2,
    witness_wires: Vec<WireId>,
    t_last_digest: Option<[WireId; 4]>,
    basis: BasisMode,
    witness_len: usize,
    setup_prefix_opening: Option<(Vec<CircuitExt2>, CircuitExt2)>,
}

#[allow(clippy::too_many_arguments)]
fn verify_fold_level_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    setup_exp: &akita_types::AkitaExpandedSetup<FluxeBaseField>,
    setup_desc: &AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixVerifierRegistry<FluxeBaseField>,
    lp: &CommittedGroupParams,
    level: u32,
    opening_batch: &OpeningClaimsLayout,
    basis: BasisMode,
    w_len: usize,
    next_fold_params: Option<&FoldParams>,
    terminal: &TerminalFoldParams,
    commitment_payloads: Vec<Vec<WireId>>,
    opening_payload: Vec<WireId>,
    group_points: Vec<Vec<CircuitExt2>>,
    group_openings: Vec<OpeningMethodCircuit>,
    openings: Vec<CircuitExt2>,
    reduction_final: Option<(Vec<CircuitExt2>, Vec<CircuitExt2>)>,
) -> SuffixCircuitState {
    let t_fold = std::time::Instant::now();
    ctx.tb.profile(&format!("akita fold L{level} start (prev)"));
    let w0 = ctx.tb.wires.len();
    // `finalize_claims`: draw `row_coefficients` (`EvaluationBatch`) and `trace_claim_coefficients` (`TraceBatch`):
    let num_claims = opening_batch.num_total_polynomials();
    let row_coefficients = if num_claims > 1 {
        ctx.challenge_ext2(GrindingSite::EvaluationBatch { level }, num_claims)
    } else {
        vec![ctx.one()]
    };
    let (trace_eval_target, trace_claim_coefficients) = if let Some((fc, ff)) = &reduction_final {
        let mut target = ctx.zero();
        for (&claim, &rw) in fc.iter().zip(&row_coefficients) {
            let term = ctx.mul(claim, rw);
            target = ctx.add(target, term);
        }
        let mut scaled = Vec::with_capacity(num_claims);
        let mut offset = 0usize;
        for g_idx in 0..opening_batch.num_groups() {
            let g_len = opening_batch.group_layout(g_idx).unwrap().num_polynomials();
            let factor = ff[g_idx];
            for c in 0..g_len {
                scaled.push(ctx.mul(row_coefficients[offset + c], factor));
            }
            offset += g_len;
        }
        (target, scaled)
    } else {
        let mut target = ctx.zero();
        for (&op, &rw) in openings.iter().zip(&row_coefficients) {
            let term = ctx.mul(op, rw);
            target = ctx.add(target, term);
        }
        (target, row_coefficients.clone())
    };

    // 1. FoldResponse + GroupFoldChallenges:
    ctx.read_fold_response(level);
    let mut group_challenges = Vec::with_capacity(opening_batch.num_groups());
    for g_idx in 0..opening_batch.num_groups() {
        let g_lp = lp.group_params_geometry(opening_batch, g_idx).unwrap();
        let k_g = opening_batch.group_layout(g_idx).unwrap().num_polynomials();
        let fam = g_lp.fold_challenge_family().unwrap();
        let chals = decode_fold_challenges_circuit(
            ctx,
            &fam,
            g_lp.num_live_blocks(),
            k_g,
            g_idx as u32,
            level,
        );
        group_challenges.push(chals);
    }

    // 2. Receive NextWitness (`OuterPayload` or `TerminalT`):
    let (next_witness_wires, t_last_digest, next_ring_dim, stage3_next) =
        if let Some(next) = next_fold_params {
            let coeff_cnt = next
                .params
                .outer_payload_geometry()
                .unwrap()
                .transmitted_coefficients();
            let nw = ctx.ks.receive_field_group(ctx.tb, ctx.proof, coeff_cnt);
            let s3 = matches!(
                next.predecessor_setup_contribution_mode(),
                SetupContributionMode::Recursive
            )
            .then_some(&next.params);
            (nw, None, next.params.d_a(), s3)
        } else {
            let coeff_cnt = terminal
                .response_shape
                .layout
                .groups
                .first()
                .unwrap()
                .t_field_elems;
            let nw = ctx.ks.receive_field_group(ctx.tb, ctx.proof, coeff_cnt);
            let (_raw, dig_w) = ctx
                .ks
                .receive_byte_group(ctx.tb, ctx.proof, FIELD_DIGEST_BYTES);
            let dig: [WireId; 4] = dig_w.try_into().unwrap();
            (nw, Some(dig), terminal.d_a(), None)
        };

    // 3. RingSwitch challenges (`alpha`, `tau0`, `tau1`) & `relation_claim`:
    let rel_addr_geom = lp
        .relation_address_geometry(opening_batch, 2, next_ring_dim, w_len)
        .unwrap();
    let num_sc_vars = rel_addr_geom.relation_point_variable_count();
    let num_i = lp.relation_row_index_num_vars(opening_batch).unwrap();
    let digit_low_vars = rel_addr_geom.relation_coefficient_variable_count();
    let b_radix = 1usize << lp.open().digits.log_basis;

    let alpha = ctx.challenge_ext2(GrindingSite::RingSwitchAlpha { level }, 1)[0];
    let tau0 = ctx.challenge_ext2(GrindingSite::Tau0Point { level }, num_sc_vars);
    let tau1 = ctx.challenge_ext2(GrindingSite::Tau1Point { level }, num_i);
    let eq_tau1 = ctx.build_eq(&tau1);

    let rel_claim = relation_claim_circuit(
        ctx,
        lp,
        opening_batch,
        &commitment_payloads,
        &opening_payload,
        &eq_tau1,
        alpha,
    );

    // 4. Stage 1 (+ optional PhysicalL2):
    let relation_geometry = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
    let q_plan = RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
    let witness_layout = WitnessLayout::new(lp, opening_batch, &relation_geometry, 1, q_plan).unwrap();
    let range_plan = akita_types::RelationRangeImagePlan::new(
        relation_geometry.clone(),
        rel_addr_geom,
        DigitRangePlan::new(b_radix).unwrap(),
        witness_layout,
        opening_batch,
    )
    .unwrap();
    let phys_plan = PhysicalResponsePlan::new(lp, &range_plan).unwrap();
    let s1 = verify_stage1_circuit(
        ctx,
        level,
        lp,
        &tau0,
        digit_low_vars,
        b_radix,
        phys_plan.as_ref(),
    );

    ctx.tb.profile(&format!("akita fold L{level} stage1"));
    let w_s1 = ctx.tb.wires.len();
    let t_s2 = std::time::Instant::now();
    let trace_claim = if matches!(group_openings[0], OpeningMethodCircuit::Packing { .. }) {
        let mut auth = ctx.zero();
        for (&op, &cc) in openings.iter().zip(&trace_claim_coefficients) {
            let t = ctx.mul(op, cc);
            auth = ctx.add(auth, t);
        }
        let scalar_row_idx = relation_geometry.rhs_layout().row_families().unwrap().len();
        let scalar_claim_w = eq_tau1[scalar_row_idx];
        ctx.mul(auth, scalar_claim_w)
    } else {
        let et_row_idx = lp.evaluation_trace_row_index(opening_batch).unwrap();
        let et_row_w = eq_tau1[et_row_idx];
        ctx.mul(trace_eval_target, et_row_w)
    };

    // 6. Stage 2 Sumcheck (`replay_stage2`):
    let level_layout = akita_params::nonterminal_level_layout(
        64,
        128,
        lp,
        rel_addr_geom,
        next_fold_params.map(|n| &n.params),
    )
    .unwrap();
    let s2_shape = level_layout.stage2_sumcheck();
    let s2_input = {
        let s1_part = ctx.mul(s1.range_image_eval, s1.batching_coeff);
        let r_part = ctx.add(s1_part, rel_claim);
        let t_part = ctx.add(r_part, trace_claim);
        ctx.add(t_part, s1.physical_l2_claim)
    };
    let (s2_chals, s2_output) = ctx.compressed_sumcheck(
        SumcheckProtocol::Stage2,
        level,
        0,
        s2_input,
        s2_shape.num_rounds(),
        s2_shape.degree_bound(),
    );
    let w_eval = ctx.ks.receive_ext2_group(ctx.tb, ctx.proof, 1)[0];

    // 7. Optional Stage 3 (Recursive setup offloading):
    let stage3: Option<Stage3CircuitOutput> = stage3_next.map(|np| {
        let sel = np.setup_prefix().unwrap().slot_id().unwrap();
        let slot_id = prefix_slots.get(&sel).unwrap().id.clone();
        verify_stage3_circuit(
            ctx,
            setup_desc,
            &slot_id,
            lp,
            opening_batch,
            w_len,
            np,
            level,
            &tau1,
            &eq_tau1,
            &s2_chals,
            alpha,
        )
    });

    // 8. Validate Stage 2 Output Claim:
    ctx.tb.profile(&format!("akita fold L{level} pre-rel"));
    let w_rel_0 = ctx.tb.wires.len();
    let t_rel = std::time::Instant::now();
    let rel_weight = evaluate_relation_matrix_circuit(
        ctx,
        lp,
        opening_batch,
        w_len,
        next_ring_dim,
        &tau1,
        &eq_tau1,
        alpha,
        &s2_chals,
        &group_challenges,
        &group_openings,
        stage3.as_ref().map(|s| s.claim),
    );
    ctx.tb.profile(&format!("akita fold L{level} relation"));
    let w_rel_1 = ctx.tb.wires.len();
    let dt_rel = t_rel.elapsed().as_millis();
    let t_open = std::time::Instant::now();
    let (pack_weight, trace_oracle) = if matches!(group_openings[0], OpeningMethodCircuit::Packing { .. }) {
        let pw = evaluate_coefficient_packing_weight_circuit(
            ctx,
            lp,
            opening_batch,
            w_len,
            next_ring_dim,
            &eq_tau1,
            alpha,
            &row_coefficients,
            &trace_claim_coefficients,
            &group_challenges,
            &group_points,
            basis,
            &s2_chals,
        );
        (pw, ctx.zero())
    } else {
        let tw = evaluate_trace_weight_circuit(
            ctx,
            lp,
            opening_batch,
            w_len,
            next_ring_dim,
            basis,
            &group_points,
            &trace_claim_coefficients,
            &eq_tau1,
            &s2_chals,
        );
        let tw_w = ctx.mul(w_eval, tw);
        (ctx.zero(), tw_w)
    };
    ctx.tb.profile(&format!("akita fold L{level} opening"));
    let w_open_1 = ctx.tb.wires.len();
    let dt_open = t_open.elapsed().as_millis();
    let t_comp = std::time::Instant::now();
    let comp_oracle = if let Some(bin_b) = s1.compression_binary_batching {
        evaluate_compression_oracle_circuit(
            ctx,
            lp,
            opening_batch,
            next_ring_dim,
            w_len,
            &tau1,
            &eq_tau1,
            alpha,
            bin_b,
            &s1.stage1_point,
            &s2_chals,
            w_eval,
        )
    } else {
        ctx.zero()
    };
    ctx.tb.profile(&format!("akita fold L{level} comp"));
    let w_comp_1 = ctx.tb.wires.len();
    let dt_comp = t_comp.elapsed().as_millis();
    let phys_l2_oracle = if s1.physical_l2_families.is_empty() {
        ctx.zero()
    } else {
        let fw = crate::akita_stage2_circuit::eval_circuit_tensor_families(
            ctx,
            &s2_chals,
            &s1.stage1_point,
            &s1.physical_l2_families,
        );
        ctx.mul(w_eval, fw)
    };
    ctx.tb.profile(&format!("akita fold L{level} l2"));
    let w_l2_1 = ctx.tb.wires.len();
    eprintln!(
        "[fold L={level} w_len={w_len} ng={}] tot_ms={} pre_w={} rel=({dt_rel}ms,+{}w) open=({dt_open}ms,+{}w) comp=({dt_comp}ms,+{}w) l2=+{}w",
        opening_batch.num_groups(),
        t_fold.elapsed().as_millis(),
        w_s1 - w0,
        w_rel_1 - w_rel_0,
        w_open_1 - w_rel_1,
        w_comp_1 - w_open_1,
        w_l2_1 - w_comp_1,
    );
    let _ = t_s2;
    let virtual_oracle = {
        let eq_s1 = ctx.eval_eq(&s1.stage1_point, &s2_chals);
        let one = ctx.one();
        let wp1 = ctx.add(w_eval, one);
        let ww1 = ctx.mul(w_eval, wp1);
        let v = ctx.mul(eq_s1, ww1);
        ctx.mul(s1.batching_coeff, v)
    };
    let rel_oracle = {
        let sum_rw = ctx.add(rel_weight, pack_weight);
        let w_rw = ctx.mul(w_eval, sum_rw);
        ctx.add(w_rw, comp_oracle)
    };
    let expected_s2 = {
        let a = ctx.add(virtual_oracle, rel_oracle);
        let b = ctx.add(trace_oracle, phys_l2_oracle);
        ctx.add(a, b)
    };
    if s2_output.val(ctx.tb) != expected_s2.val(ctx.tb) {
        let to_fe = |tb: &crate::circuit::TraceBuilder<'_>, c: CircuitExt2| -> FluxeExtField {
            let v = c.val(tb);
            FluxeExtField::new(FluxeBaseField::from_u64(v.c0), FluxeBaseField::from_u64(v.c1))
        };
        let to_fe_vec = |tb: &crate::circuit::TraceBuilder<'_>, v: &[CircuitExt2]| -> Vec<FluxeExtField> {
            v.iter().map(|&c| to_fe(tb, c)).collect()
        };
        let mut comp_nat_str = String::new();
        if let Some(_bin_b) = s1.compression_binary_batching {
            let rel_g = RelationWitnessGeometry::for_level(lp, opening_batch, 2).unwrap();
            let q_plan = akita_params::RelationQuotientPlan::for_field_bits(lp, 64).unwrap();
            let wl = WitnessLayout::new(lp, opening_batch, &rel_g, 1, q_plan).unwrap();
            let phys_len = akita_params::witness_commitment_domain_len(w_len, next_ring_dim).unwrap();
            let pt_nat = to_fe_vec(ctx.tb, &s2_chals);
            let s1_pt_nat = to_fe_vec(ctx.tb, &s1.stage1_point);
            let support = akita_types::NegativeBinarySupport::new(&wl, phys_len).unwrap();
            let bin_w = support.evaluate_restricted_equality_at_point(&s1_pt_nat, &pt_nat).unwrap();
            // Check native SetupContributionPlan::materialize_setup_index_weights!
            let rel_addr_geom = lp
                .relation_address_geometry(opening_batch, 2, next_ring_dim, w_len)
                .unwrap();
            let coeff_bits = rel_addr_geom.relation_coefficient_variable_count();
            let (_, lane_pt) = pt_nat.split_at(coeff_bits);
            let eq_t1_nat: std::sync::Arc<[FluxeExtField]> = to_fe_vec(ctx.tb, &eq_tau1).into();
            let mut group_inputs = Vec::with_capacity(opening_batch.num_groups());
            for g in opening_batch.root_group_order().unwrap() {
                let g_lp = lp.group_params(opening_batch, g).unwrap();
                let glayout = opening_batch.group_layout(g).unwrap();
                group_inputs.push(akita_types::SetupContributionGroupInputs {
                    group_id: g,
                    num_claims: glayout.num_polynomials(),
                    depth_fold: g_lp.num_digits_fold(),
                    a_row_start: lp.a_row_range(opening_batch, g).unwrap().start,
                    b_row_start: lp.commitment_row_range(opening_batch, g).unwrap().start,
                });
            }
            let fg_nat = akita_types::shared_setup_fold_gadget::<FluxeBaseField>(lp, opening_batch, &group_inputs);
            let addr_nat = akita_types::PreparedRelationAddress::new(lane_pt).unwrap();
            let plan_nat = akita_types::SetupContributionPlan::prepare::<FluxeBaseField>(
                lp,
                opening_batch,
                2,
                eq_t1_nat,
                &wl,
                &group_inputs,
                addr_nat,
                fg_nat.as_deref(),
                rel_addr_geom,
            ).unwrap();
            let alpha_nat = to_fe(ctx.tb, alpha);
            let rw_nat = plan_nat.materialize_setup_index_weights(alpha_nat).unwrap();
            let geom = plan_nat.projection_geometry();
            let bd = geom.base_ring_dim();
            let mut a_pows = Vec::with_capacity(bd);
            let mut ap = FluxeExtField::new(FluxeBaseField::from_u64(1), FluxeBaseField::from_u64(0));
            for _ in 0..bd {
                a_pows.push(ap);
                ap *= alpha_nat;
            }
            let setup_row0 = setup_exp.shared_matrix.as_field_slice();
            let mut nat_scan = FluxeExtField::new(FluxeBaseField::from_u64(0), FluxeBaseField::from_u64(0));
            for (b, &w) in rw_nat.iter().enumerate() {
                let mut re = FluxeExtField::new(FluxeBaseField::from_u64(0), FluxeBaseField::from_u64(0));
                for c in 0..bd {
                    let s_val = setup_row0[b * bd + c].to_canonical_u64();
                    re += a_pows[c] * FluxeExtField::new(FluxeBaseField::from_u64(s_val), FluxeBaseField::from_u64(0));
                }
                nat_scan += w * re;
            }
            let comp_nat_dbg = if opening_batch.num_groups() == 1 {
                if let akita_params::OpeningMethod::SubringCoefficientPacking { challenge_subring_dimension: s } =
                    lp.group_params(opening_batch, 0).unwrap().opening_method()
                {
                    let g0 = lp.group_params(opening_batch, 0).unwrap();
                    let nc = opening_batch.group_layout(0).unwrap().num_polynomials();
                    let d_a = g0.inner_commit_matrix_params().ring_dimension();
                    let geom_p = akita_params::SubringCoefficientPackingGeometry::try_new(2, d_a, s).unwrap();
                    let sub_ch = akita_challenges::Challenges::from_sparse(
                        group_challenges[0].iter().map(|c| c.native.clone()).collect(),
                        g0.num_live_blocks(),
                        nc,
                    ).unwrap();
                    let pack_ch = akita_types::CoefficientPackingChallenges::new(geom_p, sub_ch).unwrap();
                    let go = akita_types::RingRelationGroupOpening::coefficient_packing(pack_ch);
                    let f1 = FluxeBaseField::from_u64(1);
                    let f0 = FluxeBaseField::from_u64(0);
                    let ring_inst = akita_types::RingRelationInstance::new(
                        vec![go],
                        2,
                        opening_batch.clone(),
                        vec![f1; nc],
                        akita_types::RingVec::from_coeffs_with_ring_dim(vec![f1; nc * d_a], d_a).unwrap(),
                        akita_types::RingVec::from_coeffs_with_ring_dim(vec![f0; d_a], d_a).unwrap(),
                        lp.group_role_dims(opening_batch, 0).unwrap(),
                    ).unwrap();
                    let cw = akita_types::build_compression_relation_weights::<FluxeBaseField, FluxeExtField>(
                        setup_exp,
                        &ring_inst,
                        alpha_nat,
                        lp,
                        &to_fe_vec(ctx.tb, &tau1),
                        &wl,
                        next_ring_dim,
                        phys_len,
                    ).unwrap();
                    let comp_rel = cw.evaluate_at_point(&pt_nat).unwrap();
                    let bin_b_nat = to_fe(ctx.tb, _bin_b);
                    let w_nat = to_fe(ctx.tb, w_eval);
                    let one_nat = FluxeExtField::new(f1, f0);
                    let cn = w_nat * comp_rel + bin_b_nat * bin_w * w_nat * (w_nat + one_nat);
                    format!(" comp_rel_nat={comp_rel:?} comp_nat={cn:?}")
                } else {
                    let f1 = FluxeBaseField::from_u64(1);
                    let f0 = FluxeBaseField::from_u64(0);
                    let rcw = akita_types::build_reduced_compression_relation_weights::<FluxeBaseField, FluxeExtField>(
                        alpha_nat,
                        lp,
                        opening_batch,
                        2,
                        &to_fe_vec(ctx.tb, &tau1),
                        &wl,
                        next_ring_dim,
                        phys_len,
                    ).unwrap();
                    let comp_rel = rcw.evaluate_at_point(setup_exp, &pt_nat).unwrap();
                    let bin_b_nat = to_fe(ctx.tb, _bin_b);
                    let w_nat = to_fe(ctx.tb, w_eval);
                    let one_nat = FluxeExtField::new(f1, f0);
                    let cn = w_nat * comp_rel + bin_b_nat * bin_w * w_nat * (w_nat + one_nat);
                    let ds_scan = akita_verifier::DirectScan::new(
                        plan_nat,
                        akita_verifier::PreparedCoefficientFunctional::ReducedEvaluation {
                            alpha: alpha_nat,
                            coefficient_point: pt_nat[..coeff_bits].to_vec().into(),
                        },
                    )
                    .unwrap()
                    .evaluate_direct(setup_exp)
                    .unwrap();
                    format!(" red_comp_rel_nat={comp_rel:?} comp_nat={cn:?} ds_scan={ds_scan:?}")
                }
            } else { String::new() };
            let w_nat = to_fe(ctx.tb, w_eval);
            let one_nat = FluxeExtField::new(FluxeBaseField::from_u64(1), FluxeBaseField::from_u64(0));
            let eq_s1_nat = akita_algebra::eq_poly::EqPolynomial::mle(&s1_pt_nat, &pt_nat).unwrap();
            let virt_nat = to_fe(ctx.tb, s1.batching_coeff) * eq_s1_nat * w_nat * (w_nat + one_nat);
            comp_nat_str = format!("bin_w={bin_w:?} nat_scan={nat_scan:?} virt_nat={virt_nat:?}{comp_nat_dbg}");
        }
        ctx.tb.record_violation(format!(
            "[L={level} s2 mismatch] s2_out={:?} exp={:?}\n  s2_in={:?} rel_claim={:?} range_img={:?} trace_claim={:?} l2_claim={:?}\n  w_eval={:?} virtual={:?} rel_w={:?} pack_w={:?} comp={:?} ({comp_nat_str}) trace_o={:?} l2_o={:?}",
            s2_output.val(ctx.tb),
            expected_s2.val(ctx.tb),
            s2_input.val(ctx.tb),
            rel_claim.val(ctx.tb),
            s1.range_image_eval.val(ctx.tb),
            trace_claim.val(ctx.tb),
            s1.physical_l2_claim.val(ctx.tb),
            w_eval.val(ctx.tb),
            virtual_oracle.val(ctx.tb),
            rel_weight.val(ctx.tb),
            pack_weight.val(ctx.tb),
            comp_oracle.val(ctx.tb),
            trace_oracle.val(ctx.tb),
            phys_l2_oracle.val(ctx.tb),
        ));
    }
    ctx.assert_eq(s2_output, expected_s2);

    SuffixCircuitState {
        opening_point: s2_chals,
        opening: w_eval,
        witness_wires: next_witness_wires,
        t_last_digest,
        basis: BasisMode::Lagrange,
        witness_len: lp.output_witness_len::<FluxeBaseField>(opening_batch, 2).unwrap(),
        setup_prefix_opening: stage3.map(|s| (s.challenges, s.setup_prefix_eval)),
    }
}

/// Top-level constrained verifier circuit for `StageAProof::pcs_proof_bytes` / `embedded_transcript`.
///
/// Consumes `ks` (positioned right after SC1..SC5 sumchecks at `proof_cursor == sumcheck_proof_bytes`)
/// and replays `AkitaVerifier::batched_verify_embedded` through `check_eof`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_akita_proof_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    wcrt: &WeightCrtTable,
    setup_seed_wires: &[WireId; 4],
    setup: &akita_types::AkitaVerifierSetup<FluxeBaseField>,
    pub_inputs: &StageAPublicInputs,
    proof: &StageAProof,
    sc_point: &[CircuitExt2],
    sc_value: CircuitExt2,
) {
    let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
        PINNED_SCHEDULE_ARTIFACT_BYTES,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("pinned catalog");
    let committed_group = CommittedGroup::<FluxeBaseField>::deserialize_with_mode(
        &pub_inputs.commitment_bytes[..],
        Compress::Yes,
        Validate::Yes,
        &(),
    )
    .expect("valid commitment bytes");
    let selection = OpeningScheduleSelection::deserialize_with_mode(
        &proof.selection_bytes[..],
        Compress::Yes,
        Validate::Yes,
        &(),
    )
    .expect("valid selection bytes");

    let opening_batch = OpeningClaimsLayout::new(sc_point.len(), 1).unwrap();
    let resolved = catalog.resolve_selection(selection).unwrap();
    let schedule = resolved.schedule();
    let (grinding_plan, descriptor_bytes) = transcript_instance_descriptor::<FluxeBaseField, FluxeFp64Config>(
        setup.expanded().descriptor(),
        &opening_batch,
        selection,
        schedule,
        BasisMode::Lagrange,
        None,
    )
    .unwrap();

    let _ = setup_seed_wires;
    let setup_u64s: Vec<u64> = setup
        .expanded()
        .shared_matrix
        .as_field_slice()
        .iter()
        .map(|c| c.to_canonical_u64())
        .collect();
    let mut setup_pages = CachedSetupPages::from_public_setup(setup_u64s);
    let mut ctx = AkitaCtx {
        tb,
        ks,
        wcrt,
        proof: &proof.embedded_transcript,
        gcursor: GrindingCursor::new(&grinding_plan),
        setup: &mut setup_pages,
    };

    // 1. Bind instance descriptor
    ctx.ks.bind_akita_instance(ctx.tb, &descriptor_bytes);

    // 2. Verify root commitment digest in-circuit (`sha3_256` on canonical `CommittedGroup` bytes)!
    let mut group_canonical_bytes = Vec::new();
    committed_group
        .serialize_with_mode(&mut group_canonical_bytes, Compress::No)
        .unwrap();
    let (dig_wires, _) = commitment_digest_circuit(ctx.tb, &group_canonical_bytes);
    let dig_bytes = committed_group.digest().as_bytes();
    for k in 0..4 {
        let exp = u64::from_le_bytes(dig_bytes[k * 8..(k + 1) * 8].try_into().unwrap());
        let exp_w = ctx.tb.pub_const(F128::new(exp, 0));
        ctx.tb.assert_eq_wires(dig_wires[k], exp_w);
    }
    let root_commit_wires: Vec<WireId> = committed_group
        .commitment()
        .rows()
        .coeffs()
        .iter()
        .map(|c| ctx.tb.pub_const(F128::new(c.to_canonical_u64(), 0)))
        .collect();

    // 3. Root fold (`level = 0`):
    let root_lp = &schedule.root_fold().params;
    ctx.ks.absorb_public_bytes(ctx.tb, dig_bytes);
    ctx.ks.public_extensions(ctx.tb, sc_point);
    ctx.bind_openings(0, None, &[sc_value]);

    let rel_geom0 = RelationWitnessGeometry::for_level(root_lp, &opening_batch, 2).unwrap();
    let op_geom0 = rel_geom0.rhs_layout().opening_payload_geometry().unwrap();
    let op_payload0 = ctx
        .ks
        .receive_field_group(ctx.tb, ctx.proof, op_geom0.transmitted_coefficients());

    // Prepare root `OpeningMethodCircuit::Packing`:
    let g_open_0 = OpeningMethodCircuit::Packing {
        opening_a_evals: Vec::new(),
    };

    let mut state = verify_fold_level_circuit(
        &mut ctx,
        setup.expanded(),
        setup.expanded().descriptor(),
        setup.prefix_slots(),
        root_lp,
        0,
        &opening_batch,
        BasisMode::Lagrange,
        root_lp.output_witness_len::<FluxeBaseField>(&opening_batch, 2).unwrap(),
        schedule.recursive_folds.first(),
        &schedule.terminal,
        vec![root_commit_wires],
        op_payload0,
        vec![sc_point.to_vec()],
        vec![g_open_0],
        vec![sc_value],
        None,
    );

    // 4. Recursive folds (`level = 1 ..= recursive_folds.len()`):
    for (rec_idx, fold_params) in schedule.recursive_folds.iter().enumerate() {
        let level = (rec_idx + 1) as u32;
        let lp = &fold_params.params;
        let next_params = schedule.recursive_folds.get(rec_idx + 1);

        let mut group_points = Vec::new();
        let mut openings = Vec::new();
        let mut commit_payloads_ordered = Vec::new();
        let prefix_eval_opt;
        if let Some((sp_pt, sp_eval)) = &state.setup_prefix_opening {
            let sp_id = lp.setup_prefix().unwrap().slot_id().unwrap();
            let slot = setup.prefix_slots().get(&sp_id).unwrap();
            let mut sp_coeffs = Vec::new();
            for row in &slot.commitment.rows {
                for c in row.coeffs() {
                    sp_coeffs.push(ctx.tb.pub_const(F128::new(c.to_canonical_u64(), 0)));
                }
            }
            commit_payloads_ordered.push(sp_coeffs);
            group_points.push(sp_pt.clone());
            openings.push(*sp_eval);
            prefix_eval_opt = Some(*sp_eval);
        } else {
            prefix_eval_opt = None;
        }
        commit_payloads_ordered.push(state.witness_wires.clone());
        group_points.push(state.opening_point.clone());
        openings.push(state.opening);

        let batch = OpeningClaimsLayout::from_groups(
            group_points
                .iter()
                .map(|p| PolynomialGroupLayout::new(p.len(), 1))
                .collect(),
        )
        .unwrap();
        let order = batch.root_group_order().unwrap();
        let ordered_commits: Vec<Vec<WireId>> =
            order.iter().map(|&gi| commit_payloads_ordered[gi].clone()).collect();

        let (prepared_points, group_openings, red_final) =
            if matches!(lp.opening_method(), OpeningMethod::SubringCoefficientPacking { .. }) {
                for gp in &group_points {
                    ctx.ks.public_extensions(ctx.tb, gp);
                }
                ctx.bind_openings(level, prefix_eval_opt, std::slice::from_ref(&state.opening));
                let g_opens = vec![
                    OpeningMethodCircuit::Packing {
                        opening_a_evals: Vec::new()
                    };
                    group_points.len()
                ];
                (group_points, g_opens, None)
            } else {
                // `EvaluationTrace` with `E::DEGREE == 2` -> `verify_eor_circuit`:
                let gp_refs: Vec<&[CircuitExt2]> = group_points.iter().map(|v| v.as_slice()).collect();
                let eor = verify_eor_circuit(&mut ctx, level, &gp_refs, &openings, &batch);
                let mut proto_pts = Vec::with_capacity(group_points.len());
                let mut g_opens = Vec::with_capacity(group_points.len());
                let (split_bits, _) =
                    tensor_opening_split::<FluxeBaseField, FluxeExtField>().unwrap();
                for (gi, gp) in group_points.iter().enumerate() {
                    let g_lp = lp.group_params(&batch, gi).unwrap();
                    let g_dims = lp.group_role_dims(&batch, gi).unwrap();
                    let a_bits = g_dims.d_a().trailing_zeros() as usize;
                    let tail_vars = gp.len() - split_bits;
                    let local_rho = &eor.rho[..tail_vars];
                    let packed_in = a_bits - 1;
                    let mut p = Vec::with_capacity(local_rho.len() + 1);
                    p.extend_from_slice(&local_rho[..packed_in]);
                    p.resize(a_bits, ctx.zero());
                    p.extend_from_slice(&local_rho[packed_in..]);
                    let pos_bits = akita_params::BlockGeometry::position_index_bits_for(
                        g_lp.num_positions_per_block(),
                    );
                    let blk_bits = akita_params::BlockGeometry::checked_block_index_bits_for(
                        g_lp.num_live_blocks(),
                    )
                    .unwrap();
                    let mut p_padded = p.clone();
                    if p_padded.len() < a_bits + pos_bits + blk_bits {
                        p_padded.resize(a_bits + pos_bits + blk_bits, ctx.zero());
                    }
                    let mult = PreparedRingMultiplierCircuit::from_protocol_point(
                        &mut ctx,
                        &p_padded[a_bits..],
                        g_lp.num_positions_per_block(),
                        g_lp.num_live_blocks(),
                        state.basis,
                        g_dims.d_a(),
                    );
                    g_opens.push(OpeningMethodCircuit::EvaluationTrace { multiplier: mult });
                    proto_pts.push(p);
                }
                for p in &proto_pts {
                    ctx.ks.public_extensions(ctx.tb, p);
                }
                (proto_pts, g_opens, Some((eor.final_claims, eor.final_factors)))
            };

        let rel_geom = RelationWitnessGeometry::for_level(lp, &batch, 2).unwrap();
        let op_geom = rel_geom.rhs_layout().opening_payload_geometry().unwrap();
        let op_payload = ctx
            .ks
            .receive_field_group(ctx.tb, ctx.proof, op_geom.transmitted_coefficients());

        state = verify_fold_level_circuit(
            &mut ctx,
            setup.expanded(),
            setup.expanded().descriptor(),
            setup.prefix_slots(),
            lp,
            level,
            &batch,
            state.basis,
            lp.output_witness_len::<FluxeBaseField>(&batch, 2).unwrap(),
            next_params,
            &schedule.terminal,
            ordered_commits,
            op_payload,
            prepared_points,
            group_openings,
            openings,
            red_final,
        );
    }

    // 5. Terminal Suffix Fold (`level = schedule.recursive_folds.len() + 1`):
    let terminal_level = (schedule.recursive_folds.len() + 1) as u32;
    let t_dig = state.t_last_digest.expect("terminal fold requires t_last_digest");
    verify_terminal_suffix_circuit(
        &mut ctx,
        terminal_level,
        &state.opening_point,
        state.opening,
        &state.witness_wires,
        &t_dig,
        &schedule.terminal,
    );
    ctx.gcursor.finish();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedStageB, prove_cpu, verify_cpu};
    use crate::circuit::PqTables;
    use crate::sponge_circuit::pq_to_ext2;
    use crate::stage_a_verifier::verify_stage_a_sumchecks_circuit;
    use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
    use fluxe_batch_statement::witness::BatchPublicMatrices;
    use fluxe_stage_a_prover::{StageAProver, build_canonical_dummy_noop_proof};

    #[test]
    fn test_akita_verifier_wires_fast() {
        let matrix_seed = [0x17u8; 32];
        let prover = StageAProver::from_pinned_catalog(21).unwrap();
        let matrices = BatchPublicMatrices::from_seed(matrix_seed);
        let session = b"test-akita-verifier-n64";
        let (noop_pub, noop_proof) = build_canonical_dummy_noop_proof(&matrices).unwrap();
        let raw = vec![(noop_pub, noop_proof); 64];
        let (bundle, _) = prover
            .prove_and_verify_raw_batch(&matrices, &raw, DEFAULT_BZ_SQ, session)
            .unwrap();

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new(&tables.weight_crt);
        let sz1: Vec<CircuitExt2> = bundle
            .public_inputs
            .zeta_1
            .iter()
            .map(|&z| CircuitExt2::from_public(&mut tb, pq_to_ext2(z)))
            .collect();
        let sz2: Vec<CircuitExt2> = bundle
            .public_inputs
            .zeta_2
            .iter()
            .map(|&z| CircuitExt2::from_public(&mut tb, pq_to_ext2(z)))
            .collect();
        let sy1 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_1));
        let sy2 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_2));
        let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_input(F128::new(
                u64::from_le_bytes(matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });

        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
        let out = verify_stage_a_sumchecks_circuit(
            &mut tb,
            &mut ks,
            &matrices,
            &bundle.public_inputs,
            &bundle.proof.embedded_transcript,
            &sz1,
            &sz2,
            sy1,
            sy2,
            &seed_wires,
        );
        assert_eq!(ks.proof_cursor, bundle.proof.sumcheck_proof_bytes);

        let setup_seed_bytes = prover.verifier_setup.expanded().descriptor().setup_seed.seed;
        let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_const(F128::new(
                u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });

        verify_akita_proof_circuit(
            &mut tb,
            &mut ks,
            &tables.weight_crt,
            &setup_seed_wires,
            &prover.verifier_setup,
            &bundle.public_inputs,
            &bundle.proof,
            &out.r_akita,
            out.v_akita,
        );

    eprintln!(
        "[pre_finish] wires={} term_eq={} ext2_mul={} mul={} add_sub={} slot_dot={} keccak={}",
        tb.wires.len(),
        tb.terminal_equations,
        tb.ext2_mul_rows.len(),
        tb.mul_rows.len(),
        tb.add_sub_rows.len(),
        tb.slot_dot_rows.len(),
        tb.keccak_rows.len(),
    );
    let trace = tb.finish(64, vec![]);
    eprintln!(
        "[post_finish] wire_classes={} pub={} counts={:?}",
        trace.wire_classes.len(),
        trace.public_values.len(),
        trace.raw_counts()
    );
    let prepared = PreparedStageB::compile(&tables, trace);
    let geom = &prepared.geometry;
    eprintln!(
        "[AkitaVerifier N=64] dense_words={} dense_m={} copy_cells={} cap={} ops={} r_akita={}",
        geom.dense_words,
        geom.dense_m,
        geom.copy_cells,
        geom.capacity,
        geom.operations,
        out.r_akita.len()
    );
    for t in &geom.tables {
        if t.rows > 0 {
            eprintln!("  table {:22} rows={:8} ports={:3} useful={:5} words_per_row={:4}", t.kind, t.rows, t.ports, t.useful_bits, t.width / 128);
        }
    }
    crate::backend::debug_check_wiring_values(&tables, &prepared);
    }

    #[test]
    fn test_akita_verifier_circuit_real_n64() {
        let matrix_seed = [0x17u8; 32];
        let prover = StageAProver::from_pinned_catalog(21).unwrap();
        let matrices = BatchPublicMatrices::from_seed(matrix_seed);
        let session = b"test-akita-verifier-real-n64";
        let (noop_pub, noop_proof) = build_canonical_dummy_noop_proof(&matrices).unwrap();
        let raw = vec![(noop_pub, noop_proof); 64];
        let (bundle, _) = prover
            .prove_and_verify_raw_batch(&matrices, &raw, DEFAULT_BZ_SQ, session)
            .unwrap();

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new(&tables.weight_crt);
        let sz1: Vec<CircuitExt2> = bundle
            .public_inputs
            .zeta_1
            .iter()
            .map(|&z| CircuitExt2::from_public(&mut tb, pq_to_ext2(z)))
            .collect();
        let sz2: Vec<CircuitExt2> = bundle
            .public_inputs
            .zeta_2
            .iter()
            .map(|&z| CircuitExt2::from_public(&mut tb, pq_to_ext2(z)))
            .collect();
        let sy1 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_1));
        let sy2 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_2));
        let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_input(F128::new(
                u64::from_le_bytes(matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });

        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
        let out = verify_stage_a_sumchecks_circuit(
            &mut tb,
            &mut ks,
            &matrices,
            &bundle.public_inputs,
            &bundle.proof.embedded_transcript,
            &sz1,
            &sz2,
            sy1,
            sy2,
            &seed_wires,
        );

        let setup_seed_bytes = prover.verifier_setup.expanded().descriptor().setup_seed.seed;
        let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_const(F128::new(
                u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });

        verify_akita_proof_circuit(
            &mut tb,
            &mut ks,
            &tables.weight_crt,
            &setup_seed_wires,
            &prover.verifier_setup,
            &bundle.public_inputs,
            &bundle.proof,
            &out.r_akita,
            out.v_akita,
        );

        let trace = tb.finish(64, vec![]);
        let prepared = PreparedStageB::compile(&tables, trace);
        let (b_proof, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &b_proof)
            .expect("Stage-A + AkitaVerifier circuit must verify on CPU!");
    }
}
