//! Genuine, fully constrained Stage-B circuit verifier for `AkitaVerifier::batched_verify_embedded`
//! (`root`, `recursive_folds`, `RingSwitch`, `Stage1` + `PhysicalL2`, `Stage2` + `DirectScan`, `Stage3`,
//! and `Terminal` with `EOR`, `GolombStep`, `LastBlockRecovery`, `A_terminal * z`, and `verify_terminal_trace`).
//!
//! ZERO stubs or unconstrained replays: every challenge (`alpha`, `tau0`, `tau1`, `Stage1..3`, `FoldChallenge`,
//! `EOR`, PoW nonces) is derived in-circuit on `KeccakSpongeCircuit` from `AkitaAggProof::embedded_transcript`,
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
    CachedSetupPages, CircuitExt2, KeccakSpongeCircuit, SetupMleBinding,
    commitment_digest_circuit, dot_dual_with_slot_dot, dot_public_setup_view_with_ext2_slot_dot,
    field_digest_circuit, flush_deferred_setup_dots_sumcheck, unpack_pair64,
    verify_akita_compressed_sumcheck_circuit, verify_akita_eq_factored_sumcheck_circuit,
};
use crate::tables::{
    FP64_MODULUS, WeightCrtTable, add_u192, div_rem_fp64_u192, fp64_add, fp64_mul, fp64_sub,
};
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
use lnps_batch_statement::config::{
    AggBaseField, AggExtField, AggFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
};
use jolt_field::Ring;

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
    pub(crate) alpha_chal_cache:
        std::collections::HashMap<(u32, u32, u32, usize), Vec<CircuitExt2>>,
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
        CircuitExt2::from_const(self.tb, crate::tables::Fp64Ext2::new(v % FP64_MODULUS, 0))
    }

    #[inline]
    pub(crate) fn from_ext(&mut self, v: AggExtField) -> CircuitExt2 {
        CircuitExt2::from_const(
            self.tb,
            crate::tables::Fp64Ext2::new(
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
    pub(crate) dense_wires: Vec<WireId>,
    /// Packed ternary selector blocks (`d / 64` blocks × 4 `F128` words), output directly
    /// by `SparseToDense64Table` for 20x cheaper evaluation via `FastBoolTernary64Table`.
    pub(crate) sel_blocks: Vec<[WireId; 4]>,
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

#[inline]
fn inv_fact_u64(k: usize) -> u64 {
    static INV_FACT: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    let tbl = INV_FACT.get_or_init(|| {
        let mut out = [0u64; 256];
        for i in 0..256 {
            let (fact_i, _) = crate::tables::FactLookup256Table::eval(i as u8);
            out[i] = mod_inv_u64(fact_i);
        }
        out
    });
    tbl[k]
}

/// Computes `C(pos_w, k) mod p` in-circuit in `O(1)` (`2` muls + `2` `FactLookup256` rows for `k >= 3`),
/// assuming `k - 1 <= pos_w < 256` (guaranteed by strictly increasing `pos_0 < pos_1 < ... < d <= 256`,
/// and enforced by `FactLookup256` constraining its input `< 256`).
fn binomial_poly_circuit(tb: &mut TraceBuilder<'_>, pos_w: WireId, k: usize) -> WireId {
    if k == 0 {
        return tb.pub_const(F128::ONE);
    }
    if k == 1 {
        return pos_w;
    }
    if k == 2 {
        let one_w = tb.pub_const(F128::ONE);
        let diff = tb.emit_add_sub(pos_w, one_w, true);
        let prod = tb.emit_mul(pos_w, diff);
        let inv2_w = tb.pub_const(F128::new(inv_fact_u64(2), 0));
        return tb.emit_mul(prod, inv2_w);
    }
    let km1_w = tb.pub_const(F128::new((k - 1) as u64, 0));
    let shifted = tb.emit_add_sub(pos_w, km1_w, true);
    let (fact_p, _) = tb.emit_fact_lookup256(pos_w);
    let (_, inv_fact_pmk) = tb.emit_fact_lookup256(shifted);
    let prod = tb.emit_mul(fact_p, inv_fact_pmk);
    let inv_k_w = tb.pub_const(F128::new(inv_fact_u64(k), 0));
    tb.emit_mul(prod, inv_k_w)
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

/// Extracts `(signs_w, r_lo0_w, r_lo1_w, r_hi_w)` for one candidate at fixed bit offset `start`.
/// All three rank limbs are strictly `< 2^40 << p` (32b, 32b, `<= 40b`), avoiding any mod-`p`
/// wrap-around when comparing 128-bit ranks against `rank_space`.
fn extract_candidate_bits_3limb(
    tb: &mut TraceBuilder<'_>,
    msg_words: &[WireId],
    msg_vals: &[u64],
    start: usize,
    weight: usize,
    rank_bits: usize,
) -> (WireId, WireId, WireId, WireId) {
    let zero_w = tb.pub_const(F128::ZERO);
    let signs_w = extract_candidate_bits_circuit(tb, msg_words, msg_vals, start, weight);
    let b0 = rank_bits.min(32);
    let r_lo0_w = extract_candidate_bits_circuit(tb, msg_words, msg_vals, start + weight, b0);
    let r_lo1_w = if rank_bits > 32 {
        let b1 = (rank_bits - 32).min(32);
        extract_candidate_bits_circuit(tb, msg_words, msg_vals, start + weight + 32, b1)
    } else {
        zero_w
    };
    let r_hi_w = if rank_bits > 64 {
        extract_candidate_bits_circuit(tb, msg_words, msg_vals, start + weight + 64, rank_bits - 64)
    } else {
        zero_w
    };
    (signs_w, r_lo0_w, r_lo1_w, r_hi_w)
}

/// Batch-invariant exact comparison `(h, m, l) < (rh, rm, rl)` where every limb is `< 2^40 << p`.
/// Returns a constrained boolean `WireId` (`1` iff strictly less, `0` iff greater-or-equal).
fn cmp_lt_3limb_circuit(
    tb: &mut TraceBuilder<'_>,
    h: WireId,
    m: WireId,
    l: WireId,
    rh: u64,
    rm: u64,
    rl: u64,
) -> WireId {
    let one_w = tb.pub_const(F128::ONE);
    let zero_w = tb.pub_const(F128::ZERO);
    let bound40_w = tb.pub_const(F128::new((1u64 << 40) - 1, 0));

    let cmp_one = |tb: &mut TraceBuilder<'_>, x_w: WireId, c: u64| -> (WireId, WireId) {
        let xv = tb.wires[x_w.0 as usize].val.lo;
        let lt_v = u64::from(xv < c);
        let eq_v = u64::from(xv == c);
        let gt_v = u64::from(xv > c);
        let lt_w = tb.new_wire(F128::new(lt_v, 0));
        let eq_w = tb.new_wire(F128::new(eq_v, 0));
        let gt_w = tb.new_wire(F128::new(gt_v, 0));
        // Booleanity of lt, eq, gt and partition of unity lt + eq + gt == 1
        let (nl, ne) = tb.emit_add_sub_pair(one_w, lt_w, true, one_w, eq_w, true);
        let ng = tb.emit_add_sub(one_w, gt_w, true);
        let (bl, be) = tb.emit_mul_pair(lt_w, nl, eq_w, ne);
        let bg = tb.emit_mul(gt_w, ng);
        tb.assert_eq_wires(bl, zero_w);
        tb.assert_eq_wires(be, zero_w);
        tb.assert_eq_wires(bg, zero_w);
        let s0 = tb.emit_add_sub(lt_w, eq_w, false);
        let s1 = tb.emit_add_sub(s0, gt_w, false);
        tb.assert_eq_wires(s1, one_w);

        let cw = tb.pub_const(F128::new(c, 0));
        let (c_m_x, x_m_c) = tb.emit_add_sub_pair(cw, x_w, true, x_w, cw, true);
        let eq_chk = tb.emit_mul(eq_w, x_m_c);
        tb.assert_eq_wires(eq_chk, zero_w);
        let (c_m_x_m1, x_m_c_m1) = tb.emit_add_sub_pair(c_m_x, one_w, true, x_m_c, one_w, true);
        let (t_lt, t_gt) = tb.emit_mul_pair(lt_w, c_m_x_m1, gt_w, x_m_c_m1);
        let diff = tb.emit_add_sub(t_lt, t_gt, false);
        tb.emit_word_check(diff, bound40_w, 4);
        (lt_w, eq_w)
    };

    let (lt_h, eq_h) = cmp_one(tb, h, rh);
    let (lt_m, eq_m) = cmp_one(tb, m, rm);
    let (lt_l, _eq_l) = cmp_one(tb, l, rl);

    let (eq_h_lt_m, eq_hm) = tb.emit_mul_pair(eq_h, lt_m, eq_h, eq_m);
    let eq_hm_lt_l = tb.emit_mul(eq_hm, lt_l);
    let p0 = tb.emit_add_sub(lt_h, eq_h_lt_m, false);
    tb.emit_add_sub(p0, eq_hm_lt_l, false)
}

/// Decodes one candidate `(signs_w, r_lo0_w, r_lo1_w, r_hi_w)` into `d` dense `Fp64` wires
/// with 100% batch-invariant wiring (`pm2` `lt` checks + `SparseToDense64Table`).
/// When `gate_w_opt = Some(act_w)`, the final colex rank equality is gated by `act_w` so inactive
/// padded pool slots pass cleanly with a dummy witness `0..weight`.
#[allow(clippy::too_many_arguments)]
fn decode_candidate_to_dense(
    tb: &mut TraceBuilder<'_>,
    d: usize,
    a: usize,
    b: usize,
    pm1_space: u128,
    signs_w: WireId,
    r_lo0_w: WireId,
    r_lo1_w: WireId,
    r_hi_w: WireId,
    positions: &[u32],
    gate_w_opt: Option<WireId>,
) -> (Vec<WireId>, Vec<[WireId; 4]>) {
    let weight = a + b;
    assert_eq!(positions.len(), weight);
    assert!(weight <= crate::tables::SparseToDense64Table::MAX_W);
    assert!(d == 64 || d == 128 || d == 256);

    let zero_w = tb.pub_const(F128::ZERO);
    let one_w = tb.pub_const(F128::ONE);
    let pow32_w = tb.pub_const(F128::new(1u64 << 32, 0));
    let pow64_mod_w = tb.pub_const(F128::new(59, 0)); // 2^64 == 59 mod (2^64 - 59)
    let d_m1_w = tb.pub_const(F128::new((d - 1) as u64, 0));

    // 1. Check pos[0..a] strictly increasing < d and compute colex sum `pm1_colex`
    let mut pos_wires = Vec::with_capacity(weight);
    let mut pm1_colex = zero_w;
    for i in 0..a {
        let p = positions[i] as u64;
        let pw = tb.new_wire(F128::new(p, 0));
        tb.emit_word_check(pw, d_m1_w, 4);
        if i > 0 {
            let prev = pos_wires[i - 1];
            let diff = tb.emit_add_sub(pw, prev, true);
            let diff_m1 = tb.emit_add_sub(diff, one_w, true);
            tb.emit_word_check(diff_m1, d_m1_w, 4);
        }
        let c_term = binomial_poly_circuit(tb, pw, i + 1);
        pm1_colex = tb.emit_add_sub(pm1_colex, c_term, false);
        pos_wires.push(pw);
    }

    // 2. If b > 0, check pm2 complement indices via a `sk_bits`-level `Select256` binary mux
    //    bracket lookup on packed `PairPack64(P[k], P[k+1])` pairs (where
    //    `P = [0, pos[0]+1, ..., pos[a-1]+1, d+1]`), proving `P[sk] <= p` and `p + 2 <= P[sk+1]`
    //    (exact `pos[sk-1] < p < pos[sk]`). `Select256` constrains every index bit to `{0, 1}`.
    let mut pm2_colex = zero_w;
    if b > 0 {
        let dm_a1_w = tb.pub_const(F128::new((d - a - 1) as u64, 0));
        let d_w = tb.pub_const(F128::new(d as u64, 0));
        let dp1_w = tb.pub_const(F128::new((d + 1) as u64, 0));
        let two_w = tb.pub_const(F128::new(2, 0));
        let a_w = tb.pub_const(F128::new(a as u64, 0));

        // Build `P[0..=a+1]` and packed `q_pair[k] = PairPack64(P[k], P[k + 1])` padded to
        // `tree_len = (a+1).next_power_of_two()`.
        let mut p_pad = Vec::with_capacity(a + 2);
        p_pad.push(zero_w);
        for &pw_a in &pos_wires[..a] {
            p_pad.push(tb.emit_add_sub(pw_a, one_w, false));
        }
        p_pad.push(dp1_w);

        let tree_len = (a + 1).next_power_of_two();
        let sk_bits = tree_len.ilog2() as usize;
        let mut q_pair = Vec::with_capacity(tree_len);
        for k in 0..=a {
            q_pair.push(tb.emit_pair_pack(p_pad[k], p_pad[k + 1]));
        }
        let q_last = *q_pair.last().unwrap();
        q_pair.resize(tree_len, q_last);

        let mut u_wires = Vec::with_capacity(b);
        for i in 0..b {
            let p = positions[a + i] as usize;
            let skipped = positions[..a].iter().filter(|&&q| (q as usize) < p).count();
            let u = p - skipped;
            let pw = tb.new_wire(F128::new(p as u64, 0));
            tb.emit_word_check(pw, d_m1_w, 4);
            let uw = tb.new_wire(F128::new(u as u64, 0));
            tb.emit_word_check(uw, dm_a1_w, 4);
            if i > 0 {
                let prev_u = u_wires[i - 1];
                let du = tb.emit_add_sub(uw, prev_u, true);
                let du_m1 = tb.emit_add_sub(du, one_w, true);
                tb.emit_word_check(du_m1, dm_a1_w, 4);
            }
            let sk_w = tb.emit_add_sub(pw, uw, true);
            if a + 1 < tree_len {
                tb.emit_word_check(sk_w, a_w, 4);
            }

            let q_sel = if sk_bits == 0 {
                tb.assert_eq_wires(sk_w, zero_w);
                q_pair[0]
            } else {
                // Decompose `sk = p - u` into `sk_bits` bits; each bit is passed as `cond` to
                // `Select256`, which enforces `bit in {0, 1}`.
                let mut bits = Vec::with_capacity(sk_bits);
                for bit in 0..sk_bits {
                    let bv = ((skipped >> bit) & 1) as u64;
                    bits.push(tb.new_wire(F128::new(bv, 0)));
                }
                let mut sk_recon = bits[sk_bits - 1];
                for bit in (0..(sk_bits - 1)).rev() {
                    let doubled = tb.emit_add_sub(sk_recon, sk_recon, false);
                    sk_recon = tb.emit_add_sub(doubled, bits[bit], false);
                }
                tb.assert_eq_wires(sk_recon, sk_w);

                // Binary mux tree over `q_pair[0..tree_len]` using 2-lane `Select256`.
                let mut cur = q_pair.clone();
                for &b_bit in &bits {
                    let half = cur.len() / 2;
                    let mut next = Vec::with_capacity(half);
                    let mut k = 0usize;
                    while k + 1 < half {
                        let [s0, s1] = tb.emit_select256(
                            b_bit,
                            [cur[2 * k + 1], cur[2 * k + 3]],
                            [cur[2 * k], cur[2 * k + 2]],
                        );
                        next.push(s0);
                        next.push(s1);
                        k += 2;
                    }
                    if k < half {
                        let [s0, _] = tb.emit_select256(
                            b_bit,
                            [cur[2 * k + 1], zero_w],
                            [cur[2 * k], zero_w],
                        );
                        next.push(s0);
                    }
                    cur = next;
                }
                debug_assert_eq!(cur.len(), 1);
                cur[0]
            };

            let (left_w, right_w) = unpack_pair64(tb, q_sel);

            // Bracket inequalities: `left_w <= p` (`p - left_w in [0, d]`) and
            // `p + 2 <= right_w` (`right_w - p - 2 in [0, d]`)!
            let (l_gap, r_raw) = tb.emit_add_sub_pair(pw, left_w, true, right_w, pw, true);
            let r_gap = tb.emit_add_sub(r_raw, two_w, true);
            tb.emit_word_check(l_gap, d_w, 4);
            tb.emit_word_check(r_gap, d_w, 4);

            let c_term = binomial_poly_circuit(tb, uw, i + 1);
            pm2_colex = tb.emit_add_sub(pm2_colex, c_term, false);
            u_wires.push(uw);
            pos_wires.push(pw);
        }
    }

    // 3. Constrain `pm1_colex + pm2_colex * C(d, a) == (r_lo0 + 2^32 * r_lo1 + 2^64 * r_hi) mod p`
    let (lo1_s, hi_s) = tb.emit_mul_pair(r_lo1_w, pow32_w, r_hi_w, pow64_mod_w);
    let r_lo_fp64 = tb.emit_add_sub(r_lo0_w, lo1_s, false);
    let rank_fp64 = tb.emit_add_sub(r_lo_fp64, hi_s, false);
    let pm1_space_fp64 = tb.pub_const(F128::new((pm1_space % u128::from(FP64_MODULUS)) as u64, 0));
    let pm2_scaled = tb.emit_mul(pm2_colex, pm1_space_fp64);
    let rank_comb = tb.emit_add_sub(pm1_colex, pm2_scaled, false);
    if let Some(act_w) = gate_w_opt {
        let diff = tb.emit_add_sub(rank_comb, rank_fp64, true);
        let gated = tb.emit_mul(act_w, diff);
        tb.assert_eq_wires(gated, zero_w);
    } else {
        tb.assert_eq_wires(rank_comb, rank_fp64);
    }

    // 4. Pack `pos_wires[0..weight]` into 8 x 48-bit chunks (`4` `F128` words) via shift-free
    //    `F128TowerMul(byte, X^{8*s}, acc)` and map to `d` dense canonical `Fp64` wires via `SparseToDense64Table`!
    let mut pos_u64_wires = [zero_w; 8];
    for c in 0..8usize {
        let mut acc = zero_w;
        for s in 0..6usize {
            let idx = c * 6 + s;
            if idx < weight {
                if s == 0 {
                    acc = pos_wires[idx];
                } else {
                    let sh = tb.pub_const(F128::new(1u64 << (8 * s), 0));
                    acc = tb.emit_f128_fma(pos_wires[idx], sh, acc);
                }
            }
        }
        pos_u64_wires[c] = acc;
    }
    let pos_words: [WireId; 4] =
        std::array::from_fn(|i| tb.emit_pair_pack(pos_u64_wires[2 * i], pos_u64_wires[2 * i + 1]));
    let active_mask = (1u64 << weight) - 1;
    let pm2_mask = ((1u64 << weight) - 1) ^ ((1u64 << a) - 1);
    let active_mask_w = tb.pub_const(F128::new(active_mask, 0));
    let signs_active_w = tb.emit_pair_pack(signs_w, active_mask_w);

    let mut dense = Vec::with_capacity(d);
    let mut sel_blocks = Vec::with_capacity(d / 64);
    for blk in 0..(d / 64) {
        let pm2_blk_w = tb.pub_const(F128::new(pm2_mask, blk as u64));
        let (chunk, sel_blk) = tb.emit_sparse_to_dense64(pos_words, signs_active_w, pm2_blk_w);
        dense.extend_from_slice(&chunk);
        sel_blocks.push(sel_blk);
    }
    (dense, sel_blocks)
}

struct OpNormTwiddles {
    stage1: [[[u64; 3]; 8]; 4],
    stage2_t0: [[[u64; 3]; 4]; 8],
    stage2_t1_e: [[[u64; 3]; 4]; 8],
    stage2_t1_o: [[[u64; 3]; 4]; 8],
}

fn cached_op_norm_twiddles(d: usize) -> &'static OpNormTwiddles {
    static TW64: std::sync::OnceLock<OpNormTwiddles> = std::sync::OnceLock::new();
    static TW128: std::sync::OnceLock<OpNormTwiddles> = std::sync::OnceLock::new();
    let build = |dim: usize| -> OpNormTwiddles {
        const Q1: u32 = 24;
        const Q2: u32 = 24;
        let sc1 = (1u64 << Q1) as f64;
        let sc2 = (1u64 << Q2) as f64;
        let s0_cnt = dim / 16;
        let h0 = s0_cnt / 2;
        let m_cnt = s0_cnt;
        let pi_over_d = std::f64::consts::PI / (dim as f64);
        let fp_signed = |v: i64| -> u64 {
            if v >= 0 {
                v as u64
            } else {
                FP64_MODULUS - ((-v) as u64)
            }
        };
        let pack = |c_i64: i64, s_i64: i64| -> [u64; 3] {
            [fp_signed(c_i64), fp_signed(s_i64), fp_signed(c_i64 + s_i64)]
        };
        let mut tw = OpNormTwiddles {
            stage1: [[[0; 3]; 8]; 4],
            stage2_t0: [[[0; 3]; 4]; 8],
            stage2_t1_e: [[[0; 3]; 4]; 8],
            stage2_t1_o: [[[0; 3]; 4]; 8],
        };
        for s0 in 0..h0 {
            for m in 1..m_cnt {
                let ang = ((4 * s0 + 1) * (8 * m)) as f64 * pi_over_d;
                let c_i64 = (ang.cos() * sc1).round() as i64;
                let s_i64 = (ang.sin() * sc1).round() as i64;
                tw.stage1[s0][m] = pack(c_i64, s_i64);
            }
        }
        for s0 in 0..s0_cnt {
            for r in 1..4 {
                let ang = ((4 * s0 + 1) * (2 * r)) as f64 * pi_over_d;
                let c_i64 = (ang.cos() * sc2).round() as i64;
                let s_i64 = (ang.sin() * sc2).round() as i64;
                tw.stage2_t0[s0][r] = pack(c_i64, s_i64);
            }
            for r in 0..4 {
                let ang_e = ((4 * s0 + 1) * (2 * r + 1)) as f64 * pi_over_d;
                let ce = (ang_e.cos() * sc2).round() as i64;
                let se = (ang_e.sin() * sc2).round() as i64;
                tw.stage2_t1_e[s0][r] = pack(ce, se);
                let ang_o = ang_e + std::f64::consts::FRAC_PI_4;
                let co = (ang_o.cos() * sc2).round() as i64;
                let so = (ang_o.sin() * sc2).round() as i64;
                tw.stage2_t1_o[s0][r] = pack(co, so);
            }
        }
        tw
    };
    match d {
        64 => TW64.get_or_init(|| build(64)),
        128 => TW128.get_or_init(|| build(128)),
        _ => panic!("op_norm FFT supports d in {{64, 128}}"),
    }
}

/// 100% batch-invariant, exact 2-stage radix-4 + `s0`-symmetry fixed-point operator-norm check
/// over `dense[0..d]` (`d in {64, 128}`). When `active_w == 1`:
/// - `is_acc_w == 1` proves `norm2[k] <= cap_acc` for ALL `k in 0..d/2`.
/// - `is_acc_w == 0` proves `norm2[k_fail] > cap_rej` for a witnessed `k_fail in 0..d/2`.
/// When `active_w == 0`, returns `0` cleanly without failing either inequality.
fn op_norm_is_accepted_circuit(
    tb: &mut TraceBuilder<'_>,
    d: usize,
    dense: &[WireId],
    threshold: u64,
    is_acc_val: bool,
    active_w: WireId,
) -> WireId {
    assert!(d == 64 || d == 128, "op_norm FFT supports d in {{64, 128}}");
    const Q1: u32 = 24;
    const Q2: u32 = 24;
    const Q_OUT: u32 = 24;
    let tw = cached_op_norm_twiddles(d);
    let sc1_w = tb.pub_const(F128::new(1u64 << Q1, 0));
    let sc2_w = tb.pub_const(F128::new(1u64 << Q2, 0));
    let half_sc_w = tb.pub_const(F128::new(1u64 << (Q_OUT - 1), 0));
    let rem_cap_w = tb.pub_const(F128::new(1u64 << Q_OUT, 0));
    let bias30_w = tb.pub_const(F128::new(1u64 << 30, 0));
    let cap31_w = tb.pub_const(F128::new(1u64 << 31, 0));

    let thresh_sq = threshold * threshold * (1u64 << (2 * Q_OUT));
    let slack = 1u64 << 40; // 2^{-8} = 3.91e-3 in 2^{48} units (>220x larger than max 2-stage error 1.7e-5)
    let cap_acc = thresh_sq + slack;
    let cap_rej = thresh_sq.saturating_sub(slack);
    let half_d = d / 2;
    let s0_cnt = d / 16; // 8 for d=128, 4 for d=64
    let h0 = s0_cnt / 2; // 4 for d=128, 2 for d=64
    let m_cnt = s0_cnt;  // 8 for d=128, 4 for d=64

    let zero_w = tb.pub_const(F128::ZERO);
    let one_w = tb.pub_const(F128::ONE);
    let cap_acc_w = tb.pub_const(F128::new(cap_acc, 0));
    let cap_rej_p1_w = tb.pub_const(F128::new(cap_rej + 1, 0));
    let bound62_w = tb.pub_const(F128::new((1u64 << 62) - 1, 0));

    let signed_from_fp = |v: u64| -> i128 {
        if v <= FP64_MODULUS / 2 {
            v as i128
        } else {
            (v as i128) - (FP64_MODULUS as i128)
        }
    };
    let fp_from_i128 = |v: i128| -> u64 {
        if v >= 0 {
            v as u64
        } else {
            FP64_MODULUS - ((-v) as u64)
        }
    };

    // Karatsuba complex multiply `(a + i*b) * (cw + i*sw)` using 3 muls (`1` Mul2 + `1` PMMul) instead of 4 (`2` Mul2s)!
    let cmul_const = |tb: &mut TraceBuilder<'_>,
                      ar: WireId,
                      ai: WireId,
                      t: [u64; 3]|
     -> (WireId, WireId) {
        let cw = tb.pub_const(F128::new(t[0], 0));
        let sw = tb.pub_const(F128::new(t[1], 0));
        let cs_w = tb.pub_const(F128::new(t[2], 0));
        let (ac, bs) = tb.emit_mul_pair(ar, cw, ai, sw);
        let a_sum = tb.emit_add_sub(ar, ai, false);
        let prod_sum = tb.emit_mul(a_sum, cs_w);
        let (re, ac_p_bs) = tb.emit_add_sub_pair(ac, bs, true, ac, bs, false);
        let im = tb.emit_add_sub(prod_sum, ac_p_bs, true);
        (re, im)
    };

    // Stage 1: B[par][s0][r] = sum_{m=0}^{M-1} (c[2(4m+r)+par] + i*c[...+d/2]) * round(2^Q1 * exp(i*pi*(4*s0+1)*8*m/d))
    // Exploiting s0 vs s0 + H0 symmetry: exp(i*pi*4*H0*8*m/d) = (-1)^m.
    let mut b_tbl = [[[(zero_w, zero_w); 4]; 8]; 2];
    for par in 0..2 {
        for s0 in 0..h0 {
            for r in 0..4 {
                let idx0 = 2 * r + par;
                let (mut ev_r, mut ev_i) =
                    tb.emit_mul_pair(dense[idx0], sc1_w, dense[idx0 + half_d], sc1_w);
                let mut od_r = zero_w;
                let mut od_i = zero_w;
                let mut first_od = true;
                for m in 1..m_cnt {
                    let idx = 2 * (4 * m + r) + par;
                    let (tr, ti) =
                        cmul_const(tb, dense[idx], dense[idx + half_d], tw.stage1[s0][m]);
                    if m % 2 == 0 {
                        let (nr, ni) = tb.emit_add_sub_pair(ev_r, tr, false, ev_i, ti, false);
                        ev_r = nr;
                        ev_i = ni;
                    } else if first_od {
                        od_r = tr;
                        od_i = ti;
                        first_od = false;
                    } else {
                        let (nr, ni) = tb.emit_add_sub_pair(od_r, tr, false, od_i, ti, false);
                        od_r = nr;
                        od_i = ni;
                    }
                }
                let (br0, br1) = tb.emit_add_sub_pair(ev_r, od_r, false, ev_r, od_r, true);
                let (bi0, bi1) = tb.emit_add_sub_pair(ev_i, od_i, false, ev_i, od_i, true);
                b_tbl[par][s0][r] = (br0, bi0);
                b_tbl[par][s0 + h0][r] = (br1, bi1);
            }
        }
    }

    // Stage 2: twiddles + exact radix-4 butterfly + sound integer rescale (2^{48} -> 2^{24}) + square
    let mut norm2_wires = [zero_w; 64];
    let shift_half = 1i128 << (Q_OUT - 1);
    let shift_full = 1i128 << Q_OUT;

    for s0 in 0..s0_cnt {
        // T0: r = 0 scales by 2^Q2; r = 1..4 multiply by exp(i*pi*(4*s0+1)*(2*r)/d)
        let mut t0 = [(zero_w, zero_w); 4];
        t0[0] = tb.emit_mul_pair(b_tbl[0][s0][0].0, sc2_w, b_tbl[0][s0][0].1, sc2_w);
        for r in 1..4 {
            t0[r] = cmul_const(tb, b_tbl[0][s0][r].0, b_tbl[0][s0][r].1, tw.stage2_t0[s0][r]);
        }

        // T1_e (for s1 in {0, 2}) and T1_o (shifted by +pi/4, for s1 in {1, 3})
        let mut t1_e = [(zero_w, zero_w); 4];
        let mut t1_o = [(zero_w, zero_w); 4];
        for r in 0..4 {
            let (br, bi) = b_tbl[1][s0][r];
            t1_e[r] = cmul_const(tb, br, bi, tw.stage2_t1_e[s0][r]);
            t1_o[r] = cmul_const(tb, br, bi, tw.stage2_t1_o[s0][r]);
        }

        // Exact 4-point DFT on t0 -> ev[0..4]
        let (p0r, m0r) = tb.emit_add_sub_pair(t0[0].0, t0[2].0, false, t0[0].0, t0[2].0, true);
        let (p0i, m0i) = tb.emit_add_sub_pair(t0[0].1, t0[2].1, false, t0[0].1, t0[2].1, true);
        let (p1r, m1r) = tb.emit_add_sub_pair(t0[1].0, t0[3].0, false, t0[1].0, t0[3].0, true);
        let (p1i, m1i) = tb.emit_add_sub_pair(t0[1].1, t0[3].1, false, t0[1].1, t0[3].1, true);
        let (ev0r, ev2r) = tb.emit_add_sub_pair(p0r, p1r, false, p0r, p1r, true);
        let (ev0i, ev2i) = tb.emit_add_sub_pair(p0i, p1i, false, p0i, p1i, true);
        let (ev1r, ev3r) = tb.emit_add_sub_pair(m0r, m1i, true, m0r, m1i, false);
        let (ev1i, ev3i) = tb.emit_add_sub_pair(m0i, m1r, false, m0i, m1r, true);
        let ev = [(ev0r, ev0i), (ev1r, ev1i), (ev2r, ev2i), (ev3r, ev3i)];

        // Exact half-butterfly on t1_e -> od0, od2 (= i * (pe0 - pe1))
        let (pe0r, pe0i) = tb.emit_add_sub_pair(t1_e[0].0, t1_e[2].0, false, t1_e[0].1, t1_e[2].1, false);
        let (pe1r, pe1i) = tb.emit_add_sub_pair(t1_e[1].0, t1_e[3].0, false, t1_e[1].1, t1_e[3].1, false);
        let (od0r, od2_pr) = tb.emit_add_sub_pair(pe0r, pe1r, false, pe0r, pe1r, true);
        let (od0i, od2_pi) = tb.emit_add_sub_pair(pe0i, pe1i, false, pe0i, pe1i, true);
        // od2 = (-od2_pi, od2_pr)
        let (od2r, _) = tb.emit_add_sub_pair(zero_w, od2_pi, true, zero_w, zero_w, false);

        // Exact half-butterfly on t1_o -> od1 (= mo0 + i*mo1), od3 (= i*(mo0 - i*mo1))
        let (mo0r, mo0i) = tb.emit_add_sub_pair(t1_o[0].0, t1_o[2].0, true, t1_o[0].1, t1_o[2].1, true);
        let (mo1r, mo1i) = tb.emit_add_sub_pair(t1_o[1].0, t1_o[3].0, true, t1_o[1].1, t1_o[3].1, true);
        let (od1r, od3_pr) = tb.emit_add_sub_pair(mo0r, mo1i, true, mo0r, mo1i, false);
        let (od1i, od3_pi) = tb.emit_add_sub_pair(mo0i, mo1r, false, mo0i, mo1r, true);
        // od3 = (-od3_pi, od3_pr)
        let (od3r, _) = tb.emit_add_sub_pair(zero_w, od3_pi, true, zero_w, zero_w, false);

        let od = [
            (od0r, od0i),
            (od1r, od1i),
            (od2r, od2_pr),
            (od3r, od3_pr),
        ];

        for s1 in 0..4 {
            let s = s0_cnt * s1 + s0;
            let (er, ei) = ev[s1];
            let (orr, ori) = od[s1];
            let (raw_kr, raw_kpr) = tb.emit_add_sub_pair(er, orr, false, er, orr, true);
            let (raw_ki, raw_kpi) = tb.emit_add_sub_pair(ei, ori, false, ei, ori, true);

            // Rescale raw (2^{48}) -> rounded (2^{24}) with exact integer range checks on
            // both quotient `q_s in [-2^30, 2^30]` and remainder `raw - q_s*2^24 + 2^23 in [0, 2^24]`.
            for &(k_idx, rr_w, ii_w) in &[
                (2 * s, raw_kr, raw_ki),
                (half_d - 1 - 2 * s, raw_kpr, raw_kpi),
            ] {
                let rr_s_val =
                    (signed_from_fp(tb.wires[rr_w.0 as usize].val.lo) + shift_half).div_euclid(shift_full);
                let ii_s_val =
                    (signed_from_fp(tb.wires[ii_w.0 as usize].val.lo) + shift_half).div_euclid(shift_full);
                let qr_w = tb.new_wire(F128::new(fp_from_i128(rr_s_val), 0));
                let qi_w = tb.new_wire(F128::new(fp_from_i128(ii_s_val), 0));

                let (qr_b, qi_b) = tb.emit_add_sub_pair(qr_w, bias30_w, false, qi_w, bias30_w, false);
                tb.emit_word_check(qr_b, cap31_w, 4);
                tb.emit_word_check(qi_b, cap31_w, 4);

                let (qr_sc, qi_sc) = tb.emit_mul_pair(qr_w, sc2_w, qi_w, sc2_w);
                let (dr, di) = tb.emit_add_sub_pair(rr_w, qr_sc, true, ii_w, qi_sc, true);
                let (rem_r, rem_i) =
                    tb.emit_add_sub_pair(dr, half_sc_w, false, di, half_sc_w, false);
                tb.emit_word_check(rem_r, rem_cap_w, 4);
                tb.emit_word_check(rem_i, rem_cap_w, 4);

                let (r2, i2) = tb.emit_mul_pair(qr_w, qr_w, qi_w, qi_w);
                norm2_wires[k_idx] = tb.emit_add_sub(r2, i2, false);
            }
        }
    }

    let act_bool = tb.wires[active_w.0 as usize].val.lo != 0;
    let acc_v = u64::from(act_bool && is_acc_val);
    let is_acc_w = tb.new_wire(F128::new(acc_v, 0));
    let one_m_acc = tb.emit_add_sub(one_w, is_acc_w, true);
    let chk_b = tb.emit_mul(is_acc_w, one_m_acc);
    tb.assert_eq_wires(chk_b, zero_w);

    // Constrain `is_acc_w == 0` when `active_w == 0`: `(1 - active_w) * is_acc_w == 0`
    let one_m_act = tb.emit_add_sub(one_w, active_w, true);
    let (chk_inact, act_rej) = tb.emit_mul_pair(one_m_act, is_acc_w, active_w, one_m_acc);
    tb.assert_eq_wires(chk_inact, zero_w);

    // If accepted (`is_acc_w == 1`): every `norm2[k] <= cap_acc`
    for k in (0..half_d).step_by(2) {
        let (g0, g1) = tb.emit_mul_pair(is_acc_w, norm2_wires[k], is_acc_w, norm2_wires[k + 1]);
        tb.emit_word_check(g0, cap_acc_w, 4);
        tb.emit_word_check(g1, cap_acc_w, 4);
    }

    // If rejected (`act_rej == 1`): witness one-hot `oh[k_fail]` with `norm2[k_fail] >= cap_rej + 1`
    let k_fail = if act_bool && !is_acc_val {
        (0..half_d)
            .max_by_key(|&k| tb.wires[norm2_wires[k].0 as usize].val.lo)
            .unwrap()
    } else {
        0
    };
    let mut oh_sum = zero_w;
    let mut sel_norm2 = zero_w;
    for k in 0..half_d {
        let ov = u64::from(k == k_fail);
        let ow = tb.new_wire(F128::new(ov, 0));
        let one_m_o = tb.emit_add_sub(one_w, ow, true);
        let (ob, term) = tb.emit_mul_pair(ow, one_m_o, ow, norm2_wires[k]);
        tb.assert_eq_wires(ob, zero_w);
        let (ns, nn) = tb.emit_add_sub_pair(oh_sum, ow, false, sel_norm2, term, false);
        oh_sum = ns;
        sel_norm2 = nn;
    }
    tb.assert_eq_wires(oh_sum, one_w);
    let excess = tb.emit_add_sub(sel_norm2, cap_rej_p1_w, true);
    let gated_excess = tb.emit_mul(act_rej, excess);
    tb.emit_word_check(gated_excess, bound62_w, 4);

    is_acc_w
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
    if std::env::var_os("PQ_PROFILE").is_some() {
        eprintln!(
            "[PQ_PROFILE] sample_sparse L{level} g{group}: total={total} d={d} a={a} b={b} rej={}",
            family.rejection().is_some()
        );
    }
    let cbits = stream.candidate_bits();
    let rank_bits = cbits - weight;
    let pm1_space = binomial_u128(d, a);
    let pm2_space = binomial_u128(d - a, b);
    let rank_space = pm1_space * pm2_space;

    // Fast path: unfiltered family (`family.rejection().is_none()`), already 100% batch-invariant.
    if family.rejection().is_none() {
        if !ctx.tb.record_wiring && total >= 16 {
            use rayon::prelude::{IntoParallelIterator, ParallelIterator};
            let mut out = Vec::with_capacity(total);
            // Run candidate 0 on `ctx.tb` first so `sink_const(0)` and `sink_const(1)` are
            // already populated in `ctx.tb.const_cache` & `ctx.tb.sink_const_cache`.
            {
                let chal = &decoded[0];
                let (signs_w, r_lo0_w, r_lo1_w, r_hi_w) =
                    extract_candidate_bits_3limb(ctx.tb, &msg_words, &msg_vals, 0, weight, rank_bits);
                let (dense_wires, sel_blocks) = decode_candidate_to_dense(
                    ctx.tb,
                    d,
                    a,
                    b,
                    pm1_space,
                    signs_w,
                    r_lo0_w,
                    r_lo1_w,
                    r_hi_w,
                    &chal.positions,
                    None,
                );
                out.push(CircuitSparseChallenge {
                    native: chal.clone(),
                    dense_wires,
                    sel_blocks,
                });
            }
            let rem = total - 1;
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_sz = (rem / (n_threads * 2)).clamp(8, 128);
            let n_chunks = rem.div_ceil(chunk_sz);
            let wcrt = ctx.wcrt;
            let mode = ctx.tb.mode;
            let msg_is_const: Vec<bool> = msg_words
                .iter()
                .map(|&w| ctx.tb.is_shared_const_wire(w))
                .collect();

            let n_sel_blocks = d / 64;
            let stride = d + n_sel_blocks * 4;

            struct CandChunkOut<'a> {
                tb: TraceBuilder<'a>,
                count: usize,
                /// Flat packed wire values per candidate: `[dense_0..dense_d, sel_0..sel_{4*n_blocks}]`.
                /// All outputs originate from `emit_sparse_to_dense64` (`new_wire`), never `pub_const`.
                wire_vals: Vec<F128>,
            }

            let chunks: Vec<CandChunkOut<'_>> = (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let lo = 1 + ci * chunk_sz;
                    let hi = (lo + chunk_sz).min(total);
                    let cnt = hi - lo;
                    let mut wtb = TraceBuilder::new_witness_only(wcrt, mode);
                    let est_wires = cnt * (weight * 12 + d + 64) + msg_vals.len() + 64;
                    wtb.wires.reserve(est_wires);
                    wtb.is_shared_const.reserve(est_wires);
                    wtb.fact_lookup256_rows.reserve(cnt * (weight * 2));
                    wtb.mul_rows.reserve(cnt * (weight * 2 + 12));
                    wtb.add_sub_rows.reserve(cnt * (weight * 3 + 12));
                    wtb.word_check_rows.reserve(cnt * (weight * 2 + 24));
                    wtb.pair_pack_rows.reserve(cnt * (weight * 4 + 32));
                    wtb.xor_rows.reserve(cnt * 24);
                    wtb.f128_tower_mul_rows.reserve(cnt * weight);
                    wtb.sparse_to_dense64_rows.reserve(cnt * n_sel_blocks);
                    if b > 0 {
                        wtb.select256_rows.reserve(cnt * b * 32);
                    }
                    let local_msg_words: Vec<WireId> = msg_vals
                        .iter()
                        .zip(&msg_is_const)
                        .map(|(&v, &is_c)| {
                            if is_c {
                                wtb.pub_const(F128::new(v, 0))
                            } else {
                                wtb.new_wire(F128::new(v, 0))
                            }
                        })
                        .collect();
                    let mut wire_vals = Vec::with_capacity(cnt * stride);
                    for cand_idx in lo..hi {
                        let chal = &decoded[cand_idx];
                        let start = cand_idx * cbits;
                        let (signs_w, r_lo0_w, r_lo1_w, r_hi_w) = extract_candidate_bits_3limb(
                            &mut wtb,
                            &local_msg_words,
                            &msg_vals,
                            start,
                            weight,
                            rank_bits,
                        );
                        let (dense_wires, sel_blocks) = decode_candidate_to_dense(
                            &mut wtb,
                            d,
                            a,
                            b,
                            pm1_space,
                            signs_w,
                            r_lo0_w,
                            r_lo1_w,
                            r_hi_w,
                            &chal.positions,
                            None,
                        );
                        for &w in &dense_wires {
                            debug_assert!(!wtb.is_shared_const_wire(w));
                            wire_vals.push(wtb.wires[w.0 as usize].val);
                        }
                        for blk in &sel_blocks {
                            for &w in blk {
                                debug_assert!(!wtb.is_shared_const_wire(w));
                                wire_vals.push(wtb.wires[w.0 as usize].val);
                            }
                        }
                    }
                    CandChunkOut {
                        tb: wtb,
                        count: cnt,
                        wire_vals,
                    }
                })
                .collect();

            let mut tbs = Vec::with_capacity(chunks.len());
            let mut meta = Vec::with_capacity(chunks.len());
            for ch in chunks {
                tbs.push(ch.tb);
                meta.push((ch.count, ch.wire_vals));
            }
            ctx.tb.merge_witness_chunks(tbs);
            let mut cand_idx = 1usize;
            for (cnt, wire_vals) in meta {
                let base = ctx.tb.push_new_wires_bulk(&wire_vals);
                for k in 0..cnt {
                    let off = base + (k * stride) as u32;
                    let dense_wires: Vec<WireId> =
                        (0..d).map(|j| WireId(off + j as u32)).collect();
                    let sel_base = off + d as u32;
                    let sel_blocks: Vec<[WireId; 4]> = (0..n_sel_blocks)
                        .map(|blk| {
                            let b_off = sel_base + (blk * 4) as u32;
                            std::array::from_fn(|j| WireId(b_off + j as u32))
                        })
                        .collect();
                    out.push(CircuitSparseChallenge {
                        native: decoded[cand_idx].clone(),
                        dense_wires,
                        sel_blocks,
                    });
                    cand_idx += 1;
                }
            }
            debug_assert_eq!(cand_idx, total);
            return out;
        }
        let mut out = Vec::with_capacity(total);
        for (cand_idx, chal) in decoded.iter().enumerate() {
            let start = cand_idx * cbits;
            let (signs_w, r_lo0_w, r_lo1_w, r_hi_w) =
                extract_candidate_bits_3limb(ctx.tb, &msg_words, &msg_vals, start, weight, rank_bits);
            let (dense_wires, sel_blocks) = decode_candidate_to_dense(
                ctx.tb,
                d,
                a,
                b,
                pm1_space,
                signs_w,
                r_lo0_w,
                r_lo1_w,
                r_hi_w,
                &chal.positions,
                None,
            );
            out.push(CircuitSparseChallenge {
                native: chal.clone(),
                dense_wires,
                sel_blocks,
            });
        }
        return out;
    }

    // Operator-norm rejection path: 100% batch-invariant, zero-grinding deterministic selection.
    // Size `k_inrange` purely from schedule constants `(total, m_cands)` with generous headroom
    // (`total * 4 + 32`, capped at `m_cands`), and allow `pool.len() <= k_inrange` in Pass 2 via
    // a monotone `real_w` gate so neither overflow nor underflow can occur on any honest proof.
    let rej = family.rejection().unwrap();
    let m_cands = stream.candidates();
    let k_inrange: usize = (total * 2 + 24).min(m_cands);
    assert!(k_inrange >= total && k_inrange <= m_cands);

    let rs_lo0 = (rank_space & 0xFFFF_FFFF) as u64;
    let rs_lo1 = ((rank_space >> 32) & 0xFFFF_FFFF) as u64;
    let rs_hi = (rank_space >> 64) as u64;

    let zero_w = ctx.tb.pub_const(F128::ZERO);
    let one_w = ctx.tb.pub_const(F128::ONE);
    let k_inrange_w = ctx.tb.pub_const(F128::new(k_inrange as u64, 0));
    let k_inrange_m1_w = ctx.tb.pub_const(F128::new((k_inrange - 1) as u64, 0));
    let iv_0 = ctx.tb.pub_const(F128::new(
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[0] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[1] as u64) << 32),
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[2] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[3] as u64) << 32),
    ));
    let iv_1 = ctx.tb.pub_const(F128::new(
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[4] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[5] as u64) << 32),
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[6] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[7] as u64) << 32),
    ));

    // Precompute binomial table natively to decode in-range candidates into positions
    let mut binom_tbl = vec![vec![0u128; weight.max(1) + 1]; d + 1];
    for nn in 0..=d {
        binom_tbl[nn][0] = 1;
        for kk in 1..=nn.min(weight.max(1)) {
            binom_tbl[nn][kk] = binom_tbl[nn - 1][kk - 1] + binom_tbl[nn - 1][kk];
        }
    }
    let unrank_colex = |mut r: u128, n_dom: usize, k_cnt: usize| -> Vec<u32> {
        let mut pos = vec![0u32; k_cnt];
        let mut upper = n_dom;
        for kk in (1..=k_cnt).rev() {
            let mut x = kk - 1;
            while x + 1 < upper && binom_tbl[x + 1][kk] <= r {
                x += 1;
            }
            pos[kk - 1] = x as u32;
            r -= binom_tbl[x][kk];
            upper = x;
        }
        pos
    };

    // Native BLAKE3 compression helper matching `emit_blake3_block(h, [m0, m1, 0, 0], 0, blen, 1|2|8)`.
    let blake3_step_nat = |cv: [F128; 2], m0: F128, m1: F128, block_len: u32| -> [F128; 2] {
        let cv_u32: [u32; 8] = [
            cv[0].lo as u32,
            (cv[0].lo >> 32) as u32,
            cv[0].hi as u32,
            (cv[0].hi >> 32) as u32,
            cv[1].lo as u32,
            (cv[1].lo >> 32) as u32,
            cv[1].hi as u32,
            (cv[1].hi >> 32) as u32,
        ];
        let mut m_u32 = [0u32; 16];
        m_u32[0] = m0.lo as u32;
        m_u32[1] = (m0.lo >> 32) as u32;
        m_u32[2] = m0.hi as u32;
        m_u32[3] = (m0.hi >> 32) as u32;
        m_u32[4] = m1.lo as u32;
        m_u32[5] = (m1.lo >> 32) as u32;
        m_u32[6] = m1.hi as u32;
        m_u32[7] = (m1.hi >> 32) as u32;
        let out = flock_hash::blake3_compress(
            &cv_u32,
            &m_u32,
            0,
            block_len,
            1 | 2 | 8,
        );
        [
            F128::new(
                (out[0] as u64) | ((out[1] as u64) << 32),
                (out[2] as u64) | ((out[3] as u64) << 32),
            ),
            F128::new(
                (out[4] as u64) | ((out[5] as u64) << 32),
                (out[6] as u64) | ((out[7] as u64) << 32),
            ),
        ]
    };

    // Pass 1: scan all `m_cands` candidates, hash the first `k_inrange` in-range candidates into `h_scan`.
    struct PoolCand {
        signs: u64,
        r_lo0: u64,
        r_lo1: u64,
        r_hi: u64,
        positions: Vec<u32>,
        is_acc: bool,
    }
    let mut pool: Vec<PoolCand> = Vec::with_capacity(k_inrange);
    let mut h_scan = [iv_0, iv_1];
    let mut cnt_in_w = zero_w;
    let mut cnt_in_val = 0usize;
    let mut match_cursor = 0usize;

    let push_pool_cand = |sv: u64,
                          l0v: u64,
                          l1v: u64,
                          hiv: u64,
                          match_cursor: &mut usize,
                          pool: &mut Vec<PoolCand>| {
        let rank = u128::from(l0v) | (u128::from(l1v) << 32) | (u128::from(hiv) << 64);
        let pm2_r = if b == 0 { 0 } else { rank / pm1_space };
        let pm1_r = rank - pm2_r * pm1_space;
        let mut pos = unrank_colex(pm1_r, d, a);
        if b > 0 {
            let u_vec = unrank_colex(pm2_r, d - a, b);
            for u in u_vec {
                let mut p = u;
                for &q_pos in &pos[..a] {
                    if q_pos <= p {
                        p += 1;
                    }
                }
                pos.push(p);
            }
        }
        let is_acc = if *match_cursor < total {
            let target = &decoded[*match_cursor];
            let mut exp_signs = 0u64;
            for (t, &c) in target.coeffs.iter().enumerate() {
                if c < 0 {
                    exp_signs |= 1u64 << t;
                }
            }
            if sv == exp_signs && pos.as_slice() == target.positions.as_slice() {
                *match_cursor += 1;
                true
            } else {
                false
            }
        } else {
            false
        };
        pool.push(PoolCand {
            signs: sv,
            r_lo0: l0v,
            r_lo1: l1v,
            r_hi: hiv,
            positions: pos,
            is_acc,
        });
    };

    if !ctx.tb.record_wiring && m_cands >= 8 {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        // Run candidate 0 sequentially on `ctx.tb` so `sink_const(0)`/`sink_const(1)` are
        // populated and carried state `(cnt_in_w, h_scan)` transitions to non-const.
        {
            let (signs_w, r_lo0_w, r_lo1_w, r_hi_w) =
                extract_candidate_bits_3limb(ctx.tb, &msg_words, &msg_vals, 0, weight, rank_bits);
            let in_range_w =
                cmp_lt_3limb_circuit(ctx.tb, r_hi_w, r_lo1_w, r_lo0_w, rs_hi, rs_lo1, rs_lo0);
            let need_more_v = u64::from(cnt_in_val < k_inrange);
            let need_more_w = ctx.tb.new_wire(F128::new(need_more_v, 0));
            let one_m_need = ctx.tb.emit_add_sub(one_w, need_more_w, true);
            let chk_nb = ctx.tb.emit_mul(need_more_w, one_m_need);
            ctx.tb.assert_eq_wires(chk_nb, zero_w);
            let (rem_m1, eq_diff) = ctx.tb.emit_add_sub_pair(
                k_inrange_m1_w,
                cnt_in_w,
                true,
                cnt_in_w,
                k_inrange_w,
                true,
            );
            let (g_need, g_done) = ctx.tb.emit_mul_pair(need_more_w, rem_m1, one_m_need, eq_diff);
            ctx.tb.emit_word_check(g_need, k_inrange_m1_w, 4);
            ctx.tb.assert_eq_wires(g_done, zero_w);
            let take_w = ctx.tb.emit_mul(in_range_w, need_more_w);
            let _ = ctx.tb.emit_add_sub(cnt_in_w, take_w, false);
            let m0 = ctx.tb.emit_pair_pack(signs_w, r_lo0_w);
            let m1 = ctx.tb.emit_pair_pack(r_lo1_w, r_hi_w);
            let (h_next, _) =
                ctx.tb
                    .emit_blake3_block(h_scan, [m0, m1, zero_w, zero_w], 0, 32, 1 | 2 | 8);
            h_scan = ctx.tb.emit_select256(take_w, h_next, h_scan);
            if ctx.tb.wires[take_w.0 as usize].val.lo != 0 {
                cnt_in_val += 1;
                let sv = ctx.tb.wires[signs_w.0 as usize].val.lo;
                let l0v = ctx.tb.wires[r_lo0_w.0 as usize].val.lo;
                let l1v = ctx.tb.wires[r_lo1_w.0 as usize].val.lo;
                let hiv = ctx.tb.wires[r_hi_w.0 as usize].val.lo;
                push_pool_cand(sv, l0v, l1v, hiv, &mut match_cursor, &mut pool);
            }
        }

        // Precompute exact carried states `(cnt_in_val, h_scan_val)` for `cand_idx in 1..=m_cands`.
        let read_bits = |bit_offset: usize, width: usize| -> u64 {
            let word_idx = bit_offset / 64;
            let bit_in_word = bit_offset % 64;
            let take_first = (64 - bit_in_word).min(width);
            let p0 = if take_first == 64 {
                msg_vals[word_idx]
            } else {
                (msg_vals[word_idx] >> bit_in_word) & ((1u64 << take_first) - 1)
            };
            if take_first == width {
                p0
            } else {
                let rem = width - take_first;
                let p1 = msg_vals[word_idx + 1] & ((1u64 << rem) - 1);
                p0 | (p1 << take_first)
            }
        };
        let mut p1_states: Vec<(usize, [F128; 2])> = Vec::with_capacity(m_cands);
        let mut cur_h = [
            ctx.tb.wires[h_scan[0].0 as usize].val,
            ctx.tb.wires[h_scan[1].0 as usize].val,
        ];
        p1_states.push((cnt_in_val, cur_h)); // index 0 -> before cand_idx = 1
        for cand_idx in 1..m_cands {
            let start = cand_idx * cbits;
            let sv = read_bits(start, weight);
            let l0v = read_bits(start + weight, rank_bits.min(32));
            let l1v = if rank_bits > 32 {
                read_bits(start + weight + 32, (rank_bits - 32).min(32))
            } else {
                0
            };
            let hiv = if rank_bits > 64 {
                read_bits(start + weight + 64, rank_bits - 64)
            } else {
                0
            };
            let in_range = (hiv, l1v, l0v) < (rs_hi, rs_lo1, rs_lo0);
            if in_range && cnt_in_val < k_inrange {
                cnt_in_val += 1;
                cur_h = blake3_step_nat(cur_h, F128::new(sv, l0v), F128::new(l1v, hiv), 32);
                push_pool_cand(sv, l0v, l1v, hiv, &mut match_cursor, &mut pool);
            }
            p1_states.push((cnt_in_val, cur_h));
        }

        let rem = m_cands - 1;
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_sz = (rem / (n_threads * 2)).clamp(4, 32);
        let n_chunks = rem.div_ceil(chunk_sz);
        let wcrt = ctx.wcrt;
        let mode = ctx.tb.mode;
        let msg_is_const: Vec<bool> = msg_words
            .iter()
            .map(|&w| ctx.tb.is_shared_const_wire(w))
            .collect();

        let p1_tbs: Vec<TraceBuilder<'_>> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let lo = 1 + ci * chunk_sz;
                let hi = (lo + chunk_sz).min(m_cands);
                let mut wtb = TraceBuilder::new_witness_only(wcrt, mode);
                let w_zero = wtb.pub_const(F128::ZERO);
                let w_one = wtb.pub_const(F128::ONE);
                let w_kin = wtb.pub_const(F128::new(k_inrange as u64, 0));
                let w_kin_m1 = wtb.pub_const(F128::new((k_inrange - 1) as u64, 0));
                let local_msg_words: Vec<WireId> = msg_vals
                    .iter()
                    .zip(&msg_is_const)
                    .map(|(&v, &is_c)| {
                        if is_c {
                            wtb.pub_const(F128::new(v, 0))
                        } else {
                            wtb.new_wire(F128::new(v, 0))
                        }
                    })
                    .collect();
                let (mut local_cnt_val, init_h) = p1_states[lo - 1];
                let mut local_cnt_w = wtb.new_wire(F128::new(local_cnt_val as u64, 0));
                let mut local_h = [wtb.new_wire(init_h[0]), wtb.new_wire(init_h[1])];
                for cand_idx in lo..hi {
                    let start = cand_idx * cbits;
                    let (signs_w, r_lo0_w, r_lo1_w, r_hi_w) = extract_candidate_bits_3limb(
                        &mut wtb,
                        &local_msg_words,
                        &msg_vals,
                        start,
                        weight,
                        rank_bits,
                    );
                    let in_range_w = cmp_lt_3limb_circuit(
                        &mut wtb, r_hi_w, r_lo1_w, r_lo0_w, rs_hi, rs_lo1, rs_lo0,
                    );
                    let need_more_v = u64::from(local_cnt_val < k_inrange);
                    let need_more_w = wtb.new_wire(F128::new(need_more_v, 0));
                    let one_m_need = wtb.emit_add_sub(w_one, need_more_w, true);
                    let chk_nb = wtb.emit_mul(need_more_w, one_m_need);
                    wtb.assert_eq_wires(chk_nb, w_zero);
                    let (rem_m1, eq_diff) = wtb.emit_add_sub_pair(
                        w_kin_m1,
                        local_cnt_w,
                        true,
                        local_cnt_w,
                        w_kin,
                        true,
                    );
                    let (g_need, g_done) =
                        wtb.emit_mul_pair(need_more_w, rem_m1, one_m_need, eq_diff);
                    wtb.emit_word_check(g_need, w_kin_m1, 4);
                    wtb.assert_eq_wires(g_done, w_zero);
                    let take_w = wtb.emit_mul(in_range_w, need_more_w);
                    local_cnt_w = wtb.emit_add_sub(local_cnt_w, take_w, false);
                    let m0 = wtb.emit_pair_pack(signs_w, r_lo0_w);
                    let m1 = wtb.emit_pair_pack(r_lo1_w, r_hi_w);
                    let (h_next, _) = wtb.emit_blake3_block(
                        local_h,
                        [m0, m1, w_zero, w_zero],
                        0,
                        32,
                        1 | 2 | 8,
                    );
                    local_h = wtb.emit_select256(take_w, h_next, local_h);
                    if wtb.wires[take_w.0 as usize].val.lo != 0 {
                        local_cnt_val += 1;
                    }
                }
                wtb
            })
            .collect();
        ctx.tb.merge_witness_chunks(p1_tbs);
        let (final_cnt, final_h) = *p1_states.last().unwrap();
        cnt_in_w = ctx.tb.new_wire(F128::new(final_cnt as u64, 0));
        h_scan = [ctx.tb.new_wire(final_h[0]), ctx.tb.new_wire(final_h[1])];
    } else {
        for cand_idx in 0..m_cands {
            let start = cand_idx * cbits;
            let (signs_w, r_lo0_w, r_lo1_w, r_hi_w) =
                extract_candidate_bits_3limb(ctx.tb, &msg_words, &msg_vals, start, weight, rank_bits);
            let in_range_w =
                cmp_lt_3limb_circuit(ctx.tb, r_hi_w, r_lo1_w, r_lo0_w, rs_hi, rs_lo1, rs_lo0);

            let need_more_v = u64::from(cnt_in_val < k_inrange);
            let need_more_w = ctx.tb.new_wire(F128::new(need_more_v, 0));
            let one_m_need = ctx.tb.emit_add_sub(one_w, need_more_w, true);
            let chk_nb = ctx.tb.emit_mul(need_more_w, one_m_need);
            ctx.tb.assert_eq_wires(chk_nb, zero_w);
            // If need_more == 1 -> k_inrange - 1 - cnt_in in [0, k_inrange - 1]
            // If need_more == 0 -> cnt_in == k_inrange
            let (rem_m1, eq_diff) =
                ctx.tb
                    .emit_add_sub_pair(k_inrange_m1_w, cnt_in_w, true, cnt_in_w, k_inrange_w, true);
            let (g_need, g_done) = ctx.tb.emit_mul_pair(need_more_w, rem_m1, one_m_need, eq_diff);
            ctx.tb.emit_word_check(g_need, k_inrange_m1_w, 4);
            ctx.tb.assert_eq_wires(g_done, zero_w);

            let take_w = ctx.tb.emit_mul(in_range_w, need_more_w);
            cnt_in_w = ctx.tb.emit_add_sub(cnt_in_w, take_w, false);

            let m0 = ctx.tb.emit_pair_pack(signs_w, r_lo0_w);
            let m1 = ctx.tb.emit_pair_pack(r_lo1_w, r_hi_w);
            let (h_next, _) =
                ctx.tb
                    .emit_blake3_block(h_scan, [m0, m1, zero_w, zero_w], 0, 32, 1 | 2 | 8);
            h_scan = ctx.tb.emit_select256(take_w, h_next, h_scan);

            if ctx.tb.wires[take_w.0 as usize].val.lo != 0 {
                cnt_in_val += 1;
                let sv = ctx.tb.wires[signs_w.0 as usize].val.lo;
                let l0v = ctx.tb.wires[r_lo0_w.0 as usize].val.lo;
                let l1v = ctx.tb.wires[r_lo1_w.0 as usize].val.lo;
                let hiv = ctx.tb.wires[r_hi_w.0 as usize].val.lo;
                push_pool_cand(sv, l0v, l1v, hiv, &mut match_cursor, &mut pool);
            }
        }
    }
    assert_eq!(
        match_cursor, total,
        "failed to match all accepted candidates within k_inrange={k_inrange} (pool_len={}, m_cands={m_cands})",
        pool.len()
    );
    assert!(pool.len() <= k_inrange);

    // Pass 2: verify `h_pool == h_scan` and `pool_cnt == cnt_in_w`, decode & check operator norm
    // on all `k_inrange` fixed pool slots (trailing slots gated off via monotone `real_w = 0`),
    // and deterministically route the first `total` accepted challenges via DP.
    let mut h_pool = [iv_0, iv_1];
    let mut pool_cnt_w = zero_w;
    let mut prev_real_w = one_w;
    let mut dp = vec![zero_w; total + 1];
    dp[0] = one_w;
    // Route only the 4 compact candidate scalars `(signs, r_lo0, r_lo1, r_hi)` through the
    // `k_inrange x total` DP instead of all `d` dense wires (32x smaller at d=128), then decode
    // the `total` selected candidates to dense wires once after the DP.
    let mut out_cands = vec![[zero_w; 4]; total];
    let dummy_pos: Vec<u32> = (0..weight as u32).collect();

    let emit_pass2_slot = |tb: &mut TraceBuilder<'_>,
                           slot_idx: usize,
                           zero_w: WireId,
                           one_w: WireId,
                           h_pool: &mut [WireId; 2],
                           pool_cnt_w: &mut WireId,
                           prev_real_w: &mut WireId,
                           dp: &mut Vec<WireId>,
                           out_cands: &mut Vec<[WireId; 4]>| {
        let is_real = slot_idx < pool.len();
        let real_w = tb.new_wire(F128::new(u64::from(is_real), 0));
        let (one_m_real, one_m_prev) =
            tb.emit_add_sub_pair(one_w, real_w, true, one_w, *prev_real_w, true);
        let (chk_rb, chk_mono) = tb.emit_mul_pair(real_w, one_m_real, real_w, one_m_prev);
        tb.assert_eq_wires(chk_rb, zero_w);
        tb.assert_eq_wires(chk_mono, zero_w);
        *prev_real_w = real_w;

        let (signs_v, r_lo0_v, r_lo1_v, r_hi_v, cand_pos, cand_acc): (
            u64,
            u64,
            u64,
            u64,
            &[u32],
            bool,
        ) = if let Some(cand) = pool.get(slot_idx) {
            (
                cand.signs,
                cand.r_lo0,
                cand.r_lo1,
                cand.r_hi,
                cand.positions.as_slice(),
                cand.is_acc,
            )
        } else {
            (0, 0, 0, 0, dummy_pos.as_slice(), false)
        };

        let signs_w = tb.new_wire(F128::new(signs_v, 0));
        let r_lo0_w = tb.new_wire(F128::new(r_lo0_v, 0));
        let r_lo1_w = tb.new_wire(F128::new(r_lo1_v, 0));
        let r_hi_w = tb.new_wire(F128::new(r_hi_v, 0));
        let m0 = tb.emit_pair_pack(signs_w, r_lo0_w);
        let m1 = tb.emit_pair_pack(r_lo1_w, r_hi_w);
        let (hn, _) = tb.emit_blake3_block(*h_pool, [m0, m1, zero_w, zero_w], 0, 32, 1 | 2 | 8);
        *h_pool = tb.emit_select256(real_w, hn, *h_pool);

        let (new_pool_cnt, not_done_w) =
            tb.emit_add_sub_pair(*pool_cnt_w, real_w, false, one_w, dp[total], true);
        *pool_cnt_w = new_pool_cnt;
        let active_w = tb.emit_mul(not_done_w, real_w);
        let act_bool = tb.wires[active_w.0 as usize].val.lo != 0;
        let use_pos: &[u32] = if act_bool { cand_pos } else { &dummy_pos };
        let (dense_u, _) = decode_candidate_to_dense(
            tb,
            d,
            a,
            b,
            pm1_space,
            signs_w,
            r_lo0_w,
            r_lo1_w,
            r_hi_w,
            use_pos,
            Some(active_w),
        );
        let is_acc_w = op_norm_is_accepted_circuit(
            tb,
            d,
            &dense_u,
            u64::from(rej.threshold),
            cand_acc && act_bool,
            active_w,
        );

        let mut dp_next = vec![zero_w; total + 1];
        let (not_acc, dp_tot_next) =
            tb.emit_add_sub_pair(one_w, is_acc_w, true, dp_next[total], dp[total], false);
        dp_next[total] = dp_tot_next;
        for t in 0..total {
            let (stay, pick) = tb.emit_mul_pair(dp[t], not_acc, dp[t], is_acc_w);
            let (dn0, dn1) =
                tb.emit_add_sub_pair(dp_next[t], stay, false, dp_next[t + 1], pick, false);
            dp_next[t] = dn0;
            dp_next[t + 1] = dn1;
            let (p0, p1) = tb.emit_mul_pair(pick, signs_w, pick, r_lo0_w);
            let (o0, o1) = tb.emit_add_sub_pair(
                out_cands[t][0],
                p0,
                false,
                out_cands[t][1],
                p1,
                false,
            );
            out_cands[t][0] = o0;
            out_cands[t][1] = o1;
            let (p2, p3) = tb.emit_mul_pair(pick, r_lo1_w, pick, r_hi_w);
            let (o2, o3) = tb.emit_add_sub_pair(
                out_cands[t][2],
                p2,
                false,
                out_cands[t][3],
                p3,
                false,
            );
            out_cands[t][2] = o2;
            out_cands[t][3] = o3;
        }
        *dp = dp_next;
    };

    if !ctx.tb.record_wiring && k_inrange >= 4 {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        // Execute slot 0 sequentially on `ctx.tb` to populate `sink_const(0)`/`sink_const(1)` and
        // all `op_norm` / `decode_candidate_to_dense` constants before parallel worker chunks.
        emit_pass2_slot(
            ctx.tb,
            0,
            zero_w,
            one_w,
            &mut h_pool,
            &mut pool_cnt_w,
            &mut prev_real_w,
            &mut dp,
            &mut out_cands,
        );

        struct Pass2State {
            prev_real: u64,
            h_pool: [F128; 2],
            pool_cnt: u64,
            dp: Vec<u64>,
            out_cands: Vec<[u64; 4]>,
        }
        let mut p2_states: Vec<Pass2State> = Vec::with_capacity(k_inrange);
        let mut st = Pass2State {
            prev_real: ctx.tb.wires[prev_real_w.0 as usize].val.lo,
            h_pool: [
                ctx.tb.wires[h_pool[0].0 as usize].val,
                ctx.tb.wires[h_pool[1].0 as usize].val,
            ],
            pool_cnt: ctx.tb.wires[pool_cnt_w.0 as usize].val.lo,
            dp: dp.iter().map(|&w| ctx.tb.wires[w.0 as usize].val.lo).collect(),
            out_cands: out_cands
                .iter()
                .map(|c| std::array::from_fn(|k| ctx.tb.wires[c[k].0 as usize].val.lo))
                .collect(),
        };
        p2_states.push(Pass2State {
            prev_real: st.prev_real,
            h_pool: st.h_pool,
            pool_cnt: st.pool_cnt,
            dp: st.dp.clone(),
            out_cands: st.out_cands.clone(),
        });
        for slot_idx in 1..k_inrange {
            let is_real = slot_idx < pool.len();
            let real_v = u64::from(is_real);
            let (signs_v, r_lo0_v, r_lo1_v, r_hi_v, cand_acc) =
                if let Some(cand) = pool.get(slot_idx) {
                    (cand.signs, cand.r_lo0, cand.r_lo1, cand.r_hi, cand.is_acc)
                } else {
                    (0, 0, 0, 0, false)
                };
            if is_real {
                st.h_pool = blake3_step_nat(
                    st.h_pool,
                    F128::new(signs_v, r_lo0_v),
                    F128::new(r_lo1_v, r_hi_v),
                    32,
                );
            }
            st.pool_cnt = fp64_add(st.pool_cnt, real_v);
            let not_done_v = fp64_sub(1, st.dp[total]);
            let active_v = fp64_mul(not_done_v, real_v);
            let act_bool = active_v != 0;
            let is_acc_v = u64::from(act_bool && cand_acc);
            let not_acc_v = fp64_sub(1, is_acc_v);
            let mut dp_next = vec![0u64; total + 1];
            dp_next[total] = st.dp[total];
            for t in 0..total {
                let stay = fp64_mul(st.dp[t], not_acc_v);
                let pick = fp64_mul(st.dp[t], is_acc_v);
                dp_next[t] = fp64_add(dp_next[t], stay);
                dp_next[t + 1] = fp64_add(dp_next[t + 1], pick);
                st.out_cands[t][0] = fp64_add(st.out_cands[t][0], fp64_mul(pick, signs_v));
                st.out_cands[t][1] = fp64_add(st.out_cands[t][1], fp64_mul(pick, r_lo0_v));
                st.out_cands[t][2] = fp64_add(st.out_cands[t][2], fp64_mul(pick, r_lo1_v));
                st.out_cands[t][3] = fp64_add(st.out_cands[t][3], fp64_mul(pick, r_hi_v));
            }
            st.dp = dp_next;
            st.prev_real = real_v;
            p2_states.push(Pass2State {
                prev_real: st.prev_real,
                h_pool: st.h_pool,
                pool_cnt: st.pool_cnt,
                dp: st.dp.clone(),
                out_cands: st.out_cands.clone(),
            });
        }

        let rem = k_inrange - 1;
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_sz = rem.div_ceil((n_threads * 2).max(1)).max(1);
        let n_chunks = rem.div_ceil(chunk_sz);
        let wcrt = ctx.wcrt;
        let mode = ctx.tb.mode;
        let p2_tbs: Vec<TraceBuilder<'_>> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let lo = 1 + ci * chunk_sz;
                let hi = (lo + chunk_sz).min(k_inrange);
                let mut wtb = TraceBuilder::new_witness_only(wcrt, mode);
                let w_zero = wtb.pub_const(F128::ZERO);
                let w_one = wtb.pub_const(F128::ONE);
                let init = &p2_states[lo - 1];
                let mut local_h_pool = [wtb.new_wire(init.h_pool[0]), wtb.new_wire(init.h_pool[1])];
                let mut local_pool_cnt = wtb.new_wire(F128::new(init.pool_cnt, 0));
                let mut local_prev_real = wtb.new_wire(F128::new(init.prev_real, 0));
                // Preserve exact `is_shared_const` parity of `dp` and `out_cands` at `slot_idx = lo`.
                let mut local_dp: Vec<WireId> = (0..=total)
                    .map(|t| {
                        if t <= lo {
                            wtb.new_wire(F128::new(init.dp[t], 0))
                        } else {
                            w_zero
                        }
                    })
                    .collect();
                let mut local_out_cands: Vec<[WireId; 4]> = (0..total)
                    .map(|t| {
                        if t < lo {
                            std::array::from_fn(|k| wtb.new_wire(F128::new(init.out_cands[t][k], 0)))
                        } else {
                            [w_zero; 4]
                        }
                    })
                    .collect();
                for slot_idx in lo..hi {
                    emit_pass2_slot(
                        &mut wtb,
                        slot_idx,
                        w_zero,
                        w_one,
                        &mut local_h_pool,
                        &mut local_pool_cnt,
                        &mut local_prev_real,
                        &mut local_dp,
                        &mut local_out_cands,
                    );
                }
                wtb
            })
            .collect();
        ctx.tb.merge_witness_chunks(p2_tbs);
        let fin = p2_states.last().unwrap();
        h_pool = [ctx.tb.new_wire(fin.h_pool[0]), ctx.tb.new_wire(fin.h_pool[1])];
        pool_cnt_w = ctx.tb.new_wire(F128::new(fin.pool_cnt, 0));
        dp[total] = ctx.tb.new_wire(F128::new(fin.dp[total], 0));
        for t in 0..total {
            for k in 0..4 {
                out_cands[t][k] = ctx.tb.new_wire(F128::new(fin.out_cands[t][k], 0));
            }
        }
    } else {
        for slot_idx in 0..k_inrange {
            emit_pass2_slot(
                ctx.tb,
                slot_idx,
                zero_w,
                one_w,
                &mut h_pool,
                &mut pool_cnt_w,
                &mut prev_real_w,
                &mut dp,
                &mut out_cands,
            );
        }
    }

    ctx.tb.assert_eq_wires(pool_cnt_w, cnt_in_w);
    ctx.tb.assert_eq_wires(h_pool[0], h_scan[0]);
    ctx.tb.assert_eq_wires(h_pool[1], h_scan[1]);
    ctx.tb.assert_eq_wires(dp[total], one_w);

    decoded
        .into_iter()
        .zip(out_cands)
        .map(|(native, [signs_w, r_lo0_w, r_lo1_w, r_hi_w])| {
            let (dense_wires, sel_blocks) = decode_candidate_to_dense(
                ctx.tb,
                d,
                a,
                b,
                pm1_space,
                signs_w,
                r_lo0_w,
                r_lo1_w,
                r_hi_w,
                &native.positions,
                None,
            );
            CircuitSparseChallenge {
                native,
                dense_wires,
                sel_blocks,
            }
        })
        .collect()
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
    let (split_bits, width) = tensor_opening_split::<AggBaseField, AggExtField>().unwrap();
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
) -> CircuitExt2 {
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

    // 5. TerminalZPayload + GolombStep (100% batch-invariant fixed wiring):
    //    - Read `len <= group.z_payload_bytes` (`max_zp_words = 3072`) from `ctx.proof`.
    //    - Compute collision-resistant BLAKE3 tape hash `h_tape` over `zp_live[0 .. 2 + total_adv]`
    //      (with `zp_live[i] == 0` enforced for all `i >= n_words`) and absorb `(len_w, h_tape)` into
    //      `ctx.ks` (fixed 5 words; Akita has zero squeezes after TerminalZPayload).
    //    - Chain `group.z_coords` (`16,384`) `GolombStep` rows with witness state wires, hashing
    //      every word advance into `h_stream`, and assert `h_stream == h_tape` + exact bit length.
    let mut z_len = u32::from_le_bytes(
        ctx.proof[ctx.ks.proof_cursor..ctx.ks.proof_cursor + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    ctx.ks.proof_cursor += 4;
    let z_payload_bytes = if z_len == 0 && ctx.tb.mode == crate::circuit::BuildMode::VerifierShape {
        // Canonical all-zero Golomb-Rice stream (`9` zero bits per zero coordinate) for catalog shape compilation.
        z_len = (group.z_coords * (group.z_rice_low_bits as usize + 1)).div_ceil(8);
        vec![0u8; z_len]
    } else {
        assert!(
            z_len <= group.z_payload_bytes,
            "terminal z payload {z_len} exceeds max {}",
            group.z_payload_bytes
        );
        let bytes = ctx.proof[ctx.ks.proof_cursor..ctx.ks.proof_cursor + z_len].to_vec();
        ctx.ks.proof_cursor += z_len;
        bytes
    };

    let z_vals = decode_terminal_z_golomb_payload(&z_payload_bytes, group)
        .expect("valid terminal z Golomb payload");
    assert_eq!(z_vals.len(), group.z_coords);

    eprintln!(
        "[terminal] pre_golomb ms={} wires={}",
        t_term.elapsed().as_millis(),
        ctx.tb.wires.len()
    );
    ctx.tb.profile("akita terminal: pre_golomb");
    t_term = std::time::Instant::now();
    let rice_k = group.z_rice_low_bits;
    assert_eq!(rice_k, 8);

    let zero_w = ctx.tb.pub_const(F128::ZERO);
    let one_w = ctx.tb.pub_const(F128::ONE);
    let eight_w = ctx.tb.pub_const(F128::new(8, 0));
    let seven_w = ctx.tb.pub_const(F128::new(7, 0));
    let sixty_four_w = ctx.tb.pub_const(F128::new(64, 0));
    let p_m1_w = ctx.tb.pub_const(F128::new(FP64_MODULUS - 1, 0));
    let iv_0 = ctx.tb.pub_const(F128::new(
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[0] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[1] as u64) << 32),
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[2] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[3] as u64) << 32),
    ));
    let iv_1 = ctx.tb.pub_const(F128::new(
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[4] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[5] as u64) << 32),
        (flock_prover::r1cs_hashes::blake3::BLAKE3_IV[6] as u64)
            | ((flock_prover::r1cs_hashes::blake3::BLAKE3_IV[7] as u64) << 32),
    ));

    let max_zp_words = group.z_payload_bytes / 8;
    let tape_len = max_zp_words + 2;
    let n_words_nat = z_len.div_ceil(8);
    let mut padded_z_bytes = vec![0u8; tape_len * 8];
    padded_z_bytes[..z_len].copy_from_slice(&z_payload_bytes);
    let zp_native: Vec<u64> = padded_z_bytes
        .chunks_exact(8)
        .map(|ch| u64::from_le_bytes(ch.try_into().unwrap()))
        .collect();

    // Pre-scan exact native `total_adv` across all `group.z_coords` single-step decodes.
    let mut total_adv_nat = 0usize;
    {
        let mut bit_c = 0usize;
        for &z_i16 in &z_vals {
            let abs_v = z_i16.unsigned_abs();
            let u: u16 = if z_i16 >= 0 { abs_v * 2 } else { abs_v * 2 - 1 };
            let q = (u >> rice_k) as usize;
            assert!(
                q < crate::tables::GolombStepTable::K_CONT,
                "terminal z coordinate q={q} >= K_CONT={}",
                crate::tables::GolombStepTable::K_CONT
            );
            let old_w = bit_c / 64;
            bit_c += q + 9;
            let new_w = bit_c / 64;
            total_adv_nat += new_w - old_w;
        }
        assert_eq!((bit_c + 7) / 8, z_len, "exact Rice stream length");
    }
    assert!(2 + total_adv_nat <= tape_len);

    // Constrain `z_len <= max_len` and `n_words = ceil(z_len / 8)` (`0 <= 8*n_words - z_len <= 7`).
    let len_w = ctx.tb.new_wire(F128::new(z_len as u64, 0));
    let max_len_w = ctx.tb.pub_const(F128::new(group.z_payload_bytes as u64, 0));
    ctx.tb.emit_word_check(len_w, max_len_w, 4);
    let n_words_w = ctx.tb.new_wire(F128::new(n_words_nat as u64, 0));
    let max_nw_w = ctx.tb.pub_const(F128::new(max_zp_words as u64, 0));
    ctx.tb.emit_word_check(n_words_w, max_nw_w, 4);
    let nw_x8 = ctx.tb.emit_mul(n_words_w, eight_w);
    let pad_bytes_w = ctx.tb.emit_add_sub(nw_x8, len_w, true);
    ctx.tb.emit_word_check(pad_bytes_w, seven_w, 4);

    // Native 8-byte BLAKE3 compression helper matching `emit_blake3_block(h, [word, 0, 0, 0], 0, 8, 1|2|8)`.
    let blake3_step_u64 = |cv: [F128; 2], word: u64| -> [F128; 2] {
        let cv_u32: [u32; 8] = [
            cv[0].lo as u32,
            (cv[0].lo >> 32) as u32,
            cv[0].hi as u32,
            (cv[0].hi >> 32) as u32,
            cv[1].lo as u32,
            (cv[1].lo >> 32) as u32,
            cv[1].hi as u32,
            (cv[1].hi >> 32) as u32,
        ];
        let mut m_u32 = [0u32; 16];
        m_u32[0] = word as u32;
        m_u32[1] = (word >> 32) as u32;
        let out = flock_hash::blake3_compress(&cv_u32, &m_u32, 0, 8, 1 | 2 | 8);
        [
            F128::new(
                (out[0] as u64) | ((out[1] as u64) << 32),
                (out[2] as u64) | ((out[3] as u64) << 32),
            ),
            F128::new(
                (out[4] as u64) | ((out[5] as u64) << 32),
                (out[6] as u64) | ((out[7] as u64) << 32),
            ),
        ]
    };

    // Build fixed-length tape `zp_live[0..tape_len]` and compute `h_tape` over `0..(2 + total_adv)`.
    let mut zp_live = Vec::with_capacity(tape_len);
    let mut h_tape = [iv_0, iv_1];
    let mut live_sum_w = zero_w;
    let mut live_ext_sum_w = zero_w;
    let mut prev_live_w = one_w;
    let mut prev_live_ext_w = one_w;

    let emit_tape_step = |tb: &mut TraceBuilder<'_>,
                          i: usize,
                          zero_w: WireId,
                          one_w: WireId,
                          prev_live_w: &mut WireId,
                          prev_live_ext_w: &mut WireId,
                          live_sum_w: &mut WireId,
                          live_ext_sum_w: &mut WireId,
                          h_tape: &mut [WireId; 2]|
     -> WireId {
        let raw_w = tb.new_wire(F128::new(zp_native[i], 0));
        let lv = u64::from(i < n_words_nat);
        let ev = u64::from(i < 2 + total_adv_nat);
        let live_w = tb.new_wire(F128::new(lv, 0));
        let live_ext_w = tb.new_wire(F128::new(ev, 0));

        // Booleanity & monotonicity of `live_w` and `live_ext_w`
        let (nl, ne) = tb.emit_add_sub_pair(one_w, live_w, true, one_w, live_ext_w, true);
        let (bl, be) = tb.emit_mul_pair(live_w, nl, live_ext_w, ne);
        tb.assert_eq_wires(bl, zero_w);
        tb.assert_eq_wires(be, zero_w);
        if i > 0 {
            let (np_l, np_e) =
                tb.emit_add_sub_pair(one_w, *prev_live_w, true, one_w, *prev_live_ext_w, true);
            let (ml, me) = tb.emit_mul_pair(live_w, np_l, live_ext_w, np_e);
            tb.assert_eq_wires(ml, zero_w);
            tb.assert_eq_wires(me, zero_w);
        }
        *prev_live_w = live_w;
        *prev_live_ext_w = live_ext_w;
        let (ls, es) =
            tb.emit_add_sub_pair(*live_sum_w, live_w, false, *live_ext_sum_w, live_ext_w, false);
        *live_sum_w = ls;
        *live_ext_sum_w = es;

        // Enforce `zp_live[i] == (live_w ? raw_w : 0)` via full-width bitwise Select256
        let masked = tb.emit_select256(live_w, [raw_w, zero_w], [zero_w, zero_w])[0];
        let (hn, _) = tb.emit_blake3_block(*h_tape, [masked, zero_w, zero_w, zero_w], 0, 8, 1 | 2 | 8);
        *h_tape = tb.emit_select256(live_ext_w, hn, *h_tape);
        masked
    };

    if !ctx.tb.record_wiring && tape_len >= 16 {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        // Execute `i = 0, 1` sequentially on `ctx.tb` so `zp_live[0..2]` are live on `ctx.tb`,
        // `sink_const(0)` is populated, and all carried wires are non-const.
        for i in 0..2 {
            let masked = emit_tape_step(
                ctx.tb,
                i,
                zero_w,
                one_w,
                &mut prev_live_w,
                &mut prev_live_ext_w,
                &mut live_sum_w,
                &mut live_ext_sum_w,
                &mut h_tape,
            );
            zp_live.push(masked);
        }
        // Precompute `h_tape` prefix hashes for `i = 2..=tape_len` (`h_tape` stops changing once
        // `i >= 2 + total_adv_nat`).
        let mut h_prefix: Vec<[F128; 2]> = Vec::with_capacity(tape_len - 1);
        let mut cur_h = [
            ctx.tb.wires[h_tape[0].0 as usize].val,
            ctx.tb.wires[h_tape[1].0 as usize].val,
        ];
        h_prefix.push(cur_h); // index 0 -> before i = 2
        for i in 2..tape_len {
            if i < 2 + total_adv_nat {
                let masked_v = if i < n_words_nat { zp_native[i] } else { 0 };
                cur_h = blake3_step_u64(cur_h, masked_v);
            }
            h_prefix.push(cur_h);
        }
        let rem = tape_len - 2;
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_sz = (rem / (n_threads * 2)).clamp(64, 512);
        let n_chunks = rem.div_ceil(chunk_sz);
        let wcrt = ctx.wcrt;
        let mode = ctx.tb.mode;
        let tape_tbs: Vec<TraceBuilder<'_>> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let lo = 2 + ci * chunk_sz;
                let hi = (lo + chunk_sz).min(tape_len);
                let cnt = hi - lo;
                let mut wtb = TraceBuilder::new_witness_only(wcrt, mode);
                wtb.wires.reserve(cnt * 24 + 32);
                wtb.is_shared_const.reserve(cnt * 24 + 32);
                wtb.add_sub2_rows.reserve(cnt * 3);
                wtb.mul2_rows.reserve(cnt * 2);
                wtb.select256_rows.reserve(cnt * 2);
                wtb.blake3_rows.reserve(cnt);
                let w_zero = wtb.pub_const(F128::ZERO);
                let w_one = wtb.pub_const(F128::ONE);
                let mut l_prev_live = wtb.new_wire(F128::new(u64::from((lo - 1) < n_words_nat), 0));
                let mut l_prev_ext =
                    wtb.new_wire(F128::new(u64::from((lo - 1) < 2 + total_adv_nat), 0));
                let mut l_live_sum = wtb.new_wire(F128::new(lo.min(n_words_nat) as u64, 0));
                let mut l_ext_sum = wtb.new_wire(F128::new(lo.min(2 + total_adv_nat) as u64, 0));
                let init_h = h_prefix[lo - 2];
                let mut l_h = [wtb.new_wire(init_h[0]), wtb.new_wire(init_h[1])];
                for i in lo..hi {
                    let _ = emit_tape_step(
                        &mut wtb,
                        i,
                        w_zero,
                        w_one,
                        &mut l_prev_live,
                        &mut l_prev_ext,
                        &mut l_live_sum,
                        &mut l_ext_sum,
                        &mut l_h,
                    );
                }
                wtb
            })
            .collect();
        ctx.tb.merge_witness_chunks(tape_tbs);
        let fin_h = *h_prefix.last().unwrap();
        live_sum_w = ctx.tb.new_wire(F128::new(tape_len.min(n_words_nat) as u64, 0));
        live_ext_sum_w = ctx.tb.new_wire(F128::new(tape_len.min(2 + total_adv_nat) as u64, 0));
        h_tape = [ctx.tb.new_wire(fin_h[0]), ctx.tb.new_wire(fin_h[1])];
    } else {
        for i in 0..tape_len {
            let masked = emit_tape_step(
                ctx.tb,
                i,
                zero_w,
                one_w,
                &mut prev_live_w,
                &mut prev_live_ext_w,
                &mut live_sum_w,
                &mut live_ext_sum_w,
                &mut h_tape,
            );
            zp_live.push(masked);
        }
    }
    ctx.tb.assert_eq_wires(live_sum_w, n_words_w);

    // Absorb `(len_w, h_tape)` into `ctx.ks` (fixed 5 words) so `seed_ext` binds the full Z payload.
    let unpack_f128 = |tb: &mut TraceBuilder<'_>, w: WireId| -> (WireId, WireId) {
        let v = tb.wires[w.0 as usize].val;
        let lo = tb.new_wire(F128::new(v.lo, 0));
        let hi = tb.new_wire(F128::new(v.hi, 0));
        let packed = tb.emit_pair_pack(lo, hi);
        tb.assert_eq_wires(packed, w);
        (lo, hi)
    };
    let (ht0, ht1) = unpack_f128(ctx.tb, h_tape[0]);
    let (ht2, ht3) = unpack_f128(ctx.tb, h_tape[1]);
    ctx.ks.absorb_u64_wires(ctx.tb, &[len_w, ht0, ht1, ht2, ht3]);

    // Fixed `group.z_coords` chained `GolombStep` rows with `h_stream == h_tape` proof.
    let mut w0_w = zp_live[0];
    let mut w1_w = zp_live[1];
    let (hs0, _) = ctx
        .tb
        .emit_blake3_block([iv_0, iv_1], [w0_w, zero_w, zero_w, zero_w], 0, 8, 1 | 2 | 8);
    let (mut h_stream, _) = ctx
        .tb
        .emit_blake3_block(hs0, [w1_w, zero_w, zero_w, zero_w], 0, 8, 1 | 2 | 8);
    let mut bit_cursor = 0usize;
    let mut acc_l2_in: u64 = 0;
    let mut acc_l2_w = zero_w;
    let mut state_in_w = ctx.tb.pub_const(F128::new(
        crate::tables::GolombStepTable::pack_state_in(0, 0, true),
        0,
    ));
    let mut total_adv_w = zero_w;
    let mut z_fp64_wires = Vec::with_capacity(group.z_coords);

    let emit_golomb_one = |tb: &mut TraceBuilder<'_>,
                           zi: usize,
                           z_i16: i16,
                           zero_w: WireId,
                           one_w: WireId,
                           w0_w: &mut WireId,
                           w1_w: &mut WireId,
                           h_stream: &mut [WireId; 2],
                           bit_cursor: &mut usize,
                           acc_l2_in: &mut u64,
                           acc_l2_w: &mut WireId,
                           state_in_w: &mut WireId,
                           total_adv_w: &mut WireId|
     -> WireId {
        let abs_v = z_i16.unsigned_abs();
        let u: u16 = if z_i16 >= 0 { abs_v * 2 } else { abs_v * 2 - 1 };
        let q = (u >> rice_k) as usize;
        let word_idx = *bit_cursor / 64;
        let bit_pos = (*bit_cursor % 64) as u8;
        let win_w = tb.emit_pair_pack(*w0_w, *w1_w);

        let (zw, next_l2_w, _st_out_w, next_st_in_w, flags_w) = tb.emit_golomb_step_chained(
            win_w,
            bit_pos,
            0,
            true,
            *acc_l2_in,
            *state_in_w,
            *acc_l2_w,
        );
        // `flags_w = word_adv | (is_cont_out << 1)`. Asserting `flags_w * (1 - flags_w) == 0`
        // proves BOTH `is_cont_out == 0` AND `word_adv_w = flags_w in {0, 1}`!
        let one_m_f = tb.emit_add_sub(one_w, flags_w, true);
        let chk_f = tb.emit_mul(flags_w, one_m_f);
        tb.assert_eq_wires(chk_f, zero_w);
        let word_adv_w = flags_w;
        *total_adv_w = tb.emit_add_sub(*total_adv_w, word_adv_w, false);

        let adv_bool = tb.wires[word_adv_w.0 as usize].val.lo != 0;
        let next_tape_val = if adv_bool { zp_native[word_idx + 2] } else { 0 };
        let next_tape_w = tb.new_wire(F128::new(next_tape_val, 0));

        // Advance `(w0, w1)` and `h_stream` conditionally on `word_adv_w`
        let next_pair = tb.emit_select256(word_adv_w, [*w1_w, next_tape_w], [*w0_w, *w1_w]);
        *w0_w = next_pair[0];
        *w1_w = next_pair[1];
        let (hs_adv, _) =
            tb.emit_blake3_block(*h_stream, [next_tape_w, zero_w, zero_w, zero_w], 0, 8, 1 | 2 | 8);
        *h_stream = tb.emit_select256(word_adv_w, hs_adv, *h_stream);

        let expected_fp64 = if z_i16 >= 0 {
            z_i16 as u64
        } else {
            FP64_MODULUS - ((-i64::from(z_i16)) as u64)
        };
        debug_assert_eq!(tb.wires[zw.0 as usize].val.lo, expected_fp64, "golomb z[{zi}]");
        *acc_l2_in += u64::from(abs_v) * u64::from(abs_v);
        *acc_l2_w = next_l2_w;
        *state_in_w = next_st_in_w;
        *bit_cursor += q + 9;
        zw
    };

    if !ctx.tb.record_wiring && z_vals.len() >= 64 {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        // Run `zi = 0` sequentially on `ctx.tb` so `sink_const(0)` is populated and all carried
        // wires `(acc_l2_w, state_in_w, total_adv_w)` transition to non-const.
        let z0 = emit_golomb_one(
            ctx.tb,
            0,
            z_vals[0],
            zero_w,
            one_w,
            &mut w0_w,
            &mut w1_w,
            &mut h_stream,
            &mut bit_cursor,
            &mut acc_l2_in,
            &mut acc_l2_w,
            &mut state_in_w,
            &mut total_adv_w,
        );
        z_fp64_wires.push(z0);

        // Precompute exact chunk-boundary native states across `1..=z_vals.len()`.
        #[derive(Clone, Copy)]
        struct GolombState {
            w0: u64,
            w1: u64,
            h_stream: [F128; 2],
            bit_cursor: usize,
            acc_l2_in: u64,
            acc_l2_wire: u64,
            state_in: u64,
            total_adv: u64,
        }
        let rem = z_vals.len() - 1;
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_sz = (rem / (n_threads * 2)).clamp(64, 2048);
        let n_chunks = rem.div_ceil(chunk_sz);

        let mut cur = GolombState {
            w0: ctx.tb.wires[w0_w.0 as usize].val.lo,
            w1: ctx.tb.wires[w1_w.0 as usize].val.lo,
            h_stream: [
                ctx.tb.wires[h_stream[0].0 as usize].val,
                ctx.tb.wires[h_stream[1].0 as usize].val,
            ],
            bit_cursor,
            acc_l2_in,
            acc_l2_wire: ctx.tb.wires[acc_l2_w.0 as usize].val.lo,
            state_in: ctx.tb.wires[state_in_w.0 as usize].val.lo,
            total_adv: ctx.tb.wires[total_adv_w.0 as usize].val.lo,
        };
        let mut chunk_starts: Vec<GolombState> = Vec::with_capacity(n_chunks);
        for ci in 0..n_chunks {
            chunk_starts.push(cur);
            let lo = 1 + ci * chunk_sz;
            let hi = (lo + chunk_sz).min(z_vals.len());
            for zi in lo..hi {
                let z_i16 = z_vals[zi];
                let abs_v = z_i16.unsigned_abs();
                let u: u16 = if z_i16 >= 0 { abs_v * 2 } else { abs_v * 2 - 1 };
                let q = (u >> rice_k) as usize;
                let word_idx = cur.bit_cursor / 64;
                let bit_pos = (cur.bit_cursor % 64) as u8;
                let (_, acc_l2_out, st_out) = crate::tables::GolombStepTable::advice(
                    cur.w0,
                    cur.w1,
                    bit_pos,
                    0,
                    true,
                    cur.acc_l2_in,
                );
                let bit_pos_out = (st_out & 63) as u8;
                let q_acc_out = ((st_out >> 6) & 0xff) as u8;
                let is_cont_out = ((st_out >> 15) & 1) != 0;
                let word_adv = ((st_out >> 17) & 1) != 0;
                let (next_st_in, chain_flags) = crate::tables::GolombStepTable::pack_chain_out(
                    bit_pos_out,
                    q_acc_out,
                    true,
                    word_adv,
                    is_cont_out,
                );
                cur.total_adv = fp64_add(cur.total_adv, chain_flags);
                let adv_bool = chain_flags != 0;
                if adv_bool {
                    let next_tape_val = zp_native[word_idx + 2];
                    cur.w0 = cur.w1;
                    cur.w1 = next_tape_val;
                    cur.h_stream = blake3_step_u64(cur.h_stream, next_tape_val);
                }
                cur.acc_l2_in += u64::from(abs_v) * u64::from(abs_v);
                cur.acc_l2_wire = acc_l2_out;
                cur.state_in = next_st_in;
                cur.bit_cursor += q + 9;
            }
        }
        let final_st = cur;

        let wcrt = ctx.wcrt;
        let mode = ctx.tb.mode;
        let g_chunks: Vec<(TraceBuilder<'_>, Vec<F128>)> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let lo = 1 + ci * chunk_sz;
                let hi = (lo + chunk_sz).min(z_vals.len());
                let cnt = hi - lo;
                let st = chunk_starts[ci];
                let mut wtb = TraceBuilder::new_witness_only(wcrt, mode);
                wtb.wires.reserve(cnt * 24 + 32);
                wtb.is_shared_const.reserve(cnt * 24 + 32);
                wtb.golomb_step_rows.reserve(cnt);
                wtb.pair_pack_rows.reserve(cnt * 4);
                wtb.add_sub_rows.reserve(cnt * 2);
                wtb.mul_rows.reserve(cnt);
                wtb.select256_rows.reserve(cnt * 2);
                wtb.blake3_rows.reserve(cnt);
                let w_zero = wtb.pub_const(F128::ZERO);
                let w_one = wtb.pub_const(F128::ONE);
                let mut l_w0 = wtb.new_wire(F128::new(st.w0, 0));
                let mut l_w1 = wtb.new_wire(F128::new(st.w1, 0));
                let mut l_h = [wtb.new_wire(st.h_stream[0]), wtb.new_wire(st.h_stream[1])];
                let mut l_bc = st.bit_cursor;
                let mut l_acc_in = st.acc_l2_in;
                let mut l_acc_w = wtb.new_wire(F128::new(st.acc_l2_wire, 0));
                let mut l_st_w = wtb.new_wire(F128::new(st.state_in, 0));
                let mut l_adv_w = wtb.new_wire(F128::new(st.total_adv, 0));
                let mut z_vals_f128 = Vec::with_capacity(cnt);
                for zi in lo..hi {
                    let zw = emit_golomb_one(
                        &mut wtb,
                        zi,
                        z_vals[zi],
                        w_zero,
                        w_one,
                        &mut l_w0,
                        &mut l_w1,
                        &mut l_h,
                        &mut l_bc,
                        &mut l_acc_in,
                        &mut l_acc_w,
                        &mut l_st_w,
                        &mut l_adv_w,
                    );
                    z_vals_f128.push(wtb.wires[zw.0 as usize].val);
                }
                (wtb, z_vals_f128)
            })
            .collect();

        let mut g_tbs = Vec::with_capacity(g_chunks.len());
        let mut z_vecs = Vec::with_capacity(g_chunks.len());
        for (tb_c, zv) in g_chunks {
            g_tbs.push(tb_c);
            z_vecs.push(zv);
        }
        ctx.tb.merge_witness_chunks(g_tbs);
        for zv in z_vecs {
            let base = ctx.tb.push_new_wires_bulk(&zv);
            for k in 0..zv.len() {
                z_fp64_wires.push(WireId(base + k as u32));
            }
        }
        h_stream = [
            ctx.tb.new_wire(final_st.h_stream[0]),
            ctx.tb.new_wire(final_st.h_stream[1]),
        ];
        acc_l2_in = final_st.acc_l2_in;
        acc_l2_w = ctx.tb.new_wire(F128::new(final_st.acc_l2_wire, 0));
        state_in_w = ctx.tb.new_wire(F128::new(final_st.state_in, 0));
        total_adv_w = ctx.tb.new_wire(F128::new(final_st.total_adv, 0));
    } else {
        for (zi, &z_i16) in z_vals.iter().enumerate() {
            let zw = emit_golomb_one(
                ctx.tb,
                zi,
                z_i16,
                zero_w,
                one_w,
                &mut w0_w,
                &mut w1_w,
                &mut h_stream,
                &mut bit_cursor,
                &mut acc_l2_in,
                &mut acc_l2_w,
                &mut state_in_w,
                &mut total_adv_w,
            );
            z_fp64_wires.push(zw);
        }
    }

    // Bind `h_stream == h_tape`, `live_ext_sum == 2 + total_adv`, and exact bit length `ceil(total_bits/8) == z_len`.
    ctx.tb.assert_eq_wires(h_stream[0], h_tape[0]);
    ctx.tb.assert_eq_wires(h_stream[1], h_tape[1]);
    let two_w = ctx.tb.pub_const(F128::new(2, 0));
    let expected_ext_len = ctx.tb.emit_add_sub(total_adv_w, two_w, false);
    ctx.tb.assert_eq_wires(live_ext_sum_w, expected_ext_len);
    let act_flag_w = ctx.tb.pub_const(F128::new(1u64 << 14, 0));
    let bit_pos_final_w = ctx.tb.emit_add_sub(state_in_w, act_flag_w, true);
    let (adv_bits_w, len_bits_w) =
        ctx.tb
            .emit_mul_pair(total_adv_w, sixty_four_w, len_w, eight_w);
    let total_bits_w = ctx.tb.emit_add_sub(adv_bits_w, bit_pos_final_w, false);
    let trailing_bits_w = ctx.tb.emit_add_sub(len_bits_w, total_bits_w, true);
    ctx.tb.emit_word_check(trailing_bits_w, seven_w, 4);

    if let Some(cap) = scheduled.response_l2_sq_cap() {
        assert!(u128::from(acc_l2_in) <= cap);
        let cap_w = ctx.tb.pub_const(F128::new(cap as u64, 0));
        ctx.tb.emit_word_check(acc_l2_w, cap_w, 4);
    }

    eprintln!(
        "[terminal] golomb ms={} wires={}",
        t_term.elapsed().as_millis(),
        ctx.tb.wires.len()
    );
    ctx.tb.profile("akita terminal: golomb");
    t_term = std::time::Instant::now();

    // 6. Prepare RingMultiplier from `protocol_point[alpha_bits..]` and compute `reduced_z`
    let (_last_chal, sent_chals) = challenges.split_last().unwrap();
    let e_blocks: Vec<&[WireId]> = e_sent_wires.chunks_exact(d_a).collect();
    assert_eq!(e_blocks.len(), sent_chals.len());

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
        gadget_row_scalars::<AggBaseField>(num_digits_inner, log_basis_inner)
            .into_iter()
            .map(|g| ctx.tb.pub_const(F128::new(g.to_canonical_u64(), 0)))
            .collect();

    assert_eq!(d_a, 64, "terminal suffix circuit requires d_a == 64");
    let z_rings: Vec<&[WireId]> = z_fp64_wires.chunks_exact(d_a).collect();
    let mut z_native_polys = vec![[0u64; 64]; z_rings.len()];
    for (col, zr) in z_rings.iter().enumerate() {
        for k in 0..d_a {
            z_native_polys[col][k] = ctx.tb.wires[zr[k].0 as usize].val.lo;
        }
    }

    // Compute native `(acc0_nat, acc1_nat)` and `reduced_z_nat` on CPU so `e_last` and the folded
    // quotient `Q_e'(X)` satisfy `sum_b c_b(X)*e_b(X) - (A_0(X) + (X^16 - X^48)*A_1(X)) == Q_e'(X)*(X^64 + 1)`.
    // The polynomial identity is checked at `sz_alpha` directly from `z_evals`, avoiding all
    // coefficient-wise `reduced_z` gates in-circuit.
    let mut acc0_nat = [0u64; 64];
    let mut acc1_nat = [0u64; 64];
    for pos in 0..num_positions {
        let start = pos * num_digits_inner;
        let mut z_val = [0u64; 64];
        for (digit, &gw) in inner_gadget_scalars.iter().enumerate() {
            let g_nat = ctx.tb.wires[gw.0 as usize].val.lo;
            let zr = &z_native_polys[start + digit];
            for k in 0..d_a {
                z_val[k] = fp64_add(z_val[k], fp64_mul(zr[k], g_nat));
            }
        }
        let c0_nat = ctx.tb.wires[mult.pos_coords[pos][0].c0.0 as usize].val.lo;
        let c1_nat = ctx.tb.wires[mult.pos_coords[pos][1].c0.0 as usize].val.lo;
        for k in 0..d_a {
            acc0_nat[k] = fp64_add(acc0_nat[k], fp64_mul(z_val[k], c0_nat));
            acc1_nat[k] = fp64_add(acc1_nat[k], fp64_mul(z_val[k], c1_nat));
        }
    }
    let mut reduced_z_nat = acc0_nat;
    for k in 0..d_a {
        let t1 = acc1_nat[k];
        if k + 16 < d_a {
            reduced_z_nat[k + 16] = fp64_add(reduced_z_nat[k + 16], t1);
        } else {
            reduced_z_nat[k + 16 - d_a] = fp64_sub(reduced_z_nat[k + 16 - d_a], t1);
        }
        if k + 48 < d_a {
            reduced_z_nat[k + 48] = fp64_sub(reduced_z_nat[k + 48], t1);
        } else {
            reduced_z_nat[k + 48 - d_a] = fp64_add(reduced_z_nat[k + 48 - d_a], t1);
        }
    }

    // Native helpers for unreduced degree-126 ring product mod p
    let poly_mul_add_unred = |acc: &mut [u64; 128], a_poly: &[u64; 64], b_poly: &[u64; 64]| {
        for i in 0..64 {
            if a_poly[i] == 0 {
                continue;
            }
            for j in 0..64 {
                if b_poly[j] != 0 {
                    acc[i + j] = fp64_add(acc[i + j], fp64_mul(a_poly[i], b_poly[j]));
                }
            }
        }
    };
    let chal_native_polys: Vec<[u64; 64]> = challenges
        .iter()
        .map(|ch| {
            std::array::from_fn(|k| ctx.tb.wires[ch.dense_wires[k].0 as usize].val.lo)
        })
        .collect();
    let c_last_dense =
        akita_algebra::CyclotomicRing::<AggBaseField, 64>::from_coefficients(
            std::array::from_fn(|k| {
                AggBaseField::from_u64(chal_native_polys.last().unwrap()[k])
            }),
        );
    let c_last_inv = c_last_dense.inverse().expect("last challenge unit");

    // Witness `e_last` (64 canonical < p wires), check `field_digest(e_last) == e_digest_arr`,
    // and witness exact folded quotient `Q_e'(X)` for
    // `sum_b c_b * e_b - (A_0(X) + (X^16 - X^48) * A_1(X)) == Q_e'(X) * (X^64 + 1)`.
    let mut e_unred = [0u64; 128];
    for (b_idx, eb) in e_blocks.iter().enumerate() {
        let e_poly: [u64; 64] = std::array::from_fn(|k| ctx.tb.wires[eb[k].0 as usize].val.lo);
        poly_mul_add_unred(&mut e_unred, &chal_native_polys[b_idx], &e_poly);
    }
    let e_partial_ring = akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
        let neg = if k < 63 { e_unred[64 + k] } else { 0 };
        AggBaseField::from_u64(fp64_sub(e_unred[k], neg))
    }));
    let reduced_z_ring = akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
        AggBaseField::from_u64(reduced_z_nat[k])
    }));
    let e_last_ring = c_last_inv * (reduced_z_ring - e_partial_ring);
    let e_last_native: [u64; 64] =
        std::array::from_fn(|k| e_last_ring.coefficients()[k].to_canonical_u64());
    poly_mul_add_unred(&mut e_unred, chal_native_polys.last().unwrap(), &e_last_native);
    for k in 0..64 {
        e_unred[k] = fp64_sub(e_unred[k], acc0_nat[k]);
        e_unred[k + 16] = fp64_sub(e_unred[k + 16], acc1_nat[k]);
        e_unred[k + 48] = fp64_add(e_unred[k + 48], acc1_nat[k]);
    }
    let q_e_coeffs: [u64; 63] = std::array::from_fn(|k| e_unred[64 + k]);
    debug_assert_eq!(e_unred[127], 0);
    debug_assert_eq!(e_unred[63], 0);
    for k in 0..63 {
        debug_assert_eq!(e_unred[k], q_e_coeffs[k], "Q_e remainder mismatch at {k}");
    }

    let e_last_wires: Vec<WireId> = (0..d_a)
        .map(|k| {
            let w = ctx.tb.new_wire(F128::new(e_last_native[k], 0));
            ctx.tb.emit_word_check(w, p_m1_w, 4);
            w
        })
        .collect();
    let e_last_digest = field_digest_circuit(ctx.tb, &e_last_wires);
    for k in 0..4 {
        ctx.tb.assert_eq_wires(e_last_digest[k], e_digest_arr[k]);
    }
    let q_e_wires: Vec<WireId> = (0..63)
        .map(|k| {
            let w = ctx.tb.new_wire(F128::new(q_e_coeffs[k], 0));
            ctx.tb.emit_word_check(w, p_m1_w, 4);
            w
        })
        .collect();

    // 7. Witness `t_last` (n_a = 8 rings = 512 wires), check `t_last_digest`, and witness
    //    exact quotients `Q_row(X)` for `A_terminal[row] * z - sum_b c_b * t_{b,row} == Q_row * (X^64 + 1)`.
    let n_a = scheduled.inner.matrix.output_rank();
    let n_a_cols = scheduled.inner.matrix.input_width();
    assert_eq!(n_a_cols, z_rings.len());
    let setup_a_wires_opt = if ctx.setup.get_native_arc().is_some() {
        None
    } else {
        Some(ctx.setup.get_slice(ctx.tb, 0, n_a * n_a_cols * d_a))
    };

    let t_sent_rings: Vec<&[WireId]> = t_sent_wires.chunks_exact(d_a).collect();
    assert_eq!(t_sent_rings.len(), sent_chals.len() * n_a);

    let mut t_last_wires_flat = Vec::with_capacity(n_a * d_a);
    let mut t_last_rings: Vec<Vec<WireId>> = Vec::with_capacity(n_a);
    let mut q_poly_rings = Vec::with_capacity(n_a);

    eprintln!(
        "[terminal] e_last+setup_a ms={} wires={}",
        t_term.elapsed().as_millis(),
        ctx.tb.wires.len()
    );
    ctx.tb.profile("akita terminal: e_last+setup_a");
    t_term = std::time::Instant::now();

    let setup_native_opt = ctx.setup.get_native_arc().cloned();
    let t_sent_polys: Vec<[u64; 64]> = t_sent_rings
        .iter()
        .map(|ring| std::array::from_fn(|k| ctx.tb.wires[ring[k].0 as usize].val.lo))
        .collect();
    let setup_a_vals_opt: Option<Vec<u64>> = setup_a_wires_opt.as_ref().map(|sw| {
        sw.iter()
            .map(|&w| ctx.tb.wires[w.0 as usize].val.lo)
            .collect()
    });
    let row_results: Vec<([u64; 64], [u64; 63])> = {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        let setup_slice: &[u64] = match (&setup_native_opt, &setup_a_vals_opt) {
            (Some(arc), _) => arc.as_slice(),
            (None, Some(v)) => v.as_slice(),
            _ => unreachable!(),
        };
        let eval_az_row = |row: usize| -> ([u64; 64], [u64; 63]) {
            let mut az_acc = [(0u64, 0u128); 128];
            for col in 0..n_a_cols {
                let z_poly = &z_native_polys[col];
                let a_off = (row * n_a_cols + col) * d_a;
                let a_poly = &setup_slice[a_off..a_off + 64];
                for i in 0..64 {
                    let ai = a_poly[i];
                    if ai == 0 {
                        continue;
                    }
                    let ai128 = ai as u128;
                    for j in 0..64 {
                        let zj = z_poly[j];
                        if zj != 0 {
                            add_u192(&mut az_acc[i + j], ai128 * (zj as u128));
                        }
                    }
                }
            }
            let az_unred: [u64; 128] =
                std::array::from_fn(|k| div_rem_fp64_u192(az_acc[k].0, az_acc[k].1).1);
            let mut t_unred = [0u64; 128];
            for b_idx in 0..sent_chals.len() {
                poly_mul_add_unred(
                    &mut t_unred,
                    &chal_native_polys[b_idx],
                    &t_sent_polys[b_idx * n_a + row],
                );
            }
            let a_z_ring =
                akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
                    let neg = if k < 63 { az_unred[64 + k] } else { 0 };
                    AggBaseField::from_u64(fp64_sub(az_unred[k], neg))
                }));
            let t_part_ring =
                akita_algebra::CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
                    let neg = if k < 63 { t_unred[64 + k] } else { 0 };
                    AggBaseField::from_u64(fp64_sub(t_unred[k], neg))
                }));
            let t_last_ring = c_last_inv * (a_z_ring - t_part_ring);
            let t_last_native: [u64; 64] =
                std::array::from_fn(|k| t_last_ring.coefficients()[k].to_canonical_u64());
            poly_mul_add_unred(
                &mut t_unred,
                chal_native_polys.last().unwrap(),
                &t_last_native,
            );

            let mut diff_unred = [0u64; 128];
            for k in 0..128 {
                diff_unred[k] = fp64_sub(az_unred[k], t_unred[k]);
            }
            let q_coeffs: [u64; 63] = std::array::from_fn(|k| diff_unred[64 + k]);
            debug_assert_eq!(diff_unred[127], 0);
            debug_assert_eq!(diff_unred[63], 0);
            for k in 0..63 {
                debug_assert_eq!(diff_unred[k], q_coeffs[k], "Q_row[{row}] mismatch at {k}");
            }
            (t_last_native, q_coeffs)
        };
        if n_a > 1 {
            (0..n_a).into_par_iter().map(eval_az_row).collect()
        } else {
            (0..n_a).map(eval_az_row).collect()
        }
    };

    for (t_last_native, q_coeffs) in row_results {
        let mut tl_wires = Vec::with_capacity(d_a);
        for k in 0..d_a {
            let w = ctx.tb.new_wire(F128::new(t_last_native[k], 0));
            ctx.tb.emit_word_check(w, p_m1_w, 4);
            tl_wires.push(w);
            t_last_wires_flat.push(w);
        }
        t_last_rings.push(tl_wires);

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

    // Derive Schwartz-Zippel point `sz_alpha in F_{p^2}` in-circuit binding `seed_ext`,
    // `e_digest_arr`, `t_last_digest_wires`, `Q_e`, and all `Q_row`.
    let seed_ext = ctx.ks.challenge_ext2(ctx.tb, 1)[0];
    let mut sz_sponge = KeccakSpongeCircuit::new_standalone_verifier(
        ctx.tb,
        b"FLOCK-LNPS-TERMINAL-AZ-SZ",
    );
    let seed_w = [seed_ext.c0, seed_ext.c1];
    sz_sponge.absorb_u64_wires(ctx.tb, &seed_w);
    sz_sponge.absorb_u64_wires(ctx.tb, &e_digest_arr);
    sz_sponge.absorb_u64_wires(ctx.tb, t_last_digest_wires);
    sz_sponge.absorb_u64_wires(ctx.tb, &q_e_wires);
    for q_w in &q_poly_rings {
        sz_sponge.absorb_u64_wires(ctx.tb, q_w);
    }
    let sz_alpha = sz_sponge.challenge_ext2(ctx.tb, 1)[0];
    let sz_pows = scalar_powers_circuit(ctx, sz_alpha, 65); // `sz_alpha^0 .. sz_alpha^64`
    let one_c = ctx.one();
    let sz_mod_eval = ctx.add(sz_pows[64], one_c); // `sz_alpha^{64} + 1`

    // Evaluate all `challenges` at `sz_alpha` once (used by both `e` and `t` checks) via FastBoolTernary64.
    let chal_evals: Vec<CircuitExt2> =
        crate::akita_stage2_circuit::eval_sparse_challenges_batch_circuit(
            ctx,
            &challenges,
            &sz_pows[..64],
        );

    // Batch ALL 64-coeff polynomial evaluations (`e_blocks`, `e_last`, `z_rings`,
    // `t_sent_rings`, `t_last_rings`) against the shared `sz_pows[..64]` into ONE
    // `dot_many_x_shared_weights_with_slot_dot` call (sharing `WeightCrt`, `Pack4x29`, and bias!).
    let mut all_rings_64: Vec<&[WireId]> = Vec::with_capacity(
        e_blocks.len() + 1 + z_rings.len() + sent_chals.len() * n_a + n_a,
    );
    let idx_e_start = all_rings_64.len();
    for eb in &e_blocks {
        all_rings_64.push(eb);
    }
    let idx_e_last = all_rings_64.len();
    all_rings_64.push(&e_last_wires);
    let idx_z_start = all_rings_64.len();
    for zr in &z_rings {
        all_rings_64.push(zr);
    }
    let idx_t_sent_start = all_rings_64.len();
    for row in 0..n_a {
        for b_idx in 0..sent_chals.len() {
            all_rings_64.push(t_sent_rings[b_idx * n_a + row]);
        }
    }
    let idx_t_last_start = all_rings_64.len();
    for row in 0..n_a {
        all_rings_64.push(&t_last_rings[row]);
    }
    let zeros_64 = vec![ctx.zero(); 64];
    let all_evals_64: Vec<CircuitExt2> =
        crate::sponge_circuit::dot_many_x_shared_weights_with_slot_dot(
            ctx.tb,
            ctx.wcrt,
            &all_rings_64,
            &sz_pows[..64],
            &zeros_64,
        )
        .into_iter()
        .map(|(d, _)| d)
        .collect();

    let z_evals: Vec<CircuitExt2> = all_evals_64[idx_z_start..idx_z_start + z_rings.len()].to_vec();

    // Evaluate `A_0(sz_alpha) + (sz_alpha^{16} - sz_alpha^{48}) * A_1(sz_alpha)` directly from
    // `z_evals` and verify against `sum_b c_b(sz_alpha) * e_b(sz_alpha) - Q_e'(sz_alpha) * (sz_alpha^{64} + 1)`.
    let mut a0_eval = ctx.zero();
    let mut a1_eval = ctx.zero();
    for pos in 0..num_positions {
        let start = pos * num_digits_inner;
        let mut zv_eval = ctx.zero();
        for (digit, &gw) in inner_gadget_scalars.iter().enumerate() {
            let term = CircuitExt2::mul_scalar(ctx.tb, z_evals[start + digit], gw);
            zv_eval = ctx.add(zv_eval, term);
        }
        let t0 = CircuitExt2::mul_scalar(ctx.tb, zv_eval, mult.pos_coords[pos][0].c0);
        let t1 = CircuitExt2::mul_scalar(ctx.tb, zv_eval, mult.pos_coords[pos][1].c0);
        a0_eval = ctx.add(a0_eval, t0);
        a1_eval = ctx.add(a1_eval, t1);
    }
    let wrap_factor = ctx.sub(sz_pows[16], sz_pows[48]);
    let wrap_term = ctx.mul(wrap_factor, a1_eval);
    let red_z_eval = ctx.add(a0_eval, wrap_term);

    let mut e_lhs_eval = ctx.zero();
    for b_idx in 0..e_blocks.len() {
        let ev = all_evals_64[idx_e_start + b_idx];
        let term = ctx.mul(chal_evals[b_idx], ev);
        e_lhs_eval = ctx.add(e_lhs_eval, term);
    }
    {
        let ev_last = all_evals_64[idx_e_last];
        let term = ctx.mul(*chal_evals.last().unwrap(), ev_last);
        e_lhs_eval = ctx.add(e_lhs_eval, term);
    }
    let qe_eval = poly_eval_wires_ext2(ctx, &q_e_wires, &sz_pows[..63]);
    let qe_mod = ctx.mul(qe_eval, sz_mod_eval);
    let e_rhs_eval = ctx.add(red_z_eval, qe_mod);
    ctx.assert_eq(e_lhs_eval, e_rhs_eval);

    let dots = if let Some(setup_arc) = ctx.setup.get_native_arc() {
        let setup_seed = ctx.setup.setup_seed();
        let setup_len = setup_arc.len();
        let setup_nat = &setup_arc[..n_a * n_a_cols * d_a];
        dot_public_setup_view_with_ext2_slot_dot(
            ctx.tb,
            ctx.wcrt,
            &z_evals,
            setup_seed,
            setup_len,
            3,
            n_a,
            n_a_cols,
            d_a,
            || {
                (0..n_a)
                    .flat_map(|row| {
                        (0..d_a).map(move |k| {
                            (0..n_a_cols)
                                .map(|col| setup_nat[(row * n_a_cols + col) * d_a + k])
                                .collect()
                        })
                    })
                    .collect()
            },
        )
    } else {
        let zeros = vec![ctx.zero(); n_a_cols];
        let setup_a_slice = setup_a_wires_opt.as_ref().unwrap();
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
        let mut t_eval = ctx.zero();
        for b_idx in 0..sent_chals.len() {
            let tv = all_evals_64[idx_t_sent_start + row * sent_chals.len() + b_idx];
            let term = ctx.mul(chal_evals[b_idx], tv);
            t_eval = ctx.add(t_eval, term);
        }
        {
            let tv_last = all_evals_64[idx_t_last_start + row];
            let term = ctx.mul(*chal_evals.last().unwrap(), tv_last);
            t_eval = ctx.add(t_eval, term);
        }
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

    // 9. Exact EOF check on transcript (skipped for dummy oversized transcripts in VerifierShape)!
    if ctx.tb.mode != crate::circuit::BuildMode::VerifierShape {
        ctx.ks.check_eof(ctx.proof);
    }
    eprintln!("[terminal] eof done wires={}", ctx.tb.wires.len());
    ctx.tb.profile("akita terminal: eof");
    sz_alpha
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
    setup_prefix_opening: Option<(Vec<CircuitExt2>, CircuitExt2)>,
}

#[allow(clippy::too_many_arguments)]
fn verify_fold_level_circuit(
    ctx: &mut AkitaCtx<'_, '_>,
    setup_exp: &akita_types::AkitaExpandedSetup<AggBaseField>,
    setup_desc: &AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixVerifierRegistry<AggBaseField>,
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
        if ctx.tb.mode == crate::circuit::BuildMode::VerifierShape {
            ctx.tb.record_violation(format!("[L={level} s2 mismatch]"));
        } else {
        let to_fe = |tb: &crate::circuit::TraceBuilder<'_>, c: CircuitExt2| -> AggExtField {
            let v = c.val(tb);
            AggExtField::new(AggBaseField::from_u64(v.c0), AggBaseField::from_u64(v.c1))
        };
        let to_fe_vec = |tb: &crate::circuit::TraceBuilder<'_>, v: &[CircuitExt2]| -> Vec<AggExtField> {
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
            let eq_t1_nat: std::sync::Arc<[AggExtField]> = to_fe_vec(ctx.tb, &eq_tau1).into();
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
            let fg_nat = akita_types::shared_setup_fold_gadget::<AggBaseField>(lp, opening_batch, &group_inputs);
            let addr_nat = akita_types::PreparedRelationAddress::new(lane_pt).unwrap();
            let plan_nat = akita_types::SetupContributionPlan::prepare::<AggBaseField>(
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
            let mut ap = AggExtField::new(AggBaseField::from_u64(1), AggBaseField::from_u64(0));
            for _ in 0..bd {
                a_pows.push(ap);
                ap *= alpha_nat;
            }
            let setup_row0 = setup_exp.shared_matrix.as_field_slice();
            let mut nat_scan = AggExtField::new(AggBaseField::from_u64(0), AggBaseField::from_u64(0));
            for (b, &w) in rw_nat.iter().enumerate() {
                let mut re = AggExtField::new(AggBaseField::from_u64(0), AggBaseField::from_u64(0));
                for c in 0..bd {
                    let s_val = setup_row0[b * bd + c].to_canonical_u64();
                    re += a_pows[c] * AggExtField::new(AggBaseField::from_u64(s_val), AggBaseField::from_u64(0));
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
                    let f1 = AggBaseField::from_u64(1);
                    let f0 = AggBaseField::from_u64(0);
                    let ring_inst = akita_types::RingRelationInstance::new(
                        vec![go],
                        2,
                        opening_batch.clone(),
                        vec![f1; nc],
                        akita_types::RingVec::from_coeffs_with_ring_dim(vec![f1; nc * d_a], d_a).unwrap(),
                        akita_types::RingVec::from_coeffs_with_ring_dim(vec![f0; d_a], d_a).unwrap(),
                        lp.group_role_dims(opening_batch, 0).unwrap(),
                    ).unwrap();
                    let cw = akita_types::build_compression_relation_weights::<AggBaseField, AggExtField>(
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
                    let one_nat = AggExtField::new(f1, f0);
                    let cn = w_nat * comp_rel + bin_b_nat * bin_w * w_nat * (w_nat + one_nat);
                    format!(" comp_rel_nat={comp_rel:?} comp_nat={cn:?}")
                } else {
                    let f1 = AggBaseField::from_u64(1);
                    let f0 = AggBaseField::from_u64(0);
                    let rcw = akita_types::build_reduced_compression_relation_weights::<AggBaseField, AggExtField>(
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
                    let one_nat = AggExtField::new(f1, f0);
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
            let one_nat = AggExtField::new(AggBaseField::from_u64(1), AggBaseField::from_u64(0));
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
    }
    ctx.assert_eq(s2_output, expected_s2);

    SuffixCircuitState {
        opening_point: s2_chals,
        opening: w_eval,
        witness_wires: next_witness_wires,
        t_last_digest,
        basis: BasisMode::Lagrange,
        setup_prefix_opening: stage3.map(|s| (s.challenges, s.setup_prefix_eval)),
    }
}

/// Top-level constrained verifier circuit for 1-group or multi-group `(G, V)` `AkitaVerifier::batched_verify_embedded`
pub(crate) fn cached_setup_u64s(
    setup: &akita_types::AkitaVerifierSetup<AggBaseField>,
) -> std::sync::Arc<Vec<u64>> {
    use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<([u8; 32], usize), Arc<Vec<u64>>>>> = OnceLock::new();
    let seed = setup.expanded().descriptor().setup_seed.seed;
    let slice = setup.expanded().shared_matrix.as_field_slice();
    let key = (seed, slice.len());
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap().get(&key) {
        return Arc::clone(hit);
    }
    let vals: Vec<u64> = slice.par_iter().map(|c| c.to_canonical_u64()).collect();
    let arc = Arc::new(vals);
    map.lock().unwrap().insert(key, Arc::clone(&arc));
    arc
}

/// (supports arbitrary `G`/`V` committed groups and B3 multi-slot setup prefix offload).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_akita_groups_proof_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    wcrt: &WeightCrtTable,
    setup_seed_wires: &[WireId; 4],
    setup: &akita_types::AkitaVerifierSetup<AggBaseField>,
    selection_bytes: &[u8],
    embedded_transcript: &[u8],
    root_groups: &[(&[u8], &[CircuitExt2], CircuitExt2)],
) -> SetupMleBinding {
    assert!(!root_groups.is_empty(), "Akita verifier requires at least 1 root group");
    static PINNED_CATALOG: std::sync::OnceLock<TrustedScheduleCatalog<AggFp64Config>> =
        std::sync::OnceLock::new();
    let catalog = PINNED_CATALOG.get_or_init(|| {
        TrustedScheduleCatalog::<AggFp64Config>::from_artifact_bytes(
            PINNED_SCHEDULE_ARTIFACT_BYTES,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("pinned catalog")
    });
    let committed_groups: Vec<CommittedGroup<AggBaseField>> = root_groups
        .iter()
        .map(|(bytes, _, _)| {
            CommittedGroup::<AggBaseField>::deserialize_with_mode(
                &bytes[..],
                Compress::Yes,
                Validate::Yes,
                &(),
            )
            .expect("valid commitment bytes")
        })
        .collect();
    let selection = OpeningScheduleSelection::deserialize_with_mode(
        selection_bytes,
        Compress::Yes,
        Validate::Yes,
        &(),
    )
    .expect("valid selection bytes");

    let opening_batch = OpeningClaimsLayout::from_groups(
        root_groups
            .iter()
            .map(|(_, pt, _)| PolynomialGroupLayout::new(pt.len(), 1))
            .collect(),
    )
    .unwrap();
    let resolved = catalog.resolve_selection(selection).unwrap();
    let schedule = resolved.schedule();
    let (grinding_plan, descriptor_bytes) =
        transcript_instance_descriptor::<AggBaseField, AggFp64Config>(
            setup.expanded().descriptor(),
            &opening_batch,
            selection,
            schedule,
            BasisMode::Lagrange,
            None,
        )
        .unwrap();

    let setup_seed = setup.expanded().descriptor().setup_seed.seed;
    let setup_u64s = cached_setup_u64s(setup);
    tb.deferred_setup_native = Some((setup_seed, std::sync::Arc::clone(&setup_u64s)));
    tb.deferred_setup_dots.clear();
    let mut setup_pages = CachedSetupPages::from_public_setup_with_seed(setup_seed, setup_u64s);
    let mut ctx = AkitaCtx {
        tb,
        ks,
        wcrt,
        proof: embedded_transcript,
        gcursor: GrindingCursor::new(&grinding_plan),
        setup: &mut setup_pages,
        alpha_chal_cache: std::collections::HashMap::new(),
    };

    // 1. Bind instance descriptor
    ctx.ks.bind_akita_instance(ctx.tb, &descriptor_bytes);

    // 2. Verify each root commitment digest in-circuit (`sha3_256` on canonical `CommittedGroup` bytes)
    //    and absorb commitment digests in group order (matching `akita-verifier/src/fold/root.rs`).
    let mut all_dig_wires: Vec<[WireId; 4]> = Vec::with_capacity(committed_groups.len());
    let mut all_commit_wires: Vec<Vec<WireId>> = Vec::with_capacity(committed_groups.len());
    for committed_group in &committed_groups {
        let mut group_canonical_bytes = Vec::new();
        committed_group
            .serialize_with_mode(&mut group_canonical_bytes, Compress::No)
            .unwrap();
        let (dig_wires, _) = commitment_digest_circuit(ctx.tb, &group_canonical_bytes);
        let dig_bytes = committed_group.digest().as_bytes();
        for k in 0..4 {
            let exp = u64::from_le_bytes(dig_bytes[k * 8..(k + 1) * 8].try_into().unwrap());
            let exp_w = ctx.tb.pub_input(F128::new(exp, 0));
            ctx.tb.assert_eq_wires(dig_wires[k], exp_w);
        }
        let commit_wires: Vec<WireId> = committed_group
            .commitment()
            .rows()
            .coeffs()
            .iter()
            .map(|c| ctx.tb.pub_input(F128::new(c.to_canonical_u64(), 0)))
            .collect();
        all_dig_wires.push(dig_wires);
        all_commit_wires.push(commit_wires);
    }

    // 3. Root fold (`level = 0`):
    let root_lp = &schedule.root_fold().params;
    for dig_wires in &all_dig_wires {
        ctx.ks.absorb_u64_wires(ctx.tb, dig_wires);
    }
    let mut root_points: Vec<Vec<CircuitExt2>> = Vec::with_capacity(root_groups.len());
    let mut root_openings: Vec<CircuitExt2> = Vec::with_capacity(root_groups.len());
    for &(_, pt, val) in root_groups {
        ctx.ks.public_extensions(ctx.tb, pt);
        root_points.push(pt.to_vec());
        root_openings.push(val);
    }
    ctx.bind_openings(0, None, &root_openings);

    let rel_geom0 = RelationWitnessGeometry::for_level(root_lp, &opening_batch, 2).unwrap();
    let op_geom0 = rel_geom0.rhs_layout().opening_payload_geometry().unwrap();
    let op_payload0 = ctx
        .ks
        .receive_field_group(ctx.tb, ctx.proof, op_geom0.transmitted_coefficients());

    let root_order = opening_batch.root_group_order().unwrap();
    let ordered_root_commits: Vec<Vec<WireId>> =
        root_order.iter().map(|&gi| all_commit_wires[gi].clone()).collect();
    let g_opens_0 = vec![
        OpeningMethodCircuit::Packing {
            opening_a_evals: Vec::new(),
        };
        root_groups.len()
    ];

    let mut state = verify_fold_level_circuit(
        &mut ctx,
        setup.expanded(),
        setup.expanded().descriptor(),
        setup.prefix_slots(),
        root_lp,
        0,
        &opening_batch,
        BasisMode::Lagrange,
        root_lp.output_witness_len::<AggBaseField>(&opening_batch, 2).unwrap(),
        schedule.recursive_folds.first(),
        &schedule.terminal,
        ordered_root_commits,
        op_payload0,
        root_points,
        g_opens_0,
        root_openings,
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
                    tensor_opening_split::<AggBaseField, AggExtField>().unwrap();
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
            lp.output_witness_len::<AggBaseField>(&batch, 2).unwrap(),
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
    let terminal_sz_alpha = verify_terminal_suffix_circuit(
        &mut ctx,
        terminal_level,
        &state.opening_point,
        state.opening,
        &state.witness_wires,
        &t_dig,
        &schedule.terminal,
    );
    ctx.gcursor.finish();

    // 6. Batched Freivalds + in-circuit sumcheck verifying all deferred `setup_exp.shared_matrix`
    //    projections against a single native public MLE opening `SetupMleBinding`.
    let tx_seed = ctx.ks.challenge_ext2(ctx.tb, 1)[0];
    flush_deferred_setup_dots_sumcheck(ctx.tb, setup_seed_wires, tx_seed, terminal_sz_alpha)
}

#[cfg(test)]
mod tests {
    use crate::backend::{PreparedFlockLnps, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables, FlockLnpsStatement, build_flock_lnps_trace};
    use lnps_batch_statement::layout::{PublicMatrices, batch_nv_gv};
    use lnps_batch_statement::statement::ClientSlotWitness;
    use lnps_akita_agg::AkitaAggProver;
    use lnps_zk::ClientPublicParams;
    use lnps_wire::DUMMY_NOOP_PUB;

    #[test]
    fn test_akita_verifier_circuit_real_n64() {
        let n = 64usize;
        let (nv_g, _nv_v) = batch_nv_gv(n).unwrap();
        let pp = ClientPublicParams::from_seed([0x17u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);
        let prover = AkitaAggProver::from_pinned_catalog(nv_g).unwrap();
        let dummy_wit = lnps_spend_circuit::SpendWitness::dummy_noop();
        let dummy_proof =
            lnps_zk::prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                .expect("prove real dummy ClientPqProof");
        let dummy_ext =
            lnps_zk::verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
                .expect("verify real dummy ClientPqProof");
        let base_slot = ClientSlotWitness::from_verified_extract(
            &pp,
            &matrices,
            DUMMY_NOOP_PUB,
            &dummy_ext,
            true,
        )
        .expect("ClientSlotWitness");
        let slots = vec![base_slot; n];
        let pubs: Vec<_> = slots.iter().map(|s| s.pub_inputs).collect();
        let witness =
            lnps_batch_statement::statement::PackedBatchWitness::pack(&pp, slots).unwrap();
        let digests = witness.digests();
        let bundle = prover.prove_witness(&pp, &matrices, &witness).unwrap();

        let tables = PqTables::new();
        let st = FlockLnpsStatement {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &bundle.public_inputs,
            stage_a_proof: &bundle.proof,
            pubs: &pubs,
            digests: &digests,
        };
        let trace = build_flock_lnps_trace(&st, BuildMode::Honest);
        assert_eq!(trace.violations, 0);
        let prepared = PreparedFlockLnps::compile(&tables, trace);
        crate::backend::debug_check_wiring_values(&tables, &prepared);
        let (b_proof, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &b_proof)
            .expect("Stage-A + AkitaVerifier circuit must verify on CPU!");

        // Verify `FlockLnpsCompiledShape` + native `SetupMleBinding` parity and adversarial tamper rejection.
        let shape = crate::backend::FlockLnpsCompiledShape::compile_from_catalog(
            &tables,
            &pp,
            &matrices,
            &prover.verifier_setup,
            n,
        );
        crate::backend::verify_with_shape(&tables, &shape, &st, &b_proof)
            .expect("verify_with_shape must accept valid SetupMleBinding");

        let valid_bindings = b_proof.pub_bindings.as_ref().expect("pub_bindings present");
        let extracted = shape
            .extract_public_values(&st, valid_bindings)
            .expect("valid bindings extract");
        assert_eq!(extracted, b_proof.public_values, "extracted public_values mismatch");

        // 1. Missing `setup_mle_binding` -> REJECT
        let mut missing_setup = valid_bindings.clone();
        missing_setup.setup_mle_binding = None;
        assert!(
            shape.extract_public_values(&st, &missing_setup).is_err(),
            "missing SetupMleBinding must be rejected"
        );

        // 2. Forged `setup_mle_binding.eval` -> REJECT
        let mut forged_eval = valid_bindings.clone();
        forged_eval.setup_mle_binding.as_mut().unwrap().eval.c0 ^= 1;
        assert!(
            shape.extract_public_values(&st, &forged_eval).is_err(),
            "forged SetupMleBinding.eval must be rejected"
        );

        // 3. Forged `setup_mle_binding.point` -> REJECT
        let mut forged_pt = valid_bindings.clone();
        forged_pt.setup_mle_binding.as_mut().unwrap().point[0].c0 ^= 1;
        assert!(
            shape.extract_public_values(&st, &forged_pt).is_err(),
            "forged SetupMleBinding.point must be rejected"
        );

        // 4. Truncated `setup_mle_binding.point` -> REJECT
        let mut trunc_pt = valid_bindings.clone();
        trunc_pt.setup_mle_binding.as_mut().unwrap().point.pop();
        assert!(
            shape.extract_public_values(&st, &trunc_pt).is_err(),
            "truncated SetupMleBinding.point must be rejected"
        );
    }

    #[test]
    fn test_stage_b_geometry_across_batch_sizes() {
        let pp = ClientPublicParams::from_seed([0x42u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);
        let tables = PqTables::new();

        for n in [64usize, 4_096, 65_536] {
            let (nv_g, nv_v) = batch_nv_gv(n).unwrap();
            let prover = AkitaAggProver::from_pinned_catalog(nv_g).unwrap();
            let shape = crate::backend::FlockLnpsCompiledShape::compile_from_catalog(
                &tables,
                &pp,
                &matrices,
                &prover.verifier_setup,
                n,
            );
            let g = &shape.geometry;
            eprintln!(
                "[GEOMETRY N={n:5} nv_G={nv_g} nv_V={nv_v}] dense_words={:9} ({:6.2}M) committed_words={:9} dense_m={:2} nu={:2}",
                g.dense_words,
                g.dense_words as f64 / 1e6,
                g.committed_words,
                g.dense_m,
                shape.registry.nu(),
            );
            assert!(
                g.dense_words < (1usize << 27),
                "N={n}: dense_words {} must be < 2^27",
                g.dense_words
            );
            assert!(
                g.dense_m <= 34,
                "N={n}: dense_m {} must be <= 34",
                g.dense_m
            );
        }
    }
}
