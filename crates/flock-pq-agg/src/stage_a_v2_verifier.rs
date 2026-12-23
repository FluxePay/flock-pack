//! Complete Wave-2 Stage-B In-Circuit Verifier for Stage-A v2 (`A1 + A2 + A3 + A4`).
//!
//! Mirrors `fluxe_batch_statement::v2_statement::verify_stage_a_v2_statement` bit-for-bit on
//! `KeccakSpongeCircuit` + `F128TowerMul` + `F128LiftEval` + `LiftCoeffCheck32` +
//! `FastBoolTernary64` + `Blake3` + `Fp64SlotDot`:
//! 0. Binds `session_v2`, `matrix_seed`, `commit_g_bytes`, `commit_v_bytes` (batch-invariant!).
//! 1. **A2**: 12-layer `fluxe-keccak-gkr` (`ChainParams::FLUXE_V2`, 4-perm, 8 pieces)
//!    + native Stage-B verifier `v_public` public-input binding (per #28, 0 extra dense words!)
//!    + factored `S_H` `BinaryBatch` sumcheck (`eq_bit ⊗ eq_word`)
//!    + 3-chunk `F128 -> F_{p^2}` parity lift (`LiftCoeffCheck32` + `F128LiftEval`, never unpacking bits!).
//! 2. **A1**: 30-layer `Poseidon2-GKR` (`t = 12, R_F = 8, R_P = 22, x^5`).
//! 3. **A1**: Complete algebraic verification with ZERO unverified oracle values:
//!    - `SC_A1`: Degree-3 batched slot sumcheck (21 split claims: `UseHint`, coupled transport,
//!      `FoldProof` v2, `A_ring` `h_U`, `L2` norm, `slot_valid`, #28 `Fold255` uniqueness).
//!    - `SC_GZ`: Coupled transport inner-product sumcheck (`4` deg-2 `col` + `log_n` deg-3 `slot`).
//!    - `SC_L2`: Euclidean norm sumcheck (`13` deg-2 `(lane, ring)` + `log_n` deg-3 `slot`).
//!    - `SC_PAR`: #28 transport parity sumcheck `z_0 == c_i (mod 2)` (`8 + log_n` deg-3 rounds).
//! 4. **A4**: `FastBool` (`Sampler::Blake3`, `160` outputs, `balanced160`) on `G` + filler zero
//!    indicator `P_F` + masked 3-chunk lift + tensor-factored bindings for ALL 5 `G` batches
//!    (`p2`, `a1` incl. `A_ring` 256-block `Fp64SlotDot`, `gz`, `l2`, `par`)!
//! 5. **`SC_V`**: `nv_v`-round degree-2 linear-batch sumcheck binding ALL 3 `V` batches
//!    (`p2`, `a1`, `gz`) via tensor-factored `eq_v_lo[0..256] ⊗ eq_v_hi[0..64]` to ONE Akita opening!
//!
//! Returns `(g_point_lsb, g_negated_eval, v_point_lsb, v_eval)` ready for
//! `verify_akita_groups_proof_circuit`, plus `VPublicBinding` for the native Stage-B verifier!

use flock_field::F128;
use fluxe_batch_statement::fold_sponge::{FoldSpongeSchedule, FoldSpongeScheduleV3};
use fluxe_batch_statement::lift::{COEFF_EXT2_LEN, LiftShape};
use fluxe_batch_statement::v2_layout::{
    A_RING_BASE_LEN, B2_SQ_V2, B2_SQ_V3, G_LANES, G_LANE_VARS, G_LOCAL_VARS, G_LOCAL_VARS_V3,
    G_SLICES_V3, H_U_CHUNKS, H_U_ROWS, LANE_C255_SLACK_END, LANE_C255_SLACK_START,
    LANE_FOLD255_FLIP, LANE_SLOT_VALID, MODULE_RANK_V2, QUANT_HALF_STEP_V2, QUANT_STEP_GAMMA_V2,
    RANGE_C255_SLACK, RANGE_L2_SLACK, RANGE_L2_SLACK_V3, RANGE_R_E, RANGE_U0_I, RANGE_Z_0,
    RANGE_Z_S, RING_DEGREE_V2, SLICE_C_START, SLICE_H_FOLD_START, SLICE_H_U_START,
    SLICE_KECCAK_CUTS_START, SLICE_R_E_START, SLICE_SH_END, SLICE_SLACK_FLAGS, SLICE_U0_I_START,
    SLICE_U_I_START, SLICE_Z_0_START, SLICE_Z_S_START, V2PublicMatrices, V3PublicMatrices,
    V3_OFF_DIGESTS, V3_OFF_EQ2_RING, V3_OFF_H_FOLD, V3_OFF_P_S, V3_OFF_P_Y, V3_OFF_Q_TRANSPORT,
    V3_OFF_Q_USEHINT, V3_OFF_U_DERIVED, V3_OFF_V_FINAL, V3_SLICE_C_START, V3_SLICE_FILLER_START,
    V3_SLICE_H_FOLD_START, V3_SLICE_H_U_START, V3_SLICE_KECCAK_CUTS_START, V3_SLICE_R_E_START,
    V3_SLICE_SH_END, V3_SLICE_SLACK_FLAGS, V3_SLICE_U0_I_START, V3_SLICE_U_I_START,
    V3_SLICE_Z_0_START, V3_SLICE_Z_S_START, V_CELLS_PER_SLOT, V_LOCAL_VARS, V_OFF_DIGESTS,
    V_OFF_EQ2_RING, V_OFF_H_FOLD, V_OFF_P_S, V_OFF_P_Y, V_OFF_Q_TRANSPORT, V_OFF_Q_USEHINT,
    V_OFF_U_DERIVED, V_OFF_V_FINAL, Z_S_RINGS_V2, Z_S_RINGS_V3, batch_nv_gv, batch_nv_gv_v3,
};
use fluxe_batch_statement::v2_statement::{StageAV2StatementProof, StageAV3StatementProof};
use pq_lnps_zk::v2::ClientPublicParamsV2;
use pq_lnps_zk::v3::ClientPublicParamsV3;
use pq_wire::PublicInputs;

use crate::ccs_prove_circuit::{
    CcsFeeBinding, push_v_ext2_entry, verify_ccs_and_q2_evals_circuit,
    verify_ccs_and_q2_evals_v3_circuit,
};
use crate::circuit::{BuildMode, TraceBuilder, WireId};
use crate::coupling::Fp64Ext2;
use crate::fast_bool_circuit::{FastBoolCircuitOutput, verify_fast_bool_circuit};
use crate::fold_algebra_circuit::{verify_fold_algebra_circuit, verify_fold_algebra_v3_circuit};
use crate::fold_sponge_circuit::{
    SparseVClaim, SpongeGClaim, SpongePubWordBinding, bind_ext2_as_public,
    verify_fold_sponge_gkr_circuit, verify_fold_sponge_v3_gkr_circuit,
};
use crate::keccak_gkr_circuit::{
    AkitaSpongeGf128Circuit, GkrChainParams, GkrTable, KECCAK_LANES, KECCAK_RATE_LANES,
    eq_eval_f128_circuit, verify_keccak_gkr_chain_circuit,
};
use crate::lift_circuit::{
    LIFT_COEFFICIENTS, check_lift_coefficients_and_parity_circuit, eq_table_f128_circuit,
    eval_3chunk_lift_weight_masked_circuit, eval_lift_poly_circuit,
};
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit,
    dot_public_matrix_with_ext2_slot_dot, eval_eq_circuit, fp64_pow_nat, unpack_pair64,
};
use crate::tables::{FP64_MODULUS, WeightCrtTable};

/// Bundled native Stage-B P0-1 public bindings (`FoldSponge` `PubWord` waves + `SpendCcs` `fee`)
/// carried alongside [`crate::backend::StageBProofBundle`] and verified natively against `pubs`
/// in `< 2 ms` with zero extra Stage-B dense words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBPublicBindingsV2 {
    pub sponge_pub_bindings: Vec<SpongePubWordBinding>,
    pub ccs_fee_binding: CcsFeeBinding,
}

impl StageBPublicBindingsV2 {
    pub fn verify_against_pubs(&self, pubs: &[PublicInputs]) -> bool {
        self.sponge_pub_bindings
            .iter()
            .all(|b| b.verify_against_pubs(pubs))
            && self.ccs_fee_binding.verify_against_pubs(pubs)
    }
}

const SH_LOCAL_VARS: usize = 14; // 8 lane vars + 6 slice vars (`0..64`, slices `0..53` active)
const L2_RING_VARS: usize = 5;
const L2_LOCAL_VARS: usize = G_LANE_VARS + L2_RING_VARS; // 13
const L2_RING_VARS_V3: usize = 6;
const L2_LOCAL_VARS_V3: usize = G_LANE_VARS + L2_RING_VARS_V3; // 14

/// Public-input binding record emitted by [`verify_stage_a_v2_statement_circuit`] so the outer
/// Stage-B verifier can verify `v_public` directly against `pub_0..pub_{N-1}` in `< 5 ms`
/// with **0 extra dense words** inside Stage B (`PROTOCOL_CONTRACT_V2.md` §5.1, locked #28).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VPublicBinding {
    /// Record point `r_b1` (`log_n` `F128`s) for `boundaries[0]` (`Block(1)` lanes `0..6` = `pub[120..168]`).
    pub r_b1: Vec<F128>,
    /// Bit weights `w_b1_pub[0..384]` (`6 * 64` `F128`s) for `pub[120..168]`.
    pub w_b1_pub: Vec<F128>,
    /// Claimed `v_pub_b1 = sum_{r=0}^{N-1} eq(r_b1, r) * sum_{b=0}^{383} pub_r[120..168][b] * w_b1_pub[b]`.
    pub v_pub_b1: F128,
    /// Record point `r_bot` (`log_n` `F128`s) for `bottoms` (`Block(0)` lanes `2..17` = `pub[0..120]`).
    pub r_bot: Vec<F128>,
    /// Bit weights `w_bot_pub[0..960]` (`15 * 64` `F128`s) for `pub[0..120]`.
    pub w_bot_pub: Vec<F128>,
    /// Claimed `v_pub_bot = sum_{r=0}^{N-1} eq(r_bot, r) * sum_{b=0}^{959} pub_r[0..120][b] * w_bot_pub[b]`.
    pub v_pub_bot: F128,
}

impl VPublicBinding {
    /// Convert from `fluxe-batch-statement`'s `StageAV2PublicCheck` wire payload.
    pub fn from_stage_a_public_check(
        pc: &fluxe_batch_statement::v2_statement::StageAV2PublicCheck,
    ) -> Self {
        Self {
            r_b1: pc.r_b1.iter().map(|&x| gf128_to_f128(x)).collect(),
            w_b1_pub: pc.w_b1_pub.iter().map(|&x| gf128_to_f128(x)).collect(),
            v_pub_b1: gf128_to_f128(pc.v_pub_b1),
            r_bot: pc.r_bot.iter().map(|&x| gf128_to_f128(x)).collect(),
            w_bot_pub: pc.w_bot_pub.iter().map(|&x| gf128_to_f128(x)).collect(),
            v_pub_bot: gf128_to_f128(pc.v_pub_bot),
        }
    }

    /// Native `O(N)` Stage-B verifier check against public inputs `pubs` (`< 5 ms` at `N = 65,536`).
    pub fn verify_against_pubs(&self, pubs: &[PublicInputs]) -> bool {
        let n = pubs.len();
        let log_n = n.ilog2() as usize;
        if self.r_b1.len() != log_n
            || self.r_bot.len() != log_n
            || self.w_b1_pub.len() != 6 * 64
            || self.w_bot_pub.len() != 15 * 64
        {
            return false;
        }
        let eq_f128 = |pt: &[F128]| -> Vec<F128> {
            let mut t = vec![F128::ZERO; 1usize << pt.len()];
            t[0] = F128::ONE;
            for (v, &c) in pt.iter().enumerate() {
                let (lo, hi) = t.split_at_mut(1usize << v);
                for (l, h) in lo.iter_mut().zip(hi) {
                    *h = *l * c;
                    *l = *l + *h;
                }
            }
            t
        };

        // Check Block(1) (`pub[120..168]`)
        let eq_b1 = eq_f128(&self.r_b1);
        let mut acc_b1 = F128::ZERO;
        for (rec, pub_i) in pubs.iter().enumerate() {
            let pb = pub_i.to_bytes();
            let er = eq_b1[rec];
            let mut local = F128::ZERO;
            for l in 0..6usize {
                let mut word = u64::from_le_bytes(pb[120 + l * 8..128 + l * 8].try_into().unwrap());
                while word != 0 {
                    let b = word.trailing_zeros() as usize;
                    local = local + self.w_b1_pub[l * 64 + b];
                    word &= word - 1;
                }
            }
            acc_b1 = acc_b1 + er * local;
        }
        if acc_b1 != self.v_pub_b1 {
            return false;
        }

        // Check Block(0) (`pub[0..120]`)
        let eq_bot = eq_f128(&self.r_bot);
        let mut acc_bot = F128::ZERO;
        for (rec, pub_i) in pubs.iter().enumerate() {
            let pb = pub_i.to_bytes();
            let er = eq_bot[rec];
            let mut local = F128::ZERO;
            for l in 0..15usize {
                let mut word = u64::from_le_bytes(pb[l * 8..(l + 1) * 8].try_into().unwrap());
                while word != 0 {
                    let b = word.trailing_zeros() as usize;
                    local = local + self.w_bot_pub[l * 64 + b];
                    word &= word - 1;
                }
            }
            acc_bot = acc_bot + er * local;
        }
        acc_bot == self.v_pub_bot
    }
}

#[inline]
fn gf128_to_f128(x: fluxe_keccak_gkr::F) -> F128 {
    let b = x.to_le_bytes();
    F128::new(
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
    )
}

/// Evaluates `a * V` in `F_{p^2} = F_p[V]/(V^2 - 2)` using ONE `Fp64AddSub` (zero `Ext2Mul`!).
#[inline]
#[allow(dead_code)]
fn mul_ext_i_circuit(tb: &mut TraceBuilder<'_>, a: CircuitExt2) -> CircuitExt2 {
    let two_c1 = tb.emit_add_sub(a.c1, a.c1, false);
    CircuitExt2 {
        c0: two_c1,
        c1: a.c0,
    }
}

/// Evaluates a degree-2 univariate polynomial given its 3 evaluations on `{0, 1, 2}` at `r`.
/// Matches `fluxe_batch_statement::v2_statement::eval_deg2_from_grid` bit-for-bit.
fn eval_deg2_from_grid_circuit(
    tb: &mut TraceBuilder<'_>,
    evals: &[CircuitExt2; 3],
    r: CircuitExt2,
) -> CircuitExt2 {
    let inv2 = CircuitExt2::from_const(tb, Fp64Ext2::from_base(fp64_pow_nat(2, FP64_MODULUS - 2)));
    let one_c = CircuitExt2::one(tb);
    let two_c = CircuitExt2::from_const(tb, Fp64Ext2::from_base(2));
    let r1 = CircuitExt2::sub(tb, r, one_c);
    let r2 = CircuitExt2::sub(tb, r, two_c);
    let p0a = CircuitExt2::mul(tb, evals[0], r1);
    let p0b = CircuitExt2::mul(tb, p0a, r2);
    let t0 = CircuitExt2::mul(tb, p0b, inv2);
    let p1a = CircuitExt2::mul(tb, evals[1], r);
    let t1 = CircuitExt2::mul(tb, p1a, r2);
    let p2a = CircuitExt2::mul(tb, evals[2], r);
    let p2b = CircuitExt2::mul(tb, p2a, r1);
    let t2 = CircuitExt2::mul(tb, p2b, inv2);
    let diff = CircuitExt2::sub(tb, t0, t1);
    CircuitExt2::add(tb, diff, t2)
}

/// Evaluates a degree-3 univariate polynomial given its 4 evaluations on `{0, 1, 2, 3}` at `r`.
/// Matches `fluxe_batch_statement::v2_statement::eval_deg3_from_grid` bit-for-bit.
fn eval_deg3_from_grid_circuit(
    tb: &mut TraceBuilder<'_>,
    evals: &[CircuitExt2; 4],
    r: CircuitExt2,
) -> CircuitExt2 {
    const DENOMS: [i64; 4] = [-6, 2, -2, 6];
    let r_minus: [CircuitExt2; 4] = std::array::from_fn(|j| {
        if j == 0 {
            r
        } else {
            let jc = CircuitExt2::from_const(tb, Fp64Ext2::from_base(j as u64));
            CircuitExt2::sub(tb, r, jc)
        }
    });
    let mut res = CircuitExt2::zero(tb);
    for k in 0..4usize {
        let mut num = CircuitExt2::one(tb);
        for j in 0..4usize {
            if j != k {
                num = CircuitExt2::mul(tb, num, r_minus[j]);
            }
        }
        let d = DENOMS[k];
        let d_u64 = if d >= 0 {
            d as u64
        } else {
            FP64_MODULUS - ((-d) as u64)
        };
        let inv_d = fp64_pow_nat(d_u64, FP64_MODULUS - 2);
        let inv_d_c = CircuitExt2::from_const(tb, Fp64Ext2::from_base(inv_d));
        let scaled = CircuitExt2::mul(tb, num, inv_d_c);
        let term = CircuitExt2::mul(tb, evals[k], scaled);
        res = CircuitExt2::add(tb, res, term);
    }
    res
}

/// Generic degree-3 sumcheck `sum_i eq(tau, i) * a[i] * b[i] == running`,
/// returning `(r_pt, a_final, b_final)`. Mirrors `verify_deg3_eq_ab` bit-for-bit.
fn verify_deg3_eq_ab_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    tau: &[CircuitExt2],
    mut running: CircuitExt2,
) -> (Vec<CircuitExt2>, CircuitExt2, CircuitExt2) {
    let vars = tau.len();
    let mut r_pt = Vec::with_capacity(vars);
    for _round in 0..vars {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
        let e1 = CircuitExt2::sub(tb, running, msg[0]);
        let ch = ks.challenge_ext2(tb, 1)[0];
        running = eval_deg3_from_grid_circuit(tb, &[msg[0], e1, msg[1], msg[2]], ch);
        r_pt.push(ch);
    }
    let term = ks.receive_ext2_group(tb, proof_bytes, 2);
    let eq = eval_eq_circuit(tb, tau, &r_pt);
    let p0 = CircuitExt2::mul(tb, eq, term[0]);
    let lhs = CircuitExt2::mul(tb, p0, term[1]);
    CircuitExt2::assert_eq(tb, lhs, running);
    (r_pt, term[0], term[1])
}

/// In-circuit mirror of `fluxe_batch_statement::v2_statement::A1LinearMaps`, using
/// `dot_public_matrix_with_ext2_slot_dot` for `A_0(gamma_u)` (`32` rings) and `delta(gamma_u)` (`2` rings).
struct A1LinearMapsCircuit {
    gu_pows: [CircuitExt2; RING_DEGREE_V2],
    gp_pows: [CircuitExt2; RING_DEGREE_V2],
    gp_sum: CircuitExt2,
    gu_mod: CircuitExt2,
    gp_mod: CircuitExt2,
    a0_at_gu: [[CircuitExt2; Z_S_RINGS_V2]; MODULE_RANK_V2],
    const_uh_lin: [CircuitExt2; MODULE_RANK_V2],
    const_u0_at_gu: CircuitExt2,
    const_z0_at_gu: CircuitExt2,
    const_z0_at_gp: CircuitExt2,
    const_lin_defect: CircuitExt2,
}

impl A1LinearMapsCircuit {
    fn new(
        tb: &mut TraceBuilder<'_>,
        wcrt: &WeightCrtTable,
        matrices: &V2PublicMatrices,
        gamma_u: CircuitExt2,
        gamma_p: CircuitExt2,
        eta_lin: CircuitExt2,
    ) -> Self {
        let one_c = CircuitExt2::one(tb);
        let zero_c = CircuitExt2::zero(tb);
        let mut gu_pows = [zero_c; RING_DEGREE_V2];
        let mut gp_pows = [zero_c; RING_DEGREE_V2];
        let mut gu_p = one_c;
        let mut gp_p = one_c;
        let mut gu_sum = zero_c;
        let mut gp_sum = zero_c;
        for k in 0..RING_DEGREE_V2 {
            gu_pows[k] = gu_p;
            gp_pows[k] = gp_p;
            gu_sum = CircuitExt2::add(tb, gu_sum, gu_p);
            gp_sum = CircuitExt2::add(tb, gp_sum, gp_p);
            gu_p = CircuitExt2::mul(tb, gu_p, gamma_u);
            gp_p = CircuitExt2::mul(tb, gp_p, gamma_p);
        }
        let gu_mod = CircuitExt2::add(tb, gu_p, one_c);
        let gp_mod = CircuitExt2::add(tb, gp_p, one_c);

        // Evaluate `delta[0..2](gamma_u)` and `A_0[row, col](gamma_u)` in ONE public `Fp64SlotDot` batch!
        let mut pub_cols: Vec<Vec<u64>> = Vec::with_capacity(MODULE_RANK_V2 * (1 + Z_S_RINGS_V2));
        for row in 0..MODULE_RANK_V2 {
            let slice = &matrices.delta[row * RING_DEGREE_V2..(row + 1) * RING_DEGREE_V2];
            pub_cols.push(slice.iter().map(|c| c.to_canonical_u64()).collect());
        }
        for row in 0..MODULE_RANK_V2 {
            for col in 0..Z_S_RINGS_V2 {
                let poly = &matrices.a_0[row * Z_S_RINGS_V2 + col];
                pub_cols.push(poly.iter().map(|c| c.to_canonical_u64()).collect());
            }
        }
        let dots = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &gu_pows, &pub_cols);
        let delta_at_gu: [CircuitExt2; MODULE_RANK_V2] = [dots[0], dots[1]];
        let mut a0_at_gu = [[zero_c; Z_S_RINGS_V2]; MODULE_RANK_V2];
        for row in 0..MODULE_RANK_V2 {
            for col in 0..Z_S_RINGS_V2 {
                a0_at_gu[row][col] = dots[MODULE_RANK_V2 + row * Z_S_RINGS_V2 + col];
            }
        }

        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off_re_plus_half = CircuitExt2::from_const(
            tb,
            Fp64Ext2::from_base((RANGE_R_E.neg_bound as u64) + QUANT_HALF_STEP_V2),
        );
        let mut const_uh_lin = [zero_c; MODULE_RANK_V2];
        for row in 0..MODULE_RANK_V2 {
            let mut sum_a0 = zero_c;
            for col in 0..Z_S_RINGS_V2 {
                sum_a0 = CircuitExt2::add(tb, sum_a0, a0_at_gu[row][col]);
            }
            let t0 = CircuitExt2::mul_scalar(tb, sum_a0, off_zs);
            let t1 = CircuitExt2::add(tb, t0, off_re_plus_half);
            let t2 = CircuitExt2::mul(tb, t1, gu_sum);
            const_uh_lin[row] = CircuitExt2::sub(tb, delta_at_gu[row], t2);
        }

        let off_u0 = tb.pub_const(F128::new(RANGE_U0_I.neg_bound as u64, 0));
        let off_z0 = tb.pub_const(F128::new(RANGE_Z_0.neg_bound as u64, 0));
        let const_u0_at_gu = CircuitExt2::mul_scalar(tb, gu_sum, off_u0);
        let const_z0_at_gu = CircuitExt2::mul_scalar(tb, gu_sum, off_z0);
        let const_z0_at_gp = CircuitExt2::mul_scalar(tb, gp_sum, off_z0);

        // `lin_defect` index 1 is `(slot_valid - 1)` -> constant offset is `-eta_lin`!
        let const_lin_defect = CircuitExt2::sub(tb, zero_c, eta_lin);

        Self {
            gu_pows,
            gp_pows,
            gp_sum,
            gu_mod,
            gp_mod,
            a0_at_gu,
            const_uh_lin,
            const_u0_at_gu,
            const_z0_at_gu,
            const_z0_at_gp,
            const_lin_defect,
        }
    }
}

/// Absorbs `session_v2 = b"FLUXE-PQ-STAGEA-V2" (18 B) || N (8 B LE) || d_pub (32 B)` (`58 B`,
/// word-padded to `64 B` = `8` `u64` words) into `ks` using public-input wires `d_pub_w` (batch-invariant!).
fn absorb_session_v2_public_bytes(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    n: usize,
    d_pub_w: [WireId; 2],
) {
    let n_bytes = (n as u64).to_le_bytes();
    let mut prefix24 = [0u8; 24];
    prefix24[0..18].copy_from_slice(b"FLUXE-PQ-STAGEA-V2");
    prefix24[18..24].copy_from_slice(&n_bytes[0..6]);
    ks.absorb_public_bytes(tb, &prefix24);

    let (d0, d1) = unpack_pair64(tb, d_pub_w[0]);
    let (d2, d3) = unpack_pair64(tb, d_pub_w[1]);
    let d_limbs = [d0, d1, d2, d3];
    let mask_hi16 = tb.pub_const(F128::new(!0xFFFFu64, 0));
    let mask_lo48 = tb.pub_const(F128::new(!((1u64 << 48) - 1), 0));
    let pow48 = tb.pub_const(F128::new(1u64 << 48, 0));
    let pow16 = tb.pub_const(F128::new(1u64 << 16, 0));
    let zero_w = tb.pub_const(F128::ZERO);

    let mut lo48s = [zero_w; 4];
    let mut hi16s = [zero_w; 4];
    for (i, &dw) in d_limbs.iter().enumerate() {
        let dv = tb.wires[dw.0 as usize].val.lo;
        let lo48_w = tb.new_wire(F128::new(dv & ((1u64 << 48) - 1), 0));
        let hi16_w = tb.new_wire(F128::new(dv >> 48, 0));
        tb.emit_word_check(lo48_w, mask_lo48, 1);
        tb.emit_word_check(hi16_w, mask_hi16, 1);
        let hi_sh = tb.emit_mul(hi16_w, pow48);
        let recon = tb.emit_xor(lo48_w, hi_sh);
        tb.assert_eq_wires(recon, dw);
        lo48s[i] = lo48_w;
        hi16s[i] = hi16_w;
    }
    let n67 = u64::from(u16::from_le_bytes([n_bytes[6], n_bytes[7]]));
    let n67_w = tb.pub_const(F128::new(n67, 0));
    let w3 = {
        let sh = tb.emit_mul(lo48s[0], pow16);
        tb.emit_xor(n67_w, sh)
    };
    let w4 = {
        let sh = tb.emit_mul(lo48s[1], pow16);
        tb.emit_xor(hi16s[0], sh)
    };
    let w5 = {
        let sh = tb.emit_mul(lo48s[2], pow16);
        tb.emit_xor(hi16s[1], sh)
    };
    let w6 = {
        let sh = tb.emit_mul(lo48s[3], pow16);
        tb.emit_xor(hi16s[2], sh)
    };
    let w7 = hi16s[3];
    ks.absorb_u64_wires(tb, &[w3, w4, w5, w6, w7]);
}

/// Output emitted by [`verify_stage_a_v2_statement_circuit`] for downstream 2-group `(G, V)` Akita opening.
#[allow(dead_code)]
pub(crate) struct StageAV2CircuitOutput {
    pub g_point_lsb: Vec<CircuitExt2>,
    pub g_negated_eval: CircuitExt2,
    pub v_point_lsb: Vec<CircuitExt2>,
    pub v_eval: CircuitExt2,
    pub fast_bool: FastBoolCircuitOutput,
    pub v_public_binding: VPublicBinding,
    pub p0_pub_bindings: StageBPublicBindingsV2,
}

/// Complete Stage-B in-circuit verifier for Stage-A v2 (`verify_stage_a_v2_statement`, P0-1 closed).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_stage_a_v2_statement_circuit(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    ks: &mut KeccakSpongeCircuit,
    pp: &ClientPublicParamsV2,
    matrices: &V2PublicMatrices,
    n_slots: usize,
    d_pub_w: [WireId; 2],
    matrix_seed_w: &[WireId; 4],
    commit_g_words: &[WireId],
    commit_g_len: usize,
    commit_v_words: &[WireId],
    commit_v_len: usize,
    proof_bytes: &[u8],
    stmt_proof: &StageAV2StatementProof,
    pubs: &[PublicInputs],
) -> StageAV2CircuitOutput {
    let (nv_g, nv_v) = batch_nv_gv(n_slots).expect("supported Wave-2 batch size");
    let log_n = n_slots.ilog2() as usize;
    assert_eq!(pubs.len(), n_slots);
    let pubs_opt = (tb.mode != BuildMode::VerifierShape).then_some(pubs);

    // 0. Bind session_v2, matrix_seed, commit_g, commit_v (exact match to v2_statement.rs lines 2846-2849).
    absorb_session_v2_public_bytes(tb, ks, n_slots, d_pub_w);
    ks.absorb_u64_wires(tb, matrix_seed_w);
    ks.absorb_padded_u64_wires(tb, commit_g_words, commit_g_len);
    ks.absorb_padded_u64_wires(tb, commit_v_words, commit_v_len);

    // =========================================================================
    // 1. A2: 12-layer `fluxe-keccak-gkr` (`ChainParams::FLUXE_V2`) + S_H BinaryBatch + 3-Chunk Lift
    // =========================================================================
    let gkr_f128: Vec<F128> = stmt_proof.gkr_messages.iter().map(|&x| gf128_to_f128(x)).collect();
    let chain_claims = {
        let mut ch = AkitaSpongeGf128Circuit::new(ks, &gkr_f128);
        let instance = ch.sample_gf128_vec(tb, log_n);
        let claims =
            verify_keccak_gkr_chain_circuit(tb, &mut ch, GkrChainParams::FLUXE_V2, log_n, &instance);
        assert_eq!(ch.cursor, gkr_f128.len(), "unread Keccak-GKR messages");
        claims
    };

    let zero_f = tb.pub_const(F128::ZERO);

    let eval_pub_slice_native =
        |tb: &TraceBuilder<'_>, pt_wires: &[WireId], w_wires: &[WireId], byte_off: usize, lanes: usize| -> F128 {
            if tb.mode == BuildMode::VerifierShape {
                return F128::ZERO;
            }
            let pt: Vec<F128> = pt_wires.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
            let ws: Vec<F128> = w_wires.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
            let mut eq = vec![F128::ZERO; 1usize << pt.len()];
            eq[0] = F128::ONE;
            for (v, &c) in pt.iter().enumerate() {
                let (lo, hi) = eq.split_at_mut(1usize << v);
                for (l, h) in lo.iter_mut().zip(hi) {
                    *h = *l * c;
                    *l = *l + *h;
                }
            }
            use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
            pubs.par_iter()
                .enumerate()
                .map(|(rec, pub_i)| {
                    let pb = pub_i.to_bytes();
                    let er = eq[rec];
                    let mut loc = F128::ZERO;
                    for l in 0..lanes {
                        let mut word = u64::from_le_bytes(
                            pb[byte_off + l * 8..byte_off + (l + 1) * 8]
                                .try_into()
                                .unwrap(),
                        );
                        while word != 0 {
                            let b = word.trailing_zeros() as usize;
                            loc = loc + ws[l * 64 + b];
                            word &= word - 1;
                        }
                    }
                    er * loc
                })
                .reduce(|| F128::ZERO, |a, b| a + b)
        };

    let mut r_b1_pub = Vec::new();
    let mut w_b1_pub = Vec::new();
    let mut v_pub_b1_val = F128::ZERO;
    let mut r_bot_pub = Vec::new();
    let mut w_bot_pub = Vec::new();
    let mut v_pub_bot_val = F128::ZERO;

    let mut claim_targets = Vec::with_capacity(2 + chain_claims.boundaries.len());
    claim_targets.push(chain_claims.tops.value);

    for sc in chain_claims
        .boundaries
        .iter()
        .chain(std::iter::once(&chain_claims.bottoms))
    {
        let mut pub_contrib = zero_f;
        for &(table, scale) in &sc.parts {
            match table {
                GkrTable::Block(0) => {
                    let dom_lanes = [
                        u64::from_le_bytes(*b"FLUXE-PQ"),
                        u64::from_le_bytes(*b"-FS-V2\0\0"),
                    ];
                    let mut dom_w = zero_f;
                    for l in 0..2usize {
                        let mut word = dom_lanes[l];
                        while word != 0 {
                            let b = word.trailing_zeros() as usize;
                            dom_w = tb.emit_f128_add(dom_w, sc.weights[l * 64 + b]);
                            word &= word - 1;
                        }
                    }
                    pub_contrib = tb.emit_f128_fma(scale, dom_w, pub_contrib);

                    let scaled_ws: Vec<WireId> = sc.weights[2 * 64..17 * 64]
                        .iter()
                        .map(|&ww| tb.emit_f128_mul(scale, ww))
                        .collect();
                    let v_pub_val =
                        eval_pub_slice_native(tb, &sc.record, &scaled_ws, 0, 15);
                    r_bot_pub = sc.record.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
                    w_bot_pub = scaled_ws
                        .iter()
                        .map(|&w| tb.wires[w.0 as usize].val)
                        .collect();
                    v_pub_bot_val = v_pub_val;
                    for &rw in &sc.record {
                        let p = tb.pub_input(tb.wires[rw.0 as usize].val);
                        tb.assert_eq_wires(rw, p);
                    }
                    for &sw in &scaled_ws {
                        let p = tb.pub_input(tb.wires[sw.0 as usize].val);
                        tb.assert_eq_wires(sw, p);
                    }
                    let vp_w = tb.pub_input(v_pub_val);
                    pub_contrib = tb.emit_f128_add(pub_contrib, vp_w);
                }
                GkrTable::Block(1) => {
                    let scaled_ws: Vec<WireId> = sc.weights[0..6 * 64]
                        .iter()
                        .map(|&ww| tb.emit_f128_mul(scale, ww))
                        .collect();
                    let v_pub_val =
                        eval_pub_slice_native(tb, &sc.record, &scaled_ws, 120, 6);
                    r_b1_pub = sc.record.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
                    w_b1_pub = scaled_ws
                        .iter()
                        .map(|&w| tb.wires[w.0 as usize].val)
                        .collect();
                    v_pub_b1_val = v_pub_val;
                    for &rw in &sc.record {
                        let p = tb.pub_input(tb.wires[rw.0 as usize].val);
                        tb.assert_eq_wires(rw, p);
                    }
                    for &sw in &scaled_ws {
                        let p = tb.pub_input(tb.wires[sw.0 as usize].val);
                        tb.assert_eq_wires(sw, p);
                    }
                    let vp_w = tb.pub_input(v_pub_val);
                    pub_contrib = tb.emit_f128_add(pub_contrib, vp_w);
                }
                GkrTable::Block(3) => {
                    let mut pad_w = zero_f;
                    for b in 0..5usize {
                        pad_w = tb.emit_f128_add(pad_w, sc.weights[4 * 64 + b]);
                    }
                    pad_w = tb.emit_f128_add(pad_w, sc.weights[16 * 64 + 63]);
                    pub_contrib = tb.emit_f128_fma(scale, pad_w, pub_contrib);
                }
                _ => {}
            }
        }
        let target = tb.emit_f128_add(sc.value, pub_contrib);
        claim_targets.push(target);
    }

    // S_H BinaryBatch degree-2 sumcheck (`sh_total_vars = 14 + log_n`)
    let sh_total_vars = SH_LOCAL_VARS + log_n;
    assert_eq!(stmt_proof.binary_batch_rounds.len(), sh_total_vars);

    let (r_h_lsb, v_h) = {
        let mut ch = AkitaSpongeGf128Circuit::new(ks, &[]);
        let alphas = ch.sample_gf128_vec(tb, claim_targets.len());
        let mut running = zero_f;
        for (&t, &a) in claim_targets.iter().zip(&alphas) {
            running = tb.emit_f128_fma(a, t, running);
        }
        let mut pt = Vec::with_capacity(sh_total_vars);
        for &[c0_g, c2_g] in &stmt_proof.binary_batch_rounds {
            let c0 = tb.new_wire(gf128_to_f128(c0_g));
            ch.observe_wire(tb, c0);
            let c2 = tb.new_wire(gf128_to_f128(c2_g));
            ch.observe_wire(tb, c2);
            let r = ch.sample_gf128(tb);
            let c1 = tb.emit_f128_add(running, c2);
            let inner = tb.emit_f128_fma(r, c2, c1);
            running = tb.emit_f128_fma(r, inner, c0);
            pt.push(r);
        }
        let vh_w = tb.new_wire(gf128_to_f128(stmt_proof.v_h));
        ch.observe_wire(tb, vh_w);

        let (r_local, r_rec) = pt.split_at(SH_LOCAL_VARS);
        let eq_bit = eq_table_f128_circuit(tb, &r_local[..6]);
        let eq_word = eq_table_f128_circuit(tb, &r_local[6..]);

        let mut total_w = zero_f;

        // TopClaim
        {
            let eq_rec = eq_eval_f128_circuit(tb, &chain_claims.tops.instance, r_rec);
            let eq_piece = eq_table_f128_circuit(tb, &chain_claims.tops.piece);
            let eq_lane = eq_table_f128_circuit(tb, &chain_claims.tops.lane);
            let mut word_dot = zero_f;
            for b in 0..64usize {
                let xb = tb.pub_const(F128::new(1u64 << b, 0));
                word_dot = tb.emit_f128_fma(eq_bit[b], xb, word_dot);
            }
            let mut top_sum = zero_f;
            for c in 0..7usize {
                let mut lane_acc = zero_f;
                for l in 0..KECCAK_LANES {
                    let w_idx = SLICE_KECCAK_CUTS_START * 4 + c * KECCAK_LANES + l;
                    lane_acc = tb.emit_f128_fma(eq_lane[l], eq_word[w_idx], lane_acc);
                }
                top_sum = tb.emit_f128_fma(eq_piece[c], lane_acc, top_sum);
            }
            {
                let mut lane_acc = zero_f;
                for l in 0..4usize {
                    let w_idx = SLICE_C_START * 4 + l;
                    lane_acc = tb.emit_f128_fma(eq_lane[l], eq_word[w_idx], lane_acc);
                }
                top_sum = tb.emit_f128_fma(eq_piece[7], lane_acc, top_sum);
            }
            let local_dot = tb.emit_f128_mul(word_dot, top_sum);
            let alpha_rec = tb.emit_f128_mul(alphas[0], eq_rec);
            total_w = tb.emit_f128_fma(alpha_rec, local_dot, total_w);
        }

        // StateClaims (`boundaries[0..3]` + `bottoms`)
        for (idx, sc) in chain_claims
            .boundaries
            .iter()
            .chain(std::iter::once(&chain_claims.bottoms))
            .enumerate()
        {
            let eq_rec = eq_eval_f128_circuit(tb, &sc.record, r_rec);
            let max_lanes = sc
                .parts
                .iter()
                .map(|&(t, _)| match t {
                    GkrTable::Block(0) => 0,
                    GkrTable::Block(1) | GkrTable::Block(2) => KECCAK_RATE_LANES,
                    GkrTable::Block(3) => 4,
                    GkrTable::Cut(_) => KECCAK_LANES,
                    _ => 0,
                })
                .max()
                .unwrap_or(0);
            let mut lane_dots = Vec::with_capacity(max_lanes);
            for l in 0..max_lanes {
                let mut acc = zero_f;
                for b in 0..64usize {
                    acc = tb.emit_f128_fma(sc.weights[l * 64 + b], eq_bit[b], acc);
                }
                lane_dots.push(acc);
            }
            let mut local_dot = zero_f;
            for &(table, scale) in &sc.parts {
                let mut part_acc = zero_f;
                match table {
                    GkrTable::Block(0) => {}
                    GkrTable::Block(1) => {
                        for l in 6..KECCAK_RATE_LANES {
                            let w_idx = SLICE_H_U_START * 4 + (l - 6);
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    GkrTable::Block(2) => {
                        for l in 0..KECCAK_RATE_LANES {
                            let w_idx = SLICE_H_U_START * 4 + 11 + l;
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    GkrTable::Block(3) => {
                        for l in 0..4usize {
                            let w_idx = SLICE_H_FOLD_START * 4 + l;
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    GkrTable::Cut(c) => {
                        for l in 0..KECCAK_LANES {
                            let w_idx = SLICE_KECCAK_CUTS_START * 4 + c * KECCAK_LANES + l;
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    _ => unreachable!("ChainParams::FLUXE_V2 has sampler_blocks == 0"),
                }
                local_dot = tb.emit_f128_fma(scale, part_acc, local_dot);
            }
            let alpha_rec = tb.emit_f128_mul(alphas[1 + idx], eq_rec);
            total_w = tb.emit_f128_fma(alpha_rec, local_dot, total_w);
        }

        let lhs = tb.emit_f128_mul(vh_w, total_w);
        tb.assert_eq_wires(lhs, running);
        (pt, vh_w)
    };

    // 3-Chunk `F128 -> F_{p^2}` Parity Lift (`verify_lift_bridge`)
    let lift_shape = LiftShape::for_fluxe_v2_batch(n_slots).expect("valid v2 lift shape");
    ks.absorb_public_bytes(tb, &lift_shape.encode_bytes());
    let coeff_pairs = ks.receive_ext2_group(tb, proof_bytes, COEFF_EXT2_LEN);
    let c_prime_wires: [WireId; LIFT_COEFFICIENTS] = std::array::from_fn(|j| {
        if j % 2 == 0 {
            coeff_pairs[j / 2].c0
        } else {
            coeff_pairs[j / 2].c1
        }
    });
    check_lift_coefficients_and_parity_circuit(tb, &c_prime_wires, v_h);
    let lift_xi = ks.challenge_ext2(tb, 1)[0];
    let lift_target_ext2 = eval_lift_poly_circuit(tb, &c_prime_wires, lift_xi);
    tb.profile("v2.1 Keccak-GKR + Lift");

    // =========================================================================
    // 2. A1.1: Complete 8-Wave `Poseidon2-Q64` Duplex Sponge GKR (`fold_sponge`)
    // =========================================================================
    let one_c = CircuitExt2::one(tb);
    let zero_c = CircuitExt2::zero(tb);
    let two_c = CircuitExt2::from_const(tb, Fp64Ext2::from_base(2));

    let sponge_sched = FoldSpongeSchedule::build(&pp.circuit.seed_32b, &pp.fold.seed_32b);
    let sponge_out =
        verify_fold_sponge_gkr_circuit(tb, ks, proof_bytes, &sponge_sched, pubs_opt, log_n);
    tb.profile("v2.2 FoldSponge 8-wave P2-GKR");

    // =========================================================================
    // 2b. A1.2: Complete `SpendCcs` Region-2 + `q2_eval` (`ccs_prove`)
    // =========================================================================
    let ccs_out = verify_ccs_and_q2_evals_circuit(
        tb,
        ks,
        wcrt,
        proof_bytes,
        &pp.circuit,
        &pp.fold,
        pubs_opt,
        log_n,
    );
    tb.profile("v2.2b SpendCcs + q2_eval");

    // =========================================================================
    // 2c. A1.5 (#47): Native `digests` MLE Check (`StageAV2DigestsCheck`)
    // =========================================================================
    let r_dig_slot = ks.challenge_ext2(tb, log_n);
    let r_dig_idx = ks.challenge_ext2(tb, 7);
    let eq_dig_idx = build_eq_table_circuit(tb, &r_dig_idx);
    let v_dig_claim = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
    // Bind `(r_dig_slot, r_dig_idx, v_dig_claim)` as Stage-B public inputs so the outer verifier
    // enforces `digests_check.verify_native(pubs, digests)` (#47) with 0 extra dense words!
    for &x in &r_dig_slot {
        let _ = bind_ext2_as_public(tb, x);
    }
    for &x in &r_dig_idx {
        let _ = bind_ext2_as_public(tb, x);
    }
    let _ = bind_ext2_as_public(tb, v_dig_claim);

    // =========================================================================
    // 3. A1.3: `SC_A1` (22 split claims -> MUST sum to 0!)
    // =========================================================================
    let tau_a1 = ks.challenge_ext2(tb, log_n);
    let gamma_u = ks.challenge_ext2(tb, 1)[0];
    let gamma_p = ks.challenge_ext2(tb, 1)[0];
    let rho_a1 = ks.challenge_ext2(tb, 1)[0];
    let eta_lin = ks.challenge_ext2(tb, 1)[0];

    let maps = A1LinearMapsCircuit::new(tb, wcrt, matrices, gamma_u, gamma_p, eta_lin);

    let mut running_a1 = zero_c;
    let mut r_slot_a1 = Vec::with_capacity(log_n);
    for _round in 0..log_n {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
        let e1 = CircuitExt2::sub(tb, running_a1, msg[0]);
        let ch = ks.challenge_ext2(tb, 1)[0];
        running_a1 = eval_deg3_from_grid_circuit(tb, &[msg[0], e1, msg[1], msg[2]], ch);
        r_slot_a1.push(ch);
    }

    let a1_term = ks.receive_ext2_group(tb, proof_bytes, 22);
    let rho2 = CircuitExt2::mul(tb, rho_a1, rho_a1);
    let rho3 = CircuitExt2::mul(tb, rho2, rho_a1);
    let rho4 = CircuitExt2::mul(tb, rho3, rho_a1);
    let rho5 = CircuitExt2::mul(tb, rho4, rho_a1);
    let ext_256 = CircuitExt2::from_const(tb, Fp64Ext2::from_base(256));
    let ext_b2_sq = CircuitExt2::from_const(tb, Fp64Ext2::from_base(B2_SQ_V2));

    let z0_gu = CircuitExt2::sub(tb, a1_term[4], maps.const_z0_at_gu);
    let z0_gp = CircuitExt2::sub(tb, a1_term[5], maps.const_z0_at_gp);
    let uh0 = {
        let s0 = CircuitExt2::add(tb, a1_term[0], maps.const_uh_lin[0]);
        let q0 = CircuitExt2::mul(tb, maps.gu_mod, a1_term[12]);
        let lhs0 = CircuitExt2::sub(tb, s0, q0);
        let u0 = CircuitExt2::sub(tb, a1_term[2], maps.const_u0_at_gu);
        let u_diff = CircuitExt2::sub(tb, a1_term[14], u0);
        let rhs0 = CircuitExt2::mul(tb, u_diff, z0_gu);
        CircuitExt2::sub(tb, lhs0, rhs0)
    };
    let uh1 = {
        let s1 = CircuitExt2::add(tb, a1_term[1], maps.const_uh_lin[1]);
        let q1 = CircuitExt2::mul(tb, maps.gu_mod, a1_term[13]);
        let lhs1 = CircuitExt2::sub(tb, s1, q1);
        let u1 = CircuitExt2::sub(tb, a1_term[3], maps.const_u0_at_gu);
        let u_diff = CircuitExt2::sub(tb, a1_term[15], u1);
        let rhs1 = CircuitExt2::mul(tb, u_diff, z0_gu);
        CircuitExt2::sub(tb, lhs1, rhs1)
    };
    let pz = {
        let h_gz = CircuitExt2::mul(tb, a1_term[19], a1_term[21]);
        let d = CircuitExt2::sub(tb, h_gz, a1_term[16]);
        let p = CircuitExt2::mul(tb, a1_term[17], z0_gp);
        CircuitExt2::sub(tb, d, p)
    };
    let lin = {
        let s = CircuitExt2::add(tb, a1_term[6], a1_term[18]);
        CircuitExt2::add(tb, s, maps.const_lin_defect)
    };
    let l2 = {
        let s = CircuitExt2::add(tb, a1_term[20], a1_term[11]);
        CircuitExt2::sub(tb, s, ext_b2_sq)
    };
    let fold255_eq = {
        let f256 = CircuitExt2::mul(tb, ext_256, a1_term[9]);
        let s_f256 = CircuitExt2::add(tb, a1_term[7], f256);
        let p79 = CircuitExt2::mul(tb, a1_term[9], a1_term[7]);
        let two_p79 = CircuitExt2::mul(tb, two_c, p79);
        let c_sum = CircuitExt2::sub(tb, s_f256, two_p79);

        let s89 = CircuitExt2::add(tb, a1_term[8], a1_term[9]);
        let p89 = CircuitExt2::mul(tb, a1_term[9], a1_term[8]);
        let two_p89 = CircuitExt2::mul(tb, two_c, p89);
        let c_255 = CircuitExt2::sub(tb, s89, two_p89);

        let two_csum = CircuitExt2::mul(tb, two_c, c_sum);
        let a = CircuitExt2::add(tb, two_csum, c_255);
        let b = CircuitExt2::add(tb, a, a1_term[10]);
        CircuitExt2::sub(tb, b, ext_256)
    };
    let f_tot = {
        let t1 = CircuitExt2::mul(tb, rho_a1, uh1);
        let t2 = CircuitExt2::mul(tb, rho2, pz);
        let t3 = CircuitExt2::mul(tb, rho3, lin);
        let t4 = CircuitExt2::mul(tb, rho4, l2);
        let t5 = CircuitExt2::mul(tb, rho5, fold255_eq);
        let s01 = CircuitExt2::add(tb, uh0, t1);
        let s23 = CircuitExt2::add(tb, t2, t3);
        let s45 = CircuitExt2::add(tb, t4, t5);
        let s0123 = CircuitExt2::add(tb, s01, s23);
        CircuitExt2::add(tb, s0123, s45)
    };
    let eq_a1 = eval_eq_circuit(tb, &tau_a1, &r_slot_a1);
    let a1_lhs = CircuitExt2::mul(tb, eq_a1, f_tot);
    CircuitExt2::assert_eq(tb, a1_lhs, running_a1);

    // =========================================================================
    // 3a. `fold_algebra`: ALL 8 `FoldProofV2` algebraic checks + `SC_H_LANE`
    // =========================================================================
    let fold_alg_v_claims = verify_fold_algebra_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &r_slot_a1,
        gamma_p,
        a1_term[19],
    );

    // =========================================================================
    // 3b. `SC_GZ`: Coupled transport inner-product sumcheck
    // =========================================================================
    let (r_col_gz, r_slot_gz, gz_g_claim, gz_zs_claim) = {
        let mut running = a1_term[21];
        let mut r_col = Vec::with_capacity(4);
        for _round in 0..4 {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let e1 = CircuitExt2::sub(tb, running, msg[0]);
            let ch = ks.challenge_ext2(tb, 1)[0];
            running = eval_deg2_from_grid_circuit(tb, &[msg[0], e1, msg[1]], ch);
            r_col.push(ch);
        }
        let (r_slot, g_fin, z_fin) =
            verify_deg3_eq_ab_circuit(tb, ks, proof_bytes, &r_slot_a1, running);
        (r_col, r_slot, g_fin, z_fin)
    };

    // =========================================================================
    // 3c. `SC_L2`: Euclidean norm sumcheck
    // =========================================================================
    let (r_lane_l2, r_ring_l2, r_slot_l2, l2_val_claim) = {
        let mut running = a1_term[20];
        let mut r_local = Vec::with_capacity(L2_LOCAL_VARS);
        for _round in 0..L2_LOCAL_VARS {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let e1 = CircuitExt2::sub(tb, running, msg[0]);
            let ch = ks.challenge_ext2(tb, 1)[0];
            running = eval_deg2_from_grid_circuit(tb, &[msg[0], e1, msg[1]], ch);
            r_local.push(ch);
        }
        let (r_slot, v_fin, v_fin2) =
            verify_deg3_eq_ab_circuit(tb, ks, proof_bytes, &r_slot_a1, running);
        CircuitExt2::assert_eq(tb, v_fin, v_fin2);
        (
            r_local[0..G_LANE_VARS].to_vec(),
            r_local[G_LANE_VARS..L2_LOCAL_VARS].to_vec(),
            r_slot,
            v_fin,
        )
    };

    // =========================================================================
    // 3d. `SC_PAR`: #28 transport parity `z_0 == c_i (mod 2)`
    // =========================================================================
    let tau_par = ks.challenge_ext2(tb, G_LANE_VARS + log_n);
    let (r_lane_par, r_slot_par, par_term) = {
        let vars = G_LANE_VARS + log_n;
        let mut running = zero_c;
        let mut r_pt = Vec::with_capacity(vars);
        for _round in 0..vars {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
            let e1 = CircuitExt2::sub(tb, running, msg[0]);
            let ch = ks.challenge_ext2(tb, 1)[0];
            running = eval_deg3_from_grid_circuit(tb, &[msg[0], e1, msg[1], msg[2]], ch);
            r_pt.push(ch);
        }
        let term = ks.receive_ext2_group(tb, proof_bytes, 4);
        let xor01 = {
            let s = CircuitExt2::add(tb, term[0], term[1]);
            let p = CircuitExt2::mul(tb, term[0], term[1]);
            let two_p = CircuitExt2::mul(tb, two_c, p);
            CircuitExt2::sub(tb, s, two_p)
        };
        let xor23 = {
            let s = CircuitExt2::add(tb, term[2], term[3]);
            let p = CircuitExt2::mul(tb, term[2], term[3]);
            let two_p = CircuitExt2::mul(tb, two_c, p);
            CircuitExt2::sub(tb, s, two_p)
        };
        let s_xor = CircuitExt2::add(tb, xor01, xor23);
        let f = CircuitExt2::sub(tb, s_xor, one_c);
        let eq = eval_eq_circuit(tb, &tau_par, &r_pt);
        let lhs = CircuitExt2::mul(tb, eq, f);
        CircuitExt2::assert_eq(tb, lhs, running);
        (
            r_pt[0..G_LANE_VARS].to_vec(),
            r_pt[G_LANE_VARS..vars].to_vec(),
            term,
        )
    };

    tb.profile("v2.3 SC_A1 + FoldAlg + SC_GZ/L2/PAR");

    // =========================================================================
    // 4. A4: `FastBool` (`Sampler::Blake3`, `160` outputs) on `G` + ALL `G` Opening Bindings!
    // =========================================================================
    let beta_fill = ks.challenge_ext2(tb, 1)[0];
    let alpha_lift = ks.challenge_ext2(tb, 1)[0];
    let gamma_g_bind = ks.challenge_ext2(tb, 1)[0];

    let mut gp = one_c;
    let mut next_gg = |tb: &mut TraceBuilder<'_>| -> CircuitExt2 {
        gp = CircuitExt2::mul(tb, gp, gamma_g_bind);
        gp
    };
    let g_a1_scales: [CircuitExt2; 12] = std::array::from_fn(|_| next_gg(tb));
    let g_gz_scale = next_gg(tb);
    let g_l2_scale = next_gg(tb);
    let g_par_scales: [CircuitExt2; 4] = std::array::from_fn(|_| next_gg(tb));
    let g_sponge_scales: Vec<CircuitExt2> = (0..sponge_out.g_claims.len())
        .map(|_| next_gg(tb))
        .collect();

    let eq_col_gz = build_eq_table_circuit(tb, &r_col_gz);
    let eq_ring_l2 = build_eq_table_circuit(tb, &r_ring_l2);
    let eq_lane_l2 = build_eq_table_circuit(tb, &r_lane_l2);
    let eq_lane_par = build_eq_table_circuit(tb, &r_lane_par);

    // Offsets for `SC_GZ` and `SC_L2` raw bit-plane targets
    let gz_zs_offset = {
        let mut col_sum = zero_c;
        for &e in &eq_col_gz {
            col_sum = CircuitExt2::add(tb, col_sum, e);
        }
        let cg = CircuitExt2::mul(tb, col_sum, maps.gp_sum);
        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        CircuitExt2::mul_scalar(tb, cg, off_zs)
    };
    let l2_offset = {
        let mut sum_zs = zero_c;
        for r in 0..Z_S_RINGS_V2 {
            sum_zs = CircuitExt2::add(tb, sum_zs, eq_ring_l2[r]);
        }
        let sum_re = CircuitExt2::add(tb, eq_ring_l2[Z_S_RINGS_V2], eq_ring_l2[Z_S_RINGS_V2 + 1]);
        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off_re = tb.pub_const(F128::new(RANGE_R_E.neg_bound as u64, 0));
        let t_zs = CircuitExt2::mul_scalar(tb, sum_zs, off_zs);
        let t_re = CircuitExt2::mul_scalar(tb, sum_re, off_re);
        CircuitExt2::add(tb, t_zs, t_re)
    };

    let gz_zs_raw_target = CircuitExt2::add(tb, gz_zs_claim, gz_zs_offset);
    let l2_raw_target = CircuitExt2::add(tb, l2_val_claim, l2_offset);
    let mut target_lin_g = CircuitExt2::mul(tb, alpha_lift, lift_target_ext2);
    for k in 0..12 {
        let t = CircuitExt2::mul(tb, g_a1_scales[k], a1_term[k]);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }
    {
        let t_gz = CircuitExt2::mul(tb, g_gz_scale, gz_zs_raw_target);
        let t_l2 = CircuitExt2::mul(tb, g_l2_scale, l2_raw_target);
        let s = CircuitExt2::add(tb, t_gz, t_l2);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, s);
    }
    for k in 0..4 {
        let t = CircuitExt2::mul(tb, g_par_scales[k], par_term[k]);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }
    for (gc, &sc) in sponge_out.g_claims.iter().zip(&g_sponge_scales) {
        let tgt = match gc {
            SpongeGClaim::HFold { target, .. } | SpongeGClaim::U1Derived { target, .. } => *target,
        };
        let t = CircuitExt2::mul(tb, sc, tgt);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }

    // Precompute powers `eta_lin^0..34` once (shared by `G` binding and `SC_V`)
    let mut eta_pows = [one_c; 35];
    for k in 1..35 {
        eta_pows[k] = CircuitExt2::mul(tb, eta_pows[k - 1], eta_lin);
    }
    let inv256_w = tb.pub_const(F128::new(fp64_pow_nat(256, FP64_MODULUS - 2), 0));

    let widths = lift_shape.widths();
    let fast_bool = verify_fast_bool_circuit(
        tb,
        ks,
        proof_bytes,
        nv_g,
        None,
        target_lin_g,
        |tb, r_g_lsb| {
            let r_local = &r_g_lsb[0..G_LOCAL_VARS];
            let r_slot = &r_g_lsb[G_LOCAL_VARS..nv_g];
            let r_lane = &r_local[0..G_LANE_VARS];
            let r_slice = &r_local[G_LANE_VARS..G_LOCAL_VARS];

            // Factored `eq_lane[0..256]` (255 muls) & `eq_slice[0..512]` (511 muls)
            // — NEVER allocate 131,072 dense local wires!
            let eq_lane = build_eq_table_circuit(tb, r_lane);
            let eq_slice = build_eq_table_circuit(tb, r_slice);

            // 1. Filler indicator `P_F(r_local)` reusing `eq_lane` & `eq_slice`!
            let fill_term = {
                let mut sum_192_256 = zero_c;
                for &e in &eq_lane[192..G_LANES] {
                    sum_192_256 = CircuitExt2::add(tb, sum_192_256, e);
                }
                let mut sum_57_256 = zero_c;
                for &e in &eq_lane[LANE_C255_SLACK_END..G_LANES] {
                    sum_57_256 = CircuitExt2::add(tb, sum_57_256, e);
                }
                let t52 = CircuitExt2::mul(tb, eq_slice[52], sum_192_256);
                let t509 = CircuitExt2::mul(tb, eq_slice[509], sum_57_256);
                let s1 = CircuitExt2::add(tb, t52, t509);
                let s2 = CircuitExt2::add(tb, eq_slice[510], eq_slice[511]);
                let fill_ind = CircuitExt2::add(tb, s1, s2);
                CircuitExt2::mul(tb, beta_fill, fill_ind)
            };

            // 2. Masked 3-chunk lift extension
            let lift_term = {
                let mut sh_point_lsb = Vec::with_capacity(SH_LOCAL_VARS + log_n);
                sh_point_lsb.extend_from_slice(&r_local[0..SH_LOCAL_VARS]);
                sh_point_lsb.extend_from_slice(r_slot);
                let upper_slice = &r_local[SH_LOCAL_VARS..G_LOCAL_VARS];
                let lift_ext = eval_3chunk_lift_weight_masked_circuit(
                    tb,
                    widths,
                    &r_h_lsb,
                    lift_xi,
                    &sh_point_lsb,
                    upper_slice,
                    |idx| (idx & 63) < SLICE_SH_END,
                );
                CircuitExt2::mul(tb, alpha_lift, lift_ext)
            };

            // 3. Shared lane inner products (`O(256)` each)
            let mut lane_dot_gu = zero_c;
            let mut lane_dot_gp = zero_c;
            let mut lane_dot_l2 = zero_c;
            let mut lane_dot_par = zero_c;
            for l in 0..RING_DEGREE_V2 {
                let t_gu = CircuitExt2::mul(tb, maps.gu_pows[l], eq_lane[l]);
                lane_dot_gu = CircuitExt2::add(tb, lane_dot_gu, t_gu);
                let t_gp = CircuitExt2::mul(tb, maps.gp_pows[l], eq_lane[l]);
                lane_dot_gp = CircuitExt2::add(tb, lane_dot_gp, t_gp);
                let t_l2 = CircuitExt2::mul(tb, eq_lane_l2[l], eq_lane[l]);
                lane_dot_l2 = CircuitExt2::add(tb, lane_dot_l2, t_l2);
                let t_par = CircuitExt2::mul(tb, eq_lane_par[l], eq_lane[l]);
                lane_dot_par = CircuitExt2::add(tb, lane_dot_par, t_par);
            }
            let lane_dot_word_pow2: [CircuitExt2; 4] = std::array::from_fn(|w| {
                let mut acc = zero_c;
                for b in 0..64usize {
                    let pow_w = tb.pub_const(F128::new(1u64 << b, 0));
                    let t = CircuitExt2::mul_scalar(tb, eq_lane[w * 64 + b], pow_w);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });

            // Precompute shared bit-plane slice sums for `z_s[0..16]` and `r_e[0..2]`
            // (reused across `a1`, `gz`, and `l2`!)
            let zs_slice_sum: [CircuitExt2; Z_S_RINGS_V2] = std::array::from_fn(|col| {
                let mut acc = zero_c;
                for plane in 0..19 {
                    let wp = tb.pub_const(F128::new(RANGE_Z_S.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(tb, eq_slice[SLICE_Z_S_START + col * 19 + plane], wp);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });
            let re_slice_sum: [CircuitExt2; MODULE_RANK_V2] = std::array::from_fn(|row| {
                let mut acc = zero_c;
                for plane in 0..20 {
                    let wp = tb.pub_const(F128::new(RANGE_R_E.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(tb, eq_slice[SLICE_R_E_START + row * 20 + plane], wp);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });

            let u0_slice_sum: [CircuitExt2; MODULE_RANK_V2] = std::array::from_fn(|row| {
                let mut acc = zero_c;
                for plane in 0..8 {
                    let wp = tb.pub_const(F128::new(RANGE_U0_I.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(
                        tb,
                        eq_slice[SLICE_U0_I_START + row * 8 + plane],
                        wp,
                    );
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });

            // 3b. `a1` batch (12 `G`-linear claims)
            let loc_a1 = {
                // Claims 0 & 1 (`raw_uh_g[0..2]`): z_s + r_e - 2^19 U_i, all dotted with `gu_pows`
                let mut gu_slice_acc = zero_c;
                for col in 0..Z_S_RINGS_V2 {
                    let c0 = CircuitExt2::mul(tb, g_a1_scales[0], maps.a0_at_gu[0][col]);
                    let c1 = CircuitExt2::mul(tb, g_a1_scales[1], maps.a0_at_gu[1][col]);
                    let coeff = CircuitExt2::add(tb, c0, c1);
                    let t = CircuitExt2::mul(tb, coeff, zs_slice_sum[col]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                for row in 0..MODULE_RANK_V2 {
                    let t = CircuitExt2::mul(tb, g_a1_scales[row], re_slice_sum[row]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                let step_gamma_w = tb.pub_const(F128::new(QUANT_STEP_GAMMA_V2, 0));
                for row in 0..MODULE_RANK_V2 {
                    let mut u_sum = zero_c;
                    for plane in 0..45 {
                        let wp = tb.pub_const(F128::new(1u64 << plane, 0));
                        let t =
                            CircuitExt2::mul_scalar(tb, eq_slice[SLICE_U_I_START + row * 45 + plane], wp);
                        u_sum = CircuitExt2::add(tb, u_sum, t);
                    }
                    let u_scaled = CircuitExt2::mul_scalar(tb, u_sum, step_gamma_w);
                    let t = CircuitExt2::mul(tb, g_a1_scales[row], u_scaled);
                    gu_slice_acc = CircuitExt2::sub(tb, gu_slice_acc, t);
                }
                // Claims 2 & 3 (`raw_u0_gu[0..2]`)
                for row in 0..MODULE_RANK_V2 {
                    let t = CircuitExt2::mul(tb, g_a1_scales[2 + row], u0_slice_sum[row]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                // Claims 4 & 5 (`raw_z0_gu` and `raw_z0_gp`)
                let mut z0_sum = zero_c;
                for plane in 0..6 {
                    let wp = tb.pub_const(F128::new(RANGE_Z_0.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(tb, eq_slice[SLICE_Z_0_START + plane], wp);
                    z0_sum = CircuitExt2::add(tb, z0_sum, t);
                }
                let t_z0_gu = CircuitExt2::mul(tb, g_a1_scales[4], z0_sum);
                gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t_z0_gu);

                let term_gu = CircuitExt2::mul(tb, gu_slice_acc, lane_dot_gu);
                let t_z0_gp_s = CircuitExt2::mul(tb, g_a1_scales[5], z0_sum);
                let term_gp = CircuitExt2::mul(tb, t_z0_gp_s, lane_dot_gp);
                let mut acc = CircuitExt2::add(tb, term_gu, term_gp);

                // Claim 6 (`lin_g`): eta^1 * slot_valid + eta^{2+r} * (h_U - A_ring*bits(U)) + eta^{30+l} * h_fold_G
                let g6 = g_a1_scales[6];
                {
                    let sv_e = CircuitExt2::mul(tb, eq_slice[SLICE_SLACK_FLAGS], eq_lane[LANE_SLOT_VALID]);
                    let w1 = CircuitExt2::mul(tb, g6, eta_pows[1]);
                    let t_sv = CircuitExt2::mul(tb, w1, sv_e);
                    acc = CircuitExt2::add(tb, acc, t_sv);
                }
                // `h_U[0..28]` + accumulate `A_ring` block weights `c_b[0..256]`
                let mut c_aring = [zero_c; 256];
                for r in 0..H_U_ROWS {
                    let w_r = CircuitExt2::mul(tb, g6, eta_pows[2 + r]);
                    let slice_idx = SLICE_H_U_START + (r / 4);
                    let word_idx = r % 4;
                    let hu_e = CircuitExt2::mul(tb, eq_slice[slice_idx], lane_dot_word_pow2[word_idx]);
                    let t_hu = CircuitExt2::mul(tb, w_r, hu_e);
                    acc = CircuitExt2::add(tb, acc, t_hu);

                    for s in 0..H_U_CHUNKS {
                        let b_idx = ((r * H_U_CHUNKS + s) * RING_DEGREE_V2 / RING_DEGREE_V2)
                            & ((A_RING_BASE_LEN / RING_DEGREE_V2) - 1);
                        let t_c = CircuitExt2::mul(tb, w_r, eq_slice[SLICE_U_I_START + s]);
                        c_aring[b_idx] = CircuitExt2::add(tb, c_aring[b_idx], t_c);
                    }
                }
                // Dot `256` distinct 256-element blocks of `matrices.a_ring_base` against `eq_lane[0..256]`!
                let aring_pub_cols: Vec<Vec<u64>> = (0..256usize)
                    .map(|b| {
                        matrices.a_ring_base[b * RING_DEGREE_V2..(b + 1) * RING_DEGREE_V2]
                            .iter()
                            .map(|c| c.to_canonical_u64())
                            .collect()
                    })
                    .collect();
                let d_aring =
                    dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &eq_lane, &aring_pub_cols);
                let mut aring_total = zero_c;
                for b in 0..256usize {
                    let t = CircuitExt2::mul(tb, c_aring[b], d_aring[b]);
                    aring_total = CircuitExt2::add(tb, aring_total, t);
                }
                acc = CircuitExt2::sub(tb, acc, aring_total);

                // `h_fold_G[0..4]` (`eta^{30+l}`)
                {
                    let mut hf_acc = zero_c;
                    for l in 0..4usize {
                        let w_l = CircuitExt2::mul(tb, g6, eta_pows[30 + l]);
                        let t = CircuitExt2::mul(tb, w_l, lane_dot_word_pow2[l]);
                        hf_acc = CircuitExt2::add(tb, hf_acc, t);
                    }
                    let t_hf = CircuitExt2::mul(tb, eq_slice[SLICE_H_FOLD_START], hf_acc);
                    acc = CircuitExt2::add(tb, acc, t_hf);
                }

                // Claims 7 & 8 (`seed_sum` + `seed_255` on slice 8; note `sum_l eq_lane[l] == 1`)
                {
                    let t255 = CircuitExt2::mul(tb, g_a1_scales[8], eq_lane[255]);
                    let s78 = CircuitExt2::add(tb, g_a1_scales[7], t255);
                    let t_c = CircuitExt2::mul(tb, eq_slice[SLICE_C_START], s78);
                    acc = CircuitExt2::add(tb, acc, t_c);
                }

                // Claims 9, 10, 11 (`flip`, `c255_slack`, `l2_slack` all on `SLICE_SLACK_FLAGS = 509`)
                {
                    let t_flip = CircuitExt2::mul(tb, g_a1_scales[9], eq_lane[LANE_FOLD255_FLIP]);
                    let mut c255_lane = zero_c;
                    for b in 0..9usize {
                        let wp = tb.pub_const(F128::new(RANGE_C255_SLACK.bit_weight(b), 0));
                        let t = CircuitExt2::mul_scalar(tb, eq_lane[LANE_C255_SLACK_START + b], wp);
                        c255_lane = CircuitExt2::add(tb, c255_lane, t);
                    }
                    let t_c255 = CircuitExt2::mul(tb, g_a1_scales[10], c255_lane);

                    let mut l2_lane = zero_c;
                    for b in 0..45usize {
                        let wp = tb.pub_const(F128::new(RANGE_L2_SLACK.bit_weight(b) as u64, 0));
                        let t = CircuitExt2::mul_scalar(tb, eq_lane[b], wp);
                        l2_lane = CircuitExt2::add(tb, l2_lane, t);
                    }
                    let t_l2 = CircuitExt2::mul(tb, g_a1_scales[11], l2_lane);

                    let s910 = CircuitExt2::add(tb, t_flip, t_c255);
                    let s91011 = CircuitExt2::add(tb, s910, t_l2);
                    let t_509 = CircuitExt2::mul(tb, eq_slice[SLICE_SLACK_FLAGS], s91011);
                    acc = CircuitExt2::add(tb, acc, t_509);
                }

                acc
            };

            // 3c. `gz` batch (`z_s` at `r_col_gz`, `gamma_p`)
            let loc_gz = {
                let mut acc = zero_c;
                for col in 0..Z_S_RINGS_V2 {
                    let t = CircuitExt2::mul(tb, eq_col_gz[col], zs_slice_sum[col]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                let t1 = CircuitExt2::mul(tb, acc, lane_dot_gp);
                CircuitExt2::mul(tb, g_gz_scale, t1)
            };

            // 3d. `l2` batch (`z_s` + `r_e` at `r_ring_l2`, `r_lane_l2`)
            let loc_l2 = {
                let mut acc = zero_c;
                for col in 0..Z_S_RINGS_V2 {
                    let t = CircuitExt2::mul(tb, eq_ring_l2[col], zs_slice_sum[col]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                for row in 0..MODULE_RANK_V2 {
                    let t = CircuitExt2::mul(tb, eq_ring_l2[Z_S_RINGS_V2 + row], re_slice_sum[row]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                let t1 = CircuitExt2::mul(tb, acc, lane_dot_l2);
                CircuitExt2::mul(tb, g_l2_scale, t1)
            };

            // 3e. `par` batch (`b0`, `b5`, `seed_c`, `flip`)
            let loc_par = {
                let t0 = CircuitExt2::mul(tb, g_par_scales[0], eq_slice[SLICE_Z_0_START]);
                let t1 = CircuitExt2::mul(tb, g_par_scales[1], eq_slice[SLICE_Z_0_START + 5]);
                let t2 = CircuitExt2::mul(tb, g_par_scales[2], eq_slice[SLICE_C_START]);
                let s01 = CircuitExt2::add(tb, t0, t1);
                let s012 = CircuitExt2::add(tb, s01, t2);
                let main_p = CircuitExt2::mul(tb, s012, lane_dot_par);
                let flip_e = CircuitExt2::mul(tb, eq_slice[SLICE_SLACK_FLAGS], eq_lane[LANE_FOLD255_FLIP]);
                let flip_t = CircuitExt2::mul(tb, g_par_scales[3], flip_e);
                CircuitExt2::add(tb, main_p, flip_t)
            };

            // Combine all rank-1 slot-weighted `G` batches (`a1`, `gz`, `l2`, `par`, `sponge_g`)!
            let eq_sa1 = eval_eq_circuit(tb, &r_slot_a1, r_slot);
            let eq_sgz = eval_eq_circuit(tb, &r_slot_gz, r_slot);
            let eq_sl2 = eval_eq_circuit(tb, &r_slot_l2, r_slot);
            let eq_spar = eval_eq_circuit(tb, &r_slot_par, r_slot);

            let ba1 = CircuitExt2::mul(tb, eq_sa1, loc_a1);
            let bgz = CircuitExt2::mul(tb, eq_sgz, loc_gz);
            let bl2 = CircuitExt2::mul(tb, eq_sl2, loc_l2);
            let bpar = CircuitExt2::mul(tb, eq_spar, loc_par);

            let s_b1 = CircuitExt2::add(tb, ba1, bgz);
            let s_b2 = CircuitExt2::add(tb, bl2, bpar);
            let mut bind_term = CircuitExt2::add(tb, s_b1, s_b2);

            for (gc, &sc) in sponge_out.g_claims.iter().zip(&g_sponge_scales) {
                let (sp, loc_g) = match gc {
                    SpongeGClaim::HFold {
                        slot_pt,
                        word_weights,
                        ..
                    } => {
                        let mut acc = zero_c;
                        for l in 0..4usize {
                            let t = CircuitExt2::mul(tb, word_weights[l], lane_dot_word_pow2[l]);
                            acc = CircuitExt2::add(tb, acc, t);
                        }
                        (slot_pt, CircuitExt2::mul(tb, eq_slice[SLICE_H_FOLD_START], acc))
                    }
                    SpongeGClaim::U1Derived {
                        slot_pt, entries, ..
                    } => {
                        let mut ring_acc = [zero_c; MODULE_RANK_V2];
                        for &(idx, coeff) in entries {
                            let ring = idx / RING_DEGREE_V2;
                            let lane = idx % RING_DEGREE_V2;
                            let t = CircuitExt2::mul(tb, coeff, eq_lane[lane]);
                            ring_acc[ring] = CircuitExt2::add(tb, ring_acc[ring], t);
                        }
                        let t0 = CircuitExt2::mul(tb, ring_acc[0], u0_slice_sum[0]);
                        let t1 = CircuitExt2::mul(tb, ring_acc[1], u0_slice_sum[1]);
                        let sum = CircuitExt2::add(tb, t0, t1);
                        let scaled = CircuitExt2::mul_scalar(tb, sum, inv256_w);
                        (slot_pt, CircuitExt2::sub(tb, zero_c, scaled))
                    }
                };
                let eq_sp = eval_eq_circuit(tb, sp, r_slot);
                let sc_eq = CircuitExt2::mul(tb, sc, eq_sp);
                let term = CircuitExt2::mul(tb, sc_eq, loc_g);
                bind_term = CircuitExt2::add(tb, bind_term, term);
            }

            let fl = CircuitExt2::add(tb, fill_term, lift_term);
            CircuitExt2::add(tb, fl, bind_term)
        },
    );

    tb.profile("v2.4 FastBool + G bindings");

    // =========================================================================
    // 5. `SC_V`: Degree-2 linear-batch sumcheck binding ALL `V` claims!
    // =========================================================================
    let gamma_v_bind = ks.challenge_ext2(tb, 1)[0];
    let mut vp = one_c;
    let mut next_gv = |tb: &mut TraceBuilder<'_>| -> CircuitExt2 {
        let cur = vp;
        vp = CircuitExt2::mul(tb, vp, gamma_v_bind);
        cur
    };
    let v_a1_scales: [CircuitExt2; 7] = std::array::from_fn(|_| next_gv(tb));
    let v_gz_scale = next_gv(tb);
    let v_dig_scale = next_gv(tb);

    // Build all `V` claims in exact order matching `v2_statement.rs:3653-3694`:
    //   0: `a1` (`r_slot_a1`), 1: `gz` (`r_slot_gz`), 2: `digests` (`r_dig_slot`),
    //   3..: `sponge_out.v_claims` -> `ccs_out.v_claims` -> `fold_alg_v_claims`!
    let mut all_v_claims: Vec<(CircuitExt2, SparseVClaim)> = Vec::with_capacity(
        3 + sponge_out.v_claims.len() + ccs_out.v_claims.len() + fold_alg_v_claims.len(),
    );

    // 5.0: `a1` V claim (already scaled by `v_a1_scales[0..7]` -> outer scale = 1)
    {
        let mut entries = Vec::with_capacity(2_600);
        for row in 0..MODULE_RANK_V2 {
            let base = V_OFF_Q_USEHINT + row * RING_DEGREE_V2;
            for k in 0..RING_DEGREE_V2 {
                entries.push((base + k, CircuitExt2::mul(tb, v_a1_scales[row], maps.gu_pows[k])));
            }
        }
        for row in 0..MODULE_RANK_V2 {
            let base = V_OFF_U_DERIVED + row * RING_DEGREE_V2;
            for k in 0..RING_DEGREE_V2 {
                entries.push((
                    base + k,
                    CircuitExt2::mul(tb, v_a1_scales[2 + row], maps.gu_pows[k]),
                ));
            }
        }
        let s4_mod = CircuitExt2::mul(tb, v_a1_scales[4], maps.gp_mod);
        for k in 0..RING_DEGREE_V2 {
            let wy = CircuitExt2::mul(tb, v_a1_scales[4], maps.gp_pows[k]);
            let wq = CircuitExt2::mul(tb, s4_mod, maps.gp_pows[k]);
            let ws = CircuitExt2::mul(tb, v_a1_scales[5], maps.gp_pows[k]);
            push_v_ext2_entry(tb, &mut entries, V_OFF_P_Y + 2 * k, wy);
            push_v_ext2_entry(tb, &mut entries, V_OFF_Q_TRANSPORT + 2 * k, wq);
            push_v_ext2_entry(tb, &mut entries, V_OFF_P_S + 2 * k, ws);
        }
        // `lin_v`: `(P_s[0] - v_final) - sum_{l=0}^3 eta^{30+l} * h_fold_V[l]`
        let gv6 = v_a1_scales[6];
        let neg_gv6 = CircuitExt2::sub(tb, zero_c, gv6);
        push_v_ext2_entry(tb, &mut entries, V_OFF_P_S, gv6);
        push_v_ext2_entry(tb, &mut entries, V_OFF_V_FINAL, neg_gv6);
        for l in 0..4usize {
            let w_l = CircuitExt2::mul(tb, neg_gv6, eta_pows[30 + l]);
            entries.push((V_OFF_H_FOLD + l, w_l));
        }
        let mut t_a1 = zero_c;
        for k in 0..7usize {
            let t = CircuitExt2::mul(tb, v_a1_scales[k], a1_term[12 + k]);
            t_a1 = CircuitExt2::add(tb, t_a1, t);
        }
        all_v_claims.push((
            one_c,
            SparseVClaim {
                slot_pt: r_slot_a1.clone(),
                entries,
                target: t_a1,
            },
        ));
    }

    // 5.1: `gz` V claim (`V_OFF_EQ2_RING + 2 * col`)
    {
        let mut entries = Vec::with_capacity(Z_S_RINGS_V2 * 2);
        for col in 0..Z_S_RINGS_V2 {
            push_v_ext2_entry(tb, &mut entries, V_OFF_EQ2_RING + 2 * col, eq_col_gz[col]);
        }
        all_v_claims.push((
            v_gz_scale,
            SparseVClaim {
                slot_pt: r_slot_gz,
                entries,
                target: gz_g_claim,
            },
        ));
    }

    // 5.2: `digests` V claim (`V_OFF_DIGESTS + k`)
    {
        let entries: Vec<(usize, CircuitExt2)> =
            (0..70usize).map(|k| (V_OFF_DIGESTS + k, eq_dig_idx[k])).collect();
        all_v_claims.push((
            v_dig_scale,
            SparseVClaim {
                slot_pt: r_dig_slot,
                entries,
                target: v_dig_claim,
            },
        ));
    }

    // 5.3+: `sponge_out.v_claims`, `ccs_out.v_claims`, `fold_alg_v_claims`
    for claim in sponge_out
        .v_claims
        .into_iter()
        .chain(ccs_out.v_claims.into_iter())
        .chain(fold_alg_v_claims.into_iter())
    {
        let sc = next_gv(tb);
        all_v_claims.push((sc, claim));
    }

    let mut target_v = zero_c;
    for (sc, cl) in &all_v_claims {
        let t = CircuitExt2::mul(tb, *sc, cl.target);
        target_v = CircuitExt2::add(tb, target_v, t);
    }

    let mut running_v = target_v;
    let mut v_point_lsb = Vec::with_capacity(nv_v);
    for _round in 0..nv_v {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        let e1 = CircuitExt2::sub(tb, running_v, msg[0]);
        let ch = ks.challenge_ext2(tb, 1)[0];
        running_v = eval_deg2_from_grid_circuit(tb, &[msg[0], e1, msg[1]], ch);
        v_point_lsb.push(ch);
    }
    let v_eval = ks.receive_ext2_group(tb, proof_bytes, 1)[0];

    // Tensor-factored `w_v(v_point_lsb)` via `eq_v_lo[0..256] ⊗ eq_v_hi[0..64]` with lazy cell cache!
    let (v_local_pt, v_slot_pt) = v_point_lsb.split_at(V_LOCAL_VARS);
    let eq_v_lo = build_eq_table_circuit(tb, &v_local_pt[0..8]);
    let eq_v_hi = build_eq_table_circuit(tb, &v_local_pt[8..V_LOCAL_VARS]);
    let mut eq_v_cache: Vec<Option<CircuitExt2>> = vec![None; V_CELLS_PER_SLOT];

    let mut w_v_at_pt = zero_c;
    for (sc, cl) in &all_v_claims {
        let mut dot = zero_c;
        for &(cell, w) in &cl.entries {
            let eq_c = match eq_v_cache[cell] {
                Some(v) => v,
                None => {
                    let v = CircuitExt2::mul(tb, eq_v_hi[cell >> 8], eq_v_lo[cell & 255]);
                    eq_v_cache[cell] = Some(v);
                    v
                }
            };
            let t = CircuitExt2::mul(tb, w, eq_c);
            dot = CircuitExt2::add(tb, dot, t);
        }
        let eq_s = eval_eq_circuit(tb, &cl.slot_pt, v_slot_pt);
        let sc_eq_s = CircuitExt2::mul(tb, *sc, eq_s);
        let term = CircuitExt2::mul(tb, sc_eq_s, dot);
        w_v_at_pt = CircuitExt2::add(tb, w_v_at_pt, term);
    }
    let lhs_v = CircuitExt2::mul(tb, w_v_at_pt, v_eval);
    CircuitExt2::assert_eq(tb, lhs_v, running_v);

    let v_public_binding = VPublicBinding {
        r_b1: r_b1_pub,
        w_b1_pub,
        v_pub_b1: v_pub_b1_val,
        r_bot: r_bot_pub,
        w_bot_pub,
        v_pub_bot: v_pub_bot_val,
    };
    let p0_pub_bindings = StageBPublicBindingsV2 {
        sponge_pub_bindings: sponge_out.pub_bindings,
        ccs_fee_binding: ccs_out.fee_binding,
    };

    StageAV2CircuitOutput {
        g_point_lsb: fast_bool.g_point_lsb.clone(),
        g_negated_eval: fast_bool.g_negated,
        v_point_lsb,
        v_eval,
        fast_bool,
        v_public_binding,
        p0_pub_bindings,
    }
}

/// Output emitted by [`verify_stage_a_v3_statement_circuit`] for downstream 2-group `(G, V)` Akita opening.
#[allow(dead_code)]
pub(crate) type StageAV3CircuitOutput = StageAV2CircuitOutput;

struct A1LinearMapsV3Circuit {
    gu_pows: [CircuitExt2; RING_DEGREE_V2],
    gp_pows: [CircuitExt2; RING_DEGREE_V2],
    gp_sum: CircuitExt2,
    gu_mod: CircuitExt2,
    gp_mod: CircuitExt2,
    a0_at_gu: [[CircuitExt2; Z_S_RINGS_V3]; MODULE_RANK_V2],
    const_uh_lin: [CircuitExt2; MODULE_RANK_V2],
    const_u0_at_gu: CircuitExt2,
    const_z0_at_gu: CircuitExt2,
    const_z0_at_gp: CircuitExt2,
    const_lin_defect: CircuitExt2,
}

impl A1LinearMapsV3Circuit {
    fn new(
        tb: &mut TraceBuilder<'_>,
        wcrt: &WeightCrtTable,
        matrices: &V3PublicMatrices,
        gamma_u: CircuitExt2,
        gamma_p: CircuitExt2,
        eta_lin: CircuitExt2,
    ) -> Self {
        let one_c = CircuitExt2::one(tb);
        let zero_c = CircuitExt2::zero(tb);
        let mut gu_pows = [zero_c; RING_DEGREE_V2];
        let mut gp_pows = [zero_c; RING_DEGREE_V2];
        let mut gu_p = one_c;
        let mut gp_p = one_c;
        let mut gu_sum = zero_c;
        let mut gp_sum = zero_c;
        for k in 0..RING_DEGREE_V2 {
            gu_pows[k] = gu_p;
            gp_pows[k] = gp_p;
            gu_sum = CircuitExt2::add(tb, gu_sum, gu_p);
            gp_sum = CircuitExt2::add(tb, gp_sum, gp_p);
            gu_p = CircuitExt2::mul(tb, gu_p, gamma_u);
            gp_p = CircuitExt2::mul(tb, gp_p, gamma_p);
        }
        let gu_mod = CircuitExt2::add(tb, gu_p, one_c);
        let gp_mod = CircuitExt2::add(tb, gp_p, one_c);

        let mut pub_cols: Vec<Vec<u64>> = Vec::with_capacity(MODULE_RANK_V2 * (1 + Z_S_RINGS_V3));
        for row in 0..MODULE_RANK_V2 {
            let slice = &matrices.delta[row * RING_DEGREE_V2..(row + 1) * RING_DEGREE_V2];
            pub_cols.push(slice.iter().map(|c| c.to_canonical_u64()).collect());
        }
        for row in 0..MODULE_RANK_V2 {
            for col in 0..Z_S_RINGS_V3 {
                let poly = &matrices.a_0[row * Z_S_RINGS_V3 + col];
                pub_cols.push(poly.iter().map(|c| c.to_canonical_u64()).collect());
            }
        }
        let dots = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &gu_pows, &pub_cols);
        let delta_at_gu: [CircuitExt2; MODULE_RANK_V2] = [dots[0], dots[1]];
        let mut a0_at_gu = [[zero_c; Z_S_RINGS_V3]; MODULE_RANK_V2];
        for row in 0..MODULE_RANK_V2 {
            for col in 0..Z_S_RINGS_V3 {
                a0_at_gu[row][col] = dots[MODULE_RANK_V2 + row * Z_S_RINGS_V3 + col];
            }
        }

        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off_re_plus_half = CircuitExt2::from_const(
            tb,
            Fp64Ext2::from_base((RANGE_R_E.neg_bound as u64) + QUANT_HALF_STEP_V2),
        );
        let mut const_uh_lin = [zero_c; MODULE_RANK_V2];
        for row in 0..MODULE_RANK_V2 {
            let mut sum_a0 = zero_c;
            for col in 0..Z_S_RINGS_V3 {
                sum_a0 = CircuitExt2::add(tb, sum_a0, a0_at_gu[row][col]);
            }
            let t0 = CircuitExt2::mul_scalar(tb, sum_a0, off_zs);
            let t1 = CircuitExt2::add(tb, t0, off_re_plus_half);
            let t2 = CircuitExt2::mul(tb, t1, gu_sum);
            const_uh_lin[row] = CircuitExt2::sub(tb, delta_at_gu[row], t2);
        }

        let off_u0 = tb.pub_const(F128::new(RANGE_U0_I.neg_bound as u64, 0));
        let off_z0 = tb.pub_const(F128::new(RANGE_Z_0.neg_bound as u64, 0));
        let const_u0_at_gu = CircuitExt2::mul_scalar(tb, gu_sum, off_u0);
        let const_z0_at_gu = CircuitExt2::mul_scalar(tb, gu_sum, off_z0);
        let const_z0_at_gp = CircuitExt2::mul_scalar(tb, gp_sum, off_z0);
        let const_lin_defect = CircuitExt2::sub(tb, zero_c, eta_lin);

        Self {
            gu_pows,
            gp_pows,
            gp_sum,
            gu_mod,
            gp_mod,
            a0_at_gu,
            const_uh_lin,
            const_u0_at_gu,
            const_z0_at_gu,
            const_z0_at_gp,
            const_lin_defect,
        }
    }
}

/// Absorbs `session_v3 = b"FLUXE-PQ-STAGEA-V3" (18 B) || N (8 B LE) || d_pub (32 B)` (`58 B`,
/// word-padded to `64 B` = `8` `u64` words) into `ks` using public-input wires `d_pub_w`.
fn absorb_session_v3_public_bytes(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    n: usize,
    d_pub_w: [WireId; 2],
) {
    let n_bytes = (n as u64).to_le_bytes();
    let mut prefix24 = [0u8; 24];
    prefix24[0..18].copy_from_slice(b"FLUXE-PQ-STAGEA-V3");
    prefix24[18..24].copy_from_slice(&n_bytes[0..6]);
    ks.absorb_public_bytes(tb, &prefix24);

    let (d0, d1) = unpack_pair64(tb, d_pub_w[0]);
    let (d2, d3) = unpack_pair64(tb, d_pub_w[1]);
    let d_limbs = [d0, d1, d2, d3];
    let mask_hi16 = tb.pub_const(F128::new(!0xFFFFu64, 0));
    let mask_lo48 = tb.pub_const(F128::new(!((1u64 << 48) - 1), 0));
    let pow48 = tb.pub_const(F128::new(1u64 << 48, 0));
    let pow16 = tb.pub_const(F128::new(1u64 << 16, 0));
    let zero_w = tb.pub_const(F128::ZERO);

    let mut lo48s = [zero_w; 4];
    let mut hi16s = [zero_w; 4];
    for (i, &dw) in d_limbs.iter().enumerate() {
        let dv = tb.wires[dw.0 as usize].val.lo;
        let lo48_w = tb.new_wire(F128::new(dv & ((1u64 << 48) - 1), 0));
        let hi16_w = tb.new_wire(F128::new(dv >> 48, 0));
        tb.emit_word_check(lo48_w, mask_lo48, 1);
        tb.emit_word_check(hi16_w, mask_hi16, 1);
        let hi_sh = tb.emit_mul(hi16_w, pow48);
        let recon = tb.emit_xor(lo48_w, hi_sh);
        tb.assert_eq_wires(recon, dw);
        lo48s[i] = lo48_w;
        hi16s[i] = hi16_w;
    }
    let n67 = u64::from(u16::from_le_bytes([n_bytes[6], n_bytes[7]]));
    let n67_w = tb.pub_const(F128::new(n67, 0));
    let w3 = {
        let sh = tb.emit_mul(lo48s[0], pow16);
        tb.emit_xor(n67_w, sh)
    };
    let w4 = {
        let sh = tb.emit_mul(lo48s[1], pow16);
        tb.emit_xor(hi16s[0], sh)
    };
    let w5 = {
        let sh = tb.emit_mul(lo48s[2], pow16);
        tb.emit_xor(hi16s[1], sh)
    };
    let w6 = {
        let sh = tb.emit_mul(lo48s[3], pow16);
        tb.emit_xor(hi16s[2], sh)
    };
    let w7 = hi16s[3];
    ks.absorb_u64_wires(tb, &[w3, w4, w5, w6, w7]);
}

/// Complete Stage-B in-circuit verifier for Stage-A v3 (`verify_stage_a_v3_statement`, `t=24`, `K2=4`, `m_s=32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_stage_a_v3_statement_circuit(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    ks: &mut KeccakSpongeCircuit,
    pp: &ClientPublicParamsV3,
    matrices: &V3PublicMatrices,
    n_slots: usize,
    d_pub_w: [WireId; 2],
    matrix_seed_w: &[WireId; 4],
    commit_g_words: &[WireId],
    commit_g_len: usize,
    commit_v_words: &[WireId],
    commit_v_len: usize,
    proof_bytes: &[u8],
    stmt_proof: &StageAV3StatementProof,
    pubs: &[PublicInputs],
) -> StageAV3CircuitOutput {
    let (nv_g, nv_v) = batch_nv_gv_v3(n_slots).expect("supported V3 batch size");
    let log_n = n_slots.ilog2() as usize;
    assert_eq!(pubs.len(), n_slots);
    let pubs_opt = (tb.mode != BuildMode::VerifierShape).then_some(pubs);

    // 0. Bind session_v3, matrix_seed, commit_g, commit_v
    absorb_session_v3_public_bytes(tb, ks, n_slots, d_pub_w);
    ks.absorb_u64_wires(tb, matrix_seed_w);
    ks.absorb_padded_u64_wires(tb, commit_g_words, commit_g_len);
    ks.absorb_padded_u64_wires(tb, commit_v_words, commit_v_len);

    // 1. A2: 12-layer `fluxe-keccak-gkr` (`ChainParams::FLUXE_V2`) + S_H BinaryBatch + 3-Chunk Lift
    let gkr_f128: Vec<F128> = stmt_proof.gkr_messages.iter().map(|&x| gf128_to_f128(x)).collect();
    let chain_claims = {
        let mut ch = AkitaSpongeGf128Circuit::new(ks, &gkr_f128);
        let instance = ch.sample_gf128_vec(tb, log_n);
        let claims =
            verify_keccak_gkr_chain_circuit(tb, &mut ch, GkrChainParams::FLUXE_V2, log_n, &instance);
        assert_eq!(ch.cursor, gkr_f128.len(), "unread Keccak-GKR messages");
        claims
    };

    let zero_f = tb.pub_const(F128::ZERO);

    let eval_pub_slice_native =
        |tb: &TraceBuilder<'_>, pt_wires: &[WireId], w_wires: &[WireId], byte_off: usize, lanes: usize| -> F128 {
            if tb.mode == BuildMode::VerifierShape {
                return F128::ZERO;
            }
            let pt: Vec<F128> = pt_wires.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
            let ws: Vec<F128> = w_wires.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
            let mut eq = vec![F128::ZERO; 1usize << pt.len()];
            eq[0] = F128::ONE;
            for (v, &c) in pt.iter().enumerate() {
                let (lo, hi) = eq.split_at_mut(1usize << v);
                for (l, h) in lo.iter_mut().zip(hi) {
                    *h = *l * c;
                    *l = *l + *h;
                }
            }
            use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
            pubs.par_iter()
                .enumerate()
                .map(|(rec, pub_i)| {
                    let pb = pub_i.to_bytes();
                    let er = eq[rec];
                    let mut loc = F128::ZERO;
                    for l in 0..lanes {
                        let mut word = u64::from_le_bytes(
                            pb[byte_off + l * 8..byte_off + (l + 1) * 8]
                                .try_into()
                                .unwrap(),
                        );
                        while word != 0 {
                            let b = word.trailing_zeros() as usize;
                            loc = loc + ws[l * 64 + b];
                            word &= word - 1;
                        }
                    }
                    er * loc
                })
                .reduce(|| F128::ZERO, |a, b| a + b)
        };

    let mut r_b1_pub = Vec::new();
    let mut w_b1_pub = Vec::new();
    let mut v_pub_b1_val = F128::ZERO;
    let mut r_bot_pub = Vec::new();
    let mut w_bot_pub = Vec::new();
    let mut v_pub_bot_val = F128::ZERO;

    let mut claim_targets = Vec::with_capacity(2 + chain_claims.boundaries.len());
    claim_targets.push(chain_claims.tops.value);

    for sc in chain_claims
        .boundaries
        .iter()
        .chain(std::iter::once(&chain_claims.bottoms))
    {
        let mut pub_contrib = zero_f;
        for &(table, scale) in &sc.parts {
            match table {
                GkrTable::Block(0) => {
                    let dom_lanes = [
                        u64::from_le_bytes(*b"FLUXE-PQ"),
                        u64::from_le_bytes(*b"-FS-V3\0\0"),
                    ];
                    let mut dom_w = zero_f;
                    for l in 0..2usize {
                        let mut word = dom_lanes[l];
                        while word != 0 {
                            let b = word.trailing_zeros() as usize;
                            dom_w = tb.emit_f128_add(dom_w, sc.weights[l * 64 + b]);
                            word &= word - 1;
                        }
                    }
                    pub_contrib = tb.emit_f128_fma(scale, dom_w, pub_contrib);

                    let scaled_ws: Vec<WireId> = sc.weights[2 * 64..17 * 64]
                        .iter()
                        .map(|&ww| tb.emit_f128_mul(scale, ww))
                        .collect();
                    let v_pub_val =
                        eval_pub_slice_native(tb, &sc.record, &scaled_ws, 0, 15);
                    r_bot_pub = sc.record.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
                    w_bot_pub = scaled_ws
                        .iter()
                        .map(|&w| tb.wires[w.0 as usize].val)
                        .collect();
                    v_pub_bot_val = v_pub_val;
                    for &rw in &sc.record {
                        let p = tb.pub_input(tb.wires[rw.0 as usize].val);
                        tb.assert_eq_wires(rw, p);
                    }
                    for &sw in &scaled_ws {
                        let p = tb.pub_input(tb.wires[sw.0 as usize].val);
                        tb.assert_eq_wires(sw, p);
                    }
                    let vp_w = tb.pub_input(v_pub_val);
                    pub_contrib = tb.emit_f128_add(pub_contrib, vp_w);
                }
                GkrTable::Block(1) => {
                    let scaled_ws: Vec<WireId> = sc.weights[0..6 * 64]
                        .iter()
                        .map(|&ww| tb.emit_f128_mul(scale, ww))
                        .collect();
                    let v_pub_val =
                        eval_pub_slice_native(tb, &sc.record, &scaled_ws, 120, 6);
                    r_b1_pub = sc.record.iter().map(|&w| tb.wires[w.0 as usize].val).collect();
                    w_b1_pub = scaled_ws
                        .iter()
                        .map(|&w| tb.wires[w.0 as usize].val)
                        .collect();
                    v_pub_b1_val = v_pub_val;
                    for &rw in &sc.record {
                        let p = tb.pub_input(tb.wires[rw.0 as usize].val);
                        tb.assert_eq_wires(rw, p);
                    }
                    for &sw in &scaled_ws {
                        let p = tb.pub_input(tb.wires[sw.0 as usize].val);
                        tb.assert_eq_wires(sw, p);
                    }
                    let vp_w = tb.pub_input(v_pub_val);
                    pub_contrib = tb.emit_f128_add(pub_contrib, vp_w);
                }
                GkrTable::Block(3) => {
                    let mut pad_w = zero_f;
                    for b in 0..5usize {
                        pad_w = tb.emit_f128_add(pad_w, sc.weights[4 * 64 + b]);
                    }
                    pad_w = tb.emit_f128_add(pad_w, sc.weights[16 * 64 + 63]);
                    pub_contrib = tb.emit_f128_fma(scale, pad_w, pub_contrib);
                }
                _ => {}
            }
        }
        let target = tb.emit_f128_add(sc.value, pub_contrib);
        claim_targets.push(target);
    }

    let sh_total_vars = SH_LOCAL_VARS + log_n;
    assert_eq!(stmt_proof.binary_batch_rounds.len(), sh_total_vars);

    let (r_h_lsb, v_h) = {
        let mut ch = AkitaSpongeGf128Circuit::new(ks, &[]);
        let alphas = ch.sample_gf128_vec(tb, claim_targets.len());
        let mut running = zero_f;
        for (&t, &a) in claim_targets.iter().zip(&alphas) {
            running = tb.emit_f128_fma(a, t, running);
        }
        let mut pt = Vec::with_capacity(sh_total_vars);
        for &[c0_g, c2_g] in &stmt_proof.binary_batch_rounds {
            let c0 = tb.new_wire(gf128_to_f128(c0_g));
            ch.observe_wire(tb, c0);
            let c2 = tb.new_wire(gf128_to_f128(c2_g));
            ch.observe_wire(tb, c2);
            let r = ch.sample_gf128(tb);
            let c1 = tb.emit_f128_add(running, c2);
            let inner = tb.emit_f128_fma(r, c2, c1);
            running = tb.emit_f128_fma(r, inner, c0);
            pt.push(r);
        }
        let vh_w = tb.new_wire(gf128_to_f128(stmt_proof.v_h));
        ch.observe_wire(tb, vh_w);

        let (r_local, r_rec) = pt.split_at(SH_LOCAL_VARS);
        let eq_bit = eq_table_f128_circuit(tb, &r_local[..6]);
        let eq_word = eq_table_f128_circuit(tb, &r_local[6..]);

        let mut total_w = zero_f;
        {
            let eq_rec = eq_eval_f128_circuit(tb, &chain_claims.tops.instance, r_rec);
            let eq_piece = eq_table_f128_circuit(tb, &chain_claims.tops.piece);
            let eq_lane = eq_table_f128_circuit(tb, &chain_claims.tops.lane);
            let mut word_dot = zero_f;
            for b in 0..64usize {
                let xb = tb.pub_const(F128::new(1u64 << b, 0));
                word_dot = tb.emit_f128_fma(eq_bit[b], xb, word_dot);
            }
            let mut top_sum = zero_f;
            for c in 0..7usize {
                let mut lane_acc = zero_f;
                for l in 0..KECCAK_LANES {
                    let w_idx = V3_SLICE_KECCAK_CUTS_START * 4 + c * KECCAK_LANES + l;
                    lane_acc = tb.emit_f128_fma(eq_lane[l], eq_word[w_idx], lane_acc);
                }
                top_sum = tb.emit_f128_fma(eq_piece[c], lane_acc, top_sum);
            }
            {
                let mut lane_acc = zero_f;
                for l in 0..4usize {
                    let w_idx = V3_SLICE_C_START * 4 + l;
                    lane_acc = tb.emit_f128_fma(eq_lane[l], eq_word[w_idx], lane_acc);
                }
                top_sum = tb.emit_f128_fma(eq_piece[7], lane_acc, top_sum);
            }
            let local_dot = tb.emit_f128_mul(word_dot, top_sum);
            let alpha_rec = tb.emit_f128_mul(alphas[0], eq_rec);
            total_w = tb.emit_f128_fma(alpha_rec, local_dot, total_w);
        }

        for (idx, sc) in chain_claims
            .boundaries
            .iter()
            .chain(std::iter::once(&chain_claims.bottoms))
            .enumerate()
        {
            let eq_rec = eq_eval_f128_circuit(tb, &sc.record, r_rec);
            let max_lanes = sc
                .parts
                .iter()
                .map(|&(t, _)| match t {
                    GkrTable::Block(0) => 0,
                    GkrTable::Block(1) | GkrTable::Block(2) => KECCAK_RATE_LANES,
                    GkrTable::Block(3) => 4,
                    GkrTable::Cut(_) => KECCAK_LANES,
                    _ => 0,
                })
                .max()
                .unwrap_or(0);
            let mut lane_dots = Vec::with_capacity(max_lanes);
            for l in 0..max_lanes {
                let mut acc = zero_f;
                for b in 0..64usize {
                    acc = tb.emit_f128_fma(sc.weights[l * 64 + b], eq_bit[b], acc);
                }
                lane_dots.push(acc);
            }
            let mut local_dot = zero_f;
            for &(table, scale) in &sc.parts {
                let mut part_acc = zero_f;
                match table {
                    GkrTable::Block(0) => {}
                    GkrTable::Block(1) => {
                        for l in 6..KECCAK_RATE_LANES {
                            let w_idx = V3_SLICE_H_U_START * 4 + (l - 6);
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    GkrTable::Block(2) => {
                        for l in 0..KECCAK_RATE_LANES {
                            let w_idx = V3_SLICE_H_U_START * 4 + 11 + l;
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    GkrTable::Block(3) => {
                        let mut b3 = zero_f;
                        for l in 0..4usize {
                            let w_idx = V3_SLICE_H_FOLD_START * 4 + l;
                            b3 = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], b3);
                        }
                        part_acc = tb.emit_f128_add(part_acc, b3);
                    }
                    GkrTable::Cut(c) => {
                        for l in 0..KECCAK_LANES {
                            let w_idx = V3_SLICE_KECCAK_CUTS_START * 4 + c * KECCAK_LANES + l;
                            part_acc = tb.emit_f128_fma(lane_dots[l], eq_word[w_idx], part_acc);
                        }
                    }
                    _ => unreachable!("ChainParams::FLUXE_V2 has sampler_blocks == 0"),
                }
                local_dot = tb.emit_f128_fma(scale, part_acc, local_dot);
            }
            let alpha_rec = tb.emit_f128_mul(alphas[1 + idx], eq_rec);
            total_w = tb.emit_f128_fma(alpha_rec, local_dot, total_w);
        }

        let lhs = tb.emit_f128_mul(total_w, vh_w);
        tb.assert_eq_wires(lhs, running);
        (pt, vh_w)
    };

    let lift_shape = LiftShape::for_fluxe_v2_batch(n_slots).expect("lift shape");
    ks.absorb_public_bytes(tb, &lift_shape.encode_bytes());
    let coeff_pairs = ks.receive_ext2_group(tb, proof_bytes, COEFF_EXT2_LEN);
    let c_prime_wires: [WireId; LIFT_COEFFICIENTS] = std::array::from_fn(|j| {
        if j % 2 == 0 {
            coeff_pairs[j / 2].c0
        } else {
            coeff_pairs[j / 2].c1
        }
    });
    check_lift_coefficients_and_parity_circuit(tb, &c_prime_wires, v_h);
    let lift_xi = ks.challenge_ext2(tb, 1)[0];
    let lift_target_ext2 = eval_lift_poly_circuit(tb, &c_prime_wires, lift_xi);
    tb.profile("v3.1 A2 Keccak-GKR + S_H + Lift");

    // 2. A1.1: 8-wave Poseidon2-V3-GKR (`t = 24, rate = 20`)
    let sponge_sched = FoldSpongeScheduleV3::build(&pp.circuit.seed_32b, &pp.fold.seed_32b);
    let sponge_out =
        verify_fold_sponge_v3_gkr_circuit(tb, ks, proof_bytes, &sponge_sched, pubs_opt, log_n);
    tb.profile("v3.2a FoldSponge-V3 GKR");

    // 2b. A1.2: SpendCcs + q2_eval + ProdTree (V3)
    let ccs_out = verify_ccs_and_q2_evals_v3_circuit(
        tb,
        ks,
        wcrt,
        proof_bytes,
        &pp.circuit,
        &pp.fold,
        pubs_opt,
        log_n,
    );
    tb.profile("v3.2b SpendCcs + q2_eval");

    // 2c. A1.5: Native `digests` MLE Check
    let r_dig_slot = ks.challenge_ext2(tb, log_n);
    let r_dig_idx = ks.challenge_ext2(tb, 7);
    let eq_dig_idx = build_eq_table_circuit(tb, &r_dig_idx);
    let v_dig_claim = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
    for &x in &r_dig_slot {
        let _ = bind_ext2_as_public(tb, x);
    }
    for &x in &r_dig_idx {
        let _ = bind_ext2_as_public(tb, x);
    }
    let _ = bind_ext2_as_public(tb, v_dig_claim);

    // 3. A1.3: `SC_A1`
    let zero_c = CircuitExt2::zero(tb);
    let one_c = CircuitExt2::one(tb);
    let two_c = CircuitExt2::from_const(tb, Fp64Ext2::from_base(2));

    let tau_a1 = ks.challenge_ext2(tb, log_n);
    let gamma_u = ks.challenge_ext2(tb, 1)[0];
    let gamma_p = ks.challenge_ext2(tb, 1)[0];
    let rho_a1 = ks.challenge_ext2(tb, 1)[0];
    let eta_lin = ks.challenge_ext2(tb, 1)[0];

    let maps = A1LinearMapsV3Circuit::new(tb, wcrt, matrices, gamma_u, gamma_p, eta_lin);

    let mut running_a1 = zero_c;
    let mut r_slot_a1 = Vec::with_capacity(log_n);
    for _round in 0..log_n {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
        let e1 = CircuitExt2::sub(tb, running_a1, msg[0]);
        let ch = ks.challenge_ext2(tb, 1)[0];
        running_a1 = eval_deg3_from_grid_circuit(tb, &[msg[0], e1, msg[1], msg[2]], ch);
        r_slot_a1.push(ch);
    }

    let a1_term = ks.receive_ext2_group(tb, proof_bytes, 22);
    let rho2 = CircuitExt2::mul(tb, rho_a1, rho_a1);
    let rho3 = CircuitExt2::mul(tb, rho2, rho_a1);
    let rho4 = CircuitExt2::mul(tb, rho3, rho_a1);
    let rho5 = CircuitExt2::mul(tb, rho4, rho_a1);
    let ext_256 = CircuitExt2::from_const(tb, Fp64Ext2::from_base(256));
    let ext_b2_sq = CircuitExt2::from_const(tb, Fp64Ext2::from_base(B2_SQ_V3));

    let z0_gu = CircuitExt2::sub(tb, a1_term[4], maps.const_z0_at_gu);
    let z0_gp = CircuitExt2::sub(tb, a1_term[5], maps.const_z0_at_gp);
    let uh0 = {
        let s0 = CircuitExt2::add(tb, a1_term[0], maps.const_uh_lin[0]);
        let q0 = CircuitExt2::mul(tb, maps.gu_mod, a1_term[12]);
        let lhs0 = CircuitExt2::sub(tb, s0, q0);
        let u0 = CircuitExt2::sub(tb, a1_term[2], maps.const_u0_at_gu);
        let u_diff = CircuitExt2::sub(tb, a1_term[14], u0);
        let rhs0 = CircuitExt2::mul(tb, u_diff, z0_gu);
        CircuitExt2::sub(tb, lhs0, rhs0)
    };
    let uh1 = {
        let s1 = CircuitExt2::add(tb, a1_term[1], maps.const_uh_lin[1]);
        let q1 = CircuitExt2::mul(tb, maps.gu_mod, a1_term[13]);
        let lhs1 = CircuitExt2::sub(tb, s1, q1);
        let u1 = CircuitExt2::sub(tb, a1_term[3], maps.const_u0_at_gu);
        let u_diff = CircuitExt2::sub(tb, a1_term[15], u1);
        let rhs1 = CircuitExt2::mul(tb, u_diff, z0_gu);
        CircuitExt2::sub(tb, lhs1, rhs1)
    };
    let pz = {
        let h_gz = CircuitExt2::mul(tb, a1_term[19], a1_term[21]);
        let d = CircuitExt2::sub(tb, h_gz, a1_term[16]);
        let p = CircuitExt2::mul(tb, a1_term[17], z0_gp);
        CircuitExt2::sub(tb, d, p)
    };
    let lin = {
        let s = CircuitExt2::add(tb, a1_term[6], a1_term[18]);
        CircuitExt2::add(tb, s, maps.const_lin_defect)
    };
    let l2 = {
        let s = CircuitExt2::add(tb, a1_term[20], a1_term[11]);
        CircuitExt2::sub(tb, s, ext_b2_sq)
    };
    let fold255_eq = {
        let f256 = CircuitExt2::mul(tb, ext_256, a1_term[9]);
        let s_f256 = CircuitExt2::add(tb, a1_term[7], f256);
        let p79 = CircuitExt2::mul(tb, a1_term[9], a1_term[7]);
        let two_p79 = CircuitExt2::mul(tb, two_c, p79);
        let c_sum = CircuitExt2::sub(tb, s_f256, two_p79);

        let s_89 = CircuitExt2::add(tb, a1_term[8], a1_term[9]);
        let p89 = CircuitExt2::mul(tb, a1_term[9], a1_term[8]);
        let two_p89 = CircuitExt2::mul(tb, two_c, p89);
        let c_255 = CircuitExt2::sub(tb, s_89, two_p89);

        let two_csum = CircuitExt2::mul(tb, two_c, c_sum);
        let s1 = CircuitExt2::add(tb, two_csum, c_255);
        let s2 = CircuitExt2::add(tb, s1, a1_term[10]);
        CircuitExt2::sub(tb, s2, ext_256)
    };
    let f_tot = {
        let r1 = CircuitExt2::mul(tb, rho_a1, uh1);
        let r2 = CircuitExt2::mul(tb, rho2, pz);
        let r3 = CircuitExt2::mul(tb, rho3, lin);
        let r4 = CircuitExt2::mul(tb, rho4, l2);
        let r5 = CircuitExt2::mul(tb, rho5, fold255_eq);
        let s01 = CircuitExt2::add(tb, uh0, r1);
        let s23 = CircuitExt2::add(tb, r2, r3);
        let s45 = CircuitExt2::add(tb, r4, r5);
        let s0123 = CircuitExt2::add(tb, s01, s23);
        CircuitExt2::add(tb, s0123, s45)
    };
    let eq_tau_a1 = eval_eq_circuit(tb, &tau_a1, &r_slot_a1);
    let lhs_a1 = CircuitExt2::mul(tb, eq_tau_a1, f_tot);
    CircuitExt2::assert_eq(tb, lhs_a1, running_a1);

    // 3a. `fold_algebra` V3
    let fold_alg_v_claims = verify_fold_algebra_v3_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &r_slot_a1,
        gamma_p,
        a1_term[19],
    );

    // 3b. `SC_GZ` V3 (`5` deg-2 `col` rounds + `log_n` deg-3 `slot` rounds)
    let (r_col_gz, r_slot_gz, gz_g_claim, gz_zs_claim) = {
        let mut running = a1_term[21];
        let mut r_col = Vec::with_capacity(5);
        for _round in 0..5usize {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let e1 = CircuitExt2::sub(tb, running, msg[0]);
            let ch = ks.challenge_ext2(tb, 1)[0];
            running = eval_deg2_from_grid_circuit(tb, &[msg[0], e1, msg[1]], ch);
            r_col.push(ch);
        }
        let (r_slot, g_fin, z_fin) =
            verify_deg3_eq_ab_circuit(tb, ks, proof_bytes, &r_slot_a1, running);
        (r_col, r_slot, g_fin, z_fin)
    };

    // 3c. `SC_L2` V3 (`L2_LOCAL_VARS_V3 = 14` deg-2 rounds + `log_n` deg-3 rounds)
    let (r_lane_l2, r_ring_l2, r_slot_l2, l2_val_claim) = {
        let mut running = a1_term[20];
        let mut r_local = Vec::with_capacity(L2_LOCAL_VARS_V3);
        for _round in 0..L2_LOCAL_VARS_V3 {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let e1 = CircuitExt2::sub(tb, running, msg[0]);
            let ch = ks.challenge_ext2(tb, 1)[0];
            running = eval_deg2_from_grid_circuit(tb, &[msg[0], e1, msg[1]], ch);
            r_local.push(ch);
        }
        let (r_slot, v_fin, v_fin2) =
            verify_deg3_eq_ab_circuit(tb, ks, proof_bytes, &r_slot_a1, running);
        CircuitExt2::assert_eq(tb, v_fin, v_fin2);
        (
            r_local[0..G_LANE_VARS].to_vec(),
            r_local[G_LANE_VARS..L2_LOCAL_VARS_V3].to_vec(),
            r_slot,
            v_fin,
        )
    };

    // 3d. `SC_PAR`
    let tau_par = ks.challenge_ext2(tb, G_LANE_VARS + log_n);
    let (r_lane_par, r_slot_par, par_term) = {
        let vars = G_LANE_VARS + log_n;
        let mut running = zero_c;
        let mut r_pt = Vec::with_capacity(vars);
        for _round in 0..vars {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
            let e1 = CircuitExt2::sub(tb, running, msg[0]);
            let ch = ks.challenge_ext2(tb, 1)[0];
            running = eval_deg3_from_grid_circuit(tb, &[msg[0], e1, msg[1], msg[2]], ch);
            r_pt.push(ch);
        }
        let term = ks.receive_ext2_group(tb, proof_bytes, 4);
        let xor_bit = |tb: &mut TraceBuilder<'_>, a: CircuitExt2, b: CircuitExt2| -> CircuitExt2 {
            let s = CircuitExt2::add(tb, a, b);
            let ab = CircuitExt2::mul(tb, a, b);
            let two_ab = CircuitExt2::mul(tb, two_c, ab);
            CircuitExt2::sub(tb, s, two_ab)
        };
        let x01 = xor_bit(tb, term[0], term[1]);
        let x23 = xor_bit(tb, term[2], term[3]);
        let s = CircuitExt2::add(tb, x01, x23);
        let f = CircuitExt2::sub(tb, s, one_c);
        let eq_p = eval_eq_circuit(tb, &tau_par, &r_pt);
        let lhs = CircuitExt2::mul(tb, eq_p, f);
        CircuitExt2::assert_eq(tb, lhs, running);
        (
            r_pt[0..G_LANE_VARS].to_vec(),
            r_pt[G_LANE_VARS..vars].to_vec(),
            [term[0], term[1], term[2], term[3]],
        )
    };
    tb.profile("v3.3 SC_A1 + SC_GZ + SC_L2 + SC_PAR");

    // 4. A4: `FastBool` on `G` V3 (`1,024` slices, `G_LOCAL_VARS_V3 = 18`)
    let beta_fill = ks.challenge_ext2(tb, 1)[0];
    let alpha_lift = ks.challenge_ext2(tb, 1)[0];
    let gamma_g_bind = ks.challenge_ext2(tb, 1)[0];

    let mut gp = one_c;
    let mut next_gg = |tb: &mut TraceBuilder<'_>| -> CircuitExt2 {
        gp = CircuitExt2::mul(tb, gp, gamma_g_bind);
        gp
    };
    let g_a1_scales: [CircuitExt2; 12] = std::array::from_fn(|_| next_gg(tb));
    let g_gz_scale = next_gg(tb);
    let g_l2_scale = next_gg(tb);
    let g_par_scales: [CircuitExt2; 4] = std::array::from_fn(|_| next_gg(tb));
    let g_sponge_scales: Vec<CircuitExt2> = (0..sponge_out.g_claims.len())
        .map(|_| next_gg(tb))
        .collect();

    let eq_col_gz = build_eq_table_circuit(tb, &r_col_gz);
    let eq_ring_l2 = build_eq_table_circuit(tb, &r_ring_l2);
    let eq_lane_l2 = build_eq_table_circuit(tb, &r_lane_l2);
    let eq_lane_par = build_eq_table_circuit(tb, &r_lane_par);

    let gz_zs_raw_target = {
        let mut sum_col = zero_c;
        for col in 0..Z_S_RINGS_V3 {
            sum_col = CircuitExt2::add(tb, sum_col, eq_col_gz[col]);
        }
        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let t0 = CircuitExt2::mul_scalar(tb, sum_col, off_zs);
        let off = CircuitExt2::mul(tb, t0, maps.gp_sum);
        CircuitExt2::add(tb, gz_zs_claim, off)
    };
    let l2_raw_target = {
        let mut sum_zs = zero_c;
        for r in 0..Z_S_RINGS_V3 {
            sum_zs = CircuitExt2::add(tb, sum_zs, eq_ring_l2[r]);
        }
        let mut sum_re = zero_c;
        for r in 0..MODULE_RANK_V2 {
            sum_re = CircuitExt2::add(tb, sum_re, eq_ring_l2[Z_S_RINGS_V3 + r]);
        }
        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off_re = tb.pub_const(F128::new(RANGE_R_E.neg_bound as u64, 0));
        let t0 = CircuitExt2::mul_scalar(tb, sum_zs, off_zs);
        let t1 = CircuitExt2::mul_scalar(tb, sum_re, off_re);
        let off = CircuitExt2::add(tb, t0, t1);
        CircuitExt2::add(tb, l2_val_claim, off)
    };

    let mut target_lin_g = CircuitExt2::mul(tb, alpha_lift, lift_target_ext2);
    for k in 0..12usize {
        let t = CircuitExt2::mul(tb, g_a1_scales[k], a1_term[k]);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }
    let t_gz = CircuitExt2::mul(tb, g_gz_scale, gz_zs_raw_target);
    let t_l2 = CircuitExt2::mul(tb, g_l2_scale, l2_raw_target);
    target_lin_g = CircuitExt2::add(tb, target_lin_g, t_gz);
    target_lin_g = CircuitExt2::add(tb, target_lin_g, t_l2);
    for k in 0..4usize {
        let t = CircuitExt2::mul(tb, g_par_scales[k], par_term[k]);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }
    for (gc, &sc) in sponge_out.g_claims.iter().zip(&g_sponge_scales) {
        let tgt = match gc {
            SpongeGClaim::HFold { target, .. } | SpongeGClaim::U1Derived { target, .. } => *target,
        };
        let t = CircuitExt2::mul(tb, sc, tgt);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }

    let mut eta_pows = Vec::with_capacity(34);
    let mut ep = one_c;
    for _ in 0..34usize {
        eta_pows.push(ep);
        ep = CircuitExt2::mul(tb, ep, eta_lin);
    }
    let inv256_w = tb.pub_const(F128::new(fp64_pow_nat(256, FP64_MODULUS - 2), 0));

    let fast_bool = verify_fast_bool_circuit(
        tb,
        ks,
        proof_bytes,
        nv_g,
        None,
        target_lin_g,
        |tb, r_g_lsb| {
            let widths = lift_shape.widths();
            let r_local = &r_g_lsb[0..G_LOCAL_VARS_V3];
            let r_slot = &r_g_lsb[G_LOCAL_VARS_V3..nv_g];
            let r_lane = &r_local[0..G_LANE_VARS];
            let r_slice = &r_local[G_LANE_VARS..G_LOCAL_VARS_V3];

            let eq_lane = build_eq_table_circuit(tb, r_lane);
            let eq_slice = build_eq_table_circuit(tb, r_slice);

            // 1. Filler indicator `P_F(r_local)`
            let fill_term = {
                let mut sum_192_256 = zero_c;
                for &e in &eq_lane[192..G_LANES] {
                    sum_192_256 = CircuitExt2::add(tb, sum_192_256, e);
                }
                let mut sum_57_256 = zero_c;
                for &e in &eq_lane[LANE_C255_SLACK_END..G_LANES] {
                    sum_57_256 = CircuitExt2::add(tb, sum_57_256, e);
                }
                let t52 = CircuitExt2::mul(tb, eq_slice[52], sum_192_256);
                let t_sf = CircuitExt2::mul(tb, eq_slice[V3_SLICE_SLACK_FLAGS], sum_57_256);
                let s1 = CircuitExt2::add(tb, t52, t_sf);
                let mut s_fill = zero_c;
                for &e in &eq_slice[V3_SLICE_FILLER_START..G_SLICES_V3] {
                    s_fill = CircuitExt2::add(tb, s_fill, e);
                }
                let fill_ind = CircuitExt2::add(tb, s1, s_fill);
                CircuitExt2::mul(tb, beta_fill, fill_ind)
            };

            // 2. Masked 3-chunk lift extension
            let lift_term = {
                let mut sh_point_lsb = Vec::with_capacity(SH_LOCAL_VARS + log_n);
                sh_point_lsb.extend_from_slice(&r_local[0..SH_LOCAL_VARS]);
                sh_point_lsb.extend_from_slice(r_slot);
                let upper_slice = &r_local[SH_LOCAL_VARS..G_LOCAL_VARS_V3];
                let lift_ext = eval_3chunk_lift_weight_masked_circuit(
                    tb,
                    widths,
                    &r_h_lsb,
                    lift_xi,
                    &sh_point_lsb,
                    upper_slice,
                    |idx| (idx & 63) < V3_SLICE_SH_END,
                );
                CircuitExt2::mul(tb, alpha_lift, lift_ext)
            };

            // 3. Shared lane inner products
            let mut lane_dot_gu = zero_c;
            let mut lane_dot_gp = zero_c;
            let mut lane_dot_l2 = zero_c;
            let mut lane_dot_par = zero_c;
            for l in 0..RING_DEGREE_V2 {
                let t_gu = CircuitExt2::mul(tb, maps.gu_pows[l], eq_lane[l]);
                lane_dot_gu = CircuitExt2::add(tb, lane_dot_gu, t_gu);
                let t_gp = CircuitExt2::mul(tb, maps.gp_pows[l], eq_lane[l]);
                lane_dot_gp = CircuitExt2::add(tb, lane_dot_gp, t_gp);
                let t_l2 = CircuitExt2::mul(tb, eq_lane_l2[l], eq_lane[l]);
                lane_dot_l2 = CircuitExt2::add(tb, lane_dot_l2, t_l2);
                let t_par = CircuitExt2::mul(tb, eq_lane_par[l], eq_lane[l]);
                lane_dot_par = CircuitExt2::add(tb, lane_dot_par, t_par);
            }
            let lane_dot_word_pow2: [CircuitExt2; 4] = std::array::from_fn(|w| {
                let mut acc = zero_c;
                for b in 0..64usize {
                    let pow_w = tb.pub_const(F128::new(1u64 << b, 0));
                    let t = CircuitExt2::mul_scalar(tb, eq_lane[w * 64 + b], pow_w);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });

            let zs_slice_sum: [CircuitExt2; Z_S_RINGS_V3] = std::array::from_fn(|col| {
                let mut acc = zero_c;
                for plane in 0..19 {
                    let wp = tb.pub_const(F128::new(RANGE_Z_S.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(
                        tb,
                        eq_slice[V3_SLICE_Z_S_START + col * 19 + plane],
                        wp,
                    );
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });
            let re_slice_sum: [CircuitExt2; MODULE_RANK_V2] = std::array::from_fn(|row| {
                let mut acc = zero_c;
                for plane in 0..20 {
                    let wp = tb.pub_const(F128::new(RANGE_R_E.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(
                        tb,
                        eq_slice[V3_SLICE_R_E_START + row * 20 + plane],
                        wp,
                    );
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });
            let u0_slice_sum: [CircuitExt2; MODULE_RANK_V2] = std::array::from_fn(|row| {
                let mut acc = zero_c;
                for plane in 0..8 {
                    let wp = tb.pub_const(F128::new(RANGE_U0_I.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(
                        tb,
                        eq_slice[V3_SLICE_U0_I_START + row * 8 + plane],
                        wp,
                    );
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });

            // 3b. `a1` batch (12 `G`-linear claims)
            let loc_a1 = {
                let mut gu_slice_acc = zero_c;
                for col in 0..Z_S_RINGS_V3 {
                    let c0 = CircuitExt2::mul(tb, g_a1_scales[0], maps.a0_at_gu[0][col]);
                    let c1 = CircuitExt2::mul(tb, g_a1_scales[1], maps.a0_at_gu[1][col]);
                    let coeff = CircuitExt2::add(tb, c0, c1);
                    let t = CircuitExt2::mul(tb, coeff, zs_slice_sum[col]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                for row in 0..MODULE_RANK_V2 {
                    let t = CircuitExt2::mul(tb, g_a1_scales[row], re_slice_sum[row]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                let step_gamma_w = tb.pub_const(F128::new(QUANT_STEP_GAMMA_V2, 0));
                for row in 0..MODULE_RANK_V2 {
                    let mut u_sum = zero_c;
                    for plane in 0..45 {
                        let wp = tb.pub_const(F128::new(1u64 << plane, 0));
                        let t = CircuitExt2::mul_scalar(
                            tb,
                            eq_slice[V3_SLICE_U_I_START + row * 45 + plane],
                            wp,
                        );
                        u_sum = CircuitExt2::add(tb, u_sum, t);
                    }
                    let u_scaled = CircuitExt2::mul_scalar(tb, u_sum, step_gamma_w);
                    let t = CircuitExt2::mul(tb, g_a1_scales[row], u_scaled);
                    gu_slice_acc = CircuitExt2::sub(tb, gu_slice_acc, t);
                }
                for row in 0..MODULE_RANK_V2 {
                    let t = CircuitExt2::mul(tb, g_a1_scales[2 + row], u0_slice_sum[row]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                let mut z0_sum = zero_c;
                for plane in 0..6 {
                    let wp = tb.pub_const(F128::new(RANGE_Z_0.unsigned.bit_weight(plane), 0));
                    let t =
                        CircuitExt2::mul_scalar(tb, eq_slice[V3_SLICE_Z_0_START + plane], wp);
                    z0_sum = CircuitExt2::add(tb, z0_sum, t);
                }
                let t_z0_gu = CircuitExt2::mul(tb, g_a1_scales[4], z0_sum);
                gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t_z0_gu);

                let term_gu = CircuitExt2::mul(tb, gu_slice_acc, lane_dot_gu);
                let t_z0_gp_s = CircuitExt2::mul(tb, g_a1_scales[5], z0_sum);
                let term_gp = CircuitExt2::mul(tb, t_z0_gp_s, lane_dot_gp);
                let mut acc = CircuitExt2::add(tb, term_gu, term_gp);

                let g6 = g_a1_scales[6];
                {
                    let sv_e = CircuitExt2::mul(
                        tb,
                        eq_slice[V3_SLICE_SLACK_FLAGS],
                        eq_lane[LANE_SLOT_VALID],
                    );
                    let w1 = CircuitExt2::mul(tb, g6, eta_pows[1]);
                    let t_sv = CircuitExt2::mul(tb, w1, sv_e);
                    acc = CircuitExt2::add(tb, acc, t_sv);
                }
                let mut c_aring = [zero_c; 256];
                for r in 0..H_U_ROWS {
                    let w_r = CircuitExt2::mul(tb, g6, eta_pows[2 + r]);
                    let slice_idx = V3_SLICE_H_U_START + (r / 4);
                    let word_idx = r % 4;
                    let hu_e =
                        CircuitExt2::mul(tb, eq_slice[slice_idx], lane_dot_word_pow2[word_idx]);
                    let t_hu = CircuitExt2::mul(tb, w_r, hu_e);
                    acc = CircuitExt2::add(tb, acc, t_hu);

                    for s in 0..H_U_CHUNKS {
                        let b_idx = ((r * H_U_CHUNKS + s) * RING_DEGREE_V2 / RING_DEGREE_V2)
                            & ((A_RING_BASE_LEN / RING_DEGREE_V2) - 1);
                        let t_c = CircuitExt2::mul(tb, w_r, eq_slice[V3_SLICE_U_I_START + s]);
                        c_aring[b_idx] = CircuitExt2::add(tb, c_aring[b_idx], t_c);
                    }
                }
                let aring_pub_cols: Vec<Vec<u64>> = (0..256usize)
                    .map(|b| {
                        matrices.a_ring_base[b * RING_DEGREE_V2..(b + 1) * RING_DEGREE_V2]
                            .iter()
                            .map(|c| c.to_canonical_u64())
                            .collect()
                    })
                    .collect();
                let d_aring =
                    dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &eq_lane, &aring_pub_cols);
                let mut aring_total = zero_c;
                for b in 0..256usize {
                    let t = CircuitExt2::mul(tb, c_aring[b], d_aring[b]);
                    aring_total = CircuitExt2::add(tb, aring_total, t);
                }
                acc = CircuitExt2::sub(tb, acc, aring_total);

                {
                    let mut hf_acc = zero_c;
                    for l in 0..4usize {
                        let w_l = CircuitExt2::mul(tb, g6, eta_pows[30 + l]);
                        let t = CircuitExt2::mul(tb, w_l, lane_dot_word_pow2[l]);
                        hf_acc = CircuitExt2::add(tb, hf_acc, t);
                    }
                    let t_hf = CircuitExt2::mul(tb, eq_slice[V3_SLICE_H_FOLD_START], hf_acc);
                    acc = CircuitExt2::add(tb, acc, t_hf);
                }

                {
                    let t255 = CircuitExt2::mul(tb, g_a1_scales[8], eq_lane[255]);
                    let s78 = CircuitExt2::add(tb, g_a1_scales[7], t255);
                    let t_c = CircuitExt2::mul(tb, eq_slice[V3_SLICE_C_START], s78);
                    acc = CircuitExt2::add(tb, acc, t_c);
                }

                {
                    let t_flip = CircuitExt2::mul(tb, g_a1_scales[9], eq_lane[LANE_FOLD255_FLIP]);
                    let mut c255_lane = zero_c;
                    for b in 0..9usize {
                        let wp = tb.pub_const(F128::new(RANGE_C255_SLACK.bit_weight(b), 0));
                        let t =
                            CircuitExt2::mul_scalar(tb, eq_lane[LANE_C255_SLACK_START + b], wp);
                        c255_lane = CircuitExt2::add(tb, c255_lane, t);
                    }
                    let t_c255 = CircuitExt2::mul(tb, g_a1_scales[10], c255_lane);

                    let mut l2_lane = zero_c;
                    for b in 0..45usize {
                        let wp = tb.pub_const(F128::new(RANGE_L2_SLACK_V3.bit_weight(b) as u64, 0));
                        let t = CircuitExt2::mul_scalar(tb, eq_lane[b], wp);
                        l2_lane = CircuitExt2::add(tb, l2_lane, t);
                    }
                    let t_l2 = CircuitExt2::mul(tb, g_a1_scales[11], l2_lane);

                    let s910 = CircuitExt2::add(tb, t_flip, t_c255);
                    let s91011 = CircuitExt2::add(tb, s910, t_l2);
                    let t_sf = CircuitExt2::mul(tb, eq_slice[V3_SLICE_SLACK_FLAGS], s91011);
                    acc = CircuitExt2::add(tb, acc, t_sf);
                }

                acc
            };

            // 3c. `gz` batch
            let loc_gz = {
                let mut acc = zero_c;
                for col in 0..Z_S_RINGS_V3 {
                    let t = CircuitExt2::mul(tb, eq_col_gz[col], zs_slice_sum[col]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                let t1 = CircuitExt2::mul(tb, acc, lane_dot_gp);
                CircuitExt2::mul(tb, g_gz_scale, t1)
            };

            // 3d. `l2` batch (`32 + 2 = 34` rings)
            let loc_l2 = {
                let mut acc = zero_c;
                for col in 0..Z_S_RINGS_V3 {
                    let t = CircuitExt2::mul(tb, eq_ring_l2[col], zs_slice_sum[col]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                for row in 0..MODULE_RANK_V2 {
                    let t =
                        CircuitExt2::mul(tb, eq_ring_l2[Z_S_RINGS_V3 + row], re_slice_sum[row]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                let t1 = CircuitExt2::mul(tb, acc, lane_dot_l2);
                CircuitExt2::mul(tb, g_l2_scale, t1)
            };

            // 3e. `par` batch
            let loc_par = {
                let t0 = CircuitExt2::mul(tb, g_par_scales[0], eq_slice[V3_SLICE_Z_0_START]);
                let t1 = CircuitExt2::mul(tb, g_par_scales[1], eq_slice[V3_SLICE_Z_0_START + 5]);
                let t2 = CircuitExt2::mul(tb, g_par_scales[2], eq_slice[V3_SLICE_C_START]);
                let s01 = CircuitExt2::add(tb, t0, t1);
                let s012 = CircuitExt2::add(tb, s01, t2);
                let main_p = CircuitExt2::mul(tb, s012, lane_dot_par);
                let flip_e = CircuitExt2::mul(
                    tb,
                    eq_slice[V3_SLICE_SLACK_FLAGS],
                    eq_lane[LANE_FOLD255_FLIP],
                );
                let flip_t = CircuitExt2::mul(tb, g_par_scales[3], flip_e);
                CircuitExt2::add(tb, main_p, flip_t)
            };

            let eq_sa1 = eval_eq_circuit(tb, &r_slot_a1, r_slot);
            let eq_sgz = eval_eq_circuit(tb, &r_slot_gz, r_slot);
            let eq_sl2 = eval_eq_circuit(tb, &r_slot_l2, r_slot);
            let eq_spar = eval_eq_circuit(tb, &r_slot_par, r_slot);

            let ba1 = CircuitExt2::mul(tb, eq_sa1, loc_a1);
            let bgz = CircuitExt2::mul(tb, eq_sgz, loc_gz);
            let bl2 = CircuitExt2::mul(tb, eq_sl2, loc_l2);
            let bpar = CircuitExt2::mul(tb, eq_spar, loc_par);

            let s_b1 = CircuitExt2::add(tb, ba1, bgz);
            let s_b2 = CircuitExt2::add(tb, bl2, bpar);
            let mut bind_term = CircuitExt2::add(tb, s_b1, s_b2);

            for (gc, &sc) in sponge_out.g_claims.iter().zip(&g_sponge_scales) {
                let (sp, loc_g) = match gc {
                    SpongeGClaim::HFold {
                        slot_pt,
                        word_weights,
                        ..
                    } => {
                        let mut acc = zero_c;
                        for l in 0..4usize {
                            let t = CircuitExt2::mul(tb, word_weights[l], lane_dot_word_pow2[l]);
                            acc = CircuitExt2::add(tb, acc, t);
                        }
                        (slot_pt, CircuitExt2::mul(tb, eq_slice[V3_SLICE_H_FOLD_START], acc))
                    }
                    SpongeGClaim::U1Derived {
                        slot_pt, entries, ..
                    } => {
                        let mut ring_acc = [zero_c; MODULE_RANK_V2];
                        for &(idx, coeff) in entries {
                            let ring = idx / RING_DEGREE_V2;
                            let lane = idx % RING_DEGREE_V2;
                            let t = CircuitExt2::mul(tb, coeff, eq_lane[lane]);
                            ring_acc[ring] = CircuitExt2::add(tb, ring_acc[ring], t);
                        }
                        let t0 = CircuitExt2::mul(tb, ring_acc[0], u0_slice_sum[0]);
                        let t1 = CircuitExt2::mul(tb, ring_acc[1], u0_slice_sum[1]);
                        let sum = CircuitExt2::add(tb, t0, t1);
                        let scaled = CircuitExt2::mul_scalar(tb, sum, inv256_w);
                        (slot_pt, CircuitExt2::sub(tb, zero_c, scaled))
                    }
                };
                let eq_sp = eval_eq_circuit(tb, sp, r_slot);
                let sc_eq = CircuitExt2::mul(tb, sc, eq_sp);
                let term = CircuitExt2::mul(tb, sc_eq, loc_g);
                bind_term = CircuitExt2::add(tb, bind_term, term);
            }

            let fl = CircuitExt2::add(tb, fill_term, lift_term);
            CircuitExt2::add(tb, fl, bind_term)
        },
    );
    tb.profile("v3.4 FastBool + G bindings");

    // 5. `SC_V` (V3 offsets)
    let gamma_v_bind = ks.challenge_ext2(tb, 1)[0];
    let mut vp = one_c;
    let mut next_gv = |tb: &mut TraceBuilder<'_>| -> CircuitExt2 {
        let cur = vp;
        vp = CircuitExt2::mul(tb, vp, gamma_v_bind);
        cur
    };
    let v_a1_scales: [CircuitExt2; 7] = std::array::from_fn(|_| next_gv(tb));
    let v_gz_scale = next_gv(tb);
    let v_dig_scale = next_gv(tb);

    let mut all_v_claims: Vec<(CircuitExt2, SparseVClaim)> = Vec::with_capacity(
        3 + sponge_out.v_claims.len() + ccs_out.v_claims.len() + fold_alg_v_claims.len(),
    );

    // 5.0: `a1` V claim
    {
        let mut entries = Vec::with_capacity(2_600);
        for row in 0..MODULE_RANK_V2 {
            let base = V3_OFF_Q_USEHINT + row * RING_DEGREE_V2;
            for k in 0..RING_DEGREE_V2 {
                entries.push((base + k, CircuitExt2::mul(tb, v_a1_scales[row], maps.gu_pows[k])));
            }
        }
        for row in 0..MODULE_RANK_V2 {
            let base = V3_OFF_U_DERIVED + row * RING_DEGREE_V2;
            for k in 0..RING_DEGREE_V2 {
                entries.push((
                    base + k,
                    CircuitExt2::mul(tb, v_a1_scales[2 + row], maps.gu_pows[k]),
                ));
            }
        }
        let s4_mod = CircuitExt2::mul(tb, v_a1_scales[4], maps.gp_mod);
        for k in 0..RING_DEGREE_V2 {
            let wy = CircuitExt2::mul(tb, v_a1_scales[4], maps.gp_pows[k]);
            let wq = CircuitExt2::mul(tb, s4_mod, maps.gp_pows[k]);
            let ws = CircuitExt2::mul(tb, v_a1_scales[5], maps.gp_pows[k]);
            push_v_ext2_entry(tb, &mut entries, V3_OFF_P_Y + 2 * k, wy);
            push_v_ext2_entry(tb, &mut entries, V3_OFF_Q_TRANSPORT + 2 * k, wq);
            push_v_ext2_entry(tb, &mut entries, V3_OFF_P_S + 2 * k, ws);
        }
        let gv6 = v_a1_scales[6];
        let neg_gv6 = CircuitExt2::sub(tb, zero_c, gv6);
        push_v_ext2_entry(tb, &mut entries, V3_OFF_P_S, gv6);
        push_v_ext2_entry(tb, &mut entries, V3_OFF_V_FINAL, neg_gv6);
        for l in 0..4usize {
            let w_l = CircuitExt2::mul(tb, neg_gv6, eta_pows[30 + l]);
            entries.push((V3_OFF_H_FOLD + l, w_l));
        }
        let mut t_a1 = zero_c;
        for k in 0..7usize {
            let t = CircuitExt2::mul(tb, v_a1_scales[k], a1_term[12 + k]);
            t_a1 = CircuitExt2::add(tb, t_a1, t);
        }
        all_v_claims.push((
            one_c,
            SparseVClaim {
                slot_pt: r_slot_a1.clone(),
                entries,
                target: t_a1,
            },
        ));
    }

    // 5.1: `gz` V claim (`V3_OFF_EQ2_RING + 2 * col`)
    {
        let mut entries = Vec::with_capacity(Z_S_RINGS_V3 * 2);
        for col in 0..Z_S_RINGS_V3 {
            push_v_ext2_entry(tb, &mut entries, V3_OFF_EQ2_RING + 2 * col, eq_col_gz[col]);
        }
        all_v_claims.push((
            v_gz_scale,
            SparseVClaim {
                slot_pt: r_slot_gz,
                entries,
                target: gz_g_claim,
            },
        ));
    }

    // 5.2: `digests` V claim (`V3_OFF_DIGESTS + k`)
    {
        let entries: Vec<(usize, CircuitExt2)> =
            (0..70usize).map(|k| (V3_OFF_DIGESTS + k, eq_dig_idx[k])).collect();
        all_v_claims.push((
            v_dig_scale,
            SparseVClaim {
                slot_pt: r_dig_slot,
                entries,
                target: v_dig_claim,
            },
        ));
    }

    for claim in sponge_out
        .v_claims
        .into_iter()
        .chain(ccs_out.v_claims.into_iter())
        .chain(fold_alg_v_claims.into_iter())
    {
        let sc = next_gv(tb);
        all_v_claims.push((sc, claim));
    }

    let mut target_v = zero_c;
    for (sc, cl) in &all_v_claims {
        let t = CircuitExt2::mul(tb, *sc, cl.target);
        target_v = CircuitExt2::add(tb, target_v, t);
    }

    let mut running_v = target_v;
    let mut v_point_lsb = Vec::with_capacity(nv_v);
    for _round in 0..nv_v {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        let e1 = CircuitExt2::sub(tb, running_v, msg[0]);
        let ch = ks.challenge_ext2(tb, 1)[0];
        running_v = eval_deg2_from_grid_circuit(tb, &[msg[0], e1, msg[1]], ch);
        v_point_lsb.push(ch);
    }
    let v_eval = ks.receive_ext2_group(tb, proof_bytes, 1)[0];

    let (v_local_pt, v_slot_pt) = v_point_lsb.split_at(V_LOCAL_VARS);
    let eq_v_lo = build_eq_table_circuit(tb, &v_local_pt[0..8]);
    let eq_v_hi = build_eq_table_circuit(tb, &v_local_pt[8..V_LOCAL_VARS]);
    let mut eq_v_cache: Vec<Option<CircuitExt2>> = vec![None; V_CELLS_PER_SLOT];

    let mut w_v_at_pt = zero_c;
    for (sc, cl) in &all_v_claims {
        let mut dot = zero_c;
        for &(cell, w) in &cl.entries {
            let eq_c = match eq_v_cache[cell] {
                Some(v) => v,
                None => {
                    let v = CircuitExt2::mul(tb, eq_v_hi[cell >> 8], eq_v_lo[cell & 255]);
                    eq_v_cache[cell] = Some(v);
                    v
                }
            };
            let t = CircuitExt2::mul(tb, w, eq_c);
            dot = CircuitExt2::add(tb, dot, t);
        }
        let eq_s = eval_eq_circuit(tb, &cl.slot_pt, v_slot_pt);
        let sc_eq_s = CircuitExt2::mul(tb, *sc, eq_s);
        let term = CircuitExt2::mul(tb, sc_eq_s, dot);
        w_v_at_pt = CircuitExt2::add(tb, w_v_at_pt, term);
    }
    let lhs_v = CircuitExt2::mul(tb, w_v_at_pt, v_eval);
    CircuitExt2::assert_eq(tb, lhs_v, running_v);

    let v_public_binding = VPublicBinding {
        r_b1: r_b1_pub,
        w_b1_pub,
        v_pub_b1: v_pub_b1_val,
        r_bot: r_bot_pub,
        w_bot_pub,
        v_pub_bot: v_pub_bot_val,
    };
    let p0_pub_bindings = StageBPublicBindingsV2 {
        sponge_pub_bindings: sponge_out.pub_bindings,
        ccs_fee_binding: ccs_out.fee_binding,
    };

    StageAV3CircuitOutput {
        g_point_lsb: fast_bool.g_point_lsb.clone(),
        g_negated_eval: fast_bool.g_negated,
        v_point_lsb,
        v_eval,
        fast_bool,
        v_public_binding,
        p0_pub_bindings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedStageB, debug_check_wiring_values, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables};
    use fluxe_batch_statement::config::FluxeExtField;
    use fluxe_batch_statement::v2_layout::{V2PublicMatrices, build_session_v2, compute_d_pub};
    use fluxe_batch_statement::v2_statement::{
        V2BatchWitness, V2ClientSlotWitness, prove_stage_a_v2_statement,
        verify_stage_a_v2_statement,
    };
    use pq_wire::DUMMY_NOOP_PUB;

    fn jolt_to_ext2(v: FluxeExtField) -> Fp64Ext2 {
        Fp64Ext2::new(v.c0().to_canonical_u64(), v.c1().to_canonical_u64())
    }

    #[test]
    fn test_stage_a_v2_complete_statement_circuit_n64_e2e_and_fault_injection() {
        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        let n = 64usize;
        let pp = ClientPublicParamsV2::from_seed([0x42u8; 32]);
        let matrices = V2PublicMatrices::from_client_pp(&pp);
        let dummy_wit = pq_spend_circuit::SpendWitness::dummy_noop();
        let dummy_proof =
            pq_lnps_zk::v2::prove_client_proof_v2(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                .expect("prove real dummy ClientPqProofV2");
        let dummy_ext =
            pq_lnps_zk::v2::verify_client_proof_v2_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
                .expect("verify real dummy ClientPqProofV2");
        let base_slot = V2ClientSlotWitness::from_verified_extract_v2(
            &pp,
            &matrices,
            DUMMY_NOOP_PUB,
            &dummy_ext,
            true,
        )
        .expect("V2ClientSlotWitness real dummy");
        let slots: Vec<V2ClientSlotWitness> = (0..n).map(|_| base_slot.clone()).collect();
        let pubs: Vec<PublicInputs> = slots.iter().map(|s| s.pub_inputs).collect();
        let witness = V2BatchWitness::pack(&pp, slots).expect("pack V2BatchWitness");
        let digests = witness.digests();
        let d_pub = compute_d_pub(&pubs);
        let session_v2 = build_session_v2(n, &d_pub);

        let commit_g = b"stage-b-v2-e2e-commit-g-payload!";
        let commit_v = b"stage-b-v2-e2e-commit-v-payload!";

        let mut p_ch = akita_transcript::new_prover_channel(&session_v2);
        let (stmt_proof, p_open) =
            prove_stage_a_v2_statement(&mut p_ch, &pp, &matrices, &witness, commit_g, commit_v)
                .expect("prove Stage-A v2 statement");
        let proof_bytes = p_ch.narg_string().to_vec();

        let mut v_ch = akita_transcript::new_verifier_channel(&session_v2, &proof_bytes);
        let v_open = verify_stage_a_v2_statement(
            &mut v_ch,
            &pp,
            &matrices,
            &pubs,
            commit_g,
            commit_v,
            &stmt_proof,
        )
        .expect("native verify Stage-A v2 statement");
        akita_transcript::check_channel(&mut v_ch).expect("channel EOF");
        v_open
            .digests_check
            .verify_native(&pubs, &digests)
            .expect("native digests check");
        assert_eq!(p_open, v_open);

        let build = |bytes: &[u8], sp: &StageAV2StatementProof, mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let d_pub_w = [
                tb.pub_input(F128::new(
                    u64::from_le_bytes(d_pub[0..8].try_into().unwrap()),
                    u64::from_le_bytes(d_pub[8..16].try_into().unwrap()),
                )),
                tb.pub_input(F128::new(
                    u64::from_le_bytes(d_pub[16..24].try_into().unwrap()),
                    u64::from_le_bytes(d_pub[24..32].try_into().unwrap()),
                )),
            ];
            let seed_w: [WireId; 4] = std::array::from_fn(|i| {
                tb.pub_input(F128::new(
                    u64::from_le_bytes(
                        matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap(),
                    ),
                    0,
                ))
            });
            let pack_pub_words = |tb: &mut TraceBuilder<'_>, raw: &[u8]| -> Vec<WireId> {
                raw.chunks(8)
                    .map(|c| {
                        let mut b = [0u8; 8];
                        b[..c.len()].copy_from_slice(c);
                        tb.pub_input(F128::new(u64::from_le_bytes(b), 0))
                    })
                    .collect()
            };
            let cg_w = pack_pub_words(&mut tb, commit_g);
            let cv_w = pack_pub_words(&mut tb, commit_v);

            let mut ks =
                KeccakSpongeCircuit::new_standalone_verifier_with_v2_session(&mut tb, n, d_pub_w);
            let out = verify_stage_a_v2_statement_circuit(
                &mut tb,
                &wcrt,
                &mut ks,
                &pp,
                &matrices,
                n,
                d_pub_w,
                &seed_w,
                &cg_w,
                commit_g.len(),
                &cv_w,
                commit_v.len(),
                bytes,
                sp,
                &pubs,
            );
            ks.check_eof(bytes);

            // Bind emitted (G, V) opening claims to native reference!
            let exp_g = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.g_negated_eval));
            CircuitExt2::assert_eq(&mut tb, out.g_negated_eval, exp_g);
            let exp_v = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.v_eval));
            CircuitExt2::assert_eq(&mut tb, out.v_eval, exp_v);
            assert!(
                out.v_public_binding.verify_against_pubs(&pubs),
                "VPublicBinding must verify against pubs!"
            );
            assert!(
                out.p0_pub_bindings.verify_against_pubs(&pubs),
                "StageBPublicBindingsV2 (sponge PubWords + CCS fee) must verify against pubs!"
            );
            // Cross-batch mismatch check: tampering a single pub fee MUST fail BOTH bindings!
            let mut bad_pubs = pubs.clone();
            bad_pubs[7].fee ^= 1;
            assert!(
                !out.v_public_binding.verify_against_pubs(&bad_pubs),
                "VPublicBinding must reject cross-batch pub mismatch!"
            );
            assert!(
                !out.p0_pub_bindings.verify_against_pubs(&bad_pubs),
                "StageBPublicBindingsV2 must reject cross-batch pub fee mismatch!"
            );
            tb.finish(n, Vec::new())
        };

        let honest = build(&proof_bytes, &stmt_proof, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        eprintln!(
            "[Stage-A v2 COMPLETE Statement Circuit N=64 (Keccak-GKR + Lift + P2-GKR + SC_A1/GZ/L2/PAR + FastBool + SC_V)] \
             dense_words={} ({:.2}M) dense_m={} f128_muls={} lift_evals={} blake3={} ternary64={} slot_dot={} keccaks={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.f128_tower_mul_rows.len(),
            prepared.trace.f128_lift_eval_rows.len(),
            prepared.trace.blake3_rows.len(),
            prepared.trace.fast_bool_ternary64_rows.len(),
            prepared.trace.slot_dot_rows.len(),
            prepared.trace.keccak_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest Stage-A v2 Statement Flock proof must verify");

        // Fault injection 1: forged Keccak-GKR round -> MUST REJECT!
        let mut bad_sp = stmt_proof.clone();
        bad_sp.gkr_messages[10] += fluxe_keccak_gkr::F::ONE;
        let bad_gkr = build(&proof_bytes, &bad_sp, BuildMode::Lenient);
        assert!(bad_gkr.violations > 0, "forged Keccak-GKR must violate circuit");
        let bad_gkr_prep = PreparedStageB::compile(&tables, bad_gkr);
        let (bad_gkr_bundle, _) = prove_cpu(&tables, &bad_gkr_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_gkr_bundle).is_err(),
            "forged Keccak-GKR proof was accepted!"
        );

        // Fault injection 2: forged lift coeff c'_0 -> MUST REJECT!
        let mut bad_lift_bytes = proof_bytes.clone();
        bad_lift_bytes[0] ^= 1;
        let bad_lift = build(&bad_lift_bytes, &stmt_proof, BuildMode::Lenient);
        assert!(bad_lift.violations > 0, "forged lift coeff c'_j must violate circuit");
        let bad_lift_prep = PreparedStageB::compile(&tables, bad_lift);
        let (bad_lift_bundle, _) = prove_cpu(&tables, &bad_lift_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_lift_bundle).is_err(),
            "forged lift coeff proof was accepted!"
        );

        // Fault injection 3: forged SC_V final v_eval (last 16 bytes of proof_bytes!) -> MUST REJECT!
        let mut bad_v_bytes = proof_bytes.clone();
        let last = bad_v_bytes.len() - 16;
        bad_v_bytes[last] ^= 1;
        let bad_v = build(&bad_v_bytes, &stmt_proof, BuildMode::Lenient);
        assert!(bad_v.violations > 0, "forged SC_V v_eval must violate circuit");
        let bad_v_prep = PreparedStageB::compile(&tables, bad_v);
        let (bad_v_bundle, _) = prove_cpu(&tables, &bad_v_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_v_bundle).is_err(),
            "forged SC_V proof was accepted!"
        );
    }

    #[test]
    fn test_stage_a_v3_complete_statement_circuit_n64_e2e_and_fault_injection() {
        use fluxe_batch_statement::v2_layout::{build_session_v3, compute_d_pub_v3};
        use fluxe_batch_statement::v2_statement::{
            V3BatchWitness, V3ClientSlotWitness, prove_stage_a_v3_statement,
            verify_stage_a_v3_statement,
        };

        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        let n = 64usize;
        let pp = ClientPublicParamsV3::from_seed([0x42u8; 32]);
        let matrices = V3PublicMatrices::from_client_pp(&pp);
        let dummy_wit = pq_spend_circuit::SpendWitness::dummy_noop();
        let dummy_proof =
            pq_lnps_zk::v3::prove_client_proof_v3(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                .expect("prove real dummy ClientPqProofV3");
        let dummy_ext =
            pq_lnps_zk::v3::verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
                .expect("verify real dummy ClientPqProofV3");
        let base_slot = V3ClientSlotWitness::from_verified_extract_v3(
            &pp,
            &matrices,
            DUMMY_NOOP_PUB,
            &dummy_ext,
            true,
        )
        .expect("V3ClientSlotWitness real dummy");
        let slots: Vec<V3ClientSlotWitness> = (0..n).map(|_| base_slot.clone()).collect();
        let pubs: Vec<PublicInputs> = slots.iter().map(|s| s.pub_inputs).collect();
        let witness = V3BatchWitness::pack(&pp, slots).expect("pack V3BatchWitness");
        let digests = witness.digests();
        let d_pub = compute_d_pub_v3(&pubs);
        let session_v3 = build_session_v3(n, &d_pub);

        let commit_g = b"stage-b-v3-e2e-commit-g-payload!";
        let commit_v = b"stage-b-v3-e2e-commit-v-payload!";

        let mut p_ch = akita_transcript::new_prover_channel(&session_v3);
        let (stmt_proof, p_open) =
            prove_stage_a_v3_statement(&mut p_ch, &pp, &matrices, &witness, commit_g, commit_v)
                .expect("prove Stage-A v3 statement");
        let proof_bytes = p_ch.narg_string().to_vec();

        let mut v_ch = akita_transcript::new_verifier_channel(&session_v3, &proof_bytes);
        let v_open = verify_stage_a_v3_statement(
            &mut v_ch,
            &pp,
            &matrices,
            &pubs,
            commit_g,
            commit_v,
            &stmt_proof,
        )
        .expect("native verify Stage-A v3 statement");
        akita_transcript::check_channel(&mut v_ch).expect("channel EOF");
        v_open
            .digests_check
            .verify_native(&pubs, &digests)
            .expect("native digests check");
        assert_eq!(p_open, v_open);

        let build = |bytes: &[u8], sp: &StageAV3StatementProof, mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let d_pub_w = [
                tb.pub_input(F128::new(
                    u64::from_le_bytes(d_pub[0..8].try_into().unwrap()),
                    u64::from_le_bytes(d_pub[8..16].try_into().unwrap()),
                )),
                tb.pub_input(F128::new(
                    u64::from_le_bytes(d_pub[16..24].try_into().unwrap()),
                    u64::from_le_bytes(d_pub[24..32].try_into().unwrap()),
                )),
            ];
            let seed_w: [WireId; 4] = std::array::from_fn(|i| {
                tb.pub_input(F128::new(
                    u64::from_le_bytes(
                        matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap(),
                    ),
                    0,
                ))
            });
            let pack_pub_words = |tb: &mut TraceBuilder<'_>, raw: &[u8]| -> Vec<WireId> {
                raw.chunks(8)
                    .map(|c| {
                        let mut b = [0u8; 8];
                        b[..c.len()].copy_from_slice(c);
                        tb.pub_input(F128::new(u64::from_le_bytes(b), 0))
                    })
                    .collect()
            };
            let cg_w = pack_pub_words(&mut tb, commit_g);
            let cv_w = pack_pub_words(&mut tb, commit_v);

            let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, &session_v3);
            let out = verify_stage_a_v3_statement_circuit(
                &mut tb,
                &wcrt,
                &mut ks,
                &pp,
                &matrices,
                n,
                d_pub_w,
                &seed_w,
                &cg_w,
                commit_g.len(),
                &cv_w,
                commit_v.len(),
                bytes,
                sp,
                &pubs,
            );
            ks.check_eof(bytes);

            let exp_g = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.g_negated_eval));
            CircuitExt2::assert_eq(&mut tb, out.g_negated_eval, exp_g);
            let exp_v = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.v_eval));
            CircuitExt2::assert_eq(&mut tb, out.v_eval, exp_v);
            assert!(
                out.v_public_binding.verify_against_pubs(&pubs),
                "VPublicBinding must verify against pubs!"
            );
            assert!(
                out.p0_pub_bindings.verify_against_pubs(&pubs),
                "StageBPublicBindingsV2 (sponge PubWords + CCS fee) must verify against pubs!"
            );
            tb.finish(n, Vec::new())
        };

        let honest = build(&proof_bytes, &stmt_proof, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        eprintln!(
            "[Stage-A v3 COMPLETE Statement Circuit N=64 (Keccak-GKR + Lift + P2-V3-GKR(t=24) + SC_A1/GZ/L2(r=34)/PAR + FastBool + SC_V)] \
             dense_words={} ({:.2}M) dense_m={} f128_muls={} lift_evals={} blake3={} ternary64={} slot_dot={} keccaks={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.f128_tower_mul_rows.len(),
            prepared.trace.f128_lift_eval_rows.len(),
            prepared.trace.blake3_rows.len(),
            prepared.trace.fast_bool_ternary64_rows.len(),
            prepared.trace.slot_dot_rows.len(),
            prepared.trace.keccak_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest Stage-A v3 Statement Flock proof must verify");

        // Fault injection 1: forged Keccak-GKR round -> MUST REJECT!
        let mut bad_sp = stmt_proof.clone();
        bad_sp.gkr_messages[10] += fluxe_keccak_gkr::F::ONE;
        let bad_gkr = build(&proof_bytes, &bad_sp, BuildMode::Lenient);
        assert!(bad_gkr.violations > 0, "forged Keccak-GKR must violate circuit");
        let bad_gkr_prep = PreparedStageB::compile(&tables, bad_gkr);
        let (bad_gkr_bundle, _) = prove_cpu(&tables, &bad_gkr_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_gkr_bundle).is_err(),
            "forged Keccak-GKR proof was accepted!"
        );

        // Fault injection 2: forged SC_V final v_eval -> MUST REJECT!
        let mut bad_v_bytes = proof_bytes.clone();
        let last = bad_v_bytes.len() - 16;
        bad_v_bytes[last] ^= 1;
        let bad_v = build(&bad_v_bytes, &stmt_proof, BuildMode::Lenient);
        assert!(bad_v.violations > 0, "forged SC_V v_eval must violate circuit");
        let bad_v_prep = PreparedStageB::compile(&tables, bad_v);
        let (bad_v_bundle, _) = prove_cpu(&tables, &bad_v_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_v_bundle).is_err(),
            "forged SC_V proof was accepted!"
        );
    }

    #[test]
    #[ignore = "V3 N=65,536 geometry: run explicitly"]
    fn test_stage_a_v3_n65536_geometry_json() {
        use crate::akita_verifier_circuit::verify_akita_groups_proof_circuit;
        use akita_config::TrustedScheduleCatalog;
        use akita_params::{ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest};
        use akita_serialization::{AkitaSerialize, Compress};
        use akita_types::{Commitment, CommittedGroup, RingVec};
        use jolt_field::Zero;
        use fluxe_batch_statement::config::{
            FluxeBaseField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
        };
        use fluxe_batch_statement::v2_layout::build_session_v3;
        use fluxe_keccak_gkr::F as Gf128;
        use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
        use fluxe_stage_a_prover::v2::StageAProverV2;

        let n_slots = 65_536usize;
        let (nv_g, nv_v) = batch_nv_gv_v3(n_slots).expect("batch_nv_gv_v3(65536)");
        assert_eq!((nv_g, nv_v), (34, 30));
        let log_n = n_slots.ilog2() as usize;

        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();
        let prover = StageAProverV2::from_pinned_catalog(nv_g)
            .expect("StageAProverV2::from_pinned_catalog(34)");
        let pp = ClientPublicParamsV3::from_seed([0x77u8; 32]);
        let matrices = V3PublicMatrices::from_client_pp(&pp);

        let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
            PINNED_SCHEDULE_ARTIFACT_BYTES,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("pinned B3 catalog");
        let row = catalog
            .catalog()
            .rows()
            .find(|r| {
                r.profiles().precommitteds.len() == 1
                    && r.profiles().precommitteds[0].group.num_vars() == nv_g
                    && r.profiles().final_group.group.num_vars() == nv_v
            })
            .expect("catalog must contain V3 (34, 30) row");

        let make_zero_commit = |prof: akita_params::GroupCommitPhaseParams| -> Vec<u8> {
            let n_coeffs = prof
                .outer_compression_plan()
                .expect("outer_compression_plan")
                .terminal_coefficients();
            let cg = CommittedGroup::new(
                prof,
                Commitment::new(RingVec::from_coeffs(vec![FluxeBaseField::zero(); n_coeffs])),
            )
            .expect("zero CommittedGroup");
            let mut out = Vec::new();
            cg.serialize_with_mode(&mut out, Compress::Yes)
                .expect("serialize CommittedGroup");
            out
        };
        let commit_g_bytes = make_zero_commit(row.profiles().precommitteds[0]);
        let commit_v_bytes = make_zero_commit(row.profiles().final_group);

        let selection = OpeningScheduleSelection {
            row_digest: schedule_row_digest(row.profiles(), row.schedule())
                .expect("schedule_row_digest"),
        };
        let mut selection_bytes = Vec::new();
        selection
            .serialize_with_mode(&mut selection_bytes, Compress::Yes)
            .expect("serialize OpeningScheduleSelection");

        let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE_V2).expect("ChainShape");
        let stmt_proof = StageAV3StatementProof {
            gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
            binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
            v_h: Gf128::ZERO,
        };
        let embedded_transcript = vec![0u8; 8 * 1024 * 1024];
        let d_pub = [0u8; 32];
        let session_v3 = build_session_v3(n_slots, &d_pub);
        let pubs = vec![DUMMY_NOOP_PUB; n_slots];

        let t0 = std::time::Instant::now();
        let mut tb = TraceBuilder::new_with_mode(&wcrt, BuildMode::VerifierShape);
        let d_pub_w = [tb.pub_input(F128::ZERO), tb.pub_input(F128::ZERO)];
        let seed_w: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_input(F128::new(
                u64::from_le_bytes(
                    matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap(),
                ),
                0,
            ))
        });
        let pack_pub_words = |tb: &mut TraceBuilder<'_>, raw: &[u8]| -> Vec<WireId> {
            raw.chunks(8)
                .map(|c| {
                    let mut b = [0u8; 8];
                    b[..c.len()].copy_from_slice(c);
                    tb.pub_input(F128::new(u64::from_le_bytes(b), 0))
                })
                .collect()
        };
        let cg_w = pack_pub_words(&mut tb, &commit_g_bytes);
        let cv_w = pack_pub_words(&mut tb, &commit_v_bytes);

        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, &session_v3);
        let out = verify_stage_a_v3_statement_circuit(
            &mut tb,
            &wcrt,
            &mut ks,
            &pp,
            &matrices,
            n_slots,
            d_pub_w,
            &seed_w,
            &cg_w,
            commit_g_bytes.len(),
            &cv_w,
            commit_v_bytes.len(),
            &embedded_transcript,
            &stmt_proof,
            &pubs,
        );

        let setup_seed_bytes = prover.verifier_setup.expanded().descriptor().setup_seed.seed;
        let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_const(F128::new(
                u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });
        let root_groups = [
            (&commit_g_bytes[..], out.g_point_lsb.as_slice(), out.g_negated_eval),
            (&commit_v_bytes[..], out.v_point_lsb.as_slice(), out.v_eval),
        ];
        verify_akita_groups_proof_circuit(
            &mut tb,
            &mut ks,
            &wcrt,
            &setup_seed_wires,
            &prover.verifier_setup,
            &selection_bytes,
            &embedded_transcript,
            &root_groups,
        );

        let trace = tb.finish(n_slots, Vec::new());
        eprintln!(
            "[V3 N={n_slots} nv_G={nv_g} nv_V={nv_v}] Stage-B trace build {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let prepared = PreparedStageB::compile(&tables, trace);
        let union =
            flock_core::union::UnionInstance::new(&prepared.registry, prepared.counts.clone());
        assert!(!union.has_element(), "Stage-B v3 must be 100% TableClass::Boolean");

        let g = &prepared.geometry;
        eprintln!(
            "[V3 N={n_slots} GEOMETRY] dense_words={} ({:.2}M) dense_m={} committed_words={} (<= 2^29={}) copy_cells={} ops={}",
            g.dense_words,
            g.dense_words as f64 / 1e6,
            g.dense_m,
            g.committed_words,
            1usize << 29,
            g.copy_cells,
            g.operations,
        );
        for tg in &g.tables {
            if tg.rows > 0 {
                let words = tg.rows * tg.useful_bits.div_ceil(128);
                eprintln!(
                    "  {:24} rows={:9} words={:10} ({:6.2}M) useful_bits={:7}",
                    tg.kind,
                    tg.rows,
                    words,
                    words as f64 / 1e6,
                    tg.useful_bits,
                );
            }
        }
        assert!(g.dense_m <= 36, "dense_m={} > 36 (dense_words={})", g.dense_m, g.dense_words);
        assert!(
            g.committed_words <= (1usize << 29),
            "committed_words={} > 2^29",
            g.committed_words
        );

        let json = g.to_json_pretty();
        let out_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("geometry_n65536.json");
        std::fs::write(&out_path, &json).unwrap();
        eprintln!("Wrote updated V3 geometry to {}", out_path.display());
    }
}
