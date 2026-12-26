//! Complete Stage-B In-Circuit Verifier for the canonical Stage-A batch statement.
//!
//! Mirrors `lnps_batch_statement::statement::verify_batch_statement` bit-for-bit on
//! `KeccakSpongeCircuit` + `FastBoolTernary64` + `Blake3` + `Fp64Ext2SlotDot`:
//! 0. Binds `session`, `matrix_seed`, `commit_g_bytes`, `commit_v_bytes` (batch-invariant!).
//! 1. **Poseidon2-GKR**: 3-wave non-chained `Poseidon2-Q64` (`t = 24, rate = 20, cap = 4`,
//!    Wave 2 seq `128`, Wave 1 L1 `128`, Wave 0 L0 `512`) + native Stage-B `SpongePubWordBinding`.
//! 2. **SpendCcs + q2_eval + Batched ProdTree**: unified 4->1 width-32 Product-Tree GKR
//!    + native `CcsFeeBinding` + native `digests` MLE check.
//! 3. **Algebraic Verification**:
//!    - `SC_A1`: Degree-3 batched slot sumcheck (`21` split claims: `UseHint` with `U_quant` in `V`,
//!      coupled transport, `FoldProof`, `L2` norm `B2_SQ = 25e12`, `slot_valid`, `C_255`,
//!      canonical `seed_c < p`, and `gamma_xor` Fold255 XOR zero-check).
//!    - `fold_algebra`: `SC_FOLD_S64` (`rho_bits` in `G`), unified `SC_ALGEBRA_ZERO`,
//!      `SC_TRIPLE_DOTS`, `SC_H_LANE`.
//!    - `SC_GZ`: Coupled transport inner-product sumcheck (`4` deg-2 `col` for `Z_S_RINGS = 16`
//!      + `log_n` deg-3 `slot`).
//!    - `SC_L2`: Euclidean norm sumcheck (`L2_LOCAL_VARS = 13` deg-2 `(lane, ring)` + `log_n` deg-3 `slot`).
//! 4. **FastBool**: `FastBool` (`Sampler::Blake3`, `160` outputs, `theta = 1/32` compact radices)
//!    on `G` (`512` slices, `G_LOCAL_VARS = 17`) + filler zero indicator `P_F` + tensor-factored
//!    bindings for ALL `G` batches (`a1`, `gz`, `l2`, `sponge`, `fold_algebra`)!
//! 5. **`SC_V`**: `nv_v`-round degree-2 linear-batch sumcheck binding ALL `V` batches
//!    via tensor-factored `eq_v_lo[0..256] ⊗ eq_v_hi[0..64]` to ONE Akita opening!
//!
//! Returns `(g_point_lsb, g_negated_eval, v_point_lsb, v_eval)` ready for
//! `verify_akita_groups_proof_circuit`, plus `FlockLnpsPublicBindings` for the native Stage-B verifier!

use flock_field::F128;
use lnps_batch_statement::fold_sponge::FoldSpongeSchedule;
use lnps_batch_statement::layout::{
    B2_SQ, G_LANES, G_LANE_VARS, G_LOCAL_VARS, G_SLICES, LANE_C255_SLACK_START, LANE_FOLD255_FLIP,
    LANE_SEED_C_CANON_BITS, LANE_SEED_C_CANON_END, LANE_SEED_C_CANON_START, LANE_SLOT_VALID,
    MODULE_RANK, PublicMatrices, QUANT_HALF_STEP, QUANT_STEP_GAMMA, RANGE_C255_SLACK,
    RANGE_L2_SLACK, RANGE_Q_0, RANGE_R_E, RANGE_SEED_C_CANON, RANGE_U0_I, RANGE_Z_S, RING_DEGREE,
    SEED_C_CANON_SUM_MAX, SLICE_C_START, SLICE_FILLER_START, SLICE_Q_0_START, SLICE_R_E_START,
    SLICE_RHO_BITS_START, SLICE_SEED_C, SLICE_SLACK_FLAGS, SLICE_U0_I_START, SLICE_Z_S_START,
    SUBRING_DEGREE, V_CELLS_PER_SLOT, V_LOCAL_VARS, V_OFF_DIGESTS, V_OFF_EQ2_RING, V_OFF_P_S,
    V_OFF_P_Y, V_OFF_Q_TRANSPORT, V_OFF_Q_USEHINT, V_OFF_U_DERIVED, V_OFF_U_QUANT, V_OFF_V_FINAL,
    Z_S_RINGS, batch_nv_gv,
};
use lnps_zk::ClientPublicParams;
use lnps_wire::PublicInputs;

use crate::ccs_prove_circuit::{
    CcsFeeBinding, push_v_ext2_entry, verify_ccs_and_q2_evals_circuit,
};
use crate::circuit::{BuildMode, TraceBuilder, WireId};
use crate::fast_bool_circuit::{FastBoolCircuitOutput, verify_fast_bool_circuit};
use crate::fold_algebra_circuit::{K_TOTAL_RHOS, verify_fold_algebra_circuit};
use crate::fold_sponge_circuit::{
    SparseVClaim, SpongeGClaim, SpongePubWordBinding, SpongeVClaim, bind_ext2_as_public,
    verify_fold_sponge_gkr_circuit,
};
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit,
    dot_public_matrix_with_ext2_slot_dot, eval_eq_circuit, fp64_pow_nat, unpack_pair64,
};
use crate::tables::{FP64_MODULUS, Fp64Ext2, WeightCrtTable};

/// Bundled native Stage-B public bindings (`FoldSponge` `PubWord` wave, `SpendCcs` `fee`, and
/// `SetupMleBinding` for `setup_exp.shared_matrix`) carried alongside
/// [`crate::backend::FlockLnpsProofBundle`] and verified natively in `< 2 ms`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlockLnpsPublicBindings {
    pub sponge_pub_bindings: Vec<SpongePubWordBinding>,
    pub ccs_fee_binding: CcsFeeBinding,
    pub setup_mle_binding: Option<crate::sponge_circuit::SetupMleBinding>,
}

impl FlockLnpsPublicBindings {
    pub fn verify_against_pubs(&self, pubs: &[PublicInputs]) -> bool {
        self.sponge_pub_bindings
            .iter()
            .all(|b| b.verify_against_pubs(pubs))
            && self.ccs_fee_binding.verify_against_pubs(pubs)
    }
}

const L2_RING_VARS: usize = 5; // 16 z_s + 2 r_e = 18 <= 32
const L2_LOCAL_VARS: usize = G_LANE_VARS + L2_RING_VARS; // 13

/// Evaluates a degree-2 univariate polynomial given its 3 evaluations on `{0, 1, 2}` at `r`.
/// Matches `lnps_batch_statement::statement::eval_deg2_from_grid` bit-for-bit.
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
/// Matches `lnps_batch_statement::statement::eval_deg3_from_grid` bit-for-bit.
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

/// Output emitted by [`verify_stage_a_statement_circuit`] for downstream 2-group `(G, V)` Akita opening.
#[allow(dead_code)]
pub(crate) struct AkitaAggCircuitOutput {
    pub g_point_lsb: Vec<CircuitExt2>,
    pub g_negated_eval: CircuitExt2,
    pub v_point_lsb: Vec<CircuitExt2>,
    pub v_eval: CircuitExt2,
    pub fast_bool: FastBoolCircuitOutput,
    pub pub_bindings: FlockLnpsPublicBindings,
}

struct A1LinearMapsCircuit {
    gu_pows: [CircuitExt2; RING_DEGREE],
    gp_pows: [CircuitExt2; RING_DEGREE],
    gx_pows: [CircuitExt2; RING_DEGREE],
    gp_sum: CircuitExt2,
    gx_sum: CircuitExt2,
    gu_mod: CircuitExt2,
    gp_mod: CircuitExt2,
    a0_at_gu: [[CircuitExt2; Z_S_RINGS]; MODULE_RANK],
    const_uh_lin: [CircuitExt2; MODULE_RANK],
    const_u0_at_gu: CircuitExt2,
    const_z0_at_gu: CircuitExt2,
    const_z0_at_gp: CircuitExt2,
    const_lin_defect: CircuitExt2,
}

impl A1LinearMapsCircuit {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tb: &mut TraceBuilder<'_>,
        wcrt: &WeightCrtTable,
        matrices: &PublicMatrices,
        gamma_u: CircuitExt2,
        gamma_p: CircuitExt2,
        gamma_xor: CircuitExt2,
        eta_lin: CircuitExt2,
    ) -> Self {
        let one_c = CircuitExt2::one(tb);
        let zero_c = CircuitExt2::zero(tb);
        let mut gu_pows = [zero_c; RING_DEGREE];
        let mut gp_pows = [zero_c; RING_DEGREE];
        let mut gx_pows = [zero_c; RING_DEGREE];
        let mut gu_p = one_c;
        let mut gp_p = one_c;
        let mut gx_p = one_c;
        let mut gu_sum = zero_c;
        let mut gp_sum = zero_c;
        let mut gx_sum = zero_c;
        for k in 0..RING_DEGREE {
            gu_pows[k] = gu_p;
            gp_pows[k] = gp_p;
            gx_pows[k] = gx_p;
            gu_sum = CircuitExt2::add(tb, gu_sum, gu_p);
            gp_sum = CircuitExt2::add(tb, gp_sum, gp_p);
            gx_sum = CircuitExt2::add(tb, gx_sum, gx_p);
            gu_p = CircuitExt2::mul(tb, gu_p, gamma_u);
            gp_p = CircuitExt2::mul(tb, gp_p, gamma_p);
            gx_p = CircuitExt2::mul(tb, gx_p, gamma_xor);
        }
        let gu_mod = CircuitExt2::add(tb, gu_p, one_c);
        let gp_mod = CircuitExt2::add(tb, gp_p, one_c);

        let mut pub_cols: Vec<Vec<u64>> = Vec::with_capacity(MODULE_RANK * (1 + Z_S_RINGS));
        for row in 0..MODULE_RANK {
            let slice = &matrices.delta[row * RING_DEGREE..(row + 1) * RING_DEGREE];
            pub_cols.push(slice.iter().map(|c| c.to_canonical_u64()).collect());
        }
        for row in 0..MODULE_RANK {
            for col in 0..Z_S_RINGS {
                let poly = &matrices.a_0[row * Z_S_RINGS + col];
                pub_cols.push(poly.iter().map(|c| c.to_canonical_u64()).collect());
            }
        }
        let dots = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &gu_pows, &pub_cols);
        let delta_at_gu: [CircuitExt2; MODULE_RANK] = [dots[0], dots[1]];
        let mut a0_at_gu = [[zero_c; Z_S_RINGS]; MODULE_RANK];
        for row in 0..MODULE_RANK {
            for col in 0..Z_S_RINGS {
                a0_at_gu[row][col] = dots[MODULE_RANK + row * Z_S_RINGS + col];
            }
        }

        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off_re_plus_half = CircuitExt2::from_const(
            tb,
            Fp64Ext2::from_base((RANGE_R_E.neg_bound as u64) + QUANT_HALF_STEP),
        );
        let mut const_uh_lin = [zero_c; MODULE_RANK];
        for row in 0..MODULE_RANK {
            let mut sum_a0 = zero_c;
            for col in 0..Z_S_RINGS {
                sum_a0 = CircuitExt2::add(tb, sum_a0, a0_at_gu[row][col]);
            }
            let t0 = CircuitExt2::mul_scalar(tb, sum_a0, off_zs);
            let t1 = CircuitExt2::add(tb, t0, off_re_plus_half);
            let t2 = CircuitExt2::mul(tb, t1, gu_sum);
            const_uh_lin[row] = CircuitExt2::sub(tb, delta_at_gu[row], t2);
        }

        let off_u0 = tb.pub_const(F128::new(RANGE_U0_I.neg_bound as u64, 0));
        let off_z0 = tb.pub_const(F128::new((2 * RANGE_Q_0.neg_bound) as u64, 0)); // 32
        let const_u0_at_gu = CircuitExt2::mul_scalar(tb, gu_sum, off_u0);
        let const_z0_at_gu = CircuitExt2::mul_scalar(tb, gu_sum, off_z0);
        let const_z0_at_gp = CircuitExt2::mul_scalar(tb, gp_sum, off_z0);

        // Constant defects for linear checks:
        // - eta^1: -1 (slot_valid == 1)
        // - eta^2: -256 (C_255 check)
        // - eta^{3+w} (w in 0..4): -3716 (seed_c_limbs[w] < p canonical check)
        let eta2 = CircuitExt2::mul(tb, eta_lin, eta_lin);
        let c256_w = tb.pub_const(F128::new(256, 0));
        let t_256 = CircuitExt2::mul_scalar(tb, eta2, c256_w);
        let mut defect_pos = CircuitExt2::add(tb, eta_lin, t_256);
        let mut p_eta = CircuitExt2::mul(tb, eta2, eta_lin);
        let mut sum_p_eta = p_eta;
        for _ in 1..4usize {
            p_eta = CircuitExt2::mul(tb, p_eta, eta_lin);
            sum_p_eta = CircuitExt2::add(tb, sum_p_eta, p_eta);
        }
        let canon_max_w = tb.pub_const(F128::new(SEED_C_CANON_SUM_MAX, 0));
        let t_canon = CircuitExt2::mul_scalar(tb, sum_p_eta, canon_max_w);
        defect_pos = CircuitExt2::add(tb, defect_pos, t_canon);
        let const_lin_defect = CircuitExt2::sub(tb, zero_c, defect_pos);

        Self {
            gu_pows,
            gp_pows,
            gx_pows,
            gp_sum,
            gx_sum,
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

/// Absorbs `session = b"LNPS-AKITA-AGG-DOM" (18 B) || N (8 B LE) || d_pub (32 B)` (`58 B`,
/// word-padded to `64 B` = `8` `u64` words) into `ks` using public-input wires `d_pub_w`.
fn absorb_session_public_bytes(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    n: usize,
    d_pub_w: [WireId; 2],
) {
    let n_bytes = (n as u64).to_le_bytes();
    let mut prefix24 = [0u8; 24];
    prefix24[0..18].copy_from_slice(b"LNPS-AKITA-AGG-DOM");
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

/// Complete Stage-B in-circuit verifier for the canonical Stage-A batch statement
/// (`verify_batch_statement`, `t = 24`, `K2 = 8`, `m_s = 16`, `nv_G = 17 + log2(N)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_stage_a_statement_circuit(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    ks: &mut KeccakSpongeCircuit,
    pp: &ClientPublicParams,
    matrices: &PublicMatrices,
    n_slots: usize,
    d_pub_w: [WireId; 2],
    matrix_seed_w: &[WireId; 4],
    commit_g_words: &[WireId],
    commit_g_len: usize,
    commit_v_words: &[WireId],
    commit_v_len: usize,
    proof_bytes: &[u8],
    pubs: &[PublicInputs],
) -> AkitaAggCircuitOutput {
    let (nv_g, nv_v) = batch_nv_gv(n_slots).expect("supported batch size");
    let log_n = n_slots.ilog2() as usize;
    assert_eq!(pubs.len(), n_slots);
    let pubs_opt = (tb.mode != BuildMode::VerifierShape).then_some(pubs);

    // 0. Bind session, matrix_seed, commit_g, commit_v
    absorb_session_public_bytes(tb, ks, n_slots, d_pub_w);
    ks.absorb_u64_wires(tb, matrix_seed_w);
    ks.absorb_padded_u64_wires(tb, commit_g_words, commit_g_len);
    ks.absorb_padded_u64_wires(tb, commit_v_words, commit_v_len);

    // 1. 3-wave non-chained Poseidon2-Q64 GKR (`t = 24, rate = 20, cap = 4`)
    let sponge_sched = FoldSpongeSchedule::build(&pp.circuit.seed_32b, &pp.fold.seed_32b);
    let sponge_out =
        verify_fold_sponge_gkr_circuit(tb, ks, proof_bytes, &sponge_sched, pubs_opt, log_n);
    tb.profile("1. FoldSponge 3-wave GKR");

    // 2. SpendCcs + q2_eval + Unified 4->1 Batched Product-Tree GKR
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
    tb.profile("2. SpendCcs + q2_eval + Batched ProdTree");

    // 2c. Native `digests` MLE Check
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

    // 3. `SC_A1`
    let zero_c = CircuitExt2::zero(tb);
    let one_c = CircuitExt2::one(tb);
    let two_c = CircuitExt2::from_const(tb, Fp64Ext2::from_base(2));

    let tau_a1 = ks.challenge_ext2(tb, log_n);
    let gamma_u = ks.challenge_ext2(tb, 1)[0];
    let gamma_p = ks.challenge_ext2(tb, 1)[0];
    let gamma_xor = ks.challenge_ext2(tb, 1)[0];
    let rho_a1 = ks.challenge_ext2(tb, 1)[0];
    let eta_lin = ks.challenge_ext2(tb, 1)[0];

    let maps = A1LinearMapsCircuit::new(tb, wcrt, matrices, gamma_u, gamma_p, gamma_xor, eta_lin);

    let mut running_a1 = zero_c;
    let mut r_slot_a1 = Vec::with_capacity(log_n);
    for _round in 0..log_n {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
        let e1 = CircuitExt2::sub(tb, running_a1, msg[0]);
        let ch = ks.challenge_ext2(tb, 1)[0];
        running_a1 = eval_deg3_from_grid_circuit(tb, &[msg[0], e1, msg[1], msg[2]], ch);
        r_slot_a1.push(ch);
    }

    let a1_term = ks.receive_ext2_group(tb, proof_bytes, 21);
    let rho2 = CircuitExt2::mul(tb, rho_a1, rho_a1);
    let rho3 = CircuitExt2::mul(tb, rho2, rho_a1);
    let rho4 = CircuitExt2::mul(tb, rho3, rho_a1);
    let rho5 = CircuitExt2::mul(tb, rho4, rho_a1);
    let ext_b2_sq = CircuitExt2::from_const(tb, Fp64Ext2::from_base(B2_SQ));

    let z0_gu = CircuitExt2::sub(tb, a1_term[4], maps.const_z0_at_gu);
    let z0_gp = CircuitExt2::sub(tb, a1_term[5], maps.const_z0_at_gp);
    let uh0 = {
        let s0 = CircuitExt2::add(tb, a1_term[0], maps.const_uh_lin[0]);
        let lhs0 = CircuitExt2::sub(tb, s0, a1_term[11]);
        let u0 = CircuitExt2::sub(tb, a1_term[2], maps.const_u0_at_gu);
        let u_diff = CircuitExt2::sub(tb, a1_term[13], u0);
        let rhs0 = CircuitExt2::mul(tb, u_diff, z0_gu);
        CircuitExt2::sub(tb, lhs0, rhs0)
    };
    let uh1 = {
        let s1 = CircuitExt2::add(tb, a1_term[1], maps.const_uh_lin[1]);
        let lhs1 = CircuitExt2::sub(tb, s1, a1_term[12]);
        let u1 = CircuitExt2::sub(tb, a1_term[3], maps.const_u0_at_gu);
        let u_diff = CircuitExt2::sub(tb, a1_term[14], u1);
        let rhs1 = CircuitExt2::mul(tb, u_diff, z0_gu);
        CircuitExt2::sub(tb, lhs1, rhs1)
    };
    let pz = {
        let h_gz = CircuitExt2::mul(tb, a1_term[18], a1_term[20]);
        let d = CircuitExt2::sub(tb, h_gz, a1_term[15]);
        let p = CircuitExt2::mul(tb, a1_term[16], z0_gp);
        CircuitExt2::sub(tb, d, p)
    };
    let lin = {
        let s = CircuitExt2::add(tb, a1_term[6], a1_term[17]);
        CircuitExt2::add(tb, s, maps.const_lin_defect)
    };
    let l2 = {
        let s = CircuitExt2::add(tb, a1_term[19], a1_term[10]);
        CircuitExt2::sub(tb, s, ext_b2_sq)
    };
    let fold255_xor = {
        // a1_term[7] - a1_term[8] - a1_term[9] * maps.gx_sum + 2 * a1_term[9] * a1_term[8]
        let diff78 = CircuitExt2::sub(tb, a1_term[7], a1_term[8]);
        let fgx = CircuitExt2::mul(tb, a1_term[9], maps.gx_sum);
        let d1 = CircuitExt2::sub(tb, diff78, fgx);
        let fs = CircuitExt2::mul(tb, a1_term[9], a1_term[8]);
        let two_fs = CircuitExt2::add(tb, fs, fs);
        CircuitExt2::add(tb, d1, two_fs)
    };
    let f_tot = {
        let r1 = CircuitExt2::mul(tb, rho_a1, uh1);
        let r2 = CircuitExt2::mul(tb, rho2, pz);
        let r3 = CircuitExt2::mul(tb, rho3, lin);
        let r4 = CircuitExt2::mul(tb, rho4, l2);
        let r5 = CircuitExt2::mul(tb, rho5, fold255_xor);
        let s01 = CircuitExt2::add(tb, uh0, r1);
        let s23 = CircuitExt2::add(tb, r2, r3);
        let s45 = CircuitExt2::add(tb, r4, r5);
        let s0123 = CircuitExt2::add(tb, s01, s23);
        CircuitExt2::add(tb, s0123, s45)
    };
    let eq_tau_a1 = eval_eq_circuit(tb, &tau_a1, &r_slot_a1);
    let lhs_a1 = CircuitExt2::mul(tb, eq_tau_a1, f_tot);
    CircuitExt2::assert_eq(tb, lhs_a1, running_a1);

    // 3a. `fold_algebra`
    let fold_alg_out = verify_fold_algebra_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &r_slot_a1,
        gamma_p,
        a1_term[18],
    );

    // 3b. `SC_GZ` (`4` deg-2 `col` rounds for `Z_S_RINGS = 16` + `log_n` deg-3 `slot` rounds)
    let (r_col_gz, r_slot_gz, gz_g_claim, gz_zs_claim) = {
        let col_rounds = Z_S_RINGS.ilog2() as usize;
        let mut running = a1_term[20];
        let mut r_col = Vec::with_capacity(col_rounds);
        for _round in 0..col_rounds {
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

    // 3c. `SC_L2` (`L2_LOCAL_VARS = 13` deg-2 rounds + `log_n` deg-3 rounds)
    let (r_lane_l2, r_ring_l2, r_slot_l2, l2_val_claim) = {
        let mut running = a1_term[19];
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
    tb.profile("3. SC_A1 + FoldAlg + SC_GZ + SC_L2");

    // 4. `FastBool` on `G` (`512` slices, `G_LOCAL_VARS = 17`)
    let beta_fill = ks.challenge_ext2(tb, 1)[0];
    let gamma_g_bind = ks.challenge_ext2(tb, 1)[0];

    let mut gp = one_c;
    let mut next_gg = |tb: &mut TraceBuilder<'_>| -> CircuitExt2 {
        gp = CircuitExt2::mul(tb, gp, gamma_g_bind);
        gp
    };
    let g_a1_scales: [CircuitExt2; 11] = std::array::from_fn(|_| next_gg(tb));
    let g_gz_scale = next_gg(tb);
    let g_l2_scale = next_gg(tb);
    let g_sponge_scales: Vec<CircuitExt2> = (0..sponge_out.g_claims.len())
        .map(|_| next_gg(tb))
        .collect();
    let g_fold_alg_scales: Vec<CircuitExt2> = (0..fold_alg_out.g_claims.len())
        .map(|_| next_gg(tb))
        .collect();

    let eq_col_gz = build_eq_table_circuit(tb, &r_col_gz);
    let eq_ring_l2 = build_eq_table_circuit(tb, &r_ring_l2);
    let eq_lane_l2 = build_eq_table_circuit(tb, &r_lane_l2);

    let gz_zs_raw_target = {
        // `eq_col_gz` covers all 16 entries `0..Z_S_RINGS`, so `sum_{col=0..16} eq_col_gz[col] == 1` identically!
        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off = CircuitExt2::mul_scalar(tb, maps.gp_sum, off_zs);
        CircuitExt2::add(tb, gz_zs_claim, off)
    };
    let l2_raw_target = {
        let mut sum_zs = zero_c;
        for r in 0..Z_S_RINGS {
            sum_zs = CircuitExt2::add(tb, sum_zs, eq_ring_l2[r]);
        }
        let mut sum_re = zero_c;
        for r in 0..MODULE_RANK {
            sum_re = CircuitExt2::add(tb, sum_re, eq_ring_l2[Z_S_RINGS + r]);
        }
        let off_zs = tb.pub_const(F128::new(RANGE_Z_S.neg_bound as u64, 0));
        let off_re = tb.pub_const(F128::new(RANGE_R_E.neg_bound as u64, 0));
        let t0 = CircuitExt2::mul_scalar(tb, sum_zs, off_zs);
        let t1 = CircuitExt2::mul_scalar(tb, sum_re, off_re);
        let off = CircuitExt2::add(tb, t0, t1);
        CircuitExt2::add(tb, l2_val_claim, off)
    };

    let mut target_lin_g = zero_c;
    for k in 0..11usize {
        let t = CircuitExt2::mul(tb, g_a1_scales[k], a1_term[k]);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }
    let t_gz = CircuitExt2::mul(tb, g_gz_scale, gz_zs_raw_target);
    let t_l2 = CircuitExt2::mul(tb, g_l2_scale, l2_raw_target);
    target_lin_g = CircuitExt2::add(tb, target_lin_g, t_gz);
    target_lin_g = CircuitExt2::add(tb, target_lin_g, t_l2);
    for (gc, &sc) in sponge_out.g_claims.iter().zip(&g_sponge_scales) {
        let tgt = match gc {
            SpongeGClaim::SeqSqueeze { target, .. } | SpongeGClaim::U1Derived { target, .. } => {
                *target
            }
        };
        let t = CircuitExt2::mul(tb, sc, tgt);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }
    for (fc, &sc) in fold_alg_out.g_claims.iter().zip(&g_fold_alg_scales) {
        let t = CircuitExt2::mul(tb, sc, fc.target);
        target_lin_g = CircuitExt2::add(tb, target_lin_g, t);
    }

    let mut eta_pows = [one_c; 7];
    for i in 1..7usize {
        eta_pows[i] = CircuitExt2::mul(tb, eta_pows[i - 1], eta_lin);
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
            let r_local = &r_g_lsb[0..G_LOCAL_VARS];
            let r_slot = &r_g_lsb[G_LOCAL_VARS..nv_g];
            let r_lane = &r_local[0..G_LANE_VARS];
            let r_slice = &r_local[G_LANE_VARS..G_LOCAL_VARS];

            let eq_lane = build_eq_table_circuit(tb, r_lane);
            let eq_slice = build_eq_table_circuit(tb, r_slice);

            // 1. Filler indicator `P_F(r_local)`
            let fill_term = {
                let mut sum_sf_fill = zero_c;
                for &e in &eq_lane[LANE_SEED_C_CANON_END..G_LANES] {
                    sum_sf_fill = CircuitExt2::add(tb, sum_sf_fill, e);
                }
                let t_sf = CircuitExt2::mul(tb, eq_slice[SLICE_SLACK_FLAGS], sum_sf_fill);
                let mut s_fill = zero_c;
                for &e in &eq_slice[SLICE_FILLER_START..G_SLICES] {
                    s_fill = CircuitExt2::add(tb, s_fill, e);
                }
                let fill_ind = CircuitExt2::add(tb, t_sf, s_fill);
                CircuitExt2::mul(tb, beta_fill, fill_ind)
            };

            // 2. Shared lane inner products
            let mut lane_dot_gu = zero_c;
            let mut lane_dot_gp = zero_c;
            let mut lane_dot_gx = zero_c;
            let mut lane_dot_l2 = zero_c;
            for l in 0..RING_DEGREE {
                let t_gu = CircuitExt2::mul(tb, maps.gu_pows[l], eq_lane[l]);
                lane_dot_gu = CircuitExt2::add(tb, lane_dot_gu, t_gu);
                let t_gp = CircuitExt2::mul(tb, maps.gp_pows[l], eq_lane[l]);
                lane_dot_gp = CircuitExt2::add(tb, lane_dot_gp, t_gp);
                let t_gx = CircuitExt2::mul(tb, maps.gx_pows[l], eq_lane[l]);
                lane_dot_gx = CircuitExt2::add(tb, lane_dot_gx, t_gx);
                let t_l2 = CircuitExt2::mul(tb, eq_lane_l2[l], eq_lane[l]);
                lane_dot_l2 = CircuitExt2::add(tb, lane_dot_l2, t_l2);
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

            let zs_slice_sum: [CircuitExt2; Z_S_RINGS] = std::array::from_fn(|col| {
                let mut acc = zero_c;
                for plane in 0..19 {
                    let wp = tb.pub_const(F128::new(RANGE_Z_S.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(
                        tb,
                        eq_slice[SLICE_Z_S_START + col * 19 + plane],
                        wp,
                    );
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });
            let re_slice_sum: [CircuitExt2; MODULE_RANK] = std::array::from_fn(|row| {
                let mut acc = zero_c;
                for plane in 0..20 {
                    let wp = tb.pub_const(F128::new(RANGE_R_E.unsigned.bit_weight(plane), 0));
                    let t = CircuitExt2::mul_scalar(
                        tb,
                        eq_slice[SLICE_R_E_START + row * 20 + plane],
                        wp,
                    );
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            });
            let u0_slice_sum: [CircuitExt2; MODULE_RANK] = std::array::from_fn(|row| {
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

            // 3a. `a1` batch (`11` `G`-linear claims)
            let loc_a1 = {
                let mut gu_slice_acc = zero_c;
                for col in 0..Z_S_RINGS {
                    let c0 = CircuitExt2::mul(tb, g_a1_scales[0], maps.a0_at_gu[0][col]);
                    let c1 = CircuitExt2::mul(tb, g_a1_scales[1], maps.a0_at_gu[1][col]);
                    let coeff = CircuitExt2::add(tb, c0, c1);
                    let t = CircuitExt2::mul(tb, coeff, zs_slice_sum[col]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                for row in 0..MODULE_RANK {
                    let t = CircuitExt2::mul(tb, g_a1_scales[row], re_slice_sum[row]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                for row in 0..MODULE_RANK {
                    let t = CircuitExt2::mul(tb, g_a1_scales[2 + row], u0_slice_sum[row]);
                    gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t);
                }
                // `raw_z0 = 2 * raw_q0 + c_i`
                let mut q0_sum = zero_c;
                for plane in 0..5usize {
                    let wp = tb.pub_const(F128::new(2 * RANGE_Q_0.unsigned.bit_weight(plane), 0));
                    let t =
                        CircuitExt2::mul_scalar(tb, eq_slice[SLICE_Q_0_START + plane], wp);
                    q0_sum = CircuitExt2::add(tb, q0_sum, t);
                }
                let z0_slice_sum = CircuitExt2::add(tb, q0_sum, eq_slice[SLICE_C_START]);
                let t_z0_gu = CircuitExt2::mul(tb, g_a1_scales[4], z0_slice_sum);
                gu_slice_acc = CircuitExt2::add(tb, gu_slice_acc, t_z0_gu);

                let term_gu = CircuitExt2::mul(tb, gu_slice_acc, lane_dot_gu);
                let t_z0_gp_s = CircuitExt2::mul(tb, g_a1_scales[5], z0_slice_sum);
                let term_gp = CircuitExt2::mul(tb, t_z0_gp_s, lane_dot_gp);
                let mut acc = CircuitExt2::add(tb, term_gu, term_gp);

                let g6 = g_a1_scales[6];
                let w_sv = CircuitExt2::mul(tb, g6, eta_pows[1]);
                let w_c255 = CircuitExt2::mul(tb, g6, eta_pows[2]);

                // `SLICE_C_START` contributions: C_255 (`2 * sum_l eq_lane[l] + eq_lane[255] = 2 + eq_lane[255]`)
                // and `c_at_gx` (`g_a1_scales[7] * lane_dot_gx`)
                {
                    let c255_lane = CircuitExt2::add(tb, two_c, eq_lane[255]);
                    let t_c255 = CircuitExt2::mul(tb, w_c255, c255_lane);
                    let t_cgx = CircuitExt2::mul(tb, g_a1_scales[7], lane_dot_gx);
                    let s_c = CircuitExt2::add(tb, t_c255, t_cgx);
                    let term_c = CircuitExt2::mul(tb, eq_slice[SLICE_C_START], s_c);
                    acc = CircuitExt2::add(tb, acc, term_c);
                }

                // `SLICE_SEED_C` contributions: canonical `seed_c < p` (`eta^{3+w}`) + `seed_at_gx` (`g_a1_scales[8]`)
                // and `SLICE_SLACK_FLAGS` contributions (`slot_valid`, `c255_slack`, `seed_c_canon_slack`, `flip`, `l2_slack`)
                let mut seed_lane_acc = CircuitExt2::mul(tb, g_a1_scales[8], lane_dot_gx);
                let mut sf_lane_acc = CircuitExt2::mul(tb, w_sv, eq_lane[LANE_SLOT_VALID]);

                // `c255_slack` on `SLICE_SLACK_FLAGS`
                {
                    let mut c255_sl = zero_c;
                    for b in 0..RANGE_C255_SLACK.num_bits() {
                        let wp = tb.pub_const(F128::new(RANGE_C255_SLACK.bit_weight(b), 0));
                        let t =
                            CircuitExt2::mul_scalar(tb, eq_lane[LANE_C255_SLACK_START + b], wp);
                        c255_sl = CircuitExt2::add(tb, c255_sl, t);
                    }
                    let t_c255_sl = CircuitExt2::mul(tb, w_c255, c255_sl);
                    sf_lane_acc = CircuitExt2::add(tb, sf_lane_acc, t_c255_sl);
                }

                // `seed_c` canonical checks (`w in 0..4`)
                let c64_w = tb.pub_const(F128::new(64, 0));
                for w in 0..4usize {
                    let w_can = CircuitExt2::mul(tb, g6, eta_pows[3 + w]);
                    let limb_base = w * 64;
                    let mut lo_dot = zero_c;
                    for b in 0..6usize {
                        let wp = tb.pub_const(F128::new(1u64 << b, 0));
                        let t = CircuitExt2::mul_scalar(tb, eq_lane[limb_base + b], wp);
                        lo_dot = CircuitExt2::add(tb, lo_dot, t);
                    }
                    let mut hi_sum = zero_c;
                    for b in 6..64usize {
                        hi_sum = CircuitExt2::add(tb, hi_sum, eq_lane[limb_base + b]);
                    }
                    let hi_dot = CircuitExt2::mul_scalar(tb, hi_sum, c64_w);
                    let limb_dot = CircuitExt2::add(tb, lo_dot, hi_dot);
                    let t_limb = CircuitExt2::mul(tb, w_can, limb_dot);
                    seed_lane_acc = CircuitExt2::add(tb, seed_lane_acc, t_limb);

                    let slack_base = LANE_SEED_C_CANON_START + w * LANE_SEED_C_CANON_BITS;
                    let mut sl_dot = zero_c;
                    for b in 0..RANGE_SEED_C_CANON.num_bits() {
                        let wp = tb.pub_const(F128::new(RANGE_SEED_C_CANON.bit_weight(b), 0));
                        let t = CircuitExt2::mul_scalar(tb, eq_lane[slack_base + b], wp);
                        sl_dot = CircuitExt2::add(tb, sl_dot, t);
                    }
                    let t_sl = CircuitExt2::mul(tb, w_can, sl_dot);
                    sf_lane_acc = CircuitExt2::add(tb, sf_lane_acc, t_sl);
                }

                // `flip` and `l2_slack` on `SLICE_SLACK_FLAGS`
                {
                    let t_flip = CircuitExt2::mul(tb, g_a1_scales[9], eq_lane[LANE_FOLD255_FLIP]);
                    sf_lane_acc = CircuitExt2::add(tb, sf_lane_acc, t_flip);

                    let mut l2_lane = zero_c;
                    for b in 0..45usize {
                        let wp = tb.pub_const(F128::new(RANGE_L2_SLACK.bit_weight(b) as u64, 0));
                        let t = CircuitExt2::mul_scalar(tb, eq_lane[b], wp);
                        l2_lane = CircuitExt2::add(tb, l2_lane, t);
                    }
                    let t_l2 = CircuitExt2::mul(tb, g_a1_scales[10], l2_lane);
                    sf_lane_acc = CircuitExt2::add(tb, sf_lane_acc, t_l2);
                }

                let term_seed = CircuitExt2::mul(tb, eq_slice[SLICE_SEED_C], seed_lane_acc);
                let term_sf = CircuitExt2::mul(tb, eq_slice[SLICE_SLACK_FLAGS], sf_lane_acc);
                let s_tail = CircuitExt2::add(tb, term_seed, term_sf);
                CircuitExt2::add(tb, acc, s_tail)
            };

            // 3b. `gz` batch (`Z_S_RINGS = 16`)
            let loc_gz = {
                let mut acc = zero_c;
                for col in 0..Z_S_RINGS {
                    let t = CircuitExt2::mul(tb, eq_col_gz[col], zs_slice_sum[col]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                let t1 = CircuitExt2::mul(tb, acc, lane_dot_gp);
                CircuitExt2::mul(tb, g_gz_scale, t1)
            };

            // 3c. `l2` batch (`16 + 2 = 18` rings)
            let loc_l2 = {
                let mut acc = zero_c;
                for col in 0..Z_S_RINGS {
                    let t = CircuitExt2::mul(tb, eq_ring_l2[col], zs_slice_sum[col]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                for row in 0..MODULE_RANK {
                    let t =
                        CircuitExt2::mul(tb, eq_ring_l2[Z_S_RINGS + row], re_slice_sum[row]);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                let t1 = CircuitExt2::mul(tb, acc, lane_dot_l2);
                CircuitExt2::mul(tb, g_l2_scale, t1)
            };

            let eq_sa1 = eval_eq_circuit(tb, &r_slot_a1, r_slot);
            let eq_sgz = eval_eq_circuit(tb, &r_slot_gz, r_slot);
            let eq_sl2 = eval_eq_circuit(tb, &r_slot_l2, r_slot);

            let ba1 = CircuitExt2::mul(tb, eq_sa1, loc_a1);
            let bgz = CircuitExt2::mul(tb, eq_sgz, loc_gz);
            let bl2 = CircuitExt2::mul(tb, eq_sl2, loc_l2);

            let s_b1 = CircuitExt2::add(tb, ba1, bgz);
            let mut bind_term = CircuitExt2::add(tb, s_b1, bl2);

            // 3d. `FoldSponge` `G` claims (`SeqSqueeze` + `U1Derived`)
            for (gc, &sc) in sponge_out.g_claims.iter().zip(&g_sponge_scales) {
                let (sp, loc_g) = match gc {
                    SpongeGClaim::SeqSqueeze {
                        slot_pt,
                        rho_limb_weights,
                        seed_c_limb_weights,
                        ..
                    } => {
                        let mut acc = zero_c;
                        for ds in 0..9usize {
                            let mut sl_dot = zero_c;
                            for w in 0..4usize {
                                let t = CircuitExt2::mul(
                                    tb,
                                    rho_limb_weights[ds * 4 + w],
                                    lane_dot_word_pow2[w],
                                );
                                sl_dot = CircuitExt2::add(tb, sl_dot, t);
                            }
                            let ts =
                                CircuitExt2::mul(tb, eq_slice[SLICE_RHO_BITS_START + ds], sl_dot);
                            acc = CircuitExt2::add(tb, acc, ts);
                        }
                        let mut seed_dot = zero_c;
                        for w in 0..4usize {
                            let t = CircuitExt2::mul(
                                tb,
                                seed_c_limb_weights[w],
                                lane_dot_word_pow2[w],
                            );
                            seed_dot = CircuitExt2::add(tb, seed_dot, t);
                        }
                        let t_seed = CircuitExt2::mul(tb, eq_slice[SLICE_SEED_C], seed_dot);
                        (slot_pt, CircuitExt2::add(tb, acc, t_seed))
                    }
                    SpongeGClaim::U1Derived {
                        slot_pt, entries, ..
                    } => {
                        let mut ring_acc = [zero_c; MODULE_RANK];
                        for &(idx, coeff) in entries {
                            let ring = idx / RING_DEGREE;
                            let lane = idx % RING_DEGREE;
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

            // 3e. `FoldAlgebra` `G` claims (`SC_FOLD_S64` `rho_bits` in `SLICE_RHO_BITS_START..+9`)
            for (fc, &sc) in fold_alg_out.g_claims.iter().zip(&g_fold_alg_scales) {
                let mut slice_dots = [zero_c; 9];
                for k in 0..K_TOTAL_RHOS {
                    let ek = fc.eq_k[k];
                    for j in 0..SUBRING_DEGREE {
                        let w = CircuitExt2::mul(tb, ek, fc.eq_j[j]);
                        let pos = k * 192 + 3 * j;
                        let ds0 = pos >> 8;
                        let l0 = pos & 255;
                        if l0 <= 253 {
                            let e01 = CircuitExt2::add(tb, eq_lane[l0], eq_lane[l0 + 1]);
                            let two_e2 = CircuitExt2::add(tb, eq_lane[l0 + 2], eq_lane[l0 + 2]);
                            let e_trip = CircuitExt2::add(tb, e01, two_e2);
                            let t = CircuitExt2::mul(tb, w, e_trip);
                            slice_dots[ds0] = CircuitExt2::add(tb, slice_dots[ds0], t);
                        } else {
                            let two_w = CircuitExt2::add(tb, w, w);
                            let weights_3 = [w, w, two_w];
                            for (b, &wb) in weights_3.iter().enumerate() {
                                let p = pos + b;
                                let ds = p >> 8;
                                let ln = p & 255;
                                let t = CircuitExt2::mul(tb, wb, eq_lane[ln]);
                                slice_dots[ds] = CircuitExt2::add(tb, slice_dots[ds], t);
                            }
                        }
                    }
                }
                let mut loc_g = zero_c;
                for ds in 0..9usize {
                    let t = CircuitExt2::mul(
                        tb,
                        eq_slice[SLICE_RHO_BITS_START + ds],
                        slice_dots[ds],
                    );
                    loc_g = CircuitExt2::add(tb, loc_g, t);
                }
                let eq_sp = eval_eq_circuit(tb, &fc.slot_pt, r_slot);
                let sc_eq = CircuitExt2::mul(tb, sc, eq_sp);
                let term = CircuitExt2::mul(tb, sc_eq, loc_g);
                bind_term = CircuitExt2::add(tb, bind_term, term);
            }

            CircuitExt2::add(tb, fill_term, bind_term)
        },
    );
    tb.profile("4. FastBool + G bindings");

    // 5. `SC_V`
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

    // 5.0: `a1` V claim target (evaluated in closed form via `eq_v_hi ⊗ eq_v_lo` below,
    // saving ~5,900 `Fp64Ext2Mul` rows vs expanding all 3,072 cells!)
    let t_a1 = {
        let mut acc = zero_c;
        for k in 0..7usize {
            let t = CircuitExt2::mul(tb, v_a1_scales[k], a1_term[11 + k]);
            acc = CircuitExt2::add(tb, acc, t);
        }
        acc
    };

    let mut all_v_claims: Vec<(CircuitExt2, SpongeVClaim)> = Vec::with_capacity(
        2 + sponge_out.v_claims.len() + ccs_out.v_claims.len() + fold_alg_out.v_claims.len(),
    );

    // 5.1: `gz` V claim (`V_OFF_EQ2_RING + 2 * col`)
    {
        let mut entries = Vec::with_capacity(Z_S_RINGS * 2);
        for col in 0..Z_S_RINGS {
            push_v_ext2_entry(tb, &mut entries, V_OFF_EQ2_RING + 2 * col, eq_col_gz[col]);
        }
        all_v_claims.push((
            v_gz_scale,
            SpongeVClaim::Sparse(SparseVClaim {
                slot_pt: r_slot_gz,
                entries,
                target: gz_g_claim,
            }),
        ));
    }

    // 5.2: `digests` V claim (`V_OFF_DIGESTS + k`)
    {
        let entries: Vec<(usize, CircuitExt2)> =
            (0..70usize).map(|k| (V_OFF_DIGESTS + k, eq_dig_idx[k])).collect();
        all_v_claims.push((
            v_dig_scale,
            SpongeVClaim::Sparse(SparseVClaim {
                slot_pt: r_dig_slot,
                entries,
                target: v_dig_claim,
            }),
        ));
    }

    for claim in sponge_out.v_claims {
        let sc = next_gv(tb);
        all_v_claims.push((sc, claim));
    }
    for claim in ccs_out
        .v_claims
        .into_iter()
        .chain(fold_alg_out.v_claims.into_iter())
    {
        let sc = next_gv(tb);
        all_v_claims.push((sc, SpongeVClaim::Sparse(claim)));
    }

    let mut target_v = t_a1;
    for (sc, cl) in &all_v_claims {
        let cl_target = match cl {
            SpongeVClaim::Sparse(s) => s.target,
            SpongeVClaim::Factored { target, .. } => *target,
        };
        let t = CircuitExt2::mul(tb, *sc, cl_target);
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

    let get_eq_v = |tb: &mut TraceBuilder<'_>,
                    cache: &mut [Option<CircuitExt2>],
                    cell: usize|
     -> CircuitExt2 {
        match cache[cell] {
            Some(v) => v,
            None => {
                let v = CircuitExt2::mul(tb, eq_v_hi[cell >> 8], eq_v_lo[cell & 255]);
                cache[cell] = Some(v);
                v
            }
        }
    };

    // 5.0 closed-form `a1` `W_V(v_point)` contribution:
    // Every `U_DERIVED`, `U_QUANT`, `Q_USEHINT`, `P_S`, `P_Y`, `Q_TRANSPORT` starts at `54 mod 256`!
    let mut w_v_at_pt = {
        const A1_MOD256: usize = 54;
        debug_assert_eq!(V_OFF_U_DERIVED & 255, A1_MOD256);
        debug_assert_eq!(V_OFF_U_QUANT & 255, A1_MOD256);
        debug_assert_eq!(V_OFF_Q_USEHINT & 255, A1_MOD256);
        debug_assert_eq!(V_OFF_P_S & 255, A1_MOD256);
        debug_assert_eq!(V_OFF_P_Y & 255, A1_MOD256);
        debug_assert_eq!(V_OFF_Q_TRANSPORT & 255, A1_MOD256);

        let mut dot_gu_0 = zero_c;
        for k in 0..(256 - A1_MOD256) {
            let t = CircuitExt2::mul(tb, maps.gu_pows[k], eq_v_lo[A1_MOD256 + k]);
            dot_gu_0 = CircuitExt2::add(tb, dot_gu_0, t);
        }
        let mut dot_gu_1 = zero_c;
        for k in (256 - A1_MOD256)..RING_DEGREE {
            let t = CircuitExt2::mul(tb, maps.gu_pows[k], eq_v_lo[k - (256 - A1_MOD256)]);
            dot_gu_1 = CircuitExt2::add(tb, dot_gu_1, t);
        }
        let eval_gu_block = |tb: &mut TraceBuilder<'_>, base: usize| -> CircuitExt2 {
            let hi = base >> 8;
            let p0 = CircuitExt2::mul(tb, eq_v_hi[hi], dot_gu_0);
            let p1 = CircuitExt2::mul(tb, eq_v_hi[hi + 1], dot_gu_1);
            CircuitExt2::add(tb, p0, p1)
        };

        let mul_i_ext = |tb: &mut TraceBuilder<'_>, a: CircuitExt2| -> CircuitExt2 {
            let two_c1 = tb.emit_add_sub(a.c1, a.c1, false);
            CircuitExt2 {
                c0: two_c1,
                c1: a.c0,
            }
        };
        let mut dot_gp_0 = zero_c;
        let mut dot_gp_1 = zero_c;
        let mut dot_gp_2 = zero_c;
        for k in 0..RING_DEGREE {
            let off = A1_MOD256 + 2 * k;
            let lo = off & 255;
            let e_i = mul_i_ext(tb, eq_v_lo[lo + 1]);
            let e_pair = CircuitExt2::add(tb, eq_v_lo[lo], e_i);
            let t = CircuitExt2::mul(tb, maps.gp_pows[k], e_pair);
            match off >> 8 {
                0 => dot_gp_0 = CircuitExt2::add(tb, dot_gp_0, t),
                1 => dot_gp_1 = CircuitExt2::add(tb, dot_gp_1, t),
                _ => dot_gp_2 = CircuitExt2::add(tb, dot_gp_2, t),
            }
        }
        let eval_gp_block = |tb: &mut TraceBuilder<'_>, base: usize| -> CircuitExt2 {
            let hi = base >> 8;
            let p0 = CircuitExt2::mul(tb, eq_v_hi[hi], dot_gp_0);
            let p1 = CircuitExt2::mul(tb, eq_v_hi[hi + 1], dot_gp_1);
            let p2 = CircuitExt2::mul(tb, eq_v_hi[hi + 2], dot_gp_2);
            let s01 = CircuitExt2::add(tb, p0, p1);
            CircuitExt2::add(tb, s01, p2)
        };

        let step_gamma_w = tb.pub_const(F128::new(QUANT_STEP_GAMMA, 0));
        let mut dot_a1 = zero_c;
        for row in 0..MODULE_RANK {
            let sc_q = CircuitExt2::mul(tb, v_a1_scales[row], maps.gu_mod);
            let sc_u = CircuitExt2::mul_scalar(tb, v_a1_scales[row], step_gamma_w);
            let b_q = eval_gu_block(tb, V_OFF_Q_USEHINT + row * RING_DEGREE);
            let tq = CircuitExt2::mul(tb, sc_q, b_q);
            let b_u = eval_gu_block(tb, V_OFF_U_QUANT + row * RING_DEGREE);
            let tu = CircuitExt2::mul(tb, sc_u, b_u);
            let b_d = eval_gu_block(tb, V_OFF_U_DERIVED + row * RING_DEGREE);
            let td = CircuitExt2::mul(tb, v_a1_scales[2 + row], b_d);
            let s0 = CircuitExt2::add(tb, tq, tu);
            let s1 = CircuitExt2::add(tb, s0, td);
            dot_a1 = CircuitExt2::add(tb, dot_a1, s1);
        }
        let s4_mod = CircuitExt2::mul(tb, v_a1_scales[4], maps.gp_mod);
        let b_py = eval_gp_block(tb, V_OFF_P_Y);
        let t_py = CircuitExt2::mul(tb, v_a1_scales[4], b_py);
        let b_qt = eval_gp_block(tb, V_OFF_Q_TRANSPORT);
        let t_qt = CircuitExt2::mul(tb, s4_mod, b_qt);
        let b_ps = eval_gp_block(tb, V_OFF_P_S);
        let t_ps = CircuitExt2::mul(tb, v_a1_scales[5], b_ps);
        let s_p0 = CircuitExt2::add(tb, t_py, t_qt);
        let s_p1 = CircuitExt2::add(tb, s_p0, t_ps);
        dot_a1 = CircuitExt2::add(tb, dot_a1, s_p1);

        let ps0_e = {
            let e0 = get_eq_v(tb, &mut eq_v_cache, V_OFF_P_S);
            let e1_raw = get_eq_v(tb, &mut eq_v_cache, V_OFF_P_S + 1);
            let e1 = mul_i_ext(tb, e1_raw);
            CircuitExt2::add(tb, e0, e1)
        };
        let vf_e = {
            let e0 = get_eq_v(tb, &mut eq_v_cache, V_OFF_V_FINAL);
            let e1_raw = get_eq_v(tb, &mut eq_v_cache, V_OFF_V_FINAL + 1);
            let e1 = mul_i_ext(tb, e1_raw);
            CircuitExt2::add(tb, e0, e1)
        };
        let diff_v6 = CircuitExt2::sub(tb, ps0_e, vf_e);
        let t_v6 = CircuitExt2::mul(tb, v_a1_scales[6], diff_v6);
        dot_a1 = CircuitExt2::add(tb, dot_a1, t_v6);

        let eq_s = eval_eq_circuit(tb, &r_slot_a1, v_slot_pt);
        CircuitExt2::mul(tb, eq_s, dot_a1)
    };

    for (sc, cl) in &all_v_claims {
        let (slot_pt, dot) = match cl {
            SpongeVClaim::Sparse(s) => {
                let mut dot = zero_c;
                for &(cell, w) in &s.entries {
                    let eq_c = get_eq_v(tb, &mut eq_v_cache, cell);
                    let t = CircuitExt2::mul(tb, w, eq_c);
                    dot = CircuitExt2::add(tb, dot, t);
                }
                (&s.slot_pt, dot)
            }
            SpongeVClaim::Factored {
                slot_pt,
                lane_groups,
                extra,
                ..
            } => {
                let mut dot = zero_c;
                for (lw, pairs) in lane_groups {
                    let mut lane_dot = zero_c;
                    for &(cell, ep) in pairs {
                        let eq_c = get_eq_v(tb, &mut eq_v_cache, cell);
                        let t = CircuitExt2::mul(tb, ep, eq_c);
                        lane_dot = CircuitExt2::add(tb, lane_dot, t);
                    }
                    let lt = CircuitExt2::mul(tb, *lw, lane_dot);
                    dot = CircuitExt2::add(tb, dot, lt);
                }
                for &(cell, w) in extra {
                    let eq_c = get_eq_v(tb, &mut eq_v_cache, cell);
                    let t = CircuitExt2::mul(tb, w, eq_c);
                    dot = CircuitExt2::add(tb, dot, t);
                }
                (slot_pt, dot)
            }
        };
        let eq_s = eval_eq_circuit(tb, slot_pt, v_slot_pt);
        let sc_eq_s = CircuitExt2::mul(tb, *sc, eq_s);
        let term = CircuitExt2::mul(tb, sc_eq_s, dot);
        w_v_at_pt = CircuitExt2::add(tb, w_v_at_pt, term);
    }
    let lhs_v = CircuitExt2::mul(tb, w_v_at_pt, v_eval);
    CircuitExt2::assert_eq(tb, lhs_v, running_v);

    let pub_bindings = FlockLnpsPublicBindings {
        sponge_pub_bindings: sponge_out.pub_bindings,
        ccs_fee_binding: ccs_out.fee_binding,
        setup_mle_binding: None,
    };

    AkitaAggCircuitOutput {
        g_point_lsb: fast_bool.g_point_lsb.clone(),
        g_negated_eval: fast_bool.g_negated,
        v_point_lsb,
        v_eval,
        fast_bool,
        pub_bindings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedFlockLnps, debug_check_wiring_values, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables};
    use lnps_batch_statement::config::AggExtField;
    use lnps_batch_statement::layout::{build_session, compute_d_pub};
    use lnps_batch_statement::statement::{
        ClientSlotWitness, PackedBatchWitness, prove_batch_statement, verify_batch_statement,
    };
    use lnps_wire::DUMMY_NOOP_PUB;

    fn jolt_to_ext2(v: AggExtField) -> Fp64Ext2 {
        Fp64Ext2::new(v.c0().to_canonical_u64(), v.c1().to_canonical_u64())
    }

    #[test]
    fn test_stage_a_complete_statement_circuit_n64_e2e_and_fault_injection() {
        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        let n = 64usize;
        let pp = ClientPublicParams::from_seed([0x42u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);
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
        .expect("ClientSlotWitness real dummy");
        let slots: Vec<ClientSlotWitness> = (0..n).map(|_| base_slot.clone()).collect();
        let pubs: Vec<PublicInputs> = slots.iter().map(|s| s.pub_inputs).collect();
        let witness = PackedBatchWitness::pack(&pp, slots).expect("pack PackedBatchWitness");
        let digests = witness.digests();
        let d_pub = compute_d_pub(&pubs);
        let session = build_session(n, &d_pub);

        let commit_g = b"stage-b-e2e-commit-g-payload!!!!";
        let commit_v = b"stage-b-e2e-commit-v-payload!!!!";

        let mut p_ch = akita_transcript::new_prover_channel(&session);
        let (stmt_proof, p_open) =
            prove_batch_statement(&mut p_ch, &pp, &matrices, &witness, commit_g, commit_v)
                .expect("prove Stage-A batch statement");
        let proof_bytes = p_ch.narg_string().to_vec();

        let mut v_ch = akita_transcript::new_verifier_channel(&session, &proof_bytes);
        let v_open = verify_batch_statement(
            &mut v_ch,
            &pp,
            &matrices,
            &pubs,
            commit_g,
            commit_v,
            &stmt_proof,
        )
        .expect("native verify Stage-A batch statement");
        akita_transcript::check_channel(&mut v_ch).expect("channel EOF");
        v_open
            .digests_check
            .verify_native(&pubs, &digests)
            .expect("native digests check");
        assert_eq!(p_open, v_open);

        let build = |bytes: &[u8], mode: BuildMode| {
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

            let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, &session);
            let out = verify_stage_a_statement_circuit(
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
                &pubs,
            );
            ks.check_eof(bytes);

            let exp_g = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.g_negated_eval));
            CircuitExt2::assert_eq(&mut tb, out.g_negated_eval, exp_g);
            let exp_v = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.v_eval));
            CircuitExt2::assert_eq(&mut tb, out.v_eval, exp_v);
            assert!(
                out.pub_bindings.verify_against_pubs(&pubs),
                "FlockLnpsPublicBindings (sponge PubWords + CCS fee) must verify against pubs!"
            );
            tb.finish(n, Vec::new())
        };

        let honest = build(&proof_bytes, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedFlockLnps::compile(&tables, honest);
        eprintln!(
            "[Stage-A COMPLETE Statement Circuit N=64 (3-wave P2-GKR + Batched ProdTree + SC_A1/FoldAlg/GZ/L2 + FastBool + SC_V)] \
             dense_words={} ({:.2}M) dense_m={} blake3={} ternary64={} ext2_mul={} keccaks={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.blake3_rows.len(),
            prepared.trace.fast_bool_ternary64_rows.len(),
            prepared.trace.ext2_mul_rows.len(),
            prepared.trace.keccak_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest Stage-A Statement Flock proof must verify");

        // Fault injection 1: forged 3-wave Poseidon2-GKR byte -> MUST REJECT!
        let mut bad_p2_bytes = proof_bytes.clone();
        bad_p2_bytes[64] ^= 1;
        let bad_p2 = build(&bad_p2_bytes, BuildMode::Lenient);
        assert!(bad_p2.violations > 0, "forged Poseidon2-GKR must violate circuit");
        let bad_p2_prep = PreparedFlockLnps::compile(&tables, bad_p2);
        let (bad_p2_bundle, _) = prove_cpu(&tables, &bad_p2_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_p2_bundle).is_err(),
            "forged Poseidon2-GKR proof was accepted!"
        );

        // Fault injection 2: forged SC_V final v_eval -> MUST REJECT!
        let mut bad_v_bytes = proof_bytes.clone();
        let last = bad_v_bytes.len() - 16;
        bad_v_bytes[last] ^= 1;
        let bad_v = build(&bad_v_bytes, BuildMode::Lenient);
        assert!(bad_v.violations > 0, "forged SC_V v_eval must violate circuit");
        let bad_v_prep = PreparedFlockLnps::compile(&tables, bad_v);
        let (bad_v_bundle, _) = prove_cpu(&tables, &bad_v_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_v_bundle).is_err(),
            "forged SC_V proof was accepted!"
        );
    }

    #[test]
    #[ignore = "N=65,536 geometry: run explicitly"]
    fn test_stage_a_n65536_geometry_json() {
        use crate::akita_verifier_circuit::verify_akita_groups_proof_circuit;
        use akita_config::TrustedScheduleCatalog;
        use akita_params::{ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest};
        use akita_serialization::{AkitaSerialize, Compress};
        use akita_types::{Commitment, CommittedGroup, RingVec};
        use lnps_batch_statement::config::{
            AggBaseField, AggFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
        };
        use lnps_akita_agg::AkitaAggProver;
        use jolt_field::Zero;

        let n_slots = 65_536usize;
        let (nv_g, nv_v) = batch_nv_gv(n_slots).expect("batch_nv_gv(65536)");
        assert_eq!((nv_g, nv_v), (33, 30));

        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();
        let prover = AkitaAggProver::from_pinned_catalog(nv_g)
            .expect("AkitaAggProver::from_pinned_catalog(33)");
        let pp = ClientPublicParams::from_seed([0x77u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);

        let catalog = TrustedScheduleCatalog::<AggFp64Config>::from_artifact_bytes(
            PINNED_SCHEDULE_ARTIFACT_BYTES,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("pinned catalog");
        let row = catalog
            .catalog()
            .rows()
            .find(|r| {
                r.profiles().precommitteds.len() == 1
                    && r.profiles().precommitteds[0].group.num_vars() == nv_g
                    && r.profiles().final_group.group.num_vars() == nv_v
            })
            .expect("catalog must contain (33, 30) row");

        let make_zero_commit = |prof: akita_params::GroupCommitPhaseParams| -> Vec<u8> {
            let n_coeffs = prof
                .outer_compression_plan()
                .expect("outer_compression_plan")
                .terminal_coefficients();
            let cg = CommittedGroup::new(
                prof,
                Commitment::new(RingVec::from_coeffs(vec![AggBaseField::zero(); n_coeffs])),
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

        let embedded_transcript = vec![0u8; 8 * 1024 * 1024];
        let d_pub = [0u8; 32];
        let session = build_session(n_slots, &d_pub);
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

        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, &session);
        let out = verify_stage_a_statement_circuit(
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
        let _setup_mle_binding = verify_akita_groups_proof_circuit(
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
            "[N={n_slots} nv_G={nv_g} nv_V={nv_v}] Stage-B trace build {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        let prepared = PreparedFlockLnps::compile(&tables, trace);
        let union =
            flock_core::union::UnionInstance::new(&prepared.registry, prepared.counts.clone());
        assert!(!union.has_element(), "Stage-B must be 100% TableClass::Boolean");

        let g = &prepared.geometry;
        eprintln!(
            "[N={n_slots} GEOMETRY] dense_words={} ({:.2}M) dense_m={} committed_words={} (<= 2^28={}) copy_cells={} ops={}",
            g.dense_words,
            g.dense_words as f64 / 1e6,
            g.dense_m,
            g.committed_words,
            1usize << 28,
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
        assert!(
            g.dense_words < (1usize << 28),
            "dense_words={} >= 2^28 ({})",
            g.dense_words,
            1usize << 28
        );
        assert!(g.dense_m <= 35, "dense_m={} > 35 (dense_words={})", g.dense_m, g.dense_words);

        let json = g.to_json_pretty();
        let out_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("geometry_n65536.json");
        std::fs::write(&out_path, &json).unwrap();
        eprintln!("Wrote updated geometry to {}", out_path.display());
    }
}
