//! Complete In-Circuit `FoldProofV2` Algebraic Verifier (`8` sumchecks: `SC_RHO_BOOL`,
//! `SC_FOLD_S64`, `SC_ROW_ROUNDS`, `SC_DOT_ROUNDS`, `SC_MUL3`, `SC_EQ1_PROD`, `SC_TRIPLE_DOTS`,
//! `SC_H_LANE`) matching `fluxe_batch_statement::fold_algebra::verify_fold_algebra` bit-for-bit!

use fluxe_batch_statement::fold_algebra::REG1_ONE_POS;
use fluxe_batch_statement::v2_layout::{
    K1_BLOCKS_V2, K2_BLOCKS_V2, K2_BLOCKS_V3, MODULE_RANK_V2, RING_DEGREE_V2, SUBRING_DEGREE_V2,
    V3_OFF_BETA1, V3_OFF_BETA1_HI, V3_OFF_BETA1_LO, V3_OFF_CONST_EVAL, V3_OFF_CONST_REG2,
    V3_OFF_DELTA1, V3_OFF_DELTA1_HI, V3_OFF_DELTA1_LO, V3_OFF_DELTA2, V3_OFF_DELTA2_HI,
    V3_OFF_DELTA2_LO, V3_OFF_EQ1_HI, V3_OFF_EQ2_HI, V3_OFF_EQ2_RING, V3_OFF_EQ2_RING_MID,
    V3_OFF_EQ2_TG_HI, V3_OFF_EQ2_TG_LO, V3_OFF_EQ2_U, V3_OFF_EQ_R1_RX, V3_OFF_ETA, V3_OFF_ETA_SQ,
    V3_OFF_P1_FULL, V3_OFF_P2_FULL, V3_OFF_P_STAR1, V3_OFF_P_STAR2, V3_OFF_Q1_EVAL,
    V3_OFF_Q1_REG2, V3_OFF_Q2_A1, V3_OFF_Q2_EVAL, V3_OFF_Q2_P, V3_OFF_R1_COL_CLAIMS,
    V3_OFF_R1_COL_SC, V3_OFF_R1_COL_W_EVAL, V3_OFF_R1_PT, V3_OFF_R1_ROW_CLAIMS,
    V3_OFF_R1_ROW_EVALS, V3_OFF_R1_ROW_SC, V3_OFF_R2COL_PT, V3_OFF_R2_CLAIMS, V3_OFF_R2_SC,
    V3_OFF_R2_W_EVAL, V3_OFF_RCOL_PT, V3_OFF_REG1_EQ_SUF, V3_OFF_REG1_PREF,
    V3_OFF_REG1_PREF_XY, V3_OFF_REG1_TERMS, V3_OFF_RHO_BITS, V3_OFF_RX_PT, V3_OFF_RX_SQ,
    V3_OFF_T1, V3_OFF_T_STAR1, V3_OFF_U2, V3_OFF_U_DERIVED, V3_OFF_V_FINAL, V_OFF_BETA1,
    V_OFF_BETA1_HI, V_OFF_BETA1_LO, V_OFF_CONST_EVAL, V_OFF_CONST_REG2, V_OFF_DELTA1,
    V_OFF_DELTA1_HI, V_OFF_DELTA1_LO, V_OFF_DELTA2, V_OFF_DELTA2_HI, V_OFF_DELTA2_LO,
    V_OFF_EQ1_HI, V_OFF_EQ2_HI, V_OFF_EQ2_RING, V_OFF_EQ2_TG_HI, V_OFF_EQ2_TG_LO, V_OFF_EQ2_U,
    V_OFF_EQ_R1_RX, V_OFF_ETA, V_OFF_ETA_SQ, V_OFF_P1_FULL, V_OFF_P2_FULL, V_OFF_P_STAR1,
    V_OFF_P_STAR2, V_OFF_Q1_EVAL, V_OFF_Q1_REG2, V_OFF_Q2_A1, V_OFF_Q2_EVAL, V_OFF_Q2_P,
    V_OFF_R1_COL_CLAIMS, V_OFF_R1_COL_SC, V_OFF_R1_COL_W_EVAL, V_OFF_R1_PT, V_OFF_R1_ROW_CLAIMS,
    V_OFF_R1_ROW_EVALS, V_OFF_R1_ROW_SC, V_OFF_R2COL_PT, V_OFF_R2_CLAIMS, V_OFF_R2_SC,
    V_OFF_R2_W_EVAL, V_OFF_RCOL_PT, V_OFF_REG1_EQ_SUF, V_OFF_REG1_PREF, V_OFF_REG1_PREF_XY,
    V_OFF_REG1_TERMS, V_OFF_RHO_BITS, V_OFF_RX_PT, V_OFF_RX_SQ, V_OFF_T1, V_OFF_T_STAR1, V_OFF_U2,
    V_OFF_U_DERIVED, V_OFF_V_FINAL,
};

use crate::ccs_prove_circuit::push_v_ext2_entry;
use crate::circuit::TraceBuilder;
use crate::coupling::Fp64Ext2;
use crate::fold_sponge_circuit::SparseVClaim;
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit, eval_eq_circuit,
};
use crate::tables::FP64_MODULUS;

#[derive(Clone, Copy)]
struct FoldAlgLayout {
    is_v3: bool,
    k2_blocks: usize,
    rho_total_bits: usize,
    rho_bool_vars: usize,
    k_total_rhos: usize,
    s64_k_bits: usize,
    s64_local_vars: usize,
    t1: usize,
    r1_row_sc: usize,
    r1_row_evals: usize,
    r1_col_sc: usize,
    r1_col_w_eval: usize,
    p1_full: usize,
    u2: usize,
    r2_sc: usize,
    r2_w_eval: usize,
    p2_full: usize,
    u_derived: usize,
    r1_pt: usize,
    eta: usize,
    rx_pt: usize,
    rcol_pt: usize,
    r2col_pt: usize,
    beta1: usize,
    delta1: usize,
    delta2: usize,
    q1_eval: usize,
    const_eval: usize,
    q2_eval: usize,
    v_final: usize,
    r1_row_claims: usize,
    r1_col_claims: usize,
    r2_claims: usize,
    eq_r1_rx: usize,
    rx_sq: usize,
    eq1_hi: usize,
    eq2_hi: usize,
    eq2_ring_mid: usize,
    eq2_ring: usize,
    eq2_tg_hi: usize,
    eq2_tg_lo: usize,
    eq2_u: usize,
    delta1_lo: usize,
    delta1_hi: usize,
    delta2_lo: usize,
    delta2_hi: usize,
    beta1_lo: usize,
    beta1_hi: usize,
    t_star1: usize,
    p_star1: usize,
    p_star2: usize,
    rho_bits: usize,
    eta_sq: usize,
    const_reg2: usize,
    q1_reg2: usize,
    q2_a1: usize,
    q2_p: usize,
    reg1_pref: usize,
    reg1_pref_xy: usize,
    reg1_eq_suf: usize,
    reg1_terms: usize,
}

impl FoldAlgLayout {
    const V2: Self = Self {
        is_v3: false,
        k2_blocks: K2_BLOCKS_V2,
        rho_total_bits: 36 * 64,
        rho_bool_vars: 12,
        k_total_rhos: 12,
        s64_k_bits: 4,
        s64_local_vars: 10,
        t1: V_OFF_T1,
        r1_row_sc: V_OFF_R1_ROW_SC,
        r1_row_evals: V_OFF_R1_ROW_EVALS,
        r1_col_sc: V_OFF_R1_COL_SC,
        r1_col_w_eval: V_OFF_R1_COL_W_EVAL,
        p1_full: V_OFF_P1_FULL,
        u2: V_OFF_U2,
        r2_sc: V_OFF_R2_SC,
        r2_w_eval: V_OFF_R2_W_EVAL,
        p2_full: V_OFF_P2_FULL,
        u_derived: V_OFF_U_DERIVED,
        r1_pt: V_OFF_R1_PT,
        eta: V_OFF_ETA,
        rx_pt: V_OFF_RX_PT,
        rcol_pt: V_OFF_RCOL_PT,
        r2col_pt: V_OFF_R2COL_PT,
        beta1: V_OFF_BETA1,
        delta1: V_OFF_DELTA1,
        delta2: V_OFF_DELTA2,
        q1_eval: V_OFF_Q1_EVAL,
        const_eval: V_OFF_CONST_EVAL,
        q2_eval: V_OFF_Q2_EVAL,
        v_final: V_OFF_V_FINAL,
        r1_row_claims: V_OFF_R1_ROW_CLAIMS,
        r1_col_claims: V_OFF_R1_COL_CLAIMS,
        r2_claims: V_OFF_R2_CLAIMS,
        eq_r1_rx: V_OFF_EQ_R1_RX,
        rx_sq: V_OFF_RX_SQ,
        eq1_hi: V_OFF_EQ1_HI,
        eq2_hi: V_OFF_EQ2_HI,
        eq2_ring_mid: 0,
        eq2_ring: V_OFF_EQ2_RING,
        eq2_tg_hi: V_OFF_EQ2_TG_HI,
        eq2_tg_lo: V_OFF_EQ2_TG_LO,
        eq2_u: V_OFF_EQ2_U,
        delta1_lo: V_OFF_DELTA1_LO,
        delta1_hi: V_OFF_DELTA1_HI,
        delta2_lo: V_OFF_DELTA2_LO,
        delta2_hi: V_OFF_DELTA2_HI,
        beta1_lo: V_OFF_BETA1_LO,
        beta1_hi: V_OFF_BETA1_HI,
        t_star1: V_OFF_T_STAR1,
        p_star1: V_OFF_P_STAR1,
        p_star2: V_OFF_P_STAR2,
        rho_bits: V_OFF_RHO_BITS,
        eta_sq: V_OFF_ETA_SQ,
        const_reg2: V_OFF_CONST_REG2,
        q1_reg2: V_OFF_Q1_REG2,
        q2_a1: V_OFF_Q2_A1,
        q2_p: V_OFF_Q2_P,
        reg1_pref: V_OFF_REG1_PREF,
        reg1_pref_xy: V_OFF_REG1_PREF_XY,
        reg1_eq_suf: V_OFF_REG1_EQ_SUF,
        reg1_terms: V_OFF_REG1_TERMS,
    };

    const V3: Self = Self {
        is_v3: true,
        k2_blocks: K2_BLOCKS_V3,
        rho_total_bits: 24 * 64,
        rho_bool_vars: 11,
        k_total_rhos: 8,
        s64_k_bits: 3,
        s64_local_vars: 9,
        t1: V3_OFF_T1,
        r1_row_sc: V3_OFF_R1_ROW_SC,
        r1_row_evals: V3_OFF_R1_ROW_EVALS,
        r1_col_sc: V3_OFF_R1_COL_SC,
        r1_col_w_eval: V3_OFF_R1_COL_W_EVAL,
        p1_full: V3_OFF_P1_FULL,
        u2: V3_OFF_U2,
        r2_sc: V3_OFF_R2_SC,
        r2_w_eval: V3_OFF_R2_W_EVAL,
        p2_full: V3_OFF_P2_FULL,
        u_derived: V3_OFF_U_DERIVED,
        r1_pt: V3_OFF_R1_PT,
        eta: V3_OFF_ETA,
        rx_pt: V3_OFF_RX_PT,
        rcol_pt: V3_OFF_RCOL_PT,
        r2col_pt: V3_OFF_R2COL_PT,
        beta1: V3_OFF_BETA1,
        delta1: V3_OFF_DELTA1,
        delta2: V3_OFF_DELTA2,
        q1_eval: V3_OFF_Q1_EVAL,
        const_eval: V3_OFF_CONST_EVAL,
        q2_eval: V3_OFF_Q2_EVAL,
        v_final: V3_OFF_V_FINAL,
        r1_row_claims: V3_OFF_R1_ROW_CLAIMS,
        r1_col_claims: V3_OFF_R1_COL_CLAIMS,
        r2_claims: V3_OFF_R2_CLAIMS,
        eq_r1_rx: V3_OFF_EQ_R1_RX,
        rx_sq: V3_OFF_RX_SQ,
        eq1_hi: V3_OFF_EQ1_HI,
        eq2_hi: V3_OFF_EQ2_HI,
        eq2_ring_mid: V3_OFF_EQ2_RING_MID,
        eq2_ring: V3_OFF_EQ2_RING,
        eq2_tg_hi: V3_OFF_EQ2_TG_HI,
        eq2_tg_lo: V3_OFF_EQ2_TG_LO,
        eq2_u: V3_OFF_EQ2_U,
        delta1_lo: V3_OFF_DELTA1_LO,
        delta1_hi: V3_OFF_DELTA1_HI,
        delta2_lo: V3_OFF_DELTA2_LO,
        delta2_hi: V3_OFF_DELTA2_HI,
        beta1_lo: V3_OFF_BETA1_LO,
        beta1_hi: V3_OFF_BETA1_HI,
        t_star1: V3_OFF_T_STAR1,
        p_star1: V3_OFF_P_STAR1,
        p_star2: V3_OFF_P_STAR2,
        rho_bits: V3_OFF_RHO_BITS,
        eta_sq: V3_OFF_ETA_SQ,
        const_reg2: V3_OFF_CONST_REG2,
        q1_reg2: V3_OFF_Q1_REG2,
        q2_a1: V3_OFF_Q2_A1,
        q2_p: V3_OFF_Q2_P,
        reg1_pref: V3_OFF_REG1_PREF,
        reg1_pref_xy: V3_OFF_REG1_PREF_XY,
        reg1_eq_suf: V3_OFF_REG1_EQ_SUF,
        reg1_terms: V3_OFF_REG1_TERMS,
    };
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
enum VTermCircuit {
    Zero,
    Const(CircuitExt2),
    Ext2 {
        cell: usize,
        scale: CircuitExt2,
        offset: CircuitExt2,
    },
    Base {
        cell: usize,
        scale: CircuitExt2,
    },
    SumExt2 {
        cell_a: usize,
        cell_b: usize,
    },
}

impl VTermCircuit {
    #[inline]
    fn ext2(tb: &mut TraceBuilder<'_>, cell: usize) -> Self {
        Self::Ext2 {
            cell,
            scale: CircuitExt2::one(tb),
            offset: CircuitExt2::zero(tb),
        }
    }

    #[inline]
    fn ext2_scaled(tb: &mut TraceBuilder<'_>, cell: usize, scale: CircuitExt2) -> Self {
        Self::Ext2 {
            cell,
            scale,
            offset: CircuitExt2::zero(tb),
        }
    }

    #[inline]
    fn one_minus(tb: &mut TraceBuilder<'_>, cell: usize) -> Self {
        Self::Ext2 {
            cell,
            scale: CircuitExt2::from_const(tb, Fp64Ext2::from_base(FP64_MODULUS - 1)),
            offset: CircuitExt2::one(tb),
        }
    }

    #[inline]
    fn bit_lin(tb: &mut TraceBuilder<'_>, cell: usize, bit: usize) -> Self {
        if bit == 1 {
            Self::ext2(tb, cell)
        } else {
            Self::one_minus(tb, cell)
        }
    }

    fn add_to_entries(
        &self,
        tb: &mut TraceBuilder<'_>,
        entries: &mut Vec<(usize, CircuitExt2)>,
        w: CircuitExt2,
        const_acc: &mut CircuitExt2,
    ) {
        match *self {
            Self::Zero => {}
            Self::Const(c) => {
                let t = CircuitExt2::mul(tb, w, c);
                *const_acc = CircuitExt2::add(tb, *const_acc, t);
            }
            Self::Ext2 {
                cell,
                scale,
                offset,
            } => {
                let ws = CircuitExt2::mul(tb, w, scale);
                push_v_ext2_entry(tb, entries, cell, ws);
                let wo = CircuitExt2::mul(tb, w, offset);
                *const_acc = CircuitExt2::add(tb, *const_acc, wo);
            }
            Self::Base { cell, scale } => {
                let ws = CircuitExt2::mul(tb, w, scale);
                entries.push((cell, ws));
            }
            Self::SumExt2 { cell_a, cell_b } => {
                push_v_ext2_entry(tb, entries, cell_a, w);
                push_v_ext2_entry(tb, entries, cell_b, w);
            }
        }
    }
}

fn verify_deg4_zero_sc_circuit<const K: usize, F>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    tau: &[CircuitExt2],
    eval_f: F,
) -> (Vec<CircuitExt2>, [CircuitExt2; K])
where
    F: FnOnce(&mut TraceBuilder<'_>, &[CircuitExt2; K]) -> CircuitExt2,
{
    let d = tau.len();
    let mut running = CircuitExt2::zero(tb);
    let mut r_pt = Vec::with_capacity(d);
    for _round in 0..d {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 4);
        let [c0, c2, c3, c4] = [msg[0], msg[1], msg[2], msg[3]];
        let two_c0 = CircuitExt2::add(tb, c0, c0);
        let t0 = CircuitExt2::sub(tb, running, two_c0);
        let t1 = CircuitExt2::sub(tb, t0, c2);
        let t2 = CircuitExt2::sub(tb, t1, c3);
        let c1 = CircuitExt2::sub(tb, t2, c4);
        let r = ks.challenge_ext2(tb, 1)[0];
        r_pt.push(r);
        let p4 = CircuitExt2::mul(tb, r, c4);
        let s3 = CircuitExt2::add(tb, c3, p4);
        let p3 = CircuitExt2::mul(tb, r, s3);
        let s2 = CircuitExt2::add(tb, c2, p3);
        let p2 = CircuitExt2::mul(tb, r, s2);
        let s1 = CircuitExt2::add(tb, c1, p2);
        let p1 = CircuitExt2::mul(tb, r, s1);
        running = CircuitExt2::add(tb, c0, p1);
    }
    let term_vec = ks.receive_ext2_group(tb, proof_bytes, K);
    let term: [CircuitExt2; K] = std::array::from_fn(|i| term_vec[i]);
    let f_val = eval_f(tb, &term);
    let eq_v = eval_eq_circuit(tb, tau, &r_pt);
    let lhs = CircuitExt2::mul(tb, eq_v, f_val);
    CircuitExt2::assert_eq(tb, lhs, running);
    (r_pt, term)
}

fn build_mul3_rows_circuit(tb: &mut TraceBuilder<'_>, lo: &FoldAlgLayout) -> Vec<[VTermCircuit; 4]> {
    let mut rows = Vec::with_capacity(276);
    let one = VTermCircuit::Const(CircuitExt2::one(tb));

    // 1. eta_sq == eta * eta
    rows.push([
        VTermCircuit::ext2(tb, lo.eta),
        VTermCircuit::ext2(tb, lo.eta),
        one,
        VTermCircuit::ext2(tb, lo.eta_sq),
    ]);

    // 2. Region-1 pref[1..17] (16 rows)
    let m_bin = pq_spend_circuit::layout::NUM_BINARY_VARS;
    for k in 0..16usize {
        let prev = if k == 0 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.reg1_pref + 2 * (k - 1))
        };
        let bit = (m_bin >> (16 - k)) & 1;
        rows.push([
            prev,
            VTermCircuit::bit_lin(tb, lo.rx_pt + 2 * k, bit),
            one,
            VTermCircuit::ext2(tb, lo.reg1_pref + 2 * k),
        ]);
    }

    // 3. Region-1 pref_xy[1..17] (16 rows)
    for k in 0..16usize {
        let prev = if k == 0 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.reg1_pref_xy + 2 * (k - 1))
        };
        let bit = (m_bin >> (16 - k)) & 1;
        rows.push([
            prev,
            VTermCircuit::bit_lin(tb, lo.rx_pt + 2 * k, bit),
            VTermCircuit::bit_lin(tb, lo.rcol_pt + 2 * k, bit),
            VTermCircuit::ext2(tb, lo.reg1_pref_xy + 2 * k),
        ]);
    }

    // 4. Region-1 reg1_terms[0..13] (13 rows)
    for (m, &k) in REG1_ONE_POS.iter().enumerate() {
        let prev = if k == 0 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.reg1_pref_xy + 2 * (k - 1))
        };
        rows.push([
            prev,
            VTermCircuit::one_minus(tb, lo.rx_pt + 2 * k),
            VTermCircuit::one_minus(tb, lo.rcol_pt + 2 * k),
            VTermCircuit::ext2(tb, lo.reg1_terms + 2 * m),
        ]);
    }

    // 5. eq1_hi[0..4]
    for idx in 0..4usize {
        rows.push([
            VTermCircuit::bit_lin(tb, lo.rcol_pt, (idx >> 1) & 1),
            VTermCircuit::bit_lin(tb, lo.rcol_pt + 2, idx & 1),
            one,
            VTermCircuit::ext2(tb, lo.eq1_hi + 2 * idx),
        ]);
    }

    if !lo.is_v3 {
        // 6. eq2_hi[0..8]
        for idx in 0..8usize {
            rows.push([
                VTermCircuit::bit_lin(tb, lo.r2col_pt, (idx >> 2) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 2, (idx >> 1) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 4, idx & 1),
                VTermCircuit::ext2(tb, lo.eq2_hi + 2 * idx),
            ]);
        }

        // 7. eq2_ring[0..16] (24 rows)
        for m in 0..8usize {
            let sum_m = VTermCircuit::SumExt2 {
                cell_a: lo.eq2_ring + 2 * (2 * m),
                cell_b: lo.eq2_ring + 2 * (2 * m + 1),
            };
            rows.push([
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 6, (m >> 2) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 8, (m >> 1) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 10, m & 1),
                sum_m,
            ]);
            rows.push([
                sum_m,
                VTermCircuit::one_minus(tb, lo.r2col_pt + 12),
                one,
                VTermCircuit::ext2(tb, lo.eq2_ring + 2 * (2 * m)),
            ]);
            rows.push([
                sum_m,
                VTermCircuit::ext2(tb, lo.r2col_pt + 12),
                one,
                VTermCircuit::ext2(tb, lo.eq2_ring + 2 * (2 * m + 1)),
            ]);
        }
    } else {
        // 6. V3 eq2_hi[0..4] = eq_2_msb(r2_col[0..2])
        for idx in 0..4usize {
            rows.push([
                VTermCircuit::bit_lin(tb, lo.r2col_pt, (idx >> 1) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 2, idx & 1),
                one,
                VTermCircuit::ext2(tb, lo.eq2_hi + 2 * idx),
            ]);
        }
        // 7a. V3 eq2_ring_mid[0..8] = eq_3_msb(r2_col[2..5])
        for m in 0..8usize {
            rows.push([
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 4, (m >> 2) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 6, (m >> 1) & 1),
                VTermCircuit::bit_lin(tb, lo.r2col_pt + 8, m & 1),
                VTermCircuit::ext2(tb, lo.eq2_ring_mid + 2 * m),
            ]);
        }
        // 7b. V3 eq2_ring[0..32] = eq2_ring_mid[m] * eq_2_msb(r2_col[5..7])
        for m in 0..8usize {
            for sub in 0..4usize {
                rows.push([
                    VTermCircuit::ext2(tb, lo.eq2_ring_mid + 2 * m),
                    VTermCircuit::bit_lin(tb, lo.r2col_pt + 10, (sub >> 1) & 1),
                    VTermCircuit::bit_lin(tb, lo.r2col_pt + 12, sub & 1),
                    VTermCircuit::ext2(tb, lo.eq2_ring + 2 * (m * 4 + sub)),
                ]);
            }
        }
    }

    // 8. eq2_tg_hi[0..8]
    for idx in 0..8usize {
        rows.push([
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 14, (idx >> 2) & 1),
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 16, (idx >> 1) & 1),
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 18, idx & 1),
            VTermCircuit::ext2(tb, lo.eq2_tg_hi + 2 * idx),
        ]);
    }

    // 9. eq2_tg_lo[0..8]
    for idx in 0..8usize {
        rows.push([
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 20, (idx >> 2) & 1),
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 22, (idx >> 1) & 1),
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 24, idx & 1),
            VTermCircuit::ext2(tb, lo.eq2_tg_lo + 2 * idx),
        ]);
    }

    // 10. eq2_u[0..4]
    for idx in 0..4usize {
        rows.push([
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 26, (idx >> 1) & 1),
            VTermCircuit::bit_lin(tb, lo.r2col_pt + 28, idx & 1),
            one,
            VTermCircuit::ext2(tb, lo.eq2_u + 2 * idx),
        ]);
    }

    // 11. delta1_lo/hi, delta2_lo/hi, beta1_lo/hi[0..8] power tables
    let mut push_pow64 = |tb: &mut TraceBuilder<'_>, seed_cell: usize, lo_off: usize, hi_off: usize| {
        rows.push([one, one, one, VTermCircuit::ext2(tb, lo_off)]);
        for j in 1..8usize {
            rows.push([
                VTermCircuit::ext2(tb, lo_off + 2 * (j - 1)),
                VTermCircuit::ext2(tb, seed_cell),
                one,
                VTermCircuit::ext2(tb, lo_off + 2 * j),
            ]);
        }
        rows.push([one, one, one, VTermCircuit::ext2(tb, hi_off)]);
        rows.push([
            VTermCircuit::ext2(tb, lo_off + 14),
            VTermCircuit::ext2(tb, seed_cell),
            one,
            VTermCircuit::ext2(tb, hi_off + 2),
        ]);
        for j in 2..8usize {
            rows.push([
                VTermCircuit::ext2(tb, hi_off + 2 * (j - 1)),
                VTermCircuit::ext2(tb, hi_off + 2),
                one,
                VTermCircuit::ext2(tb, hi_off + 2 * j),
            ]);
        }
    };
    push_pow64(tb, lo.delta1, lo.delta1_lo, lo.delta1_hi);
    push_pow64(tb, lo.delta2, lo.delta2_lo, lo.delta2_hi);
    for ch in 0..8usize {
        push_pow64(
            tb,
            lo.beta1 + 2 * ch,
            lo.beta1_lo + 16 * ch,
            lo.beta1_hi + 16 * ch,
        );
    }

    // 12. Dot-sumcheck terminal equations
    rows.push([
        VTermCircuit::ext2(tb, lo.q1_eval),
        VTermCircuit::ext2(tb, lo.r1_col_w_eval),
        one,
        VTermCircuit::ext2(tb, lo.r1_col_claims + 2 * 17),
    ]);
    rows.push([
        VTermCircuit::ext2(tb, lo.q2_eval),
        VTermCircuit::ext2(tb, lo.r2_w_eval),
        one,
        VTermCircuit::ext2(tb, lo.r2_claims + 2 * 15),
    ]);
    debug_assert_eq!(rows.len(), if lo.is_v3 { 276 } else { 264 });
    rows
}

fn build_eq1_prod_rows_circuit(tb: &mut TraceBuilder<'_>, lo: &FoldAlgLayout) -> Vec<[VTermCircuit; 4]> {
    let mut rows = Vec::with_capacity(33);
    let one = VTermCircuit::Const(CircuitExt2::one(tb));
    for k in 0..17usize {
        let prev = if k == 0 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.eq_r1_rx + 2 * (k - 1))
        };
        rows.push([
            prev,
            VTermCircuit::ext2(tb, lo.r1_pt + 2 * k),
            VTermCircuit::ext2(tb, lo.rx_pt + 2 * k),
            VTermCircuit::ext2(tb, lo.eq_r1_rx + 2 * k),
        ]);
    }
    for k in 1..17usize {
        let next = if k == 16 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.reg1_eq_suf + 2 * k)
        };
        rows.push([
            next,
            VTermCircuit::ext2(tb, lo.rx_pt + 2 * k),
            VTermCircuit::ext2(tb, lo.rcol_pt + 2 * k),
            VTermCircuit::ext2(tb, lo.reg1_eq_suf + 2 * (k - 1)),
        ]);
    }
    debug_assert_eq!(rows.len(), 33);
    rows
}

fn build_triple_dot_spec_circuit(
    tb: &mut TraceBuilder<'_>,
    lo: &FoldAlgLayout,
    mu: &[CircuitExt2; 10],
) -> (Vec<[VTermCircuit; 3]>, Vec<(usize, CircuitExt2)>) {
    let zero_c = CircuitExt2::zero(tb);
    let one_c = CircuitExt2::one(tb);
    let one = VTermCircuit::Const(one_c);
    let mut terms = Vec::with_capacity(682);
    let mut lhs_entries = Vec::with_capacity(32);

    // 0: const_eval - const_reg2
    let neg_mu0 = CircuitExt2::sub(tb, zero_c, mu[0]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.const_eval, mu[0]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.const_reg2, neg_mu0);
    for &k in &REG1_ONE_POS {
        let pref = if k == 0 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.reg1_pref + 2 * (k - 1))
        };
        terms.push([
            VTermCircuit::ext2_scaled(tb, lo.eta, neg_mu0),
            pref,
            VTermCircuit::one_minus(tb, lo.rx_pt + 2 * k),
        ]);
    }

    // 1: q1_eval - q1_reg2
    let neg_mu1 = CircuitExt2::sub(tb, zero_c, mu[1]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.q1_eval, mu[1]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.q1_reg2, neg_mu1);
    for (m, &k) in REG1_ONE_POS.iter().enumerate() {
        let suf = if k == 16 {
            one
        } else {
            VTermCircuit::ext2(tb, lo.reg1_eq_suf + 2 * k)
        };
        terms.push([
            VTermCircuit::Ext2 {
                cell: lo.eta,
                scale: mu[1],
                offset: mu[1],
            },
            VTermCircuit::ext2(tb, lo.reg1_terms + 2 * m),
            suf,
        ]);
    }

    // 2: r1_col_w_eval
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r1_col_w_eval, mu[2]);
    for a in 0..K1_BLOCKS_V2 {
        terms.push([
            VTermCircuit::ext2_scaled(tb, lo.eq1_hi + 2 * a, mu[2]),
            VTermCircuit::ext2(tb, lo.p1_full + (a * SUBRING_DEGREE_V2) * 2),
            one,
        ]);
    }

    // 3: r2_w_eval
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r2_w_eval, mu[3]);
    for b in 0..lo.k2_blocks {
        terms.push([
            VTermCircuit::ext2_scaled(tb, lo.eq2_hi + 2 * b, mu[3]),
            VTermCircuit::ext2(tb, lo.p2_full + (b * SUBRING_DEGREE_V2) * 2),
            one,
        ]);
    }

    // 4: claim_r2[0]
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r2_claims, mu[4]);
    for ch in 0..8usize {
        for hi in 0..8usize {
            for lo_idx in 0..8usize {
                terms.push([
                    VTermCircuit::ext2_scaled(tb, lo.beta1_hi + (ch * 8 + hi) * 2, mu[4]),
                    VTermCircuit::ext2(tb, lo.beta1_lo + (ch * 8 + lo_idx) * 2),
                    VTermCircuit::Base {
                        cell: lo.t_star1 + ch * 64 + hi * 8 + lo_idx,
                        scale: one_c,
                    },
                ]);
            }
        }
    }
    for hi in 0..8usize {
        for lo_idx in 0..8usize {
            terms.push([
                VTermCircuit::ext2_scaled(tb, lo.delta1_hi + hi * 2, mu[4]),
                VTermCircuit::ext2(tb, lo.delta1_lo + lo_idx * 2),
                VTermCircuit::ext2(tb, lo.p_star1 + (hi * 8 + lo_idx) * 2),
            ]);
        }
    }

    // 5: v_final
    push_v_ext2_entry(tb, &mut lhs_entries, lo.v_final, mu[5]);
    for hi in 0..8usize {
        for lo_idx in 0..8usize {
            terms.push([
                VTermCircuit::ext2_scaled(tb, lo.delta2_hi + hi * 2, mu[5]),
                VTermCircuit::ext2(tb, lo.delta2_lo + lo_idx * 2),
                VTermCircuit::ext2(tb, lo.p_star2 + (hi * 8 + lo_idx) * 2),
            ]);
        }
    }

    // 6: claim_row[17]
    let neg_mu6 = CircuitExt2::sub(tb, zero_c, mu[6]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r1_row_claims + 2 * 17, mu[6]);
    terms.push([
        VTermCircuit::ext2_scaled(tb, lo.eq_r1_rx + 2 * 16, mu[6]),
        VTermCircuit::ext2(tb, lo.r1_row_evals),
        VTermCircuit::ext2(tb, lo.r1_row_evals + 2),
    ]);
    terms.push([
        VTermCircuit::ext2_scaled(tb, lo.eq_r1_rx + 2 * 16, neg_mu6),
        VTermCircuit::ext2(tb, lo.r1_row_evals + 4),
        one,
    ]);

    // 7: claim_col[0] - v_A + const_eval
    let neg_mu7 = CircuitExt2::sub(tb, zero_c, mu[7]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r1_col_claims, mu[7]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r1_row_evals, neg_mu7);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.const_eval, mu[7]);
    terms.push([
        VTermCircuit::ext2_scaled(tb, lo.eta, mu[7]),
        VTermCircuit::ext2(tb, lo.r1_row_evals + 2),
        one,
    ]);
    terms.push([
        VTermCircuit::ext2_scaled(tb, lo.eta_sq, mu[7]),
        VTermCircuit::ext2(tb, lo.r1_row_evals + 4),
        one,
    ]);

    // 8 & 9: pure linear checks
    let neg_mu9 = CircuitExt2::sub(tb, zero_c, mu[9]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.r1_row_claims, mu[8]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.q2_eval, mu[9]);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.q2_a1, neg_mu9);
    push_v_ext2_entry(tb, &mut lhs_entries, lo.q2_p, neg_mu9);

    debug_assert_eq!(terms.len(), if lo.is_v3 { 678 } else { 682 });
    (terms, lhs_entries)
}

/// Complete in-circuit verifier matching `fluxe_batch_statement::fold_algebra::verify_fold_algebra`
/// bit-for-bit!
pub(crate) fn verify_fold_algebra_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_n: usize,
    r_slot_a1: &[CircuitExt2],
    gamma_p: CircuitExt2,
    h_lane_claim: CircuitExt2,
) -> Vec<SparseVClaim> {
    verify_fold_algebra_layout(
        &FoldAlgLayout::V2,
        tb,
        ks,
        proof_bytes,
        log_n,
        r_slot_a1,
        gamma_p,
        h_lane_claim,
    )
}

/// Complete in-circuit Wave-3 verifier matching
/// `fluxe_batch_statement::fold_algebra::verify_fold_algebra_v3` bit-for-bit!
pub(crate) fn verify_fold_algebra_v3_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_n: usize,
    r_slot_a1: &[CircuitExt2],
    gamma_p: CircuitExt2,
    h_lane_claim: CircuitExt2,
) -> Vec<SparseVClaim> {
    verify_fold_algebra_layout(
        &FoldAlgLayout::V3,
        tb,
        ks,
        proof_bytes,
        log_n,
        r_slot_a1,
        gamma_p,
        h_lane_claim,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_fold_algebra_layout(
    lo: &FoldAlgLayout,
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_n: usize,
    r_slot_a1: &[CircuitExt2],
    gamma_p: CircuitExt2,
    h_lane_claim: CircuitExt2,
) -> Vec<SparseVClaim> {
    let one_c = CircuitExt2::one(tb);
    let zero_c = CircuitExt2::zero(tb);
    let mut v_claims: Vec<SparseVClaim> = Vec::with_capacity(20);

    // 1. `SC_RHO_BOOL`
    {
        let tau_rho = ks.challenge_ext2(tb, lo.rho_bool_vars + log_n);
        let mut running = zero_c;
        let mut r_pt = Vec::with_capacity(lo.rho_bool_vars + log_n);
        for _round in 0..(lo.rho_bool_vars + log_n) {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
            let [c0, c2, c3] = [msg[0], msg[1], msg[2]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let t1 = CircuitExt2::sub(tb, t0, c2);
            let c1 = CircuitExt2::sub(tb, t1, c3);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_pt.push(r);
            let p3 = CircuitExt2::mul(tb, r, c3);
            let s2 = CircuitExt2::add(tb, c2, p3);
            let p2 = CircuitExt2::mul(tb, r, s2);
            let s1 = CircuitExt2::add(tb, c1, p2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let fin = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        let eq_v = eval_eq_circuit(tb, &tau_rho, &r_pt);
        let fm1 = CircuitExt2::sub(tb, fin, one_c);
        let f_fm1 = CircuitExt2::mul(tb, fin, fm1);
        let lhs = CircuitExt2::mul(tb, eq_v, f_fm1);
        CircuitExt2::assert_eq(tb, lhs, running);

        let (r_b, r_s) = r_pt.split_at(lo.rho_bool_vars);
        let eq_lo = build_eq_table_circuit(tb, &r_b[0..8]);
        let eq_hi = build_eq_table_circuit(tb, &r_b[8..lo.rho_bool_vars]);
        let entries: Vec<(usize, CircuitExt2)> = (0..lo.rho_total_bits)
            .map(|j| (lo.rho_bits + j, CircuitExt2::mul(tb, eq_hi[j >> 8], eq_lo[j & 255])))
            .collect();
        v_claims.push(SparseVClaim {
            slot_pt: r_s.to_vec(),
            entries,
            target: fin,
        });
    }

    // 2. `SC_FOLD_S64`
    {
        let tau_s64 = ks.challenge_ext2(tb, log_n);
        let z_s64 = ks.challenge_ext2(tb, 1)[0];
        let chi_seed = ks.challenge_ext2(tb, 1)[0];
        let mut z_pows = [one_c; SUBRING_DEGREE_V2];
        for i in 1..SUBRING_DEGREE_V2 {
            z_pows[i] = CircuitExt2::mul(tb, z_pows[i - 1], z_s64);
        }
        let mut chi = [one_c; 18];
        for i in 1..18usize {
            chi[i] = CircuitExt2::mul(tb, chi[i - 1], chi_seed);
        }

        let mut lhs_entries = Vec::with_capacity(1_280);
        for r in 0..MODULE_RANK_V2 {
            for u in 0..4usize {
                let c = chi[r * 4 + u];
                for i in 0..SUBRING_DEGREE_V2 {
                    lhs_entries.push((
                        lo.t_star1 + r * RING_DEGREE_V2 + u + 4 * i,
                        CircuitExt2::mul(tb, c, z_pows[i]),
                    ));
                }
            }
        }
        for i in 0..SUBRING_DEGREE_V2 {
            let w = CircuitExt2::mul(tb, chi[8], z_pows[i]);
            push_v_ext2_entry(tb, &mut lhs_entries, lo.p_star1 + 2 * i, w);
        }
        for r in 0..MODULE_RANK_V2 {
            for u in 0..4usize {
                let c = chi[9 + r * 4 + u];
                for i in 0..SUBRING_DEGREE_V2 {
                    lhs_entries.push((
                        lo.u_derived + r * RING_DEGREE_V2 + u + 4 * i,
                        CircuitExt2::mul(tb, c, z_pows[i]),
                    ));
                }
            }
        }
        for i in 0..SUBRING_DEGREE_V2 {
            let w = CircuitExt2::mul(tb, chi[17], z_pows[i]);
            push_v_ext2_entry(tb, &mut lhs_entries, lo.p_star2 + 2 * i, w);
        }

        let lhs_val = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        v_claims.push(SparseVClaim {
            slot_pt: tau_s64.clone(),
            entries: lhs_entries,
            target: lhs_val,
        });

        let s64_local_vars = lo.s64_local_vars;
        let mut running = lhs_val;
        let mut r_loc = Vec::with_capacity(s64_local_vars);
        for _round in 0..s64_local_vars {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let [c0, c2] = [msg[0], msg[1]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let c1 = CircuitExt2::sub(tb, t0, c2);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_loc.push(r);
            let rc2 = CircuitExt2::mul(tb, r, c2);
            let s1 = CircuitExt2::add(tb, c1, rc2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let mut r_slot = Vec::with_capacity(log_n);
        for _round in 0..log_n {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
            let [c0, c2, c3] = [msg[0], msg[1], msg[2]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let t1 = CircuitExt2::sub(tb, t0, c2);
            let c1 = CircuitExt2::sub(tb, t1, c3);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_slot.push(r);
            let p3 = CircuitExt2::mul(tb, r, c3);
            let s2 = CircuitExt2::add(tb, c2, p3);
            let p2 = CircuitExt2::mul(tb, r, s2);
            let s1 = CircuitExt2::add(tb, c1, p2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let fin = ks.receive_ext2_group(tb, proof_bytes, 2);
        let eq_s = eval_eq_circuit(tb, &tau_s64, &r_slot);
        let f01 = CircuitExt2::mul(tb, fin[0], fin[1]);
        let lhs = CircuitExt2::mul(tb, eq_s, f01);
        CircuitExt2::assert_eq(tb, lhs, running);

        let eq_k = build_eq_table_circuit(tb, &r_loc[0..lo.s64_k_bits]);
        let eq_j = build_eq_table_circuit(tb, &r_loc[lo.s64_k_bits..s64_local_vars]);

        let mut rho_entries = Vec::with_capacity(lo.k_total_rhos * 64 * 3);
        let mut sum_eq_k = zero_c;
        for k in 0..lo.k_total_rhos {
            let ek = eq_k[k];
            sum_eq_k = CircuitExt2::add(tb, sum_eq_k, ek);
            for j in 0..SUBRING_DEGREE_V2 {
                let w = CircuitExt2::mul(tb, ek, eq_j[j]);
                let two_w = CircuitExt2::add(tb, w, w);
                let base = lo.rho_bits + k * 192 + 3 * j;
                rho_entries.push((base, w));
                rho_entries.push((base + 1, w));
                rho_entries.push((base + 2, two_w));
            }
        }
        let two_sum_k = CircuitExt2::add(tb, sum_eq_k, sum_eq_k);
        v_claims.push(SparseVClaim {
            slot_pt: r_slot.clone(),
            entries: rho_entries,
            target: CircuitExt2::add(tb, fin[0], two_sum_k),
        });

        let z64 = CircuitExt2::mul(tb, z_pows[SUBRING_DEGREE_V2 - 1], z_s64);
        let z_mod = CircuitExt2::add(tb, z64, one_c);
        let mut w_m = [zero_c; SUBRING_DEGREE_V2];
        for j in 0..SUBRING_DEGREE_V2 {
            let t = CircuitExt2::mul(tb, eq_j[j], z_pows[j]);
            w_m[0] = CircuitExt2::add(tb, w_m[0], t);
        }
        for m in 1..SUBRING_DEGREE_V2 {
            let zw = CircuitExt2::mul(tb, z_s64, w_m[m - 1]);
            let wrap = CircuitExt2::mul(tb, z_mod, eq_j[SUBRING_DEGREE_V2 - m]);
            w_m[m] = CircuitExt2::sub(tb, zw, wrap);
        }

        let mut m_entries = Vec::with_capacity(7_680);
        for a in 0..K1_BLOCKS_V2 {
            let ek = eq_k[a];
            let t1_base = lo.t1 + a * MODULE_RANK_V2 * RING_DEGREE_V2;
            for r in 0..MODULE_RANK_V2 {
                for u in 0..4usize {
                    let c = CircuitExt2::mul(tb, ek, chi[r * 4 + u]);
                    for m in 0..SUBRING_DEGREE_V2 {
                        m_entries.push((
                            t1_base + r * RING_DEGREE_V2 + u + 4 * m,
                            CircuitExt2::mul(tb, c, w_m[m]),
                        ));
                    }
                }
            }
            let p1_base = lo.p1_full + a * SUBRING_DEGREE_V2 * 2;
            let cp = CircuitExt2::mul(tb, ek, chi[8]);
            for m in 0..SUBRING_DEGREE_V2 {
                let w = CircuitExt2::mul(tb, cp, w_m[m]);
                push_v_ext2_entry(tb, &mut m_entries, p1_base + 2 * m, w);
            }
        }
        for b in 0..lo.k2_blocks {
            let ek = eq_k[K1_BLOCKS_V2 + b];
            let u2_base = lo.u2 + b * MODULE_RANK_V2 * RING_DEGREE_V2;
            for r in 0..MODULE_RANK_V2 {
                for u in 0..4usize {
                    let c = CircuitExt2::mul(tb, ek, chi[9 + r * 4 + u]);
                    for m in 0..SUBRING_DEGREE_V2 {
                        m_entries.push((
                            u2_base + r * RING_DEGREE_V2 + u + 4 * m,
                            CircuitExt2::mul(tb, c, w_m[m]),
                        ));
                    }
                }
            }
            let p2_base = lo.p2_full + b * SUBRING_DEGREE_V2 * 2;
            let cp = CircuitExt2::mul(tb, ek, chi[17]);
            for m in 0..SUBRING_DEGREE_V2 {
                let w = CircuitExt2::mul(tb, cp, w_m[m]);
                push_v_ext2_entry(tb, &mut m_entries, p2_base + 2 * m, w);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_slot,
            entries: m_entries,
            target: fin[1],
        });
    }

    // 3. `SC_ROW_ROUNDS`
    {
        let tau = ks.challenge_ext2(tb, 5 + log_n);
        let alpha_sq = ks.challenge_ext2(tb, 1)[0];
        let (r_pt, term) =
            verify_deg4_zero_sc_circuit::<7, _>(tb, ks, proof_bytes, &tau, |tb, x| {
                let [c0, c2, c3, r, rsq, cl0, cl1] = *x;
                let two_c0 = CircuitExt2::add(tb, c0, c0);
                let t0 = CircuitExt2::sub(tb, cl0, two_c0);
                let t1 = CircuitExt2::sub(tb, t0, c2);
                let c1 = CircuitExt2::sub(tb, t1, c3);
                let rc1 = CircuitExt2::mul(tb, r, c1);
                let rc3 = CircuitExt2::mul(tb, r, c3);
                let c2_rc3 = CircuitExt2::add(tb, c2, rc3);
                let rsq_t = CircuitExt2::mul(tb, rsq, c2_rc3);
                let s0 = CircuitExt2::sub(tb, cl1, c0);
                let s1 = CircuitExt2::sub(tb, s0, rc1);
                let f_chain = CircuitExt2::sub(tb, s1, rsq_t);
                let rr = CircuitExt2::mul(tb, r, r);
                let f_sq = CircuitExt2::sub(tb, rsq, rr);
                let af = CircuitExt2::mul(tb, alpha_sq, f_sq);
                CircuitExt2::add(tb, f_chain, af)
            });
        let (rk, rs) = r_pt.split_at(5);
        let eq_k = build_eq_table_circuit(tb, rk);
        let gamma_c = ks.challenge_ext2(tb, 1)[0];
        let mut entries = Vec::with_capacity(7 * 17 * 2);
        let mut target = zero_c;
        let mut p = one_c;
        for col in 0..7usize {
            let pt = CircuitExt2::mul(tb, p, term[col]);
            target = CircuitExt2::add(tb, target, pt);
            for k in 0..17usize {
                let w = CircuitExt2::mul(tb, p, eq_k[k]);
                let cell = match col {
                    0 => lo.r1_row_sc + k * 6,
                    1 => lo.r1_row_sc + k * 6 + 2,
                    2 => lo.r1_row_sc + k * 6 + 4,
                    3 => lo.rx_pt + k * 2,
                    4 => lo.rx_sq + k * 2,
                    5 => lo.r1_row_claims + k * 2,
                    _ => lo.r1_row_claims + (k + 1) * 2,
                };
                push_v_ext2_entry(tb, &mut entries, cell, w);
            }
            if col + 1 < 7 {
                p = CircuitExt2::mul(tb, p, gamma_c);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: rs.to_vec(),
            entries,
            target,
        });
    }

    // 4. `SC_DOT_ROUNDS`
    {
        let tau = ks.challenge_ext2(tb, 5 + log_n);
        let (r_pt, term) =
            verify_deg4_zero_sc_circuit::<5, _>(tb, ks, proof_bytes, &tau, |tb, x| {
                let [c0, c2, r, cl0, cl1] = *x;
                let two_c0 = CircuitExt2::add(tb, c0, c0);
                let t0 = CircuitExt2::sub(tb, cl0, two_c0);
                let c1 = CircuitExt2::sub(tb, t0, c2);
                let rc1 = CircuitExt2::mul(tb, r, c1);
                let rr = CircuitExt2::mul(tb, r, r);
                let rrc2 = CircuitExt2::mul(tb, rr, c2);
                let s0 = CircuitExt2::sub(tb, cl1, c0);
                let s1 = CircuitExt2::sub(tb, s0, rc1);
                CircuitExt2::sub(tb, s1, rrc2)
            });
        let (rk, rs) = r_pt.split_at(5);
        let eq_k = build_eq_table_circuit(tb, rk);
        let gamma_c = ks.challenge_ext2(tb, 1)[0];
        let mut entries = Vec::with_capacity(5 * 32 * 2);
        let mut target = zero_c;
        let mut p = one_c;
        for col in 0..5usize {
            let pt = CircuitExt2::mul(tb, p, term[col]);
            target = CircuitExt2::add(tb, target, pt);
            for k in 0..17usize {
                let w = CircuitExt2::mul(tb, p, eq_k[k]);
                let cell = match col {
                    0 => lo.r1_col_sc + k * 4,
                    1 => lo.r1_col_sc + k * 4 + 2,
                    2 => lo.rcol_pt + k * 2,
                    3 => lo.r1_col_claims + k * 2,
                    _ => lo.r1_col_claims + (k + 1) * 2,
                };
                push_v_ext2_entry(tb, &mut entries, cell, w);
            }
            for k in 0..15usize {
                let w = CircuitExt2::mul(tb, p, eq_k[17 + k]);
                let cell = match col {
                    0 => lo.r2_sc + k * 4,
                    1 => lo.r2_sc + k * 4 + 2,
                    2 => lo.r2col_pt + k * 2,
                    3 => lo.r2_claims + k * 2,
                    _ => lo.r2_claims + (k + 1) * 2,
                };
                push_v_ext2_entry(tb, &mut entries, cell, w);
            }
            if col + 1 < 5 {
                p = CircuitExt2::mul(tb, p, gamma_c);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: rs.to_vec(),
            entries,
            target,
        });
    }

    // 5. `SC_MUL3`
    {
        let rows = build_mul3_rows_circuit(tb, lo);
        let tau = ks.challenge_ext2(tb, 9 + log_n);
        let (r_pt, term) =
            verify_deg4_zero_sc_circuit::<4, _>(tb, ks, proof_bytes, &tau, |tb, x| {
                let ab = CircuitExt2::mul(tb, x[0], x[1]);
                let abc = CircuitExt2::mul(tb, ab, x[2]);
                CircuitExt2::sub(tb, x[3], abc)
            });
        let (rk, rs) = r_pt.split_at(9);
        // Only `264` active rows out of `512` (`eq_lo[0..256]` + `eq_hi[0..2]`)!
        let eq_lo = build_eq_table_circuit(tb, &rk[0..8]);
        let r8 = rk[8];
        let one_m_r8 = CircuitExt2::sub(tb, one_c, r8);
        let eq_k: Vec<CircuitExt2> = (0..rows.len())
            .map(|k| {
                if k < 256 {
                    CircuitExt2::mul(tb, one_m_r8, eq_lo[k])
                } else {
                    CircuitExt2::mul(tb, r8, eq_lo[k - 256])
                }
            })
            .collect();
        let gamma_c = ks.challenge_ext2(tb, 1)[0];
        let mut entries = Vec::with_capacity(rows.len() * 6);
        let mut target = zero_c;
        let mut const_acc = zero_c;
        let mut p = one_c;
        for c in 0..4usize {
            let pt = CircuitExt2::mul(tb, p, term[c]);
            target = CircuitExt2::add(tb, target, pt);
            for (k, row) in rows.iter().enumerate() {
                if !matches!(row[c], VTermCircuit::Zero) {
                    let w = CircuitExt2::mul(tb, p, eq_k[k]);
                    row[c].add_to_entries(tb, &mut entries, w, &mut const_acc);
                }
            }
            if c + 1 < 4 {
                p = CircuitExt2::mul(tb, p, gamma_c);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: rs.to_vec(),
            entries,
            target: CircuitExt2::sub(tb, target, const_acc),
        });
    }

    // 6. `SC_EQ1_PROD`
    {
        let rows = build_eq1_prod_rows_circuit(tb, lo);
        let tau = ks.challenge_ext2(tb, 6 + log_n);
        let (r_pt, term) =
            verify_deg4_zero_sc_circuit::<4, _>(tb, ks, proof_bytes, &tau, |tb, x| {
                let [p, a, b, out] = *x;
                let ab = CircuitExt2::mul(tb, a, b);
                let two_ab = CircuitExt2::add(tb, ab, ab);
                let s0 = CircuitExt2::sub(tb, two_ab, a);
                let s1 = CircuitExt2::sub(tb, s0, b);
                let eq_ab = CircuitExt2::add(tb, s1, one_c);
                let prod = CircuitExt2::mul(tb, p, eq_ab);
                CircuitExt2::sub(tb, out, prod)
            });
        let (rk, rs) = r_pt.split_at(6);
        let eq_k = build_eq_table_circuit(tb, rk);
        let gamma_c = ks.challenge_ext2(tb, 1)[0];
        let mut entries = Vec::with_capacity(rows.len() * 8);
        let mut target = zero_c;
        let mut const_acc = zero_c;
        let mut p = one_c;
        for c in 0..4usize {
            let pt = CircuitExt2::mul(tb, p, term[c]);
            target = CircuitExt2::add(tb, target, pt);
            for (k, row) in rows.iter().enumerate() {
                let w = CircuitExt2::mul(tb, p, eq_k[k]);
                row[c].add_to_entries(tb, &mut entries, w, &mut const_acc);
            }
            if c + 1 < 4 {
                p = CircuitExt2::mul(tb, p, gamma_c);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: rs.to_vec(),
            entries,
            target: CircuitExt2::sub(tb, target, const_acc),
        });
    }

    // 7. `SC_TRIPLE_DOTS`
    {
        let tau_td = ks.challenge_ext2(tb, log_n);
        let mu_seed = ks.challenge_ext2(tb, 1)[0];
        let mut mu = [one_c; 10];
        for i in 1..10usize {
            mu[i] = CircuitExt2::mul(tb, mu[i - 1], mu_seed);
        }
        let (terms, lhs_entries) = build_triple_dot_spec_circuit(tb, lo, &mu);
        let lhs_val = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        v_claims.push(SparseVClaim {
            slot_pt: tau_td.clone(),
            entries: lhs_entries,
            target: lhs_val,
        });

        const TD_VARS: usize = 10;
        let mut running = lhs_val;
        let mut r_idx = Vec::with_capacity(TD_VARS);
        for _round in 0..TD_VARS {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
            let [c0, c2, c3] = [msg[0], msg[1], msg[2]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let t1 = CircuitExt2::sub(tb, t0, c2);
            let c1 = CircuitExt2::sub(tb, t1, c3);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_idx.push(r);
            let p3 = CircuitExt2::mul(tb, r, c3);
            let s2 = CircuitExt2::add(tb, c2, p3);
            let p2 = CircuitExt2::mul(tb, r, s2);
            let s1 = CircuitExt2::add(tb, c1, p2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let mut r_slot = Vec::with_capacity(log_n);
        for _round in 0..log_n {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 4);
            let [c0, c2, c3, c4] = [msg[0], msg[1], msg[2], msg[3]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let t1 = CircuitExt2::sub(tb, t0, c2);
            let t2 = CircuitExt2::sub(tb, t1, c3);
            let c1 = CircuitExt2::sub(tb, t2, c4);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_slot.push(r);
            let p4 = CircuitExt2::mul(tb, r, c4);
            let s3 = CircuitExt2::add(tb, c3, p4);
            let p3 = CircuitExt2::mul(tb, r, s3);
            let s2 = CircuitExt2::add(tb, c2, p3);
            let p2 = CircuitExt2::mul(tb, r, s2);
            let s1 = CircuitExt2::add(tb, c1, p2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let fin = ks.receive_ext2_group(tb, proof_bytes, 3);
        let eq_s = eval_eq_circuit(tb, &tau_td, &r_slot);
        let f01 = CircuitExt2::mul(tb, fin[0], fin[1]);
        let f012 = CircuitExt2::mul(tb, f01, fin[2]);
        let lhs = CircuitExt2::mul(tb, eq_s, f012);
        CircuitExt2::assert_eq(tb, lhs, running);

        // Only `682` active terms (`eq_lo[0..256] ⊗ eq_hi[0..4]`)!
        let eq_lo = build_eq_table_circuit(tb, &r_idx[0..8]);
        let eq_hi = build_eq_table_circuit(tb, &r_idx[8..TD_VARS]);
        let eq_idx: Vec<CircuitExt2> = (0..terms.len())
            .map(|k| CircuitExt2::mul(tb, eq_hi[k >> 8], eq_lo[k & 255]))
            .collect();
        let gamma_c = ks.challenge_ext2(tb, 1)[0];
        let mut entries = Vec::with_capacity(terms.len() * 5);
        let mut target = zero_c;
        let mut const_acc = zero_c;
        let mut p = one_c;
        for c in 0..3usize {
            let pt = CircuitExt2::mul(tb, p, fin[c]);
            target = CircuitExt2::add(tb, target, pt);
            for (k, t) in terms.iter().enumerate() {
                if !matches!(t[c], VTermCircuit::Zero) {
                    let w = CircuitExt2::mul(tb, p, eq_idx[k]);
                    t[c].add_to_entries(tb, &mut entries, w, &mut const_acc);
                }
            }
            if c + 1 < 3 {
                p = CircuitExt2::mul(tb, p, gamma_c);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_slot,
            entries,
            target: CircuitExt2::sub(tb, target, const_acc),
        });
    }

    // 8. `SC_H_LANE`
    {
        let mut gp_pows = [one_c; RING_DEGREE_V2 + 1];
        for k in 1..=RING_DEGREE_V2 {
            gp_pows[k] = CircuitExt2::mul(tb, gp_pows[k - 1], gamma_p);
        }
        let gp_mod = CircuitExt2::add(tb, gp_pows[RING_DEGREE_V2], one_c);

        let mut running = h_lane_claim;
        let mut r_tg = Vec::with_capacity(6);
        for _round in 0..6usize {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let [c0, c2] = [msg[0], msg[1]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let c1 = CircuitExt2::sub(tb, t0, c2);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_tg.push(r);
            let rc2 = CircuitExt2::mul(tb, r, c2);
            let s1 = CircuitExt2::add(tb, c1, rc2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let mut r_d = Vec::with_capacity(6);
        for _round in 0..6usize {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
            let [c0, c2] = [msg[0], msg[1]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let c1 = CircuitExt2::sub(tb, t0, c2);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_d.push(r);
            let rc2 = CircuitExt2::mul(tb, r, c2);
            let s1 = CircuitExt2::add(tb, c1, rc2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }

        // Factored `eval_h_lane_kernels` (`O(64)` instead of `O(64^2)`!):
        // `km = sum_{tg=0}^{63} eq_tg[tg] * w_m[tg]` using the same `O(64)` negacyclic recurrence on `y = gp^{-4}`!
        // Wait: `y_pows[k] = (gamma_p^4)^{-k}`, and `km = sum_{tg, d} eq_tg[tg] * eq_d[d] * (± y_pows[(tg+d) mod 64])`!
        let (km, kc) = {
            let gp4 = gp_pows[4];
            let gp4_inv = CircuitExt2::inv_checked(tb, gp4);
            let mut y_pows = [one_c; SUBRING_DEGREE_V2];
            for k in 1..SUBRING_DEGREE_V2 {
                y_pows[k] = CircuitExt2::mul(tb, y_pows[k - 1], gp4_inv);
            }
            let y64 = CircuitExt2::mul(tb, y_pows[SUBRING_DEGREE_V2 - 1], gp4_inv);
            let y_mod = CircuitExt2::add(tb, y64, one_c);
            let eq_tg = build_eq_table_circuit(tb, &r_tg);
            let eq_d = build_eq_table_circuit(tb, &r_d);

            // `w_d[tg] = sum_{d=0}^{63} eq_d[d] * (± y^{(tg+d) mod 64})` in `O(64)`!
            let mut cur_wd = zero_c;
            for d in 0..SUBRING_DEGREE_V2 {
                let t = CircuitExt2::mul(tb, eq_d[d], y_pows[d]);
                cur_wd = CircuitExt2::add(tb, cur_wd, t);
            }
            let mut km_acc = CircuitExt2::mul(tb, eq_tg[0], cur_wd);
            let mut kc_acc = CircuitExt2::mul(tb, eq_tg[0], eq_d[0]);
            for tg in 1..SUBRING_DEGREE_V2 {
                let yw = CircuitExt2::mul(tb, gp4_inv, cur_wd);
                let wrap = CircuitExt2::mul(tb, y_mod, eq_d[SUBRING_DEGREE_V2 - tg]);
                cur_wd = CircuitExt2::sub(tb, yw, wrap);
                let tk = CircuitExt2::mul(tb, eq_tg[tg], cur_wd);
                km_acc = CircuitExt2::add(tb, km_acc, tk);
                let tc = CircuitExt2::mul(tb, eq_tg[tg], eq_d[SUBRING_DEGREE_V2 - tg]);
                kc_acc = CircuitExt2::sub(tb, kc_acc, tc);
            }
            (km_acc, kc_acc)
        };

        let mut r_slot_h = Vec::with_capacity(log_n);
        for _round in 0..log_n {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 4);
            let [c0, c2, c3, c4] = [msg[0], msg[1], msg[2], msg[3]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, running, two_c0);
            let t1 = CircuitExt2::sub(tb, t0, c2);
            let t2 = CircuitExt2::sub(tb, t1, c3);
            let c1 = CircuitExt2::sub(tb, t2, c4);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_slot_h.push(r);
            let p4 = CircuitExt2::mul(tb, r, c4);
            let s3 = CircuitExt2::add(tb, c3, p4);
            let p3 = CircuitExt2::mul(tb, r, s3);
            let s2 = CircuitExt2::add(tb, c2, p3);
            let p2 = CircuitExt2::mul(tb, r, s2);
            let s1 = CircuitExt2::add(tb, c1, p2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            running = CircuitExt2::add(tb, c0, p1);
        }
        let h_fin = ks.receive_ext2_group(tb, proof_bytes, 3);
        {
            let eq_s = eval_eq_circuit(tb, r_slot_a1, &r_slot_h);
            let h01 = CircuitExt2::mul(tb, h_fin[0], h_fin[1]);
            let h012 = CircuitExt2::mul(tb, h01, h_fin[2]);
            let lhs = CircuitExt2::mul(tb, eq_s, h012);
            CircuitExt2::assert_eq(tb, lhs, running);
        }
        {
            let neg_km = CircuitExt2::sub(tb, zero_c, km);
            let mut entries = Vec::with_capacity(8);
            for u in 0..4usize {
                let mut w = CircuitExt2::mul(tb, neg_km, gp_pows[RING_DEGREE_V2 - u]);
                if u == 0 {
                    let kc_mod = CircuitExt2::mul(tb, kc, gp_mod);
                    w = CircuitExt2::add(tb, w, kc_mod);
                }
                push_v_ext2_entry(tb, &mut entries, lo.eq2_u + 2 * u, w);
            }
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_h.clone(),
                entries,
                target: h_fin[0],
            });
        }

        let beta_td = ks.challenge_ext2(tb, 1)[0];
        let eq_tg_lo = build_eq_table_circuit(tb, &r_tg[0..3]);
        let eq_tg_hi = build_eq_table_circuit(tb, &r_tg[3..6]);
        let eq_d_lo = build_eq_table_circuit(tb, &r_d[0..3]);
        let eq_d_hi = build_eq_table_circuit(tb, &r_d[3..6]);
        let mut run_td = {
            let bh = CircuitExt2::mul(tb, beta_td, h_fin[2]);
            CircuitExt2::add(tb, h_fin[1], bh)
        };
        let mut r_slot_td2 = Vec::with_capacity(log_n);
        for _round in 0..log_n {
            let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
            let [c0, c2, c3] = [msg[0], msg[1], msg[2]];
            let two_c0 = CircuitExt2::add(tb, c0, c0);
            let t0 = CircuitExt2::sub(tb, run_td, two_c0);
            let t1 = CircuitExt2::sub(tb, t0, c2);
            let c1 = CircuitExt2::sub(tb, t1, c3);
            let r = ks.challenge_ext2(tb, 1)[0];
            r_slot_td2.push(r);
            let p3 = CircuitExt2::mul(tb, r, c3);
            let s2 = CircuitExt2::add(tb, c2, p3);
            let p2 = CircuitExt2::mul(tb, r, s2);
            let s1 = CircuitExt2::add(tb, c1, p2);
            let p1 = CircuitExt2::mul(tb, r, s1);
            run_td = CircuitExt2::add(tb, c0, p1);
        }
        let td_fin = ks.receive_ext2_group(tb, proof_bytes, 4);
        {
            let eq_s = eval_eq_circuit(tb, &r_slot_h, &r_slot_td2);
            let p01 = CircuitExt2::mul(tb, td_fin[0], td_fin[1]);
            let p23 = CircuitExt2::mul(tb, td_fin[2], td_fin[3]);
            let bp23 = CircuitExt2::mul(tb, beta_td, p23);
            let sum = CircuitExt2::add(tb, p01, bp23);
            let lhs = CircuitExt2::mul(tb, eq_s, sum);
            CircuitExt2::assert_eq(tb, lhs, run_td);
        }
        let g_td = ks.challenge_ext2(tb, 1)[0];
        let mut entries = Vec::with_capacity(64);
        let mut target = zero_c;
        let mut p = one_c;
        let specs = [
            (lo.eq2_tg_hi, &eq_tg_hi),
            (lo.eq2_tg_lo, &eq_tg_lo),
            (lo.delta2_hi, &eq_d_hi),
            (lo.delta2_lo, &eq_d_lo),
        ];
        for (idx, &(off, eq_w)) in specs.iter().enumerate() {
            let pt = CircuitExt2::mul(tb, p, td_fin[idx]);
            target = CircuitExt2::add(tb, target, pt);
            for j in 0..8usize {
                let w = CircuitExt2::mul(tb, p, eq_w[j]);
                push_v_ext2_entry(tb, &mut entries, off + 2 * j, w);
            }
            if idx + 1 < 4 {
                p = CircuitExt2::mul(tb, p, g_td);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_slot_td2,
            entries,
            target,
        });
    }

    v_claims
}
