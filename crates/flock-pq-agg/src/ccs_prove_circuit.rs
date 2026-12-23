//! In-circuit `SpendCcs` Region-2 (`const_reg2`, `q1_reg2`) + `q2_eval` (`q2_a1`, `q2_p`)
//! Swap-Summation + Binary Product-Tree GKR verifier matching
//! `fluxe_batch_statement::ccs_prove::verify_ccs_and_q2_evals` bit-for-bit!
//!
//! Uses:
//! - Factored `eq_lo[0..64] ⊗ eq_hi[0..2048]` (`2,110` Ext2Muls instead of `131,072`!) and
//!   `dot_public_matrix_with_ext2_slot_dot` on the 2 Merkle alignments (`s in {13, 45}`) so
//!   `eval_spend_ccs_reg2_point_circuit` costs `< 6M` words instead of `200M+`!
//! - 4-level Karatsuba negacyclic convolution (`256 -> 16`) for `A_1 * eq(r_c2_msb)` (`~3M` words!).
//! - Batch-invariant [`CcsFeeBinding`] public input verified natively in `< 0.5 ms` (`0` extra words).

use flock_field::F128;
use fluxe_batch_statement::ccs_prove::{
    SPEND_CCS_REG2_ROWS, digest_cell_to_reg2_row, reg2_row_to_code,
};
use fluxe_batch_statement::config::{FluxeBaseField, FluxeExtField};
use fluxe_batch_statement::field::eq_eval_table;
use fluxe_batch_statement::v2_layout::{
    V3_OFF_BETA1_HI, V3_OFF_BETA1_LO, V3_OFF_CONST_REG2, V3_OFF_DELTA1_HI, V3_OFF_DELTA1_LO,
    V3_OFF_DIGESTS, V3_OFF_ETA, V3_OFF_ETA_SQ, V3_OFF_Q1_REG2, V3_OFF_Q2_A1, V3_OFF_Q2_P,
    V3_OFF_R2COL_PT, V3_OFF_RCOL_PT, V3_OFF_RX_PT, V_OFF_BETA1_HI, V_OFF_BETA1_LO,
    V_OFF_CONST_REG2, V_OFF_DELTA1_HI, V_OFF_DELTA1_LO, V_OFF_DIGESTS, V_OFF_ETA, V_OFF_ETA_SQ,
    V_OFF_Q1_REG2, V_OFF_Q2_A1, V_OFF_Q2_P, V_OFF_R2COL_PT, V_OFF_RCOL_PT, V_OFF_RX_PT,
};
use jolt_field::{Ring, Zero};
use pq_fold::v2::{FoldParamsV2, M1_RINGS, RANK_V2, S64_DIM};
use pq_fold::v3::FoldParamsV3;
use pq_ring::{RING_DIM_256, Rq256};
use pq_spend_circuit::{
    CircuitParams, HASH_BITS, HASH_FP_ELEMS, MERKLE_DEPTH, NOTE_TOTAL_BITS, PRF_INPUT_BITS, layout,
};
use pq_wire::PublicInputs;

use crate::circuit::{BuildMode, TraceBuilder};
use crate::coupling::Fp64Ext2;
use crate::fold_sponge_circuit::{SparseVClaim, alloc_public_ext2, bind_ext2_as_public};
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit,
    dot_public_matrix_with_ext2_slot_dot, eval_eq_circuit,
};
use crate::tables::{FP64_MODULUS, WeightCrtTable, fp64_sub};

/// Native Stage-B public-input binding for `SpendCcs` Region-2 public fee bits (`pubs[slot].fee`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CcsFeeBinding {
    pub r_i_reg2: Vec<Fp64Ext2>,
    pub eq_fee_bits: [Fp64Ext2; 64],
    pub pub_fee_val: Fp64Ext2,
}

impl CcsFeeBinding {
    /// Native `O(N)` Stage-B verifier check against `pubs` (`< 0.5 ms` at `N = 65,536`).
    pub fn verify_against_pubs(&self, pubs: &[PublicInputs]) -> bool {
        let n = pubs.len();
        let log_n = n.ilog2() as usize;
        if self.r_i_reg2.len() != log_n {
            return false;
        }
        let r_jolt: Vec<FluxeExtField> = self
            .r_i_reg2
            .iter()
            .map(|e| {
                FluxeExtField::new(FluxeBaseField::from_u64(e.c0), FluxeBaseField::from_u64(e.c1))
            })
            .collect();
        let eq_ri = eq_eval_table(&r_jolt);
        let eq_fee: [FluxeExtField; 64] = std::array::from_fn(|b| {
            FluxeExtField::new(
                FluxeBaseField::from_u64(self.eq_fee_bits[b].c0),
                FluxeBaseField::from_u64(self.eq_fee_bits[b].c1),
            )
        });
        let mut acc = FluxeExtField::zero();
        for (slot, pub_i) in pubs.iter().enumerate() {
            let mut fee = pub_i.fee;
            let mut local = FluxeExtField::zero();
            while fee != 0 {
                let b = fee.trailing_zeros() as usize;
                local += eq_fee[b];
                fee &= fee - 1;
            }
            acc += eq_ri[slot] * local;
        }
        let exp = Fp64Ext2::new(acc.c0().to_canonical_u64(), acc.c1().to_canonical_u64());
        exp == self.pub_fee_val
    }
}

/// Output of [`verify_ccs_and_q2_evals_circuit`].
pub(crate) struct CcsCircuitOutput {
    pub v_claims: Vec<SparseVClaim>,
    pub fee_binding: CcsFeeBinding,
}

#[inline]
fn mul_ext_i_circuit(tb: &mut TraceBuilder<'_>, a: CircuitExt2) -> CircuitExt2 {
    let two_c1 = tb.emit_add_sub(a.c1, a.c1, false);
    CircuitExt2 {
        c0: two_c1,
        c1: a.c0,
    }
}

#[inline]
pub(crate) fn push_v_ext2_entry(
    tb: &mut TraceBuilder<'_>,
    entries: &mut Vec<(usize, CircuitExt2)>,
    cell: usize,
    w: CircuitExt2,
) {
    entries.push((cell, w));
    entries.push((cell + 1, mul_ext_i_circuit(tb, w)));
}

#[inline]
fn eq_table_msb_circuit(tb: &mut TraceBuilder<'_>, r_msb: &[CircuitExt2]) -> Vec<CircuitExt2> {
    let r_lsb: Vec<CircuitExt2> = r_msb.iter().rev().copied().collect();
    build_eq_table_circuit(tb, &r_lsb)
}

fn verify_deg2_dot_sc_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    d: usize,
    mut claim: CircuitExt2,
) -> (Vec<CircuitExt2>, CircuitExt2) {
    let mut r_lsb = Vec::with_capacity(d);
    for _round in 0..d {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        let [c0, c2] = [msg[0], msg[1]];
        let two_c0 = CircuitExt2::add(tb, c0, c0);
        let t0 = CircuitExt2::sub(tb, claim, two_c0);
        let c1 = CircuitExt2::sub(tb, t0, c2);
        let r = ks.challenge_ext2(tb, 1)[0];
        r_lsb.push(r);
        let r_c2 = CircuitExt2::mul(tb, r, c2);
        let inner = CircuitExt2::add(tb, c1, r_c2);
        let r_in = CircuitExt2::mul(tb, r, inner);
        claim = CircuitExt2::add(tb, c0, r_in);
    }
    (r_lsb, claim)
}

fn verify_deg3_prod_sc_circuit<F>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    d: usize,
    mut claim: CircuitExt2,
    eval_e: F,
) -> (Vec<CircuitExt2>, CircuitExt2, CircuitExt2)
where
    F: FnOnce(&mut TraceBuilder<'_>, &[CircuitExt2]) -> CircuitExt2,
{
    let mut r_lsb = Vec::with_capacity(d);
    for _round in 0..d {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 3);
        let [c0, c2, c3] = [msg[0], msg[1], msg[2]];
        let two_c0 = CircuitExt2::add(tb, c0, c0);
        let t0 = CircuitExt2::sub(tb, claim, two_c0);
        let t1 = CircuitExt2::sub(tb, t0, c2);
        let c1 = CircuitExt2::sub(tb, t1, c3);
        let r = ks.challenge_ext2(tb, 1)[0];
        r_lsb.push(r);
        let p3 = CircuitExt2::mul(tb, r, c3);
        let s2 = CircuitExt2::add(tb, c2, p3);
        let p2 = CircuitExt2::mul(tb, r, s2);
        let s1 = CircuitExt2::add(tb, c1, p2);
        let p1 = CircuitExt2::mul(tb, r, s1);
        claim = CircuitExt2::add(tb, c0, p1);
    }
    let finals = ks.receive_ext2_group(tb, proof_bytes, 2);
    let e_val = eval_e(tb, &r_lsb);
    let ab = CircuitExt2::mul(tb, finals[0], finals[1]);
    let lhs = CircuitExt2::mul(tb, e_val, ab);
    CircuitExt2::assert_eq(tb, lhs, claim);
    (r_lsb, finals[0], finals[1])
}

fn verify_deg4_triples_sc_circuit<F>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    d: usize,
    num_triples: usize,
    mut claim: CircuitExt2,
    eval_e: F,
) -> (Vec<CircuitExt2>, Vec<[CircuitExt2; 3]>)
where
    F: FnOnce(&mut TraceBuilder<'_>, &[CircuitExt2]) -> CircuitExt2,
{
    let mut r_lsb = Vec::with_capacity(d);
    for _round in 0..d {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 4);
        let [c0, c2, c3, c4] = [msg[0], msg[1], msg[2], msg[3]];
        let two_c0 = CircuitExt2::add(tb, c0, c0);
        let t0 = CircuitExt2::sub(tb, claim, two_c0);
        let t1 = CircuitExt2::sub(tb, t0, c2);
        let t2 = CircuitExt2::sub(tb, t1, c3);
        let c1 = CircuitExt2::sub(tb, t2, c4);
        let r = ks.challenge_ext2(tb, 1)[0];
        r_lsb.push(r);
        let p4 = CircuitExt2::mul(tb, r, c4);
        let s3 = CircuitExt2::add(tb, c3, p4);
        let p3 = CircuitExt2::mul(tb, r, s3);
        let s2 = CircuitExt2::add(tb, c2, p3);
        let p2 = CircuitExt2::mul(tb, r, s2);
        let s1 = CircuitExt2::add(tb, c1, p2);
        let p1 = CircuitExt2::mul(tb, r, s1);
        claim = CircuitExt2::add(tb, c0, p1);
    }
    let flat = ks.receive_ext2_group(tb, proof_bytes, num_triples * 3);
    let mut out = Vec::with_capacity(num_triples);
    let mut sum_triples = CircuitExt2::zero(tb);
    for chunk in flat.chunks_exact(3) {
        out.push([chunk[0], chunk[1], chunk[2]]);
        let ab = CircuitExt2::mul(tb, chunk[0], chunk[1]);
        let abc = CircuitExt2::mul(tb, ab, chunk[2]);
        sum_triples = CircuitExt2::add(tb, sum_triples, abc);
    }
    let e_val = eval_e(tb, &r_lsb);
    let lhs = CircuitExt2::mul(tb, e_val, sum_triples);
    CircuitExt2::assert_eq(tb, lhs, claim);
    (r_lsb, out)
}

#[derive(Clone, Copy)]
enum LeafSpecCircuit {
    ConstOne,
    Linear {
        v_cell: usize,
        coeff: CircuitExt2,
        offset: CircuitExt2,
    },
    QuadPair {
        v_cell_a: usize,
        v_cell_b: usize,
        c_ab: CircuitExt2,
        c_a: CircuitExt2,
        c_b: CircuitExt2,
        c_0: CircuitExt2,
    },
}

impl LeafSpecCircuit {
    fn eq_fixed(tb: &mut TraceBuilder<'_>, v_cell: usize, q: CircuitExt2) -> Self {
        let one = CircuitExt2::one(tb);
        let two_q = CircuitExt2::add(tb, q, q);
        Self::Linear {
            v_cell,
            coeff: CircuitExt2::sub(tb, two_q, one),
            offset: CircuitExt2::sub(tb, one, q),
        }
    }

    fn eq_pair(tb: &mut TraceBuilder<'_>, v_cell_a: usize, v_cell_b: usize) -> Self {
        let one = CircuitExt2::one(tb);
        let neg_one = CircuitExt2::from_const(tb, Fp64Ext2::from_base(FP64_MODULUS - 1));
        let two = CircuitExt2::from_const(tb, Fp64Ext2::from_base(2));
        Self::QuadPair {
            v_cell_a,
            v_cell_b,
            c_ab: two,
            c_a: neg_one,
            c_b: neg_one,
            c_0: one,
        }
    }
}

fn verify_product_tree_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_n: usize,
    leaves: &[LeafSpecCircuit],
    r_slot_lsb: &[CircuitExt2],
    mut claim: CircuitExt2,
    v_claims: &mut Vec<SparseVClaim>,
) {
    let pad_l = leaves.len().next_power_of_two();
    let log_l = pad_l.ilog2() as usize;
    let mut pad_leaves = leaves.to_vec();
    pad_leaves.resize(pad_l, LeafSpecCircuit::ConstOne);

    let mut cur_idx_pt: Vec<CircuitExt2> = Vec::new();
    let mut cur_slot_pt: Vec<CircuitExt2> = r_slot_lsb.to_vec();

    for lvl in (1..=log_l).rev() {
        let cur_vars = log_l - lvl;
        let (pt_lsb, left_val, right_val) = verify_deg3_prod_sc_circuit(
            tb,
            ks,
            proof_bytes,
            cur_vars + log_n,
            claim,
            |tb, pt| {
                let (idx_p, slot_p) = pt.split_at(cur_vars);
                let ei = eval_eq_circuit(tb, &cur_idx_pt, idx_p);
                let es = eval_eq_circuit(tb, &cur_slot_pt, slot_p);
                CircuitExt2::mul(tb, ei, es)
            },
        );
        let (next_idx_hi, next_slot) = pt_lsb.split_at(cur_vars);
        let alpha = ks.challenge_ext2(tb, 1)[0];
        let mut next_idx = Vec::with_capacity(cur_vars + 1);
        next_idx.push(alpha);
        next_idx.extend_from_slice(next_idx_hi);
        cur_idx_pt = next_idx;
        cur_slot_pt = next_slot.to_vec();
        let diff = CircuitExt2::sub(tb, right_val, left_val);
        let scaled = CircuitExt2::mul(tb, alpha, diff);
        claim = CircuitExt2::add(tb, left_val, scaled);
    }

    let eq_leaf = build_eq_table_circuit(tb, &cur_idx_pt);
    let mut has_quad = false;
    let mut lin_entries: Vec<(usize, CircuitExt2)> = Vec::new();
    let mut const_part = CircuitExt2::zero(tb);
    for (k, leaf) in pad_leaves.iter().enumerate() {
        let wk = eq_leaf[k];
        match *leaf {
            LeafSpecCircuit::ConstOne => {
                const_part = CircuitExt2::add(tb, const_part, wk);
            }
            LeafSpecCircuit::Linear {
                v_cell,
                coeff,
                offset,
            } => {
                let wc = CircuitExt2::mul(tb, wk, coeff);
                push_v_ext2_entry(tb, &mut lin_entries, v_cell, wc);
                let wo = CircuitExt2::mul(tb, wk, offset);
                const_part = CircuitExt2::add(tb, const_part, wo);
            }
            LeafSpecCircuit::QuadPair {
                v_cell_a,
                v_cell_b,
                c_a,
                c_b,
                c_0,
                ..
            } => {
                has_quad = true;
                let wa = CircuitExt2::mul(tb, wk, c_a);
                let wb = CircuitExt2::mul(tb, wk, c_b);
                push_v_ext2_entry(tb, &mut lin_entries, v_cell_a, wa);
                push_v_ext2_entry(tb, &mut lin_entries, v_cell_b, wb);
                let w0 = CircuitExt2::mul(tb, wk, c_0);
                const_part = CircuitExt2::add(tb, const_part, w0);
            }
        }
    }

    if !has_quad {
        let target = CircuitExt2::sub(tb, claim, const_part);
        v_claims.push(SparseVClaim {
            slot_pt: cur_slot_pt,
            entries: lin_entries,
            target,
        });
    } else {
        let lin_val = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        v_claims.push(SparseVClaim {
            slot_pt: cur_slot_pt.clone(),
            entries: lin_entries,
            target: lin_val,
        });
        let t0 = CircuitExt2::sub(tb, claim, const_part);
        let quad_claim = CircuitExt2::sub(tb, t0, lin_val);

        let (q_pt_lsb, a_val, b_val) = verify_deg3_prod_sc_circuit(
            tb,
            ks,
            proof_bytes,
            log_l + log_n,
            quad_claim,
            |tb, pt| {
                let (k_p, s_p) = pt.split_at(log_l);
                let eq_k = build_eq_table_circuit(tb, k_p);
                let mut k_dot = CircuitExt2::zero(tb);
                for (k, leaf) in pad_leaves.iter().enumerate() {
                    if let LeafSpecCircuit::QuadPair { c_ab, .. } = *leaf {
                        let p0 = CircuitExt2::mul(tb, eq_k[k], eq_leaf[k]);
                        let p1 = CircuitExt2::mul(tb, p0, c_ab);
                        k_dot = CircuitExt2::add(tb, k_dot, p1);
                    }
                }
                let es = eval_eq_circuit(tb, &cur_slot_pt, s_p);
                CircuitExt2::mul(tb, es, k_dot)
            },
        );
        let (qk_pt, q_slot_pt) = q_pt_lsb.split_at(log_l);
        let eq_qk = build_eq_table_circuit(tb, qk_pt);
        let mut va_entries = Vec::new();
        let mut vb_entries = Vec::new();
        for (k, leaf) in pad_leaves.iter().enumerate() {
            if let LeafSpecCircuit::QuadPair {
                v_cell_a, v_cell_b, ..
            } = *leaf
            {
                push_v_ext2_entry(tb, &mut va_entries, v_cell_a, eq_qk[k]);
                push_v_ext2_entry(tb, &mut vb_entries, v_cell_b, eq_qk[k]);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: q_slot_pt.to_vec(),
            entries: va_entries,
            target: a_val,
        });
        v_claims.push(SparseVClaim {
            slot_pt: q_slot_pt.to_vec(),
            entries: vb_entries,
            target: b_val,
        });
    }
}

/// Factored evaluation of `(M_0(r_x, r_c), M_1(r_x, r_c), M_2(r_x, r_c))` at
/// `(eq_rx_reg2[0..1297], r_c_pub_lsb[0..17])` using `eq_lo[0..64] ⊗ eq_hi[0..2048]`
/// and `dot_public_matrix_with_ext2_slot_dot`!
fn eval_spend_ccs_reg2_point_circuit(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    params: &CircuitParams,
    eq_rx_reg2: &[CircuitExt2],
    r_c_pub_lsb: &[CircuitExt2],
) -> (CircuitExt2, CircuitExt2, CircuitExt2) {
    assert_eq!(r_c_pub_lsb.len(), 17);
    let zero_c = CircuitExt2::zero(tb);
    let eq_lo = build_eq_table_circuit(tb, &r_c_pub_lsb[0..6]); // 64
    let eq_hi = build_eq_table_circuit(tb, &r_c_pub_lsb[6..17]); // 2,048

    // Helper: `eq_rcol[idx] = eq_hi[idx >> 6] * eq_lo[idx & 63]`
    let eq_col = |tb: &mut TraceBuilder<'_>, idx: usize| -> CircuitExt2 {
        CircuitExt2::mul(tb, eq_hi[idx >> 6], eq_lo[idx & 63])
    };

    // Helper: `sum_{b=0}^{63} 2^b * eq_rcol[off + b]` for arbitrary `off` (splits across at most 2 `eq_hi` buckets!).
    // Precompute `pow2_lo_head[s] = sum_{b=0}^{63-s} 2^b * eq_lo[s + b]` and
    // `pow2_lo_tail[s] = sum_{b=64-s}^{63} 2^b * eq_lo[b - (64 - s)]` for the ONLY 3 shifts `s in {0, 13, 45}`!
    let precomp_pow2_shift = |tb: &mut TraceBuilder<'_>, s: usize| -> (CircuitExt2, CircuitExt2) {
        let mut head = zero_c;
        for b in 0..(64 - s) {
            let pw = tb.pub_const(F128::new(1u64 << b, 0));
            let t = CircuitExt2::mul_scalar(tb, eq_lo[s + b], pw);
            head = CircuitExt2::add(tb, head, t);
        }
        let mut tail = zero_c;
        for b in (64 - s)..64 {
            let pw = tb.pub_const(F128::new(1u64 << b, 0));
            let t = CircuitExt2::mul_scalar(tb, eq_lo[b - (64 - s)], pw);
            tail = CircuitExt2::add(tb, tail, t);
        }
        (head, tail)
    };
    let (p2_h0, _) = precomp_pow2_shift(tb, 0);
    let (p2_h13, p2_t13) = precomp_pow2_shift(tb, 13);
    let (p2_h45, p2_t45) = precomp_pow2_shift(tb, 45);
    let dot_pow2_64_at = |tb: &mut TraceBuilder<'_>, off: usize| -> CircuitExt2 {
        let s = off & 63;
        let hi = off >> 6;
        match s {
            0 => CircuitExt2::mul(tb, eq_hi[hi], p2_h0),
            13 => {
                let a = CircuitExt2::mul(tb, eq_hi[hi], p2_h13);
                let b = CircuitExt2::mul(tb, eq_hi[hi + 1], p2_t13);
                CircuitExt2::add(tb, a, b)
            }
            45 => {
                let a = CircuitExt2::mul(tb, eq_hi[hi], p2_h45);
                let b = CircuitExt2::mul(tb, eq_hi[hi + 1], p2_t45);
                CircuitExt2::add(tb, a, b)
            }
            _ => {
                let mut acc = zero_c;
                for b in 0..64 {
                    let e = CircuitExt2::mul(tb, eq_hi[(off + b) >> 6], eq_lo[(off + b) & 63]);
                    let pw = tb.pub_const(F128::new(1u64 << b, 0));
                    let t = CircuitExt2::mul_scalar(tb, e, pw);
                    acc = CircuitExt2::add(tb, acc, t);
                }
                acc
            }
        }
    };

    // Helper: `dot_pow2_4` at `off` (`off % 4 == 0`, so never crosses a 64-element boundary!)
    let dot_pow2_4_at = |tb: &mut TraceBuilder<'_>, off: usize| -> CircuitExt2 {
        debug_assert!((off & 63) <= 60);
        let s = off & 63;
        let t3 = CircuitExt2::add(tb, eq_lo[s + 3], eq_lo[s + 3]);
        let t2 = CircuitExt2::add(tb, t3, eq_lo[s + 2]);
        let t2_2 = CircuitExt2::add(tb, t2, t2);
        let t1 = CircuitExt2::add(tb, t2_2, eq_lo[s + 1]);
        let t1_2 = CircuitExt2::add(tb, t1, t1);
        let lo_sum = CircuitExt2::add(tb, t1_2, eq_lo[s]);
        CircuitExt2::mul(tb, eq_hi[off >> 6], lo_sum)
    };

    let mut a0 = zero_c;
    let mut a1 = zero_c;
    let mut a2 = zero_c;

    // 1 & 2. Input & output note commitments (`56` rows, `NOTE_TOTAL_BITS = 896 = 14 * 64`, all `0 mod 64`!)
    // Precompute `T_note[r, w] = sum_{b=0}^{63} a_note[r, 64*w + b] * eq_lo[b]` (`196` public columns of len `64`)!
    {
        let mut cols = Vec::with_capacity(HASH_FP_ELEMS * 14);
        for r in 0..HASH_FP_ELEMS {
            let a_row = &params.a_note[r * NOTE_TOTAL_BITS..(r + 1) * NOTE_TOTAL_BITS];
            for w in 0..14usize {
                cols.push(
                    a_row[w * 64..(w + 1) * 64]
                        .iter()
                        .map(|v| v.to_u64())
                        .collect(),
                );
            }
        }
        let t_note = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &eq_lo, &cols);
        let note_specs: [(usize, Option<usize>); 4] = [
            (layout::OFF_IN_NOTE0, Some(layout::OFF_IN_CM0)),
            (layout::OFF_IN_NOTE1, Some(layout::OFF_IN_CM1)),
            (layout::OFF_OUT_NOTE0, None),
            (layout::OFF_OUT_NOTE1, None),
        ];
        let mut row = 0usize;
        for (note_off, cm_off_opt) in note_specs {
            debug_assert_eq!(note_off & 63, 0);
            let note_hi = note_off >> 6;
            for r in 0..HASH_FP_ELEMS {
                let mut dot = zero_c;
                for w in 0..14usize {
                    let t = CircuitExt2::mul(tb, eq_hi[note_hi + w], t_note[r * 14 + w]);
                    dot = CircuitExt2::add(tb, dot, t);
                }
                let val = if let Some(cm_off) = cm_off_opt {
                    let cm_v = dot_pow2_64_at(tb, cm_off + r * 64);
                    CircuitExt2::sub(tb, dot, cm_v)
                } else {
                    dot
                };
                let term = CircuitExt2::mul(tb, eq_rx_reg2[row], val);
                a2 = CircuitExt2::add(tb, a2, term);
                row += 1;
            }
        }
    }

    // 3. Lattice-PRF nullifiers (`28` rows, `NK_BITS = 256 = 4*64`, `NOTE_RHO_BITS = 256 = 4*64`, all `0 mod 64`!)
    {
        let mut cols = Vec::with_capacity(HASH_FP_ELEMS * 8);
        for r in 0..HASH_FP_ELEMS {
            let a_row = &params.a_prf[r * PRF_INPUT_BITS..(r + 1) * PRF_INPUT_BITS];
            for w in 0..8usize {
                cols.push(
                    a_row[w * 64..(w + 1) * 64]
                        .iter()
                        .map(|v| v.to_u64())
                        .collect(),
                );
            }
        }
        let t_prf = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &eq_lo, &cols);
        let mut row = 56usize;
        for (nk_off, rho_off) in [
            (layout::OFF_NK0, layout::OFF_IN_NOTE0 + 384),
            (layout::OFF_NK1, layout::OFF_IN_NOTE1 + 384),
        ] {
            debug_assert_eq!(nk_off & 63, 0);
            debug_assert_eq!(rho_off & 63, 0);
            let nk_hi = nk_off >> 6;
            let rho_hi = rho_off >> 6;
            for r in 0..HASH_FP_ELEMS {
                let mut dot = zero_c;
                for w in 0..4usize {
                    let t0 = CircuitExt2::mul(tb, eq_hi[nk_hi + w], t_prf[r * 8 + w]);
                    let t1 = CircuitExt2::mul(tb, eq_hi[rho_hi + w], t_prf[r * 8 + 4 + w]);
                    let s = CircuitExt2::add(tb, t0, t1);
                    dot = CircuitExt2::add(tb, dot, s);
                }
                let term = CircuitExt2::mul(tb, eq_rx_reg2[row], dot);
                a2 = CircuitExt2::add(tb, a2, term);
                row += 1;
            }
        }
    }

    // 4. Two depth-32 Ajtai Merkle paths (`896` rows = `64` compressions × `14` rows)!
    //    Every `cur_off` and `sib_off` has `off % 64 in {13, 45}`!
    //    For each shift `s in {13, 45}` and each `(r in 0..14, w in 0..15)`:
    //    chunk `w` (`eq_hi[(off >> 6) + w]`) hits a fixed public 64-element column of `A_L` & `A_R`
    //    against `eq_lo[0..64]`!
    //    Specifically, for `k = 0..896`: `off + k = ((off >> 6) + w) * 64 + lane` where
    //    `w = (s + k) >> 6 in 0..15` and `lane = (s + k) & 63 in 0..64`!
    //    So `sum_{k=0}^{895} A[r, k] * eq_rcol[off + k] = sum_{w=0}^{14} eq_hi[(off >> 6) + w] * T[s, r, w]`!
    {
        const SHIFTS: [usize; 2] = [13, 45];
        // Build `2 * 2 * 14 * 15 = 840` public columns of length `64` (`L` and `R`, `s in {13, 45}`):
        let mut cols_lr: Vec<Vec<u64>> = Vec::with_capacity(2 * 2 * HASH_FP_ELEMS * 15);
        for &s in &SHIFTS {
            for is_r in 0..2usize {
                for r in 0..HASH_FP_ELEMS {
                    let a_half = &params.a_merkle
                        [r * (2 * HASH_BITS) + is_r * HASH_BITS..r * (2 * HASH_BITS) + (is_r + 1) * HASH_BITS];
                    for w in 0..15usize {
                        let mut col = vec![0u64; 64];
                        for lane in 0..64usize {
                            let pos = w * 64 + lane;
                            if pos >= s && pos < s + HASH_BITS {
                                col[lane] = a_half[pos - s].to_u64();
                            }
                        }
                        cols_lr.push(col);
                    }
                }
            }
        }
        let t_lr = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, &eq_lo, &cols_lr);
        let t_at = |si: usize, is_r: usize, r: usize, w: usize| -> CircuitExt2 {
            t_lr[((si * 2 + is_r) * HASH_FP_ELEMS + r) * 15 + w]
        };

        // Accumulate `S_cur[si][r][w]` and `S_sib[si][r][w]` over all `64` `(path, level)` pairs!
        let mut sum_cur = [[[zero_c; 15]; HASH_FP_ELEMS]; 2];
        let mut sum_sib = [[[zero_c; 15]; HASH_FP_ELEMS]; 2];
        let mut row = 84usize;
        for path in 0..2usize {
            for level in 0..MERKLE_DEPTH {
                let cur_off = layout::merkle_cur_offset(path, level);
                let next_off = layout::merkle_next_cur_offset(path, level);
                let sib_off = layout::merkle_sib_offset(path, level);
                let dir_off = layout::merkle_dir_offset(path, level);
                let cur_si = if (cur_off & 63) == 13 { 0 } else { 1 };
                let sib_si = if (sib_off & 63) == 13 { 0 } else { 1 };
                debug_assert_eq!(cur_off & 63, SHIFTS[cur_si]);
                debug_assert_eq!(sib_off & 63, SHIFTS[sib_si]);
                let cur_hi = cur_off >> 6;
                let sib_hi = sib_off >> 6;
                let d_val = eq_col(tb, dir_off);

                let mut rx_dir_sum = zero_c;
                for r in 0..HASH_FP_ELEMS {
                    let e = eq_rx_reg2[row];
                    rx_dir_sum = CircuitExt2::add(tb, rx_dir_sum, e);
                    let next_v = dot_pow2_64_at(tb, next_off + r * 64);
                    let t_next = CircuitExt2::mul(tb, e, next_v);
                    a2 = CircuitExt2::add(tb, a2, t_next);
                    for w in 0..15usize {
                        let tc = CircuitExt2::mul(tb, e, eq_hi[cur_hi + w]);
                        sum_cur[cur_si][r][w] = CircuitExt2::add(tb, sum_cur[cur_si][r][w], tc);
                        let ts = CircuitExt2::mul(tb, e, eq_hi[sib_hi + w]);
                        sum_sib[sib_si][r][w] = CircuitExt2::add(tb, sum_sib[sib_si][r][w], ts);
                    }
                    row += 1;
                }
                let t_dir = CircuitExt2::mul(tb, rx_dir_sum, d_val);
                a0 = CircuitExt2::add(tb, a0, t_dir);
            }
        }
        // Final contraction of `sum_cur` and `sum_sib` against `T_L`, `T_R` (`1,680` Ext2Muls!):
        // `a1 += sum_{si, r, w} (T_L - T_R) * (sum_sib - sum_cur)`
        // `a2 -= sum_{si, r, w} (T_L * sum_cur + T_R * sum_sib)`
        for si in 0..2usize {
            for r in 0..HASH_FP_ELEMS {
                for w in 0..15usize {
                    let tl = t_at(si, 0, r, w);
                    let tr = t_at(si, 1, r, w);
                    let sc = sum_cur[si][r][w];
                    let ss = sum_sib[si][r][w];
                    let tl_m_tr = CircuitExt2::sub(tb, tl, tr);
                    let ss_m_sc = CircuitExt2::sub(tb, ss, sc);
                    let t_a1 = CircuitExt2::mul(tb, tl_m_tr, ss_m_sc);
                    a1 = CircuitExt2::add(tb, a1, t_a1);

                    let t_lc = CircuitExt2::mul(tb, tl, sc);
                    let t_rs = CircuitExt2::mul(tb, tr, ss);
                    let s_c = CircuitExt2::add(tb, t_lc, t_rs);
                    a2 = CircuitExt2::sub(tb, a2, s_c);
                }
            }
        }
    }

    // 5. Merkle root bit-packing (`14` rows: `980..994`)
    let mut row = 980usize;
    for r in 0..HASH_FP_ELEMS {
        let v = dot_pow2_64_at(tb, layout::OFF_ROOT + r * 64);
        let t = CircuitExt2::mul(tb, eq_rx_reg2[row], v);
        a2 = CircuitExt2::add(tb, a2, t);
        row += 1;
    }

    // 6. Public fee bits (`64` rows: `994..1058`, `OFF_FEE = 4096 = 64 * 64`)
    {
        let mut dot_fee = zero_c;
        for b in 0..64usize {
            let t = CircuitExt2::mul(tb, eq_rx_reg2[row], eq_lo[b]);
            dot_fee = CircuitExt2::add(tb, dot_fee, t);
            row += 1;
        }
        let t_fee = CircuitExt2::mul(tb, eq_hi[layout::OFF_FEE >> 6], dot_fee);
        a2 = CircuitExt2::add(tb, a2, t_fee);
    }

    // 7. 64-bit balance conservation (`47` rows: `1058..1105`)
    let two_w = tb.pub_const(F128::new(2, 0));
    let sixteen_w = tb.pub_const(F128::new(16, 0));
    let thirty_two_w = tb.pub_const(F128::new(32, 0));
    for k in 0..16usize {
        let mut lhs = {
            let n0 = dot_pow2_4_at(tb, layout::OFF_IN_NOTE0 + k * 4);
            let n1 = dot_pow2_4_at(tb, layout::OFF_IN_NOTE1 + k * 4);
            let sl = dot_pow2_4_at(tb, layout::OFF_SUM_LIMB + k * 4);
            let s = CircuitExt2::add(tb, n0, n1);
            CircuitExt2::sub(tb, s, sl)
        };
        if k > 0 {
            let ci = eq_col(tb, layout::OFF_CARRY_IN + (k - 1));
            lhs = CircuitExt2::add(tb, lhs, ci);
        }
        if k < 15 {
            let ci = eq_col(tb, layout::OFF_CARRY_IN + k);
            let s16 = CircuitExt2::mul_scalar(tb, ci, sixteen_w);
            lhs = CircuitExt2::sub(tb, lhs, s16);
        }
        let t_lhs = CircuitExt2::mul(tb, eq_rx_reg2[row], lhs);
        a2 = CircuitExt2::add(tb, a2, t_lhs);
        row += 1;

        if k < 15 {
            let c0 = eq_col(tb, layout::OFF_CARRY_OUT + 2 * k);
            let c1 = eq_col(tb, layout::OFF_CARRY_OUT + 2 * k + 1);
            let t0 = CircuitExt2::mul(tb, eq_rx_reg2[row], c0);
            let t1 = CircuitExt2::mul(tb, eq_rx_reg2[row], c1);
            a0 = CircuitExt2::add(tb, a0, t0);
            a1 = CircuitExt2::add(tb, a1, t1);
            row += 1;
        }

        let mut rhs = {
            let o0 = dot_pow2_4_at(tb, layout::OFF_OUT_NOTE0 + k * 4);
            let o1 = dot_pow2_4_at(tb, layout::OFF_OUT_NOTE1 + k * 4);
            let fe = dot_pow2_4_at(tb, layout::OFF_FEE + k * 4);
            let sl = dot_pow2_4_at(tb, layout::OFF_SUM_LIMB + k * 4);
            let s0 = CircuitExt2::add(tb, o0, o1);
            let s1 = CircuitExt2::add(tb, s0, fe);
            CircuitExt2::sub(tb, s1, sl)
        };
        if k > 0 {
            let co0 = eq_col(tb, layout::OFF_CARRY_OUT + 2 * (k - 1));
            let co1 = eq_col(tb, layout::OFF_CARRY_OUT + 2 * (k - 1) + 1);
            let t2 = CircuitExt2::mul_scalar(tb, co1, two_w);
            let s = CircuitExt2::add(tb, co0, t2);
            rhs = CircuitExt2::add(tb, rhs, s);
        }
        if k < 15 {
            let co0 = eq_col(tb, layout::OFF_CARRY_OUT + 2 * k);
            let co1 = eq_col(tb, layout::OFF_CARRY_OUT + 2 * k + 1);
            let t16 = CircuitExt2::mul_scalar(tb, co0, sixteen_w);
            let t32 = CircuitExt2::mul_scalar(tb, co1, thirty_two_w);
            let s = CircuitExt2::add(tb, t16, t32);
            rhs = CircuitExt2::sub(tb, rhs, s);
        }
        let t_rhs = CircuitExt2::mul(tb, eq_rx_reg2[row], rhs);
        a2 = CircuitExt2::add(tb, a2, t_rhs);
        row += 1;
    }

    // 8. Asset-id equality (`192` rows: `1105..1297`, all `0 mod 64`!)
    let hi_in0 = (layout::OFF_IN_NOTE0 + 64) >> 6;
    for other_off in [
        layout::OFF_IN_NOTE1 + 64,
        layout::OFF_OUT_NOTE0 + 64,
        layout::OFF_OUT_NOTE1 + 64,
    ] {
        debug_assert_eq!(other_off & 63, 0);
        let hi_diff = CircuitExt2::sub(tb, eq_hi[hi_in0], eq_hi[other_off >> 6]);
        let mut dot = zero_c;
        for b in 0..64usize {
            let t = CircuitExt2::mul(tb, eq_rx_reg2[row], eq_lo[b]);
            dot = CircuitExt2::add(tb, dot, t);
            row += 1;
        }
        let term = CircuitExt2::mul(tb, hi_diff, dot);
        a2 = CircuitExt2::add(tb, a2, term);
    }
    debug_assert_eq!(row, SPEND_CCS_REG2_ROWS);
    (a0, a1, a2)
}

/// Recursive Karatsuba polynomial multiplication over `CircuitExt2` (cutoff `n <= 16`).
fn karatsuba_poly_mul_circuit(
    tb: &mut TraceBuilder<'_>,
    a: &[CircuitExt2],
    b: &[CircuitExt2],
) -> Vec<CircuitExt2> {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    let zero_c = CircuitExt2::zero(tb);
    let mut out = vec![zero_c; 2 * n - 1];
    if n <= 16 {
        for i in 0..n {
            for j in 0..n {
                let p = CircuitExt2::mul(tb, a[i], b[j]);
                out[i + j] = CircuitExt2::add(tb, out[i + j], p);
            }
        }
        return out;
    }
    let m = n / 2;
    let (a0, a1) = a.split_at(m);
    let (b0, b1) = b.split_at(m);
    let a_sum: Vec<CircuitExt2> = (0..m).map(|i| CircuitExt2::add(tb, a0[i], a1[i])).collect();
    let b_sum: Vec<CircuitExt2> = (0..m).map(|i| CircuitExt2::add(tb, b0[i], b1[i])).collect();
    let z0 = karatsuba_poly_mul_circuit(tb, a0, b0);
    let z2 = karatsuba_poly_mul_circuit(tb, a1, b1);
    let z1_raw = karatsuba_poly_mul_circuit(tb, &a_sum, &b_sum);
    for i in 0..z0.len() {
        out[i] = CircuitExt2::add(tb, out[i], z0[i]);
        let s02 = CircuitExt2::add(tb, z0[i], z2[i]);
        let mid = CircuitExt2::sub(tb, z1_raw[i], s02);
        out[i + m] = CircuitExt2::add(tb, out[i + m], mid);
        out[i + 2 * m] = CircuitExt2::add(tb, out[i + 2 * m], z2[i]);
    }
    out
}

/// Evaluate `sum_{r=0..2, i=0..256} eq_row_9[r*256 + i] * (A_1[r] * eq2_ring * eq2_coeff)[i]`
/// in `O(1)` using `dot_public_matrix_with_ext2_slot_dot` + 4-level Karatsuba (`~4M` words total!).
fn eval_a1_pub_point_circuit(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    a1: &[Rq256],
    r_row_lsb: &[CircuitExt2],
    eq2_ring: &[CircuitExt2],
    eq2_coeff: &[CircuitExt2],
) -> CircuitExt2 {
    let eq_row_i = build_eq_table_circuit(tb, &r_row_lsb[0..8]); // 256
    let r_rank = r_row_lsb[8];
    let one_c = CircuitExt2::one(tb);
    let eq_r0 = CircuitExt2::sub(tb, one_c, r_rank);
    let eq_r1 = r_rank;

    // 1. Compute `a_comb[r, j] = sum_{c=0}^{127} eq2_ring[c] * A1[r, c, j]` (`512` public columns of len `128`)
    let mut cols = Vec::with_capacity(RANK_V2 * RING_DIM_256);
    for r in 0..RANK_V2 {
        let a_row = &a1[r * M1_RINGS..(r + 1) * M1_RINGS];
        for j in 0..RING_DIM_256 {
            cols.push((0..M1_RINGS).map(|c| a_row[c].coeffs[j].to_u64()).collect());
        }
    }
    let a_comb = dot_public_matrix_with_ext2_slot_dot(tb, wcrt, eq2_ring, &cols);

    // 2. Combine rank `r = 0, 1` BEFORE negacyclic convolution (`A_tot[j] = eq_r0 * a_comb[0, j] + eq_r1 * a_comb[1, j]`)!
    let a_tot: Vec<CircuitExt2> = (0..RING_DIM_256)
        .map(|j| {
            let t0 = CircuitExt2::mul(tb, eq_r0, a_comb[j]);
            let t1 = CircuitExt2::mul(tb, eq_r1, a_comb[RING_DIM_256 + j]);
            CircuitExt2::add(tb, t0, t1)
        })
        .collect();

    // 3. Negacyclic product `prod = A_tot * eq2_coeff mod (X^256 + 1)` via 4-level Karatsuba (`20,736` muls),
    //    then dot with `eq_row_i` (`256` muls)!
    let full = karatsuba_poly_mul_circuit(tb, &a_tot, eq2_coeff);
    let mut acc = CircuitExt2::zero(tb);
    for i in 0..RING_DIM_256 {
        let coeff_i = if i + RING_DIM_256 < full.len() {
            CircuitExt2::sub(tb, full[i], full[i + RING_DIM_256])
        } else {
            full[i]
        };
        let t = CircuitExt2::mul(tb, eq_row_i[i], coeff_i);
        acc = CircuitExt2::add(tb, acc, t);
    }
    acc
}

/// Compute public `C_d(r_tg_lsb, r_tw_lsb)` (`64` Ext2s) using Karatsuba (`64 -> 16`, `2,304` muls)!
fn compute_s64_kernel_coeffs_circuit(
    tb: &mut TraceBuilder<'_>,
    r_tg_lsb: &[CircuitExt2],
    r_tw_lsb: &[CircuitExt2],
) -> [CircuitExt2; S64_DIM] {
    let eq_tg = build_eq_table_circuit(tb, r_tg_lsb);
    let eq_tw = build_eq_table_circuit(tb, r_tw_lsb);
    // `c_d[k] = sum_{tw - tg == k} eq_tg[tg] * eq_tw[tw] - sum_{tw - tg == k - 64} eq_tg[tg] * eq_tw[tw]`
    // Reverse `eq_tg`: `rev_tg[63 - tg] = eq_tg[tg]`, then `full = rev_tg * eq_tw` has
    // `full[63 + k] = sum_{tw - tg == k} eq_tg[tg] * eq_tw[tw]` (`0 <= k < 64`) and
    // `full[k - 1] = sum_{tw - tg == k - 64} eq_tg[tg] * eq_tw[tw]` (`1 <= k < 64`)!
    let rev_tg: Vec<CircuitExt2> = eq_tg.iter().rev().copied().collect();
    let full = karatsuba_poly_mul_circuit(tb, &rev_tg, &eq_tw);
    std::array::from_fn(|k| {
        if k == 0 {
            full[S64_DIM - 1]
        } else {
            CircuitExt2::sub(tb, full[S64_DIM - 1 + k], full[k - 1])
        }
    })
}

#[derive(Clone, Copy)]
struct CcsOffsets {
    digests: usize,
    rx_pt: usize,
    rcol_pt: usize,
    r2col_pt: usize,
    eta: usize,
    eta_sq: usize,
    const_reg2: usize,
    q1_reg2: usize,
    q2_a1: usize,
    q2_p: usize,
    beta1_hi: usize,
    beta1_lo: usize,
    delta1_hi: usize,
    delta1_lo: usize,
}

impl CcsOffsets {
    const V2: Self = Self {
        digests: V_OFF_DIGESTS,
        rx_pt: V_OFF_RX_PT,
        rcol_pt: V_OFF_RCOL_PT,
        r2col_pt: V_OFF_R2COL_PT,
        eta: V_OFF_ETA,
        eta_sq: V_OFF_ETA_SQ,
        const_reg2: V_OFF_CONST_REG2,
        q1_reg2: V_OFF_Q1_REG2,
        q2_a1: V_OFF_Q2_A1,
        q2_p: V_OFF_Q2_P,
        beta1_hi: V_OFF_BETA1_HI,
        beta1_lo: V_OFF_BETA1_LO,
        delta1_hi: V_OFF_DELTA1_HI,
        delta1_lo: V_OFF_DELTA1_LO,
    };

    const V3: Self = Self {
        digests: V3_OFF_DIGESTS,
        rx_pt: V3_OFF_RX_PT,
        rcol_pt: V3_OFF_RCOL_PT,
        r2col_pt: V3_OFF_R2COL_PT,
        eta: V3_OFF_ETA,
        eta_sq: V3_OFF_ETA_SQ,
        const_reg2: V3_OFF_CONST_REG2,
        q1_reg2: V3_OFF_Q1_REG2,
        q2_a1: V3_OFF_Q2_A1,
        q2_p: V3_OFF_Q2_P,
        beta1_hi: V3_OFF_BETA1_HI,
        beta1_lo: V3_OFF_BETA1_LO,
        delta1_hi: V3_OFF_DELTA1_HI,
        delta1_lo: V3_OFF_DELTA1_LO,
    };
}

/// Complete in-circuit verifier matching `fluxe_batch_statement::ccs_prove::verify_ccs_and_q2_evals`
/// bit-for-bit!
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ccs_and_q2_evals_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    wcrt: &WeightCrtTable,
    proof_bytes: &[u8],
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV2,
    pubs_opt: Option<&[PublicInputs]>,
    log_n: usize,
) -> CcsCircuitOutput {
    verify_ccs_and_q2_evals_circuit_inner(
        tb,
        ks,
        wcrt,
        proof_bytes,
        circuit_params,
        &fold_params.a1,
        pubs_opt,
        log_n,
        CcsOffsets::V2,
    )
}

/// Complete in-circuit Wave-3 verifier matching
/// `fluxe_batch_statement::ccs_prove::verify_ccs_and_q2_evals_v3` bit-for-bit!
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ccs_and_q2_evals_v3_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    wcrt: &WeightCrtTable,
    proof_bytes: &[u8],
    circuit_params: &CircuitParams,
    fold_params: &FoldParamsV3,
    pubs_opt: Option<&[PublicInputs]>,
    log_n: usize,
) -> CcsCircuitOutput {
    verify_ccs_and_q2_evals_circuit_inner(
        tb,
        ks,
        wcrt,
        proof_bytes,
        circuit_params,
        &fold_params.a1,
        pubs_opt,
        log_n,
        CcsOffsets::V3,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_ccs_and_q2_evals_circuit_inner(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    wcrt: &WeightCrtTable,
    proof_bytes: &[u8],
    circuit_params: &CircuitParams,
    a1: &[Rq256],
    pubs_opt: Option<&[PublicInputs]>,
    log_n: usize,
    off: CcsOffsets,
) -> CcsCircuitOutput {
    let one_c = CircuitExt2::one(tb);
    let neg_one_c = CircuitExt2::from_const(tb, Fp64Ext2::from_base(FP64_MODULUS - 1));
    let zero_c = CircuitExt2::zero(tb);
    let mut v_claims: Vec<SparseVClaim> = Vec::with_capacity(32);

    let r_slot = ks.challenge_ext2(tb, log_n);
    let gamma_const = ks.challenge_ext2(tb, 1)[0];

    let top_msg = ks.receive_ext2_group(tb, proof_bytes, 4);
    let [c_const_reg2, c_q1_reg2, c_q2_a1, c_q2_p] =
        [top_msg[0], top_msg[1], top_msg[2], top_msg[3]];
    for &(cell, val) in &[
        (off.const_reg2, c_const_reg2),
        (off.q1_reg2, c_q1_reg2),
        (off.q2_a1, c_q2_a1),
        (off.q2_p, c_q2_p),
    ] {
        let mut entries = Vec::with_capacity(2);
        push_v_ext2_entry(tb, &mut entries, cell, one_c);
        v_claims.push(SparseVClaim {
            slot_pt: r_slot.clone(),
            entries,
            target: val,
        });
    }

    // ==================== PART A: SpendCcs Region-2 ====================
    let top_claim_a = {
        let g_c = CircuitExt2::mul(tb, gamma_const, c_const_reg2);
        CircuitExt2::add(tb, c_q1_reg2, g_c)
    };
    let (r_x_code_lsb, claim_x) = verify_deg2_dot_sc_circuit(tb, ks, proof_bytes, 13, top_claim_a);
    let r_lo_12_msb: Vec<CircuitExt2> = r_x_code_lsb[0..12].iter().rev().copied().collect();
    let r_hi_bit = r_x_code_lsb[12];

    // Factored `eq_x_pub_reg2[0..1297]` via `eq_lo_8[0..256] ⊗ eq_hi_5[0..32]` (`286 + 1,297` Ext2Muls
    // instead of `8,191` for full 13-var `eq_eval_table`!)
    let eq_x_pub_reg2: Vec<CircuitExt2> = {
        let eq_lo = build_eq_table_circuit(tb, &r_x_code_lsb[0..8]);
        let eq_hi = build_eq_table_circuit(tb, &r_x_code_lsb[8..13]);
        (0..SPEND_CCS_REG2_ROWS)
            .map(|idx| {
                let code = reg2_row_to_code(idx);
                CircuitExt2::mul(tb, eq_hi[code >> 8], eq_lo[code & 255])
            })
            .collect()
    };

    let split_msg = ks.receive_ext2_group(tb, proof_bytes, 2);
    let [c1_const, c1_q1] = [split_msg[0], split_msg[1]];
    {
        let g_c1 = CircuitExt2::mul(tb, gamma_const, c1_const);
        let lhs = CircuitExt2::add(tb, c1_q1, g_c1);
        CircuitExt2::assert_eq(tb, lhs, claim_x);
    }

    let (r_c_pub_lsb, c2_q1) = verify_deg2_dot_sc_circuit(tb, ks, proof_bytes, 17, c1_q1);
    let r_c_pub_msb: Vec<CircuitExt2> = r_c_pub_lsb.iter().rev().copied().collect();
    let (m0_pt, m1_pt, m2_pt) =
        eval_spend_ccs_reg2_point_circuit(tb, wcrt, circuit_params, &eq_x_pub_reg2, &r_c_pub_lsb);

    let kappa = ks.challenge_ext2(tb, 1)[0];
    let reg2_in = {
        let kc = CircuitExt2::mul(tb, kappa, c2_q1);
        CircuitExt2::add(tb, c1_const, kc)
    };
    let (r_i_reg2, reg2_finals) = verify_deg4_triples_sc_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        2,
        reg2_in,
        |tb, pt| eval_eq_circuit(tb, &r_slot, pt),
    );
    CircuitExt2::assert_eq(tb, reg2_finals[0][0], reg2_finals[1][0]);
    let eq_reg2_val = reg2_finals[0][0];
    let neg_eta2_val = reg2_finals[0][1];
    let d_val = reg2_finals[0][2];
    let b_q1_val = reg2_finals[1][1];
    let eq_rcol_val = reg2_finals[1][2];

    let fee_binding = {
        let mut vl_eta2 = Vec::with_capacity(2);
        push_v_ext2_entry(tb, &mut vl_eta2, off.eta_sq, neg_one_c);
        v_claims.push(SparseVClaim {
            slot_pt: r_i_reg2.clone(),
            entries: vl_eta2,
            target: neg_eta2_val,
        });

        let mut vl_bq1 = Vec::with_capacity(4);
        let km1 = CircuitExt2::mul(tb, kappa, m1_pt);
        let km2 = CircuitExt2::mul(tb, kappa, m2_pt);
        let km0 = CircuitExt2::mul(tb, kappa, m0_pt);
        push_v_ext2_entry(tb, &mut vl_bq1, off.eta, km1);
        push_v_ext2_entry(tb, &mut vl_bq1, off.eta_sq, km2);
        v_claims.push(SparseVClaim {
            slot_pt: r_i_reg2.clone(),
            entries: vl_bq1,
            target: CircuitExt2::sub(tb, b_q1_val, km0),
        });

        // Expose `CcsFeeBinding` (`r_i_reg2`, `eq_x_pub_reg2[994..1058]`, `pub_fee_val`) as
        // Stage-B public inputs verified natively in `verify_stage_b_v2`!
        let r_i_pub: Vec<Fp64Ext2> = r_i_reg2
            .iter()
            .map(|&x| bind_ext2_as_public(tb, x))
            .collect();
        let eq_fee_pub: [Fp64Ext2; 64] =
            std::array::from_fn(|b| bind_ext2_as_public(tb, eq_x_pub_reg2[994 + b]));
        let pub_fee_val = if let (Some(pubs), true) =
            (pubs_opt, tb.mode != BuildMode::VerifierShape)
        {
            let r_jolt: Vec<FluxeExtField> = r_i_pub
                .iter()
                .map(|e| {
                    FluxeExtField::new(
                        FluxeBaseField::from_u64(e.c0),
                        FluxeBaseField::from_u64(e.c1),
                    )
                })
                .collect();
            let eq_ri = eq_eval_table(&r_jolt);
            let eq_f: [FluxeExtField; 64] = std::array::from_fn(|b| {
                FluxeExtField::new(
                    FluxeBaseField::from_u64(eq_fee_pub[b].c0),
                    FluxeBaseField::from_u64(eq_fee_pub[b].c1),
                )
            });
            let mut acc = FluxeExtField::zero();
            for (slot, pub_i) in pubs.iter().enumerate() {
                let mut fee = pub_i.fee;
                let mut local = FluxeExtField::zero();
                while fee != 0 {
                    let b = fee.trailing_zeros() as usize;
                    local += eq_f[b];
                    fee &= fee - 1;
                }
                acc += eq_ri[slot] * local;
            }
            Fp64Ext2::new(acc.c0().to_canonical_u64(), acc.c1().to_canonical_u64())
        } else {
            Fp64Ext2::ZERO
        };
        let pub_fee_c = alloc_public_ext2(tb, pub_fee_val);

        let vl_dig: Vec<(usize, CircuitExt2)> = (0..70usize)
            .map(|k| (off.digests + k, eq_x_pub_reg2[digest_cell_to_reg2_row(k)]))
            .collect();
        v_claims.push(SparseVClaim {
            slot_pt: r_i_reg2.clone(),
            entries: vl_dig,
            target: CircuitExt2::sub(tb, d_val, pub_fee_c),
        });

        CcsFeeBinding {
            r_i_reg2: r_i_pub,
            eq_fee_bits: eq_fee_pub,
            pub_fee_val,
        }
    };

    // Product tree 1: `eq_reg2` (16 leaves)
    let mut reg2_leaves = Vec::with_capacity(16);
    for k in 0..3usize {
        reg2_leaves.push(LeafSpecCircuit::eq_fixed(tb, off.rx_pt + 2 * k, one_c));
    }
    reg2_leaves.push(LeafSpecCircuit::QuadPair {
        v_cell_a: off.rx_pt + 2 * 3,
        v_cell_b: off.rx_pt + 2 * 4,
        c_ab: neg_one_c,
        c_a: r_hi_bit,
        c_b: CircuitExt2::sub(tb, one_c, r_hi_bit),
        c_0: zero_c,
    });
    for k in 0..12usize {
        reg2_leaves.push(LeafSpecCircuit::eq_fixed(
            tb,
            off.rx_pt + 2 * (5 + k),
            r_lo_12_msb[k],
        ));
    }
    verify_product_tree_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &reg2_leaves,
        &r_i_reg2,
        eq_reg2_val,
        &mut v_claims,
    );

    // Product tree 2: `eq_rcol` (17 leaves)
    let rcol_leaves: Vec<LeafSpecCircuit> = (0..17usize)
        .map(|k| LeafSpecCircuit::eq_fixed(tb, off.rcol_pt + 2 * k, r_c_pub_msb[k]))
        .collect();
    verify_product_tree_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &rcol_leaves,
        &r_i_reg2,
        eq_rcol_val,
        &mut v_claims,
    );

    // ==================== PART B: `q2_a1` ====================
    let (r_row_lsb, claim_a1) = verify_deg2_dot_sc_circuit(tb, ks, proof_bytes, 9, c_q2_a1);
    let (r_c2_pub_lsb, claim_a1_c2) = verify_deg2_dot_sc_circuit(tb, ks, proof_bytes, 15, claim_a1);
    let r_c2_pub_msb: Vec<CircuitExt2> = r_c2_pub_lsb.iter().rev().copied().collect();
    let eq_c2_ring = eq_table_msb_circuit(tb, &r_c2_pub_msb[0..7]);
    let eq_c2_coeff = eq_table_msb_circuit(tb, &r_c2_pub_msb[7..15]);
    let a_pub_pt = eval_a1_pub_point_circuit(
        tb,
        wcrt,
        a1,
        &r_row_lsb,
        &eq_c2_ring,
        &eq_c2_coeff,
    );

    let eq_lo3 = build_eq_table_circuit(tb, &r_row_lsb[0..3]);
    let eq_hi3 = build_eq_table_circuit(tb, &r_row_lsb[3..6]);
    let (r_ch_i, a1_finals) = verify_deg4_triples_sc_circuit(
        tb,
        ks,
        proof_bytes,
        3 + log_n,
        1,
        claim_a1_c2,
        |tb, pt| {
            let (ch_p, s_p) = pt.split_at(3);
            let ech = eval_eq_circuit(tb, &r_row_lsb[6..9], ch_p);
            let es = eval_eq_circuit(tb, &r_slot, s_p);
            let t0 = CircuitExt2::mul(tb, a_pub_pt, ech);
            CircuitExt2::mul(tb, t0, es)
        },
    );
    let (r_ch_f, r_i_a1) = r_ch_i.split_at(3);
    let [bh_val, bl_val, eq_r2_val] = a1_finals[0];
    let eq_ch_f = build_eq_table_circuit(tb, r_ch_f);
    {
        let mut vl_bh = Vec::with_capacity(128);
        let mut vl_bl = Vec::with_capacity(128);
        for ch in 0..8usize {
            for j in 0..8usize {
                let wh = CircuitExt2::mul(tb, eq_ch_f[ch], eq_hi3[j]);
                let wl = CircuitExt2::mul(tb, eq_ch_f[ch], eq_lo3[j]);
                push_v_ext2_entry(tb, &mut vl_bh, off.beta1_hi + (ch * 8 + j) * 2, wh);
                push_v_ext2_entry(tb, &mut vl_bl, off.beta1_lo + (ch * 8 + j) * 2, wl);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_i_a1.to_vec(),
            entries: vl_bh,
            target: bh_val,
        });
        v_claims.push(SparseVClaim {
            slot_pt: r_i_a1.to_vec(),
            entries: vl_bl,
            target: bl_val,
        });
    }
    let r2_leaves: Vec<LeafSpecCircuit> = (0..15usize)
        .map(|k| LeafSpecCircuit::eq_fixed(tb, off.r2col_pt + 2 * k, r_c2_pub_msb[k]))
        .collect();
    verify_product_tree_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &r2_leaves,
        r_i_a1,
        eq_r2_val,
        &mut v_claims,
    );

    // ==================== PART C: `q2_p` ====================
    let (r_tw_lsb, claim_tw) = verify_deg2_dot_sc_circuit(tb, ks, proof_bytes, 6, c_q2_p);
    let (r_tg_lsb, claim_tg) = verify_deg2_dot_sc_circuit(tb, ks, proof_bytes, 6, claim_tw);
    let c_d = compute_s64_kernel_coeffs_circuit(tb, &r_tg_lsb, &r_tw_lsb);
    let (r_dh_i, p_finals) = verify_deg4_triples_sc_circuit(
        tb,
        ks,
        proof_bytes,
        3 + log_n,
        1,
        claim_tg,
        |tb, pt| {
            let (_dh_p, s_p) = pt.split_at(3);
            eval_eq_circuit(tb, &r_slot, s_p)
        },
    );
    let (r_dh_f, r_i_p) = r_dh_i.split_at(3);
    let [p21_val, dhi_val, lin_dlo_val] = p_finals[0];
    let eq_dh_f = build_eq_table_circuit(tb, r_dh_f);
    {
        let mut vl_dhi = Vec::with_capacity(16);
        let mut vl_dlo = Vec::with_capacity(16);
        for dh in 0..8usize {
            push_v_ext2_entry(tb, &mut vl_dhi, off.delta1_hi + dh * 2, eq_dh_f[dh]);
        }
        for dl in 0..8usize {
            let mut acc = zero_c;
            for dh in 0..8usize {
                let t = CircuitExt2::mul(tb, eq_dh_f[dh], c_d[dh * 8 + dl]);
                acc = CircuitExt2::add(tb, acc, t);
            }
            push_v_ext2_entry(tb, &mut vl_dlo, off.delta1_lo + dl * 2, acc);
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_i_p.to_vec(),
            entries: vl_dhi,
            target: dhi_val,
        });
        v_claims.push(SparseVClaim {
            slot_pt: r_i_p.to_vec(),
            entries: vl_dlo,
            target: lin_dlo_val,
        });
    }

    let r_tg_msb: Vec<CircuitExt2> = r_tg_lsb.iter().rev().copied().collect();
    let r_tw_msb: Vec<CircuitExt2> = r_tw_lsb.iter().rev().copied().collect();
    let mut p21_leaves = Vec::with_capacity(21);
    for k in 0..7usize {
        p21_leaves.push(LeafSpecCircuit::eq_pair(
            tb,
            off.rcol_pt + 2 * (2 + k),
            off.r2col_pt + 2 * k,
        ));
    }
    for k in 13..15usize {
        p21_leaves.push(LeafSpecCircuit::eq_pair(
            tb,
            off.rcol_pt + 2 * (2 + k),
            off.r2col_pt + 2 * k,
        ));
    }
    for k in 0..6usize {
        p21_leaves.push(LeafSpecCircuit::eq_fixed(
            tb,
            off.rcol_pt + 2 * (2 + 7 + k),
            r_tg_msb[k],
        ));
    }
    for k in 0..6usize {
        p21_leaves.push(LeafSpecCircuit::eq_fixed(
            tb,
            off.r2col_pt + 2 * (7 + k),
            r_tw_msb[k],
        ));
    }
    verify_product_tree_circuit(
        tb,
        ks,
        proof_bytes,
        log_n,
        &p21_leaves,
        r_i_p,
        p21_val,
        &mut v_claims,
    );

    let _ = fp64_sub;
    CcsCircuitOutput {
        v_claims,
        fee_binding,
    }
}
