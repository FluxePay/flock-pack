//! Genuine constrained Stage-B verifier for Stage-A batch sumchecks (`SC1..SC5`)
//! and `AkitaVerifier` (`root`, `recursive_folds`, `DirectScan`, `Stage1/2/3`, `Terminal`).

use crate::circuit::{TraceBuilder, WireId};
use crate::coupling::{DOMAIN_LINK, Fp64Ext2};
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit, commitment_digest_circuit,
    eval_eq_circuit, eval_univariate_on_grid_circuit, unpack_pair64,
};
use crate::tables::{FP64_MODULUS, fp64_add, fp64_mul, fp64_sub};
use flock_field::F128;
use fluxe_batch_statement::config::{
    CLIENT_CM_LEN, CLIENT_CM_RANK, CLIENT_Z_LEN, CLIENT_Z_RINGS, RING_DEGREE, SLACK_LIMB_COUNT,
    Z_LIMB_BIAS, Z_LIMB_COUNT,
};
use fluxe_batch_statement::witness::{
    BatchLayout, BatchPublicMatrices, HlatOverlapSchedule, LocalConstraintTag,
};
use fluxe_stage_a_prover::StageAPublicInputs;
use pq_wire::{
    CHALLENGE_HAMMING_WEIGHT, CHALLENGE_TRITS, H_LAT_COEFFS, SLOT_WORD_CHAL_LEN,
    SLOT_WORD_CHAL_START, SLOT_WORD_HLAT_LEN, SLOT_WORD_HLAT_START,
};

const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

#[inline]
fn u32x4_to_f128(w: [u32; 4]) -> F128 {
    let lo = (w[0] as u64) | ((w[1] as u64) << 32);
    let hi = (w[2] as u64) | ((w[3] as u64) << 32);
    F128::new(lo, hi)
}

#[inline]
fn two_inv_fp64() -> u64 {
    (FP64_MODULUS + 1) / 2
}

/// Exact in-circuit `BLAKE3-XOF("FLUXE-PQ-LINK-V1" || seed_words[0..4])` deriving `zeta_1, zeta_2`.
/// `seed_words` are the 4 LE `u64` words of the 32-byte `link_seed` squeezed from `KeccakSpongeCircuit`.
pub(crate) fn derive_link_points_circuit(
    tb: &mut TraceBuilder<'_>,
    seed_words: &[WireId; 4],
) -> ([CircuitExt2; 23], [CircuitExt2; 23]) {
    let iv_0 = tb.pub_const(u32x4_to_f128([
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
    ]));
    let iv_1 = tb.pub_const(u32x4_to_f128([
        BLAKE3_IV[4],
        BLAKE3_IV[5],
        BLAKE3_IV[6],
        BLAKE3_IV[7],
    ]));
    let zero_w = tb.pub_const(F128::ZERO);

    let mut dom_bytes = [0u8; 16];
    dom_bytes.copy_from_slice(DOMAIN_LINK);
    let dom_w = tb.pub_const(F128::new(
        u64::from_le_bytes(dom_bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(dom_bytes[8..16].try_into().unwrap()),
    ));
    let s01 = tb.emit_pair_pack(seed_words[0], seed_words[1]);
    let s23 = tb.emit_pair_pack(seed_words[2], seed_words[3]);
    let m = [dom_w, s01, s23, zero_w];

    // Need 2 * 23 * 2 = 92 base scalars = 12 BLAKE3-XOF blocks (8 u64s per block = 96 u64s).
    let mut raw_u64s = Vec::with_capacity(96);
    for counter in 0u64..12 {
        let (out_lo, out_hi) = tb.emit_blake3_block([iv_0, iv_1], m, counter, 48, 1 | 2 | 8);
        for pair in [out_lo[0], out_lo[1], out_hi[0], out_hi[1]] {
            let (lo, hi) = unpack_pair64(tb, pair);
            raw_u64s.push(lo);
            raw_u64s.push(hi);
        }
    }

    let mut canon_u64s = Vec::with_capacity(92);
    for &w in &raw_u64s[..92] {
        let (canon_w, _) = tb.emit_word_check(w, zero_w, 0);
        canon_u64s.push(canon_w);
    }

    let z1 = std::array::from_fn(|i| CircuitExt2 {
        c0: canon_u64s[2 * i],
        c1: canon_u64s[2 * i + 1],
    });
    let z2 = std::array::from_fn(|i| CircuitExt2 {
        c0: canon_u64s[46 + 2 * i],
        c1: canon_u64s[46 + 2 * i + 1],
    });
    (z1, z2)
}

/// Schoolbook / Karatsuba polynomial product in `Fp64Ext2[X]` for power-of-2 lengths `n = a.len() == b.len()`.
fn karatsuba_poly_mul_rec(tb: &mut TraceBuilder<'_>, a: &[CircuitExt2], b: &[CircuitExt2]) -> Vec<CircuitExt2> {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    debug_assert!(n.is_power_of_two());
    if n == 1 {
        return vec![CircuitExt2::mul(tb, a[0], b[0])];
    }
    if n == 2 {
        let p0 = CircuitExt2::mul(tb, a[0], b[0]);
        let p2 = CircuitExt2::mul(tb, a[1], b[1]);
        let sa = CircuitExt2::add(tb, a[0], a[1]);
        let sb = CircuitExt2::add(tb, b[0], b[1]);
        let pm = CircuitExt2::mul(tb, sa, sb);
        let p02 = CircuitExt2::add(tb, p0, p2);
        let p1 = CircuitExt2::sub(tb, pm, p02);
        return vec![p0, p1, p2];
    }
    let h = n / 2;
    let z0 = karatsuba_poly_mul_rec(tb, &a[..h], &b[..h]);
    let z2 = karatsuba_poly_mul_rec(tb, &a[h..], &b[h..]);
    let mut sa = Vec::with_capacity(h);
    let mut sb = Vec::with_capacity(h);
    for i in 0..h {
        sa.push(CircuitExt2::add(tb, a[i], a[h + i]));
        sb.push(CircuitExt2::add(tb, b[i], b[h + i]));
    }
    let z1_full = karatsuba_poly_mul_rec(tb, &sa, &sb);

    let zero = CircuitExt2::zero(tb);
    let mut out = vec![zero; 2 * n - 1];
    for (i, &v) in z0.iter().enumerate() {
        out[i] = v;
    }
    for (i, &v) in z2.iter().enumerate() {
        out[n + i] = CircuitExt2::add(tb, out[n + i], v);
    }
    for i in 0..z1_full.len() {
        let sub0 = if i < z0.len() { z0[i] } else { zero };
        let sub2 = if i < z2.len() { z2[i] } else { zero };
        let sub02 = CircuitExt2::add(tb, sub0, sub2);
        let mid = CircuitExt2::sub(tb, z1_full[i], sub02);
        out[h + i] = CircuitExt2::add(tb, out[h + i], mid);
    }
    out
}

/// Negacyclic ring product `a(X) * b(X) mod (X^64 + 1)` over `CircuitExt2` using 6-level Karatsuba (`729` `Ext2::mul`s).
pub(crate) fn karatsuba_negacyclic_64(
    tb: &mut TraceBuilder<'_>,
    a: &[CircuitExt2; 64],
    b: &[CircuitExt2; 64],
) -> [CircuitExt2; 64] {
    let prod = karatsuba_poly_mul_rec(tb, a, b);
    debug_assert_eq!(prod.len(), 127);
    std::array::from_fn(|k| {
        if k < 63 {
            CircuitExt2::sub(tb, prod[k], prod[k + 64])
        } else {
            prod[63]
        }
    })
}

fn eval_bit4_circuit(tb: &mut TraceBuilder<'_>, x: CircuitExt2, f: &[CircuitExt2; 8]) -> CircuitExt2 {
    let xm_f0 = CircuitExt2::sub(tb, x, f[0]);
    let q = CircuitExt2::mul(tb, x, xm_f0);
    let q1 = CircuitExt2::add(tb, q, f[1]);
    let q2 = CircuitExt2::add(tb, q, f[2]);
    let q3 = CircuitExt2::add(tb, q, f[3]);
    let q4 = CircuitExt2::add(tb, q, f[4]);
    let q5 = CircuitExt2::add(tb, q, f[5]);
    let q6 = CircuitExt2::add(tb, q, f[6]);
    let q7 = CircuitExt2::add(tb, q, f[7]);
    let a = CircuitExt2::mul(tb, q, q1);
    let b = CircuitExt2::mul(tb, q2, q3);
    let c = CircuitExt2::mul(tb, q4, q5);
    let d = CircuitExt2::mul(tb, q6, q7);
    let ab = CircuitExt2::mul(tb, a, b);
    let cd = CircuitExt2::mul(tb, c, d);
    CircuitExt2::mul(tb, ab, cd)
}

pub(crate) struct StageASumcheckCircuitOutput {
    pub r_akita: Vec<CircuitExt2>,
    pub v_akita: CircuitExt2,
    pub zeta_1: [CircuitExt2; 23],
    pub zeta_2: [CircuitExt2; 23],
    pub commit_digest_words: [WireId; 4],
}

/// Verifies all 5 Stage-A $\mathbb{F}_{p^2}$ batch sumchecks + `"FLUXE-PQ-LINK-V1"` claims in-circuit
/// on `KeccakSpongeCircuit`, binding `zeta_1, zeta_2` and `(slot_y1, slot_y2)` directly to Stage-B's
/// `Fp64SlotDot` + `SlotTree` wires and returning `(r_akita, v_akita, commit_digest_words)` for Akita!
pub(crate) fn verify_stage_a_sumchecks_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    matrices: &BatchPublicMatrices,
    pub_inputs: &StageAPublicInputs,
    proof_bytes: &[u8],
    slot_z1_wires: &[CircuitExt2],
    slot_z2_wires: &[CircuitExt2],
    slot_y1: CircuitExt2,
    slot_y2: CircuitExt2,
    matrix_seed_wires: &[WireId; 4],
) -> StageASumcheckCircuitOutput {
    let layout = BatchLayout::for_batch_size(pub_inputs.n_slots).expect("valid Stage-A batch size");
    let nv = layout.commit_num_vars;
    assert_eq!(nv, pub_inputs.commit_num_vars);
    assert!(slot_z1_wires.len() >= 7 + layout.slot_vars);
    assert!(slot_z2_wires.len() >= 7 + layout.slot_vars);

    let zero_c = CircuitExt2::zero(tb);
    let one_c = CircuitExt2::one(tb);

    // 1. Absorb SITE_HEADER: matrix_seed (32B) || n_slots (8B) || nv (8B) || bz_sq (8B)
    let n_slots_w = tb.pub_input(F128::new(pub_inputs.n_slots as u64, 0));
    let nv_w = tb.pub_input(F128::new(nv as u64, 0));
    let bz_sq_w = tb.pub_input(F128::new(pub_inputs.bz_sq, 0));
    let header_words = [
        matrix_seed_wires[0],
        matrix_seed_wires[1],
        matrix_seed_wires[2],
        matrix_seed_wires[3],
        n_slots_w,
        nv_w,
        bz_sq_w,
    ];
    ks.absorb_u64_wires(tb, &header_words);

    // 2. Hash COMMITMENT_DIGEST_TAG || commitment_bytes via SHA3-256 AND absorb commitment_bytes
    let (commit_digest_words, tag_plus_commit_words) =
        commitment_digest_circuit(tb, &pub_inputs.commitment_bytes);
    // tag_plus_commit_words[0..4] = COMMITMENT_DIGEST_TAG; [4..] = commitment_bytes words!
    // Bind every absorbed commitment word to the PUBLIC Stage-A commitment (statement), so the
    // in-circuit transcript (and hence ζ and all challenges) is over the public commitment C.
    for (idx, chunk) in pub_inputs.commitment_bytes.chunks(8).enumerate() {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let pub_w = tb.pub_input(F128::new(u64::from_le_bytes(buf), 0));
        tb.assert_eq_wires(tag_plus_commit_words[4 + idx], pub_w);
    }
    ks.absorb_padded_u64_wires(
        tb,
        &tag_plus_commit_words[4..],
        pub_inputs.commitment_bytes.len(),
    );

    // 3. Squeeze SITE_LINK_SEED (2 Ext2 = 4 u64s) and derive (zeta_1, zeta_2) via BLAKE3 in-circuit
    let link_seed_exts = ks.challenge_ext2(tb, 2);
    let link_seed_words = [
        link_seed_exts[0].c0,
        link_seed_exts[0].c1,
        link_seed_exts[1].c0,
        link_seed_exts[1].c1,
    ];
    let (zeta_1, zeta_2) = derive_link_points_circuit(tb, &link_seed_words);

    // Constrain active coordinates of (zeta_1, zeta_2) == (slot_z1_wires, slot_z2_wires)
    for b in 0..7 + layout.slot_vars {
        CircuitExt2::assert_eq(tb, zeta_1[b], slot_z1_wires[b]);
        CircuitExt2::assert_eq(tb, zeta_2[b], slot_z2_wires[b]);
    }

    // 4. Absorb SITE_LINK_CLAIMS: [slot_y1, slot_y2] directly from SlotTree!
    ks.public_extensions(tb, &[slot_y1, slot_y2]);

    // 5. Sumcheck 1
    let gamma_sc1 = ks.challenge_ext2(tb, 1)[0];
    let tau_sc1 = ks.challenge_ext2(tb, nv);
    let g1 = gamma_sc1;
    let g2 = CircuitExt2::mul(tb, g1, g1);
    let g3 = CircuitExt2::mul(tb, g2, g1);

    let mut sc1_expected = zero_c;
    let mut r_sc1 = Vec::with_capacity(nv);
    for _round in 0..nv {
        let evals = ks.receive_ext2_group(tb, proof_bytes, 19);
        let p01 = CircuitExt2::add(tb, evals[0], evals[1]);
        CircuitExt2::assert_eq(tb, p01, sc1_expected);
        let r_val = ks.challenge_ext2(tb, 1)[0];
        r_sc1.push(r_val);
        sc1_expected = eval_univariate_on_grid_circuit(tb, &evals, r_val);
    }
    let v_sc1 = ks.receive_ext2_group(tb, proof_bytes, 1)[0];

    let eq_sc1 = eval_eq_circuit(tb, &tau_sc1, &r_sc1);
    // Compute tag indicator sums over `layout.local_tags` via dyadic interval decomposition
    // (O(log(2^14) * num_runs) ~ 150 Ext2Muls instead of 32,768 for a full 2^14 eq table!).
    let r_loc = &r_sc1[..layout.local_vars];
    let one_m_r_loc: Vec<CircuitExt2> = r_loc.iter().map(|&ri| CircuitExt2::sub(tb, one_c, ri)).collect();
    let eval_dyadic_eq = |tb: &mut TraceBuilder<'_>, base: usize, low_bits: usize| -> CircuitExt2 {
        let mut prod = one_c;
        let idx = base >> low_bits;
        for bit in 0..(r_loc.len() - low_bits) {
            let factor = if (idx >> bit) & 1 == 1 {
                r_loc[low_bits + bit]
            } else {
                one_m_r_loc[low_bits + bit]
            };
            prod = CircuitExt2::mul(tb, prod, factor);
        }
        prod
    };
    let mut s_zero_loc = zero_c;
    let mut s_trit_loc = zero_c;
    let mut s_bit2_loc = zero_c;
    let mut s_bit4_loc = zero_c;
    let mut pos = 0usize;
    let tags_len = layout.local_tags.len();
    while pos < tags_len {
        let tag = layout.local_tags[pos];
        let mut end = pos + 1;
        while end < tags_len && layout.local_tags[end] == tag {
            end += 1;
        }
        if tag != LocalConstraintTag::None {
            let mut cur = pos;
            let mut run_sum = zero_c;
            while cur < end {
                let mut b = if cur == 0 {
                    layout.local_vars
                } else {
                    cur.trailing_zeros() as usize
                };
                while (1usize << b) > (end - cur) {
                    b -= 1;
                }
                let term = eval_dyadic_eq(tb, cur, b);
                run_sum = CircuitExt2::add(tb, run_sum, term);
                cur += 1usize << b;
            }
            match tag {
                LocalConstraintTag::None => {}
                LocalConstraintTag::Zero => s_zero_loc = CircuitExt2::add(tb, s_zero_loc, run_sum),
                LocalConstraintTag::Trit => s_trit_loc = CircuitExt2::add(tb, s_trit_loc, run_sum),
                LocalConstraintTag::Bit2 => s_bit2_loc = CircuitExt2::add(tb, s_bit2_loc, run_sum),
                LocalConstraintTag::Bit4 => s_bit4_loc = CircuitExt2::add(tb, s_bit4_loc, run_sum),
            }
        }
        pos = end;
    }
    let mut i_pad_zero = one_c;
    for &rp in &r_sc1[layout.active_nv..] {
        let one_m_rp = CircuitExt2::sub(tb, one_c, rp);
        i_pad_zero = CircuitExt2::mul(tb, i_pad_zero, one_m_rp);
    }
    let one_m_ipad = CircuitExt2::sub(tb, one_c, i_pad_zero);
    let ipad_sz = CircuitExt2::mul(tb, i_pad_zero, s_zero_loc);
    let s_zero = CircuitExt2::add(tb, ipad_sz, one_m_ipad);

    let f_b4: [CircuitExt2; 8] = [15u64, 14, 26, 36, 44, 50, 54, 56]
        .map(|v| CircuitExt2::from_const(tb, Fp64Ext2::new(v, 0)));
    let v_sq = CircuitExt2::mul(tb, v_sc1, v_sc1);
    let v_sq_m1 = CircuitExt2::sub(tb, v_sq, one_c);
    let poly_trit = CircuitExt2::mul(tb, v_sc1, v_sq_m1);
    let c2 = CircuitExt2::from_const(tb, Fp64Ext2::new(2, 0));
    let c3 = CircuitExt2::from_const(tb, Fp64Ext2::new(3, 0));
    let vm1 = CircuitExt2::sub(tb, v_sc1, one_c);
    let vm2 = CircuitExt2::sub(tb, v_sc1, c2);
    let vm3 = CircuitExt2::sub(tb, v_sc1, c3);
    let p_01 = CircuitExt2::mul(tb, v_sc1, vm1);
    let p_23 = CircuitExt2::mul(tb, vm2, vm3);
    let poly_bit2 = CircuitExt2::mul(tb, p_01, p_23);
    let poly_bit4 = eval_bit4_circuit(tb, v_sc1, &f_b4);

    let term0 = CircuitExt2::mul(tb, s_zero, v_sc1);
    let ip_trit = CircuitExt2::mul(tb, i_pad_zero, s_trit_loc);
    let g1_trit = CircuitExt2::mul(tb, g1, ip_trit);
    let term1 = CircuitExt2::mul(tb, g1_trit, poly_trit);
    let ip_bit2 = CircuitExt2::mul(tb, i_pad_zero, s_bit2_loc);
    let g2_bit2 = CircuitExt2::mul(tb, g2, ip_bit2);
    let term2 = CircuitExt2::mul(tb, g2_bit2, poly_bit2);
    let ip_bit4 = CircuitExt2::mul(tb, i_pad_zero, s_bit4_loc);
    let g3_bit4 = CircuitExt2::mul(tb, g3, ip_bit4);
    let term3 = CircuitExt2::mul(tb, g3_bit4, poly_bit4);
    let t01 = CircuitExt2::add(tb, term0, term1);
    let t23 = CircuitExt2::add(tb, term2, term3);
    let inner_sc1 = CircuitExt2::add(tb, t01, t23);
    let rhs_sc1 = CircuitExt2::mul(tb, eq_sc1, inner_sc1);
    CircuitExt2::assert_eq(tb, rhs_sc1, sc1_expected);

    // 6. Sumcheck 2
    let rho = ks.challenge_ext2(tb, 1)[0];
    let tau_slot = ks.challenge_ext2(tb, layout.slot_vars);

    // Precompute powers of rho needed for CompiledSlotSystem (only 1 + 32 + 34 + 3 + 1 + 640 = 711 powers!)
    let n_rhos = 1 + H_LAT_COEFFS + SLOT_WORD_HLAT_LEN + SLOT_WORD_CHAL_LEN + 1 + CLIENT_CM_RANK * RING_DEGREE;
    let mut rho_pows = Vec::with_capacity(n_rhos);
    rho_pows.push(one_c);
    for _ in 1..n_rhos {
        let prev = *rho_pows.last().unwrap();
        rho_pows.push(CircuitExt2::mul(tb, prev, rho));
    }
    let mut rho_cursor = 0usize;
    let mut next_rho = || {
        let r = rho_pows[rho_cursor];
        rho_cursor += 1;
        r
    };

    let coeff_z_sq = next_rho();
    let mut r_hlat = Vec::with_capacity(H_LAT_COEFFS);
    for _ in 0..H_LAT_COEFFS {
        r_hlat.push(next_rho());
    }
    let mut r_whlat = Vec::with_capacity(SLOT_WORD_HLAT_LEN);
    for _ in 0..SLOT_WORD_HLAT_LEN {
        r_whlat.push(next_rho());
    }
    let mut r_chal_words = Vec::with_capacity(SLOT_WORD_CHAL_LEN);
    for _ in 0..SLOT_WORD_CHAL_LEN {
        r_chal_words.push(next_rho());
    }
    let r_hamming = next_rho();
    let alpha_cm_base = 1 + H_LAT_COEFFS + SLOT_WORD_HLAT_LEN + SLOT_WORD_CHAL_LEN + 1;
    for _ in 0..(CLIENT_CM_RANK * RING_DEGREE) {
        let _ = next_rho();
    }
    assert_eq!(rho_cursor, n_rhos);

    // Compute `sys.const_c`:
    //   - coeff_z_sq * bz_sq
    //   - r_hamming * 24
    //   - Z_LIMB_BIAS * sum_{j, row, col} z_scalar_weights(alpha[row], A_cm[row, col])
    let mut const_c = zero_c;
    let c_z_bz = CircuitExt2::mul_scalar(tb, coeff_z_sq, bz_sq_w);
    const_c = CircuitExt2::sub(tb, const_c, c_z_bz);
    let c24 = tb.pub_const(F128::new(CHALLENGE_HAMMING_WEIGHT as u64, 0));
    let c_ham24 = CircuitExt2::mul_scalar(tb, r_hamming, c24);
    const_c = CircuitExt2::sub(tb, const_c, c_ham24);

    // Notice sum_j (sum_s a_s * alpha[(s+j) mod 64] * sgn(s+j)) for col = 0..32:
    // equals sum_k alpha[k] * sum_j sgn_rev * A[s] = exact constant factor per (row, s)!
    // In fact let C_acm[row][k] = sum_{col=0..32} sum_{j=0..64: s+j == k (mod 64)} sgn(s+j) * A_cm[row, col][s] (a compile-time Fp64 constant!)
    let mut z_weight_sum = zero_c;
    for row in 0..CLIENT_CM_RANK {
        let mut c_acm_k = [0u64; RING_DEGREE];
        for col in 0..CLIENT_Z_RINGS {
            let a = matrices.a_cm_entry(row, col);
            for s in 0..RING_DEGREE {
                let as_val = a[s].to_canonical_u64();
                if as_val == 0 {
                    continue;
                }
                for j in 0..RING_DEGREE {
                    if s + j < RING_DEGREE {
                        c_acm_k[s + j] = fp64_add(c_acm_k[s + j], as_val);
                    } else {
                        c_acm_k[s + j - RING_DEGREE] = fp64_sub(c_acm_k[s + j - RING_DEGREE], as_val);
                    }
                }
            }
        }
        for k in 0..RING_DEGREE {
            if c_acm_k[k] != 0 {
                let cw = tb.pub_const(F128::new(c_acm_k[k], 0));
                let ak = rho_pows[alpha_cm_base + row * RING_DEGREE + k];
                let ak_cw = CircuitExt2::mul_scalar(tb, ak, cw);
                z_weight_sum = CircuitExt2::add(tb, z_weight_sum, ak_cw);
            }
        }
    }
    let bias_w = tb.pub_const(F128::new(Z_LIMB_BIAS, 0));
    let z_bias_term = CircuitExt2::mul_scalar(tb, z_weight_sum, bias_w);
    const_c = CircuitExt2::sub(tb, const_c, z_bias_term);

    let neg_const_c = CircuitExt2::sub(tb, zero_c, const_c);
    let mut sc2_expected = neg_const_c;
    let mut r_slot = Vec::with_capacity(layout.slot_vars);
    for _round in 0..layout.slot_vars {
        let evals = ks.receive_ext2_group(tb, proof_bytes, 4);
        let p01 = CircuitExt2::add(tb, evals[0], evals[1]);
        CircuitExt2::assert_eq(tb, p01, sc2_expected);
        let r_val = ks.challenge_ext2(tb, 1)[0];
        r_slot.push(r_val);
        sc2_expected = eval_univariate_on_grid_circuit(tb, &evals, r_val);
    }
    let sc2_vals = ks.receive_ext2_group(tb, proof_bytes, 4);
    let [v_l, v_z_sq, v_c_sq, v_cu] = [sc2_vals[0], sc2_vals[1], sc2_vals[2], sc2_vals[3]];
    let eq_s2 = eval_eq_circuit(tb, &tau_slot, &r_slot);
    let cz_vz = CircuitExt2::mul(tb, coeff_z_sq, v_z_sq);
    let sc2_a = CircuitExt2::add(tb, v_l, cz_vz);
    let sc2_b = CircuitExt2::add(tb, v_c_sq, v_cu);
    let sc2_sum = CircuitExt2::add(tb, sc2_a, sc2_b);
    let rhs_sc2 = CircuitExt2::mul(tb, eq_s2, sc2_sum);
    CircuitExt2::assert_eq(tb, rhs_sc2, sc2_expected);

    // 7. Sumcheck 3a
    let mut sc3a_expected = v_cu;
    let mut r_a = Vec::with_capacity(6);
    for _round in 0..6 {
        let evals = ks.receive_ext2_group(tb, proof_bytes, 3);
        let p01 = CircuitExt2::add(tb, evals[0], evals[1]);
        CircuitExt2::assert_eq(tb, p01, sc3a_expected);
        let r_val = ks.challenge_ext2(tb, 1)[0];
        r_a.push(r_val);
        sc3a_expected = eval_univariate_on_grid_circuit(tb, &evals, r_val);
    }
    let sc3a_vals = ks.receive_ext2_group(tb, proof_bytes, 2);
    let [v_ca, v_ua] = [sc3a_vals[0], sc3a_vals[1]];
    let ca_ua = CircuitExt2::mul(tb, v_ca, v_ua);
    CircuitExt2::assert_eq(tb, ca_ua, sc3a_expected);

    // 8. Sumcheck 3b
    let mut sc3b_expected = v_z_sq;
    let mut r_j = Vec::with_capacity(11);
    for _round in 0..11 {
        let evals = ks.receive_ext2_group(tb, proof_bytes, 3);
        let p01 = CircuitExt2::add(tb, evals[0], evals[1]);
        CircuitExt2::assert_eq(tb, p01, sc3b_expected);
        let r_val = ks.challenge_ext2(tb, 1)[0];
        r_j.push(r_val);
        sc3b_expected = eval_univariate_on_grid_circuit(tb, &evals, r_val);
    }
    let v_zj = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
    let v_zj_sq = CircuitExt2::mul(tb, v_zj, v_zj);
    CircuitExt2::assert_eq(tb, v_zj_sq, sc3b_expected);

    // 9. Sumcheck 4
    let gamma4 = ks.challenge_ext2(tb, 1)[0];
    let g4_2 = CircuitExt2::mul(tb, gamma4, gamma4);
    let g4_3 = CircuitExt2::mul(tb, g4_2, gamma4);
    let g4_4 = CircuitExt2::mul(tb, g4_3, gamma4);
    let bias_const = CircuitExt2::from_const(tb, Fp64Ext2::new(Z_LIMB_BIAS, 0));
    let z_hom_claim = CircuitExt2::add(tb, v_zj, bias_const);
    let g4_ca = CircuitExt2::mul(tb, gamma4, v_ca);
    let g42_ua = CircuitExt2::mul(tb, g4_2, v_ua);
    let g43_z = CircuitExt2::mul(tb, g4_3, z_hom_claim);
    let g44_csq = CircuitExt2::mul(tb, g4_4, v_c_sq);
    let sc4_01 = CircuitExt2::add(tb, v_l, g4_ca);
    let sc4_34 = CircuitExt2::add(tb, g43_z, g44_csq);
    let sc4_234 = CircuitExt2::add(tb, g42_ua, sc4_34);
    let mut sc4_expected = CircuitExt2::add(tb, sc4_01, sc4_234);
    let mut r_local = Vec::with_capacity(layout.local_vars);
    for _round in 0..layout.local_vars {
        let evals = ks.receive_ext2_group(tb, proof_bytes, 4);
        let p01 = CircuitExt2::add(tb, evals[0], evals[1]);
        CircuitExt2::assert_eq(tb, p01, sc4_expected);
        let r_val = ks.challenge_ext2(tb, 1)[0];
        r_local.push(r_val);
        sc4_expected = eval_univariate_on_grid_circuit(tb, &evals, r_val);
    }
    let v_main = ks.receive_ext2_group(tb, proof_bytes, 1)[0];

    let eq_local4 = build_eq_table_circuit(tb, &r_local);
    let eq_ra = build_eq_table_circuit(tb, &r_a);
    let eq_rj = build_eq_table_circuit(tb, &r_j);

    // Build z limb_eval[j] for j in 0..CLIENT_Z_LEN (reused for BOTH wl_eval and w_zj_eval!)
    let mut limb_eval = Vec::with_capacity(CLIENT_Z_LEN);
    for j in 0..CLIENT_Z_LEN {
        let mut le = zero_c;
        for b in 0..Z_LIMB_COUNT {
            let s = tb.pub_const(F128::new(1u64 << (b * 4), 0));
            let term = CircuitExt2::mul_scalar(tb, eq_local4[BatchLayout::z_limb_offset(j, b)], s);
            le = CircuitExt2::add(tb, le, term);
        }
        limb_eval.push(le);
    }

    // wl_eval parts 1..5
    let mut wl_eval = zero_c;
    // Part 1: slack
    for b in 0..SLACK_LIMB_COUNT {
        let p16 = tb.pub_const(F128::new(1u64 << (b * 4), 0));
        let cp = CircuitExt2::mul_scalar(tb, coeff_z_sq, p16);
        let term = CircuitExt2::mul(tb, cp, eq_local4[BatchLayout::OFF_SLACK + b]);
        wl_eval = CircuitExt2::add(tb, wl_eval, term);
    }
    // Parts 2 & 3: hlat & whlat
    let sched = HlatOverlapSchedule::get();
    for j in 0..H_LAT_COEFFS {
        let term = CircuitExt2::mul(tb, r_hlat[j], eq_local4[BatchLayout::OFF_HLAT + j]);
        wl_eval = CircuitExt2::add(tb, wl_eval, term);
    }
    for w in 0..SLOT_WORD_HLAT_LEN {
        let term = CircuitExt2::mul(
            tb,
            r_whlat[w],
            eq_local4[BatchLayout::OFF_W + SLOT_WORD_HLAT_START + w],
        );
        wl_eval = CircuitExt2::add(tb, wl_eval, term);
    }
    for chunk in &sched.chunks {
        let sh_hlat = tb.pub_const(F128::new(1u64 << chunk.hlat_shift, 0));
        let sh_w = tb.pub_const(F128::new(1u64 << chunk.w_shift, 0));
        let rh = CircuitExt2::mul_scalar(tb, r_hlat[chunk.hlat_word], sh_hlat);
        let rw = CircuitExt2::mul_scalar(tb, r_whlat[chunk.w_word], sh_w);
        let combined = CircuitExt2::add(tb, rh, rw);
        let term = CircuitExt2::mul(
            tb,
            combined,
            eq_local4[BatchLayout::OFF_HLAT_LIMBS + chunk.chunk_idx],
        );
        wl_eval = CircuitExt2::sub(tb, wl_eval, term);
    }
    // Parts 4 & 5: chal words + wc_sq
    let two_inv = two_inv_fp64();
    let three_halves = fp64_mul(3, two_inv);
    let two_inv_w = tb.pub_const(F128::new(two_inv, 0));
    let three_halves_w = tb.pub_const(F128::new(three_halves, 0));
    let mut wc_sq_eval = zero_c;
    for k in 0..CHALLENGE_TRITS {
        let word_idx = k / 31;
        let shift = (k % 31) * 2;
        let pow4_w = tb.pub_const(F128::new(1u64 << shift, 0));
        let rw = CircuitExt2::mul_scalar(tb, r_chal_words[word_idx], pow4_w);
        if k % 31 == 0 {
            let cw_term = CircuitExt2::mul(
                tb,
                r_chal_words[word_idx],
                eq_local4[BatchLayout::OFF_W + SLOT_WORD_CHAL_START + word_idx],
            );
            wl_eval = CircuitExt2::add(tb, wl_eval, cw_term);
        }
        let lin_c = CircuitExt2::mul_scalar(tb, rw, two_inv_w);
        let lin_term = CircuitExt2::mul(tb, lin_c, eq_local4[BatchLayout::OFF_C + k]);
        wl_eval = CircuitExt2::add(tb, wl_eval, lin_term);
        let th_rw = CircuitExt2::mul_scalar(tb, rw, three_halves_w);
        let w_sq_k = CircuitExt2::sub(tb, r_hamming, th_rw);
        let sq_term = CircuitExt2::mul(tb, w_sq_k, eq_local4[BatchLayout::OFF_C + k]);
        wc_sq_eval = CircuitExt2::add(tb, wc_sq_eval, sq_term);
    }

    // Part 6a: -alpha * t
    for i in 0..CLIENT_CM_LEN {
        let ai = rho_pows[alpha_cm_base + i];
        let term = CircuitExt2::mul(tb, ai, eq_local4[BatchLayout::OFF_T + i]);
        wl_eval = CircuitExt2::sub(tb, wl_eval, term);
    }
    // Part 6b: A_cm * z via 64-coeff Karatsuba per col = 0..32
    // Notice alpha[row, k] = rho^{alpha_cm_base + 64*row} * rho^k.
    // Let r_row[row] = rho^{alpha_cm_base + 64*row}. Then sum_{row, col} r_row[row] * A_cm(row, col) * limb_eval_col
    // can be dotted against P_rho(X) = sum_{k=0..63} rho^k X^k!
    let p_rho: [CircuitExt2; 64] = std::array::from_fn(|k| rho_pows[k]);
    let mut az_ring_acc = [zero_c; 64];
    for col in 0..CLIENT_Z_RINGS {
        let mut a_mix_col = [zero_c; 64];
        for row in 0..CLIENT_CM_RANK {
            let r_row = rho_pows[alpha_cm_base + row * RING_DEGREE];
            let a = matrices.a_cm_entry(row, col);
            for s in 0..RING_DEGREE {
                let as_val = a[s].to_canonical_u64();
                if as_val != 0 {
                    let cw = tb.pub_const(F128::new(as_val, 0));
                    let term = CircuitExt2::mul_scalar(tb, r_row, cw);
                    a_mix_col[s] = CircuitExt2::add(tb, a_mix_col[s], term);
                }
            }
        }
        let l_col: [CircuitExt2; 64] = std::array::from_fn(|j| limb_eval[col * 64 + j]);
        let prod_col = karatsuba_negacyclic_64(tb, &a_mix_col, &l_col);
        for k in 0..64 {
            az_ring_acc[k] = CircuitExt2::add(tb, az_ring_acc[k], prod_col[k]);
        }
    }
    for k in 0..64 {
        let term = CircuitExt2::mul(tb, az_ring_acc[k], p_rho[k]);
        wl_eval = CircuitExt2::add(tb, wl_eval, term);
    }

    // w_ca_eval, w_ua_eval: linearly combine all 10 `eq_u_row`s first, then run 1 Karatsuba ring product!
    let mut w_ca_eval = zero_c;
    let eq_ra_64: [CircuitExt2; 64] = std::array::from_fn(|a| eq_ra[a]);
    for a in 0..CHALLENGE_TRITS {
        let term = CircuitExt2::mul(tb, eq_ra[a], eq_local4[BatchLayout::OFF_C + a]);
        w_ca_eval = CircuitExt2::add(tb, w_ca_eval, term);
    }
    let mut u_comb = [zero_c; 64];
    for row in 0..CLIENT_CM_RANK {
        let r_row = rho_pows[alpha_cm_base + row * RING_DEGREE];
        for b in 0..64 {
            let t = CircuitExt2::mul(tb, r_row, eq_local4[BatchLayout::OFF_U + row * RING_DEGREE + b]);
            u_comb[b] = CircuitExt2::add(tb, u_comb[b], t);
        }
    }
    let prod_u = karatsuba_negacyclic_64(tb, &eq_ra_64, &u_comb);
    let mut u_dot = zero_c;
    for k in 0..64 {
        let term = CircuitExt2::mul(tb, prod_u[k], p_rho[k]);
        u_dot = CircuitExt2::add(tb, u_dot, term);
    }
    let w_ua_eval = CircuitExt2::sub(tb, zero_c, u_dot);

    let mut w_zj_eval = zero_c;
    for j in 0..CLIENT_Z_LEN {
        let term = CircuitExt2::mul(tb, eq_rj[j], limb_eval[j]);
        w_zj_eval = CircuitExt2::add(tb, w_zj_eval, term);
    }

    let g4_ca = CircuitExt2::mul(tb, gamma4, w_ca_eval);
    let g42_ua = CircuitExt2::mul(tb, g4_2, w_ua_eval);
    let g43_zj = CircuitExt2::mul(tb, g4_3, w_zj_eval);
    let comb_01 = CircuitExt2::add(tb, wl_eval, g4_ca);
    let comb_23 = CircuitExt2::add(tb, g42_ua, g43_zj);
    let w_comb_lin = CircuitExt2::add(tb, comb_01, comb_23);
    let v_main_sq = CircuitExt2::mul(tb, v_main, v_main);
    let lin_term = CircuitExt2::mul(tb, w_comb_lin, v_main);
    let g44_wc = CircuitExt2::mul(tb, g4_4, wc_sq_eval);
    let sq_term = CircuitExt2::mul(tb, g44_wc, v_main_sq);
    let rhs_sc4 = CircuitExt2::add(tb, lin_term, sq_term);
    CircuitExt2::assert_eq(tb, rhs_sc4, sc4_expected);

    let mut r_main = Vec::with_capacity(nv);
    r_main.extend_from_slice(&r_local);
    r_main.extend_from_slice(&r_slot);
    r_main.resize(nv, zero_c);

    // 10. Sumcheck 5
    let beta = ks.challenge_ext2(tb, 1)[0];
    let b1 = beta;
    let b2 = CircuitExt2::mul(tb, b1, beta);
    let b3 = CircuitExt2::mul(tb, b2, beta);
    let b1_main = CircuitExt2::mul(tb, b1, v_main);
    let b2_y1 = CircuitExt2::mul(tb, b2, slot_y1);
    let b3_y2 = CircuitExt2::mul(tb, b3, slot_y2);
    let sc5_01 = CircuitExt2::add(tb, v_sc1, b1_main);
    let sc5_23 = CircuitExt2::add(tb, b2_y1, b3_y2);
    let mut sc5_expected = CircuitExt2::add(tb, sc5_01, sc5_23);
    let mut r_akita = Vec::with_capacity(nv);
    for _round in 0..nv {
        let evals = ks.receive_ext2_group(tb, proof_bytes, 3);
        let p01 = CircuitExt2::add(tb, evals[0], evals[1]);
        CircuitExt2::assert_eq(tb, p01, sc5_expected);
        let r_val = ks.challenge_ext2(tb, 1)[0];
        r_akita.push(r_val);
        sc5_expected = eval_univariate_on_grid_circuit(tb, &evals, r_val);
    }
    let v_akita = ks.receive_ext2_group(tb, proof_bytes, 1)[0];

    let mut p_zeta_1 = vec![zero_c; nv];
    let mut p_zeta_2 = vec![zero_c; nv];
    for b in 0..7 {
        p_zeta_1[b] = zeta_1[b];
        p_zeta_2[b] = zeta_2[b];
    }
    for b in 0..layout.slot_vars {
        p_zeta_1[layout.local_vars + b] = zeta_1[7 + b];
        p_zeta_2[layout.local_vars + b] = zeta_2[7 + b];
    }
    let eq0 = eval_eq_circuit(tb, &r_sc1, &r_akita);
    let eq1 = eval_eq_circuit(tb, &r_main, &r_akita);
    let eq2 = eval_eq_circuit(tb, &p_zeta_1, &r_akita);
    let eq3 = eval_eq_circuit(tb, &p_zeta_2, &r_akita);
    let b1_eq1 = CircuitExt2::mul(tb, b1, eq1);
    let b2_eq2 = CircuitExt2::mul(tb, b2, eq2);
    let b3_eq3 = CircuitExt2::mul(tb, b3, eq3);
    let eq_01 = CircuitExt2::add(tb, eq0, b1_eq1);
    let eq_23 = CircuitExt2::add(tb, b2_eq2, b3_eq3);
    let eq_comb_eval = CircuitExt2::add(tb, eq_01, eq_23);
    let rhs_sc5 = CircuitExt2::mul(tb, eq_comb_eval, v_akita);
    CircuitExt2::assert_eq(tb, rhs_sc5, sc5_expected);

    StageASumcheckCircuitOutput {
        r_akita,
        v_akita,
        zeta_1,
        zeta_2,
        commit_digest_words,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{prove_cpu, verify_cpu, PreparedStageB};
    use crate::circuit::PqTables;
    use crate::sponge_circuit::pq_to_ext2;
    use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
    use fluxe_batch_statement::witness::BatchPublicMatrices;
    use fluxe_stage_a_prover::StageAProver;

    #[test]
    fn test_stage_a_sumchecks_circuit_real_n64() {
        let matrix_seed = [0x17u8; 32];
        let prover = StageAProver::from_pinned_catalog(21).unwrap();
        let matrices = BatchPublicMatrices::from_seed(matrix_seed);
        let session = b"test-stage-a-sumcheck-circuit-n64";

        let (noop_pub, noop_proof) =
            fluxe_stage_a_prover::build_canonical_dummy_noop_proof(&matrices).unwrap();
        let raw = vec![(noop_pub, noop_proof); 64];
        let (bundle, _status) = prover
            .prove_and_verify_raw_batch(&matrices, &raw, DEFAULT_BZ_SQ, session)
            .unwrap();

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new(&tables.weight_crt);
        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
        let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_input(F128::new(
                u64::from_le_bytes(matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });
        let sz1: [CircuitExt2; 23] =
            std::array::from_fn(|i| CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.zeta_1[i])));
        let sz2: [CircuitExt2; 23] =
            std::array::from_fn(|i| CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.zeta_2[i])));
        let sy1 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_1));
        let sy2 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_2));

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

        let trace = tb.finish(64, vec![]);
        let geom = trace.geometry(&tables);
        println!(
            "[Stage-A Sumcheck Circuit N=64] dense_words={} dense_m={} ops={} r_akita={}",
            geom.dense_words,
            geom.dense_m,
            geom.operations,
            out.r_akita.len()
        );
        let prepared = PreparedStageB::compile(&tables, trace);
        crate::backend::debug_check_wiring_values(&tables, &prepared);
        let (b_proof, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &b_proof).expect("Stage-A sumcheck circuit must verify!");
    }

    #[test]
    fn test_stage_a_sumchecks_wires_fast() {
        use akita_transcript::{
            ext_challenges, new_verifier_channel, public_bytes, ProtocolSiteId,
        };
        use fluxe_batch_statement::config::FluxeExtField as JE;

        let matrix_seed = [0x17u8; 32];
        let prover = StageAProver::from_pinned_catalog(21).unwrap();
        let matrices = BatchPublicMatrices::from_seed(matrix_seed);
        let session = b"test-stage-a-sumcheck-circuit-n64";
        let (noop_pub, noop_proof) =
            fluxe_stage_a_prover::build_canonical_dummy_noop_proof(&matrices).unwrap();
        let raw = vec![(noop_pub, noop_proof); 64];
        let (bundle, _) = prover
            .prove_and_verify_raw_batch(&matrices, &raw, DEFAULT_BZ_SQ, session)
            .unwrap();

        // Native step-by-step link seed check
        let mut vch = new_verifier_channel(session, &bundle.proof.embedded_transcript);
        let mut hdr = Vec::with_capacity(56);
        hdr.extend_from_slice(&matrix_seed);
        hdr.extend_from_slice(&(64u64).to_le_bytes());
        hdr.extend_from_slice(&(21u64).to_le_bytes());
        hdr.extend_from_slice(&DEFAULT_BZ_SQ.to_le_bytes());
        let site_h = ProtocolSiteId {
            family: 0x464C_5841,
            invocation: 1,
            level: 0,
            stage: 0,
            round: 0,
            group: 0,
            limb: 0,
            detail: 1,
        };
        public_bytes(&mut vch, site_h, &hdr).unwrap();
        public_bytes(&mut vch, site_h, &bundle.public_inputs.commitment_bytes).unwrap();
        let nat_seed_exts: Vec<JE> = ext_challenges(&mut vch, site_h, 2).unwrap();
        let mut nat_link_seed = [0u8; 32];
        for (i, e) in nat_seed_exts.iter().enumerate() {
            nat_link_seed[i * 16..i * 16 + 8]
                .copy_from_slice(&e.c0().to_canonical_u64().to_le_bytes());
            nat_link_seed[i * 16 + 8..i * 16 + 16]
                .copy_from_slice(&e.c1().to_canonical_u64().to_le_bytes());
        }
        let (nat_z1, nat_z2) = pq_wire::derive_link_points(&nat_link_seed);
        assert_eq!(nat_z1, bundle.public_inputs.zeta_1, "native derive_link_points mismatch");
        assert_eq!(nat_z2, bundle.public_inputs.zeta_2);

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new(&tables.weight_crt);
        // Quick isolated check of (a) ks.challenge_ext2 step-by-step and (b) derive_link_points_circuit
        {
            let mut v0 = new_verifier_channel(session, &[]);
            let e0: Vec<JE> = ext_challenges(&mut v0, site_h, 1).unwrap();
            let e0 = e0[0];
            let mut ks0 = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
            let ke0 = ks0.challenge_ext2(&mut tb, 1)[0];
            assert_eq!(
                ke0.val(&tb),
                Fp64Ext2::new(e0.c0().to_canonical_u64(), e0.c1().to_canonical_u64()),
                "mismatch RIGHT AFTER new_standalone_verifier(session len={})",
                session.len()
            );

            let mut v1 = new_verifier_channel(session, &[]);
            public_bytes(&mut v1, site_h, &hdr).unwrap();
            let e1: Vec<JE> = ext_challenges(&mut v1, site_h, 1).unwrap();
            let e1 = e1[0];
            let mut ks1 = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
            ks1.absorb_public_bytes(&mut tb, &hdr);
            let ke1 = ks1.challenge_ext2(&mut tb, 1)[0];
            assert_eq!(
                ke1.val(&tb),
                Fp64Ext2::new(e1.c0().to_canonical_u64(), e1.c1().to_canonical_u64()),
                "mismatch AFTER hdr (len={})",
                hdr.len()
            );

            let mut ks_chk = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
            ks_chk.absorb_public_bytes(&mut tb, &hdr);
            ks_chk.absorb_public_bytes(&mut tb, &bundle.public_inputs.commitment_bytes);
            let chk_exts = ks_chk.challenge_ext2(&mut tb, 2);
            assert_eq!(
                chk_exts[0].val(&tb),
                Fp64Ext2::new(
                    nat_seed_exts[0].c0().to_canonical_u64(),
                    nat_seed_exts[0].c1().to_canonical_u64()
                ),
                "ks_chk link_seed[0] mismatch after commitment_bytes (len={})!",
                bundle.public_inputs.commitment_bytes.len()
            );
            let ls_w: [WireId; 4] = [chk_exts[0].c0, chk_exts[0].c1, chk_exts[1].c0, chk_exts[1].c1];
            let (dz1, _) = derive_link_points_circuit(&mut tb, &ls_w);
            assert_eq!(
                dz1[0].val(&tb),
                pq_to_ext2(bundle.public_inputs.zeta_1[0]),
                "derive_link_points_circuit[0] mismatch!"
            );
        }
        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
        let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
            tb.pub_input(F128::new(
                u64::from_le_bytes(matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });
        let sz1: [CircuitExt2; 23] =
            std::array::from_fn(|i| CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.zeta_1[i])));
        let sz2: [CircuitExt2; 23] =
            std::array::from_fn(|i| CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.zeta_2[i])));
        let sy1 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_1));
        let sy2 = CircuitExt2::from_public(&mut tb, pq_to_ext2(bundle.public_inputs.hat_w_2));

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
        for b in 0..13 {
            assert_eq!(
                out.zeta_1[b].val(&tb),
                pq_to_ext2(bundle.public_inputs.zeta_1[b]),
                "zeta_1[{b}] mismatch (commit_len={})",
                bundle.public_inputs.commitment_bytes.len()
            );
            assert_eq!(
                out.zeta_2[b].val(&tb),
                pq_to_ext2(bundle.public_inputs.zeta_2[b]),
                "zeta_2[{b}] mismatch"
            );
        }
        let trace = tb.finish(64, vec![]);
        let prepared = PreparedStageB::compile(&tables, trace);
        crate::backend::debug_check_wiring_values(&tables, &prepared);
    }
}
