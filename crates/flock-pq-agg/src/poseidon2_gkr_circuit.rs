//! In-circuit 30-layer `Poseidon2-GKR` verifier (`t = 12, r = 8, c = 4, R_F = 8, R_P = 22, x^5`)
//! matching `fluxe_batch_statement::poseidon2::verify_poseidon2_gkr` bit-for-bit.

use crate::circuit::TraceBuilder;
use crate::coupling::Fp64Ext2;
use crate::sponge_circuit::{CircuitExt2, KeccakSpongeCircuit, eval_eq_circuit};
use crate::tables::FP64_MODULUS;
use fluxe_batch_statement::poseidon2::{
    POSEIDON2_TOTAL_ROUNDS, POSEIDON2_V3_WIDTH, POSEIDON2_WIDTH, is_full_round, poseidon2_params,
    poseidon2_v3_params,
};

/// Output claim emitted by [`verify_poseidon2_gkr_circuit`] on raw permutation inputs.
pub(crate) struct Poseidon2GkrCircuitOutput {
    pub input_point_lsb: Vec<CircuitExt2>,
    pub input_lane_weights: [CircuitExt2; POSEIDON2_WIDTH],
    pub input_claim: CircuitExt2,
}

/// Output claim emitted by [`verify_poseidon2_v3_gkr_weighted_circuit`] (`t = 24`) on raw inputs.
pub(crate) struct Poseidon2V3GkrCircuitOutput {
    pub input_point_lsb: Vec<CircuitExt2>,
    pub input_lane_weights: [CircuitExt2; POSEIDON2_V3_WIDTH],
    pub input_claim: CircuitExt2,
}

#[inline]
fn sbox5_circuit(tb: &mut TraceBuilder<'_>, x: CircuitExt2) -> CircuitExt2 {
    let x2 = CircuitExt2::mul(tb, x, x);
    let x4 = CircuitExt2::mul(tb, x2, x2);
    CircuitExt2::mul(tb, x4, x)
}

#[inline]
fn apply_m4_transpose_circuit(tb: &mut TraceBuilder<'_>, w: &mut [CircuitExt2]) {
    let [w0, w1, w2, w3] = [w[0], w[1], w[2], w[3]];
    let s01 = CircuitExt2::add(tb, w0, w1);
    let s23 = CircuitExt2::add(tb, w2, w3);
    let sum = CircuitExt2::add(tb, s01, s23);
    let two_w0 = CircuitExt2::add(tb, w0, w0);
    let two_w1 = CircuitExt2::add(tb, w1, w1);
    let two_w2 = CircuitExt2::add(tb, w2, w2);
    let two_w3 = CircuitExt2::add(tb, w3, w3);
    let a0 = CircuitExt2::add(tb, sum, w0);
    let a1 = CircuitExt2::add(tb, sum, w1);
    let a2 = CircuitExt2::add(tb, sum, w2);
    let a3 = CircuitExt2::add(tb, sum, w3);
    w[0] = CircuitExt2::add(tb, a0, two_w3);
    w[1] = CircuitExt2::add(tb, a1, two_w0);
    w[2] = CircuitExt2::add(tb, a2, two_w1);
    w[3] = CircuitExt2::add(tb, a3, two_w2);
}

fn apply_external_mds_transpose_circuit(
    tb: &mut TraceBuilder<'_>,
    w: &mut [CircuitExt2; POSEIDON2_WIDTH],
) {
    let mut bsum = [CircuitExt2::zero(tb); 4];
    for j in 0..4 {
        let s01 = CircuitExt2::add(tb, w[j], w[4 + j]);
        bsum[j] = CircuitExt2::add(tb, s01, w[8 + j]);
    }
    for blk in 0..3 {
        for j in 0..4 {
            w[4 * blk + j] = CircuitExt2::add(tb, w[4 * blk + j], bsum[j]);
        }
    }
    for blk in 0..3 {
        apply_m4_transpose_circuit(tb, &mut w[4 * blk..4 * blk + 4]);
    }
}

fn apply_internal_mds_transpose_circuit(
    tb: &mut TraceBuilder<'_>,
    w: &mut [CircuitExt2; POSEIDON2_WIDTH],
    diag: &[u64; POSEIDON2_WIDTH],
) {
    let mut sum = w[0];
    for j in 1..POSEIDON2_WIDTH {
        sum = CircuitExt2::add(tb, sum, w[j]);
    }
    for j in 0..POSEIDON2_WIDTH {
        let d_c = CircuitExt2::from_const(tb, Fp64Ext2::new(diag[j], 0));
        let dw = CircuitExt2::mul(tb, d_c, w[j]);
        w[j] = CircuitExt2::add(tb, dw, sum);
    }
}

/// Evaluates a degree-6 univariate polynomial given its 7 evaluations on `{0, 1, 2, 3, 4, 5, 6}`
/// at `r` using prefix/suffix Lagrange interpolation (`22` Ext2Muls instead of `49`, matching
/// `poseidon2::eval_deg6_from_grid` bit-for-bit).
fn eval_deg6_from_grid_circuit(
    tb: &mut TraceBuilder<'_>,
    evals: &[CircuitExt2; 7],
    r: CircuitExt2,
) -> CircuitExt2 {
    use crate::sponge_circuit::fp64_pow_nat;
    const DENOMS: [i64; 7] = [720, -120, 48, -36, 48, -120, 720];

    let one = CircuitExt2::one(tb);
    let r_minus: [CircuitExt2; 7] = std::array::from_fn(|j| {
        if j == 0 {
            r
        } else {
            let jc = CircuitExt2::from_const(tb, Fp64Ext2::new(j as u64, 0));
            CircuitExt2::sub(tb, r, jc)
        }
    });

    // Prefix products `pref[k] = prod_{j < k} (r - j)` (`5` Ext2Muls)
    let mut pref = [one; 7];
    pref[1] = r_minus[0];
    for k in 2..7usize {
        pref[k] = CircuitExt2::mul(tb, pref[k - 1], r_minus[k - 1]);
    }
    // Suffix products `suf[k] = prod_{j > k} (r - j)` (`5` Ext2Muls)
    let mut suf = [one; 7];
    suf[5] = r_minus[6];
    for k in (0..5usize).rev() {
        suf[k] = CircuitExt2::mul(tb, suf[k + 1], r_minus[k + 1]);
    }

    let mut res = CircuitExt2::zero(tb);
    for k in 0..7usize {
        let num = if k == 0 {
            suf[0]
        } else if k == 6 {
            pref[6]
        } else {
            CircuitExt2::mul(tb, pref[k], suf[k])
        };
        let d = DENOMS[k];
        let d_u64 = if d >= 0 {
            d as u64
        } else {
            FP64_MODULUS - ((-d) as u64)
        };
        let inv_d = fp64_pow_nat(d_u64, FP64_MODULUS - 2);
        let inv_d_c = CircuitExt2::from_const(tb, Fp64Ext2::new(inv_d, 0));
        let scaled = CircuitExt2::mul(tb, num, inv_d_c);
        let term = CircuitExt2::mul(tb, evals[k], scaled);
        res = CircuitExt2::add(tb, res, term);
    }
    res
}

/// Complete in-circuit 30-layer `Poseidon2-GKR` verifier matching `poseidon2::verify_poseidon2_gkr`.
#[allow(dead_code)]
pub(crate) fn verify_poseidon2_gkr_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_m: usize,
    out_point_lsb: &[CircuitExt2],
    out_lane_weights: [CircuitExt2; POSEIDON2_WIDTH],
    out_claim: CircuitExt2,
) -> Poseidon2GkrCircuitOutput {
    assert_eq!(out_point_lsb.len(), log_m);
    let params = poseidon2_params();
    let diag_u64: [u64; POSEIDON2_WIDTH] =
        std::array::from_fn(|j| params.internal_diag[j].to_canonical_u64());

    ks.absorb_public_bytes(tb, &(log_m as u64).to_le_bytes());

    let mut cur_point = out_point_lsb.to_vec();
    let mut cur_weights = out_lane_weights;
    let mut cur_claim = out_claim;

    for r in (0..POSEIDON2_TOTAL_ROUNDS).rev() {
        let rc = &params.round_constants[r];
        let mut next_point = Vec::with_capacity(log_m);

        if is_full_round(r) {
            apply_external_mds_transpose_circuit(tb, &mut cur_weights);
            let mut running = cur_claim;
            for _step in 0..log_m {
                let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
                let e1 = CircuitExt2::sub(tb, running, msg[0]);
                let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
                let ch = ks.challenge_ext2(tb, 1)[0];
                running = eval_deg6_from_grid_circuit(tb, &evals, ch);
                next_point.push(ch);
            }

            let claimed_lanes = ks.receive_ext2_group(tb, proof_bytes, POSEIDON2_WIDTH);
            let eq_val = eval_eq_circuit(tb, &cur_point, &next_point);
            let mut sbox_sum = CircuitExt2::zero(tb);
            for l in 0..POSEIDON2_WIDTH {
                let rc_c = CircuitExt2::from_const(tb, Fp64Ext2::new(rc[l].to_canonical_u64(), 0));
                let shifted = CircuitExt2::add(tb, claimed_lanes[l], rc_c);
                let sb = sbox5_circuit(tb, shifted);
                let term = CircuitExt2::mul(tb, cur_weights[l], sb);
                sbox_sum = CircuitExt2::add(tb, sbox_sum, term);
            }
            let lhs = CircuitExt2::mul(tb, eq_val, sbox_sum);
            CircuitExt2::assert_eq(tb, lhs, running);

            let beta = ks.challenge_ext2(tb, 1)[0];
            let mut pow = CircuitExt2::one(tb);
            let mut next_claim = CircuitExt2::zero(tb);
            for l in 0..POSEIDON2_WIDTH {
                cur_weights[l] = pow;
                let term = CircuitExt2::mul(tb, pow, claimed_lanes[l]);
                next_claim = CircuitExt2::add(tb, next_claim, term);
                if l + 1 < POSEIDON2_WIDTH {
                    pow = CircuitExt2::mul(tb, pow, beta);
                }
            }
            cur_point = next_point;
            cur_claim = next_claim;
        } else {
            apply_internal_mds_transpose_circuit(tb, &mut cur_weights, &diag_u64);
            let w0 = cur_weights[0];
            let rc0 = CircuitExt2::from_const(tb, Fp64Ext2::new(rc[0].to_canonical_u64(), 0));
            let mut running = cur_claim;
            for _step in 0..log_m {
                let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
                let e1 = CircuitExt2::sub(tb, running, msg[0]);
                let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
                let ch = ks.challenge_ext2(tb, 1)[0];
                running = eval_deg6_from_grid_circuit(tb, &evals, ch);
                next_point.push(ch);
            }

            let pair = ks.receive_ext2_group(tb, proof_bytes, 2);
            let eq_val = eval_eq_circuit(tb, &cur_point, &next_point);
            let shifted = CircuitExt2::add(tb, pair[0], rc0);
            let sb = sbox5_circuit(tb, shifted);
            let w0_sb = CircuitExt2::mul(tb, w0, sb);
            let inner = CircuitExt2::add(tb, w0_sb, pair[1]);
            let lhs = CircuitExt2::mul(tb, eq_val, inner);
            CircuitExt2::assert_eq(tb, lhs, running);

            let beta = ks.challenge_ext2(tb, 1)[0];
            cur_weights[0] = beta;
            let b_p0 = CircuitExt2::mul(tb, beta, pair[0]);
            cur_claim = CircuitExt2::add(tb, b_p0, pair[1]);
            cur_point = next_point;
        }
    }

    apply_external_mds_transpose_circuit(tb, &mut cur_weights);

    Poseidon2GkrCircuitOutput {
        input_point_lsb: cur_point,
        input_lane_weights: cur_weights,
        input_claim: cur_claim,
    }
}

/// Complete in-circuit generalized 30-layer `Poseidon2-GKR` verifier matching
/// `fluxe_batch_statement::poseidon2::verify_poseidon2_gkr_weighted` bit-for-bit.
pub(crate) fn verify_poseidon2_gkr_weighted_circuit<F>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_m: usize,
    out_claim: CircuitExt2,
    eval_top_weights: F,
) -> Poseidon2GkrCircuitOutput
where
    F: FnOnce(&mut TraceBuilder<'_>, &[CircuitExt2]) -> [CircuitExt2; POSEIDON2_WIDTH],
{
    let params = poseidon2_params();
    let diag_u64: [u64; POSEIDON2_WIDTH] =
        std::array::from_fn(|j| params.internal_diag[j].to_canonical_u64());

    ks.absorb_public_bytes(tb, &(log_m as u64).to_le_bytes());

    let r_top = POSEIDON2_TOTAL_ROUNDS - 1;
    let rc_top = &params.round_constants[r_top];
    let mut running = out_claim;
    let mut cur_point = Vec::with_capacity(log_m);
    for _step in 0..log_m {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
        let e1 = CircuitExt2::sub(tb, running, msg[0]);
        let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
        let ch = ks.challenge_ext2(tb, 1)[0];
        running = eval_deg6_from_grid_circuit(tb, &evals, ch);
        cur_point.push(ch);
    }

    let claimed_lanes = ks.receive_ext2_group(tb, proof_bytes, POSEIDON2_WIDTH);
    let mut top_w_at_pt = eval_top_weights(tb, &cur_point);
    apply_external_mds_transpose_circuit(tb, &mut top_w_at_pt);
    let mut sbox_sum = CircuitExt2::zero(tb);
    for l in 0..POSEIDON2_WIDTH {
        let rc_c = CircuitExt2::from_const(tb, Fp64Ext2::new(rc_top[l].to_canonical_u64(), 0));
        let shifted = CircuitExt2::add(tb, claimed_lanes[l], rc_c);
        let sb = sbox5_circuit(tb, shifted);
        let term = CircuitExt2::mul(tb, top_w_at_pt[l], sb);
        sbox_sum = CircuitExt2::add(tb, sbox_sum, term);
    }
    CircuitExt2::assert_eq(tb, sbox_sum, running);

    let beta = ks.challenge_ext2(tb, 1)[0];
    let mut cur_weights = [CircuitExt2::zero(tb); POSEIDON2_WIDTH];
    let mut pow = CircuitExt2::one(tb);
    let mut cur_claim = CircuitExt2::zero(tb);
    for l in 0..POSEIDON2_WIDTH {
        cur_weights[l] = pow;
        let term = CircuitExt2::mul(tb, pow, claimed_lanes[l]);
        cur_claim = CircuitExt2::add(tb, cur_claim, term);
        if l + 1 < POSEIDON2_WIDTH {
            pow = CircuitExt2::mul(tb, pow, beta);
        }
    }

    for r in (0..r_top).rev() {
        let rc = &params.round_constants[r];
        let mut next_point = Vec::with_capacity(log_m);

        if is_full_round(r) {
            apply_external_mds_transpose_circuit(tb, &mut cur_weights);
            let mut running = cur_claim;
            for _step in 0..log_m {
                let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
                let e1 = CircuitExt2::sub(tb, running, msg[0]);
                let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
                let ch = ks.challenge_ext2(tb, 1)[0];
                running = eval_deg6_from_grid_circuit(tb, &evals, ch);
                next_point.push(ch);
            }

            let claimed_lanes = ks.receive_ext2_group(tb, proof_bytes, POSEIDON2_WIDTH);
            let eq_val = eval_eq_circuit(tb, &cur_point, &next_point);
            let mut sbox_sum = CircuitExt2::zero(tb);
            for l in 0..POSEIDON2_WIDTH {
                let rc_c = CircuitExt2::from_const(tb, Fp64Ext2::new(rc[l].to_canonical_u64(), 0));
                let shifted = CircuitExt2::add(tb, claimed_lanes[l], rc_c);
                let sb = sbox5_circuit(tb, shifted);
                let term = CircuitExt2::mul(tb, cur_weights[l], sb);
                sbox_sum = CircuitExt2::add(tb, sbox_sum, term);
            }
            let lhs = CircuitExt2::mul(tb, eq_val, sbox_sum);
            CircuitExt2::assert_eq(tb, lhs, running);

            let beta = ks.challenge_ext2(tb, 1)[0];
            let mut pow = CircuitExt2::one(tb);
            let mut next_claim = CircuitExt2::zero(tb);
            for l in 0..POSEIDON2_WIDTH {
                cur_weights[l] = pow;
                let term = CircuitExt2::mul(tb, pow, claimed_lanes[l]);
                next_claim = CircuitExt2::add(tb, next_claim, term);
                if l + 1 < POSEIDON2_WIDTH {
                    pow = CircuitExt2::mul(tb, pow, beta);
                }
            }
            cur_point = next_point;
            cur_claim = next_claim;
        } else {
            apply_internal_mds_transpose_circuit(tb, &mut cur_weights, &diag_u64);
            let w0 = cur_weights[0];
            let rc0 = CircuitExt2::from_const(tb, Fp64Ext2::new(rc[0].to_canonical_u64(), 0));
            let mut running = cur_claim;
            for _step in 0..log_m {
                let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
                let e1 = CircuitExt2::sub(tb, running, msg[0]);
                let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
                let ch = ks.challenge_ext2(tb, 1)[0];
                running = eval_deg6_from_grid_circuit(tb, &evals, ch);
                next_point.push(ch);
            }

            let pair = ks.receive_ext2_group(tb, proof_bytes, 2);
            let eq_val = eval_eq_circuit(tb, &cur_point, &next_point);
            let shifted = CircuitExt2::add(tb, pair[0], rc0);
            let sb = sbox5_circuit(tb, shifted);
            let w0_sb = CircuitExt2::mul(tb, w0, sb);
            let inner = CircuitExt2::add(tb, w0_sb, pair[1]);
            let lhs = CircuitExt2::mul(tb, eq_val, inner);
            CircuitExt2::assert_eq(tb, lhs, running);

            let beta = ks.challenge_ext2(tb, 1)[0];
            cur_weights[0] = beta;
            let b_p0 = CircuitExt2::mul(tb, beta, pair[0]);
            cur_claim = CircuitExt2::add(tb, b_p0, pair[1]);
            cur_point = next_point;
        }
    }

    apply_external_mds_transpose_circuit(tb, &mut cur_weights);

    Poseidon2GkrCircuitOutput {
        input_point_lsb: cur_point,
        input_lane_weights: cur_weights,
        input_claim: cur_claim,
    }
}

fn apply_external_mds_v3_transpose_circuit(
    tb: &mut TraceBuilder<'_>,
    w: &mut [CircuitExt2; POSEIDON2_V3_WIDTH],
) {
    let mut bsum = [CircuitExt2::zero(tb); 4];
    for j in 0..4 {
        let s01 = CircuitExt2::add(tb, w[j], w[4 + j]);
        let s23 = CircuitExt2::add(tb, w[8 + j], w[12 + j]);
        let s45 = CircuitExt2::add(tb, w[16 + j], w[20 + j]);
        let s0123 = CircuitExt2::add(tb, s01, s23);
        bsum[j] = CircuitExt2::add(tb, s0123, s45);
    }
    for blk in 0..6 {
        for j in 0..4 {
            w[4 * blk + j] = CircuitExt2::add(tb, w[4 * blk + j], bsum[j]);
        }
    }
    for blk in 0..6 {
        apply_m4_transpose_circuit(tb, &mut w[4 * blk..4 * blk + 4]);
    }
}

fn apply_internal_mds_v3_transpose_circuit(
    tb: &mut TraceBuilder<'_>,
    w: &mut [CircuitExt2; POSEIDON2_V3_WIDTH],
    diag: &[u64; POSEIDON2_V3_WIDTH],
) {
    let mut sum = w[0];
    for j in 1..POSEIDON2_V3_WIDTH {
        sum = CircuitExt2::add(tb, sum, w[j]);
    }
    for j in 0..POSEIDON2_V3_WIDTH {
        let d_c = CircuitExt2::from_const(tb, Fp64Ext2::new(diag[j], 0));
        let dw = CircuitExt2::mul(tb, d_c, w[j]);
        w[j] = CircuitExt2::add(tb, dw, sum);
    }
}

/// Complete in-circuit generalized 30-layer `Poseidon2-V3-GKR` (`t = 24, rate = 20, cap = 4`)
/// verifier matching `fluxe_batch_statement::poseidon2::verify_poseidon2_v3_gkr_weighted` bit-for-bit.
pub(crate) fn verify_poseidon2_v3_gkr_weighted_circuit<F>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    log_m: usize,
    out_claim: CircuitExt2,
    eval_top_weights: F,
) -> Poseidon2V3GkrCircuitOutput
where
    F: FnOnce(&mut TraceBuilder<'_>, &[CircuitExt2]) -> [CircuitExt2; POSEIDON2_V3_WIDTH],
{
    let params = poseidon2_v3_params();
    let diag_u64: [u64; POSEIDON2_V3_WIDTH] =
        std::array::from_fn(|j| params.internal_diag[j].to_canonical_u64());

    ks.absorb_public_bytes(tb, &(log_m as u64).to_le_bytes());

    let r_top = POSEIDON2_TOTAL_ROUNDS - 1;
    let rc_top = &params.round_constants[r_top];
    let mut running = out_claim;
    let mut cur_point = Vec::with_capacity(log_m);
    for _step in 0..log_m {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
        let e1 = CircuitExt2::sub(tb, running, msg[0]);
        let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
        let ch = ks.challenge_ext2(tb, 1)[0];
        running = eval_deg6_from_grid_circuit(tb, &evals, ch);
        cur_point.push(ch);
    }

    let claimed_lanes = ks.receive_ext2_group(tb, proof_bytes, POSEIDON2_V3_WIDTH);
    let mut top_w_at_pt = eval_top_weights(tb, &cur_point);
    apply_external_mds_v3_transpose_circuit(tb, &mut top_w_at_pt);
    let mut sbox_sum = CircuitExt2::zero(tb);
    for l in 0..POSEIDON2_V3_WIDTH {
        let rc_c = CircuitExt2::from_const(tb, Fp64Ext2::new(rc_top[l].to_canonical_u64(), 0));
        let shifted = CircuitExt2::add(tb, claimed_lanes[l], rc_c);
        let sb = sbox5_circuit(tb, shifted);
        let term = CircuitExt2::mul(tb, top_w_at_pt[l], sb);
        sbox_sum = CircuitExt2::add(tb, sbox_sum, term);
    }
    CircuitExt2::assert_eq(tb, sbox_sum, running);

    let beta = ks.challenge_ext2(tb, 1)[0];
    let mut cur_weights = [CircuitExt2::zero(tb); POSEIDON2_V3_WIDTH];
    let mut pow = CircuitExt2::one(tb);
    let mut cur_claim = CircuitExt2::zero(tb);
    for l in 0..POSEIDON2_V3_WIDTH {
        cur_weights[l] = pow;
        let term = CircuitExt2::mul(tb, pow, claimed_lanes[l]);
        cur_claim = CircuitExt2::add(tb, cur_claim, term);
        if l + 1 < POSEIDON2_V3_WIDTH {
            pow = CircuitExt2::mul(tb, pow, beta);
        }
    }

    for r in (0..r_top).rev() {
        let rc = &params.round_constants[r];
        let mut next_point = Vec::with_capacity(log_m);

        if is_full_round(r) {
            apply_external_mds_v3_transpose_circuit(tb, &mut cur_weights);
            let mut running = cur_claim;
            for _step in 0..log_m {
                let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
                let e1 = CircuitExt2::sub(tb, running, msg[0]);
                let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
                let ch = ks.challenge_ext2(tb, 1)[0];
                running = eval_deg6_from_grid_circuit(tb, &evals, ch);
                next_point.push(ch);
            }

            let claimed_lanes = ks.receive_ext2_group(tb, proof_bytes, POSEIDON2_V3_WIDTH);
            let eq_val = eval_eq_circuit(tb, &cur_point, &next_point);
            let mut sbox_sum = CircuitExt2::zero(tb);
            for l in 0..POSEIDON2_V3_WIDTH {
                let rc_c = CircuitExt2::from_const(tb, Fp64Ext2::new(rc[l].to_canonical_u64(), 0));
                let shifted = CircuitExt2::add(tb, claimed_lanes[l], rc_c);
                let sb = sbox5_circuit(tb, shifted);
                let term = CircuitExt2::mul(tb, cur_weights[l], sb);
                sbox_sum = CircuitExt2::add(tb, sbox_sum, term);
            }
            let lhs = CircuitExt2::mul(tb, eq_val, sbox_sum);
            CircuitExt2::assert_eq(tb, lhs, running);

            let beta = ks.challenge_ext2(tb, 1)[0];
            let mut pow = CircuitExt2::one(tb);
            let mut next_claim = CircuitExt2::zero(tb);
            for l in 0..POSEIDON2_V3_WIDTH {
                cur_weights[l] = pow;
                let term = CircuitExt2::mul(tb, pow, claimed_lanes[l]);
                next_claim = CircuitExt2::add(tb, next_claim, term);
                if l + 1 < POSEIDON2_V3_WIDTH {
                    pow = CircuitExt2::mul(tb, pow, beta);
                }
            }
            cur_point = next_point;
            cur_claim = next_claim;
        } else {
            apply_internal_mds_v3_transpose_circuit(tb, &mut cur_weights, &diag_u64);
            let w0 = cur_weights[0];
            let rc0 = CircuitExt2::from_const(tb, Fp64Ext2::new(rc[0].to_canonical_u64(), 0));
            let mut running = cur_claim;
            for _step in 0..log_m {
                let msg = ks.receive_ext2_group(tb, proof_bytes, 6);
                let e1 = CircuitExt2::sub(tb, running, msg[0]);
                let evals = [msg[0], e1, msg[1], msg[2], msg[3], msg[4], msg[5]];
                let ch = ks.challenge_ext2(tb, 1)[0];
                running = eval_deg6_from_grid_circuit(tb, &evals, ch);
                next_point.push(ch);
            }

            let pair = ks.receive_ext2_group(tb, proof_bytes, 2);
            let eq_val = eval_eq_circuit(tb, &cur_point, &next_point);
            let shifted = CircuitExt2::add(tb, pair[0], rc0);
            let sb = sbox5_circuit(tb, shifted);
            let w0_sb = CircuitExt2::mul(tb, w0, sb);
            let inner = CircuitExt2::add(tb, w0_sb, pair[1]);
            let lhs = CircuitExt2::mul(tb, eq_val, inner);
            CircuitExt2::assert_eq(tb, lhs, running);

            let beta = ks.challenge_ext2(tb, 1)[0];
            cur_weights[0] = beta;
            let b_p0 = CircuitExt2::mul(tb, beta, pair[0]);
            cur_claim = CircuitExt2::add(tb, b_p0, pair[1]);
            cur_point = next_point;
        }
    }

    apply_external_mds_v3_transpose_circuit(tb, &mut cur_weights);

    Poseidon2V3GkrCircuitOutput {
        input_point_lsb: cur_point,
        input_lane_weights: cur_weights,
        input_claim: cur_claim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedStageB, debug_check_wiring_values, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables};
    use crate::tables::WeightCrtTable;
    use fluxe_batch_statement::config::{FluxeBaseField, FluxeExtField};
    use fluxe_batch_statement::field::eq_eval_table;
    use fluxe_batch_statement::poseidon2::{
        poseidon2_permute, prove_poseidon2_gkr, verify_poseidon2_gkr,
    };
    use jolt_field::{Ring, Zero};

    fn jolt_to_ext2(v: FluxeExtField) -> Fp64Ext2 {
        Fp64Ext2::new(v.c0().to_canonical_u64(), v.c1().to_canonical_u64())
    }

    #[test]
    fn test_poseidon2_gkr_30_layers_circuit_flock_prove_verify_and_fault_injection() {
        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        let log_m = 6usize; // 64 parallel Poseidon2 permutations
        let m = 1usize << log_m;
        let inputs: Vec<[FluxeBaseField; POSEIDON2_WIDTH]> = (0..m)
            .map(|i| {
                std::array::from_fn(|l| {
                    FluxeBaseField::from_u64((i as u64 + 1) * 1009 + (l as u64) * 37 + 13)
                })
            })
            .collect();
        let out_point: Vec<FluxeExtField> = (0..log_m)
            .map(|k| {
                FluxeExtField::new(
                    FluxeBaseField::from_u64(k as u64 + 3),
                    FluxeBaseField::from_u64(k as u64 + 11),
                )
            })
            .collect();
        let out_weights: [FluxeExtField; POSEIDON2_WIDTH] = std::array::from_fn(|l| {
            if l < 4 {
                FluxeExtField::new(
                    FluxeBaseField::from_u64(l as u64 + 1),
                    FluxeBaseField::from_u64(l as u64 + 5),
                )
            } else {
                FluxeExtField::zero()
            }
        });

        let eq_out = eq_eval_table(&out_point);
        let mut out_claim = FluxeExtField::zero();
        for (i, inp) in inputs.iter().enumerate() {
            let mut st = *inp;
            poseidon2_permute(&mut st);
            let mut dot = FluxeExtField::zero();
            for l in 0..POSEIDON2_WIDTH {
                dot += out_weights[l] * FluxeExtField::new(st[l], FluxeBaseField::zero());
            }
            out_claim += eq_out[i] * dot;
        }

        let session = b"FLUXE-POSEIDON2-GKR-CIRCUIT-TEST";
        let mut p_chan = akita_transcript::new_prover_channel(session);
        let p_res =
            prove_poseidon2_gkr(&mut p_chan, &inputs, &out_point, out_weights, out_claim).unwrap();
        let proof_bytes = p_chan.narg_string().to_vec();

        let mut v_chan = akita_transcript::new_verifier_channel(session, &proof_bytes);
        let v_res =
            verify_poseidon2_gkr(&mut v_chan, log_m, &out_point, out_weights, out_claim).unwrap();
        assert_eq!(p_res, v_res);

        let build = |bytes: &[u8], mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
            let op_c: Vec<CircuitExt2> = out_point
                .iter()
                .map(|&v| CircuitExt2::from_public(&mut tb, jolt_to_ext2(v)))
                .collect();
            let ow_c: [CircuitExt2; POSEIDON2_WIDTH] = std::array::from_fn(|l| {
                CircuitExt2::from_public(&mut tb, jolt_to_ext2(out_weights[l]))
            });
            let oc_c = CircuitExt2::from_public(&mut tb, jolt_to_ext2(out_claim));

            let out =
                verify_poseidon2_gkr_circuit(&mut tb, &mut ks, bytes, log_m, &op_c, ow_c, oc_c);
            ks.check_eof(bytes);

            let exp_claim = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_res.input_claim));
            CircuitExt2::assert_eq(&mut tb, out.input_claim, exp_claim);
            for (got, &exp) in out.input_point_lsb.iter().zip(&v_res.input_point_lsb) {
                let ec = CircuitExt2::from_public(&mut tb, jolt_to_ext2(exp));
                CircuitExt2::assert_eq(&mut tb, *got, ec);
            }
            for (got, &exp) in out.input_lane_weights.iter().zip(&v_res.input_lane_weights) {
                let ec = CircuitExt2::from_public(&mut tb, jolt_to_ext2(exp));
                CircuitExt2::assert_eq(&mut tb, *got, ec);
            }
            tb.finish(m, Vec::new())
        };

        let honest = build(&proof_bytes, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        eprintln!(
            "[Poseidon2-GKR 30-layers N=64] dense_words={} ({:.2}M) dense_m={} ext2_muls={} keccaks={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.ext2_mul_rows.len(),
            prepared.trace.keccak_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest Poseidon2-GKR Flock proof must verify");

        // Fault injection: tamper with a sumcheck round message -> Flock MUST reject!
        let mut bad_bytes = proof_bytes.clone();
        bad_bytes[16] ^= 1;
        let bad_trace = build(&bad_bytes, BuildMode::Lenient);
        assert!(bad_trace.violations > 0, "forged Poseidon2-GKR round must violate circuit");
        let bad_prep = PreparedStageB::compile(&tables, bad_trace);
        let (bad_bundle, _) = prove_cpu(&tables, &bad_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle).is_err(),
            "forged Poseidon2-GKR proof was accepted!"
        );
    }

    #[test]
    fn test_poseidon2_v3_gkr_30_layers_weighted_circuit_flock_prove_verify_and_fault_injection() {
        use fluxe_batch_statement::field::eq_eval;
        use fluxe_batch_statement::poseidon2::{
            poseidon2_v3_permute, prove_poseidon2_v3_gkr_weighted,
            verify_poseidon2_v3_gkr_weighted,
        };

        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        let log_m = 4usize;
        let m = 1usize << log_m;
        let inputs: Vec<[FluxeBaseField; POSEIDON2_V3_WIDTH]> = (0..m)
            .map(|i| {
                std::array::from_fn(|l| {
                    FluxeBaseField::from_u64((i as u64 + 1) * 1009 + (l as u64) * 37 + 13)
                })
            })
            .collect();
        let out_point: Vec<FluxeExtField> = (0..log_m)
            .map(|k| {
                FluxeExtField::new(
                    FluxeBaseField::from_u64(k as u64 + 3),
                    FluxeBaseField::from_u64(k as u64 + 11),
                )
            })
            .collect();
        let out_weights: [FluxeExtField; POSEIDON2_V3_WIDTH] = std::array::from_fn(|l| {
            FluxeExtField::new(
                FluxeBaseField::from_u64(l as u64 + 1),
                FluxeBaseField::from_u64(l as u64 + 5),
            )
        });
        let eq_out = eq_eval_table(&out_point);
        let top_weights: Vec<[FluxeExtField; POSEIDON2_V3_WIDTH]> = eq_out
            .iter()
            .map(|&e| std::array::from_fn(|l| e * out_weights[l]))
            .collect();
        let mut out_claim = FluxeExtField::zero();
        for (i, &inp) in inputs.iter().enumerate() {
            let st = poseidon2_v3_permute(inp);
            for l in 0..POSEIDON2_V3_WIDTH {
                out_claim += top_weights[i][l] * FluxeExtField::new(st[l], FluxeBaseField::zero());
            }
        }

        let session = b"FLUXE-POSEIDON2-V3-GKR-CIRCUIT-TEST";
        let mut p_chan = akita_transcript::new_prover_channel(session);
        let p_res =
            prove_poseidon2_v3_gkr_weighted(&mut p_chan, &inputs, &top_weights, out_claim).unwrap();
        let proof_bytes = p_chan.narg_string().to_vec();

        let mut v_chan = akita_transcript::new_verifier_channel(session, &proof_bytes);
        let v_res = verify_poseidon2_v3_gkr_weighted(&mut v_chan, log_m, out_claim, |pt| {
            let e = eq_eval(&out_point, pt);
            std::array::from_fn(|l| e * out_weights[l])
        })
        .unwrap();
        assert_eq!(p_res, v_res);

        let build = |bytes: &[u8], mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
            let op_c: Vec<CircuitExt2> = out_point
                .iter()
                .map(|&v| CircuitExt2::from_public(&mut tb, jolt_to_ext2(v)))
                .collect();
            let ow_c: [CircuitExt2; POSEIDON2_V3_WIDTH] = std::array::from_fn(|l| {
                CircuitExt2::from_public(&mut tb, jolt_to_ext2(out_weights[l]))
            });
            let oc_c = CircuitExt2::from_public(&mut tb, jolt_to_ext2(out_claim));

            let out = verify_poseidon2_v3_gkr_weighted_circuit(
                &mut tb,
                &mut ks,
                bytes,
                log_m,
                oc_c,
                |tb, pt| {
                    let e = eval_eq_circuit(tb, &op_c, pt);
                    std::array::from_fn(|l| CircuitExt2::mul(tb, e, ow_c[l]))
                },
            );
            ks.check_eof(bytes);

            let exp_claim = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_res.input_claim));
            CircuitExt2::assert_eq(&mut tb, out.input_claim, exp_claim);
            for (got, &exp) in out.input_point_lsb.iter().zip(&v_res.input_point_lsb) {
                let ec = CircuitExt2::from_public(&mut tb, jolt_to_ext2(exp));
                CircuitExt2::assert_eq(&mut tb, *got, ec);
            }
            for (got, &exp) in out.input_lane_weights.iter().zip(&v_res.input_lane_weights) {
                let ec = CircuitExt2::from_public(&mut tb, jolt_to_ext2(exp));
                CircuitExt2::assert_eq(&mut tb, *got, ec);
            }
            tb.finish(m, Vec::new())
        };

        let honest = build(&proof_bytes, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest Poseidon2-V3-GKR Flock proof must verify");

        let mut bad_bytes = proof_bytes.clone();
        bad_bytes[16] ^= 1;
        let bad_trace = build(&bad_bytes, BuildMode::Lenient);
        assert!(bad_trace.violations > 0, "forged Poseidon2-V3-GKR round must violate circuit");
        let bad_prep = PreparedStageB::compile(&tables, bad_trace);
        let (bad_bundle, _) = prove_cpu(&tables, &bad_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle).is_err(),
            "forged Poseidon2-V3-GKR proof was accepted!"
        );
    }
}
