//! In-circuit Dovetail 3-Chunk `F128 -> F_{p^2}` Binary-to-Prime Polynomial Lift verifier.
//!
//! Operates directly on packed `F128` wires in canonical polynomial basis $X^0, \dots, X^{127}$
//! via [`F128LiftEvalTable`] (never unpacking cube bits into separate `F128` wires), enforces
//! strict canonical range checks `0 <= c'_j < p` on all `382` integer lift coefficients via
//! [`LiftCoeffCheck32Table`], checks `(C' mod 2) mod (x^128 + x^7 + x^2 + x + 1) == v_h` via
//! [`F128TowerMulTable`], evaluates `C'(xi)` in $\mathbb{F}_{p^2}$, and evaluates the 3-chunk
//! lifted weight multilinear extension $\widetilde{W}_{\text{lift}}(r_{\text{prime}}, \text{upper})$
//! via `F128LiftEval` + `Fp64Ext2Fold`.

use flock_field::F128;

use crate::circuit::{TraceBuilder, WireId};
use crate::sponge_circuit::{CircuitExt2, unpack_pair64};
use crate::tables::LiftCoeffCheck32Table;

/// Degree-<= 381 integer polynomial lift has `3 * 127 + 1 = 382` canonical Fp64 coefficients.
pub const LIFT_COEFFICIENTS: usize = 382;
/// `ceil(382 / 32) = 12` rows of `LiftCoeffCheck32Table`.
pub const LIFT_CHECK_CHUNKS: usize = LIFT_COEFFICIENTS.div_ceil(LiftCoeffCheck32Table::NUM_COEFFS);

/// In-circuit output of the 3-chunk `F128 -> F_{p^2}` binary-to-prime lift.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct LiftCircuitOutput {
    /// `C'(xi)` evaluated in $\mathbb{F}_{p^2}$ (the claimed linear target for Stage A's F8/opening).
    pub c_at_xi: CircuitExt2,
    /// Multilinear extension of the 3-chunk lift weight $\widetilde{W}_{\text{lift}}(r_{\text{prime}}, \text{upper}) \in \mathbb{F}_{p^2}$.
    pub weight_ext: CircuitExt2,
}

/// Builds the LSB-first equality table `eq(r, u) in GF(2^128)` for `u in 0..2^{r.len()}`
/// directly on packed `F128` wires (`1 + r` at bit 0, `r` at bit 1).
pub(crate) fn eq_table_f128_circuit(tb: &mut TraceBuilder<'_>, r: &[WireId]) -> Vec<WireId> {
    let one = tb.pub_const(F128::ONE);
    let mut out = Vec::with_capacity(1usize << r.len());
    out.push(one);
    for &ri in r {
        let len = out.len();
        out.resize(len * 2, one);
        for j in 0..len {
            let lo_prev = out[j];
            let hi = tb.emit_f128_mul(lo_prev, ri);
            let lo = tb.emit_f128_add(lo_prev, hi);
            out[j] = lo;
            out[j + len] = hi;
        }
    }
    out
}

/// Checks canonical range `0 <= c'_j < p` on all `382` lift coefficients `c_prime_wires` AND
/// enforces `(C'(X) mod 2) mod (X^128 + X^7 + X^2 + X + 1) == v_h` in-circuit.
///
/// Uses `12` `LiftCoeffCheck32` rows + `11` `F128TowerMul` Horner FMA rows at $X^{32}$.
pub(crate) fn check_lift_coefficients_and_parity_circuit(
    tb: &mut TraceBuilder<'_>,
    c_prime_wires: &[WireId; LIFT_COEFFICIENTS],
    v_h: WireId,
) {
    let zero_w = tb.pub_const(F128::ZERO);
    let mut lsb_chunks = [zero_w; LIFT_CHECK_CHUNKS];
    for chunk in 0..LIFT_CHECK_CHUNKS {
        let blk: [WireId; LiftCoeffCheck32Table::NUM_COEFFS] = std::array::from_fn(|r| {
            let idx = chunk * LiftCoeffCheck32Table::NUM_COEFFS + r;
            if idx < LIFT_COEFFICIENTS {
                c_prime_wires[idx]
            } else {
                zero_w
            }
        });
        lsb_chunks[chunk] = tb.emit_lift_coeff_check32(&blk);
    }

    // Horner evaluation in GF(2^128) at X^32:
    //   sum_{k=0..11} lsb32[k] * (X^32)^k mod (X^128 + X^7 + X^2 + X + 1)
    let x32 = tb.pub_const(F128::new(1u64 << 32, 0));
    let mut acc = lsb_chunks[LIFT_CHECK_CHUNKS - 1];
    for k in (0..LIFT_CHECK_CHUNKS - 1).rev() {
        acc = tb.emit_f128_fma(acc, x32, lsb_chunks[k]);
    }
    tb.assert_eq_wires(acc, v_h);
}

/// Evaluates `C'(xi) = sum_{j=0}^{381} c'_j * xi^j` in $\mathbb{F}_{p^2}$ via Horner's method.
pub(crate) fn eval_lift_poly_circuit(
    tb: &mut TraceBuilder<'_>,
    c_prime_wires: &[WireId; LIFT_COEFFICIENTS],
    xi: CircuitExt2,
) -> CircuitExt2 {
    let zero_w = tb.pub_const(F128::ZERO);
    let mut acc = CircuitExt2 {
        c0: c_prime_wires[LIFT_COEFFICIENTS - 1],
        c1: zero_w,
    };
    for j in (0..LIFT_COEFFICIENTS - 1).rev() {
        let prod = CircuitExt2::mul(tb, acc, xi);
        let c0 = tb.emit_add_sub(prod.c0, c_prime_wires[j], false);
        acc = CircuitExt2 { c0, c1: prod.c1 };
    }
    acc
}

/// Evaluates the 3-chunk binary-to-prime lift weight multilinear extension in $\mathbb{F}_{p^2}$:
///   `prod_{u in upper} (1 - u) * prod_{m=0..3} sum_{x_m} eq(r_prime_m, x_m) * mask_m(x_m) * lift(eq_F128(r_h_m, x_m); xi)`
/// where `second_chunk_mask` masks entries of Chunk 2 (e.g. `(idx & 63) < 53` for `S_H`),
/// skipping `F128LiftEval` entirely on zeroed entries!
pub(crate) fn eval_3chunk_lift_weight_masked_circuit(
    tb: &mut TraceBuilder<'_>,
    widths: [usize; 3],
    r_h_table: &[WireId],
    xi: CircuitExt2,
    r_prime: &[CircuitExt2],
    upper: &[CircuitExt2],
    second_chunk_mask: impl Fn(usize) -> bool,
) -> CircuitExt2 {
    let total_vars = widths[0] + widths[1] + widths[2];
    assert_eq!(r_h_table.len(), total_vars);
    assert_eq!(r_prime.len(), total_vars);

    // 1. Precompute xi^0, xi^1, ..., xi^127 in F_{p^2} and pack each into one F128(c0, c1) wire.
    let one_c = CircuitExt2::one(tb);
    let zero_w = tb.pub_const(F128::ZERO);
    let mut xi_pows_c = Vec::with_capacity(128);
    xi_pows_c.push(one_c);
    xi_pows_c.push(xi);
    for k in 2..128 {
        xi_pows_c.push(CircuitExt2::mul(tb, xi_pows_c[k - 1], xi));
    }
    let xi_pow_packed: [WireId; 128] =
        std::array::from_fn(|k| tb.emit_pair_pack(xi_pows_c[k].c0, xi_pows_c[k].c1));
    let precomp_idx = tb.register_f128_lift_precomp(&xi_pow_packed);

    // 2. Product of (1 - u) for any zero-extended upper variables.
    let mut total = one_c;
    for &u in upper {
        let one_minus_u = CircuitExt2::sub(tb, one_c, u);
        total = CircuitExt2::mul(tb, total, one_minus_u);
    }

    // 3. For each of the 3 chunks: eq_F128 -> F128LiftEval -> Fp64Ext2Fold tree.
    let mut offset = 0usize;
    for (chunk_idx, &w) in widths.iter().enumerate() {
        let r_h_chunk = &r_h_table[offset..offset + w];
        let r_p_chunk = &r_prime[offset..offset + w];
        offset += w;

        let eq_f128 = eq_table_f128_circuit(tb, r_h_chunk);
        let mut cur: Vec<WireId> = eq_f128
            .into_iter()
            .enumerate()
            .map(|(idx, e)| {
                if chunk_idx == 1 && !second_chunk_mask(idx) {
                    zero_w
                } else {
                    tb.emit_f128_lift_eval(e, &xi_pow_packed, precomp_idx)
                }
            })
            .collect();

        for &rp in r_p_chunk {
            let rp_packed = tb.emit_pair_pack(rp.c0, rp.c1);
            let half = cur.len() / 2;
            let mut next = Vec::with_capacity(half);
            for j in 0..half {
                next.push(tb.emit_ext2_fold(cur[2 * j], cur[2 * j + 1], rp_packed));
            }
            cur = next;
        }
        debug_assert_eq!(cur.len(), 1);
        let (c0, c1) = unpack_pair64(tb, cur[0]);
        let chunk_val = CircuitExt2 { c0, c1 };
        total = CircuitExt2::mul(tb, total, chunk_val);
    }
    total
}

/// Evaluates the 3-chunk binary-to-prime lift weight multilinear extension in $\mathbb{F}_{p^2}$
/// (unmasked convenience wrapper).
#[allow(dead_code)]
pub(crate) fn eval_3chunk_lift_weight_circuit(
    tb: &mut TraceBuilder<'_>,
    widths: [usize; 3],
    r_h_table: &[WireId],
    xi: CircuitExt2,
    r_prime: &[CircuitExt2],
    upper: &[CircuitExt2],
) -> CircuitExt2 {
    eval_3chunk_lift_weight_masked_circuit(tb, widths, r_h_table, xi, r_prime, upper, |_| true)
}

/// Complete in-circuit 3-chunk `F128 -> F_{p^2}` binary-to-prime polynomial lift verification.
#[allow(dead_code)]
pub(crate) fn verify_3chunk_lift_circuit(
    tb: &mut TraceBuilder<'_>,
    widths: [usize; 3],
    r_h_table: &[WireId],
    v_h: WireId,
    c_prime_wires: &[WireId; LIFT_COEFFICIENTS],
    xi: CircuitExt2,
    r_prime: &[CircuitExt2],
    upper: &[CircuitExt2],
) -> LiftCircuitOutput {
    check_lift_coefficients_and_parity_circuit(tb, c_prime_wires, v_h);
    let c_at_xi = eval_lift_poly_circuit(tb, c_prime_wires, xi);
    let weight_ext = eval_3chunk_lift_weight_circuit(tb, widths, r_h_table, xi, r_prime, upper);
    LiftCircuitOutput { c_at_xi, weight_ext }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedStageB, debug_check_wiring_values, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables};
    use crate::coupling::Fp64Ext2;
    use crate::tables::{FP64_MODULUS, WeightCrtTable, fp64_add, fp64_ext2_add, fp64_ext2_mul};

    /// Native reference implementation of the 3-chunk lift for a small synthetic bit cube `U`.
    fn native_3chunk_lift(
        widths: [usize; 3],
        bits: &[bool],
        r_h: &[F128],
        xi: Fp64Ext2,
        r_prime: &[Fp64Ext2],
        upper: &[Fp64Ext2],
    ) -> (F128, [u64; LIFT_COEFFICIENTS], Fp64Ext2, Fp64Ext2) {
        let m = widths[0] + widths[1] + widths[2];
        assert_eq!(bits.len(), 1usize << m);
        assert_eq!(r_h.len(), m);
        assert_eq!(r_prime.len(), m);

        let eq_f128 = |pt: &[F128]| -> Vec<F128> {
            let mut t = vec![F128::ZERO; 1usize << pt.len()];
            t[0] = F128::ONE;
            for (v, &c) in pt.iter().enumerate() {
                let (lo, hi) = t.split_at_mut(1 << v);
                for (l, h) in lo.iter_mut().zip(hi) {
                    *h = *l * c;
                    *l = *l + *h;
                }
            }
            t
        };

        let eq0 = eq_f128(&r_h[..widths[0]]);
        let eq1 = eq_f128(&r_h[widths[0]..widths[0] + widths[1]]);
        let eq2 = eq_f128(&r_h[widths[0] + widths[1]..]);

        // Compute binary claim v_h and exact integer polynomial C_H(X) of degree <= 381.
        let mut v_h = F128::ZERO;
        let mut c_poly = [0u64; LIFT_COEFFICIENTS];
        for (idx, &bit) in bits.iter().enumerate() {
            if !bit {
                continue;
            }
            let x0 = idx & ((1 << widths[0]) - 1);
            let rest = idx >> widths[0];
            let x1 = rest & ((1 << widths[1]) - 1);
            let x2 = rest >> widths[1];

            v_h = v_h + eq0[x0] * eq1[x1] * eq2[x2];

            // Multiply 3 binary 0/1 polynomials over Z[X]
            let to_u128 = |e: F128| (e.lo as u128) | ((e.hi as u128) << 64);
            let a = to_u128(eq0[x0]);
            let b = to_u128(eq1[x1]);
            let c = to_u128(eq2[x2]);
            let mut ab = [0u16; 255];
            for i in 0..128 {
                if (a >> i) & 1 != 0 {
                    for j in 0..128 {
                        if (b >> j) & 1 != 0 {
                            ab[i + j] += 1;
                        }
                    }
                }
            }
            for k in 0..255 {
                if ab[k] != 0 {
                    for l in 0..128 {
                        if (c >> l) & 1 != 0 {
                            c_poly[k + l] += ab[k] as u64;
                        }
                    }
                }
            }
        }

        // Evaluate C_H(xi)
        let mut c_at_xi = Fp64Ext2::ZERO;
        for &coeff in c_poly.iter().rev() {
            let p = fp64_ext2_mul(c_at_xi.as_pair(), xi.as_pair());
            c_at_xi = Fp64Ext2::new(fp64_add(p[0], coeff), p[1]);
        }

        // Evaluate 3-chunk weight extension at (r_prime, upper)
        let mut xi_pows = [[0u64; 2]; 128];
        xi_pows[0] = [1, 0];
        for k in 1..128 {
            xi_pows[k] = fp64_ext2_mul(xi_pows[k - 1], xi.as_pair());
        }
        let lift_elem = |e: F128| -> Fp64Ext2 {
            let u = (e.lo as u128) | ((e.hi as u128) << 64);
            let mut acc = [0u64; 2];
            for k in 0..128 {
                if (u >> k) & 1 != 0 {
                    acc = fp64_ext2_add(acc, xi_pows[k]);
                }
            }
            Fp64Ext2::new(acc[0], acc[1])
        };
        let ml_eval = |mut table: Vec<Fp64Ext2>, pt: &[Fp64Ext2]| -> Fp64Ext2 {
            for &r in pt {
                let half = table.len() / 2;
                for j in 0..half {
                    let lo = table[2 * j];
                    let hi = table[2 * j + 1];
                    table[j] = lo.add(r.mul(hi.sub(lo)));
                }
                table.truncate(half);
            }
            table[0]
        };
        let mut w_ext = Fp64Ext2::ONE;
        for &u in upper {
            w_ext = w_ext.mul(Fp64Ext2::ONE.sub(u));
        }
        let mut off = 0;
        for (eq_tbl, &w) in [&eq0, &eq1, &eq2].into_iter().zip(&widths) {
            let lifted: Vec<Fp64Ext2> = eq_tbl.iter().map(|&e| lift_elem(e)).collect();
            let cv = ml_eval(lifted, &r_prime[off..off + w]);
            w_ext = w_ext.mul(cv);
            off += w;
        }

        (v_h, c_poly, c_at_xi, w_ext)
    }

    #[test]
    fn test_3chunk_lift_circuit_flock_prove_verify_and_fault_injection() {
        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();
        let widths = [3, 3, 2]; // 8 vars = 256-bit cube (fast full Flock prove+verify!)
        let m = 8;
        let mut rng = 0x5151_cafe_babe_1234u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let bits: Vec<bool> = (0..(1 << m)).map(|_| (next() & 1) != 0).collect();
        let r_h: Vec<F128> = (0..m).map(|_| F128::new(next(), next())).collect();
        let xi = Fp64Ext2::new(next() % FP64_MODULUS, next() % FP64_MODULUS);
        let r_prime: Vec<Fp64Ext2> = (0..m)
            .map(|_| Fp64Ext2::new(next() % FP64_MODULUS, next() % FP64_MODULUS))
            .collect();
        let upper = vec![Fp64Ext2::new(next() % FP64_MODULUS, next() % FP64_MODULUS)];

        let (v_h, c_poly, exp_c_at_xi, exp_w_ext) =
            native_3chunk_lift(widths, &bits, &r_h, xi, &r_prime, &upper);

        let build_trace = |c_override: &[u64; LIFT_COEFFICIENTS], mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let r_h_w: Vec<WireId> = r_h.iter().map(|&v| tb.pub_input(v)).collect();
            let v_h_w = tb.pub_input(v_h);
            let c_w: [WireId; LIFT_COEFFICIENTS] =
                std::array::from_fn(|j| tb.new_wire(F128::new(c_override[j], 0)));
            let xi_c = CircuitExt2 {
                c0: tb.pub_input(F128::new(xi.c0, 0)),
                c1: tb.pub_input(F128::new(xi.c1, 0)),
            };
            let r_p_c: Vec<CircuitExt2> = r_prime
                .iter()
                .map(|&v| CircuitExt2 {
                    c0: tb.pub_input(F128::new(v.c0, 0)),
                    c1: tb.pub_input(F128::new(v.c1, 0)),
                })
                .collect();
            let up_c: Vec<CircuitExt2> = upper
                .iter()
                .map(|&v| CircuitExt2 {
                    c0: tb.pub_input(F128::new(v.c0, 0)),
                    c1: tb.pub_input(F128::new(v.c1, 0)),
                })
                .collect();

            let out = verify_3chunk_lift_circuit(&mut tb, widths, &r_h_w, v_h_w, &c_w, xi_c, &r_p_c, &up_c);

            // Assert outputs match expected public values!
            let exp_c_w = CircuitExt2 {
                c0: tb.pub_input(F128::new(exp_c_at_xi.c0, 0)),
                c1: tb.pub_input(F128::new(exp_c_at_xi.c1, 0)),
            };
            let exp_w_w = CircuitExt2 {
                c0: tb.pub_input(F128::new(exp_w_ext.c0, 0)),
                c1: tb.pub_input(F128::new(exp_w_ext.c1, 0)),
            };
            CircuitExt2::assert_eq(&mut tb, out.c_at_xi, exp_c_w);
            CircuitExt2::assert_eq(&mut tb, out.weight_ext, exp_w_w);
            tb.finish(1, Vec::new())
        };

        // 1. Honest proof: wiring check + full Flock CPU prove & verify MUST succeed!
        let honest_trace = build_trace(&c_poly, BuildMode::Honest);
        assert_eq!(honest_trace.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest_trace);
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle).expect("honest 3-chunk lift Flock proof must verify");

        // 2. Forged lift coeff c'_7 += 1 (breaks parity & eval): MUST be rejected by Flock!
        let mut forged_parity = c_poly;
        forged_parity[7] = (forged_parity[7] + 1) % FP64_MODULUS;
        let bad_trace_1 = build_trace(&forged_parity, BuildMode::Lenient);
        assert!(bad_trace_1.violations > 0);
        let bad_prep_1 = PreparedStageB::compile(&tables, bad_trace_1);
        let (bad_bundle_1, _) = prove_cpu(&tables, &bad_prep_1);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle_1).is_err(),
            "forged lift coeff c'_j (parity) was accepted!"
        );

        // 3. Non-canonical lift coeff c'_3 += p (same mod p, opposite parity, >= p): MUST be rejected!
        let mut forged_noncanon = c_poly;
        forged_noncanon[3] = FP64_MODULUS; // >= p!
        let bad_trace_2 = build_trace(&forged_noncanon, BuildMode::Lenient);
        assert!(bad_trace_2.violations > 0);
        let bad_prep_2 = PreparedStageB::compile(&tables, bad_trace_2);
        let (bad_bundle_2, _) = prove_cpu(&tables, &bad_prep_2);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle_2).is_err(),
            "non-canonical lift coeff c'_j >= p was accepted!"
        );
    }
}
