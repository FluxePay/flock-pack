//! Challenger Tier-1 (Hash+Gate streaming), Tier-2 (CRT attacks + Frobenius/exp_neg_x/6u+2),
//! and Tier-3 (`Gt::multi_pow`/`multi_pow_batch`, `L >= 0` PIs boundary & rejection) probes.


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Bn254, Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
pub use flock_bn254::{groth16, snarkpack};
use flock_bn254::{
    BASE_MODULUS, SCALAR_MODULUS,
    backend::{CompiledTrace, Geometry},
    extension::{Context, Element, Fp, Fp2, Fp6, Fp12},
    groth16::{BatchVerifierCircuit, Proof, VerificationKey, VerifierCircuit},
    group::Point,
    pairing::{Prepared, final_exponentiation, miller_loop},
    snarkpack::{
        native,
        target::Gt,
        transcript::ConstrainedTranscript,
        trust::{self, TrustedBundle},
    },
    tables::{ArithmeticTable, Kind},
    trace::{BigUint, CircuitBuilder, OpKind},
};
use flock_core::r1cs::BlockR1cs;
use num_bigint::BigUint as NumBigUint;

#[path = "support/snarkpack_oracle.rs"]
mod oracle;

fn biguint_from_limbs(v: &[u64]) -> NumBigUint {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    NumBigUint::from_bytes_le(&bytes)
}

fn limbs4(v: &NumBigUint) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (dst, d) in out.iter_mut().zip(v.iter_u64_digits().take(4)) {
        *dst = d;
    }
    out
}

fn eval_r1cs_row(indices: &[usize], z: &[bool]) -> bool {
    indices.iter().fold(false, |acc, &i| acc ^ z[i])
}

/// Deterministically recompute internal gate bits (`1025..r1cs.useful_bits`) of
/// `ArithmeticTable` while leaving inputs/quotient/result (`0..1024`) and constant
/// `one` (`1024`) untouched and keeping `Gate::Zero` cells at `false`.
fn rehint_arithmetic_r1cs(r1cs: &BlockR1cs, z: &mut [bool]) {
    z[1024] = true;
    for i in 1025..r1cs.useful_bits {
        let a_row = &r1cs.a_0.rows[i];
        if a_row.contains(&i) {
            if a_row.len() == 1 {
                continue; // Gate::Input
            }
            z[i] = false; // Gate::Zero
        } else {
            z[i] = eval_r1cs_row(a_row, z) & eval_r1cs_row(&r1cs.b_0.rows[i], z);
        }
    }
}

fn set_arith_slot(z: &mut [bool], slot: usize, val: &NumBigUint) {
    for bit in 0..256 {
        z[slot * 256 + bit] = val.bit(bit as u64);
    }
}

#[test]
fn t12_hash_and_gate_mixed_streaming_odd_row_counts() {
    let r16 = include_bytes!("../testdata/snarkpack/aggregate-srs-r16.bin");
    let pin: [u8; 32] = oracle::hash(b"srs", &[r16.to_vec()], 32)
        .try_into()
        .unwrap();
    let srs = trust::decode_srs(r16, 16, pin).unwrap();
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let vk = VerificationKey {
        alpha: g1,
        beta: g2,
        gamma: g2,
        delta: g2,
        k: vec![g1], // L = 0
    };
    let trust = TrustedBundle::new(&vk, &srs, 16, 2, pin).unwrap();

    // Test Gate template row counts {1, 63, 64, 65, 129} mixed with OpKind::Blake3 in the same
    // streaming CompiledTraceAbStream queue (`capacity >= 256`, `m_bool >= 13`, `use_streaming = true`).
    for &(gate_rows, extra_challenges) in &[
        (1usize, 0usize),
        (63usize, 11usize),
        (64usize, 12usize),
        (65usize, 13usize),
        (129usize, 33usize),
    ] {
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);

        // Emit >= 260 Fp2Mul ops so capacity >= 512 (nu >= 9, m_bool >= 13, streaming enabled),
        // while keeping `gate_rows` <= 129 so the Fp2Frobenius template has `pack == 1` and
        // `slot.n_t == gate_rows` exactly!
        let x_in = Fp2::input(&ctx);
        let mut x = x_in.clone();
        let step = Fp2::input(&ctx);
        for _ in 0..260 {
            x = x.mul(&ctx, &step);
        }
        let frob_in = Fp6::input(&ctx);
        let mut frob = frob_in.clone();
        for _ in 0..gate_rows {
            // Each Fp6::frobenius(1) emits 1 Fp2Frobenius(Fp6C1_1) and 1 Fp2Frobenius(Fp6C2_1).
            frob = frob.frobenius(&ctx, 1);
        }
        let expected_x = Fp2::input(&ctx);
        let expected_frob = Fp6::input(&ctx);
        x.assert_equal(&ctx, &expected_x);
        frob.assert_equal(&ctx, &expected_frob);

        // Mix in Blake3 compressions via ConstrainedTranscript.
        let mut t = ConstrainedTranscript::new(&b, &trust);
        let mut challenges = Vec::with_capacity(extra_challenges);
        for k in 0..extra_challenges {
            let s = BigUint::new_inout(&b, 4);
            t.append_scalar(b"k", &s);
            let ch = t.challenge_scalar(b"c");
            challenges.push((s, ch));
        }
        drop(t);

        let trace = b.build();
        let hash_count = trace
            .ops
            .iter()
            .filter(|o| o.kind == OpKind::Blake3)
            .count();
        let frob_count = trace
            .ops
            .iter()
            .filter(|o| matches!(o.kind, OpKind::Fp2Frobenius(_)))
            .count();
        assert!(hash_count > 0);
        assert_eq!(frob_count, 2 * gate_rows);

        let geom = Geometry::for_trace(&trace);
        assert!(geom.capacity >= 256, "must trigger streaming path");

        let x_val = Fq2::new(Fq::from(3u64), Fq::from(5u64));
        let step_val = Fq2::new(Fq::from(7u64), Fq::from(11u64));
        let mut exp_x_val = x_val;
        for _ in 0..260 {
            exp_x_val *= step_val;
        }
        let frob_val = Fq6::new(
            Fq2::new(Fq::from(2u64), Fq::from(3u64)),
            Fq2::new(Fq::from(5u64), Fq::from(7u64)),
            Fq2::new(Fq::from(11u64), Fq::from(13u64)),
        );
        let mut exp_frob_val = frob_val;
        for _ in 0..gate_rows {
            exp_frob_val = exp_frob_val.frobenius_map(1);
        }

        let compiled = CompiledTrace::new(trace);
        let w = compiled.populate_witness(|w| {
            x_in.populate(w, x_val);
            step.populate(w, step_val);
            frob_in.populate(w, frob_val);
            expected_x.populate(w, exp_x_val);
            expected_frob.populate(w, exp_frob_val);
            for (k, (s, _)) in challenges.iter().enumerate() {
                s.populate_limbs(w, &[(k as u64) + 17, 0, 0, 0]);
            }
        });
        assert!(
            compiled.check(&w),
            "check failed for gate_rows={gate_rows} hash_count={hash_count}"
        );
        let pub_words: Vec<u64> = {
            // Re-extract public words from the witness via trace.public ordering:
            // x_in (8) + step (8) + frob_in (24) + expected_x (8) + expected_frob (24) + challenges (4 * extra)
            let mut v = Vec::new();
            for wire_slice in [
                x_in.wires(),
                step.wires(),
                frob_in.wires(),
                expected_x.wires(),
                expected_frob.wires(),
            ] {
                for wire in wire_slice {
                    v.push(w[wire]);
                }
            }
            for (s, _) in &challenges {
                for &wire in &s.limbs {
                    v.push(w[wire]);
                }
            }
            v
        };
        let proof = compiled.prove(&w);
        assert!(
            compiled.verify(&proof, &pub_words),
            "verify failed for gate_rows={gate_rows} hash_count={hash_count}"
        );
        let mut bad_pub = pub_words.clone();
        bad_pub[0] ^= 1;
        assert!(
            !compiled.verify(&proof, &bad_pub),
            "tampered public accepted for gate_rows={gate_rows}"
        );
    }
}

#[test]
fn t12_blake3_stream_ab_tiles_indexed_odd_counts_match_materialized() {
    use flock_prover::r1cs_hashes::blake3::{
        Compression, generate_witness_with_ab_packed, stream_ab_tiles_indexed,
    };

    let n_blocks_log = 8usize; // 256 slots
    let k_words = 128usize; // 16384 bits / 128 = 128 F128 words per block
    for n_declared in [1usize, 63, 64, 65, 129] {
        let blocks: Vec<Compression> = (0..n_declared)
            .map(|i| {
                let mut cv = [0u32; 8];
                let mut msg = [0u32; 16];
                for (j, x) in cv.iter_mut().enumerate() {
                    *x = (i as u32).wrapping_mul(31).wrapping_add(j as u32 + 1);
                }
                for (j, x) in msg.iter_mut().enumerate() {
                    *x = (i as u32).wrapping_mul(17).wrapping_add(j as u32 * 3);
                }
                (cv, msg, i as u64, 64, 1)
            })
            .collect();

        let (_, a_ref, b_ref) = generate_witness_with_ab_packed(&blocks, n_blocks_log);
        let mut a_stream = vec![flock_core::field::F128::ZERO; a_ref.len()];
        let mut b_stream = vec![flock_core::field::F128::ZERO; b_ref.len()];

        let a_addr = a_stream.as_mut_ptr() as usize;
        let b_addr = b_stream.as_mut_ptr() as usize;
        stream_ab_tiles_indexed(
            n_declared,
            n_blocks_log,
            0,
            |idx| blocks[idx],
            || (),
            |_s, word_start, live_rows, _tile_words, a_bytes, b_bytes| {
                // SAFETY: distinct `(word, row)` tiles write disjoint `F128` elements.
                unsafe {
                    let a_dst = (a_addr as *mut flock_core::field::F128).add(word_start);
                    let b_dst = (b_addr as *mut flock_core::field::F128).add(word_start);
                    std::ptr::copy_nonoverlapping(
                        a_bytes.as_ptr().cast::<flock_core::field::F128>(),
                        a_dst,
                        live_rows,
                    );
                    std::ptr::copy_nonoverlapping(
                        b_bytes.as_ptr().cast::<flock_core::field::F128>(),
                        b_dst,
                        live_rows,
                    );
                }
            },
            |(), ()| (),
        );

        for row in 0..n_declared {
            for word in 0..k_words {
                let stream_idx = (word << n_blocks_log) + row;
                let ref_idx = row * k_words + word;
                assert_eq!(
                    a_stream[stream_idx], a_ref[ref_idx],
                    "blake3 a mismatch n_declared={n_declared} row={row} word={word}"
                );
                assert_eq!(
                    b_stream[stream_idx], b_ref[ref_idx],
                    "blake3 b mismatch n_declared={n_declared} row={row} word={word}"
                );
            }
        }
    }
}

#[test]
fn t21_adversarial_crt_witness_attacks_and_compiled_checks() {
    let fermat_d = [16usize, 24, 28, 30, 32, 33];
    let mersenne_d = [7usize, 11, 13, 17, 19, 23, 25, 27, 29, 31, 37, 41];
    let mut moduli: Vec<NumBigUint> = Vec::new();
    for d in fermat_d {
        moduli.push((NumBigUint::from(1u32) << d) + 1u32);
    }
    for d in mersenne_d {
        moduli.push((NumBigUint::from(1u32) << d) - 1u32);
    }
    let m0 = NumBigUint::from(1u32) << 80usize;
    let one = NumBigUint::from(1u32);
    let two254 = &one << 254usize;

    for modulus in [BASE_MODULUS, SCALAR_MODULUS] {
        let table = ArithmeticTable::new(Kind::Mul, modulus);
        let r1cs = table.r1cs();
        let p = biguint_from_limbs(&modulus);
        let p_sq = &p * &p;

        // 1. Verify our R1CS rehinting matches `table.witness()` identically on honest inputs.
        let a = &p - 7u32;
        let b = &p - 13u32;
        let z_honest = table.witness(&a, &b);
        assert!(table.satisfies(&z_honest));
        let mut z_rehinted = z_honest.clone();
        rehint_arithmetic_r1cs(r1cs, &mut z_rehinted);
        assert_eq!(z_honest, z_rehinted);

        let prod = &a * &b;
        let q = &prod / &p;
        let r = &prod % &p;

        // 2. +/-1 perturbations on q and r.
        for delta in [1u32, 2] {
            for bad_r in [&r + delta, (&r + &p - delta) % &p] {
                if bad_r < p {
                    let mut z = z_honest.clone();
                    set_arith_slot(&mut z, 3, &bad_r);
                    rehint_arithmetic_r1cs(r1cs, &mut z);
                    assert!(!table.satisfies(&z), "r+/-{delta} must fail");
                }
            }
            let mut z = z_honest.clone();
            set_arith_slot(&mut z, 2, &(&q + delta));
            rehint_arithmetic_r1cs(r1cs, &mut z);
            assert!(!table.satisfies(&z), "q+{delta} must fail");
        }

        // 3. +/-m_l multiples on r or coordinated (q, r) shifts.
        for (idx, ml) in moduli.iter().enumerate() {
            let mut z = z_honest.clone();
            if &r + ml < p {
                set_arith_slot(&mut z, 3, &(&r + ml));
                rehint_arithmetic_r1cs(r1cs, &mut z);
                assert!(!table.satisfies(&z), "r + m_{idx} must fail");
            } else if r >= *ml {
                set_arith_slot(&mut z, 3, &(&r - ml));
                rehint_arithmetic_r1cs(r1cs, &mut z);
                assert!(!table.satisfies(&z), "r - m_{idx} must fail");
            }
        }

        // 4. Noncanonical p, 2p, 2^254 on a, b, q, r.
        for bad_val in [p.clone(), &p * 2u32, two254.clone()] {
            for slot in 0..4 {
                if bad_val.bits() <= 256 {
                    let mut z = z_honest.clone();
                    set_arith_slot(&mut z, slot, &bad_val);
                    rehint_arithmetic_r1cs(r1cs, &mut z);
                    assert!(
                        !table.satisfies(&z),
                        "noncanonical slot={slot} val={bad_val} must fail"
                    );
                }
            }
        }

        // 5. Cross-channel CRT attacks:
        // (a) 0 mod all 18 CRT channels m_l, nonzero mod 2^80.
        let prod_all_18: NumBigUint = moduli.iter().product();
        assert!(prod_all_18 < p_sq);
        {
            let mut z = table.witness(&NumBigUint::ZERO, &NumBigUint::ZERO);
            let q_atk = &prod_all_18 / &p;
            let r_atk = &prod_all_18 % &p;
            assert!(q_atk < p && r_atk < p);
            set_arith_slot(&mut z, 2, &q_atk);
            set_arith_slot(&mut z, 3, &r_atk);
            rehint_arithmetic_r1cs(r1cs, &mut z);
            assert!(
                !table.satisfies(&z),
                "0 mod all 18 m_l but nonzero mod 2^80 must fail"
            );
        }

        // (b) 0 mod 2^80 and 0 mod 17/18 (or 16/18 for tiny d) channels, nonzero mod channel `j`.
        for (j, mj) in moduli.iter().enumerate() {
            // Exclude `j` (and `m_7` = index 6 when needed so E < p^2).
            let mut e = m0.clone();
            for (l, ml) in moduli.iter().enumerate() {
                if l != j {
                    e *= ml;
                }
            }
            if e >= p_sq {
                // Drop smallest Mersenne (d=7 at index 6, or d=11 at index 7 if j==6) to fit < p^2.
                let drop_idx = if j == 6 { 7 } else { 6 };
                e = &e / &moduli[drop_idx];
            }
            assert!(e < p_sq, "E >= p^2 for j={j}");
            assert!(&e % mj != NumBigUint::ZERO);
            assert!(&e % &m0 == NumBigUint::ZERO);

            let q_atk = &e / &p;
            let r_atk = &e % &p;
            assert!(q_atk < p && r_atk < p);
            let mut z = table.witness(&NumBigUint::ZERO, &NumBigUint::ZERO);
            set_arith_slot(&mut z, 2, &q_atk);
            set_arith_slot(&mut z, 3, &r_atk);
            rehint_arithmetic_r1cs(r1cs, &mut z);
            assert!(
                !table.satisfies(&z),
                "cross-channel CRT attack missing channel j={j} (m={mj}) must fail"
            );
        }
    }

    // 6. CompiledTrace::check noncanonical & forged output rejection for Fp2Mul, FpMulConst, Fp2Frobenius.
    let b = CircuitBuilder::new();
    let ctx = Context::new(&b);
    let raw_fp = Fp(BigUint::new_witness(&b, 4));
    let raw_fp2 = Fp2 {
        c0: raw_fp.clone(),
        c1: Fp(BigUint::new_witness(&b, 4)),
    };
    let one_fp2 = Fp2::input(&ctx);
    let mul_out = raw_fp2.mul(&ctx, &one_fp2);
    let frob_even = Fp6 {
        c0: one_fp2.clone(),
        c1: raw_fp2.clone(),
        c2: one_fp2.clone(),
    }
    .frobenius(&ctx, 2);
    let frob_odd = Fp6 {
        c0: one_fp2.clone(),
        c1: raw_fp2.clone(),
        c2: one_fp2.clone(),
    }
    .frobenius(&ctx, 1);
    let trace = b.build();
    let compiled = CompiledTrace::new(trace);
    let w_ok = compiled.populate_witness(|w| {
        raw_fp2.populate(w, Fq2::new(Fq::from(5u64), Fq::from(9u64)));
        one_fp2.populate(w, Fq2::ONE);
    });
    assert!(compiled.check(&w_ok));

    // Noncanonical p and 2^254 in raw_fp2.c0 must fail CompiledTrace::check.
    for bad_limbs in [BASE_MODULUS, limbs4(&two254)] {
        let mut w_bad = w_ok.clone();
        raw_fp2.c0.0.populate_limbs(&mut w_bad, &bad_limbs);
        assert!(
            !compiled.check(&w_bad),
            "noncanonical input {bad_limbs:?} must fail CompiledTrace::check"
        );
    }
    // Forged output limbs must fail CompiledTrace::check.
    for wire in [
        mul_out.wires()[0],
        frob_even.c1.wires()[0],
        frob_odd.c1.wires()[0],
    ] {
        let mut w_bad = w_ok.clone();
        w_bad[wire] ^= 1;
        assert!(!compiled.check(&w_bad), "forged output wire {wire} must fail");
    }
}

#[test]
fn t22_gt_checked_exp_neg_x_and_frobenius_p0_to_13_against_ark() {
    let mut seed = 0x2202_cafe_babe_1234u64;
    let mut next_fq = || {
        let bytes: Vec<u8> = (0..4)
            .flat_map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed.to_le_bytes()
            })
            .collect();
        Fq::from_le_bytes_mod_order(&bytes)
    };
    let next_fq6_with = |f: &mut dyn FnMut() -> Fq| {
        let mut n2 = || Fq2::new(f(), f());
        Fq6::new(n2(), n2(), n2())
    };
    let next_fq12_with = |f: &mut dyn FnMut() -> Fq| {
        let mut n2 = || Fq2::new(f(), f());
        Fq12::new(Fq6::new(n2(), n2(), n2()), Fq6::new(n2(), n2(), n2()))
    };

    // 1. Fp6::frobenius and Fp12::frobenius for p = 0..=13 on edge (0, 1, -1) and random inputs.
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let x6 = Fp6::input(&c);
        let x12 = Fp12::input(&c);
        let maps6: Vec<Fp6> = (0..=13).map(|p| x6.frobenius(&c, p)).collect();
        let maps12: Vec<Fp12> = (0..=13).map(|p| x12.frobenius(&c, p)).collect();
        let trace = b.build();

        let cases6 = [
            Fq6::ZERO,
            Fq6::ONE,
            -Fq6::ONE,
            next_fq6_with(&mut next_fq),
            next_fq6_with(&mut next_fq),
        ];
        let cases12 = [
            Fq12::ZERO,
            Fq12::ONE,
            -Fq12::ONE,
            next_fq12_with(&mut next_fq),
            next_fq12_with(&mut next_fq),
        ];

        for (&v6, &v12) in cases6.iter().zip(&cases12) {
            let mut w = trace.new_witness_filler();
            x6.populate(&mut w, v6);
            x12.populate(&mut w, v12);
            trace.populate_wire_witness(&mut w);
            assert!(trace.satisfies(&w));
            for p in 0..=13 {
                assert_eq!(maps6[p].read(&w), v6.frobenius_map(p), "Fp6 frob p={p}");
                assert_eq!(maps12[p].read(&w), v12.frobenius_map(p), "Fp12 frob p={p}");
            }
            // Forged output rejected (c1.c0.c0 is a non-trivial Fp2Frobenius output wire).
            let mut bad = w.clone();
            bad[maps12[1].c1.c0.wires()[0]] ^= 1;
            assert!(!trace.satisfies(&bad));
        }
    }

    // 2. Gt::checked (6u+2 wNAF4) on edge & random GT elements and rejections.
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let raw = Fp12::witness(&c);
        let _gt = Gt::checked(&c, &raw);
        let trace = b.build();

        let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let rand_gt = prime.pow(Fr::from(0x1234_5678_9abcu64).into_bigint());
        for (val, accept) in [
            (Fq12::ONE, true),
            (prime, true),
            (prime.inverse().unwrap(), true),
            (rand_gt, true),
            (Fq12::ZERO, false),
            (-Fq12::ONE, false),
            (next_fq12_with(&mut next_fq), false),
        ] {
            let mut w = trace.new_witness_filler();
            raw.populate(&mut w, val);
            trace.populate_wire_witness(&mut w);
            assert_eq!(trace.satisfies(&w), accept, "Gt::checked accept={accept}");
        }
    }

    // 3. final_exponentiation (uses exp_neg_x wNAF4 on u) against ark_bn254::Bn254::pairing.
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let p = Point::<Fp>::input(&c);
        let q = Point::<Fp2>::input(&c);
        let prep = Prepared::variable(&c, &q);
        let m = miller_loop(&c, &[(&p, &prep)]);
        let out = final_exponentiation(&c, &m);
        let trace = b.build();

        let g1 = G1Affine::generator();
        let g2 = G2Affine::generator();
        for (gp, gq) in [
            (g1, g2),
            ((-g1.into_group()).into_affine(), g2),
            ((g1 * Fr::from(42u64)).into_affine(), (g2 * Fr::from(99u64)).into_affine()),
            (G1Affine::identity(), g2),
            (g1, G2Affine::identity()),
        ] {
            let mut w = trace.new_witness_filler();
            p.populate(&mut w, gp.x, gp.y);
            q.populate(&mut w, gq.x, gq.y);
            trace.populate_wire_witness(&mut w);
            assert!(trace.satisfies(&w));
            assert_eq!(out.read(&w), Bn254::pairing(gp, gq).0);
        }
    }
}

#[test]
fn t31_multi_pow_and_batch_edge_counts_and_boundary_scalars() {
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let bases_pool = [
        Fq12::ONE,
        prime,
        prime.inverse().unwrap(),
        prime.pow([7u64]),
        prime.pow([19u64]),
        prime.pow([101u64]),
    ];
    let d = Fr::from(flock_bn254::trace::SCALAR_SPLIT_D);
    let r_minus_1 = -Fr::ONE;
    let boundary_scalars = [
        Fr::ZERO,
        Fr::ONE,
        r_minus_1,
        d - Fr::ONE,
        d,
        d + Fr::ONE,
        Fr::from(2u64).pow([253]),
        Fr::from(0xdead_beef_cafe_1234u64),
    ];

    for count in [0usize, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 32, 33] {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let scalars: Vec<BigUint> = (0..count).map(|_| BigUint::new_inout(&b, 4)).collect();
        let raw0: Vec<Fp12> = (0..count).map(|_| Fp12::witness(&c)).collect();
        let raw1: Vec<Fp12> = (0..count).map(|_| Fp12::witness(&c)).collect();
        let gt0: Vec<Gt> = raw0.iter().map(|r| Gt::checked(&c, r)).collect();
        let gt1: Vec<Gt> = raw1.iter().map(|r| Gt::checked(&c, r)).collect();

        let terms0: Vec<(&Gt, &BigUint)> = gt0.iter().zip(&scalars).collect();
        let single_out = Gt::multi_pow(&c, &terms0);

        let s_refs: Vec<&BigUint> = scalars.iter().collect();
        let g0_refs: Vec<&Gt> = gt0.iter().collect();
        let g1_refs: Vec<&Gt> = gt1.iter().collect();
        let batch_outs = Gt::multi_pow_batch(&c, &s_refs, &[&g0_refs, &g1_refs]);
        assert_eq!(batch_outs.len(), 2);

        let exp0 = Fp12::witness(&c);
        single_out.value().assert_equal(&c, &exp0);
        batch_outs[0].value().assert_equal(&c, &exp0);
        let trace = b.build();

        // Check 3 scalar regimes: all-zero, all-(r-1), mixed; and identity bases vs mixed bases.
        for regime in 0..4usize {
            let mut w = trace.new_witness_filler();
            let mut oracle0 = Fq12::ONE;
            let mut oracle1 = Fq12::ONE;
            for i in 0..count {
                let (b0v, b1v) = if regime == 3 {
                    (Fq12::ONE, Fq12::ONE)
                } else {
                    (
                        bases_pool[(i + count + regime) % bases_pool.len()],
                        bases_pool[(i * 2 + 1 + regime) % bases_pool.len()],
                    )
                };
                let sv = match regime {
                    0 => Fr::ZERO,
                    1 => r_minus_1,
                    _ => boundary_scalars[(i * 3 + count + regime) % boundary_scalars.len()],
                };
                raw0[i].populate(&mut w, b0v);
                raw1[i].populate(&mut w, b1v);
                scalars[i].populate_limbs(&mut w, &sv.into_bigint().0);
                oracle0 *= b0v.pow(sv.into_bigint());
                oracle1 *= b1v.pow(sv.into_bigint());
            }
            exp0.populate(&mut w, oracle0);
            trace.populate_wire_witness(&mut w);
            assert_eq!(
                single_out.value().read(&w),
                oracle0,
                "multi_pow count={count} regime={regime}"
            );
            assert_eq!(
                batch_outs[0].value().read(&w),
                oracle0,
                "batch[0] count={count} regime={regime}"
            );
            assert_eq!(
                batch_outs[1].value().read(&w),
                oracle1,
                "batch[1] count={count} regime={regime}"
            );

            if matches!(count, 0 | 1 | 3 | 5 | 7) && regime == 2 {
                assert!(trace.satisfies(&w), "satisfies count={count}");
                let mut bad = w.clone();
                exp0.populate(&mut bad, oracle0 * prime);
                trace.populate_wire_witness(&mut bad);
                assert!(!trace.satisfies(&bad), "wrong output count={count}");
            }
        }
    }
}

#[test]
fn t32_vk_empty_and_mismatched_l_rejection() {
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let r16 = include_bytes!("../testdata/snarkpack/aggregate-srs-r16.bin");
    let pin: [u8; 32] = oracle::hash(b"srs", &[r16.to_vec()], 32)
        .try_into()
        .unwrap();
    let srs = trust::decode_srs(r16, 16, pin).unwrap();

    // Empty VK.k must panic in VerifierCircuit / BatchVerifierCircuit and Err in TrustedBundle / native::vk.
    let empty_vk = VerificationKey {
        alpha: g1,
        beta: g2,
        gamma: g2,
        delta: g2,
        k: vec![],
    };
    assert!(std::panic::catch_unwind(|| {
        VerifierCircuit::synthesize(&CircuitBuilder::new(), &empty_vk);
    })
    .is_err());
    assert!(std::panic::catch_unwind(|| {
        BatchVerifierCircuit::synthesize(&CircuitBuilder::new(), &empty_vk, 2);
    })
    .is_err());
    assert!(TrustedBundle::new(&empty_vk, &srs, 16, 2, pin).is_err());

    // Build synthetic bundles for L = 0, 1, 3, 5 and verify mismatched L rejections.
    let alpha_s = Fr::from(7u64);
    let beta_s = Fr::from(11u64);
    let gamma_s = Fr::from(13u64);
    let delta_s = Fr::from(17u64);
    let delta_inv = delta_s.inverse().unwrap();
    let make_bundle_and_inputs = |l: usize, n: usize| {
        let ic_s: Vec<Fr> = (0..=l).map(|j| Fr::from((19 + 5 * j) as u64)).collect();
        let vk = VerificationKey {
            alpha: (g1 * alpha_s).into_affine(),
            beta: (g2 * beta_s).into_affine(),
            gamma: (g2 * gamma_s).into_affine(),
            delta: (g2 * delta_s).into_affine(),
            k: ic_s.iter().map(|&s| (g1 * s).into_affine()).collect(),
        };
        let mut proofs = Vec::with_capacity(n);
        let mut publics = Vec::with_capacity(4 * n * l);
        for i in 0..n {
            let a_s = Fr::from((23 + 7 * i) as u64);
            let b_s = Fr::from((29 + 11 * i) as u64);
            let mut l_s = ic_s[0];
            for j in 0..l {
                let u = Fr::from(((i + 1) * (j + 3) + 100) as u64);
                publics.extend(u.into_bigint().0);
                l_s += ic_s[j + 1] * u;
            }
            let c_s = (a_s * b_s - alpha_s * beta_s - l_s * gamma_s) * delta_inv;
            proofs.push(Proof {
                a: (g1 * a_s).into_affine(),
                b: (g2 * b_s).into_affine(),
                c: (g1 * c_s).into_affine(),
            });
        }
        let bundle = TrustedBundle::new(&vk, &srs, 16, n, pin).unwrap();
        let agg = native::aggregate(&bundle, &publics, &proofs).unwrap();
        native::verify(&bundle, &publics, &agg).unwrap();
        (bundle, publics, agg)
    };

    let (b0, p0, a0) = make_bundle_and_inputs(0, 2);
    let (b1, p1, a1) = make_bundle_and_inputs(1, 2);
    let (b3, _p3, a3) = make_bundle_and_inputs(3, 2);
    let (b5, p5, _a5) = make_bundle_and_inputs(5, 2);

    // Cross-L bundle/statement/aggregate rejections.
    assert!(b0.statement(&p1).is_err());
    assert!(b1.statement(&p0).is_err());
    assert!(b3.statement(&p1).is_err());
    assert!(b3.statement(&p5).is_err());
    assert!(native::verify(&b0, &p1, &a0).is_err());
    assert!(native::verify(&b1, &p0, &a1).is_err());
    assert!(native::verify(&b1, &p1, &a0).is_err());
    assert!(native::verify(&b3, &p5, &a3).is_err());
    assert!(native::verify(&b5, &p5, &a3).is_err());
}
