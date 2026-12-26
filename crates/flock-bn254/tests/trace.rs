
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_bn254::{
    BASE_MODULUS, SCALAR_MODULUS,
    tables::{ArithmeticTable, Kind},
};
use num_bigint::BigUint;

#[test]
fn multiplication_fits_half_size_commitment_block() {
    for p in [BASE_MODULUS, SCALAR_MODULUS] {
        let table = ArithmeticTable::new(Kind::Mul, p);
        assert!(
            table.useful_bits() + 1024 <= 1 << 17,
            "word-aligned multiplication needs {} bits; must fit 2^17",
            table.useful_bits() + 1024
        );
    }
}

#[test]
fn multiplication_crosses_dense_commitment_boundary() {
    let table = ArithmeticTable::new(Kind::Mul, BASE_MODULUS);
    assert!(
        table.useful_bits() + 1024 <= 107648,
        "aligned multiplication uses {} bits; dense m32 budget is 107648",
        table.useful_bits() + 1024
    );
}

#[test]
fn constant_zero_inverse_stays_unsatisfiable() {
    use flock_bn254::trace::{BigUint, CircuitBuilder, PrimeField};
    let b = CircuitBuilder::new();
    let zero = BigUint {
        limbs: vec![b.add_constant_64(0); 4],
    };
    let f = PrimeField::new(&b, BASE_MODULUS);
    let first = f.inverse(&b, &zero);
    assert_eq!(first.limbs, f.inverse(&b, &zero).limbs);
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
}

#[test]
fn wide_limb_carries_match_integer_oracle() {
    let mut seed = 0x91e10da5c79e7b1du64;
    for p in [BASE_MODULUS, SCALAR_MODULUS] {
        let modulus =
            BigUint::from_bytes_le(&p.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>());
        let table = ArithmeticTable::new(Kind::Mul, p);
        for _ in 0..24 {
            let mut next = || {
                let words = (0..4)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed
                    })
                    .collect::<Vec<_>>();
                BigUint::from_bytes_le(
                    &words
                        .into_iter()
                        .flat_map(u64::to_le_bytes)
                        .collect::<Vec<_>>(),
                ) % &modulus
            };
            let a = next();
            let b = next();
            let row = table.witness(&a, &b);
            assert!(table.satisfies(&row));
            assert_eq!(table.result(&row), a * b % &modulus);
        }
    }
}

#[test]
fn bounded_arithmetic_checks_integer_identity_and_coordinated_aliases() {
    for p in [BASE_MODULUS, SCALAR_MODULUS] {
        let modulus =
            BigUint::from_bytes_le(&p.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>());
        for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
            let table = ArithmeticTable::new(kind, p);
            for (a, b) in [
                (7u32.into(), 9u32.into()),
                (&modulus - 1u32, &modulus - 1u32),
                (0u32.into(), 0u32.into()),
            ] {
                let mut row = table.witness(&a, &b);
                assert!(table.satisfies(&row));
                let expected = match kind {
                    Kind::Mul => &a * &b % &modulus,
                    Kind::Add => (&a + &b) % &modulus,
                    Kind::Sub => (&a + &modulus - &b) % &modulus,
                };
                assert_eq!(table.result(&row), expected);
                for i in (512..row.len()).step_by((row.len() / 100).max(1)) {
                    row[i] ^= true;
                    assert!(!table.satisfies(&row), "unbound bit {i}");
                    row[i] ^= true;
                }
            }
            // Recompute every advice bit for a noncanonical input: local consistency cannot bypass range checks.
            assert!(!table.satisfies(&table.witness(&modulus, &0u32.into())));
            assert!(!table.satisfies(&table.witness(&(&modulus + 1u32), &1u32.into())));
            println!(
                "{kind:?}: useful={} padded={}",
                table.useful_bits(),
                table.r1cs().k()
            );
            if kind == Kind::Mul {
                assert!(
                    table.useful_bits() <= 262144,
                    "bounded multiplication must fit 2^18 bits"
                );
            }
        }
    }
}

#[test]
fn exact_derived_operations_share_outputs() {
    use flock_bn254::trace::{BigUint, CircuitBuilder, OpKind, PrimeField};
    let b = CircuitBuilder::new();
    let f = PrimeField::new(&b, BASE_MODULUS);
    let a = BigUint::new_witness(&b, 4);
    let c = BigUint::new_witness(&b, 4);
    let first = f.mul(&b, &a, &c);
    let second = f.mul(&b, &a, &c);
    let trace = b.build();
    let count = trace
        .ops
        .iter()
        .filter(|op| matches!(op.kind, OpKind::Field(_, Kind::Mul)))
        .count();
    assert_eq!(count, 1, "same deterministic operation emitted twice");
    assert_eq!(first.limbs, second.limbs);
}

#[test]
fn sharing_field_oracles_modulus_order_limbs_and_aliases() {
    use flock_bn254::trace::{BigUint as Wires, CircuitBuilder, PrimeField};
    let b = CircuitBuilder::new();
    let a = Wires::new_inout(&b, 4);
    let c = Wires::new_witness(&b, 4);
    let equal = Wires::new_witness(&b, 4);
    let mut cases = Vec::new();
    for modulus in [BASE_MODULUS, SCALAR_MODULUS] {
        let f = PrimeField::new(&b, modulus);
        for kind in [Kind::Add, Kind::Mul, Kind::Sub] {
            let apply = |a: &Wires, c: &Wires| match kind {
                Kind::Add => f.add(&b, a, c),
                Kind::Mul => f.mul(&b, a, c),
                Kind::Sub => f.sub(&b, a, c),
            };
            let out = apply(&a, &c);
            assert_eq!(out.limbs, apply(&a, &c).limbs);
            let reverse = apply(&c, &a);
            if kind != Kind::Sub {
                assert_eq!(out.limbs, reverse.limbs);
            }
            assert_ne!(out.limbs, apply(&equal, &c).limbs);
            let permuted = Wires {
                limbs: a.limbs.iter().rev().copied().collect(),
            };
            assert_ne!(out.limbs, apply(&permuted, &c).limbs);
            cases.push((modulus, kind, out, reverse));
        }
    }
    let f = PrimeField::new(&b, BASE_MODULUS);
    let inverse = f.inverse(&b, &a);
    assert_eq!(inverse.limbs, f.inverse(&b, &a).limbs);
    let trace = b.build();
    assert_eq!(trace.public, a.limbs);
    let r = BigUint::from_bytes_le(
        &SCALAR_MODULUS
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    let av = &r - 1u32;
    let cv = &r - 2u32;
    let as_words = |v: &BigUint| {
        let mut w = v.to_u64_digits();
        w.resize(4, 0);
        w
    };
    let mut w = trace.new_witness_filler();
    a.populate_limbs(&mut w, &as_words(&av));
    equal.populate_limbs(&mut w, &as_words(&av));
    c.populate_limbs(&mut w, &as_words(&cv));
    trace.populate_wire_witness(&mut w);
    let value = |out: &Wires| {
        BigUint::from_bytes_le(
            &out.limbs
                .iter()
                .flat_map(|&i| w[i].to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    for (modulus, kind, out, reverse) in &cases {
        let p = BigUint::from_bytes_le(
            &modulus
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let expected = match kind {
            Kind::Add => (&av + &cv) % &p,
            Kind::Mul => &av * &cv % &p,
            Kind::Sub => (&av + &p - &cv) % &p,
        };
        assert_eq!(
            value(out),
            expected,
            "modulus/order semantic mismatch {modulus:?} {kind:?}"
        );
        if *kind == Kind::Sub {
            assert_eq!(
                value(reverse),
                (&cv + &p - &av) % &p,
                "ordered subtraction mismatch"
            );
        }
    }
    // The reversed-limb inputs above need not be canonical. Test the valid slice
    // separately below rather than treating an oracle match as constraint coverage.
    for (modulus, kind, _, _) in cases {
        let b = CircuitBuilder::new();
        let f = PrimeField::new(&b, modulus);
        let a = Wires::new_witness(&b, 4);
        let c = Wires::new_witness(&b, 4);
        let apply = || match kind {
            Kind::Add => f.add(&b, &a, &c),
            Kind::Mul => f.mul(&b, &a, &c),
            Kind::Sub => f.sub(&b, &a, &c),
        };
        let out = apply();
        assert_eq!(out.limbs, apply().limbs);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        a.populate_limbs(&mut w, &as_words(&av));
        c.populate_limbs(&mut w, &as_words(&cv));
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w));
        for &limb in &out.limbs {
            w[limb] ^= 1;
            assert!(!trace.satisfies(&w));
            w[limb] ^= 1;
        }
    }
}

#[test]
fn sharing_word_operations_preserve_order_and_ports() {
    use flock_bn254::trace::{BigUint as Wires, CircuitBuilder};
    let b = CircuitBuilder::new();
    let x = Wires::new_inout(&b, 3);
    let [a, c, condition]: [usize; 3] = x.limbs.clone().try_into().unwrap();
    let commutative = [b.band(a, c), b.bor(a, c), b.bxor(a, c), b.icmp_eq(a, c)];
    assert_eq!(
        commutative,
        [b.band(c, a), b.bor(c, a), b.bxor(c, a), b.icmp_eq(c, a)]
    );
    let not = b.bnot(a);
    assert_eq!(not, b.bnot(a));
    let shift = b.shl(a, 7);
    assert_eq!(shift, b.shl(a, 7));
    assert_ne!(shift, b.shl(a, 8));
    let select = b.select(condition, a, c);
    assert_eq!(select, b.select(condition, a, c));
    let reverse = b.select(condition, c, a);
    assert_ne!(select, reverse);
    let trace = b.build();
    assert_eq!(trace.public, x.limbs);
    let mut w = trace.new_witness_filler();
    x.populate_limbs(&mut w, &[0x1234, 0x77, u64::MAX]);
    trace.populate_wire_witness(&mut w);
    assert_eq!(w[select], 0x1234);
    assert_eq!(w[reverse], 0x77);
    assert!(trace.satisfies(&w));
    for out in commutative.into_iter().chain([not, shift, select, reverse]) {
        w[out] ^= 1;
        assert!(!trace.satisfies(&w));
        w[out] ^= 1;
    }
}

#[test]
fn sharing_zero_product_keeps_canonical_inputs() {
    use flock_bn254::trace::{BigUint as Wires, CircuitBuilder, PrimeField};
    for modulus in [BASE_MODULUS, SCALAR_MODULUS] {
        let b = CircuitBuilder::new();
        let f = PrimeField::new(&b, modulus);
        let x = Wires::new_witness(&b, 4);
        let zero = Wires {
            limbs: vec![b.add_constant(0); 4],
        };
        let out = f.mul(&b, &x, &zero);
        assert_eq!(out.limbs, f.mul(&b, &x, &zero).limbs);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        x.populate_limbs(&mut w, &modulus);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
}

#[test]
fn sharing_group_native_vectors_and_negative_constraints() {
    use ark_bn254::{Fq, Fq2, Fr, G1Affine, G2Affine};
    use ark_ec::{AffineRepr, CurveGroup};
    use ark_ff::{Field, PrimeField as _};
    use flock_bn254::{
        extension::{Context, Fp, Fp2},
        group::Point,
        trace::{BigUint as Wires, CircuitBuilder},
    };
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let a = Point::<Fp>::input(&c);
    let d = Point::<Fp>::input(&c);
    a.assert_g1(&c);
    d.assert_g1(&c);
    let sum = a.add(&c, &d);
    let x = Wires::new_inout(&b, 4);
    let msm = Point::fixed_msm(&c, &x, G1Affine::generator(), G1Affine::generator());
    let trace = b.build();
    for (p, q, xv) in [
        (G1Affine::generator(), -G1Affine::generator(), -Fr::ONE),
        (G1Affine::identity(), G1Affine::generator(), Fr::from(9u64)),
    ] {
        let mut w = trace.new_witness_filler();
        a.populate(&mut w, p.x, p.y);
        d.populate(&mut w, q.x, q.y);
        x.populate_limbs(&mut w, &xv.into_bigint().0);
        trace.populate_wire_witness(&mut w);
        let expected = (p + q).into_affine();
        assert_eq!(sum.read(&w), (expected.x, expected.y));
        let expected = (G1Affine::generator() + G1Affine::generator() * xv).into_affine();
        assert_eq!(msm.read(&w), (expected.x, expected.y));
    }
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let p = Point::<Fp2>::input(&c);
    p.assert_g2(&c);
    let trace = b.build();
    let bad = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    let mut w = trace.new_witness_filler();
    p.populate(&mut w, bad.x, bad.y);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
}

#[test]
fn sharing_inverse_binds_every_output_limb_and_fixed_words() {
    use ark_bn254::Fq;
    use ark_ff::{Field, PrimeField as _};
    use flock_bn254::trace::{BigUint as Wires, CircuitBuilder, PrimeField};
    let b = CircuitBuilder::new();
    let f = PrimeField::new(&b, BASE_MODULUS);
    let x = Wires::new_inout(&b, 4);
    let out = f.inverse(&b, &x);
    assert_eq!(out.limbs, f.inverse(&b, &x).limbs);
    let fixed = b.add_constant(7);
    b.bxor(out.limbs[0], fixed);
    let trace = b.build();
    for value in [Fq::from(7u64), -Fq::ONE] {
        let mut w = trace.new_witness_filler();
        x.populate_limbs(&mut w, &value.into_bigint().0);
        trace.populate_wire_witness(&mut w);
        assert_eq!(
            out.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>(),
            value.inverse().unwrap().into_bigint().0
        );
        assert!(trace.satisfies(&w));
        for &wire in &out.limbs {
            w[wire] ^= 1;
            assert!(!trace.satisfies(&w));
            w[wire] ^= 1;
        }
        w[fixed] ^= 1;
        assert!(!trace.satisfies(&w));
    }
}
