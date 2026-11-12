use ark_bn254::{Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    extension::{Context, Element, Fp, Fp2},
    group::Point,
    trace::{BigUint, CircuitBuilder, OpKind, Trace, WordKind},
};
#[test]
fn complete_group_and_subgroup_constraints() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let a = Point::<Fp>::input(&c);
    let d = Point::<Fp>::input(&c);
    a.assert_g1(&c);
    d.assert_g1(&c);
    let sum = a.add(&c, &d);
    let scalar = BigUint::new_inout(&b, 4);
    let msm = Point::fixed_msm(&c, &scalar, G1Affine::generator(), G1Affine::generator());
    let circuit = b.build();
    for (p, q, x) in [
        (
            G1Affine::generator(),
            -G1Affine::generator(),
            -Fr::from(1u32),
        ),
        (G1Affine::identity(), G1Affine::generator(), Fr::from(9u32)),
    ] {
        let mut w = circuit.new_witness_filler();
        a.populate(&mut w, p.x, p.y);
        d.populate(&mut w, q.x, q.y);
        scalar.populate_limbs(&mut w, &x.into_bigint().0);
        circuit.populate_wire_witness(&mut w);
        let expected = (p + q).into_affine();
        assert_eq!(sum.read(&w), (expected.x, expected.y));
        let expected = (G1Affine::generator() + G1Affine::generator() * x).into_affine();
        assert_eq!(msm.read(&w), (expected.x, expected.y));
        assert!(circuit.satisfies(&w));
    }
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let point = Point::<Fp2>::input(&c);
    point.assert_g2(&c);
    let circuit = b.build();
    let bad = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    for (p, valid) in [
        (G2Affine::generator(), true),
        (G2Affine::identity(), true),
        (bad, false),
    ] {
        let mut w = circuit.new_witness_filler();
        point.populate(&mut w, p.x, p.y);
        circuit.populate_wire_witness(&mut w);
        assert_eq!(circuit.satisfies(&w), valid);
    }
}

#[test]
fn fixed_msm_window_bound_and_native_oracles() {
    let g = G1Affine::generator();
    for (k0, k1) in [
        (g, g),
        (-g, g),
        (G1Affine::identity(), g),
        (g, G1Affine::identity()),
    ] {
        let builder = CircuitBuilder::new();
        let ctx = Context::new(&builder);
        let scalar = BigUint::new_inout(&builder, 4);
        let result = Point::fixed_msm(&ctx, &scalar, k0, k1);
        let trace = builder.build();
        let mut cases = (0u64..16).map(Fr::from).collect::<Vec<_>>();
        cases.extend([-Fr::ONE, Fr::ZERO]);
        for bit in [63, 64, 127, 128, 191, 192, 252, 253] {
            let mut limbs = [0; 4];
            limbs[bit / 64] = 1u64 << (bit % 64);
            cases.push(Fr::from_bigint(ark_ff::BigInt(limbs)).unwrap());
        }
        for x in cases {
            let mut w = trace.new_witness_filler();
            scalar.populate_limbs(&mut w, &x.into_bigint().0);
            trace.populate_wire_witness(&mut w);
            let expected = (k0 + k1 * x).into_affine();
            let encoded = if expected.infinity {
                (Fq::ZERO, Fq::ZERO)
            } else {
                (expected.x, expected.y)
            };
            assert_eq!(result.read(&w), encoded);
        }
        for mut alias in [
            flock_bn254::SCALAR_MODULUS,
            [0, 0, 0, 1 << 62],
            [0, 0, 0, 1 << 63],
        ] {
            alias[0] += 9;
            let mut w = trace.new_witness_filler();
            scalar.populate_limbs(&mut w, &alias);
            trace.populate_wire_witness(&mut w);
            assert!(!trace.satisfies(&w));
        }
        let inverses = trace
            .ops
            .iter()
            .filter(|op| op.kind == flock_bn254::trace::OpKind::InverseFq)
            .count();
        assert!(
            inverses <= 64,
            "fixed MSM complete additions: {inverses} >64"
        );
    }
}

/// Each of `points` fresh input points is admitted `repeats` times.
fn admissions<E: Element>(
    points: usize,
    repeats: usize,
    admit: fn(&Point<E>, &Context<'_>),
) -> (Trace, Vec<Point<E>>) {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let points = (0..points)
        .map(|_| {
            let p = Point::<E>::input(&c);
            for _ in 0..repeats {
                admit(&p, &c);
            }
            p
        })
        .collect();
    (b.build(), points)
}

fn repeated_admission<E: Element>(
    admit: fn(&Point<E>, &Context<'_>),
    valid: (E::Native, E::Native),
    invalid: (E::Native, E::Native),
) {
    let (once, _) = admissions(1, 1, admit);
    let (thrice, point) = admissions(1, 3, admit);
    assert_eq!(once.ops.len(), thrice.ops.len());
    for (a, b) in once.ops.iter().zip(&thrice.ops) {
        assert_eq!(
            (a.kind, &a.inputs, &a.outputs),
            (b.kind, &b.inputs, &b.outputs)
        );
    }
    for ((x, y), accepted) in [(valid, true), (invalid, false)] {
        let mut w = thrice.new_witness_filler();
        point[0].populate(&mut w, x, y);
        thrice.populate_wire_witness(&mut w);
        assert_eq!(thrice.satisfies(&w), accepted);
    }
    // Equal values on distinct wires are distinct points, each admitted on its own.
    let (two, points) = admissions(2, 1, admit);
    let curve = |t: &Trace| {
        t.ops
            .iter()
            .filter(|op| op.kind == OpKind::Word(WordKind::AssertEqCond))
            .count()
    };
    assert_eq!(curve(&two), 2 * curve(&once));
    for ((x, y), accepted) in [(valid, true), (invalid, false)] {
        let mut w = two.new_witness_filler();
        points[0].populate(&mut w, valid.0, valid.1);
        points[1].populate(&mut w, x, y);
        two.populate_wire_witness(&mut w);
        assert_eq!(two.satisfies(&w), accepted);
    }
}

#[test]
fn repeated_admission_of_one_point_emits_no_operations() {
    let g = G1Affine::generator();
    repeated_admission(Point::<Fp>::assert_g1, (g.x, g.y), (Fq::ONE, Fq::ONE));
    let h = G2Affine::generator();
    let bad = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    repeated_admission(Point::<Fp2>::assert_g2, (h.x, h.y), (bad.x, bad.y));
}
