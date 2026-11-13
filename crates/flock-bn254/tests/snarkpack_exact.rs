use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    backend::{CompiledTrace, Geometry},
    extension::{Context, Element, Fp2, Fp12},
    group::Point,
    snarkpack::target::Gt,
    tables::Kind,
    trace::{BigUint, CircuitBuilder, FieldModulus, OpKind, Trace},
};
#[path = "support/exact.rs"]
mod support;

fn joint(c: &Context<'_>, l: &Gt, a: &BigUint, r: &Gt, b: &BigUint) -> Gt {
    Gt::pow_product2(c, l, a, r, b)
}
fn fixed(c: &Context<'_>, x: &BigUint, k0: G2Affine, k1: G2Affine) -> Point<Fp2> {
    Point::<Fp2>::fixed_msm_g2(c, x, k0, k1)
}
fn products(t: &Trace) -> usize {
    t.ops
        .iter()
        .map(|o| match o.kind {
            OpKind::Field(FieldModulus::Base, Kind::Mul) => 1,
            OpKind::Fp2Mul => 3,
            _ => 0,
        }).sum()
}
fn gt_cost(candidate: bool) -> usize {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let l = Gt::checked(&c, &Fp12::witness(&c));
    let r = Gt::checked(&c, &Fp12::witness(&c));
    let a = BigUint::new_witness(&b, 4);
    let x = BigUint::new_witness(&b, 4);
    if candidate {
        joint(&c, &l, &a, &r, &x);
    } else {
        l.pow(&c, &a).mul(&c, &r.pow(&c, &x));
    }
    products(&b.build())
}
#[test]
fn joint_gt_structural_cost() {
    let baseline = gt_cost(false);
    let candidate = gt_cost(true);
    println!("EXACT_GT_FQ_PRODUCTS baseline={baseline} candidate={candidate}");
    // Fused rows charge three integer products; Fp6 products are five Fp2 rows.
    // Exact-wire interning shares the Frobenius images and squares that admission
    // already emitted. The old 7098 snapshot counted the separately cached base-field graph.
    assert_eq!((baseline, candidate), (20325, 13254), "actual variable-product inventory including lost sharing");
    assert_eq!(baseline - candidate, 7071, "actual joint emission saving");
}

fn boundary_scalars() -> Vec<Fr> {
    let mut cases = (0u64..16).map(Fr::from).collect::<Vec<_>>();
    cases.push(-Fr::ONE);
    for bit in (2..254).step_by(2).chain([63, 127, 191, 253]) {
        let power = Fr::from(2u64).pow([bit]);
        cases.extend([power - Fr::ONE, power, power + Fr::ONE]);
    }
    for seed in 1..=8u8 {
        let bytes: [u8; 32] =
            std::array::from_fn(|i| seed.wrapping_mul(37).wrapping_add(i as u8 * 7));
        cases.push(Fr::from_le_bytes_mod_order(&bytes));
    }
    cases
}
fn aliases() -> Vec<[u64; 4]> {
    let mut plus = flock_bn254::SCALAR_MODULUS;
    plus[0] += 9;
    vec![
        flock_bn254::SCALAR_MODULUS,
        plus,
        [0, 0, 0, 1 << 62],
        [0, 0, 0, 1 << 63],
        [u64::MAX; 4],
    ]
}
fn encoded(p: G2Affine) -> (Fq2, Fq2) {
    if p.infinity {
        (Fq2::ZERO, Fq2::ZERO)
    } else {
        (p.x, p.y)
    }
}

#[test]
fn joint_gt_native_boundaries_and_aliases() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let l = Fp12::witness(&c);
    let r = Fp12::witness(&c);
    let a = BigUint::new_inout(&b, 4);
    let x = BigUint::new_inout(&b, 4);
    let out = joint(&c, &Gt::checked(&c, &l), &a, &Gt::checked(&c, &r), &x);
    let expected = Fp12::witness(&c);
    out.value().assert_equal(&c, &expected);
    let trace = b.build();
    let p = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let q = Bn254::pairing(
        (G1Affine::generator() * Fr::from(7u64)).into_affine(),
        (G2Affine::generator() * Fr::from(11u64)).into_affine(),
    )
    .0;
    let bases = [
        (p, q),
        (Fq12::ONE, p),
        (p, Fq12::ONE),
        (p, p.inverse().unwrap()),
        (Fq12::ONE, Fq12::ONE),
    ];
    let cases = boundary_scalars();
    let mut checked = 0;
    for (i, &av) in cases.iter().enumerate() {
        let bv = cases[(i * 17 + 5) % cases.len()];
        let (lv, rv) = bases[i % bases.len()];
        let mut w = trace.new_witness_filler();
        l.populate(&mut w, lv);
        r.populate(&mut w, rv);
        a.populate_limbs(&mut w, &av.into_bigint().0);
        x.populate_limbs(&mut w, &bv.into_bigint().0);
        let oracle = lv.pow(av.into_bigint()) * rv.pow(bv.into_bigint());
        expected.populate(&mut w, oracle);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.value().read(&w), oracle, "case {i}");
        checked += 1;
    }
    for (lv, rv, av, bv) in [
        (p, q, Fr::ZERO, Fr::ZERO),
        (p, p.inverse().unwrap(), -Fr::ONE, -Fr::ONE),
        (Fq12::ONE, Fq12::ONE, -Fr::ONE, -Fr::ONE),
    ] {
        let mut w = trace.new_witness_filler();
        l.populate(&mut w, lv);
        r.populate(&mut w, rv);
        a.populate_limbs(&mut w, &av.into_bigint().0);
        x.populate_limbs(&mut w, &bv.into_bigint().0);
        expected.populate(&mut w, Fq12::ONE);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.value().read(&w), Fq12::ONE);
        if lv == Fq12::ONE {
            assert!(trace.satisfies(&w));
        }
        expected.populate(&mut w, p);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
    for scalar in [&a, &x] {
        for alias in aliases() {
            let mut w = trace.new_witness_filler();
            l.populate(&mut w, Fq12::ONE);
            r.populate(&mut w, Fq12::ONE);
            expected.populate(&mut w, Fq12::ONE);
            scalar.populate_limbs(&mut w, &alias);
            trace.populate_wire_witness(&mut w);
            assert!(!trace.satisfies(&w));
        }
    }
    println!("EXACT_GT_NATIVE cases={checked} aliases=10 wrong_outputs=3 identity_matrix=true");
}

#[test]
fn fixed_g2_native_boundaries_identities_and_aliases() {
    let g = G2Affine::generator();
    let mut checked = 0;
    for (k0, k1) in [
        (G2Affine::identity(), g),
        (-g, g),
        (g, -g),
        (g, G2Affine::identity()),
        (G2Affine::identity(), G2Affine::identity()),
    ] {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let x = BigUint::new_inout(&b, 4);
        let out = fixed(&c, &x, k0, k1);
        let expected = Point::<Fp2>::input(&c);
        out.x.assert_equal(&c, &expected.x);
        out.y.assert_equal(&c, &expected.y);
        let trace = b.build();
        for scalar in boundary_scalars() {
            let mut w = trace.new_witness_filler();
            x.populate_limbs(&mut w, &scalar.into_bigint().0);
            let (ex, ey) = encoded((k0 + k1 * scalar).into_affine());
            expected.populate(&mut w, ex, ey);
            trace.populate_wire_witness(&mut w);
            assert_eq!(out.read(&w), (ex, ey));
            if scalar == Fr::ZERO {
                assert!(trace.satisfies(&w));
            }
            checked += 1;
        }
        for alias in aliases() {
            let mut w = trace.new_witness_filler();
            x.populate_limbs(&mut w, &alias);
            trace.populate_wire_witness(&mut w);
            assert!(!trace.satisfies(&w));
        }
    }
    println!("EXACT_G2_NATIVE cases={checked} aliases=25 matrix_positives=5");
}

#[test]
fn fixed_g2_rejects_invalid_native_bases() {
    let off_curve = G2Affine::new_unchecked(Fq2::ONE, Fq2::ONE);
    let outside = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    for bad in [off_curve, outside] {
        for (k0, k1) in [(bad, G2Affine::generator()), (G2Affine::identity(), bad)] {
            assert!(
                std::panic::catch_unwind(|| {
                    let b = CircuitBuilder::new();
                    let c = Context::new(&b);
                    fixed(&c, &BigUint::new_witness(&b, 4), k0, k1);
                })
                .is_err()
            );
        }
    }
}

fn g2_trace(base: G2Affine) -> (Trace, BigUint, Point<Fp2>, usize) {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let constant = Point::<Fp2>::from_native(&c, base).wires()[0];
    let scalar = BigUint::new_inout(&b, 4);
    let result = fixed(&c, &scalar, G2Affine::identity(), base);
    let expected = Point::<Fp2>::input(&c);
    result.x.assert_equal(&c, &expected.x);
    result.y.assert_equal(&c, &expected.y);
    (b.build(), scalar, expected, constant)
}

#[test]
#[ignore = "registered full-width G2 proof; shared lock and conservative preflight required"]
fn fixed_g2_registered_proof_and_attacks() {
    let g = G2Affine::generator();
    let (trace, scalar, expected, constant) = g2_trace(g);
    let geometry = Geometry::for_trace(&trace);
    support::preflight("G2", &geometry);
    let mut w = trace.new_witness_filler();
    scalar.populate_limbs(&mut w, &(-Fr::ONE).into_bigint().0);
    let (x, y) = encoded(-g);
    expected.populate(&mut w, x, y);
    trace.populate_wire_witness(&mut w);
    let mut changed = trace.new_witness_filler();
    scalar.populate_limbs(&mut changed, &Fr::from(3u64).into_bigint().0);
    let (x, y) = encoded((g * Fr::from(3u64)).into_affine());
    expected.populate(&mut changed, x, y);
    trace.populate_wire_witness(&mut changed);
    let public = trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
    let attack = support::copy_attack(&trace, &geometry, &w, &changed);
    let c = CompiledTrace::new(trace);
    assert!(c.check(&w));
    attack.check(&c);
    let mut bad = w.clone();
    bad[constant] ^= 1;
    assert!(!c.check(&bad), "fixed constant mutation");
    let proof = c.prove(&w);
    support::verify_attacks(&c, &proof, &public);
    support::save("fixed-g2", &proof, &public);
    let digest = c.circuit.digest();
    drop(c);
    let (wrong, _, _, _) = g2_trace((g * Fr::from(2u64)).into_affine());
    support::preflight("G2_WRONG_CONSTANT", &Geometry::for_trace(&wrong));
    let wrong = CompiledTrace::new(wrong);
    assert_ne!(digest, wrong.circuit.digest());
    assert!(!wrong.verify(&proof, &public));
    println!(
        "EXACT_G2_REGISTERED proof_bytes={} public_mutations={} wrong_constant=true rehint_copy=true",
        proof.len(),
        public.len()
    );
}

#[test]
#[ignore = "guarded private checked GT joint proof; no matrix allocation before preflight"]
fn joint_gt_registered_proof_and_attacks() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let l = Fp12::witness(&c);
    let r = Fp12::witness(&c);
    let a = BigUint::new_inout(&b, 4);
    let x = BigUint::new_inout(&b, 4);
    let out = joint(&c, &Gt::checked(&c, &l), &a, &Gt::checked(&c, &r), &x);
    let expected = Fp12::input(&c);
    out.value().assert_equal(&c, &expected);
    let trace = b.build();
    let geometry = Geometry::for_trace(&trace);
    support::preflight("GT_JOINT", &geometry);
    let p = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let mut w = trace.new_witness_filler();
    l.populate(&mut w, p);
    r.populate(&mut w, p.inverse().unwrap());
    a.populate_limbs(&mut w, &(-Fr::ONE).into_bigint().0);
    x.populate_limbs(&mut w, &Fr::from(2u64).pow([253]).into_bigint().0);
    let value = p.pow((-Fr::ONE).into_bigint())
        * p.inverse()
            .unwrap()
            .pow(Fr::from(2u64).pow([253]).into_bigint());
    expected.populate(&mut w, value);
    trace.populate_wire_witness(&mut w);
    let mut changed = w.clone();
    l.populate(&mut changed, p * p);
    trace.populate_wire_witness(&mut changed);
    let attack = support::copy_attack(&trace, &geometry, &w, &changed);
    let public = trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
    let c = CompiledTrace::new(trace);
    assert!(c.check(&w));
    assert!(!c.check(&changed));
    attack.check(&c);
    let proof = c.prove(&w);
    support::verify_attacks(&c, &proof, &public);
    support::save("joint-gt", &proof, &public);
}
#[test]
fn fixed_g2_structural_cost() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let x = BigUint::new_inout(&b, 4);
    fixed(&c, &x, G2Affine::identity(), G2Affine::generator());
    let trace = b.build();
    let inverses = trace
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::InverseFq)
        .count();
    println!(
        "EXACT_G2 inverses={inverses} fq_products={}",
        products(&trace)
    );
    assert!(
        inverses <= 64,
        "fixed G2 needs at most 64 complete additions"
    );
}
