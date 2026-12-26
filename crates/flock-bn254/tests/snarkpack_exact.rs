
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    extension::{Context, Element, Fp2, Fp12},
    group::Point,
    snarkpack::target::Gt,
    tables::Kind,
    trace::{BigUint, CircuitBuilder, FieldModulus, OpKind, Trace},
};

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
    // already emitted (with w=4 wNAF Gt::checked and constant-Frobenius tables).
    assert_eq!((baseline, candidate), (19431, 12456), "actual variable-product inventory including lost sharing");
    assert_eq!(baseline - candidate, 6975, "actual joint emission saving");
}

#[test]
fn multi_pow_structural_cost() {
    let build = |multi: bool| {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let bases: Vec<Gt> = (0..8).map(|_| Gt::checked(&c, &Fp12::witness(&c))).collect();
        let scalars: Vec<BigUint> = (0..8).map(|_| BigUint::new_witness(&b, 4)).collect();
        let pre = b.build();
        let pre_ops = pre.ops.len();
        let pre_prod = products(&pre);
        drop(pre);
        // Rebuild cleanly and subtract the 8 Gt::checked admissions.
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let bases: Vec<Gt> = (0..8).map(|_| Gt::checked(&c, &Fp12::witness(&c))).collect();
        let scalars: Vec<BigUint> = (0..8).map(|_| BigUint::new_witness(&b, 4)).collect();
        if multi {
            let terms: Vec<(&Gt, &BigUint)> = bases.iter().zip(&scalars).collect();
            let _ = Gt::multi_pow(&c, &terms);
        } else {
            let mut acc = Gt::pow_product2(&c, &bases[0], &scalars[0], &bases[1], &scalars[1]);
            for i in (2..8).step_by(2) {
                acc = acc.mul(&c, &Gt::pow_product2(&c, &bases[i], &scalars[i], &bases[i + 1], &scalars[i + 1]));
            }
        }
        let trace = b.build();
        let cyc = trace.ops[pre_ops..]
            .iter()
            .filter(|o| o.kind == OpKind::CyclotomicSums)
            .count();
        (products(&trace) - pre_prod, cyc)
    };
    let (seq_prod, seq_cyc) = build(false);
    let (multi_prod, multi_cyc) = build(true);
    println!(
        "MULTI_POW_COST sequential=(prod={seq_prod}, cyc_sums={seq_cyc}) multi=(prod={multi_prod}, cyc_sums={multi_cyc})"
    );
    assert!(multi_prod < seq_prod);
    assert_eq!(seq_cyc, 4 * 3 * 127);
    assert_eq!(multi_cyc, 3 * 127);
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
