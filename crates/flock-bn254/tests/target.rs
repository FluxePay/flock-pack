
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Bn254, Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    extension::{Context, Element, Fp12},
    snarkpack::target::Gt,
    tables::Kind,
    trace::{BigUint, CircuitBuilder, FieldModulus, OpKind, WordKind},
};
fn products(t: &flock_bn254::trace::Trace) -> usize {
    t.ops
        .iter()
        .map(|o| match o.kind {
            OpKind::Field(FieldModulus::Base, Kind::Mul) => 1,
            OpKind::Fp2Mul => 3,
            _ => 0,
        }).sum()
}
#[test]
fn checked_gt_cost() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    Gt::checked(&c, &raw);
    let trace = b.build();
    let n = products(&trace);
    let mut counts = std::collections::BTreeMap::new();
    for op in &trace.ops {
        *counts.entry(format!("{:?}", op.kind)).or_insert(0usize) += 1;
    }
    for modulus in [FieldModulus::Base, FieldModulus::Scalar] {
        for kind in [Kind::Add, Kind::Sub, Kind::Mul] {
            counts.entry(format!("{:?}", OpKind::Field(modulus, kind))).or_insert(0);
        }
    }
    for kind in [WordKind::And, WordKind::Or, WordKind::Xor, WordKind::Not,
        WordKind::Eq, WordKind::Shl, WordKind::Select, WordKind::AssertEq,
        WordKind::AssertEqCond, WordKind::RangeQ, WordKind::RangeR] {
        counts.entry(format!("{:?}", OpKind::Word(kind))).or_insert(0);
    }
    for kind in [OpKind::InverseFq, OpKind::Blake3, OpKind::Bridge, OpKind::WeightedMac] {
        counts.entry(format!("{kind:?}")).or_insert(0);
    }
    for (kind, count) in counts {
        println!("GT_MEMBERSHIP_OP {kind}={count}");
    }
    println!("GT_MEMBERSHIP_FQ_PRODUCTS={n}");
    assert!(n <= 2700, "membership product budget exceeded: {n}");
}
#[test]
fn full_fr_power_cost() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    let gt = Gt::checked(&c, &raw);
    let exponent = BigUint::new_witness(&b, 4);
    gt.pow(&c, &exponent);
    let trace = b.build();
    let n = products(&trace);
    println!("GT_MEMBERSHIP_AND_POWER_FQ_PRODUCTS={n}");
    assert!(
        n <= 15000,
        "membership plus full-Fr power budget exceeded: {n}"
    );
}
fn dense() -> Fq12 {
    let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
    Fq12::new(
        Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
        Fq6::new(q(17, 19), q(23, 29), q(31, 37)),
    )
}
#[test]
fn gt_membership_negatives_and_native_order_oracle() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    Gt::checked(&c, &raw);
    let trace = b.build();
    let a = dense();
    let unitary = a.frobenius_map(6) * a.inverse().unwrap();
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let cyclotomic = unitary.frobenius_map(2) * unitary;
    assert_ne!(cyclotomic, Fq12::ZERO);
    assert_eq!(
        cyclotomic.frobenius_map(4) * cyclotomic,
        cyclotomic.frobenius_map(2)
    );
    assert_ne!(unitary.pow(Fr::MODULUS), Fq12::ONE);
    assert_eq!(unitary.frobenius_map(6) * unitary, Fq12::ONE);
    assert_ne!(a.pow(Fr::MODULUS), Fq12::ONE);
    assert_eq!((-Fq12::ONE).square(), Fq12::ONE);
    assert_ne!(cyclotomic.pow(Fr::MODULUS), Fq12::ONE);
    for (label, value) in [
        ("cyclotomic_non_gt", cyclotomic),
        ("identity", Fq12::ONE),
        ("prime", prime),
        ("inverse", prime.inverse().unwrap()),
        ("product", prime * prime),
        ("varied", prime.pow([0x13579bdf2468ace0, 0xfedcba9876543210])),
        ("zero", Fq12::ZERO),
        ("order2", -Fq12::ONE),
        ("unitary", unitary),
        ("arbitrary", a),
    ] {
        let expected = value != Fq12::ZERO && value.pow(Fr::MODULUS) == Fq12::ONE;
        let mut w = trace.new_witness_filler();
        raw.populate(&mut w, value);
        trace.populate_wire_witness(&mut w);
        // Here nonidentity positives check only the native order oracle.
        // backend::tests::gt_registered_primitive_proof proves paired fixtures
        // on one packed circuit; this loop streams invalid inputs and identity.
        if !expected || value == Fq12::ONE {
            assert_eq!(trace.satisfies(&w), expected, "{label}");
        }
        println!(
            "GT_CASE {label} native_order_member={expected} matrix_checked={}",
            !expected || value == Fq12::ONE
        );
    }
    for (coefficient, wires) in raw.wires().chunks_exact(4).enumerate() {
        let mut q_plus_one = flock_bn254::BASE_MODULUS;
        q_plus_one[0] += 1;
        for limbs in [flock_bn254::BASE_MODULUS, q_plus_one, [u64::MAX; 4]] {
            let mut w = trace.new_witness_filler();
            raw.populate(&mut w, Fq12::ONE);
            BigUint { limbs: wires.to_vec() }.populate_limbs(&mut w, &limbs);
            trace.populate_wire_witness(&mut w);
            assert!(!trace.satisfies(&w), "alias coefficient {coefficient}");
        }
    }
}

#[test]
fn full_fr_native_differentials_and_rehinted_attacks() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    let gt = Gt::checked(&c, &raw);
    let scalar = BigUint::new_inout(&b, 4);
    let result = gt.pow(&c, &scalar);
    let expected = Fp12::witness(&c);
    result.value().assert_equal(&c, &expected);
    let trace = b.build();
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    for scalar_value in [Fr::ZERO, Fr::ONE, -Fr::ONE, Fr::from(2u64).pow([253])] {
        let mut w = trace.new_witness_filler();
        raw.populate(&mut w, prime);
        scalar.populate_limbs(&mut w, &scalar_value.into_bigint().0);
        expected.populate(&mut w, prime.pow(scalar_value.into_bigint()));
        trace.populate_wire_witness(&mut w);
        // Positive readback only here; paired full-Fr proof acceptance lives in backend tests.
        assert_eq!(
            result.value().read(&w),
            prime.pow(scalar_value.into_bigint())
        );
        // Recomputed field hints cannot satisfy the checked subgroup/output equations.
        w[raw.wires()[0]] ^= 1;
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
        println!("GT_POWER boundary={:?}", scalar_value.into_bigint().0);
    }
    let mut w = trace.new_witness_filler();
    raw.populate(&mut w, Fq12::ONE);
    expected.populate(&mut w, Fq12::ONE);
    scalar.populate_limbs(&mut w, &flock_bn254::SCALAR_MODULUS);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
    scalar.populate_limbs(&mut w, &[u64::MAX; 4]);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
}

fn integer(limbs: &[u64]) -> num_bigint::BigUint {
    num_bigint::BigUint::from_bytes_le(&limbs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}
fn coefficients(value: Fq12) -> [Fq; 12] {
    [value.c0.c0.c0, value.c0.c0.c1, value.c0.c1.c0, value.c0.c1.c1,
     value.c0.c2.c0, value.c0.c2.c1, value.c1.c0.c0, value.c1.c0.c1,
     value.c1.c1.c0, value.c1.c1.c1, value.c1.c2.c0, value.c1.c2.c1]
}
#[test]
fn exact_gt_integer_spec() {
    use num_bigint::{BigInt, BigUint as Integer};
    let q = integer(&Fq::MODULUS.0);
    let r = integer(&Fr::MODULUS.0);
    assert_eq!(q, integer(&flock_bn254::BASE_MODULUS));
    assert_eq!(r, integer(&flock_bn254::SCALAR_MODULUS));
    let t = 29793968203157093288u128;
    assert_eq!(t, 6 * 4965661367192848881u128 + 2);
    let phi = q.pow(4) - q.pow(2) + Integer::from(1u32);
    let l = Integer::from(t) + &q + q.pow(3) - q.pow(2);
    assert_eq!(&phi % &r, Integer::from(0u32));
    assert_eq!(&l % &r, Integer::from(0u32));
    let (mut a, mut b) = (phi, l);
    while b != Integer::from(0u32) {
        (a, b) = (b.clone(), a % b);
    }
    assert_eq!(a, r);
    // Signed integers independently avoid the production unsigned update.
    let mut remaining = BigInt::from(t);
    let mut digits = Vec::new();
    while remaining != BigInt::from(0) {
        let digit = if &remaining % 2 == BigInt::from(0) { 0 }
            else if &remaining % 4 == BigInt::from(1) { 1 } else { -1 };
        digits.push(digit);
        remaining = (remaining - digit) / 2;
    }
    assert_eq!(digits.len(), 66);
    assert_eq!(digits.last(), Some(&1));
    assert_eq!(digits.iter().filter(|&&d| d != 0).count(), 22);
    assert!(digits.windows(2).all(|d| d[0] == 0 || d[1] == 0));
    assert_eq!(digits.len() - 1, 65);
    assert_eq!(digits[..65].iter().filter(|&&d| d != 0).count(), 21);
    let reconstructed = digits.iter().rev().fold(BigInt::from(0), |v, &d| v * 2 + d);
    assert_eq!(reconstructed, BigInt::from(t));
    println!("GT_INTEGER gcd=r naf_len=66 squares=65 products=21");
}
#[test]
fn gt_frobenius_and_chain_native_coefficients() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    let gt = Gt::checked(&c, &raw);
    assert_eq!(gt.value().wires(), raw.wires());
    let trace = b.build();
    let terminal = trace.ops.iter().rev().take(48).collect::<Vec<_>>();
    assert!(terminal.iter().all(|o| o.kind == OpKind::Word(WordKind::AssertEq)));
    let a = dense();
    let unitary = a.frobenius_map(6) * a.inverse().unwrap();
    let cyclotomic = unitary.frobenius_map(2) * unitary;
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    for value in [Fq12::ONE, cyclotomic, prime, cyclotomic.square()] {
        let mut w = trace.new_witness_filler();
        raw.populate(&mut w, value);
        trace.populate_wire_witness(&mut w);
        let t = 29793968203157093288u128;
        let native = value.pow([t as u64, (t >> 64) as u64])
            * value.frobenius_map(1) * value.frobenius_map(2).inverse().unwrap()
            * value.frobenius_map(3);
        let expected = coefficients(native).into_iter().flat_map(|v| v.into_bigint().0).collect::<Vec<_>>();
        for (op, limb) in terminal.iter().rev().zip(expected) {
            assert_eq!(w[op.inputs[0]], limb, "production short-chain terminal limb");
        }
    }
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    let maps = [1, 2, 3, 4, 6].map(|p| raw.frobenius(&c, p));
    let conjugate = raw.conjugate(&c);
    let trace = b.build();
    let q = integer(&Fq::MODULUS.0);
    for value in [Fq12::ONE, a, cyclotomic, prime] {
        let mut w = trace.new_witness_filler();
        raw.populate(&mut w, value);
        trace.populate_wire_witness(&mut w);
        for (map, p) in maps.iter().zip([1, 2, 3, 4, 6]) {
            let native = value.pow(q.pow(p).to_u64_digits());
            assert_eq!(map.read(&w), native);
            for (wires, coefficient) in map.wires().chunks_exact(4).zip(coefficients(native)) {
                for (&wire, limb) in wires.iter().zip(coefficient.into_bigint().0) {
                    assert_eq!(w[wire], limb);
                }
            }
        }
        assert_eq!(conjugate.read(&w), value.pow(q.pow(6).to_u64_digits()));
    }
    // Range-only positive avoids conflating canonicality with GT membership.
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    for wires in raw.wires().chunks_exact(4) {
        c.f.assert_canonical(c.b, &BigUint { limbs: wires.to_vec() });
    }
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    let mut max_canonical = flock_bn254::BASE_MODULUS;
    max_canonical[0] -= 1;
    for wires in raw.wires().chunks_exact(4) {
        BigUint { limbs: wires.to_vec() }.populate_limbs(&mut w, &max_canonical);
    }
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w));
    println!("GT_COEFFICIENTS frobenius=1,2,3,4,6 terminal_limbs=48 canonical_q_minus_one=true");
}

#[test]
fn gt_cyclotomic_premise_control() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw = Fp12::witness(&c);
    c.b.assert_eq("nonzero", raw.is_zero(&c), c.b.add_constant(0));
    raw.frobenius(&c, 4).mul(&c, &raw).assert_equal(&c, &raw.frobenius(&c, 2));
    let trace = b.build();
    let a = dense();
    let unitary = a.frobenius_map(6) * a.inverse().unwrap();
    let cyclotomic = unitary.frobenius_map(2) * unitary;
    assert_ne!(cyclotomic.pow(Fr::MODULUS), Fq12::ONE);
    let mut w = trace.new_witness_filler();
    raw.populate(&mut w, cyclotomic);
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w), "omitting short equation admits cyclotomic non-GT");
    println!("GT_OMITTED_SHORT_CONTROL cyclotomic_non_gt_admitted=true");
}

#[test]
fn joint_split_shipping_cost() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let x = Gt::checked(&c, &Fp12::witness(&c));
    let y = Gt::checked(&c, &Fp12::witness(&c));
    let a = BigUint::new_witness(&b, 4);
    let d = BigUint::new_witness(&b, 4);
    Gt::pow_product2(&c, &x, &a, &y, &d);
    let trace = b.build();
    let g = flock_bn254::backend::Geometry::for_trace(&trace);
    let n = products(&trace);
    println!("JOINT_COST scope=whole_two_admissions_plus_joint fqmul={n} dense={} committed={} padded={} copies={} tables={:?}",
        g.dense_words, g.committed_words, g.padded_bits, g.copy_cells, g.tables);
    assert!(n <= 15000, "joint full-Fr FqMul reduction: {n}");
    assert!(g.dense_words <= 16000000, "joint dense-word reduction: {}", g.dense_words);
}

#[test]
fn joint_split_native_boundaries() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let xr = Fp12::witness(&c);
    let yr = Fp12::witness(&c);
    let x = Gt::checked(&c, &xr);
    let y = Gt::checked(&c, &yr);
    let a = BigUint::new_witness(&b, 4);
    let bscalar = BigUint::new_witness(&b, 4);
    let out = Gt::pow_product2(&c, &x, &a, &y, &bscalar);
    let trace = b.build();
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let d = Fr::from(flock_bn254::trace::SCALAR_SPLIT_D);
    let cases = [Fr::ZERO, Fr::ONE, -Fr::ONE, Fr::from(2u64).pow([253]), d-Fr::ONE, d, d+Fr::ONE];
    for (left, right) in [(Fq12::ONE, prime), (prime, Fq12::ONE),
        (prime, prime), (prime, prime.inverse().unwrap()), (prime, prime.pow([17]))] {
        for (i, av) in cases.iter().enumerate() {
            let bv = cases[(i + 3) % cases.len()];
            let mut w = trace.new_witness_filler();
            xr.populate(&mut w, left);
            yr.populate(&mut w, right);
            a.populate_limbs(&mut w, &av.into_bigint().0);
            bscalar.populate_limbs(&mut w, &bv.into_bigint().0);
            trace.populate_wire_witness(&mut w);
            assert_eq!(out.value().read(&w), left.pow(av.into_bigint()) * right.pow(bv.into_bigint()));
        }
    }
    println!("JOINT_NATIVE cases=35 full_Fr=true identities_equal_inverse=true");
}

#[test]
fn gt_pow_and_pow_product2_use_select16_not_binary_select_trees() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let x = Gt::checked(&c, &Fp12::witness(&c));
    let y = Gt::checked(&c, &Fp12::witness(&c));
    let a = BigUint::new_witness(&b, 4);
    let d = BigUint::new_witness(&b, 4);
    Gt::pow_product2(&c, &x, &a, &y, &d);
    let trace = b.build();
    let sel_joint = trace
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::Word(WordKind::Select))
        .count();
    let g_joint = flock_bn254::backend::Geometry::for_trace(&trace);
    println!(
        "GT_POW_PRODUCT2_SELECT select={} dense_words={}",
        sel_joint, g_joint.dense_words
    );

    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let x = Gt::checked(&c, &Fp12::witness(&c));
    let a = BigUint::new_witness(&b, 4);
    x.pow(&c, &a);
    let trace = b.build();
    let sel_pow = trace
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::Word(WordKind::Select))
        .count();
    let g_pow = flock_bn254::backend::Geometry::for_trace(&trace);
    println!(
        "GT_POW_SELECT select={} dense_words={}",
        sel_pow, g_pow.dense_words
    );

    assert_eq!(sel_joint, 0, "Gt::pow_product2 must not emit binary Select trees");
    assert!(
        sel_pow <= 3 * 48,
        "Gt::pow must only use binary Select for the 2-bit top window, got {sel_pow}"
    );
}

#[test]
fn multi_pow_native_boundaries_and_aliases() {
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let d = Fr::from(flock_bn254::trace::SCALAR_SPLIT_D);
    let scalars_pool = [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2u64).pow([253]),
        d - Fr::ONE,
        d,
        d + Fr::ONE,
        Fr::from(0x1234_5678_9abc_def0u64),
    ];
    let bases_pool = [
        Fq12::ONE,
        prime,
        prime.inverse().unwrap(),
        prime.pow([7]),
        prime.pow([19]),
    ];

    for count in [0usize, 1, 2, 3, 4] {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let raw_bases: Vec<Fp12> = (0..count).map(|_| Fp12::witness(&c)).collect();
        let checked: Vec<Gt> = raw_bases.iter().map(|r| Gt::checked(&c, r)).collect();
        let scalars: Vec<BigUint> = (0..count).map(|_| BigUint::new_inout(&b, 4)).collect();
        let terms: Vec<(&Gt, &BigUint)> = checked.iter().zip(&scalars).collect();
        let out = Gt::multi_pow(&c, &terms);
        let expected = Fp12::witness(&c);
        out.value().assert_equal(&c, &expected);
        let trace = b.build();

        let mut w = trace.new_witness_filler();
        let mut oracle = Fq12::ONE;
        for i in 0..count {
            let bv = bases_pool[(i + count) % bases_pool.len()];
            let sv = scalars_pool[(i * 3 + count) % scalars_pool.len()];
            raw_bases[i].populate(&mut w, bv);
            scalars[i].populate_limbs(&mut w, &sv.into_bigint().0);
            oracle *= bv.pow(sv.into_bigint());
        }
        expected.populate(&mut w, oracle);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.value().read(&w), oracle, "count={count}");
        assert!(trace.satisfies(&w), "honest count={count}");

        if count > 0 {
            // Wrong output fails.
            let mut bad = w.clone();
            expected.populate(&mut bad, oracle * prime);
            trace.populate_wire_witness(&mut bad);
            assert!(!trace.satisfies(&bad), "wrong output count={count}");

            // Noncanonical scalar alias fails.
            for alias in [
                flock_bn254::SCALAR_MODULUS,
                [0, 0, 0, 1 << 63],
                [u64::MAX; 4],
            ] {
                let mut bad = trace.new_witness_filler();
                for i in 0..count {
                    raw_bases[i].populate(&mut bad, Fq12::ONE);
                    scalars[i].populate_limbs(
                        &mut bad,
                        if i == count - 1 { &alias } else { &[0; 4] },
                    );
                }
                expected.populate(&mut bad, Fq12::ONE);
                trace.populate_wire_witness(&mut bad);
                assert!(!trace.satisfies(&bad), "alias count={count}");
            }
        }
    }
}

#[test]
fn multi_pow_n65536_chunk_width_32_bases() {
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let d = Fr::from(flock_bn254::trace::SCALAR_SPLIT_D);
    let scalars_pool = [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2u64).pow([253]),
        d - Fr::ONE,
        d,
        d + Fr::ONE,
        Fr::from(0x1234_5678_9abc_def0u64),
    ];
    let bases_pool = [
        Fq12::ONE,
        prime,
        prime.inverse().unwrap(),
        prime.pow([7]),
        prime.pow([19]),
    ];

    const COUNT: usize = 32; // N=65,536 => k=16 => 2*k=32 Gt terms => 4*k=64 split bases (16x4)
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let raw_bases: Vec<Fp12> = (0..COUNT).map(|_| Fp12::witness(&c)).collect();
    let checked: Vec<Gt> = raw_bases.iter().map(|r| Gt::checked(&c, r)).collect();
    let scalars: Vec<BigUint> = (0..COUNT).map(|_| BigUint::new_inout(&b, 4)).collect();
    let terms: Vec<(&Gt, &BigUint)> = checked.iter().zip(&scalars).collect();
    let out = Gt::multi_pow(&c, &terms);
    let expected = Fp12::witness(&c);
    out.value().assert_equal(&c, &expected);
    let trace = b.build();

    let mut w = trace.new_witness_filler();
    let mut oracle = Fq12::ONE;
    for i in 0..COUNT {
        let bv = bases_pool[i % bases_pool.len()];
        let sv = scalars_pool[(i * 3 + 1) % scalars_pool.len()];
        raw_bases[i].populate(&mut w, bv);
        scalars[i].populate_limbs(&mut w, &sv.into_bigint().0);
        oracle *= bv.pow(sv.into_bigint());
    }
    expected.populate(&mut w, oracle);
    trace.populate_wire_witness(&mut w);
    assert_eq!(out.value().read(&w), oracle);
    assert!(trace.satisfies(&w), "honest count=32");

    let mut bad = w.clone();
    expected.populate(&mut bad, oracle * prime);
    trace.populate_wire_witness(&mut bad);
    assert!(!trace.satisfies(&bad), "wrong output count=32");

    let mut bad_alias = w.clone();
    scalars[COUNT - 1].populate_limbs(&mut bad_alias, &flock_bn254::SCALAR_MODULUS);
    trace.populate_wire_witness(&mut bad_alias);
    assert!(!trace.satisfies(&bad_alias), "noncanonical alias count=32");
}

#[test]
fn multi_pow_odd_and_remainder_counts_and_windows() {
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let d = Fr::from(flock_bn254::trace::SCALAR_SPLIT_D);
    let scalars_pool = [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2u64).pow([253]),
        d - Fr::ONE,
        d,
        d + Fr::ONE,
        Fr::from(0x1234_5678_9abc_def0u64),
        Fr::from(0xfedc_ba98_7654_3211u64),
    ];
    let bases_pool = [
        Fq12::ONE,
        prime,
        prime.inverse().unwrap(),
        prime.pow([7]),
        prime.pow([19]),
        prime.pow([29]),
    ];

    for count in [0usize, 1, 2, 3, 4, 5, 6, 7, 16, 32, 33] {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let raw_bases: Vec<Fp12> = (0..count).map(|_| Fp12::witness(&c)).collect();
        let checked: Vec<Gt> = raw_bases.iter().map(|r| Gt::checked(&c, r)).collect();
        let scalars: Vec<BigUint> = (0..count).map(|_| BigUint::new_inout(&b, 4)).collect();
        let terms: Vec<(&Gt, &BigUint)> = checked.iter().zip(&scalars).collect();
        let out = Gt::multi_pow(&c, &terms);
        let expected = Fp12::witness(&c);
        out.value().assert_equal(&c, &expected);
        let trace = b.build();

        let mut w = trace.new_witness_filler();
        let mut oracle = Fq12::ONE;
        for i in 0..count {
            let bv = bases_pool[(i + count) % bases_pool.len()];
            let sv = scalars_pool[(i * 5 + count + 1) % scalars_pool.len()];
            raw_bases[i].populate(&mut w, bv);
            scalars[i].populate_limbs(&mut w, &sv.into_bigint().0);
            oracle *= bv.pow(sv.into_bigint());
        }
        expected.populate(&mut w, oracle);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.value().read(&w), oracle, "count={count}");
        if count <= 7 {
            assert!(trace.satisfies(&w), "honest count={count}");
        }

        if count > 0 {
            let mut bad = w.clone();
            expected.populate(&mut bad, oracle * prime);
            trace.populate_wire_witness(&mut bad);
            assert!(!trace.satisfies(&bad), "wrong output count={count}");

            if count <= 7 {
                for alias in [
                    flock_bn254::SCALAR_MODULUS,
                    [0, 0, 0, 1 << 63],
                    [u64::MAX; 4],
                ] {
                    let mut bad_alias = w.clone();
                    scalars[count / 2].populate_limbs(&mut bad_alias, &alias);
                    trace.populate_wire_witness(&mut bad_alias);
                    assert!(!trace.satisfies(&bad_alias), "alias count={count}");
                }
            }
        }
    }
}

#[test]
fn multi_pow_batch_shared_exponents_and_n_2_to_64() {
    let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let d = Fr::from(flock_bn254::trace::SCALAR_SPLIT_D);
    let scalars_pool = [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2u64).pow([253]),
        d - Fr::ONE,
        d,
        d + Fr::ONE,
        Fr::from(0x1234_5678_9abc_def0u64),
    ];
    let bases_pool = [
        Fq12::ONE,
        prime,
        prime.inverse().unwrap(),
        prime.pow([5]),
        prime.pow([13]),
        prime.pow([23]),
    ];

    // Empty batch list and empty scalar list edge cases.
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let s = BigUint::new_inout(&b, 4);
        assert!(Gt::multi_pow_batch(&c, &[&s], &[]).is_empty());
        let empty = Gt::multi_pow_batch(&c, &[], &[&[], &[]]);
        assert_eq!(empty.len(), 2);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        s.populate_limbs(&mut w, &Fr::ONE.into_bigint().0);
        trace.populate_wire_witness(&mut w);
        assert_eq!(empty[0].value().read(&w), Fq12::ONE);
        assert_eq!(empty[1].value().read(&w), Fq12::ONE);
        assert!(trace.satisfies(&w));
    }

    // SnarkPack batch sizes N = 2, 4, 8, 16, 32, 64 (k = 1..=6, 2*k terms) plus N = 65536 (32 terms).
    for (label, count) in [
        ("N=2", 2usize),
        ("N=4", 4),
        ("N=8", 6),
        ("N=16", 8),
        ("N=32", 10),
        ("N=64", 12),
        ("N=65536", 32),
    ] {
        const BATCHES: usize = 5;
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let scalars: Vec<BigUint> = (0..count).map(|_| BigUint::new_inout(&b, 4)).collect();
        let raw_batches: Vec<Vec<Fp12>> = (0..BATCHES)
            .map(|_| (0..count).map(|_| Fp12::witness(&c)).collect())
            .collect();
        let checked_batches: Vec<Vec<Gt>> = raw_batches
            .iter()
            .map(|raw| raw.iter().map(|r| Gt::checked(&c, r)).collect())
            .collect();
        let scalar_refs: Vec<&BigUint> = scalars.iter().collect();
        let batch_vecs: Vec<Vec<&Gt>> = checked_batches
            .iter()
            .map(|batch| batch.iter().collect())
            .collect();
        let batch_refs: Vec<&[&Gt]> = batch_vecs.iter().map(Vec::as_slice).collect();
        let outs = Gt::multi_pow_batch(&c, &scalar_refs, &batch_refs);
        assert_eq!(outs.len(), BATCHES);
        let expected: Vec<Fp12> = (0..BATCHES).map(|_| Fp12::witness(&c)).collect();
        for (out, exp) in outs.iter().zip(&expected) {
            out.value().assert_equal(&c, exp);
        }
        let trace = b.build();

        // ScalarSplit and Shl must be emitted once per shared scalar/bit, not 5x.
        let scalar_splits = trace
            .ops
            .iter()
            .filter(|o| o.kind == OpKind::Word(WordKind::ScalarSplit))
            .count();
        let shl_ops = trace
            .ops
            .iter()
            .filter(|o| o.kind == OpKind::Word(WordKind::Shl))
            .count();
        assert_eq!(scalar_splits, count, "{label}: shared scalar_split");
        assert!(
            shl_ops <= 128 * 2 * count,
            "{label}: shared shl ops ({shl_ops} <= {})",
            128 * 2 * count
        );

        let mut w = trace.new_witness_filler();
        let mut scalar_vals = Vec::with_capacity(count);
        for i in 0..count {
            let sv = scalars_pool[(i * 3 + count) % scalars_pool.len()];
            scalars[i].populate_limbs(&mut w, &sv.into_bigint().0);
            scalar_vals.push(sv);
        }
        let mut oracles = [Fq12::ONE; BATCHES];
        for (b_idx, raw) in raw_batches.iter().enumerate() {
            for i in 0..count {
                let bv = bases_pool[(i + b_idx * 2 + count) % bases_pool.len()];
                raw[i].populate(&mut w, bv);
                oracles[b_idx] *= bv.pow(scalar_vals[i].into_bigint());
            }
            expected[b_idx].populate(&mut w, oracles[b_idx]);
        }
        trace.populate_wire_witness(&mut w);
        for (b_idx, (out, &oracle)) in outs.iter().zip(&oracles).enumerate() {
            assert_eq!(out.value().read(&w), oracle, "{label} batch={b_idx}");
        }
        if count <= 10 {
            assert!(trace.satisfies(&w), "honest {label}");
        }

        let mut bad = w.clone();
        expected[BATCHES - 1].populate(&mut bad, oracles[BATCHES - 1] * prime);
        trace.populate_wire_witness(&mut bad);
        assert!(!trace.satisfies(&bad), "wrong output {label}");

        if count <= 10 {
            let mut bad_alias = w.clone();
            scalars[count - 1].populate_limbs(&mut bad_alias, &flock_bn254::SCALAR_MODULUS);
            trace.populate_wire_witness(&mut bad_alias);
            assert!(!trace.satisfies(&bad_alias), "noncanonical alias {label}");
        }
    }
}
