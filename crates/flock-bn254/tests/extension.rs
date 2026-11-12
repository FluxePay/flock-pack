use ark_bn254::{Fq, Fq2, Fq6, Fq12};
use ark_ff::{AdditiveGroup, Field, One};
use flock_bn254::{
    extension::{Context, Element, Fp2, Fp12},
    trace::CircuitBuilder,
};

#[test]
fn fused_fp2_shipping_semantics_and_cost() {
    use ark_ff::PrimeField;
    use flock_bn254::{backend::Geometry, trace::{FieldModulus, OpKind}, tables::Kind};
    use num_bigint::BigUint;
    let integer = |x: Fq| BigUint::from_bytes_le(&x.into_bigint().0.into_iter()
        .flat_map(u64::to_le_bytes).collect::<Vec<_>>());
    let p = BigUint::from_bytes_le(&flock_bn254::BASE_MODULUS.into_iter()
        .flat_map(u64::to_le_bytes).collect::<Vec<_>>());
    let mut costs = Vec::new();
    for reference in [false, true] {
        let builder = CircuitBuilder::new();
        let c = Context::new(&builder);
        let mut cases = Vec::new();
        let mut seed = 0x1638_92ab_75cd_4321u64;
        for i in 0..65 {
            let mut random = || {
                let bytes = (0..4).flat_map(|_| {
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    seed.to_le_bytes()
                }).collect::<Vec<_>>();
                Fq::from_le_bytes_mod_order(&bytes)
            };
            let (x, y) = match i {
                0 => (Fq2::ZERO, Fq2::ZERO),
                1 => (Fq2::ONE, Fq2::ONE),
                2 => (Fq2::new(-Fq::ONE, -Fq::ONE), Fq2::new(-Fq::ONE, -Fq::ONE)),
                3 => (Fq2::new(Fq::ZERO, -Fq::ONE), Fq2::new(Fq::ONE, -Fq::ONE)),
                _ => (Fq2::new(random(), random()), Fq2::new(random(), random())),
            };
            let a = Fp2::input(&c);
            let b = Fp2::input(&c);
            let out = if reference {
                let ac = a.c0.mul(&c, &b.c0);
                let bd = a.c1.mul(&c, &b.c1);
                Fp2 { c0: ac.sub(&c, &bd), c1: a.c0.add(&c, &a.c1)
                    .mul(&c, &b.c0.add(&c, &b.c1)).sub(&c, &ac).sub(&c, &bd) }
            } else { a.mul(&c, &b) };
            cases.push((a,b,out,x,y));
        }
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        for (a,b,_,x,y) in &cases { a.populate(&mut w,*x); b.populate(&mut w,*y); }
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w));
        for (_,_,out,x,y) in &cases {
            let got = out.read(&w);
            assert_eq!(got, *x * *y);
            let (a,b,c,d) = (integer(x.c0),integer(x.c1),integer(y.c0),integer(y.c1));
            assert_eq!(integer(got.c0), (&a*&c + &p*&p - &b*&d) % &p);
            assert_eq!(integer(got.c1), (&a*&d + &b*&c) % &p);
        }
        // Mutate each output limb of an independently allocated product.
        for wire in cases[64].2.wires() {
            let mut bad = w.clone(); bad[wire] ^= 1;
            assert!(!trace.satisfies(&bad));
        }
        let muls = trace.ops.iter().filter(|o| o.kind == OpKind::Field(FieldModulus::Base, Kind::Mul)).count();
        let geometry = Geometry::for_trace(&trace);
        costs.push((muls, trace.ops.len(), geometry.dense_words));
    }
    eprintln!("fused shipping actual={:?} frozen_reference={:?}; semantics=65 each; hostile=8 each", costs[0], costs[1]);
    assert!(costs[0].0 < costs[1].0, "generic Mul route count must decrease; fused kernel still charges three variable products");
    assert!(costs[0].1 < costs[1].1, "total operations must decrease");
    assert!(costs[0].2 < costs[1].2, "actual geometry D must decrease");
}
#[test]
fn extension_relations_match_native_and_bind_outputs() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let a = Fp12::input(&c);
    let d = Fp12::input(&c);
    let outputs = [
        a.mul(&c, &d),
        a.inverse(&c),
        a.frobenius(&c, 1),
        a.frobenius(&c, 2),
        a.frobenius(&c, 3),
    ];
    let circuit = b.build();
    let mut w = circuit.new_witness_filler();
    let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
    let x = Fq12::new(
        Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
        Fq6::new(q(17, 19), q(23, 29), q(31, 37)),
    );
    let y = x + Fq12::one();
    a.populate(&mut w, x);
    d.populate(&mut w, y);
    circuit.populate_wire_witness(&mut w);
    for (o, v) in outputs.iter().zip([
        x * y,
        x.inverse().unwrap(),
        x.frobenius_map(1),
        x.frobenius_map(2),
        x.frobenius_map(3),
    ]) {
        assert_eq!(o.read(&w), v);
    }
    assert!(circuit.satisfies(&w));
    let wire = outputs[0].wires()[0];
    w[wire] ^= 1;
    assert!(!circuit.satisfies(&w));
}

#[test]
fn fused_fp2_constants_and_exact_wire_sharing() {
    use flock_bn254::{extension::Fp, trace::{BigUint, OpKind, WordKind}};
    for invalid in [false,true] {
        let b=CircuitBuilder::new(); let c=Context::new(&b);
        let x=if invalid {
            Fp2 { c0: Fp(BigUint { limbs: flock_bn254::BASE_MODULUS.iter().map(|&x|b.add_constant_64(x)).collect() }),
                c1: Fp::constant(&c,Fq::ZERO) }
        } else { Fp2::constant(&c,Fq2::new(-Fq::ONE,Fq::ONE)) };
        let y=Fp2::constant(&c,Fq2::ONE); let out=x.mul(&c,&y);
        let trace=b.build();
        assert_eq!(trace.ops.iter().filter(|o|o.kind==OpKind::Fp2Mul).count(),usize::from(invalid));
        let mut w=trace.new_witness_filler(); trace.populate_wire_witness(&mut w);
        assert_eq!(trace.satisfies(&w),!invalid);
        if !invalid { assert_eq!(out.read(&w),Fq2::new(-Fq::ONE,Fq::ONE)); }
    }
    let b=CircuitBuilder::new(); let c=Context::new(&b);
    // Raw wires: fused output canonical status must not bless the inputs.
    let x=Fp2 { c0: Fp(BigUint::new_witness(&b,4)), c1: Fp(BigUint::new_witness(&b,4)) };
    let y=Fp2::input(&c); let z=Fp2::input(&c);
    // Exact input wires identify a product in either operand order; equal values do not.
    let a=x.mul(&c,&y); let d=x.mul(&c,&y); let e=y.mul(&c,&x); let f=x.mul(&c,&z);
    assert_eq!(a.wires(),d.wires()); assert_eq!(a.wires(),e.wires()); assert_ne!(a.wires(),f.wires());
    c.f.assert_canonical(&b,&x.c0.0);
    c.f.assert_canonical(&b,&a.c0.0);
    let trace=b.build();
    assert_eq!(trace.ops.iter().filter(|o|o.kind==OpKind::Fp2Mul).count(),2);
    assert_eq!(trace.ops.iter().filter(|o|o.kind==OpKind::Word(WordKind::RangeQ)).count(),5);
    let (u,v)=(Fq2::new(Fq::from(3u64),-Fq::from(5u64)),Fq2::new(-Fq::from(7u64),Fq::from(11u64)));
    let mut w=trace.new_witness_filler();
    x.populate(&mut w,u); y.populate(&mut w,v); z.populate(&mut w,v);
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w));
    assert_eq!((a.read(&w),f.read(&w)),(u*v,u*v));
    // The shared product has one producer; a forged output fails there.
    for wire in [a.wires()[0],a.wires()[4]] {
        let mut bad=w.clone(); bad[wire]^=1;
        assert!(!trace.satisfies(&bad));
    }
}

#[test]
fn fp2_nonresidue_is_one_exact_two_output_operation() {
    use ark_ff::PrimeField;
    use flock_bn254::{backend::Geometry, extension::Fp, tables::Kind, trace::{BigUint, FieldModulus, OpKind, WordKind}};
    // Input range checks are common to both lowerings.
    let mapped = |t: &flock_bn254::trace::Trace| t.ops.iter()
        .filter(|o| o.kind != OpKind::Word(WordKind::RangeQ)).count();
    let xi = Fq2::new(Fq::from(9u64), Fq::ONE);
    let mut seed = 0x5a17_93c4_0e2b_6d81u64;
    let mut random = || {
        let bytes = (0..4).flat_map(|_| {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            seed.to_le_bytes()
        }).collect::<Vec<_>>();
        Fq::from_le_bytes_mod_order(&bytes)
    };
    // Quotient extremes: (p-1, 0) gives q0=9; (0, p-1) gives q0=0; (p-1, p-1) gives q1=9.
    let mut values = vec![Fq2::ZERO, Fq2::ONE, Fq2::new(Fq::ZERO, Fq::ONE),
        Fq2::new(-Fq::ONE, Fq::ZERO), Fq2::new(Fq::ZERO, -Fq::ONE), Fq2::new(-Fq::ONE, -Fq::ONE),
        Fq2::new(Fq::ONE, -Fq::ONE), Fq2::new(-Fq::ONE, Fq::ONE)];
    for _ in 0..8 { values.push(Fq2::new(random(), random())); }
    let mut costs = Vec::new();
    for reference in [false, true] {
        let builder = CircuitBuilder::new();
        let c = Context::new(&builder);
        let cases = values.iter().map(|&x| {
            let input = Fp2::input(&c);
            let out = if reference {
                // Frozen ten-operation lowering: (9a-b) + (a+9b)u.
                let a = input.c0.double(&c).double(&c).double(&c).add(&c, &input.c0);
                let b = input.c1.double(&c).double(&c).double(&c).add(&c, &input.c1);
                Fp2 { c0: a.sub(&c, &input.c1), c1: b.add(&c, &input.c0) }
            } else { input.nonresidue(&c) };
            (input, out, x)
        }).collect::<Vec<_>>();
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        for (input, _, x) in &cases { input.populate(&mut w, *x); }
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w));
        for (_, out, x) in &cases { assert_eq!(out.read(&w), *x * xi); }
        for wire in cases[5].1.wires() {
            let mut bad = w.clone(); bad[wire] ^= 1;
            assert!(!trace.satisfies(&bad), "supplied output limb must be bound");
        }
        let linear = trace.ops.iter().filter(|o| matches!(o.kind,
            OpKind::Field(FieldModulus::Base, Kind::Add | Kind::Sub))).count();
        costs.push((mapped(&trace), linear, Geometry::for_trace(&trace).dense_words));
    }
    eprintln!("NONRESIDUE_COST calls={} shipping(ops,add_sub,D)={:?} ten_op_reference={:?}",
        values.len(), costs[0], costs[1]);
    assert_eq!(costs[1].0, 10 * values.len());
    assert_eq!(costs[0].0, values.len(), "one operation per distinct map");
    assert_eq!(costs[0].1, 0, "no separately reduced additions or subtractions");
    assert!(costs[0].2 < costs[1].2, "actual geometry D must decrease");

    // Exact wire identity shares; equal values on distinct wires do not.
    let b = CircuitBuilder::new(); let c = Context::new(&b);
    let x = Fp2::input(&c); let y = Fp2::input(&c);
    let (first, again, other) = (x.nonresidue(&c), x.nonresidue(&c), y.nonresidue(&c));
    assert_eq!(first.wires(), again.wires());
    assert_ne!(first.wires(), other.wires());
    let folded = Fp2::constant(&c, Fq2::new(-Fq::ONE, Fq::from(5u64))).nonresidue(&c);
    // Raw, noncanonical input: the fused relation itself must reject it.
    let raw = Fp2 { c0: Fp(BigUint::new_witness(&b, 4)), c1: Fp::constant(&c, Fq::ONE) };
    let raw_out = raw.nonresidue(&c);
    let trace = b.build();
    assert_eq!(mapped(&trace), 3, "x, y and the raw map; constants fold");
    let mut w = trace.new_witness_filler();
    x.populate(&mut w, Fq2::ONE); y.populate(&mut w, Fq2::ONE);
    raw.c0.0.populate_limbs(&mut w, &[1, 0, 0, 0]);
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w));
    assert_eq!(first.read(&w), other.read(&w));
    assert_eq!(folded.read(&w), Fq2::new(-Fq::ONE, Fq::from(5u64)) * xi);
    assert_eq!(raw_out.read(&w), Fq2::new(Fq::ONE, Fq::ONE) * xi);
    raw.c0.0.populate_limbs(&mut w, &flock_bn254::BASE_MODULUS);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w), "noncanonical input must be rejected");
}

#[test]
fn fp2_square_matches_native_and_binds_components() {
    let builder = CircuitBuilder::new();
    let ctx = Context::new(&builder);
    let input = Fp2::input(&ctx);
    let squared = <Fp2 as Element>::square(&input, &ctx);
    let trace = builder.build();
    let mut cases = vec![
        Fq2::ZERO,
        Fq2::ONE,
        Fq2::new(Fq::ZERO, Fq::ONE),
        Fq2::new(-Fq::ONE, -Fq::ONE),
        Fq2::new(-Fq::ONE, Fq::ONE),
    ];
    let mut seed = 0x1327_98ab_52cd_2341u64;
    for _ in 0..8 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let a = Fq::from(seed);
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        cases.push(Fq2::new(a, Fq::from(seed)));
    }
    for value in cases {
        let mut w = trace.new_witness_filler();
        input.populate(&mut w, value);
        trace.populate_wire_witness(&mut w);
        assert_eq!(squared.read(&w), value.square());
        assert!(trace.satisfies(&w));
        for wire in [squared.c0.wires()[0], squared.c1.wires()[0]] {
            let mut bad = w.clone();
            bad[wire] ^= 1;
            assert!(!trace.satisfies(&bad));
        }
    }
    let products = trace.ops.iter().filter(|op| op.kind ==
        flock_bn254::trace::OpKind::Field(flock_bn254::trace::FieldModulus::Base,
                                        flock_bn254::tables::Kind::Mul)).count();
    assert_eq!(products, 2, "Fp2 square budget: (a+b)(a-b), 2ab");
    let mut alias = trace.new_witness_filler();
    input.populate(&mut alias, Fq2::ZERO);
    input
        .c0
        .0
        .populate_limbs(&mut alias, &flock_bn254::BASE_MODULUS);
    trace.populate_wire_witness(&mut alias);
    assert!(!trace.satisfies(&alias));
}

#[test]
fn fp12_square_uses_two_fp6_products_and_binds_components() {
    let builder = CircuitBuilder::new();
    let ctx = Context::new(&builder);
    let input = Fp12::input(&ctx);
    let squared = <Fp12 as Element>::square(&input, &ctx);
    let trace = builder.build();
    let products = trace
        .ops
        .iter()
        .map(|op| {
            if op.kind == flock_bn254::trace::OpKind::Fp2Mul { 3 }
            else if op.kind == flock_bn254::trace::OpKind::Field(
                    flock_bn254::trace::FieldModulus::Base,
                    flock_bn254::tables::Kind::Mul,
                ) { 1 } else { 0 }
        })
        .sum::<usize>();
    let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
    let dense = Fq12::new(
        Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
        Fq6::new(q(17, 19), q(23, 29), q(31, 37)),
    );
    for value in [
        Fq12::ZERO,
        Fq12::ONE,
        -Fq12::ONE,
        Fq12::new(Fq6::ZERO, Fq6::ONE),
        dense,
        -dense,
    ] {
        let mut w = trace.new_witness_filler();
        input.populate(&mut w, value);
        trace.populate_wire_witness(&mut w);
        assert_eq!(squared.read(&w), value.square());
        assert!(trace.satisfies(&w));
        for wire in squared.wires().into_iter().step_by(4) {
            let mut bad = w.clone();
            bad[wire] ^= 1;
            assert!(!trace.satisfies(&bad));
        }
    }
    let mut alias = trace.new_witness_filler();
    input.populate(&mut alias, Fq12::ZERO);
    input
        .c1
        .c2
        .c1
        .0
        .populate_limbs(&mut alias, &flock_bn254::BASE_MODULUS);
    trace.populate_wire_witness(&mut alias);
    assert!(!trace.satisfies(&alias));
    assert_eq!(products, 36, "ordinary Fp12 square needs two Fp6 products");
}
