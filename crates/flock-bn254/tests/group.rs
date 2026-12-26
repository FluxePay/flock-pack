
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Config, Fq, Fq2, Fr, G1Affine, G2Affine, g2};
use ark_ec::{AffineRepr, CurveConfig, CurveGroup, bn::BnConfig, short_weierstrass::SWCurveConfig};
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

/// Twist points with their r-torsion membership from the plain scalar oracle [r]P = O.
fn twist_samples() -> Vec<(G2Affine, bool)> {
    use num_bigint::BigUint as Integer;
    let integer = |limbs: &[u64]| {
        Integer::from_bytes_le(
            &limbs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let off = (0u64..)
        .filter_map(|i| G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false))
        .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        .take(3)
        .collect::<Vec<_>>();
    let order = integer(g2::Config::COFACTOR) * integer(Fr::MODULUS.as_ref());
    // [r]P has order dividing the cofactor; [h r / 10069]P has order 10069.
    let cofactor_torsion = off[0].mul_bigint(Fr::MODULUS).into_affine();
    let small = off[1]
        .mul_bigint((order / 10069u32).to_u64_digits())
        .into_affine();
    assert!(!cofactor_torsion.is_zero() && !small.is_zero());
    assert!(small.mul_bigint([10069u64]).into_affine().is_zero());
    let g = G2Affine::generator();
    let s = Fr::from_le_bytes_mod_order(blake3::hash(b"subgroup sample").as_bytes());
    let mut points = vec![
        g,
        G2Affine::identity(),
        -g,
        (g * s).into_affine(),
        cofactor_torsion,
        small,
        (g.into_group() + small).into_affine(),
    ];
    points.extend(off);
    points
        .into_iter()
        .map(|p| (p, p.mul_bigint(Fr::MODULUS).into_affine().is_zero()))
        .collect()
}

/// The circuit's psi: conjugate both coordinates, then scale by the twist Frobenius constants.
fn native_psi(p: G2Affine) -> G2Affine {
    if p.is_zero() {
        return p;
    }
    let (mut x, mut y) = (p.x, p.y);
    x.conjugate_in_place();
    y.conjugate_in_place();
    G2Affine::new_unchecked(x * Config::TWIST_MUL_BY_Q_X, y * Config::TWIST_MUL_BY_Q_Y)
}

#[test]
fn g2_subgroup_criterion_is_exact_for_the_circuit_psi() {
    use num_bigint::{BigInt, BigUint as Integer};
    let integer = |limbs: &[u64]| {
        Integer::from_bytes_le(
            &limbs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let u = Integer::from(Config::X[0]);
    let q = integer(Fq::MODULUS.as_ref());
    let r = integer(Fr::MODULUS.as_ref());
    let t = &q + Integer::from(1u32) - &r;
    assert_eq!(t, Integer::from(6u32) * &u * &u + Integer::from(1u32));
    let h = integer(g2::Config::COFACTOR);
    assert_eq!(h, Integer::from(2u32) * &q - &r);
    // psi² − t·psi + q = 0 on every twist point and psi = [q mod r] = [6u²] on G2.
    let samples = twist_samples();
    for &(p, _) in &samples {
        let lhs = native_psi(native_psi(p)).into_group()
            - native_psi(p).mul_bigint(t.to_u64_digits())
            + p.mul_bigint(q.to_u64_digits());
        assert!(lhs.into_affine().is_zero());
        assert!(
            p.mul_bigint((&h * &r).to_u64_digits())
                .into_affine()
                .is_zero()
        );
    }
    let g = G2Affine::generator();
    assert_eq!(
        native_psi(g),
        g.mul_bigint((&q % &r).to_u64_digits()).into_affine()
    );
    // f(X) = (u+1) + uX + uX² − 2uX³ reduced modulo X² − tX + q is aX + b.
    let (u, q, r, t, h) = (
        BigInt::from(u),
        BigInt::from(q),
        BigInt::from(r),
        BigInt::from(t),
        BigInt::from(h),
    );
    let (one, two) = (BigInt::from(1u32), BigInt::from(2u32));
    let mut f = [&u + &one, u.clone(), u.clone(), -(&two * &u)];
    for d in [3, 2] {
        let c = std::mem::take(&mut f[d]);
        f[d - 1] += &c * &t;
        f[d - 2] -= &c * &q;
    }
    let (b, a) = (f[0].clone(), f[1].clone());
    let lambda = &q % &r;
    let on_g2 =
        &u + &one + &u * &lambda + &u * &lambda * &lambda - &two * &u * &lambda * &lambda * &lambda;
    assert_eq!(on_g2 % &r, BigInt::ZERO, "f(psi) vanishes on G2");
    assert_ne!(&b % &q, BigInt::ZERO, "f(psi) is separable");
    let degree = &b * &b + &a * &b * &t + &a * &a * &q;
    let gcd = |mut x: BigInt, mut y: BigInt| {
        while y != BigInt::ZERO {
            (x, y) = (y.clone(), x % y);
        }
        x
    };
    assert_eq!(gcd(degree, &h * &r), r, "kernel in E'(Fq2) is exactly G2");
    // The criterion itself, evaluated natively.
    for (p, in_g2) in samples {
        let up = p.mul_bigint(Config::X);
        let psi_u = native_psi(up.into_affine());
        let lhs = up + p + psi_u + native_psi(psi_u);
        let rhs = native_psi(native_psi(native_psi((up + up).into_affine())));
        assert_eq!(lhs.into_affine() == rhs, in_g2, "{p}");
    }
}

#[test]
fn g2_admission_accepts_exactly_the_r_torsion() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let point = Point::<Fp2>::input(&c);
    point.assert_g2(&c);
    let mut trace = b.build();
    let samples = twist_samples();
    assert!(samples.iter().any(|s| s.1) && samples.iter().any(|s| !s.1));
    for &(p, in_g2) in &samples {
        let mut w = trace.new_witness_filler();
        let (x, y) = if p.is_zero() {
            (Fq2::ZERO, Fq2::ZERO)
        } else {
            (p.x, p.y)
        };
        point.populate(&mut w, x, y);
        trace.populate_wire_witness(&mut w);
        assert_eq!(trace.satisfies(&w), in_g2, "{p}");
    }
    // The criterion ends with the sixteen limb equalities lhs = psi³([2u]Q). Forging the
    // right side to equal the left side passes them but fails the retained producers.
    let tail = trace.ops.len() - 16;
    assert!(
        trace.ops[tail..]
            .iter()
            .all(|op| op.kind == OpKind::Word(WordKind::AssertEq))
    );
    let (off, _) = samples.iter().find(|s| !s.1).unwrap();
    let mut w = trace.new_witness_filler();
    point.populate(&mut w, off.x, off.y);
    trace.populate_wire_witness(&mut w);
    for op in &trace.ops[tail..] {
        w[op.inputs[1]] = w[op.inputs[0]];
    }
    let producers = trace.ops[..tail]
        .iter()
        .filter(|op| {
            trace.ops[tail..]
                .iter()
                .any(|e| op.outputs.contains(&e.inputs[1]))
        })
        .count();
    assert_eq!(producers, 2, "psi³ products of x and y");
    assert!(!trace.satisfies(&w));
    let equalities = trace.ops.split_off(tail);
    let mut only = trace;
    only.ops = equalities;
    assert!(
        only.satisfies(&w),
        "forged right side passes the equalities"
    );
}

#[test]
fn g2_admission_costs_less_than_the_six_u_squared_criterion() {
    use flock_bn254::backend::Geometry;
    let cost = |shipping: bool| {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let point = Point::<Fp2>::input(&c);
        if shipping {
            point.assert_g2(&c);
        } else {
            // [6u²]Q = psi(Q), 6u² = q − r as two little-endian limbs.
            point.assert_curve(&c, g2::Config::COEFF_B);
            let a = point.mul_constant(&c, &[17887900258952609094, 8020209761171036667]);
            let b = point.psi(&c);
            a.x.assert_equal(&c, &b.x);
            a.y.assert_equal(&c, &b.y);
        }
        let trace = b.build();
        let products = trace
            .ops
            .iter()
            .filter(|op| op.kind == OpKind::Fp2Mul)
            .count();
        (
            products,
            trace.ops.len(),
            Geometry::for_trace(&trace).dense_words,
        )
    };
    let (shipping, reference) = (cost(true), cost(false));
    println!(
        "G2_ADMISSION (fp2_products, operations, dense_words) shipping={shipping:?} six_u_squared={reference:?}"
    );
    assert!(shipping.0 < reference.0 && shipping.1 < reference.1 && shipping.2 < reference.2);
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

#[test]
fn multi_scalar_mul_boundaries_aliases_and_cost() {
    let g = G1Affine::generator();
    let bases_pool = [
        G1Affine::identity(),
        g,
        -g,
        (g * Fr::from(7u64)).into_affine(),
        (g * Fr::from(13u64)).into_affine(),
        (g * Fr::from(29u64)).into_affine(),
    ];
    let scalars_pool = [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2u64).pow([253]),
        Fr::from(0x1234_5678_9abc_def0u64),
        Fr::from(99u64),
    ];

    for count in [0usize, 1, 2, 3, 4, 5, 8] {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let bases: Vec<Point<Fp>> = (0..count)
            .map(|_| {
                let p = Point::<Fp>::input(&c);
                p.assert_g1(&c);
                p
            })
            .collect();
        let scalars: Vec<BigUint> = (0..count).map(|_| BigUint::new_inout(&b, 4)).collect();
        let out = Point::multi_scalar_mul(&c, &bases, &scalars);
        let expected = Point::<Fp>::input(&c);
        out.x.assert_equal(&c, &expected.x);
        out.y.assert_equal(&c, &expected.y);
        let trace = b.build();

        let mut w = trace.new_witness_filler();
        let mut acc = ark_bn254::G1Projective::ZERO;
        for i in 0..count {
            let p = bases_pool[(i + count) % bases_pool.len()];
            let s = scalars_pool[(i * 3 + count) % scalars_pool.len()];
            bases[i].populate(&mut w, if p.infinity { Fq::ZERO } else { p.x }, if p.infinity { Fq::ZERO } else { p.y });
            scalars[i].populate_limbs(&mut w, &s.into_bigint().0);
            acc += p * s;
        }
        let acc = acc.into_affine();
        let (ex, ey) = if acc.infinity {
            (Fq::ZERO, Fq::ZERO)
        } else {
            (acc.x, acc.y)
        };
        expected.populate(&mut w, ex, ey);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.read(&w), (ex, ey), "count={count}");
        assert!(trace.satisfies(&w), "honest count={count}");

        if count > 0 {
            let mut bad = w.clone();
            let wrong = (acc + g).into_affine();
            expected.populate(
                &mut bad,
                if wrong.infinity { Fq::ZERO } else { wrong.x },
                if wrong.infinity { Fq::ZERO } else { wrong.y },
            );
            trace.populate_wire_witness(&mut bad);
            assert!(!trace.satisfies(&bad), "wrong output count={count}");

            for alias in [
                flock_bn254::SCALAR_MODULUS,
                [0, 0, 0, 1 << 63],
                [u64::MAX; 4],
            ] {
                let mut bad = trace.new_witness_filler();
                for i in 0..count {
                    bases[i].populate(&mut bad, Fq::ZERO, Fq::ZERO);
                    scalars[i].populate_limbs(
                        &mut bad,
                        if i == count - 1 { &alias } else { &[0; 4] },
                    );
                }
                expected.populate(&mut bad, Fq::ZERO, Fq::ZERO);
                trace.populate_wire_witness(&mut bad);
                assert!(!trace.satisfies(&bad), "alias count={count}");
            }
        }
    }

    // Also test exact cancellation P + (-P) = O via multi_scalar_mul.
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let p0 = Point::<Fp>::input(&c);
        let p1 = Point::<Fp>::input(&c);
        let s0 = BigUint::new_inout(&b, 4);
        let s1 = BigUint::new_inout(&b, 4);
        let out = Point::multi_scalar_mul(&c, &[p0.clone(), p1.clone()], &[s0.clone(), s1.clone()]);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        p0.populate(&mut w, g.x, g.y);
        p1.populate(&mut w, g.x, g.y);
        s0.populate_limbs(&mut w, &Fr::from(5u64).into_bigint().0);
        s1.populate_limbs(&mut w, &(-Fr::from(5u64)).into_bigint().0);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.read(&w), (Fq::ZERO, Fq::ZERO));
    }

    // Verify 8-base MSM shares doublings vs 8 separate mul_scalar calls.
    let inv_count = |multi: bool| {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let bases: Vec<Point<Fp>> = (0..8).map(|_| Point::<Fp>::input(&c)).collect();
        let scalars: Vec<BigUint> = (0..8).map(|_| BigUint::new_witness(&b, 4)).collect();
        if multi {
            let _ = Point::multi_scalar_mul(&c, &bases, &scalars);
        } else {
            let mut acc = bases[0].mul_scalar(&c, &scalars[0]);
            for i in 1..8 {
                acc = acc.add(&c, &bases[i].mul_scalar(&c, &scalars[i]));
            }
        }
        b.build()
            .ops
            .iter()
            .filter(|o| o.kind == OpKind::InverseFq)
            .count()
    };
    let (seq_inv, multi_inv) = (inv_count(false), inv_count(true));
    println!("G1_MSM_8 seq_inverses={seq_inv} multi_inverses={multi_inv}");
    assert!(multi_inv * 2 < seq_inv);
}

#[test]
fn multi_scalar_mul_32_bases_and_double_2torsion_infinity() {
    let g = G1Affine::generator();
    let bases_pool = [
        G1Affine::identity(),
        g,
        -g,
        (g * Fr::from(7u64)).into_affine(),
        (g * Fr::from(13u64)).into_affine(),
        (g * Fr::from(29u64)).into_affine(),
    ];
    let scalars_pool = [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2u64).pow([253]),
        Fr::from(0x1234_5678_9abc_def0u64),
        Fr::from(99u64),
    ];

    // 1. N=65,536 (k=16 => 2*k=32 G1 bases, 8x4 Select16 chunking width).
    const COUNT: usize = 32;
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let bases: Vec<Point<Fp>> = (0..COUNT)
            .map(|_| {
                let p = Point::<Fp>::input(&c);
                p.assert_g1(&c);
                p
            })
            .collect();
        let scalars: Vec<BigUint> = (0..COUNT).map(|_| BigUint::new_inout(&b, 4)).collect();
        let out = Point::multi_scalar_mul(&c, &bases, &scalars);
        let expected = Point::<Fp>::input(&c);
        out.x.assert_equal(&c, &expected.x);
        out.y.assert_equal(&c, &expected.y);
        let trace = b.build();

        let mut w = trace.new_witness_filler();
        let mut acc = ark_bn254::G1Projective::ZERO;
        for i in 0..COUNT {
            let p = bases_pool[i % bases_pool.len()];
            let s = scalars_pool[(i * 3 + 1) % scalars_pool.len()];
            bases[i].populate(
                &mut w,
                if p.infinity { Fq::ZERO } else { p.x },
                if p.infinity { Fq::ZERO } else { p.y },
            );
            scalars[i].populate_limbs(&mut w, &s.into_bigint().0);
            acc += p * s;
        }
        let acc = acc.into_affine();
        let (ex, ey) = if acc.infinity {
            (Fq::ZERO, Fq::ZERO)
        } else {
            (acc.x, acc.y)
        };
        expected.populate(&mut w, ex, ey);
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.read(&w), (ex, ey));
        assert!(trace.satisfies(&w), "honest count=32");

        let mut bad = w.clone();
        let wrong = (acc + g).into_affine();
        expected.populate(
            &mut bad,
            if wrong.infinity { Fq::ZERO } else { wrong.x },
            if wrong.infinity { Fq::ZERO } else { wrong.y },
        );
        trace.populate_wire_witness(&mut bad);
        assert!(!trace.satisfies(&bad), "wrong output count=32");

        let mut bad_alias = w.clone();
        scalars[COUNT - 1].populate_limbs(&mut bad_alias, &flock_bn254::SCALAR_MODULUS);
        trace.populate_wire_witness(&mut bad_alias);
        assert!(!trace.satisfies(&bad_alias), "noncanonical alias count=32");
    }

    // 2. Explicit Point::double test on O = (0, 0), y == 0 2-torsion, and finite points.
    {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let p1 = Point::<Fp>::input(&c);
        let d1 = p1.double(&c);
        let p2 = Point::<Fp2>::input(&c);
        let d2 = p2.double(&c);
        let trace = b.build();

        let g2_doubled = (g.into_group() + g).into_affine();
        for ((x, y), (ex, ey)) in [
            ((Fq::ZERO, Fq::ZERO), (Fq::ZERO, Fq::ZERO)),
            ((Fq::ONE, Fq::ZERO), (Fq::ZERO, Fq::ZERO)),
            ((Fq::from(7u64), Fq::ZERO), (Fq::ZERO, Fq::ZERO)),
            ((g.x, g.y), (g2_doubled.x, g2_doubled.y)),
        ] {
            let mut w = trace.new_witness_filler();
            p1.populate(&mut w, x, y);
            p2.populate(&mut w, Fq2::ZERO, Fq2::ZERO);
            trace.populate_wire_witness(&mut w);
            assert_eq!(d1.read(&w), (ex, ey), "Fp double ({x}, {y})");
            assert_eq!(d2.read(&w), (Fq2::ZERO, Fq2::ZERO), "Fp2 double O");
            assert!(trace.satisfies(&w));
        }

        let h = G2Affine::generator();
        let h2_doubled = (h.into_group() + h).into_affine();
        for ((x, y), (ex, ey)) in [
            ((Fq2::ZERO, Fq2::ZERO), (Fq2::ZERO, Fq2::ZERO)),
            ((Fq2::ONE, Fq2::ZERO), (Fq2::ZERO, Fq2::ZERO)),
            ((h.x, h.y), (h2_doubled.x, h2_doubled.y)),
        ] {
            let mut w = trace.new_witness_filler();
            p1.populate(&mut w, Fq::ZERO, Fq::ZERO);
            p2.populate(&mut w, x, y);
            trace.populate_wire_witness(&mut w);
            assert_eq!(d2.read(&w), (ex, ey), "Fp2 double ({x}, {y})");
            assert!(trace.satisfies(&w));
        }
    }
}
