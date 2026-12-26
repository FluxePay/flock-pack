
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    groth16::{BatchVerifierCircuit, Proof, VerificationKey, VerifierCircuit},
    trace::CircuitBuilder,
};
use std::str::FromStr;
fn decode(s: &str) -> (VerificationKey, Proof, Fr) {
    let j: serde_json::Value = serde_json::from_str(s).unwrap();
    let canonical = |v: &serde_json::Value, modulus: [u64; 4]| {
        let raw = num_bigint::BigUint::from_str(v.as_str().unwrap()).unwrap();
        let bound = num_bigint::BigUint::from_bytes_le(
            &modulus
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        assert!(raw < bound, "noncanonical raw field encoding");
    };
    let fp = |v: &serde_json::Value| {
        canonical(v, flock_bn254::BASE_MODULUS);
        Fq::from_str(v.as_str().unwrap()).unwrap()
    };
    let g1 = |v: &serde_json::Value| G1Affine::new_unchecked(fp(&v[0]), fp(&v[1]));
    let g2 = |v: &serde_json::Value| {
        G2Affine::new_unchecked(
            Fq2::new(fp(&v[0]), fp(&v[1])),
            Fq2::new(fp(&v[2]), fp(&v[3])),
        )
    };
    canonical(&j["public"][0], flock_bn254::SCALAR_MODULUS);
    (
        VerificationKey {
            alpha: g1(&j["alpha"]),
            beta: g2(&j["beta"]),
            gamma: g2(&j["gamma"]),
            delta: g2(&j["delta"]),
            k: vec![g1(&j["K"][0]), g1(&j["K"][1])],
        },
        Proof {
            a: g1(&j["A"]),
            b: g2(&j["B"]),
            c: g1(&j["C"]),
        },
        Fr::from_str(j["public"][0].as_str().unwrap()).unwrap(),
    )
}
fn fixture() -> (VerificationKey, Proof, Fr) {
    decode(include_str!("../testdata/ordinary-1.json"))
}
fn native(v: &VerificationKey, p: &Proof, xs: &[Fr]) -> bool {
    let g1_ok = |p: G1Affine| {
        p.is_on_curve()
            && p.is_in_correct_subgroup_assuming_on_curve()
            && (!p.infinity || (p.x == Fq::ZERO && p.y == Fq::ZERO))
    };
    let g2_ok = |p: G2Affine| {
        p.is_on_curve()
            && p.is_in_correct_subgroup_assuming_on_curve()
            && (!p.infinity || (p.x == Fq2::ZERO && p.y == Fq2::ZERO))
    };
    if v.k.is_empty() || xs.len() + 1 != v.k.len() {
        return false;
    }
    if !std::iter::once(v.alpha)
        .chain(v.k.iter().copied())
        .chain([p.a, p.c])
        .all(g1_ok)
        || ![v.beta, v.gamma, v.delta, p.b].into_iter().all(g2_ok)
    {
        return false;
    }
    let mut l = v.k[0].into_group();
    for (&ic, &x) in v.k[1..].iter().zip(xs) {
        l += ic * x;
    }
    let l = l.into_affine();
    Bn254::multi_pairing([p.a, l, p.c], [p.b, -v.gamma, -v.delta])
        == Bn254::pairing(v.alpha, v.beta)
}
#[test]
fn complete_original_relation_and_attacks() {
    let (v, p, x) = fixture();
    let b = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&b, &v);
    let trace = b.build();
    assert_eq!(trace.public.len(), 4);
    assert!(native(&v, &p, &[x]));
    let mut variant = p.clone();
    variant.a = (p.a * Fr::from(2u32)).into_affine();
    variant.b = (p.b * Fr::from(2u32).inverse().unwrap()).into_affine();
    let mut cases = vec![
        (p.clone(), x, true),
        (variant, x, true),
        (p.clone(), x + Fr::ONE, false),
    ];
    let bad = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    for i in 0..9 {
        let mut q = p.clone();
        match i {
            0 => q.a = -q.a,
            1 => q.b = -q.b,
            2 => q.c = -q.c,
            3 => q.a = G1Affine::new_unchecked(Fq::ONE, Fq::ONE),
            4 => q.b = bad,
            5 => q.b = G2Affine::new_unchecked(Fq2::ONE, Fq2::ONE),
            6 => q.a = G1Affine::identity(),
            7 => q.b = G2Affine::identity(),
            _ => q.c = G1Affine::identity(),
        };
        cases.push((q, x, false));
    }
    for (i, (p, x, valid)) in cases.into_iter().enumerate() {
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &p, &[x]);
        trace.populate_wire_witness(&mut w);
        assert_eq!(trace.satisfies(&w), valid, "case {i}");
        println!("CASE {i} valid={valid}");
    }
    for scalar in [true, false] {
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &p, &[x]);
        if scalar {
            let mut alias = flock_bn254::SCALAR_MODULUS;
            alias[0] += 9;
            io.scalars[0].populate_limbs(&mut w, &alias);
        } else {
            io.a.x.0.populate_limbs(&mut w, &flock_bn254::BASE_MODULUS);
        }
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
}
#[test]
fn shared_key_two_statements() {
    let (v, p, x) = decode(include_str!("../testdata/shared-9.json"));
    let (v2, p2, x2) = decode(include_str!("../testdata/shared-16.json"));
    assert_eq!(v.k, v2.k);
    assert_eq!(v.alpha, v2.alpha);
    assert_eq!([v.beta, v.gamma, v.delta], [v2.beta, v2.gamma, v2.delta]);
    let b = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&b, &v);
    let trace = b.build();
    for (p, x, ok) in [
        (&p, x, true),
        (&p2, x2, true),
        (&p, x2, false),
        (&p2, x, false),
    ] {
        assert_eq!(native(&v, p, &[x]), ok);
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, p, &[x]);
        trace.populate_wire_witness(&mut w);
        assert_eq!(trace.satisfies(&w), ok);
    }
}
#[test]
fn complete_relation_accepts_paired_infinity() {
    let g = G1Affine::generator();
    let h = G2Affine::generator();
    let v = VerificationKey {
        alpha: g,
        beta: h,
        gamma: h,
        delta: h,
        k: vec![G1Affine::identity(); 2],
    };
    let b = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&b, &v);
    let trace = b.build();
    let p = Proof {
        a: G1Affine::identity(),
        b: G2Affine::identity(),
        c: -g,
    };
    assert!(native(&v, &p, &[Fr::ZERO]));
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &p, &[Fr::ZERO]);
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w));
}

#[test]
fn batch_rejects_empty() {
    let (vk, _, _) = fixture();
    assert!(
        std::panic::catch_unwind(|| {
            BatchVerifierCircuit::synthesize(&CircuitBuilder::new(), &vk, 0);
        })
        .is_err(),
        "batch must reject zero proofs"
    );
}

fn diverse_proofs(vk: &VerificationKey, proof: &Proof, scalar: Fr, count: usize) -> Vec<Proof> {
    (0..count)
        .map(|i| {
            let r = Fr::from((i + 1) as u64);
            let variant = Proof {
                a: (proof.a * r).into_affine(),
                b: (proof.b * r.inverse().unwrap()).into_affine(),
                c: proof.c,
            };
            assert!(native(vk, &variant, &[scalar]));
            if i > 0 {
                assert_ne!(variant.a, proof.a);
            }
            variant
        })
        .collect()
}

fn public_words(scalars: &[Fr]) -> Vec<u64> {
    scalars.iter().flat_map(|x| x.into_bigint().0).collect()
}

#[test]
fn batch_lengths_order_and_nonfinal_rejection() {
    let (vk, proof, scalar) = fixture();
    let builder = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&builder, &vk, 2);
    let trace = builder.build();
    assert_eq!(trace.public.len(), 8);
    assert!(trace.public.windows(2).all(|w| w[0] < w[1]));
    let proofs = diverse_proofs(&vk, &proof, scalar, 2);
    let scalars = [scalar; 2];
    for (ps, xs) in [
        (&proofs[..1], &scalars[..]),
        (&proofs[..], &scalars[..1]),
        (&proofs[..0], &scalars[..0]),
    ] {
        let mut w = trace.new_witness_filler();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| io.populate(&mut w, ps, xs)))
                .is_err()
        );
    }
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &proofs, &scalars);
    trace.populate_wire_witness(&mut w);
    assert_eq!(
        trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>(),
        public_words(&scalars)
    );
    let mut bad = proofs.clone();
    bad[0].a = -bad[0].a;
    assert!(!native(&vk, &bad[0], &[scalar]));
    assert!(native(&vk, &bad[1], &[scalar]));
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &bad, &scalars);
    trace.populate_wire_witness(&mut w);
    assert!(
        !trace.satisfies(&w),
        "non-final invalid proof must fail actual assertion tables"
    );
}

#[test]
fn batch_shared_fixture_order_and_rejection() {
    let (vk, p9, x9) = decode(include_str!("../testdata/shared-9.json"));
    let (vk16, p16, x16) = decode(include_str!("../testdata/shared-16.json"));
    assert_eq!(vk.k, vk16.k);
    assert_eq!(vk.alpha, vk16.alpha);
    assert_eq!(
        [vk.beta, vk.gamma, vk.delta],
        [vk16.beta, vk16.gamma, vk16.delta]
    );
    assert!(native(&vk, &p9, &[x9]) && native(&vk, &p16, &[x16]));
    let builder = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&builder, &vk, 2);
    let trace = builder.build();
    let proofs = [p9, p16];
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &proofs, &[x9, x16]);
    trace.populate_wire_witness(&mut w);
    assert_eq!(
        trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>(),
        vec![9, 0, 0, 0, 16, 0, 0, 0]
    );
    io.populate(&mut w, &proofs, &[x16, x9]);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
}

#[test]
fn batch_rejects_nonfinal_subgroup_infinity_and_scalar_aliases() {
    let (vk, proof, scalar) = fixture();
    let builder = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&builder, &vk, 2);
    let trace = builder.build();
    let proofs = diverse_proofs(&vk, &proof, scalar, 2);
    let bad_subgroup = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    for bad_b in [
        bad_subgroup,
        G2Affine::identity(),
        G2Affine::new_unchecked(Fq2::ONE, Fq2::ONE),
    ] {
        let mut bad = proofs.clone();
        bad[0].b = bad_b;
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &bad, &[scalar; 2]);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
    for instance in 0..2 {
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &proofs, &[scalar; 2]);
        let mut alias = flock_bn254::SCALAR_MODULUS;
        alias[0] += 9;
        for (word, value) in alias.into_iter().enumerate() {
            w[trace.public[4 * instance + word]] = value;
        }
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
}

#[test]
fn weighted_geometry_before_matrices() {
    use flock_bn254::trace::{FieldModulus, OpKind};
    let (vk, _, _) = fixture();
    let b = CircuitBuilder::new();
    BatchVerifierCircuit::synthesize(&b, &vk, 2);
    let geometry = flock_bn254::backend::Geometry::for_trace(&b.build());
    // The scalar lowering (bounded multiply-accumulate rows and Fr additions) must not move
    // the padded width to the next power of two, which would double the padded domain.
    let scalar_width = geometry
        .tables
        .iter()
        .filter(|t| {
            matches!(
                t.kind,
                OpKind::WeightedMac | OpKind::Field(FieldModulus::Scalar, _)
            )
        })
        .map(|t| t.width)
        .sum::<usize>();
    assert_eq!(
        geometry.width_sum.next_power_of_two(),
        (geometry.width_sum - scalar_width).next_power_of_two(),
        "scalar lowering crosses padded table boundary"
    );
    // Capacity of 2^14 rows by a padded width of 2^20 bits.
    assert!(
        geometry.padded_bits <= 1 << 34,
        "weighted B2 padded domain {} exceeds 2^34 bits",
        geometry.padded_bits
    );
}

fn native_transcript(v: &VerificationKey, ps: &[Proof], xs: &[Fr], omit_a: bool) -> Vec<u8> {
    fn fq(words: &mut Vec<u64>, value: Fq) {
        words.extend(value.into_bigint().0);
    }
    fn g1(words: &mut Vec<u64>, p: G1Affine) {
        words.push(u64::from(p.infinity));
        fq(words, if p.infinity { Fq::ZERO } else { p.x });
        fq(words, if p.infinity { Fq::ZERO } else { p.y });
    }
    fn g2(words: &mut Vec<u64>, p: G2Affine) {
        words.push(u64::from(p.infinity));
        for value in [p.x.c0, p.x.c1, p.y.c0, p.y.c1] {
            fq(words, if p.infinity { Fq::ZERO } else { value });
        }
    }
    assert_eq!(ps.len(), xs.len());
    let mut words = Vec::new();
    g1(&mut words, v.alpha);
    for p in [v.beta, v.gamma, v.delta] {
        g2(&mut words, p);
    }
    for &p in &v.k {
        g1(&mut words, p);
    }
    words.push(ps.len() as u64);
    let l = v.k.len() - 1;
    assert_eq!(xs.len(), ps.len() * l);
    for (p, chunk) in ps.iter().zip(xs.chunks(l.max(1))) {
        if !omit_a {
            g1(&mut words, p.a);
        }
        g2(&mut words, p.b);
        g1(&mut words, p.c);
        if l > 0 {
            for x in chunk {
                words.extend(x.into_bigint().0);
            }
        }
    }
    let mut bytes = 22u64.to_le_bytes().to_vec();
    bytes.extend(b"ordinary-bn254-groth16");
    bytes.extend([0, 0]);
    bytes.extend(words.into_iter().flat_map(u64::to_le_bytes));
    bytes
}
fn native_weights(v: &VerificationKey, ps: &[Proof], xs: &[Fr], omit_a: bool) -> Vec<Fr> {
    let bytes = native_transcript(v, ps, xs, omit_a);
    let mut output = vec![0; 16 * ps.len()];
    blake3::Hasher::new()
        .update(&bytes)
        .finalize_xof()
        .fill(&mut output);
    output
        .chunks_exact(16)
        .map(|s| Fr::from_le_bytes_mod_order(s) + Fr::ONE)
        .collect()
}
fn weighted_native(v: &VerificationKey, ps: &[Proof], xs: &[Fr], weights: &[Fr]) -> bool {
    let mut left = Vec::new();
    let mut right = Vec::new();
    let l = v.k.len() - 1;
    for ((p, chunk), rho) in ps.iter().zip(xs.chunks(l.max(1))).zip(weights) {
        let mut input = v.k[0].into_group();
        if l > 0 {
            for (&ic, &x) in v.k[1..].iter().zip(chunk) {
                input += ic * x;
            }
        }
        left.extend([
            (p.a * rho).into_affine(),
            (input * rho).into_affine(),
            (p.c * rho).into_affine(),
            (v.alpha * rho).into_affine(),
        ]);
        right.extend([p.b, -v.gamma, -v.delta, -v.beta]);
    }
    Bn254::multi_pairing(left, right).0 == ark_bn254::Fq12::ONE
}
fn production_rejects(v: &VerificationKey, ps: &[Proof], xs: &[Fr]) {
    let b = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&b, v, ps.len());
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, ps, xs);
    trace.populate_wire_witness(&mut w);
    // Recomputed downstream advice: rejection comes from actual assertion matrices.
    assert!(!trace.satisfies(&w));
}
#[test]
fn weighted_cancellation() {
    let (v, p, x) = fixture();
    let q = G1Affine::generator();
    assert_ne!(Bn254::pairing(q, p.b).0, ark_bn254::Fq12::ONE);
    let mut ps = vec![p.clone(), p.clone()];
    ps[0].a = (p.a + q).into_affine();
    ps[1].a = (p.a - q).into_affine();
    assert!(ps.iter().all(|p| !native(&v, p, &[x])));
    assert!(weighted_native(&v, &ps, &[x; 2], &[Fr::ONE; 2]));
    let rho = native_weights(&v, &ps, &[x; 2], false);
    assert!(!weighted_native(&v, &ps, &[x; 2], &rho));
    production_rejects(&v, &ps, &[x; 2]);
}
#[test]
fn weighted_adaptive_omission() {
    let (v, p, x) = fixture();
    let mut ps = vec![p.clone(), p.clone()];
    let old = native_weights(&v, &ps, &[x; 2], true);
    let q = G1Affine::generator();
    ps[0].a = (p.a + q).into_affine();
    ps[1].a = (p.a - q * (old[0] * old[1].inverse().unwrap())).into_affine();
    assert!(ps.iter().all(|p| !native(&v, p, &[x])));
    assert_eq!(old, native_weights(&v, &ps, &[x; 2], true));
    assert!(weighted_native(&v, &ps, &[x; 2], &old));
    let fresh = native_weights(&v, &ps, &[x; 2], false);
    assert_ne!(old, fresh);
    assert!(!weighted_native(&v, &ps, &[x; 2], &fresh));
    production_rejects(&v, &ps, &[x; 2]);
}
#[test]
fn weighted_transcript_full_binding_and_positions() {
    use flock_bn254::{
        tables::Kind,
        trace::{FieldModulus, OpKind},
    };
    let (v, p, x) = fixture();
    let ps = diverse_proofs(&v, &p, x, 3);
    let xs = [x; 3];
    let b = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&b, &v, 3);
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &ps, &xs);
    trace.populate_wire_witness(&mut w);
    let actual = trace
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::Field(FieldModulus::Scalar, Kind::Add))
        .take(3)
        .map(|o| {
            let bytes = o
                .outputs
                .iter()
                .flat_map(|&i| w[i].to_le_bytes())
                .collect::<Vec<_>>();
            Fr::from_le_bytes_mod_order(&bytes)
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, native_weights(&v, &ps, &xs, false));
    assert_eq!(native_transcript(&v, &ps, &xs, false).len(), 664 + 312 * 3);
    for bad_index in 0..3 {
        let mut bad = ps.clone();
        bad[bad_index].a = -bad[bad_index].a;
        assert!(!native(&v, &bad[bad_index], &[x]));
        io.populate(&mut w, &bad, &xs);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w), "invalid index {bad_index}");
    }
    let original = native_transcript(&v, &ps, &xs, false);
    let mut reordered = ps.clone();
    reordered.swap(0, 1);
    assert_ne!(original, native_transcript(&v, &reordered, &xs, false));
    let mut key = v.clone();
    key.k[0] = (key.k[0] + G1Affine::generator()).into_affine();
    assert_ne!(original, native_transcript(&key, &ps, &xs, false));
    assert_ne!(original, native_transcript(&v, &ps[..2], &xs[..2], false));
    for i in 0..xs.len() * 4 {
        let mut bytes = original.clone();
        let offset = 664 + (i / 4) * 312 + 280 + (i % 4) * 8;
        bytes[offset] ^= 1;
        assert_ne!(blake3::hash(&original), blake3::hash(&bytes));
    }
}
#[test]
fn weighted_raw_canonical_oracle() {
    for (key, modulus) in [
        ("A", flock_bn254::BASE_MODULUS),
        ("public", flock_bn254::SCALAR_MODULUS),
    ] {
        let mut j: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/ordinary-1.json")).unwrap();
        let bound = num_bigint::BigUint::from_bytes_le(
            &modulus
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        j[key][0] = serde_json::json!(bound.to_string());
        assert!(std::panic::catch_unwind(|| decode(&j.to_string())).is_err());
    }
    let (v, mut p, x) = fixture();
    p.a.infinity = true;
    assert!(!native(&v, &p, &[x]));
    let b = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&b, &v, 2);
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| io.populate(
            &mut w,
            &[p.clone(), p],
            &[x; 2]
        )))
        .is_err()
    );
}

#[test]
fn weighted_proof_key_count_and_coordinate_controls() {
    let (v, p, x) = fixture();
    let b = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&b, &v, 2);
    let trace = b.build();
    let subgroup_bad = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    for attack in 0..8 {
        let mut bad = p.clone();
        match attack {
            0 => bad.a = G1Affine::new_unchecked(Fq::ONE, Fq::ONE),
            1 => bad.a = G1Affine::identity(),
            2 => bad.b = G2Affine::identity(),
            3 => bad.c = G1Affine::identity(),
            4 => bad.c = G1Affine::new_unchecked(Fq::ONE, Fq::ONE),
            5 => bad.b = G2Affine::new_unchecked(Fq2::ONE, Fq2::ONE),
            6 => bad.b = subgroup_bad,
            _ => bad.c = -bad.c,
        }
        assert!(!native(&v, &bad, &[x]));
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &[p.clone(), bad], &[x; 2]);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w), "attack {attack}");
    }
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &[p.clone(), p.clone()], &[x; 2]);
    let coordinate = trace
        .ops
        .iter()
        .find(|o| o.kind == flock_bn254::trace::OpKind::Word(flock_bn254::trace::WordKind::RangeQ))
        .unwrap();
    for (&wire, value) in coordinate.inputs.iter().zip(flock_bn254::BASE_MODULUS) {
        w[wire] = value;
    }
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
    let mut wrong_key = v.clone();
    wrong_key.k[0] = (wrong_key.k[0] + G1Affine::generator()).into_affine();
    assert!(!native(&wrong_key, &p, &[x]));
    production_rejects(&wrong_key, &[p.clone(), p], &[x; 2]);
    for count in [0, usize::MAX] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                BatchVerifierCircuit::synthesize(&CircuitBuilder::new(), &v, count)
            }))
            .is_err()
        );
    }
    let mut bad_key = v;
    bad_key.beta = subgroup_bad;
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            BatchVerifierCircuit::synthesize(&CircuitBuilder::new(), &bad_key, 2)
        }))
        .is_err()
    );
}

fn synthetic_groth16_instance(l: usize, count: usize) -> (VerificationKey, Vec<Proof>, Vec<Fr>) {
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let alpha_s = Fr::from(7u64);
    let beta_s = Fr::from(11u64);
    let gamma_s = Fr::from(13u64);
    let delta_s = Fr::from(17u64);
    let delta_inv = delta_s.inverse().unwrap();
    let ic_s: Vec<Fr> = (0..=l).map(|j| Fr::from((19 + 5 * j) as u64)).collect();
    let vk = VerificationKey {
        alpha: (g1 * alpha_s).into_affine(),
        beta: (g2 * beta_s).into_affine(),
        gamma: (g2 * gamma_s).into_affine(),
        delta: (g2 * delta_s).into_affine(),
        k: ic_s.iter().map(|&s| (g1 * s).into_affine()).collect(),
    };
    let mut proofs = Vec::with_capacity(count);
    let mut scalars = Vec::with_capacity(count * l);
    for i in 0..count {
        let a_s = Fr::from((23 + 7 * i) as u64);
        let b_s = Fr::from((29 + 11 * i) as u64);
        let mut l_s = ic_s[0];
        for j in 0..l {
            let u = Fr::from(((i + 1) * (j + 3) + 100) as u64);
            scalars.push(u);
            l_s += ic_s[j + 1] * u;
        }
        let c_s = (a_s * b_s - alpha_s * beta_s - l_s * gamma_s) * delta_inv;
        proofs.push(Proof {
            a: (g1 * a_s).into_affine(),
            b: (g2 * b_s).into_affine(),
            c: (g1 * c_s).into_affine(),
        });
    }
    (vk, proofs, scalars)
}

#[test]
fn groth16_empty_k_rejected_and_multi_pi_zero_two_four() {
    let (mut bad_vk, _, _) = fixture();
    bad_vk.k.clear();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            VerifierCircuit::synthesize(&CircuitBuilder::new(), &bad_vk)
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            BatchVerifierCircuit::synthesize(&CircuitBuilder::new(), &bad_vk, 2)
        }))
        .is_err()
    );

    for l in [0usize, 2, 4] {
        // Singleton VerifierCircuit
        let (vk, proofs, scalars) = synthetic_groth16_instance(l, 1);
        assert!(native(&vk, &proofs[0], &scalars));
        let b = CircuitBuilder::new();
        let io = VerifierCircuit::synthesize(&b, &vk);
        let trace = b.build();
        assert_eq!(trace.public.len(), 4 * l);
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &proofs[0], &scalars);
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w), "singleton l={l}");

        if l > 0 {
            let mut bad_scalars = scalars.clone();
            bad_scalars[l - 1] += Fr::ONE;
            io.populate(&mut w, &proofs[0], &bad_scalars);
            trace.populate_wire_witness(&mut w);
            assert!(!trace.satisfies(&w), "singleton wrong PI l={l}");
        }

        // BatchVerifierCircuit (count = 2)
        let (vk, proofs, scalars) = synthetic_groth16_instance(l, 2);
        let b = CircuitBuilder::new();
        let batch = BatchVerifierCircuit::synthesize(&b, &vk, 2);
        let trace = b.build();
        assert_eq!(trace.public.len(), 4 * 2 * l);
        let mut w = trace.new_witness_filler();
        batch.populate(&mut w, &proofs, &scalars);
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w), "batch l={l}");

        let mut bad_proof = proofs.clone();
        bad_proof[1].a = -bad_proof[1].a;
        batch.populate(&mut w, &bad_proof, &scalars);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w), "batch bad proof l={l}");

        if l > 0 {
            for idx in 0..scalars.len() {
                let mut bad_scalars = scalars.clone();
                bad_scalars[idx] += Fr::ONE;
                batch.populate(&mut w, &proofs, &bad_scalars);
                trace.populate_wire_witness(&mut w);
                assert!(!trace.satisfies(&w), "batch wrong PI l={l} idx={idx}");
            }
        }
    }
}
