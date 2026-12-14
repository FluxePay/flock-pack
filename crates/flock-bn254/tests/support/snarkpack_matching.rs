use crate::{
    groth16::{Proof, VerificationKey},
    snarkpack::{
        native,
        transcript::{ConstrainedTranscript, NativeTranscript},
        trust::{self, TrustedBundle},
        wire::{self, Aggregate, G1, G2, Gt, Scalar},
    },
    trace::{BigUint, CircuitBuilder},
};
use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use serde_json::Value;
use snarkpack_native::Transcript;
#[path = "snarkpack_oracle.rs"]
mod oracle;

fn fixture(text: &str) -> (VerificationKey, Proof, Fr) {
    let v: Value = serde_json::from_str(text).unwrap();
    let f = |s: &Value| s.as_str().unwrap().parse::<Fq>().unwrap();
    let g1 = |p: &Value| G1Affine::new_unchecked(f(&p[0]), f(&p[1]));
    let g2 = |p: &Value| {
        G2Affine::new_unchecked(Fq2::new(f(&p[0]), f(&p[1])), Fq2::new(f(&p[2]), f(&p[3])))
    };
    (
        VerificationKey {
            alpha: g1(&v["alpha"]),
            beta: g2(&v["beta"]),
            gamma: g2(&v["gamma"]),
            delta: g2(&v["delta"]),
            k: vec![g1(&v["K"][0]), g1(&v["K"][1])],
        },
        Proof {
            a: g1(&v["A"]),
            b: g2(&v["B"]),
            c: g1(&v["C"]),
        },
        v["public"][0].as_str().unwrap().parse().unwrap(),
    )
}
fn ordinary() -> (VerificationKey, Proof, Fr) {
    fixture(include_str!("../../testdata/ordinary-1.json"))
}
fn srs() -> snarkpack_native::srs::GenericSRS<ark04_bn254::Bn254> {
    snarkpack_native::srs::setup_fake_srs(&mut rand08::rngs::OsRng, 16)
}
fn bundle(
    v: &VerificationKey,
    s: &snarkpack_native::srs::GenericSRS<ark04_bn254::Bn254>,
    n: usize,
) -> TrustedBundle {
    TrustedBundle::new(v, s, 16, n, trust::srs_digest(s, 16).unwrap()).unwrap()
}
fn leaf(v: &VerificationKey, p: &Proof, u: Fr) {
    assert_eq!(
        Bn254::pairing(p.a, p.b).0,
        Bn254::pairing(v.alpha, v.beta).0
            * Bn254::pairing((v.k[0] + v.k[1] * u).into_affine(), v.gamma).0
            * Bn254::pairing(p.c, v.delta).0
    );
    let p04 = ark04_groth16::Proof {
        a: native::g1(G1::from_value(p.a).unwrap()),
        b: native::g2(G2::from_value(p.b).unwrap()),
        c: native::g1(G1::from_value(p.c).unwrap()),
    };
    assert!(
        ark04_groth16::Groth16::<ark04_bn254::Bn254>::verify_proof(
            &ark04_groth16::prepare_verifying_key(&native::vk(v).unwrap()),
            &p04,
            &[native::scalar(Scalar::from_value(u))]
        )
        .unwrap()
    );
}
fn distinct(p: &Proof, n: usize) -> Vec<Proof> {
    (1..=n)
        .map(|i| {
            let a = Fr::from(i as u64);
            Proof {
                a: (p.a * a).into_affine(),
                b: (p.b * a.inverse().unwrap()).into_affine(),
                c: p.c,
            }
        })
        .collect()
}
fn native_recording(t: &TrustedBundle, p: &Aggregate, publics: &[u64]) -> NativeTranscript {
    let mut transcript = NativeTranscript::new(t, publics).unwrap();
    let flat = t.publics(publics).unwrap();
    let l = t.l();
    let input = if l == 0 {
        vec![Vec::new(); t.n()]
    } else {
        flat.chunks_exact(l)
            .map(|row| row.iter().copied().map(native::scalar).collect())
            .collect()
    };
    snarkpack_native::verify_aggregate_proof(
        &t.verifier,
        &ark04_groth16::prepare_verifying_key(&t.vk),
        &input,
        &native::import(p, t.n()).unwrap(),
        rand08::rngs::OsRng,
        &mut transcript,
    )
    .unwrap();
    transcript
}

#[test]
fn canonical_wire_and_cross_version_oracles() {
    assert!(Scalar::new(crate::SCALAR_MODULUS).is_err());
    assert!(Scalar::new([u64::MAX; 4]).is_err());
    assert!(G1::new([0; 9]).is_err());
    assert!(G2::new([0; 17]).is_err());
    assert!(Gt::new([0; 48]).is_err());
    assert!(Gt::from_value(Fq12::from(2u64)).is_err());
    for (a, b) in [
        (Fr::ZERO, Fr::ZERO),
        (Fr::ONE, Fr::ONE),
        (-Fr::ONE, Fr::from(19u64)),
    ] {
        let p = (G1Affine::generator() * a).into_affine();
        let q = (G2Affine::generator() * b).into_affine();
        let w = G1::from_value(p).unwrap();
        let z = G2::from_value(q).unwrap();
        assert_eq!(native::from_g1(native::g1(w)).unwrap(), w);
        assert_eq!(native::from_g2(native::g2(z)).unwrap(), z);
        let got = <ark04_bn254::Bn254 as ark04_ec::pairing::Pairing>::pairing(
            native::g1(w),
            native::g2(z),
        )
        .0;
        assert_eq!(
            oracle::gt(native::from_gt(got).unwrap().words()),
            Bn254::pairing(p, q).0
        );
    }
    let mut p = G1::from_value(G1Affine::generator()).unwrap().words();
    p[0] = 1;
    assert!(G1::new(p).is_err());
    p[0] = 0;
    p[1..5].copy_from_slice(&crate::BASE_MODULUS);
    assert!(G1::new(p).is_err());
    let s = srs();
    let (vk, _, _) = ordinary();
    let mut pin = trust::srs_digest(&s, 16).unwrap();
    pin[0] ^= 1;
    assert!(TrustedBundle::new(&vk, &s, 16, 2, pin).is_err());
    let r16 = oracle::srs(&s, 16);
    assert_eq!(r16, wire::bytes(&trust::srs_record(&s, 16).unwrap()));
    assert_eq!(
        oracle::hash(b"srs", &[r16.clone()], 32),
        trust::srs_digest(&s, 16).unwrap()
    );
    assert_ne!(
        *blake3::hash(&r16).as_bytes(),
        trust::srs_digest(&s, 16).unwrap()
    );
    let pin = trust::srs_digest(&s, 16).unwrap();
    assert_eq!(trust::decode_srs(&r16, 16, pin).unwrap(), s);
    for index in [0, 8, 24, 32, 40, 48, 56, 64, 128] {
        let mut bad = r16.clone();
        bad[index] ^= 1;
        assert!(
            trust::decode_srs(&bad, 16, pin).is_err(),
            "SRS alias {index}"
        );
    }
    let mut bad = r16.clone();
    bad.extend([0; 8]);
    assert!(trust::decode_srs(&bad, 16, pin).is_err());
    assert!(trust::decode_srs(&r16[..r16.len() - 8], 16, pin).is_err());
    assert!(trust::decode_srs(&r16, 8, pin).is_err());
    let mut bad = s.clone();
    bad.h_beta_powers[7] = bad.h_beta_powers[8];
    assert!(trust::srs_digest(&bad, 16).is_err());
    // A point on the twist outside G2 must fail subgroup admission.
    let mut found = false;
    for i in 1..100u64 {
        let x = Fq2::new(Fq::from(i), Fq::ONE);
        let rhs = x.square() * x
            + <ark_bn254::g2::Config as ark_ec::short_weierstrass::SWCurveConfig>::COEFF_B;
        if let Some(y) = rhs.sqrt() {
            let p = G2Affine::new_unchecked(x, y);
            if !p.is_in_correct_subgroup_assuming_on_curve() {
                assert!(G2::from_value(p).is_err());
                found = true;
                break;
            }
        }
    }
    assert!(found);
}

#[test]
fn constrained_chained_numeric_fixture() {
    let s = srs();
    let (vk, _, _) = ordinary();
    let t = bundle(&vk, &s, 2);
    let publics = [9, 0, 0, 0, 16, 0, 0, 0];
    let statement = oracle::statement(&vk, &s, 2, &publics);
    assert_eq!(statement, wire::bytes(&t.statement(&publics).unwrap()));
    let mut o = oracle::Oracle::new(statement.clone());
    let mut n = NativeTranscript::new(&t, &publics).unwrap();
    let b = CircuitBuilder::new();
    let mut c = ConstrainedTranscript::new(&b, &t);
    let input = BigUint::new_inout(&b, 4);
    let initial = c.state();
    let a = -Fr::ONE;
    o.append(b"c_inv", oracle::rec(2, &oracle::le(&a.into_bigint().0)));
    n.append_scalar(b"c_inv", &native::scalar(Scalar::from_value(a)));
    c.append_scalar(b"c_inv", &input);
    let mut derived = vec![];
    for label in [b"challenge_i".as_slice(), b"z-challenge", b"z-challenge"] {
        let expected = o.challenge(label);
        let actual = n.challenge_scalar(label);
        let output = c.challenge_scalar(label);
        let inverse = crate::snarkpack::scalar::inverse_witness(&b, &output);
        use ark04_ff::PrimeField as P04;
        assert_eq!(actual.into_bigint().0, expected.into_bigint().0);
        derived.push((output, inverse, expected, c.state()));
    }
    let public_wires = c.publics.clone();
    drop(c);
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    public_wires.populate_limbs(&mut w, &publics);
    input.populate_limbs(&mut w, &a.into_bigint().0);
    for (_, inverse, e, _) in &derived {
        inverse.populate_limbs(&mut w, &e.inverse().unwrap().into_bigint().0);
    }
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w));
    assert_eq!(
        oracle::le(&initial.iter().map(|&i| w[i]).collect::<Vec<_>>()),
        oracle::hash(b"hcom", &[statement], 32)
    );
    for (i, (value, inverse, e, state)) in derived.iter().enumerate() {
        assert_eq!(
            value.limbs.iter().map(|&j| w[j]).collect::<Vec<_>>(),
            e.into_bigint().0
        );
        assert_eq!(
            oracle::le(&state.iter().map(|&j| w[j]).collect::<Vec<_>>()),
            n.challenges()[i].xof[..32]
        );
        let mut wrong = w.clone();
        wrong[inverse.limbs[0]] ^= 1;
        trace.populate_wire_witness(&mut wrong);
        assert!(!trace.satisfies(&wrong));
        for &j in state {
            let mut wrong = w.clone();
            wrong[j] ^= 1;
            assert!(!trace.satisfies(&wrong));
        }
        assert_eq!(
            n.challenges()[i].preimage,
            serde_json::from_value::<Vec<u8>>(o.vectors[i]["preimage"].clone()).unwrap()
        );
    }
    // Actual constrained BLAKE3 and scalar rows checked above.
}

#[test]
fn real_aggregates_and_independent_numeric_vectors() {
    let s = srs();
    let (vk, p, u) = ordinary();
    for n in [2, 4, 8, 16] {
        let t = bundle(&vk, &s, n);
        let proofs = distinct(&p, n);
        for p in &proofs {
            leaf(&vk, p, u);
        }
        let publics = (0..n).flat_map(|_| u.into_bigint().0).collect::<Vec<_>>();
        let aggregate = native::aggregate(&t, &publics, &proofs).unwrap();
        native::verify(&t, &publics, &aggregate).unwrap();
        let bytes = aggregate.encode(n).unwrap();
        assert_eq!(bytes.len(), 3464 + 4192 * n.ilog2() as usize);
        let reloaded = Aggregate::decode(&bytes, n).unwrap();
        assert_eq!(reloaded, aggregate);
        native::verify(&t, &publics, &reloaded).unwrap();
        let mut o = oracle::Oracle::new(oracle::statement(&vk, &s, n, &publics));
        let coins = oracle::schedule(&mut o, &aggregate);
        let actual = native_recording(&t, &aggregate, &publics);
        assert_eq!(actual.challenges().len(), o.vectors.len());
        for (a, b) in actual.challenges().iter().zip(&o.vectors) {
            assert_eq!(
                a.preimage,
                serde_json::from_value::<Vec<u8>>(b["preimage"].clone()).unwrap()
            );
            assert_eq!(
                a.xof.to_vec(),
                serde_json::from_value::<Vec<u8>>(b["xof"].clone()).unwrap()
            );
            assert_eq!(
                a.scalar,
                serde_json::from_value::<[u64; 4]>(b["scalar"].clone()).unwrap()
            );
        }
        assert_eq!(
            actual
                .challenges()
                .iter()
                .map(|c| c.pending_count)
                .collect::<Vec<_>>(),
            [vec![2, 2], vec![9; n.ilog2() as usize], vec![4, 8]].concat()
        );
        oracle::exact(&vk, &s, &aggregate, &publics, &coins);
        if n == 2 {
            let wrong = bundle(&vk, &srs(), 2);
            assert!(native::verify(&wrong, &publics, &aggregate).is_err());
            for cut in [0, 1, bytes.len() - 1] {
                assert!(Aggregate::decode(&bytes[..cut], n).is_err());
            }
            let mut bad = bytes.clone();
            bad.push(0);
            assert!(Aggregate::decode(&bad, n).is_err());
            for index in [0, 8, 16, 24, 32, 40, 48, 56] {
                let mut bad = bytes.clone();
                bad[index] ^= 1;
                assert!(Aggregate::decode(&bad, n).is_err());
            }
            let mut bad = bytes.clone();
            bad[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(Aggregate::decode(&bad, n).is_err());
            assert!(Aggregate::decode(&bytes, 4).is_err());
            for j in 0..publics.len() {
                let mut bad = publics.clone();
                bad[j] ^= 1;
                assert!(native::verify(&t, &bad, &aggregate).is_err());
            }
            assert!(native::verify(&t, &publics[..publics.len() - 1], &aggregate).is_err());
            for field in 0..11 {
                let mut bad = aggregate.clone();
                let mutate1 = |p: G1| {
                    G1::from_value((oracle::g1(p.words()) + G1Affine::generator()).into_affine())
                        .unwrap()
                };
                let mutate2 = |p: G2| {
                    G2::from_value((oracle::g2(p.words()) + G2Affine::generator()).into_affine())
                        .unwrap()
                };
                match field {
                    0 => bad.a = mutate1(bad.a),
                    1 => bad.b = mutate2(bad.b),
                    2 => bad.c = mutate1(bad.c),
                    3 => bad.v1 = mutate2(bad.v1),
                    4 => bad.v2 = mutate2(bad.v2),
                    5 => bad.w1 = mutate1(bad.w1),
                    6 => bad.w2 = mutate1(bad.w2),
                    7 => bad.pi_v1 = mutate2(bad.pi_v1),
                    8 => bad.pi_v2 = mutate2(bad.pi_v2),
                    9 => bad.pi_w1 = mutate1(bad.pi_w1),
                    _ => bad.pi_w2 = mutate1(bad.pi_w2),
                };
                assert!(
                    native::verify(&t, &publics, &bad).is_err(),
                    "unbound field {field}"
                );
            }
        }
    }
    let (vk, p9, u9) = fixture(include_str!("../../testdata/shared-9.json"));
    let (vk16, p16, u16) = fixture(include_str!("../../testdata/shared-16.json"));
    assert_eq!(oracle::pg1(vk.alpha), oracle::pg1(vk16.alpha));
    assert_eq!(vk.k, vk16.k);
    let t = bundle(&vk, &s, 4);
    let proofs = [
        p9.clone(),
        p16.clone(),
        distinct(&p16, 2)[1].clone(),
        distinct(&p9, 2)[1].clone(),
    ];
    let inputs = [u9, u16, u16, u9];
    for (p, u) in proofs.iter().zip(inputs) {
        leaf(&vk, p, u);
    }
    let publics = inputs
        .iter()
        .flat_map(|s| s.into_bigint().0)
        .collect::<Vec<_>>();
    let p = native::aggregate(&t, &publics, &proofs).unwrap();
    native::verify(&t, &publics, &p).unwrap();
    let mut reordered = publics.clone();
    reordered[..4].copy_from_slice(&publics[4..8]);
    reordered[4..8].copy_from_slice(&publics[..4]);
    assert!(native::verify(&t, &reordered, &p).is_err());
    let mut o = oracle::Oracle::new(oracle::statement(&vk, &s, 4, &publics));
    let coins = oracle::schedule(&mut o, &p);
    oracle::exact(&vk, &s, &p, &publics, &coins);
    let actual = native_recording(&t, &p, &publics);
    for (a, b) in actual.challenges().iter().zip(&o.vectors) {
        assert_eq!(
            a.preimage,
            serde_json::from_value::<Vec<u8>>(b["preimage"].clone()).unwrap()
        );
    }
}

struct OldFirstCross {
    inner: NativeTranscript,
    skip: bool,
    first: bool,
    seed: ark04_bn254::Fr,
}
impl OldFirstCross {
    fn new(t: &TrustedBundle, p: &[u64]) -> Self {
        Self {
            inner: NativeTranscript::new(t, p).unwrap(),
            skip: false,
            first: true,
            seed: ark04_bn254::Fr::from(1u64),
        }
    }
}
macro_rules! old_append {
    ($name:ident,$ty:ty) => {
        fn $name(&mut self, l: &'static [u8], v: $ty) {
            if !self.skip {
                self.inner.$name(l, v);
            }
        }
    };
}
impl Transcript<ark04_bn254::Bn254> for OldFirstCross {
    old_append!(append_scalar, &ark04_bn254::Fr);
    old_append!(append_g1, &ark04_bn254::G1Affine);
    old_append!(append_g2, &ark04_bn254::G2Affine);
    old_append!(append_gt, &ark04_bn254::Fq12);
    old_append!(append_gt_pair, (&ark04_bn254::Fq12, &ark04_bn254::Fq12));
    fn challenge_scalar(&mut self, l: &'static [u8]) -> ark04_bn254::Fr {
        if l == b"challenge_i" && self.first {
            self.first = false;
            self.skip = false;
            return self.seed;
        }
        let v = self.inner.challenge_scalar(l);
        if l == b"first-challenge" {
            self.skip = true;
            self.seed = v;
        }
        v
    }
}
#[test]
fn complete_old_firstcross_adaptive_attack_and_new_rejection() {
    use ark04_ff::{Field as F04, PrimeField as P04};
    let s = srs();
    let (vk, original, u) = ordinary();
    let t = bundle(&vk, &s, 2);
    let publics = [9, 0, 0, 0, 9, 0, 0, 0];
    let proofs = distinct(&original, 2);
    for p in &proofs {
        leaf(&vk, p, u);
    }
    let inputs = vec![vec![ark04_bn254::Fr::from(9u64)]; 2];
    let ps = proofs
        .iter()
        .map(|p| ark04_groth16::Proof {
            a: native::g1(G1::from_value(p.a).unwrap()),
            b: native::g2(G2::from_value(p.b).unwrap()),
            c: native::g1(G1::from_value(p.c).unwrap()),
        })
        .collect::<Vec<_>>();
    let mut old = OldFirstCross::new(&t, &publics);
    let p = snarkpack_native::aggregate_proofs(&t.prover, &mut old, &ps).unwrap();
    let verify_old = |p: &snarkpack_native::AggregateProof<ark04_bn254::Bn254>| {
        snarkpack_native::verify_aggregate_proof(
            &t.verifier,
            &ark04_groth16::prepare_verifying_key(&t.vk),
            &inputs,
            p,
            rand08::rngs::OsRng,
            &mut OldFirstCross::new(&t, &publics),
        )
    };
    verify_old(&p).unwrap();
    let delta = <ark04_bn254::Bn254 as ark04_ec::pairing::Pairing>::pairing(
        native::g1(G1::from_value(G1Affine::generator()).unwrap()),
        native::g2(G2::from_value(G2Affine::generator()).unwrap()),
    )
    .0;
    let mutate = |p: &snarkpack_native::AggregateProof<ark04_bn254::Bn254>, x: ark04_bn254::Fr| {
        let mut p = p.clone();
        p.tmipp.gipa.comms_ab[0].0.0 *= delta;
        p.tmipp.gipa.comms_ab[0].1.0 *= delta.pow((-x.inverse().unwrap().square()).into_bigint());
        p
    };
    let bad = mutate(&p, old.seed);
    verify_old(&bad).unwrap();
    let oldcoins = old
        .inner
        .challenges()
        .iter()
        .map(|c| oracle::fr(c.scalar))
        .collect::<Vec<_>>();
    let oldcoins = [
        oldcoins[0],
        oldcoins[1],
        oldcoins[1],
        oldcoins[2],
        oldcoins[3],
    ];
    oracle::exact(
        &vk,
        &s,
        &native::export(&p, 2).unwrap(),
        &publics,
        &oldcoins,
    );
    oracle::exact(
        &vk,
        &s,
        &native::export(&bad, 2).unwrap(),
        &publics,
        &oldcoins,
    );
    assert!(native::verify(&t, &publics, &native::export(&bad, 2).unwrap()).is_err());
    let good = native::aggregate(&t, &publics, &proofs).unwrap();
    let transcript = native_recording(&t, &good, &publics);
    let x =
        ark04_bn254::Fr::from_bigint(ark04_ff::BigInt(transcript.challenges()[2].scalar)).unwrap();
    let bad = native::export(&mutate(&native::import(&good, 2).unwrap(), x), 2).unwrap();
    assert!(native::verify(&t, &publics, &bad).is_err());
    let mut o = oracle::Oracle::new(oracle::statement(&vk, &s, 2, &publics));
    let before = oracle::schedule(&mut o, &good)[2];
    let mut o = oracle::Oracle::new(oracle::statement(&vk, &s, 2, &publics));
    let after = oracle::schedule(&mut o, &bad)[2];
    assert_ne!(before, after);
}

#[test]
fn multi_pi_transcript_and_native_parity_zero_two_four() {
    let s = srs();
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let alpha_s = Fr::from(7u64);
    let beta_s = Fr::from(11u64);
    let gamma_s = Fr::from(13u64);
    let delta_s = Fr::from(17u64);
    let delta_inv = delta_s.inverse().unwrap();

    // Empty vk.k must be rejected cleanly.
    let bad_vk = VerificationKey {
        alpha: (g1 * alpha_s).into_affine(),
        beta: (g2 * beta_s).into_affine(),
        gamma: (g2 * gamma_s).into_affine(),
        delta: (g2 * delta_s).into_affine(),
        k: vec![],
    };
    let pin = trust::srs_digest(&s, 16).unwrap();
    assert!(TrustedBundle::new(&bad_vk, &s, 16, 2, pin).is_err());
    assert!(native::vk(&bad_vk).is_err());

    for l in [0usize, 2, 4] {
        let ic_s: Vec<Fr> = (0..=l).map(|j| Fr::from((19 + 5 * j) as u64)).collect();
        let vk = VerificationKey {
            alpha: (g1 * alpha_s).into_affine(),
            beta: (g2 * beta_s).into_affine(),
            gamma: (g2 * gamma_s).into_affine(),
            delta: (g2 * delta_s).into_affine(),
            k: ic_s.iter().map(|&x| (g1 * x).into_affine()).collect(),
        };
        let n = 4;
        let t = bundle(&vk, &s, n);
        assert_eq!(t.l(), l);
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
        let statement = oracle::statement(&vk, &s, n, &publics);
        assert_eq!(statement, wire::bytes(&t.statement(&publics).unwrap()));
        assert_eq!(statement.len(), 1584 + 88 * (l + 1) + 48 * n * l);

        let agg = native::aggregate(&t, &publics, &proofs).unwrap();
        native::verify(&t, &publics, &agg).unwrap();
        let mut o = oracle::Oracle::new(statement.clone());
        let coins = oracle::schedule(&mut o, &agg);
        oracle::exact(&vk, &s, &agg, &publics, &coins);
        let actual = native_recording(&t, &agg, &publics);
        assert_eq!(actual.challenges().len(), o.vectors.len());

        // ConstrainedTranscript matches NativeTranscript and Oracle for L >= 0.
        let b = CircuitBuilder::new();
        let mut c = ConstrainedTranscript::new(&b, &t);
        let initial = c.state();
        let challenge = c.challenge_scalar(b"r-random-fiatshamir");
        let public_wires = c.publics.clone();
        drop(c);
        let trace = b.build();
        assert_eq!(public_wires.limbs.len(), 4 * n * l);
        let mut w = trace.new_witness_filler();
        public_wires.populate_limbs(&mut w, &publics);
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w));
        assert_eq!(
            oracle::le(&initial.iter().map(|&i| w[i]).collect::<Vec<_>>()),
            oracle::hash(b"hcom", &[statement], 32)
        );
        let mut o2 = oracle::Oracle::new(wire::bytes(&t.statement(&publics).unwrap()));
        let exp_rho = o2.challenge(b"r-random-fiatshamir");
        assert_eq!(
            challenge.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>(),
            exp_rho.into_bigint().0
        );

        // Wrong publics rejected.
        if l == 0 {
            assert!(t.publics(&[0; 4]).is_err());
            assert!(native::verify(&t, &[0; 4], &agg).is_err());
        } else {
            let mut bad = publics.clone();
            bad[4 * l] ^= 1;
            assert!(native::verify(&t, &bad, &agg).is_err());
            let mut swapped = publics.clone();
            for word in 0..4 {
                swapped.swap(word, 4 + word);
            }
            assert!(native::verify(&t, &swapped, &agg).is_err());
        }
    }
}
