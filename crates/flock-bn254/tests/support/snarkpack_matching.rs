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
            k: [g1(&v["K"][0]), g1(&v["K"][1])],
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
fn save(name: &str, bytes: &[u8]) {
    if let Some(path) = std::env::var_os("MATCHING_ARTIFACT_DIR") {
        std::fs::write(std::path::Path::new(&path).join(name), bytes).unwrap();
    }
}
fn native_recording(t: &TrustedBundle, p: &Aggregate, publics: &[u64]) -> NativeTranscript {
    let mut transcript = NativeTranscript::new(t, publics).unwrap();
    let input = t
        .publics(publics)
        .unwrap()
        .into_iter()
        .map(|v| vec![native::scalar(v)])
        .collect::<Vec<_>>();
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
    let preimage = oracle::preimage(b"srs", &[r16.clone()]);
    assert_eq!(r16, wire::bytes(&trust::srs_record(&s, 16).unwrap()));
    assert_eq!(
        oracle::hash(b"srs", &[r16.clone()], 32),
        trust::srs_digest(&s, 16).unwrap()
    );
    assert_ne!(
        *blake3::hash(&r16).as_bytes(),
        trust::srs_digest(&s, 16).unwrap()
    );
    save("srs-wrapper-preimage.bin", &preimage);
    save(
        "srs-wrapper-digest.bin",
        &trust::srs_digest(&s, 16).unwrap(),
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
    save(
        "constrained-vectors.json",
        &serde_json::to_vec_pretty(&o.vectors).unwrap(),
    );
    // Actual constrained BLAKE3 and scalar rows checked above. Registered proof is a separate guarded test.
}

#[test]
fn real_aggregates_and_independent_numeric_vectors() {
    if let Some(path) = std::env::var_os("SNARKPACK_MATCHING_RELOAD") {
        let dir = std::path::PathBuf::from(path);
        let pin: [u8; 32] = serde_json::from_str(
            &std::env::var("SNARKPACK_MATCHING_PIN").expect("caller pin required"),
        )
        .unwrap();
        let s = trust::decode_srs(&std::fs::read(dir.join("srs.r16")).unwrap(), 16, pin).unwrap();
        let (vk, _, u) = ordinary();
        for n in [2, 4, 8, 16] {
            let publics = (0..n).flat_map(|_| u.into_bigint().0).collect::<Vec<_>>();
            let p = Aggregate::decode(&std::fs::read(dir.join(format!("n{n}.r14"))).unwrap(), n)
                .unwrap();
            native::verify(&bundle(&vk, &s, n), &publics, &p).unwrap();
            let mut o = oracle::Oracle::new(oracle::statement(&vk, &s, n, &publics));
            let coins = oracle::schedule(&mut o, &p);
            oracle::exact(&vk, &s, &p, &publics, &coins);
            println!("MATCHING_FRESH_RELOAD n={n}");
        }
        return;
    }
    let s = srs();
    let (vk, p, u) = ordinary();
    let scratch = Scratch::new();
    std::fs::write(scratch.0.join("srs.r16"), oracle::srs(&s, 16)).unwrap();
    let r16 = oracle::srs(&s, 16);
    save("aggregate-srs-r16.bin", &r16);
    save(
        "aggregate-srs-wrapper.bin",
        &oracle::preimage(b"srs", &[r16]),
    );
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
        std::fs::write(scratch.0.join(format!("n{n}.r14")), &bytes).unwrap();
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
        let residuals = oracle::exact(&vk, &s, &aggregate, &publics, &coins);
        save(&format!("n{n}-vectors.json"),&serde_json::to_vec_pretty(&serde_json::json!({"events":o.vectors,"polynomials_and_residuals":residuals,"publics":publics,"contract_sha256":"bf40cc2e522f81b5f1838e598787134561bd8c6d80e7949325eb50b871ac803f"})).unwrap());
        save(&format!("n{n}-aggregate.r14"), &bytes);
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
    let residuals = oracle::exact(&vk, &s, &p, &publics, &coins);
    save("mixed4-vectors.json",&serde_json::to_vec_pretty(&serde_json::json!({"events":o.vectors,"polynomials_and_residuals":residuals,"publics":publics})).unwrap());
    save("mixed4-aggregate.r14", &p.encode(4).unwrap());
    let actual = native_recording(&t, &p, &publics);
    for (a, b) in actual.challenges().iter().zip(&o.vectors) {
        assert_eq!(
            a.preimage,
            serde_json::from_value::<Vec<u8>>(b["preimage"].clone()).unwrap()
        );
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "snarkpack::matching_tests::real_aggregates_and_independent_numeric_vectors",
            "--nocapture",
        ])
        .env("SNARKPACK_MATCHING_RELOAD", &scratch.0)
        .env(
            "SNARKPACK_MATCHING_PIN",
            serde_json::to_string(&trust::srs_digest(&s, 16).unwrap()).unwrap(),
        )
        .spawn()
        .unwrap();
    let start = std::time::Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        if start.elapsed().as_secs() > 30 {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("fresh reload timeout");
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

struct Scratch(std::path::PathBuf);
impl Scratch {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static ID: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = std::env::temp_dir().join(format!(
                "matching-{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("scratch: {e}"),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn independent_full_width_reduction_boundaries() {
    let mut cases = vec![[0; 8], [u64::MAX; 8]];
    let mut r = [0; 8];
    r[..4].copy_from_slice(&crate::SCALAR_MODULUS);
    cases.push(r);
    r[0] -= 1;
    cases.push(r);
    for i in 0..8 {
        let mut a = [0; 8];
        a[i] = 1 << 63;
        cases.push(a);
    }
    let b = CircuitBuilder::new();
    let inputs = BigUint::new_inout(&b, 8);
    let reduced =
        crate::snarkpack::scalar::nonzero_from_words(&b, &inputs.limbs.clone().try_into().unwrap());
    let inverse = crate::snarkpack::scalar::inverse_witness(&b, &reduced);
    let trace = b.build();
    let mut vectors = vec![];
    for words in cases {
        let expected = oracle::reduce(&oracle::le(&words));
        let inv = oracle::fr(expected).inverse().unwrap().into_bigint().0;
        let mut w = trace.new_witness_filler();
        inputs.populate_limbs(&mut w, &words);
        inverse.populate_limbs(&mut w, &inv);
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w));
        assert_eq!(
            reduced.limbs.iter().map(|&j| w[j]).collect::<Vec<_>>(),
            expected
        );
        vectors.push(serde_json::json!({"raw":words,"nz":expected,"inverse":inv}));
        inverse.populate_limbs(&mut w, &[0; 4]);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
    save(
        "reduction-boundaries.json",
        &serde_json::to_vec_pretty(&vectors).unwrap(),
    );
}

#[test]
fn registered_hash_fixture() {
    use crate::backend::{CompiledTrace, Geometry};
    use flock_core::pcs::{PcsParams, ligerito::LigeritoProfile};
    let s = srs();
    let (vk, _, _) = ordinary();
    let t = bundle(&vk, &s, 2);
    let publics = [9, 0, 0, 0, 16, 0, 0, 0];
    let mut oracle = oracle::Oracle::new(oracle::statement(&vk, &s, 2, &publics));
    oracle.append(b"c_inv", oracle::rec(2, &oracle::le(&[19, 0, 0, 0])));
    let expected = oracle.challenge(b"challenge_i");
    let b = CircuitBuilder::new();
    let mut transcript = ConstrainedTranscript::new(&b, &t);
    let inputs = transcript.publics.clone();
    let scalar = BigUint::new_inout(&b, 4);
    transcript.append_scalar(b"c_inv", &scalar);
    let result = transcript.challenge_scalar(b"challenge_i");
    let inverse = crate::snarkpack::scalar::inverse_witness(&b, &result);
    let expected_wires = BigUint::new_inout(&b, 4);
    for (&a, &v) in result.limbs.iter().zip(&expected_wires.limbs) {
        b.assert_eq("expected challenge", a, v);
    }
    drop(transcript);
    let trace = b.build();
    let geometry = Geometry::for_trace(&trace);
    let m = geometry.committed_words.ilog2() as usize + 7;
    let lanes = geometry.dense_words.div_ceil(geometry.committed_words / 64);
    let params = PcsParams {
        m,
        log_inv_rate: 1,
        log_batch_size: 6,
        profile: LigeritoProfile::Fast,
        num_lanes: (lanes < 64).then_some(lanes),
        merkle_hash: Default::default(),
    };
    params
        .ligerito_prover_config()
        .expect("registered PCS before matrices");
    let variable = 24u64
        .checked_mul((geometry.padded_bits / 8) as u64)
        .unwrap()
        .checked_add(512 * geometry.committed_words as u64)
        .unwrap()
        .checked_add(1024 * geometry.copy_cells as u64)
        .unwrap()
        .checked_add(8u64 << 30)
        .unwrap();
    let required = variable.checked_mul(6).unwrap().div_ceil(5) + (8u64 << 30);
    let available = std::fs::read_to_string("/proc/meminfo")
        .unwrap()
        .lines()
        .find_map(|l| {
            l.strip_prefix("MemAvailable:")
                .map(|s| s.split_whitespace().next().unwrap().parse::<u64>().unwrap() * 1024)
        })
        .unwrap();
    println!(
        "MATCHING_HASH_PREFLIGHT m={m} D={} Q={} variable={variable} required={required} available={available}",
        geometry.dense_words, geometry.committed_words
    );
    assert!(available >= required, "parent primitive resource envelope");
    let c = CompiledTrace::new(trace);
    let expected_words = expected.into_bigint().0;
    let w = c.populate_witness(|w| {
        inputs.populate_limbs(w, &publics);
        scalar.populate_limbs(w, &[19, 0, 0, 0]);
        expected_wires.populate_limbs(w, &expected_words);
        inverse.populate_limbs(w, &expected.inverse().unwrap().into_bigint().0);
    });
    assert!(c.check(&w));
    let proof = c.prove(&w);
    let full_public = [publics.to_vec(), vec![19, 0, 0, 0], expected_words.to_vec()].concat();
    assert!(c.verify(&proof, &full_public));
    for i in [0, 7, 8, 12, 15] {
        let mut bad = full_public.clone();
        bad[i] ^= 1;
        assert!(!c.verify(&proof, &bad));
    }
    let mut bad = proof.clone();
    let len = bad.len();
    bad[len / 2] ^= 1;
    assert!(!c.verify(&bad, &full_public));
    save("registered-hash-srs.r16", &oracle::srs(&s, 16));
    save(
        "registered-hash-caller-pin.json",
        &serde_json::to_vec_pretty(&t.digest()).unwrap(),
    );
    save("registered-hash-proof.bin", &proof);
    save(
        "registered-hash-public.json",
        &serde_json::to_vec_pretty(&full_public).unwrap(),
    );
    save(
        "registered-hash-vectors.json",
        &serde_json::to_vec_pretty(&oracle.vectors).unwrap(),
    );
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
    let old_residuals = oracle::exact(
        &vk,
        &s,
        &native::export(&bad, 2).unwrap(),
        &publics,
        &oldcoins,
    );
    save(
        "adaptive-old-exact-residuals.json",
        &serde_json::to_vec_pretty(&old_residuals).unwrap(),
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
    save("adaptive-new-mutant.r14", &bad.encode(2).unwrap());
    save(
        "adaptive-old-mutant.r14",
        &native::export(&mutate(&p, old.seed), 2)
            .unwrap()
            .encode(2)
            .unwrap(),
    );
}

#[test]
fn exact_terminal_cancellation_control() {
    let delta = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let mut residuals = [Fq12::ONE; 10];
    residuals[6] = delta;
    residuals[7] = delta.inverse().unwrap();
    assert_eq!(residuals.iter().copied().product::<Fq12>(), Fq12::ONE);
    assert!(!residuals.iter().all(|r| *r == Fq12::ONE));
    save(
        "terminal-cancellation.json",
        &serde_json::to_vec_pretty(
            &residuals
                .into_iter()
                .map(oracle::gt_words)
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    );
}
