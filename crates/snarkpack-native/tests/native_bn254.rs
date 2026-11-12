use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{Field, PrimeField};
use ark_groth16::{prepare_verifying_key, Groth16, Proof, VerifyingKey};
use rand::rngs::OsRng;
use serde_json::Value;
use snarkpack::{aggregate_proofs, verify_aggregate_proof, Transcript};

fn scalar<F: PrimeField>(s: &str) -> F {
    assert!(
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0')),
        "canonical decimal required"
    );
    let n: num_bigint::BigUint = s.parse().expect("integer");
    assert!(
        n < num_bigint::BigUint::from_bytes_le(&ark_ff::BigInteger::to_bytes_le(&F::MODULUS)),
        "integer out of field range"
    );
    F::from_bigint(n.try_into().ok().expect("integer width")).expect("canonical field integer")
}

fn g1(v: &Value) -> G1Affine {
    assert_eq!(v.as_array().expect("G1 coordinates").len(), 2);
    let x = scalar::<Fq>(v[0].as_str().unwrap());
    let y = scalar::<Fq>(v[1].as_str().unwrap());
    let p = G1Affine::new_unchecked(x, y);
    assert!(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve());
    p
}

fn g2(v: &Value) -> G2Affine {
    assert_eq!(v.as_array().expect("G2 coordinates").len(), 4);
    let f = |i| scalar::<Fq>(v[i].as_str().unwrap());
    let p = G2Affine::new_unchecked(Fq2::new(f(0), f(1)), Fq2::new(f(2), f(3)));
    assert!(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve());
    p
}

fn fixture() -> (VerifyingKey<Bn254>, Proof<Bn254>, Vec<Fr>) {
    let v: Value = serde_json::from_str(include_str!("data/ordinary-1.json")).unwrap();
    let vk = VerifyingKey {
        alpha_g1: g1(&v["alpha"]),
        beta_g2: g2(&v["beta"]),
        gamma_g2: g2(&v["gamma"]),
        delta_g2: g2(&v["delta"]),
        gamma_abc_g1: v["K"].as_array().unwrap().iter().map(g1).collect(),
    };
    let p = Proof {
        a: g1(&v["A"]),
        b: g2(&v["B"]),
        c: g1(&v["C"]),
    };
    let inputs = v["public"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| scalar(x.as_str().unwrap()))
        .collect();
    (vk, p, inputs)
}

fn distinct(p: &Proof<Bn254>, n: usize) -> Vec<Proof<Bn254>> {
    use rayon::prelude::*;
    (1..=n)
        .into_par_iter()
        .map(|i| {
            let s = Fr::from(i as u64);
            Proof {
                a: p.a.mul_bigint(s.into_bigint()).into_affine(),
                b: p.b
                    .mul_bigint(s.inverse().unwrap().into_bigint())
                    .into_affine(),
                c: p.c,
            }
        })
        .collect()
}

#[test]
fn original_native_batches() {
    let (vk, p, inputs) = fixture();
    assert_eq!(inputs, vec![Fr::from(9u64)]);
    let pvk = prepare_verifying_key(&vk);
    assert!(Groth16::<Bn254>::verify_proof(&pvk, &p, &inputs).unwrap());
    let srs = snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut OsRng, 16);
    for n in [2, 4, 8, 16] {
        let proofs = distinct(&p, n);
        for p in &proofs {
            assert!(Groth16::<Bn254>::verify_proof(&pvk, p, &inputs).unwrap());
        }
        for pair in proofs.windows(2) {
            assert_ne!(pair[0].a, pair[1].a);
        }
        let publics = vec![inputs.clone(); n];
        let (ps, vs) = srs.specialize(n);
        let mut pt = context(&vk, &vs, &publics);
        let proof = aggregate_proofs(&ps, &mut pt, &proofs).unwrap();
        let mut vt = context(&vk, &vs, &publics);
        verify_aggregate_proof(&vs, &pvk, &publics, &proof, OsRng, &mut vt).unwrap();
        println!("NATIVE_BN254_OK n={n} ordinary_verified={n}");
    }
}

use ark_bn254::Fq12;
use ark_ec::pairing::Pairing;
use ark_ff::{One, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use snarkpack::{
    srs::{GenericSRS, VerifierSRS},
    AggregateProof,
};

#[derive(Clone)]
struct Recording {
    inner: snarkpack::MerlinTranscript<Bn254>,
    events: Vec<(bool, &'static [u8], Vec<u8>)>,
    r_one: bool,
}
impl Recording {
    fn new() -> Self {
        Self {
            inner: snarkpack::new_merlin_transcript(b"test aggregation"),
            events: vec![],
            r_one: false,
        }
    }
}
impl Recording {
    fn append_context<S: CanonicalSerialize>(&mut self, label: &'static [u8], value: &S) {
        self.events.push((false, label, encoded(value)));
        self.inner.append_context(label, value);
    }
}
impl Transcript<Bn254> for Recording {
    fn append_scalar(&mut self, label: &'static [u8], value: &Fr) {
        self.append_context(label, value);
    }
    fn append_g1(&mut self, label: &'static [u8], value: &G1Affine) {
        self.append_context(label, value);
    }
    fn append_g2(&mut self, label: &'static [u8], value: &G2Affine) {
        self.append_context(label, value);
    }
    fn append_gt(&mut self, label: &'static [u8], value: &Fq12) {
        self.append_context(label, value);
    }
    fn append_gt_pair(&mut self, label: &'static [u8], value: (&Fq12, &Fq12)) {
        self.append_context(label, &(*value.0, *value.1));
    }
    fn challenge_scalar(&mut self, label: &'static [u8]) -> Fr {
        let out = self.inner.challenge_scalar(label);
        self.events.push((true, label, encoded(&out)));
        if self.r_one && label == b"r-random-fiatshamir" {
            Fr::one()
        } else {
            out
        }
    }
}

fn context(vk: &VerifyingKey<Bn254>, vs: &VerifierSRS<Bn254>, publics: &[Vec<Fr>]) -> Recording {
    let mut t = Recording::new();
    seed_context(&mut t, vk, vs, publics);
    t
}
fn seed_context(
    t: &mut Recording,
    vk: &VerifyingKey<Bn254>,
    vs: &VerifierSRS<Bn254>,
    publics: &[Vec<Fr>],
) {
    t.append_context(b"verifying-key", vk);
    t.append_context(b"proof-count", &(vs.n as u64));
    t.append_context(
        b"srs",
        &(
            (vs.g, vs.h),
            (vs.g_alpha, vs.g_beta),
            (vs.h_alpha, vs.h_beta),
        ),
    );
    t.append_context(b"public-inputs", &publics.to_vec());
}
fn sample(
    n: usize,
) -> (
    VerifyingKey<Bn254>,
    GenericSRS<Bn254>,
    Vec<Vec<Fr>>,
    AggregateProof<Bn254>,
    Recording,
) {
    let (vk, p, inputs) = fixture();
    let srs = snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut OsRng, n);
    let (ps, vs) = srs.specialize(n);
    let publics = vec![inputs; n];
    let mut t = context(&vk, &vs, &publics);
    let p = aggregate_proofs(&ps, &mut t, &distinct(&p, n)).unwrap();
    (vk, srs, publics, p, t)
}
fn check(
    vk: &VerifyingKey<Bn254>,
    vs: &VerifierSRS<Bn254>,
    publics: &[Vec<Fr>],
    p: &AggregateProof<Bn254>,
) -> bool {
    verify_aggregate_proof(
        vs,
        &prepare_verifying_key(vk),
        publics,
        p,
        OsRng,
        &mut context(vk, vs, publics),
    )
    .is_ok()
}
#[test]
fn first_cross_messages_bound() {
    let (vk, srs, publics, p, pt) = sample(2);
    let (_, vs) = srs.specialize(2);
    let mut vt = context(&vk, &vs, &publics);
    verify_aggregate_proof(
        &vs,
        &prepare_verifying_key(&vk),
        &publics,
        &p,
        OsRng,
        &mut vt,
    )
    .unwrap();
    assert_eq!(pt.events, vt.events);
    for t in [pt, vt] {
        let c = t
            .events
            .iter()
            .position(|e| e.0 && e.1 == b"challenge_i")
            .expect("first folding coin missing");
        for label in [
            b"zab_l".as_slice(),
            b"zab_r",
            b"zc_l",
            b"zc_r",
            b"tab_l",
            b"tab_r",
            b"tuc_l",
            b"tuc_r",
        ] {
            assert!(
                t.events[..c].iter().any(|e| !e.0 && e.1 == label),
                "unbound cross message {label:?}"
            );
        }
    }
}
#[test]
fn final_messages_bound() {
    let (vk, srs, publics, p, pt) = sample(4);
    let (_, vs) = srs.specialize(4);
    let mut vt = context(&vk, &vs, &publics);
    verify_aggregate_proof(
        &vs,
        &prepare_verifying_key(&vk),
        &publics,
        &p,
        OsRng,
        &mut vt,
    )
    .unwrap();
    assert_eq!(pt.events, vt.events);
    for t in [pt, vt] {
        let z = t
            .events
            .iter()
            .position(|e| e.0 && e.1 == b"z-challenge")
            .unwrap();
        for label in [b"final-a".as_slice(), b"final-b", b"final-c"] {
            assert!(
                t.events[..z].iter().any(|e| !e.0 && e.1 == label),
                "unbound final point"
            );
        }
        assert!(t.events[..z]
            .iter()
            .any(|e| e.0 && e.1 == b"gipa-extra-link"));
    }
}
#[test]
fn unit_r_challenge() {
    let (vk, p, input) = fixture();
    let srs = snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut OsRng, 2);
    let (ps, vs) = srs.specialize(2);
    let publics = vec![input; 2];
    let mut pt = context(&vk, &vs, &publics);
    pt.r_one = true;
    let p = aggregate_proofs(&ps, &mut pt, &distinct(&p, 2)).unwrap();
    let mut vt = context(&vk, &vs, &publics);
    vt.r_one = true;
    verify_aggregate_proof(
        &vs,
        &prepare_verifying_key(&vk),
        &publics,
        &p,
        OsRng,
        &mut vt,
    )
    .unwrap();
}
#[test]
fn reject_non_gt_before_transcript() {
    let (vk, srs, publics, p, _) = sample(2);
    let (_, vs) = srs.specialize(2);
    for value in [Fq12::zero(), Fq12::from(2u64)] {
        let mut bad = p.clone();
        bad.ip_ab = value;
        let mut t = Recording::new();
        assert!(verify_aggregate_proof(
            &vs,
            &prepare_verifying_key(&vk),
            &publics,
            &bad,
            OsRng,
            &mut t
        )
        .is_err());
        assert!(
            t.events.is_empty(),
            "invalid GT used by transcript/arithmetic"
        );
    }
}
#[test]
fn fixture_integers_are_strict() {
    for s in [
        "+9".to_string(),
        "09".to_string(),
        Fr::MODULUS.to_string(),
        (num_bigint::BigUint::from(Fr::MODULUS) + 9u8).to_string(),
    ] {
        assert!(
            std::panic::catch_unwind(|| scalar::<Fr>(&s)).is_err(),
            "accepted alias {s}"
        );
    }
}
#[test]
fn trusted_statement_context_bound() {
    let (vk, srs, publics, _, _) = sample(2);
    let (_, vs) = srs.specialize(2);
    let coin = |vk: &VerifyingKey<Bn254>, vs: &VerifierSRS<Bn254>, p: &[Vec<Fr>]| {
        context(vk, vs, p).challenge_scalar(b"test")
    };
    let c = coin(&vk, &vs, &publics);
    let mut k = vk.clone();
    k.alpha_g1 = (k.alpha_g1.into_group() + G1Affine::generator()).into_affine();
    assert_ne!(c, coin(&k, &vs, &publics), "VK not bound");
    let mut s = vs.clone();
    s.n = 4;
    assert_ne!(c, coin(&vk, &s, &publics), "count not bound");
    s = vs.clone();
    s.g_alpha += G1Affine::generator();
    assert_ne!(c, coin(&vk, &s, &publics), "SRS not bound");
    let ordered = vec![vec![Fr::from(9u64)], vec![Fr::from(16u64)]];
    assert_ne!(
        coin(&vk, &vs, &ordered),
        coin(&vk, &vs, &[ordered[1].clone(), ordered[0].clone()])
    );
}
#[test]
fn proof_reader_rejects_trailing_and_aliases() {
    let (_, _, _, p, _) = sample(2);
    let mut b = vec![];
    p.write(&mut b).unwrap();
    assert!(read_proof(&b).is_ok());
    b.push(0);
    assert!(read_proof(&b).is_err(), "trailing bytes accepted");
}
#[test]
fn srs_reader_checks_consistency() {
    let (_, mut s, _, _, _) = sample(2);
    s.g_alpha_powers[2] = G1Affine::generator();
    let mut b = vec![];
    s.write(&mut b).unwrap();
    assert!(read_srs(&b).is_err(), "inconsistent SRS accepted");
}
#[test]
fn verifier_count_checked_before_transcript() {
    let (vk, srs, publics, p, _) = sample(2);
    let (_, mut vs) = srs.specialize(2);
    vs.n = 4;
    let mut t = Recording::new();
    assert!(verify_aggregate_proof(
        &vs,
        &prepare_verifying_key(&vk),
        &publics,
        &p,
        OsRng,
        &mut t
    )
    .is_err());
    assert!(t.events.is_empty(), "trusted count checked too late");
}
#[test]
fn proof_serialized_size_matches() {
    let (_, _, _, p, _) = sample(4);
    let mut b = vec![];
    p.write(&mut b).unwrap();
    assert_eq!(p.compressed_size(), b.len());
}

#[allow(non_local_definitions)]
mod tiny_field {
    #[derive(ark_ff::MontConfig)]
    #[modulus = "3"]
    #[generator = "2"]
    pub struct TinyConfig;
    pub type Tiny = ark_ff::Fp64<ark_ff::MontBackend<TinyConfig, 1>>;
}
use tiny_field::Tiny;
#[test]
fn zero_challenge_retries() {
    if std::env::var_os("SNARKPACK_ZERO_CHILD").is_some() {
        let mut t = merlin::Transcript::new(b"zero boundary");
        for _ in 0..64 {
            assert!(!snarkpack::merlin_nonzero::<Tiny>(&mut t, b"tiny").is_zero());
        }
        return;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "zero_challenge_retries", "--nocapture"])
        .env("SNARKPACK_ZERO_CHILD", "1")
        .spawn()
        .unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success());
            return;
        }
        if std::time::Instant::now() > until {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("zero challenge never retried");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn raw_point_alias_and_shape_rejected() {
    let (_, _, _, mut p, _) = sample(4);
    p.agg_c = G1Affine::zero();
    let mut b = vec![];
    p.write(&mut b).unwrap();
    let offset = 5 * Fq12::one().compressed_size();
    b[offset] = 1;
    assert!(
        read_proof(&b).is_err(),
        "infinity with nonzero coordinate accepted"
    );
}
#[test]
fn raw_non_power_of_two_rejected() {
    let (_, _, _, p, _) = sample(4);
    let mut b = vec![];
    p.write(&mut b).unwrap();
    let offset = 5 * Fq12::one().compressed_size() + G1Affine::zero().compressed_size();
    b[offset..offset + 4].copy_from_slice(&3u32.to_le_bytes());
    assert!(read_proof(&b).is_err());
}
#[test]
fn setup_rejects_degenerate_secrets() {
    struct InitialZeros(usize);
    impl rand_core::RngCore for InitialZeros {
        fn next_u64(&mut self) -> u64 {
            if self.0 > 0 {
                self.0 -= 1;
                0
            } else {
                rand_core::RngCore::next_u64(&mut OsRng)
            }
        }
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
        fn fill_bytes(&mut self, b: &mut [u8]) {
            rand_core::impls::fill_bytes_via_next(self, b);
        }
        fn try_fill_bytes(&mut self, b: &mut [u8]) -> Result<(), rand_core::Error> {
            self.fill_bytes(b);
            Ok(())
        }
    }
    let s = snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut InitialZeros(8), 2);
    assert!(!s.g_alpha_powers[1].is_zero());
    assert!(!s.g_beta_powers[1].is_zero());
    assert_ne!(s.g_alpha_powers[1], s.g_alpha_powers[0]);
    assert_ne!(s.g_alpha_powers[1], s.g_beta_powers[1]);
}

// Artifact payloads are complete objects; the library readers remain composable streams.
fn read_proof(bytes: &[u8]) -> Result<AggregateProof<Bn254>, snarkpack::Error> {
    if bytes.len() > 1 << 20 {
        return Err(snarkpack::Error::InvalidProof("payload too large".into()));
    }
    let proof = AggregateProof::<Bn254>::read(bytes)?;
    proof.parsing_check()?;
    let mut canonical = Vec::new();
    proof.write(&mut canonical)?;
    if canonical != bytes {
        return Err(ark_serialize::SerializationError::InvalidData.into());
    }
    Ok(proof)
}
fn read_srs(bytes: &[u8]) -> Result<GenericSRS<Bn254>, snarkpack::Error> {
    let srs = GenericSRS::<Bn254>::read(bytes)?;
    srs.validate()?;
    let mut canonical = Vec::new();
    srs.write(&mut canonical)?;
    if canonical != bytes {
        return Err(ark_serialize::SerializationError::InvalidData.into());
    }
    Ok(srs)
}

fn digest(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn encoded(v: &impl CanonicalSerialize) -> Vec<u8> {
    let mut b = vec![];
    v.serialize_compressed(&mut b).unwrap();
    b
}

// Caller-owned artifacts are read-only; each default parent owns a fresh directory.
struct Artifacts {
    path: std::path::PathBuf,
    owned: bool,
}
impl Artifacts {
    fn new() -> Self {
        if let Some(path) = std::env::var_os("SNARKPACK_ARTIFACT_DIR") {
            std::env::var("SNARKPACK_TRUSTED_SRS_SHA256")
                .expect("external artifacts require a caller-provided SRS digest");
            return Self {
                path: path.into(),
                owned: false,
            };
        }
        for name in [
            "SNARKPACK_TRUSTED_SRS_SHA256",
            "SNARKPACK_ARTIFACT_CHILD",
            "SNARKPACK_WORKER_CHILD",
        ] {
            assert!(
                std::env::var_os(name).is_none(),
                "{name} requires an artifact directory"
            );
        }
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "snarkpack-native-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self { path, owned: true },
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create owned artifact directory: {e}"),
            }
        }
    }
}
impl Drop for Artifacts {
    fn drop(&mut self) {
        if self.owned {
            std::fs::remove_dir_all(&self.path).expect("remove owned artifact directory");
        }
    }
}

#[test]
fn verifier_worker_pool_returns() {
    use std::{
        process::Command,
        time::{Duration, Instant},
    };
    struct ZeroThenDistinct(usize);
    impl rand_core::RngCore for ZeroThenDistinct {
        fn next_u64(&mut self) -> u64 {
            let word = self.0;
            self.0 += 1;
            // Each BN254 candidate uses four limbs: zero, then a distinct nonzero.
            if word % 8 == 4 {
                (word / 8 + 1) as u64
            } else {
                0
            }
        }
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
        fn fill_bytes(&mut self, bytes: &mut [u8]) {
            rand_core::impls::fill_bytes_via_next(self, bytes);
        }
        fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), rand_core::Error> {
            self.fill_bytes(bytes);
            Ok(())
        }
    }
    if let Ok(mode) = std::env::var("SNARKPACK_WORKER_CHILD") {
        let workers: usize = std::env::var("RAYON_NUM_THREADS").unwrap().parse().unwrap();
        let verify = || {
            assert_eq!(rayon::current_num_threads(), workers);
            let artifacts = Artifacts::new();
            let out = &artifacts.path;
            let bytes = std::fs::read(out.join("srs.bin")).unwrap();
            assert_eq!(
                digest(&bytes),
                std::env::var("SNARKPACK_TRUSTED_SRS_SHA256").unwrap()
            );
            let srs = read_srs(&bytes).unwrap();
            let (vk, _, input) = fixture();
            assert_eq!(input, vec![Fr::from(9u64)]);
            assert_eq!(std::fs::read(out.join("vk.bin")).unwrap(), encoded(&vk));
            for n in [2, 4, 8, 16] {
                let expected = vec![input.clone(); n];
                assert_eq!(
                    std::fs::read(out.join(format!("publics-{n}.bin"))).unwrap(),
                    encoded(&expected)
                );
                let proof =
                    read_proof(&std::fs::read(out.join(format!("aggregate-{n}.bin"))).unwrap())
                        .unwrap();
                let (_, vs) = srs.specialize(n);
                let mut publics = expected.clone();
                let valid = !mode.ends_with("invalid");
                if !valid {
                    publics[0][0] = Fr::from(10u64);
                }
                // Keep the honest transcript to isolate the final Groth16 equation.
                let mut t = context(&vk, &vs, &expected);
                eprintln!("WORKER_VERIFY_ENTER mode={mode} workers={workers} n={n}");
                let result = verify_aggregate_proof(
                    &vs,
                    &prepare_verifying_key(&vk),
                    &publics,
                    &proof,
                    OsRng,
                    &mut t,
                );
                assert_eq!(result.is_ok(), valid, "mode={mode} workers={workers} n={n}");
                let mut rng = ZeroThenDistinct(0);
                let counted = verify_aggregate_proof(
                    &vs,
                    &prepare_verifying_key(&vk),
                    &publics,
                    &proof,
                    &mut rng,
                    &mut context(&vk, &vs, &expected),
                );
                assert_eq!(counted.is_ok(), valid);
                assert_eq!(
                    rng.0,
                    9 * 2 * 4,
                    "nine separate nonzero pairing coins required"
                );
                println!("WORKER_VERIFY_OK mode={mode} workers={workers} n={n} valid={valid}");
            }
        };
        if mode.starts_with("explicit") {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(verify);
        } else {
            verify();
        }
        return;
    }
    let artifacts = Artifacts::new();
    let out = &artifacts.path;
    if artifacts.owned {
        write_artifacts(out);
    }
    let pin = std::env::var("SNARKPACK_TRUSTED_SRS_SHA256")
        .unwrap_or_else(|_| digest(&std::fs::read(out.join("srs.bin")).unwrap()));
    let mut failures = Vec::new();
    for workers in [1, 2, 4] {
        for mode in [
            "global-valid",
            "global-invalid",
            "explicit-valid",
            "explicit-invalid",
        ] {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "verifier_worker_pool_returns", "--nocapture"])
                .env("SNARKPACK_WORKER_CHILD", mode)
                .env("RAYON_NUM_THREADS", workers.to_string())
                .env("SNARKPACK_ARTIFACT_DIR", &out)
                .env("SNARKPACK_TRUSTED_SRS_SHA256", &pin)
                .spawn()
                .unwrap();
            let start = Instant::now();
            loop {
                if let Some(status) = child.try_wait().unwrap() {
                    if !status.success() {
                        failures.push(format!("{mode}/{workers}: {status}"));
                    }
                    break;
                }
                if start.elapsed() >= Duration::from_secs(5) {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    failures.push(format!("{mode}/{workers}: watchdog timeout"));
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn artifact_roundtrip() {
    let artifacts = Artifacts::new();
    let out = &artifacts.path;
    let (vk, _, input) = fixture();
    let pvk = prepare_verifying_key(&vk);
    if !artifacts.owned {
        let srs_bytes = std::fs::read(out.join("srs.bin")).unwrap();
        assert_eq!(
            digest(&srs_bytes),
            std::env::var("SNARKPACK_TRUSTED_SRS_SHA256").unwrap()
        );
        let srs = read_srs(&srs_bytes).unwrap();
        assert_eq!(std::fs::read(out.join("vk.bin")).unwrap(), encoded(&vk));
        for n in [2, 4, 8, 16] {
            let expected = vec![input.clone(); n];
            let bytes = std::fs::read(out.join(format!("publics-{n}.bin"))).unwrap();
            let publics = Vec::<Vec<Fr>>::deserialize_compressed(bytes.as_slice()).unwrap();
            assert_eq!(publics, expected);
            assert_eq!(bytes, encoded(&expected));
            let p = read_proof(&std::fs::read(out.join(format!("aggregate-{n}.bin"))).unwrap())
                .unwrap();
            let (_, vs) = srs.specialize(n);
            let mut t = Recording::new();
            seed_context(&mut t, &vk, &vs, &expected);
            verify_aggregate_proof(&vs, &pvk, &expected, &p, OsRng, &mut t).unwrap();
            println!("FRESH_PROCESS_NATIVE_OK n={n} expected_public=9 expected_vk=fixture");
        }
        return;
    }
    let mut result = write_artifacts(out);
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "artifact_roundtrip", "--nocapture"])
        .env("SNARKPACK_ARTIFACT_CHILD", "1")
        .env("SNARKPACK_ARTIFACT_DIR", &out)
        .env(
            "SNARKPACK_TRUSTED_SRS_SHA256",
            result["srs_sha256"].as_str().unwrap(),
        )
        .status()
        .unwrap();
    assert!(status.success());
    result["fresh_process_verified"] = Value::Bool(true);
    std::fs::write(
        out.join("verification-results.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .unwrap();
    println!("{result}");
}

// Reuse the roundtrip producer so worker tests prepare their own complete fixtures.
fn write_artifacts(out: &std::path::Path) -> Value {
    let (vk, original, input) = fixture();
    let pvk = prepare_verifying_key(&vk);
    assert!(Groth16::<Bn254>::verify_proof(&pvk, &original, &input).unwrap());
    // Single-party LAB ceremony. No seed or scalar leaves setup; only groups persist.
    let srs = snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut OsRng, 16);
    srs.validate().unwrap();
    let mut srs_bytes = vec![];
    srs.write(&mut srs_bytes).unwrap();
    std::fs::write(out.join("srs.bin"), &srs_bytes).unwrap();
    std::fs::write(out.join("vk.bin"), encoded(&vk)).unwrap();
    let mut rows = vec![];
    for n in [2, 4, 8, 16] {
        // Rescaling, ordinary verification and SRS preparation precede both native clocks.
        let proofs = distinct(&original, n);
        for p in &proofs {
            assert!(Groth16::<Bn254>::verify_proof(&pvk, p, &input).unwrap());
        }
        let publics = vec![input.clone(); n];
        let (ps, vs) = srs.specialize(n);
        let start = std::time::Instant::now();
        let mut pt = Recording::new();
        seed_context(&mut pt, &vk, &vs, &publics);
        let proof = aggregate_proofs(&ps, &mut pt, &proofs).unwrap();
        let aggregate_ms = start.elapsed().as_secs_f64() * 1000.;
        let start = std::time::Instant::now();
        let mut vt = Recording::new();
        seed_context(&mut vt, &vk, &vs, &publics);
        verify_aggregate_proof(&vs, &pvk, &publics, &proof, OsRng, &mut vt).unwrap();
        let verify_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut bytes = vec![];
        proof.write(&mut bytes).unwrap();
        std::fs::write(out.join(format!("aggregate-{n}.bin")), &bytes).unwrap();
        std::fs::write(out.join(format!("publics-{n}.bin")), encoded(&publics)).unwrap();
        rows.push(
            serde_json::json!({"n":n, "ordinary_verified":n, "native_verified":true,
            "aggregate_sha256":digest(&bytes), "aggregate_bytes":bytes.len(),
            "publics_sha256":digest(&encoded(&publics)), "aggregate_ms_diagnostic":aggregate_ms,
            "verify_ms_diagnostic":verify_ms}),
        );
    }
    serde_json::json!({"native_only":true, "performance_accepted":false,
        "setup":"SINGLE-PARTY LAB; OsRng; group parameters only",
        "srs_sha256":digest(&srs_bytes), "vk_sha256":digest(&encoded(&vk)),
        "fixture_sha256":digest(include_bytes!("data/ordinary-1.json")),
        "batches":rows})
}

#[test]
fn native_rejects_statement_and_proof_tampering() {
    let (vk, srs, publics, p, _) = sample(4);
    let (ps, vs) = srs.specialize(4);
    assert!(check(&vk, &vs, &publics, &p));
    let mut bad_publics = publics.clone();
    bad_publics[2][0] += Fr::one();
    assert!(!check(&vk, &vs, &bad_publics, &p));
    assert!(!check(&vk, &vs, &publics[..2], &p));
    let mut bad_vk = vk.clone();
    bad_vk.alpha_g1 = (vk.alpha_g1.into_group() + G1Affine::generator()).into_affine();
    assert!(!check(&bad_vk, &vs, &publics, &p));
    let wrong = snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut OsRng, 4);
    assert!(!check(&vk, &wrong.specialize(4).1, &publics, &p));
    let gt = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    for which in 0..10 {
        let mut bad = p.clone();
        match which {
            0 => bad.com_ab.0 *= gt,
            1 => bad.com_c.1 *= gt,
            2 => bad.tmipp.gipa.comms_ab[0].0 .0 *= gt,
            3 => bad.tmipp.gipa.z_ab[1].1 *= gt,
            4 => {
                bad.tmipp.vkey_opening.0 =
                    (bad.tmipp.vkey_opening.0.into_group() + G2Affine::generator()).into_affine()
            }
            5 => {
                bad.tmipp.wkey_opening.1 =
                    (bad.tmipp.wkey_opening.1.into_group() + G1Affine::generator()).into_affine()
            }
            6 => bad.tmipp.gipa.final_a = G1Affine::zero(),
            7 => bad.tmipp.gipa.final_b = G2Affine::zero(),
            8 => bad.tmipp.gipa.z_c.pop().map(|_| ()).unwrap(),
            _ => {
                bad.com_ab.0 *= gt;
                bad.com_ab.1 *= gt.inverse().unwrap();
            }
        }
        assert!(!check(&vk, &vs, &publics, &bad), "tamper {which}");
    }
    let (_, original, input) = fixture();
    for correlated in [false, true] {
        let mut proofs = distinct(&original, 4);
        proofs[2].c = (proofs[2].c.into_group() + G1Affine::generator()).into_affine();
        if correlated {
            proofs[1].c = (proofs[1].c.into_group() - G1Affine::generator()).into_affine();
        }
        assert!(
            !Groth16::<Bn254>::verify_proof(&prepare_verifying_key(&vk), &proofs[2], &input)
                .unwrap()
        );
        let bad = aggregate_proofs(&ps, &mut context(&vk, &vs, &publics), &proofs).unwrap();
        assert!(!check(&vk, &vs, &publics, &bad));
    }
}

#[test]
fn every_gt_message_checked_before_arithmetic() {
    let (vk, srs, publics, p, _) = sample(2);
    let (_, vs) = srs.specialize(2);
    let mut high = Fq12::one();
    high.c1.c2.c1 = -Fq::one();
    for value in [Fq12::zero(), Fq12::from(2u64), high] {
        for index in 0..15 {
            let mut bad = p.clone();
            let g = &mut bad.tmipp.gipa;
            let ab = &mut g.comms_ab[0];
            let c = &mut g.comms_c[0];
            let z = &mut g.z_ab[0];
            let fields = [
                &mut bad.com_ab.0,
                &mut bad.com_ab.1,
                &mut bad.com_c.0,
                &mut bad.com_c.1,
                &mut bad.ip_ab,
                &mut ab.0 .0,
                &mut ab.0 .1,
                &mut ab.1 .0,
                &mut ab.1 .1,
                &mut c.0 .0,
                &mut c.0 .1,
                &mut c.1 .0,
                &mut c.1 .1,
                &mut z.0,
                &mut z.1,
            ];
            *fields.into_iter().nth(index).unwrap() = value;
            let mut t = Recording::new();
            assert!(verify_aggregate_proof(
                &vs,
                &prepare_verifying_key(&vk),
                &publics,
                &bad,
                OsRng,
                &mut t
            )
            .is_err());
            assert!(t.events.is_empty());
        }
    }
}

#[test]
fn malformed_points_and_raw_coefficients_rejected() {
    let (vk, srs, publics, p, _) = sample(2);
    let (_, vs) = srs.specialize(2);
    let mut bad = p.clone();
    bad.tmipp.gipa.final_a = G1Affine::new_unchecked(Fq::one(), Fq::one());
    assert!(!check(&vk, &vs, &publics, &bad));
    let outside = (0..100)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::one()), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    bad = p.clone();
    bad.tmipp.gipa.final_b = outside;
    assert!(!check(&vk, &vs, &publics, &bad));
    let mut b = vec![];
    p.write(&mut b).unwrap();
    let modulus = ark_ff::BigInteger::to_bytes_le(&Fq::MODULUS);
    b[..modulus.len()].copy_from_slice(&modulus);
    assert!(read_proof(&b).is_err());
    b.truncate(12);
    assert!(read_proof(&b).is_err());
}

#[test]
fn fixture_point_shape_is_strict() {
    let v: Value = serde_json::from_str(include_str!("data/ordinary-1.json")).unwrap();
    let mut a = v["A"].clone();
    a.as_array_mut().unwrap().push(Value::String("0".into()));
    assert!(std::panic::catch_unwind(|| g1(&a)).is_err());
    let mut b = v["B"].clone();
    b.as_array_mut().unwrap().push(Value::String("0".into()));
    assert!(std::panic::catch_unwind(|| g2(&b)).is_err());
}

#[test]
fn saved_merlin_event_kat() {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/merlin");
    let bytes = std::fs::read(base.join("srs.bin")).unwrap();
    assert_eq!(
        digest(&bytes),
        "ebb0c71f427eb4e9c9f2001ff5b291db4ba9e14f1c87dac04cb4207a84df17d8"
    );
    let srs = read_srs(&bytes).unwrap();
    let (vk, original, input) = fixture();
    let mut vectors = vec![];
    for n in [2, 4, 8, 16] {
        let saved =
            read_proof(&std::fs::read(base.join(format!("aggregate-{n}.bin"))).unwrap()).unwrap();
        let publics = vec![input.clone(); n];
        let (ps, vs) = srs.specialize(n);
        let mut pt = context(&vk, &vs, &publics);
        let regenerated = aggregate_proofs(&ps, &mut pt, &distinct(&original, n)).unwrap();
        let expected: Value =
            serde_json::from_slice(&std::fs::read(base.join("events.json")).unwrap()).unwrap();
        for (index, (challenge, label, bytes)) in pt.events.iter().enumerate() {
            let e = &expected[(n as usize).ilog2() as usize - 1]["events"][index];
            assert_eq!(
                serde_json::json!({"challenge":challenge,"label":std::str::from_utf8(label).unwrap(),"bytes":bytes}),
                *e,
                "first differing event n={n} index={index} label={}",
                std::str::from_utf8(label).unwrap()
            );
        }
        assert!(saved == regenerated, "saved proof bytes changed");
        let mut vt = context(&vk, &vs, &publics);
        verify_aggregate_proof(
            &vs,
            &prepare_verifying_key(&vk),
            &publics,
            &saved,
            OsRng,
            &mut vt,
        )
        .unwrap();
        assert_eq!(pt.events, vt.events);
        vectors.push(serde_json::json!({"n": n, "events": pt.events.iter().map(|(challenge,label,bytes)| serde_json::json!({"challenge":challenge,"label":std::str::from_utf8(label).unwrap(),"bytes":bytes})).collect::<Vec<_>>() }));
    }
    let path = base.join("events.json");
    if std::env::var_os("SNARKPACK_CAPTURE_MERLIN").is_some() {
        assert!(!path.exists(), "capture never overwrites KAT");
        std::fs::write(&path, serde_json::to_vec_pretty(&vectors).unwrap()).unwrap();
    }
    let expected: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(serde_json::json!(vectors), expected);
}

// SHA-256 of the serialized aggregate and of every transcript event, captured
// from the prover before its native arithmetic was restructured. Internal
// rewrites of the prover must reproduce these bytes exactly.
const CAPTURED_1024: (&str, &str) = (
    "ab7c340819530fe31e3c8deb824f783eca59ec44ee1b88252179773fb8ac90d9",
    "886528aaa25ce3d1f52c1e1fe419815abeadced5ad45ec954f0e973d59fce000",
);
const CAPTURED_FIXED_COINS_1024: (&str, &str) = (
    "899a73285ca3faf8ce24a2609ac5f7e2c193bc2584add08259708f681cdaf867",
    "43cd8e9857d3883dabd4269dfc4cb978ae41900a6a42ec5166ac2e2cbcff02bf",
);
const CAPTURED_65536: (&str, &str) = (
    "09a02503939a47a3f7e305535a24e42f04327dd30bfcdbf27327ea302204fd5d",
    "ed02757a74cef2493a6bc3d8506d501ccee237861d1f22f53da952477df87b83",
);

fn seeded_srs(n: usize) -> GenericSRS<Bn254> {
    use rand_core::SeedableRng;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x5352_5331);
    snarkpack::srs::setup_fake_srs::<Bn254, _>(&mut rng, n)
}
fn aggregate_digests(
    p: &AggregateProof<Bn254>,
    events: &[(bool, &'static [u8], Vec<u8>)],
) -> (String, String) {
    let mut proof = vec![];
    p.write(&mut proof).unwrap();
    let mut transcript = vec![];
    for (challenge, label, bytes) in events {
        transcript.push(u8::from(*challenge));
        transcript.extend((label.len() as u64).to_le_bytes());
        transcript.extend_from_slice(label);
        transcript.extend((bytes.len() as u64).to_le_bytes());
        transcript.extend_from_slice(bytes);
    }
    (digest(&proof), digest(&transcript))
}
fn assert_captured(actual: (String, String), expected: (&str, &str)) {
    println!(
        "AGGREGATE_DIGESTS proof={} transcript={}",
        actual.0, actual.1
    );
    assert_eq!((actual.0.as_str(), actual.1.as_str()), expected);
}

#[test]
fn aggregate_matches_captured_bytes_and_transcript() {
    let n = 1024;
    let (vk, original, input) = fixture();
    let (ps, vs) = seeded_srs(n).specialize(n);
    let publics = vec![input; n];
    let mut t = context(&vk, &vs, &publics);
    let p = aggregate_proofs(&ps, &mut t, &distinct(&original, n)).unwrap();
    assert!(check(&vk, &vs, &publics, &p));
    assert_captured(aggregate_digests(&p, &t.events), CAPTURED_1024);
}

/// Every coin is 2, so a test can place exact cancellations in the folds: r = 2,
/// and each round adds the right half scaled by 1/2 (A, C, w) or by 2 (B, v).
struct FixedCoins(Vec<(bool, &'static [u8], Vec<u8>)>);
impl FixedCoins {
    fn append<S: CanonicalSerialize>(&mut self, label: &'static [u8], value: &S) {
        self.0.push((false, label, encoded(value)));
    }
}
impl Transcript<Bn254> for FixedCoins {
    fn append_scalar(&mut self, label: &'static [u8], value: &Fr) {
        self.append(label, value);
    }
    fn append_g1(&mut self, label: &'static [u8], value: &G1Affine) {
        self.append(label, value);
    }
    fn append_g2(&mut self, label: &'static [u8], value: &G2Affine) {
        self.append(label, value);
    }
    fn append_gt(&mut self, label: &'static [u8], value: &Fq12) {
        self.append(label, value);
    }
    fn append_gt_pair(&mut self, label: &'static [u8], value: (&Fq12, &Fq12)) {
        self.append(label, &(*value.0, *value.1));
    }
    fn challenge_scalar(&mut self, label: &'static [u8]) -> Fr {
        let coin = Fr::from(2u64);
        self.0.push((true, label, encoded(&coin)));
        coin
    }
}

#[test]
fn aggregate_with_identities_and_cancelling_folds_matches_captured_bytes() {
    let n = 1024;
    let h = n / 2;
    let (_, original, _) = fixture();
    let (ps, _) = seeded_srs(n).specialize(n);
    let mut proofs = distinct(&original, n);
    let two = Fr::from(2u64);
    // Input identities, including pairs whose first fold adds identity to identity
    // and right-half identities that are scaled before the add.
    for i in [3, 11, 11 + h, 600] {
        proofs[i].a = G1Affine::zero();
    }
    for i in [5, 13, 13 + h, 700] {
        proofs[i].b = G2Affine::zero();
    }
    for i in [7, 800] {
        proofs[i].c = G1Affine::zero();
    }
    // First-round folds that cancel exactly, including both chunk-edge indices.
    for i in [0, 1, 100, h - 1] {
        proofs[i + h].a = (proofs[i].a * -two).into_affine();
    }
    // B is scaled by r^i = 2^i before folding with 2.
    let b_shift = two.pow([h as u64 + 1]).inverse().unwrap();
    for i in [0, 200, h - 1] {
        proofs[i + h].b = (proofs[i].b * -b_shift).into_affine();
    }
    for i in [0, 300, h - 1] {
        proofs[i + h].c = (proofs[i].c * -two).into_affine();
    }
    let mut t = FixedCoins(vec![]);
    let p = aggregate_proofs(&ps, &mut t, &proofs).unwrap();
    assert_captured(aggregate_digests(&p, &t.0), CAPTURED_FIXED_COINS_1024);
}

/// Native aggregate wall time on the dev host; one warmup and three samples.
#[test]
#[ignore = "release timing probe: cargo test --release -- --ignored --test-threads=1"]
fn aggregate_wall_time_65536() {
    let n = 65536;
    let (vk, original, input) = fixture();
    let (ps, vs) = seeded_srs(n).specialize(n);
    let proofs = distinct(&original, n);
    let publics = vec![input; n];
    let mut digests = None;
    for sample in 0..4 {
        let mut t = context(&vk, &vs, &publics);
        let start = std::time::Instant::now();
        let p = aggregate_proofs(&ps, &mut t, &proofs).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "{}",
            serde_json::json!({"n": n, "rayon_threads": rayon::current_num_threads(),
                "sample": sample, "warmup": sample == 0, "aggregate_s": seconds})
        );
        let d = aggregate_digests(&p, &t.events);
        if digests.is_none() {
            assert!(check(&vk, &vs, &publics, &p));
        }
        assert_eq!(digests.get_or_insert(d.clone()), &d);
    }
    assert_captured(digests.unwrap(), CAPTURED_65536);
}
