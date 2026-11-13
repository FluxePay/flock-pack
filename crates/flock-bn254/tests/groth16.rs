use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    backend::CompiledTrace,
    groth16::{BatchVerifierCircuit, Proof, VerificationKey, VerifierCircuit},
    trace::CircuitBuilder,
};
use std::{str::FromStr, time::Instant};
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
            k: [g1(&j["K"][0]), g1(&j["K"][1])],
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
fn native(v: &VerificationKey, p: &Proof, x: Fr) -> bool {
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
    if ![v.alpha, v.k[0], v.k[1], p.a, p.c].into_iter().all(g1_ok)
        || ![v.beta, v.gamma, v.delta, p.b].into_iter().all(g2_ok)
    {
        return false;
    }
    let l = (v.k[0] + v.k[1] * x).into_affine();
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
    assert!(native(&v, &p, x));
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
        io.populate(&mut w, &p, x);
        trace.populate_wire_witness(&mut w);
        assert_eq!(trace.satisfies(&w), valid, "case {i}");
        println!("CASE {i} valid={valid}");
    }
    for scalar in [true, false] {
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, &p, x);
        if scalar {
            let mut alias = flock_bn254::SCALAR_MODULUS;
            alias[0] += 9;
            io.scalar.populate_limbs(&mut w, &alias);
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
        assert_eq!(native(&v, p, x), ok);
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, p, x);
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
        k: [G1Affine::identity(); 2],
    };
    let b = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&b, &v);
    let trace = b.build();
    let p = Proof {
        a: G1Affine::identity(),
        b: G2Affine::identity(),
        c: -g,
    };
    assert!(native(&v, &p, Fr::ZERO));
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &p, Fr::ZERO);
    trace.populate_wire_witness(&mut w);
    assert!(trace.satisfies(&w));
}
#[test]
#[ignore = "complete production outer proof"]
fn full_backend() {
    let (v, p, x) = fixture();
    let setup = Instant::now();
    let b = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&b, &v);
    let trace = b.build();
    let synthesis = setup.elapsed();
    let start = Instant::now();
    let mut w = trace.new_witness_filler();
    io.populate(&mut w, &p, x);
    trace.populate_wire_witness(&mut w);
    println!("ADVICE {:?}", start.elapsed());
    let setup = Instant::now();
    let compiled = CompiledTrace::new(trace);
    println!("SETUP {:?}", synthesis + setup.elapsed());
    compiled
        .params
        .ligerito_prover_config()
        .expect("strict Fast geometry");
    if std::env::var_os("BN254_CENSUS_ONLY").is_some() {
        println!("CENSUS ONLY; strict config validated; no proof generated");
        return;
    }
    let proof = compiled.prove(&w);
    assert!(compiled.verify(&proof, &[9, 0, 0, 0]));
    assert!(!compiled.verify(&proof, &[16, 0, 0, 0]));
    let mut corrupt = proof.clone();
    let index = corrupt.len() / 2;
    corrupt[index] ^= 1;
    assert!(!compiled.verify(&corrupt, &[9, 0, 0, 0]));
    if let Some(dir) = std::env::var_os("BN254_EVIDENCE_DIR") {
        std::fs::write(
            std::path::Path::new(&dir).join("flock-groth16-proof.bin"),
            proof,
        )
        .unwrap();
    }
}

#[test]
#[ignore = "two complete production proofs under one fixed key"]
fn shared_backend() {
    let (vk, p9, x9) = decode(include_str!("../testdata/shared-9.json"));
    let (_, p16, x16) = decode(include_str!("../testdata/shared-16.json"));
    let setup = Instant::now();
    let b = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&b, &vk);
    let trace = b.build();
    let synthesis = setup.elapsed();
    let mut witnesses = Vec::new();
    for (p, x) in [(&p9, x9), (&p16, x16)] {
        let start = Instant::now();
        let mut w = trace.new_witness_filler();
        io.populate(&mut w, p, x);
        trace.populate_wire_witness(&mut w);
        println!("ADVICE {:?}", start.elapsed());
        witnesses.push(w);
    }
    let setup = Instant::now();
    let compiled = CompiledTrace::new(trace);
    println!("SETUP {:?}", synthesis + setup.elapsed());
    for (scalar, w) in [9u64, 16].into_iter().zip(witnesses) {
        println!("SHARED scalar={scalar}");
        let proof = compiled.prove(&w);
        assert!(compiled.verify(&proof, &[scalar, 0, 0, 0]));
        assert!(!compiled.verify(&proof, &[if scalar == 9 { 16 } else { 9 }, 0, 0, 0]));
        if let Some(dir) = std::env::var_os("BN254_EVIDENCE_DIR") {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("flock-shared-{scalar}-proof.bin")),
                proof,
            )
            .unwrap();
        }
    }
}

#[test]
#[ignore = "verify saved complete proofs without generating witnesses"]
fn verify_saved_proofs() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("BN254_EVIDENCE_DIR").expect("evidence directory"),
    );
    for (fixture, artifacts) in [
        (
            include_str!("../testdata/ordinary-1.json"),
            vec![("flock-groth16-proof.bin", 9u64)],
        ),
        (
            include_str!("../testdata/shared-9.json"),
            vec![
                ("flock-shared-9-proof.bin", 9u64),
                ("flock-shared-16-proof.bin", 16u64),
            ],
        ),
    ] {
        let (vk, _, _) = decode(fixture);
        let b = CircuitBuilder::new();
        VerifierCircuit::synthesize(&b, &vk);
        let compiled = CompiledTrace::new(b.build());
        for (file, x) in artifacts {
            let bytes = std::fs::read(dir.join(file)).unwrap();
            assert!(compiled.verify(&bytes, &[x, 0, 0, 0]));
            assert!(!compiled.verify(&bytes, &[x + 1, 0, 0, 0]));
            println!("SAVED {file} verified without witness generation");
        }
    }
}

#[test]
#[ignore = "independent reload of the original fixed-key complete proof"]
fn verify_saved_original_proof() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("BN254_EVIDENCE_DIR").expect("evidence directory"),
    );
    let (vk, _, _) = fixture();
    let builder = CircuitBuilder::new();
    VerifierCircuit::synthesize(&builder, &vk);
    let compiled = CompiledTrace::new(builder.build());
    let mut bytes = std::fs::read(dir.join("flock-groth16-proof.bin")).unwrap();
    assert!(compiled.verify(&bytes, &[9, 0, 0, 0]));
    assert!(!compiled.verify(&bytes, &[16, 0, 0, 0]));
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    assert!(!compiled.verify(&bytes, &[9, 0, 0, 0]));
    println!("SAVED original proof verified independently without witness generation");
}

#[test]
#[ignore = "controller-owned warmup and three complete production measurements"]
fn repeated_complete_production() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("BN254_EVIDENCE_DIR").expect("fresh evidence directory"),
    );
    let (vk, proof, scalar) = fixture();
    let setup = Instant::now();
    let builder = CircuitBuilder::new();
    let io = VerifierCircuit::synthesize(&builder, &vk);
    let compiled = CompiledTrace::new(builder.build());
    compiled
        .params
        .ligerito_prover_config()
        .expect("strict Fast geometry");
    println!("SETUP {:?}", setup.elapsed());
    for sample in 0..4 {
        let production = Instant::now();
        let advice = Instant::now();
        let w = compiled.populate_witness(|w| io.populate(w, &proof, scalar));
        let advice = advice.elapsed();
        println!("SAMPLE {sample} warmup={} ADVICE {advice:?}", sample == 0);
        let bytes = compiled.prove(&w);
        let production = production.elapsed();
        let verify = Instant::now();
        assert!(compiled.verify(&bytes, &[9, 0, 0, 0]));
        let verify = verify.elapsed();
        assert!(!compiled.verify(&bytes, &[16, 0, 0, 0]));
        let mut corrupt = bytes.clone();
        let middle = corrupt.len() / 2;
        corrupt[middle] ^= 1;
        assert!(!compiled.verify(&corrupt, &[9, 0, 0, 0]));
        println!(
            "SAMPLE {sample} warmup={} PRODUCTION {production:?} ADVICE {advice:?} VERIFY {verify:?} bytes={}",
            sample == 0,
            bytes.len()
        );
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(format!("flock-groth16-sample-{sample}.bin")))
            .unwrap();
        file.write_all(&bytes).unwrap();
    }
}

#[test]
#[ignore = "independent reload of the controller-owned repeated complete proofs"]
fn verify_saved_repeated_proofs() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("BN254_EVIDENCE_DIR").expect("evidence directory"),
    );
    let (vk, _, _) = fixture();
    let builder = CircuitBuilder::new();
    VerifierCircuit::synthesize(&builder, &vk);
    let compiled = CompiledTrace::new(builder.build());
    for sample in 0..4 {
        let mut bytes =
            std::fs::read(dir.join(format!("flock-groth16-sample-{sample}.bin"))).unwrap();
        assert!(compiled.verify(&bytes, &[9, 0, 0, 0]));
        assert!(!compiled.verify(&bytes, &[16, 0, 0, 0]));
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        assert!(!compiled.verify(&bytes, &[9, 0, 0, 0]));
        println!("SAVED sample {sample} verified independently without witness generation");
    }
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
            assert!(native(vk, &variant, scalar));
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
    assert!(!native(&vk, &bad[0], scalar));
    assert!(native(&vk, &bad[1], scalar));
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
    assert!(native(&vk, &p9, x9) && native(&vk, &p16, x16));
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

fn batch_inputs() -> (VerificationKey, Vec<Proof>, Vec<Fr>) {
    if std::env::var_os("BN254_BATCH_SHARED").is_some() {
        let (vk, p9, x9) = decode(include_str!("../testdata/shared-9.json"));
        let (_, p16, x16) = decode(include_str!("../testdata/shared-16.json"));
        assert!(native(&vk, &p9, x9) && native(&vk, &p16, x16));
        (vk, vec![p9, p16], vec![x9, x16])
    } else {
        let count: usize = std::env::var("BN254_BATCH_SIZE")
            .expect("batch size")
            .parse()
            .unwrap();
        assert!(count > 0);
        let (vk, proof, scalar) = fixture();
        let proofs = diverse_proofs(&vk, &proof, scalar, count);
        (vk, proofs, vec![scalar; count])
    }
}

fn batch_outer_controls(compiled: &CompiledTrace, bytes: &[u8], public: &[u64]) {
    for i in 0..public.len() {
        let mut wrong = public.to_vec();
        wrong[i] ^= 1;
        assert!(!compiled.verify(bytes, &wrong), "mutated public word {i}");
    }
    assert!(!compiled.verify(bytes, &public[..public.len() - 1]));
    let mut extra = public.to_vec();
    extra.push(0);
    assert!(!compiled.verify(bytes, &extra));
    let mut corrupt = bytes.to_vec();
    let middle = corrupt.len() / 2;
    corrupt[middle] ^= 1;
    assert!(!compiled.verify(&corrupt, public));
}

#[test]
#[ignore = "complete batch production with warmup and three measured samples"]
fn batch_complete_production() {
    use std::io::Write;
    let dir = std::path::PathBuf::from(
        std::env::var_os("BN254_EVIDENCE_DIR").expect("evidence directory"),
    );
    let (vk, proofs, scalars) = batch_inputs();
    let builder = CircuitBuilder::new();
    let io = BatchVerifierCircuit::synthesize(&builder, &vk, proofs.len());
    let trace = builder.build();
    let geometry = flock_bn254::backend::Geometry::for_trace(&trace);
    let safe_bound = std::env::var("BN254_SAFE_BYTES")
        .expect("preflight safe peak bound")
        .parse::<u64>()
        .unwrap();
    let stat = |file: &str, prefix: &str| {
        std::fs::read_to_string(file)
            .unwrap()
            .lines()
            .find_map(|line| {
                line.strip_prefix(prefix)
                    .map(|v| v.split_whitespace().next().unwrap().parse::<u64>().unwrap() * 1024)
            })
            .unwrap()
    };
    let available = stat("/proc/meminfo", "MemAvailable:");
    let resident = stat("/proc/self/status", "RssAnon:");
    println!(
        "EARLY_MEMORY available={available} resident={resident} safe_peak={safe_bound} reserve={}",
        8u64 << 30
    );
    if safe_bound.saturating_sub(resident) + (8u64 << 30) > available {
        println!("UNMEASURED early safe-memory ceiling");
        return;
    }
    let setup = Instant::now();
    let compiled = CompiledTrace::new(trace);
    let setup_ns = setup.elapsed().as_nanos();
    let public = public_words(&scalars);
    println!(
        "BATCH count={} distinct_A_B=true scalars={scalars:?}",
        proofs.len()
    );
    let available_kib: u64 = std::fs::read_to_string("/proc/meminfo")
        .unwrap()
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")
                .map(|s| s.split_whitespace().next().unwrap().parse().unwrap())
        })
        .unwrap();
    let safe_bound = std::env::var("BN254_SAFE_BYTES")
        .expect("preflight safe peak bound")
        .parse::<u64>()
        .unwrap();
    let resident_anon_kib: u64 = std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|line| {
            line.strip_prefix("RssAnon:")
                .map(|s| s.split_whitespace().next().unwrap().parse().unwrap())
        })
        .unwrap();
    let additional = safe_bound.saturating_sub(resident_anon_kib * 1024);
    println!(
        "PREFLIGHT available_bytes={} resident_anon_bytes={} safe_peak_bound={safe_bound} additional_bound={additional} headroom_bytes={}",
        available_kib * 1024,
        resident_anon_kib * 1024,
        8u64 << 30
    );
    if let Err(error) = compiled.params.ligerito_prover_config() {
        println!("UNMEASURED unsupported geometry: {error:?}");
        return;
    }
    if additional + (8u64 << 30) > available_kib * 1024 {
        println!("UNMEASURED insufficient safe memory headroom");
        return;
    }
    if std::env::var_os("BN254_PREFLIGHT_ONLY").is_some() {
        println!("UNMEASURED preflight only");
        return;
    }
    let samples = if std::env::var_os("BN254_BATCH_SHARED").is_some() {
        1
    } else {
        4
    };
    let mut records = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("samples.jsonl"))
        .unwrap();
    for sample in 0..samples {
        let production = Instant::now();
        let advice = Instant::now();
        let w = compiled.populate_witness(|w| io.populate(w, &proofs, &scalars));
        let advice_ns = advice.elapsed().as_nanos();
        let prove = Instant::now();
        let (bytes, timing) = compiled.prove_with_timings(&w);
        let prove_with_materialization_ns = prove.elapsed().as_nanos();
        let production_ns = production.elapsed().as_nanos();
        let verify = Instant::now();
        assert!(compiled.verify(&bytes, &public));
        let verify_ns = verify.elapsed().as_nanos();
        batch_outer_controls(&compiled, &bytes, &public);
        let native_time = Instant::now();
        assert!(proofs.iter().zip(&scalars).all(|(p, &x)| native(&vk, p, x)));
        let native_verify_ns = native_time.elapsed().as_nanos();
        let transcript = native_transcript(&vk, &proofs, &scalars, false);
        let record = serde_json::json!({"batch":proofs.len(), "sample":sample, "warmup":sample==0,
            "advice_ns":advice_ns, "prove_with_materialization_ns":prove_with_materialization_ns,
            "production_ns":production_ns,"verify_ns":verify_ns,"bytes":bytes.len(),"public_words":public,
            "packing_ns":timing.pack_ns,"prove_ns":timing.prove_ns,"prepare_ns":timing.prepare_ns,
            "native_verify_ns":native_verify_ns,"setup_ns":setup_ns,
            "source_sha256":std::env::var("BN254_SOURCE_SHA256").expect("frozen source inventory hash"),
            "proof_blake3":blake3::hash(&bytes).to_hex().to_string(),
            "key_blake3":blake3::hash(&transcript[32..656]).to_hex().to_string(),
            "transcript_blake3":blake3::hash(&transcript).to_hex().to_string(),
            "transcript_bytes":transcript.len(),"capacity":geometry.capacity,"virtual_bits":geometry.padded_bits,
            "dense_words":geometry.dense_words,"copy_cells":geometry.copy_cells});
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(format!("batch-sample-{sample}.bin")))
            .unwrap();
        file.write_all(&bytes).unwrap();
        writeln!(records, "{record}").unwrap();
        records.flush().unwrap();
        println!("BATCH_VERIFIED {record}");
    }
}

#[test]
#[ignore = "separate-process batch proof reload from original fixture-derived statement"]
fn batch_reload_saved() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("BN254_EVIDENCE_DIR").expect("evidence directory"),
    );
    let (vk, _, scalars) = batch_inputs();
    let builder = CircuitBuilder::new();
    BatchVerifierCircuit::synthesize(&builder, &vk, scalars.len());
    let compiled = CompiledTrace::new(builder.build());
    let public = public_words(&scalars);
    let samples = if std::env::var_os("BN254_BATCH_SHARED").is_some() {
        1
    } else {
        4
    };
    for sample in 0..samples {
        let bytes = std::fs::read(dir.join(format!("batch-sample-{sample}.bin"))).unwrap();
        assert!(compiled.verify(&bytes, &public));
        batch_outer_controls(&compiled, &bytes, &public);
        println!("BATCH_RELOADED count={} sample={sample}", scalars.len());
    }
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
    for p in v.k {
        g1(&mut words, p);
    }
    words.push(ps.len() as u64);
    for (p, x) in ps.iter().zip(xs) {
        if !omit_a {
            g1(&mut words, p.a);
        }
        g2(&mut words, p.b);
        g1(&mut words, p.c);
        words.extend(x.into_bigint().0);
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
    for ((p, x), rho) in ps.iter().zip(xs).zip(weights) {
        left.extend([
            (p.a * rho).into_affine(),
            ((v.k[0] + v.k[1] * x) * rho).into_affine(),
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
    assert!(ps.iter().all(|p| !native(&v, p, x)));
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
    assert!(ps.iter().all(|p| !native(&v, p, x)));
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
        assert!(!native(&v, &bad[bad_index], x));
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
    assert!(!native(&v, &p, x));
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
        assert!(!native(&v, &bad, x));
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
    assert!(!native(&wrong_key, &p, x));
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
