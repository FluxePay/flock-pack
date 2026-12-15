#[path = "support/snarkpack_run/mod.rs"]
mod run;

// The timed producer and its protected children allocate through mimalloc with default settings.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_bn254::snarkpack::circuit::{EnforcedAttempt, profile_preflight};

#[test]
fn selected_cases_validation() {
    assert_eq!(
        run::campaign::selected_cases(None).unwrap(),
        vec![
            2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536
        ]
    );
    assert_eq!(
        run::campaign::selected_cases(Some("2,256,65536")).unwrap(),
        vec![2, 256, 65536]
    );
    for n in [2, 256, 65536] {
        assert_eq!(
            run::campaign::selected_cases(Some(&n.to_string())).unwrap(),
            vec![n]
        );
    }
    for invalid in [
        "",
        ",",
        ",2",
        "2,",
        "2,,256",
        "2,2",
        "2,256,256",
        "65536,65536",
        "0",
        "1",
        "3",
        "2,255",
        "65535",
        "131072",
        "2,65536,131072",
        "256,2",
        "2,65536,256",
        "65536,256,2",
        "02",
        "000256",
        "2,0256",
        "02,0256",
        " 2",
        "2 ",
        "2, 256",
        "+2",
        "-2",
        "2.0",
        "0x100",
        "two",
        "999999999999999999999999999999999999",
    ] {
        assert!(
            run::campaign::selected_cases(Some(invalid)).is_err(),
            "{invalid:?}"
        );
    }
}

#[test]
fn direct_unconfined_execution_rejects() {
    let child = std::process::Command::new("prlimit")
        .args(["--as=134217728:134217728", "--"])
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "sp_finite_process_limit",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(String::from_utf8_lossy(&child.stdout).contains("FINITE_PROCESS_LIMIT_REJECTED"));
}

#[test]
#[ignore = "internal actual process-limit denial"]
fn sp_finite_process_limit() {
    assert!(EnforcedAttempt::current().is_err());
    println!("FINITE_PROCESS_LIMIT_REJECTED");
}

#[test]
fn timing_rejects_overlap_and_overflow() {
    use flock_bn254::backend::ProductionTiming;
    let b = ProductionTiming {
        prepare_ns: 3,
        pack_ns: 5,
        prove_ns: 7,
    };
    let value = run::timing(11, 13, &b, 41).unwrap();
    assert_eq!(value["witness_ns"], 21);
    assert_eq!(value["outer_ns"], 7);
    assert_eq!(value["joint_ns"], 41);
    assert_eq!(value["unattributed_ns"], 2);
    assert!(run::timing(11, 13, &b, 38).is_err());
    assert!(run::timing(11, u128::MAX, &b, u128::MAX).is_err());
}

#[test]
fn executable_selectors_validate_and_record() {
    use std::io::Write;
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = std::env::temp_dir().join(format!("snarkpack-selectors-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let producer = dir.join("frozen-producer");
    let replay = dir.join("independent-reader");
    for (path, marker) in [
        (&producer, b"producer".as_slice()),
        (&replay, b"reader".as_slice()),
    ] {
        std::fs::copy(std::env::current_exe().unwrap(), path).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(path)
            .unwrap()
            .write_all(marker)
            .unwrap();
    }
    let expected = (
        producer.canonicalize().unwrap(),
        replay.canonicalize().unwrap(),
    );
    let producer_hash = blake3::hash(&std::fs::read(&producer).unwrap())
        .to_hex()
        .to_string();
    let replay_hash = blake3::hash(&std::fs::read(&replay).unwrap())
        .to_hex()
        .to_string();
    assert_eq!(
        run::campaign::sample_executables(&dir, Some(&producer), Some(&replay)).unwrap(),
        expected
    );
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("executables.json")).unwrap()).unwrap();
    assert_eq!(record["producer"], "frozen-producer");
    assert_eq!(record["producer_blake3"], producer_hash);
    assert_eq!(record["replay"], "independent-reader");
    assert_eq!(record["replay_blake3"], replay_hash);
    std::fs::remove_file(dir.join("executables.json")).unwrap();

    assert_eq!(
        run::campaign::producer_executable(&dir, Some(&producer)).unwrap(),
        expected.0
    );
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("executables.json")).unwrap()).unwrap();
    assert_eq!(record["producer"], "frozen-producer");
    assert_eq!(record["producer_blake3"], producer_hash);
    assert!(record.get("replay").is_none());
    std::fs::remove_file(dir.join("executables.json")).unwrap();

    let missing = dir.join("absent");
    let alias = dir.join("reader-symlink");
    let hardlink = dir.join("reader-hardlink");
    let nonexec = dir.join("non-executable");
    symlink(&replay, &alias).unwrap();
    std::fs::hard_link(&replay, &hardlink).unwrap();
    std::fs::write(&nonexec, b"metadata only").unwrap();
    std::fs::set_permissions(&nonexec, std::fs::Permissions::from_mode(0o600)).unwrap();
    for (p, r) in [
        (None, Some(replay.as_path())),
        (Some(producer.as_path()), None),
        (Some(missing.as_path()), Some(replay.as_path())),
        (Some(replay.as_path()), Some(replay.as_path())),
        (Some(alias.as_path()), Some(replay.as_path())),
        (Some(hardlink.as_path()), Some(replay.as_path())),
        (Some(dir.as_path()), Some(replay.as_path())),
        (Some(nonexec.as_path()), Some(replay.as_path())),
        (Some(std::path::Path::new("")), Some(replay.as_path())),
    ] {
        assert!(run::campaign::sample_executables(&dir, p, r).is_err());
        assert!(!dir.join("executables.json").exists());
    }
    for bad in [
        None,
        Some(std::path::Path::new("")),
        Some(missing.as_path()),
        Some(dir.as_path()),
        Some(nonexec.as_path()),
    ] {
        assert!(run::campaign::producer_executable(&dir, bad).is_err());
        assert!(!dir.join("executables.json").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn completion_finalizers_validate_evidence_and_reject_incomplete() {
    use serde_json::json;
    let make_cell = |label: &str, n: usize, with_reload: bool| {
        let dir = std::env::temp_dir().join(format!(
            "snarkpack-finalize-{}-{label}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).unwrap();
        run::save_json(&dir.join("status.json"), &json!({"state":"produced"}));
        let res = dir.join("resource-sp_batch");
        std::fs::create_dir(&res).unwrap();
        run::save_json(
            &res.join("result.json"),
            &json!({"clean":true,"cleanup":true,"systemd_result":"success"}),
        );
        for i in 0..4 {
            let sample = dir.join(format!("sample-{i}"));
            std::fs::create_dir(&sample).unwrap();
            run::save_json(
                &sample.join("timing.json"),
                &json!({
                    "sample":i,"warmup":i==0,"n":n,"verified":true,"outer_bytes":100,
                    "native_ns":1,"population_ns":1,"prepare_ns":1,"pack_ns":1,
                    "witness_ns":3,"outer_ns":1,"joint_ns":6,"unattributed_ns":1
                }),
            );
        }
        if with_reload {
            run::save_json(
                &dir.join("replay.json"),
                &json!({"samples":4,"verified":true,"trust_api_rejections":3}),
            );
            let res = dir.join("resource-sp_reload");
            std::fs::create_dir(&res).unwrap();
            run::save_json(
                &res.join("result.json"),
                &json!({"clean":true,"cleanup":true,"systemd_result":"success"}),
            );
            for i in 0..4 {
                run::save_json(
                    &dir.join(format!("sample-{i}/replay.json")),
                    &json!({"verified":true,"hostile_rejections":16,"caller_trust":true,"source_publics":true}),
                );
            }
        }
        dir
    };
    let mutate = |dir: &std::path::Path, file: &str, key: &str, value: serde_json::Value| {
        let path = dir.join(file);
        let mut evidence: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        evidence[key] = value;
        std::fs::write(path, serde_json::to_vec(&evidence).unwrap()).unwrap();
    };

    for n in [4096, 65536] {
        // Producer-only succeeds without reload, but cannot satisfy samples or full batch.
        let dir = make_cell(&format!("prod-{n}"), n, false);
        run::campaign::finalize_production(&dir, n).unwrap();
        assert!(dir.join("producer-only.json").exists());
        assert!(run::campaign::finalize_samples(&dir, n).is_err());
        assert!(run::campaign::finalize_batch(&dir, n, false, "samples").is_err());
        assert!(!dir.join("complete.json").exists());
        std::fs::remove_dir_all(&dir).unwrap();

        // Sample-only succeeds with reload, but full batch still requires rebuilt contexts.
        let dir = make_cell(&format!("samp-{n}"), n, true);
        assert!(run::campaign::finalize_batch(&dir, n, false, "samples").is_err());
        run::campaign::finalize_samples(&dir, n).unwrap();
        let complete: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("complete.json")).unwrap()).unwrap();
        assert_eq!(complete["n"], n);
        assert_eq!(complete["sample_only"], true);
        assert_eq!(complete["full_context_complete"], false);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Wrong batch size rejected.
    let dir = make_cell("wrong-size", 4096, true);
    assert!(run::campaign::finalize_samples(&dir, 65536).is_err());
    assert!(run::campaign::finalize_production(&dir, 65536).is_err());
    assert!(run::campaign::finalize_production(&dir, 2).is_err());
    std::fs::remove_dir_all(&dir).unwrap();

    // Key negative evidence mutations rejected.
    for (i, (file, key, value)) in [
        ("status.json", "state", json!("NEEDS_PARENT")),
        ("resource-sp_batch/result.json", "clean", json!(false)),
        ("resource-sp_batch/result.json", "systemd_result", json!("oom-kill")),
        ("resource-sp_reload/result.json", "cleanup", json!(false)),
        ("replay.json", "verified", json!(false)),
        ("replay.json", "trust_api_rejections", json!(2)),
        ("sample-3/replay.json", "hostile_rejections", json!(15)),
        ("sample-3/timing.json", "verified", json!(false)),
        ("sample-3/timing.json", "n", json!(2)),
        ("sample-0/timing.json", "warmup", json!(false)),
        ("sample-3/timing.json", "joint_ns", json!(0)),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = make_cell(&format!("mut-{i}"), 4096, true);
        mutate(&dir, file, key, value);
        assert!(run::campaign::finalize_samples(&dir, 4096).is_err(), "{file}/{key}");
        assert!(!dir.join("complete.json").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Missing file rejected.
    let dir = make_cell("missing", 4096, true);
    std::fs::remove_file(dir.join("sample-3/timing.json")).unwrap();
    assert!(run::campaign::finalize_production(&dir, 4096).is_err());
    assert!(run::campaign::finalize_samples(&dir, 4096).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn production_grinding_guard_in_fresh_process() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "sp_no_grind_guard",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("FLOCK_NO_GRIND", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
}

#[test]
#[ignore = "internal production guard subprocess"]
fn sp_no_grind_guard() {
    assert!(std::env::var_os("FLOCK_NO_GRIND").is_some());
    assert_eq!(
        profile_preflight(&run::small_geometry()).unwrap_err(),
        "strict production grinding required"
    );
}

#[test]
fn os_random_lab_setup_strict_readback_and_power_checks() {
    let dir = std::env::temp_dir().join(format!("snarkpack-run-srs-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("srs.r16");
    let pin_path = dir.join("pin.bin");
    let result = run::campaign::setup_at(4, &path, &pin_path);
    assert_eq!(result["capacity"], 4);
    let (mut srs, pin) = run::campaign::read_srs(&path, &pin_path, 4);
    for (n, mixed) in [(2, false), (4, true)] {
        let (vk, _, _) = run::fixtures::original(mixed);
        let t = flock_bn254::snarkpack::trust::TrustedBundle::new(&vk, &srs, 4, n, pin).unwrap();
        let public = run::fixtures::publics(n, mixed);
        let originals = run::fixtures::originals(n, mixed);
        let aggregate = flock_bn254::snarkpack::native::aggregate(&t, &public, &originals).unwrap();
        flock_bn254::snarkpack::native::verify(&t, &public, &aggregate).unwrap();
        assert_eq!(public.len(), 4 * n);
    }
    let bytes = std::fs::read(&path).unwrap();
    assert!(flock_bn254::snarkpack::trust::decode_srs(&bytes, 2, pin).is_err());
    let mut wrong = pin;
    wrong[0] ^= 1;
    assert!(flock_bn254::snarkpack::trust::decode_srs(&bytes, 4, wrong).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(flock_bn254::snarkpack::trust::decode_srs(&trailing, 4, pin).is_err());
    assert!(flock_bn254::snarkpack::trust::decode_srs(&bytes[..bytes.len() - 1], 4, pin).is_err());
    srs.g_alpha_powers.swap(2, 3);
    assert!(flock_bn254::snarkpack::trust::srs_record(&srs, 4).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "LAB OS-random group-only capacity65536 setup; shared proof.lock"]
fn sp_setup() {
    run::campaign::setup();
}

#[test]
#[ignore = "full geometry only or enforced remote batch; shared proof.lock"]
fn sp_batch() {
    run::campaign::run_batch();
}

#[test]
#[ignore = "independently source-built full outer reload; caller trust and resource controls required"]
fn sp_reload() {
    run::campaign::replay_batch();
}

#[test]
#[ignore = "remote hostile reconstructed outer verifier; resource controls required"]
fn sp_wrong_context() {
    run::campaign::wrong_context();
}

#[test]
#[ignore = "fresh-process powers2; warmup+3 full joint proofs per shape until validated ceiling"]
fn sp_powers() {
    run::campaign::powers();
}

#[test]
#[ignore = "caller SP_N ordinary4096/65536 warmup+3 protected samples and independent reload; full rebuilt contexts deferred; shared proof.lock"]
fn sp_samples() {
    run::campaign::samples();
}

#[test]
#[ignore = "caller SP_N ordinary4096/65536 warmup+3 explicit protected producer samples only; no reload, never a gate; shared proof.lock"]
fn sp_produce() {
    run::campaign::produce();
}

#[test]
#[ignore = "controller-only once-created ordinary N4096/N65536 rescaling; seal cache and external pin after review"]
fn sp_inputs() {
    run::campaign::inputs();
}

#[test]
fn input_cache_decoder_supported_counts_reach_exact_length_check() {
    let (vk, _, _) = run::fixtures::original(false);
    for n in [2, 4, 4096, 65536] {
        assert_eq!(
            run::fixtures::decode_input_cache(&[], [0; 32], n, &vk, &[]).err(),
            Some("input cache exact length"),
            "N{n}"
        );
    }
    for n in [0, 1, 3, 8, 2048, 8192, 65535, 65537, 131072, usize::MAX] {
        assert_eq!(
            run::fixtures::decode_input_cache(&[], [0; 32], n, &vk, &[]).err(),
            Some("input cache supports unit N2/N4 or campaign N4096/N65536"),
            "N{n}"
        );
    }
}

#[test]
fn input_cache_campaign_counts_decode_repeated_source_proof_codec_only() {
    use flock_bn254::snarkpack::wire;
    use run::fixtures as f;
    let (vk, proof, _) = f::original(false);
    let proof_words = f::input_proof_words(&proof).unwrap();
    // Codec-only repetition of compiled ordinary bytes; no inputgen/rescaling.
    for n in [4096, 65536] {
        let public = f::publics(n, false);
        let mut words = vec![n as u64];
        words.extend(wire::G1::from_value(vk.alpha).unwrap().words());
        for point in [vk.beta, vk.gamma, vk.delta] {
            words.extend(wire::G2::from_value(point).unwrap().words());
        }
        for &point in &vk.k {
            words.extend(wire::G1::from_value(point).unwrap().words());
        }
        words.extend(&public);
        for _ in 0..n {
            words.extend(&proof_words);
        }
        let bytes = wire::bytes(&words);
        assert_eq!(bytes.len(), 8 * (79 + 39 * n));
        let pin = *blake3::hash(&bytes).as_bytes();
        let decoded = f::decode_input_cache(&bytes, pin, n, &vk, &public).unwrap();
        assert_eq!(decoded.len(), n);
        for proof in &decoded {
            assert_eq!(f::input_proof_words(proof).unwrap(), proof_words);
        }
    }
}

fn input_cache_test_dir(label: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("snarkpack-input-{label}-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    path
}

#[test]
fn input_cache_once_create_no_clobber_and_canonical_roundtrip() {
    use run::fixtures as f;
    for n in [2, 4] {
        let dir = input_cache_test_dir(&format!("roundtrip-{n}"));
        let path = dir.join("inputs.bin");
        let pin_path = dir.join("caller.pin");
        let pin = f::create_input_cache(&path, &pin_path, n).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(pin, *blake3::hash(&bytes).as_bytes());
        assert_eq!(std::fs::read(&pin_path).unwrap(), pin);
        let (vk, _, _) = f::original(false);
        let public = f::publics(n, false);
        let expected = f::originals(n, false);
        for _ in 0..2 {
            let loaded = f::load_input_cache(&path, &pin_path, n, &vk, &public).unwrap();
            assert_eq!(loaded.len(), n);
            for (a, b) in loaded.iter().zip(&expected) {
                assert_eq!(
                    f::input_proof_words(a).unwrap(),
                    f::input_proof_words(b).unwrap()
                );
            }
        }
        assert!(f::create_input_cache(&path, &pin_path, n).is_err());
        let fresh = dir.join("fresh.bin");
        assert!(f::create_input_cache(&fresh, &pin_path, n).is_err());
        assert!(!fresh.exists());
        let fresh_pin = dir.join("fresh.pin");
        assert!(f::create_input_cache(&path, &fresh_pin, n).is_err());
        assert!(!fresh_pin.exists());
        assert!(f::create_input_cache(&fresh, &fresh, n).is_err());
        assert!(!fresh.exists());
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&path, permissions).unwrap();
        f::load_input_cache(&path, &pin_path, n, &vk, &public).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(std::fs::read(&pin_path).unwrap(), pin);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn input_cache_independent_count_vk_publics_and_external_pin() {
    use ark_ec::{AffineRepr, CurveGroup};
    use run::fixtures as f;
    let dir = input_cache_test_dir("context");
    let path = dir.join("inputs.bin");
    let pin_path = dir.join("caller.pin");
    let pin = f::create_input_cache(&path, &pin_path, 4).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let (mut vk, _, _) = f::original(false);
    let public = f::publics(4, false);
    assert!(f::load_input_cache(&path, &pin_path, 2, &vk, &f::publics(2, false)).is_err());
    let mut wrong_pin = pin;
    wrong_pin[31] ^= 1;
    assert!(f::decode_input_cache(&bytes, wrong_pin, 4, &vk, &public).is_err());
    let mut wrong_public = public.clone();
    wrong_public[12] = 16;
    assert!(f::decode_input_cache(&bytes, pin, 4, &vk, &wrong_public).is_err());
    vk.alpha = (vk.alpha + ark_bn254::G1Affine::generator()).into_affine();
    assert!(f::decode_input_cache(&bytes, pin, 4, &vk, &public).is_err());
    let (vk, _, _) = f::original(false);
    // Recomputed artifact digests cannot authorize artifact-selected context.
    for (word, value, error) in [
        (0, 2, "input cache count"),
        (1, 1, "input cache VK"),
        (79 + 12, 16, "input cache publics"),
    ] {
        let mut copy = bytes.clone();
        copy[8 * word..8 * word + 8].copy_from_slice(&u64::to_le_bytes(value));
        let digest = *blake3::hash(&copy).as_bytes();
        assert_eq!(
            f::decode_input_cache(&copy, digest, 4, &vk, &public).err(),
            Some(error)
        );
    }
    let forged = dir.join("forged.bin");
    let mut copy = bytes.clone();
    // A different, canonical point vector still needs the external caller pin.
    let start = 8 * (79 + 16);
    copy.copy_within(start..start + 35 * 8, start + 35 * 8);
    std::fs::write(&forged, &copy).unwrap();
    assert_eq!(
        f::load_input_cache(&forged, &pin_path, 4, &vk, &public).err(),
        Some("input cache caller pin")
    );
    copy.extend_from_slice(blake3::hash(&copy).as_bytes());
    assert!(f::decode_input_cache(&copy, pin, 4, &vk, &public).is_err());
    for bad_pin in [vec![], vec![0; 31], vec![0; 32], vec![0; 33]] {
        let copy_pin = dir.join("copy.pin");
        std::fs::write(&copy_pin, &bad_pin).unwrap();
        assert!(f::load_input_cache(&path, &copy_pin, 4, &vk, &public).is_err());
    }
    assert!(f::load_input_cache(&path, &path, 4, &vk, &public).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read(&pin_path).unwrap(), pin);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn input_cache_rejects_last_points_noncanonical_fields_infinity_and_full_fr() {
    use ark_ff::PrimeField;
    use run::fixtures as f;
    let dir = input_cache_test_dir("points");
    let path = dir.join("inputs.bin");
    let pin_path = dir.join("caller.pin");
    let pin = f::create_input_cache(&path, &pin_path, 2).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let (vk, _, _) = f::original(false);
    let public = f::publics(2, false);
    let reject = |copy: Vec<u8>, error: &str| {
        // Deliberately repin to exercise decoder validation beyond the hash.
        let digest = *blake3::hash(&copy).as_bytes();
        assert_eq!(
            f::decode_input_cache(&copy, digest, 2, &vk, &public).err(),
            Some(error)
        );
    };
    let last = 79 + 8 + 35;
    for (offset, len) in [(0, 9), (9, 17), (26, 9)] {
        let base = 8 * (last + offset);
        let mut copy = bytes.clone();
        copy[base..base + len * 8].fill(0);
        copy[base] = 1;
        reject(copy, "infinite input proof");
        let mut copy = bytes.clone();
        copy[base + 8..base + 40]
            .copy_from_slice(&flock_bn254::snarkpack::wire::bytes(&ark_bn254::Fq::MODULUS.0));
        reject(copy, "noncanonical Fq");
        let mut copy = bytes.clone();
        copy[base + (len - 1) * 8] ^= 1;
        let digest = *blake3::hash(&copy).as_bytes();
        assert!(f::decode_input_cache(&copy, digest, 2, &vk, &public).is_err());
    }
    let mut copy = bytes.clone();
    copy[79 * 8..83 * 8]
        .copy_from_slice(&flock_bn254::snarkpack::wire::bytes(&ark_bn254::Fr::MODULUS.0));
    reject(copy, "noncanonical Fr");
    // Canonical full-width scalar is checked in full, not truncated to u64.
    let mut copy = bytes.clone();
    copy[80 * 8] = 1;
    reject(copy, "input cache publics");
    // On-curve G2 outside the prime-order subgroup must also reject.
    let bad = (0..100u64)
        .find_map(|i| {
            ark_bn254::G2Affine::get_point_from_x_unchecked(
                ark_bn254::Fq2::new(i.into(), 1u64.into()),
                false,
            )
            .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    assert!(bad.is_on_curve());
    let mut raw = vec![0u64];
    for v in [bad.x.c0, bad.x.c1, bad.y.c0, bad.y.c1] {
        raw.extend(v.into_bigint().0);
    }
    let mut copy = bytes.clone();
    copy[8 * (last + 9)..8 * (last + 26)]
        .copy_from_slice(&flock_bn254::snarkpack::wire::bytes(&raw));
    reject(copy, "invalid G2");
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read(&pin_path).unwrap(), pin);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn input_cache_exact_length_truncation_and_trailing_leave_original_unchanged() {
    use run::fixtures as f;
    let dir = input_cache_test_dir("length");
    let path = dir.join("inputs.bin");
    let pin_path = dir.join("caller.pin");
    let pin = f::create_input_cache(&path, &pin_path, 2).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let (vk, _, _) = f::original(false);
    let public = f::publics(2, false);
    let copy_path = dir.join("copy.bin");
    for cut in [0, 1, 8, bytes.len() - 8, bytes.len() - 1] {
        std::fs::write(&copy_path, &bytes[..cut]).unwrap();
        assert_eq!(
            f::load_input_cache(&copy_path, &pin_path, 2, &vk, &public).err(),
            Some("input cache exact length")
        );
    }
    for tail in [vec![0], vec![0; 8], pin.to_vec()] {
        let mut copy = bytes.clone();
        copy.extend(tail);
        std::fs::write(&copy_path, &copy).unwrap();
        assert_eq!(
            f::load_input_cache(&copy_path, &pin_path, 2, &vk, &public).err(),
            Some("input cache exact length")
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read(&pin_path).unwrap(), pin);
    std::fs::remove_dir_all(dir).unwrap();
}
