#[path = "support/snarkpack_run/mod.rs"]
mod run;

// The timed producer and its protected children allocate through mimalloc with default settings.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_bn254::snarkpack::circuit::{EnforcedAttempt, profile_preflight};

#[test]
fn selected_cases_default_keeps_all_sixteen_shapes() {
    assert_eq!(
        run::campaign::selected_cases(None).unwrap(),
        vec![
            2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536
        ]
    );
}

#[test]
fn selected_cases_selects_representative_slice_exactly() {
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
}

#[test]
fn selected_cases_rejects_empty_entries() {
    for input in ["", ",", ",2", "2,", "2,,256"] {
        assert!(
            run::campaign::selected_cases(Some(input)).is_err(),
            "{input:?}"
        );
    }
}

#[test]
fn selected_cases_rejects_duplicates() {
    for input in ["2,2", "2,256,256", "65536,65536"] {
        assert!(
            run::campaign::selected_cases(Some(input)).is_err(),
            "{input:?}"
        );
    }
}

#[test]
fn selected_cases_rejects_nonpowers_and_out_of_capacity() {
    for input in ["0", "1", "3", "2,255", "65535", "131072", "2,65536,131072"] {
        assert!(
            run::campaign::selected_cases(Some(input)).is_err(),
            "{input:?}"
        );
    }
}

#[test]
fn selected_cases_rejects_unsorted_input() {
    for input in ["256,2", "2,65536,256", "65536,256,2"] {
        assert!(
            run::campaign::selected_cases(Some(input)).is_err(),
            "{input:?}"
        );
    }
}

#[test]
fn selected_cases_rejects_malformed_numbers() {
    for input in [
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
            run::campaign::selected_cases(Some(input)).is_err(),
            "{input:?}"
        );
    }
}

#[test]
fn selected_cases_sp_powers_rejects_before_artifacts_or_children() {
    for input in ["2,256,2", "02", "000256", "2,0256", "02,0256"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sp_powers",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("SP_CASES", input)
            .env_remove("SP_ARTIFACT_DIR")
            .output()
            .unwrap();
        assert!(!output.status.success(), "{input:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 failed"));
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("invalid caller SP_CASES"),
            "{input:?}: {}",
            String::from_utf8_lossy(&output.stderr)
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
fn saved_outer_replay_rejects_suffix_before_verifier() {
    let proof = include_bytes!("../testdata/snarkpack/registered-hash-proof.bin");
    let mut suffix = proof.to_vec();
    suffix.push(0);
    // Semantic RED was backend bincode accepting this valid proof plus suffix.
    assert!(run::read_saved(&suffix[..], suffix.len() as u64).is_err());
}

#[test]
fn production_guard_keeps_unregistered_m45_failclosed() {
    let mut g = run::small_geometry();
    profile_preflight(&g).unwrap();
    g.dense_words = (1usize << 37) + 1;
    g.committed_words = 1 << 38;
    assert!(profile_preflight(&g).unwrap_err().contains("m45"));
}

#[test]
fn strict_replay_bounds_truncation_and_roundtrip() {
    let proof = include_bytes!("../testdata/snarkpack/registered-hash-proof.bin");
    let max = proof.len() as u64;
    assert_eq!(run::read_saved(&proof[..], max).unwrap(), proof);
    assert!(run::read_saved(&proof[..], max - 1).is_err());
    for cut in [0, 1, proof.len() - 1] {
        assert!(run::read_saved(&proof[..cut], max).is_err());
    }
    assert!(run::read_saved(&[255u8; 16][..], max).is_err());
    assert!(run::read_saved(&proof[..], u64::MAX).is_err());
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
fn producer_executable_allocates_through_mimalloc() {
    // Verbose output is a probe-only option; the measured children never set it.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "timing_rejects_overlap_and_overflow", "--nocapture", "--test-threads=1"])
        .env("MIMALLOC_VERBOSE", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("mimalloc: process init"), "{stderr}");
}

#[test]
fn small_actual_backend_prove_save_reload_timing_and_hostile_bindings() {
    let exe = std::env::current_exe().unwrap();
    let replay = std::path::PathBuf::from(
        std::env::var("SP_REPLAY_EXE")
            .expect("independently source-built replay executable required"),
    );
    assert_ne!(exe.canonicalize().unwrap(), replay.canonicalize().unwrap());
    let dir = std::env::temp_dir().join(format!("snarkpack-run-small-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    assert!(run::resources::run(&exe, "sp_small_produce", &dir, &[]).unwrap());
    assert!(run::resources::run(&replay, "sp_small_reload", &dir, &[]).unwrap());
    let replay: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("replay.json")).unwrap()).unwrap();
    assert_eq!(replay["samples"], 4);
    assert_eq!(replay["verified"], true);
    println!(
        "SMALL_BACKEND_CONTROLS_AND_RELOAD artifacts={} full_sp=false",
        dir.display()
    );
}

#[test]
#[ignore = "small actual backend producer; never a full aggregate proof"]
fn sp_small_produce() {
    use std::{fs::File, time::Instant};
    let (c, public, w, admission, geometry) = run::fixtures::small_backend();
    assert!(c.check(&w));
    let dir = std::path::PathBuf::from(std::env::var("SP_ARTIFACT_DIR").unwrap());
    for i in 0..4 {
        admission.recheck(&geometry).unwrap();
        let start = Instant::now();
        let (bytes, backend) = c.prove_with_timings(&w);
        let joint = start.elapsed().as_nanos();
        admission.recheck(&geometry).unwrap();
        let ledger = run::timing(0, 0, &backend, joint).unwrap();
        assert!(backend.prepare_ns > 0 && backend.pack_ns > 0 && backend.prove_ns > 0);
        let path = dir.join(format!("outer-{i}.bin"));
        run::save_new(&path, &bytes);
        let max = bytes.len() as u64;
        let saved = run::read_saved(File::open(&path).unwrap(), max).unwrap();
        let rejections = run::hostile(&saved, &public, |bytes, public| {
            admission.recheck(&geometry).unwrap();
            let valid = run::read_saved(bytes, max).is_ok() && c.verify(bytes, public);
            admission.recheck(&geometry).unwrap();
            valid
        });
        assert!(rejections >= 16);
        run::save_json(
            &dir.join(format!("sample-{i}.json")),
            &serde_json::json!({
            "max_bytes":max,"pid":std::process::id(),"warmup":i==0,"timing":ledger,"hostile_rejections":rejections}),
        );
        println!(
            "SMALL_BACKEND sample={i} actual_proof=true hostile_rejections={rejections} timing={ledger}"
        );
    }
}

#[test]
#[ignore = "internal fresh-process small fixture replay; never a full aggregate proof"]
fn sp_small_reload() {
    let dir = std::path::PathBuf::from(std::env::var("SP_ARTIFACT_DIR").unwrap());
    let (c, public, _, admission, geometry) = run::fixtures::small_backend();
    let max = 64 << 20;
    for i in 0..4 {
        let bytes = run::read_saved(
            std::fs::File::open(dir.join(format!("outer-{i}.bin"))).unwrap(),
            max,
        )
        .unwrap();
        admission.recheck(&geometry).unwrap();
        assert!(c.verify(&bytes, &public));
        let attacks = run::hostile(&bytes, &public, |b, p| {
            admission.recheck(&geometry).unwrap();
            let valid = run::read_saved(b, max).is_ok() && c.verify(b, p);
            admission.recheck(&geometry).unwrap();
            valid
        });
        assert!(attacks >= 16);
    }
    admission.recheck(&geometry).unwrap();
    run::save_json(
        &dir.join("replay.json"),
        &serde_json::json!({"samples":4,"verified":true,"pid":std::process::id()}),
    );
    println!("SMALL_FRESH_RELOAD source_publics=true strict_reader=true full_sp=false");
}

#[test]
fn actual_os_finite_process_cap_positive_negative_and_supervisor_survives() {
    const CAP: u64 = 128 << 20;
    // Each case must be decided by its own request: the positive one fits under the cap with
    // this much to spare and the negative one exceeds it by at least as much, measured from
    // the address space the child holds just before it allocates.
    const MARGIN: u64 = 16 << 20;
    for (bytes, success) in [(64u64 << 20, true), (512 << 20, false)] {
        let output = std::process::Command::new("prlimit")
            .arg(format!("--as={CAP}:{CAP}"))
            .arg("--")
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sp_os_allocate",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("SP_TEST_ALLOCATE_BYTES", bytes.to_string())
            // glibc gives the test thread its own malloc arena. Under this cap it keeps the
            // arena's 64 MiB reservation only when the kernel places it on a 64 MiB boundary,
            // so the child would start from either about 18 or about 82 MiB of address space.
            .env("GLIBC_TUNABLES", "glibc.malloc.arena_max=1")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        let before = text
            .split("ADDRESS_SPACE_BEFORE=")
            .nth(1)
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .expect("child reports its address space before allocating");
        if success {
            assert!(
                before + bytes + MARGIN <= CAP,
                "positive case not under the cap: {before}"
            );
        } else {
            assert!(
                before + bytes >= CAP + MARGIN,
                "negative case not over the cap: {before}"
            );
        }
        assert_eq!(
            output.status.success(),
            success,
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(text.contains(if success {
            "TOUCHED"
        } else {
            "CAP_ALLOCATION_DENIED"
        }));
        println!(
            "ACTUAL_RLIMIT_AS cap={CAP} before={before} requested={bytes} success={success} supervisor_alive=true"
        );
    }
}
#[test]
#[ignore = "safely capped allocation child; no proof acceptance"]
fn sp_os_allocate() {
    let bytes = std::env::var("SP_TEST_ALLOCATE_BYTES")
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        bytes > 0 && bytes <= 512 << 20,
        "tiny OS fixture allocation only"
    );
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let before_kib = status
        .lines()
        .find_map(|l| l.strip_prefix("VmSize:"))
        .and_then(|v| v.trim().strip_suffix(" kB"))
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap();
    println!("ADDRESS_SPACE_BEFORE={}", before_kib * 1024);
    let mut data = Vec::<u8>::new();
    if data.try_reserve_exact(bytes).is_err() {
        println!("CAP_ALLOCATION_DENIED");
        panic!("finite allocation limit reached");
    }
    data.resize(bytes, 17);
    std::hint::black_box(&data);
    println!("TOUCHED {}", data.len());
}

#[test]
#[ignore = "protected finite-cap positive worker; no proof claim"]
fn sp_control_positive() {
    let attempt = EnforcedAttempt::current().unwrap();
    assert_eq!(attempt.cap_bytes(), 256 << 20);
    let membership = std::fs::read_to_string("/proc/self/cgroup").unwrap();
    let group = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .unwrap();
    let leaf = std::path::PathBuf::from(format!("/sys/fs/cgroup{group}"));
    for path in [
        leaf.join("memory.max"),
        leaf.parent().unwrap().join("cgroup.procs"),
    ] {
        assert!(std::fs::OpenOptions::new().write(true).open(path).is_err());
    }
    let mut retained = Vec::new();
    for _ in 0..4 {
        attempt.recheck().unwrap();
        retained.push(vec![17u8; 16 << 20]);
        std::hint::black_box(&retained);
        attempt.recheck().unwrap();
    }
    println!(
        "LIVE_PROTECTED_CAP cap={} retained=67108864 escape_denied=true",
        attempt.cap_bytes()
    );
}

#[test]
#[ignore = "mandatory protected cgroup live pair; controller service required"]
fn sp_live_controls() {
    let dir = std::path::PathBuf::from(std::env::var("SP_ARTIFACT_DIR").unwrap());
    assert_eq!(
        std::env::var("SP_MEMORY_MAX_BYTES").unwrap(),
        (256u64 << 20).to_string()
    );
    let exe = std::env::current_exe().unwrap();
    let positive = dir.join("positive");
    std::fs::create_dir(&positive).unwrap();
    assert!(
        run::resources::run(
            &exe,
            "sp_control_positive",
            &positive,
            &[("SP_TEST_ALLOCATE_BYTES", (64u64 << 20).to_string())]
        )
        .unwrap()
    );
    let negative = dir.join("negative");
    std::fs::create_dir(&negative).unwrap();
    let result = run::resources::run(
        &exe,
        "sp_os_allocate",
        &negative,
        &[("SP_TEST_ALLOCATE_BYTES", (512u64 << 20).to_string())],
    );
    assert!(!result.as_ref().is_ok_and(|v| *v));
    let evidence: serde_json::Value = serde_json::from_slice(
        &std::fs::read(negative.join("resource-sp_os_allocate/result.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(evidence["cleanup"], true);
    assert_eq!(evidence["clean"], false);
    assert_eq!(
        evidence["systemd_result"], "oom-kill",
        "negative must be actual capped OOM, not setup failure"
    );

    println!("LIVE_CGROUP_PAIR supervisor_alive=true; actual capped OOM captured");
}

#[test]
fn partial_or_resource_aborted_batch_cannot_complete() {
    for failure in ["resource", "replay", "profile"] {
        let dir = std::env::temp_dir().join(format!(
            "snarkpack-incomplete-{}-{failure}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).unwrap();
        run::save_json(
            &dir.join("status.json"),
            &serde_json::json!({"state":if failure == "profile" { "NEEDS_PARENT" } else { "produced" }}),
        );
        run::save_json(
            &dir.join("replay.json"),
            &serde_json::json!({"verified":failure != "replay","samples":1}),
        );
        for child in [
            "sp_batch",
            "sp_reload",
            "sp_wrong_contextvk",
            "sp_wrong_contextsrs",
        ] {
            let path = dir.join(format!("resource-{child}"));
            std::fs::create_dir(&path).unwrap();
            run::save_json(
                &path.join("result.json"),
                &serde_json::json!({"clean":failure != "resource", "cleanup":true,"systemd_result":"success"}),
            );
        }
        assert!(run::campaign::finalize_batch(&dir, 2, false, "one").is_err());
        assert!(!dir.join("complete.json").exists());
        assert!(!dir.join("sample-0/timing.json").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

// Existing executable copies are unit files only; these tests never launch them.
fn sample_selector_fixture(label: &str) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!(
        "snarkpack-sample-selector-{}-{label}", std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();
    let producer = dir.join("frozen-producer");
    let replay = dir.join("independent-reader");
    for (path, marker) in [(&producer, b"producer".as_slice()), (&replay, b"reader".as_slice())] {
        std::fs::copy(std::env::current_exe().unwrap(), path).unwrap();
        std::fs::OpenOptions::new().append(true).open(path).unwrap().write_all(marker).unwrap();
    }
    (dir, producer, replay)
}

#[test]
fn sample_selector_passes_and_records_explicit_producer_not_controller() {
    let controller = std::env::current_exe().unwrap().canonicalize().unwrap();
    let (dir, producer, replay) = sample_selector_fixture("explicit");
    let expected = (producer.canonicalize().unwrap(), replay.canonicalize().unwrap());
    let producer_hash = blake3::hash(&std::fs::read(&producer).unwrap()).to_hex().to_string();
    let replay_hash = blake3::hash(&std::fs::read(&replay).unwrap()).to_hex().to_string();
    assert_ne!(controller, expected.0);
    assert_ne!(producer_hash, blake3::hash(&std::fs::read(&controller).unwrap()).to_hex().to_string());
    // This returned pair is passed straight to the protected child calls in samples().
    let selected = run::campaign::sample_executables(&dir, Some(&producer), Some(&replay));
    let record = std::fs::read(dir.join("executables.json")).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(selected.unwrap(), expected, "explicit P must reach child; current_exe is controller C");
    let record: serde_json::Value = serde_json::from_slice(&record.unwrap()).unwrap();
    assert_eq!(record["producer"], "frozen-producer");
    assert_eq!(record["producer_blake3"], producer_hash);
    assert_eq!(record["replay"], "independent-reader");
    assert_eq!(record["replay_blake3"], replay_hash);
}

#[test]
fn sample_selector_rejects_missing_invalid_and_aliased_executables() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let (dir, producer, replay) = sample_selector_fixture("invalid");
    let missing = dir.join("absent");
    let alias = dir.join("reader-symlink");
    let hardlink = dir.join("reader-hardlink");
    let nonexec = dir.join("non-executable");
    symlink(&replay, &alias).unwrap();
    std::fs::hard_link(&replay, &hardlink).unwrap();
    std::fs::write(&nonexec, b"metadata only").unwrap();
    std::fs::set_permissions(&nonexec, std::fs::Permissions::from_mode(0o600)).unwrap();
    let cases = [
        (None, Some(replay.as_path())),
        (Some(producer.as_path()), None),
        (Some(missing.as_path()), Some(replay.as_path())),
        (Some(producer.as_path()), Some(missing.as_path())),
        (Some(replay.as_path()), Some(replay.as_path())),
        (Some(alias.as_path()), Some(replay.as_path())),
        (Some(hardlink.as_path()), Some(replay.as_path())),
        (Some(dir.as_path()), Some(replay.as_path())),
        (Some(producer.as_path()), Some(dir.as_path())),
        (Some(nonexec.as_path()), Some(replay.as_path())),
        (Some(producer.as_path()), Some(nonexec.as_path())),
        (Some(std::path::Path::new("")), Some(replay.as_path())),
    ];
    let results: Vec<_> = cases.into_iter().map(|(p, r)| {
        let result = run::campaign::sample_executables(&dir, p, r);
        let recorded = dir.join("executables.json").exists();
        if recorded { std::fs::remove_file(dir.join("executables.json")).unwrap(); }
        (result, recorded)
    }).collect();
    std::fs::remove_dir_all(&dir).unwrap();
    for (i, (result, recorded)) in results.into_iter().enumerate() {
        assert!(result.is_err() && !recorded, "invalid selection case {i}: {result:?}, recorded={recorded}");
    }
}

// Synthetic metadata fixtures only: no proof bytes, trust generation or timings measured.
fn producer_cell_fixture(label: &str, n: usize) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkpack-sample-completion-{}-{label}", std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();
    run::save_json(&dir.join("status.json"), &serde_json::json!({"state":"produced"}));
    let resource = dir.join("resource-sp_batch");
    std::fs::create_dir(&resource).unwrap();
    run::save_json(&resource.join("result.json"), &serde_json::json!({
        "clean":true,"cleanup":true,"systemd_result":"success"
    }));
    for i in 0..4 {
        let sample = dir.join(format!("sample-{i}"));
        std::fs::create_dir(&sample).unwrap();
        run::save_json(&sample.join("timing.json"), &serde_json::json!({
            "sample":i,"warmup":i==0,"n":n,"verified":true,"outer_bytes":100,
            "native_ns":1,"population_ns":1,"prepare_ns":1,"pack_ns":1,
            "witness_ns":3,"outer_ns":1,"joint_ns":6,"unattributed_ns":1
        }));
    }
    dir
}

fn sample_completion_fixture(label: &str, n: usize) -> std::path::PathBuf {
    let dir = producer_cell_fixture(label, n);
    run::save_json(&dir.join("replay.json"), &serde_json::json!({
        "samples":4,"verified":true,"trust_api_rejections":3
    }));
    let resource = dir.join("resource-sp_reload");
    std::fs::create_dir(&resource).unwrap();
    run::save_json(&resource.join("result.json"), &serde_json::json!({
        "clean":true,"cleanup":true,"systemd_result":"success"
    }));
    for i in 0..4 {
        run::save_json(&dir.join(format!("sample-{i}/replay.json")), &serde_json::json!({
            "verified":true,"hostile_rejections":16,"caller_trust":true,"source_publics":true
        }));
    }
    dir
}

fn set_evidence(dir: &std::path::Path, file: &str, key: &str, value: serde_json::Value) {
    let path = dir.join(file);
    let mut evidence: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    evidence[key] = value;
    std::fs::write(path, serde_json::to_vec(&evidence).unwrap()).unwrap();
}

fn remove_evidence(dir: &std::path::Path, path: &str) {
    let path = dir.join(path);
    if path.is_dir() {
        std::fs::remove_dir_all(path).unwrap();
    } else {
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn sample_completion_accepts_four_samples_without_rebuilt_contexts() {
    for n in [4096, 65536] {
        let dir = sample_completion_fixture(&format!("valid-{n}"), n);
        let full = run::campaign::finalize_batch(&dir, n, false, "samples");
        assert!(full.is_err(), "full gate must still demand rebuilt contexts");
        assert!(!dir.join("complete.json").exists());
        let result = run::campaign::finalize_samples(&dir, n);
        // Cleanup even on semantic RED, so remote retries never reuse stale fixtures.
        let complete = std::fs::read(dir.join("complete.json")).ok();
        for attack in ["vk", "srs"] {
            assert!(!dir.join(format!("wrong-{attack}.json")).exists());
            assert!(!dir.join(format!("resource-sp_wrong_context{attack}")).exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(result.is_ok(), "four valid samples need sample-only completion: {result:?}");
        let complete: serde_json::Value = serde_json::from_slice(&complete.unwrap()).unwrap();
        assert_eq!(complete["n"], n);
        assert_eq!(complete["mixed"], false);
        assert_eq!(complete["samples"], 4);
        assert_eq!(complete["warmup_samples"], 1);
        assert_eq!(complete["timed_samples"], 3);
        assert_eq!(complete["sample_only"], true);
        assert_eq!(complete["independent_reload"], true);
        assert_eq!(complete["full_context_complete"], false);
        assert_eq!(complete["detail"], "sample-only; full rebuilt-context replay deferred to full final gate");
    }
}

#[test]
fn sample_completion_rejects_records_for_another_batch_size() {
    for (recorded, caller) in [(4096, 65536), (65536, 4096), (4096, 2), (4096, 8192), (65536, 32768)] {
        let dir = sample_completion_fixture(&format!("size-{recorded}-{caller}"), recorded);
        let result = run::campaign::finalize_samples(&dir, caller);
        let completed = dir.join("complete.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !completed, "recorded N{recorded} accepted as N{caller}");
    }
}

#[test]
fn sample_completion_rejects_partial_bad_counts_and_failed_evidence() {
    use serde_json::json;
    let mutations = [
        ("status.json", "state", json!("NEEDS_PARENT")),
        ("replay.json", "samples", json!(3)),
        ("replay.json", "samples", json!(5)),
        ("replay.json", "verified", json!(false)),
        ("replay.json", "trust_api_rejections", json!(2)),
        ("resource-sp_batch/result.json", "clean", json!(false)),
        ("resource-sp_batch/result.json", "cleanup", json!(false)),
        ("resource-sp_batch/result.json", "systemd_result", json!("failed")),
        ("resource-sp_reload/result.json", "clean", json!(false)),
        ("resource-sp_reload/result.json", "cleanup", json!(false)),
        ("resource-sp_reload/result.json", "systemd_result", json!("failed")),
        ("sample-3/replay.json", "verified", json!(false)),
        ("sample-3/replay.json", "hostile_rejections", json!(15)),
        ("sample-3/replay.json", "caller_trust", json!(false)),
        ("sample-3/replay.json", "source_publics", json!(false)),
        ("sample-3/timing.json", "verified", json!(false)),
        ("sample-3/timing.json", "n", json!(2)),
        ("sample-3/timing.json", "sample", json!(2)),
        ("sample-3/timing.json", "warmup", json!(true)),
        ("sample-0/timing.json", "warmup", json!(false)),
        ("sample-3/timing.json", "joint_ns", json!(0)),
    ];
    for (i, (file, key, value)) in mutations.into_iter().enumerate() {
        let dir = sample_completion_fixture(&format!("bad-{i}"), 4096);
        let path = dir.join(file);
        let mut evidence: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        evidence[key] = value;
        std::fs::write(path, serde_json::to_vec(&evidence).unwrap()).unwrap();
        let result = run::campaign::finalize_samples(&dir, 4096);
        let completed = dir.join("complete.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !completed, "accepted {file}/{key}");
    }
    for missing in [
        "replay.json", "resource-sp_batch/result.json", "resource-sp_reload/result.json",
        "sample-3/timing.json", "sample-3/replay.json", "sample-3",
    ] {
        let dir = sample_completion_fixture("missing", 4096);
        let path = dir.join(missing);
        if path.is_dir() {
            std::fs::remove_dir_all(path).unwrap();
        } else {
            std::fs::remove_file(path).unwrap();
        }
        let result = run::campaign::finalize_samples(&dir, 4096);
        let completed = dir.join("complete.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !completed, "accepted missing {missing}");
    }
}

#[test]
fn producer_only_completion_accepts_four_verified_samples_without_reload() {
    for n in [4096, 65536] {
        let dir = producer_cell_fixture(&format!("producer-valid-{n}"), n);
        let result = run::campaign::finalize_production(&dir, n);
        let record = std::fs::read(dir.join("producer-only.json")).ok();
        // Producer evidence alone never completes a sample-only cell or a batch.
        let samples = run::campaign::finalize_samples(&dir, n);
        let full = run::campaign::finalize_batch(&dir, n, false, "samples");
        let completed = dir.join("complete.json").exists();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(result.is_ok(), "N{n}: {result:?}");
        assert!(samples.is_err() && full.is_err() && !completed, "N{n}");
        let record: serde_json::Value = serde_json::from_slice(&record.unwrap()).unwrap();
        assert_eq!(record["n"], n);
        assert_eq!(record["mixed"], false);
        assert_eq!(record["samples"], 4);
        assert_eq!(record["warmup_samples"], 1);
        assert_eq!(record["timed_samples"], 3);
        assert_eq!(record["producer_only"], true);
        assert_eq!(record["independent_reload"], false);
        assert_eq!(record["full_context_complete"], false);
        assert!(record.get("sample_only").is_none());
    }
}

#[test]
fn producer_only_completion_rejects_missing_or_unverified_samples() {
    use serde_json::json;
    for missing in ["sample-3", "sample-0/timing.json", "status.json"] {
        let dir = producer_cell_fixture("producer-missing", 4096);
        remove_evidence(&dir, missing);
        let result = run::campaign::finalize_production(&dir, 4096);
        let recorded = dir.join("producer-only.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !recorded, "accepted missing {missing}");
    }
    let mutations = [
        ("status.json", "state", json!("NEEDS_PARENT")),
        ("sample-3/timing.json", "verified", json!(false)),
        ("sample-3/timing.json", "sample", json!(2)),
        ("sample-3/timing.json", "warmup", json!(true)),
        ("sample-0/timing.json", "warmup", json!(false)),
        ("sample-3/timing.json", "joint_ns", json!(0)),
        ("sample-1/timing.json", "outer_bytes", json!(0)),
    ];
    for (i, (file, key, value)) in mutations.into_iter().enumerate() {
        let dir = producer_cell_fixture(&format!("producer-bad-{i}"), 65536);
        set_evidence(&dir, file, key, value);
        let result = run::campaign::finalize_production(&dir, 65536);
        let recorded = dir.join("producer-only.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !recorded, "accepted {file}/{key}");
    }
}

#[test]
fn producer_only_completion_rejects_unclean_producer_resource_result() {
    use serde_json::json;
    let file = "resource-sp_batch/result.json";
    let mutations = [
        ("clean", json!(false)),
        ("cleanup", json!(false)),
        ("systemd_result", json!("oom-kill")),
        ("systemd_result", json!("failed")),
    ];
    for (i, (key, value)) in mutations.into_iter().enumerate() {
        let dir = producer_cell_fixture(&format!("producer-resource-{i}"), 65536);
        set_evidence(&dir, file, key, value);
        let result = run::campaign::finalize_production(&dir, 65536);
        let recorded = dir.join("producer-only.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !recorded, "accepted {key}");
    }
    let dir = producer_cell_fixture("producer-resource-missing", 65536);
    remove_evidence(&dir, file);
    let result = run::campaign::finalize_production(&dir, 65536);
    let recorded = dir.join("producer-only.json").exists();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(result.is_err() && !recorded, "accepted missing resource result");
}

#[test]
fn producer_only_completion_rejects_wrong_batch_size() {
    for (recorded, caller) in [(4096, 65536), (65536, 4096), (4096, 2), (4096, 8192), (65536, 32768)] {
        let dir = producer_cell_fixture(&format!("producer-size-{recorded}-{caller}"), recorded);
        let result = run::campaign::finalize_production(&dir, caller);
        let written = dir.join("producer-only.json").exists();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(result.is_err() && !written, "recorded N{recorded} accepted as N{caller}");
    }
    // One record from another batch inside an otherwise matching cell.
    let dir = producer_cell_fixture("producer-size-mixed", 65536);
    set_evidence(&dir, "sample-2/timing.json", "n", serde_json::json!(4096));
    let result = run::campaign::finalize_production(&dir, 65536);
    let written = dir.join("producer-only.json").exists();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(result.is_err() && !written, "accepted a sample from another batch");
}

#[test]
fn producer_selector_records_explicit_producer_and_rejects_invalid() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, producer, _) = sample_selector_fixture("producer-only");
    let expected = producer.canonicalize().unwrap();
    let producer_hash = blake3::hash(&std::fs::read(&producer).unwrap()).to_hex().to_string();
    let selected = run::campaign::producer_executable(&dir, Some(&producer));
    let record = std::fs::read(dir.join("executables.json")).ok();
    let _ = std::fs::remove_file(dir.join("executables.json"));
    let missing = dir.join("absent");
    let nonexec = dir.join("non-executable");
    std::fs::write(&nonexec, b"metadata only").unwrap();
    std::fs::set_permissions(&nonexec, std::fs::Permissions::from_mode(0o600)).unwrap();
    let invalid: Vec<_> = [
        None,
        Some(std::path::Path::new("")),
        Some(missing.as_path()),
        Some(dir.as_path()),
        Some(nonexec.as_path()),
    ]
    .into_iter()
    .map(|path| {
        let result = run::campaign::producer_executable(&dir, path);
        (result, dir.join("executables.json").exists())
    })
    .collect();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(selected.unwrap(), expected);
    let record: serde_json::Value = serde_json::from_slice(&record.unwrap()).unwrap();
    assert_eq!(record["producer"], "frozen-producer");
    assert_eq!(record["producer_blake3"], producer_hash);
    assert!(record.get("replay").is_none());
    for (i, (result, recorded)) in invalid.into_iter().enumerate() {
        assert!(result.is_err() && !recorded, "invalid producer case {i}: {result:?}");
    }
}

fn sample_entry(test: &str, n: Option<&str>, out: &std::path::Path) -> std::process::Output {
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", test, "--ignored", "--nocapture", "--test-threads=1"])
        .env_clear()
        .env("SP_ARTIFACT_DIR", out);
    if let Some(n) = n {
        child.env("SP_N", n);
    }
    child.output().unwrap()
}

#[test]
fn sample_entries_reject_caller_batch_size_before_artifacts_or_children() {
    let out = std::env::temp_dir().join(format!("snarkpack-sample-n-{}", std::process::id()));
    for test in ["sp_samples", "sp_produce"] {
        for n in [
            None, Some(""), Some("2"), Some("4"), Some("2048"), Some("8192"), Some("32768"),
            Some("04096"), Some("+4096"), Some("4096 "), Some("65535"), Some("65537"), Some("131072"),
        ] {
            let output = sample_entry(test, n, &out);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{test} {n:?}");
            assert!(stderr.contains("invalid caller SP_N"), "{test} {n:?}: {stderr}");
            assert!(!out.exists(), "{test} {n:?} wrote artifacts");
        }
    }
}

#[test]
fn sample_entries_admit_both_batch_sizes_and_require_explicit_producer() {
    for test in ["sp_samples", "sp_produce"] {
        for n in [4096, 65536] {
            let out = std::env::temp_dir().join(format!(
                "snarkpack-sample-n-{}-{test}-{n}", std::process::id()
            ));
            let output = sample_entry(test, Some(n.to_string().as_str()), &out);
            let status = std::fs::read(out.join("status.json")).ok();
            let cell = out.join(format!("ordinary-n{n}")).exists();
            let _ = std::fs::remove_dir_all(&out);
            assert!(output.status.success(), "{test} N{n}: {}", String::from_utf8_lossy(&output.stderr));
            let status: serde_json::Value = serde_json::from_slice(&status.unwrap()).unwrap();
            assert_eq!(status["state"], "NEEDS_PARENT", "{test} N{n}");
            assert_eq!(status["detail"], "missing caller SP_PRODUCER_EXE", "{test} N{n}");
            assert!(!cell, "{test} N{n} created a cell without a producer");
        }
    }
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

fn metadata_selection() -> [(&'static str, String); 3] {
    [("SP_N", "4096".into()), ("SP_FIXTURE", "ordinary".into()),
        ("SP_BATCH_MODE", "metadata".into())]
}

#[test]
fn metadata_selection_is_exact() {
    let selection = metadata_selection();
    assert_eq!(run::campaign::selected_cases(Some(&selection[0].1)).unwrap(), vec![4096]);
    assert_eq!(selection[1], ("SP_FIXTURE", "ordinary".to_owned()));
    assert_eq!(selection[2], ("SP_BATCH_MODE", "metadata".to_owned()));
}

#[test]
#[ignore = "controller-only protected ordinary4096 geometry; no proof"]
fn sp_metadata() {
    use std::{env, fs, path::PathBuf};
    let out = PathBuf::from(env::var("SP_ARTIFACT_DIR").expect("caller artifacts"));
    let mut extra = metadata_selection().to_vec();
    for key in ["SP_SRS_PATH", "SP_PIN_PATH", "SP_INPUT_PATH", "SP_INPUT_PIN_PATH"] {
        extra.push((key, env::var(key).unwrap_or_else(|_| panic!("missing caller {key}"))));
    }
    fs::create_dir_all(&out).unwrap();
    let cell = out.join("ordinary-n4096");
    fs::create_dir(&cell).unwrap();
    assert!(run::resources::run(&env::current_exe().unwrap(), "sp_batch", &cell, &extra)
        .expect("protected metadata child"), "metadata child did not exit cleanly");
    let read = |name| -> serde_json::Value {
        serde_json::from_slice(&fs::read(cell.join(name)).unwrap()).unwrap()
    };
    assert_eq!(read("status.json")["state"], "metadata");
    let geometry = read("geometry.json");
    assert_eq!(geometry["n"], 4096);
    assert_eq!(geometry["mixed"], false);
    assert!(geometry["dense_words"].as_u64().unwrap() > 0);
    assert!(!geometry["tables"].as_array().unwrap().is_empty());
    run::save_json(&out.join("status.json"), &serde_json::json!({
        "state":"metadata_complete", "n":4096,
        "detail":"geometry only; no proof attempted", "actual_proof":false,
        "geometry":"ordinary-n4096/geometry.json"
    }));
    println!("metadata_complete: geometry only; no proof attempted");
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
#[ignore = "one full joint B2 plus own-key mixed B4 proof and independent hostile reload"]
fn sp_one() {
    run::campaign::one();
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
fn input_cache_batch_requires_explicit_caller_paths_before_resources() {
    for missing in ["SP_INPUT_PATH", "SP_INPUT_PIN_PATH"] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "sp_batch", "--ignored", "--nocapture", "--test-threads=1"])
            .env("SP_INPUT_PATH", "unused-cache")
            .env("SP_INPUT_PIN_PATH", "unused-caller-pin")
            .env_remove(missing)
            .env_remove("SP_N")
            .env_remove("SP_FIXTURE");
        let output = child.output().unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(&format!("missing caller {missing}")), "{stderr}");
    }
}

#[test]
fn input_cache_campaign_rejects_unsupported_contexts_before_resources() {
    let unsupported = "cached campaign requires ordinary N4096 or N65536";
    for (n, fixture, error) in [
        ("2", "ordinary", unsupported),
        ("4", "ordinary", unsupported),
        ("8", "ordinary", unsupported),
        ("8192", "ordinary", unsupported),
        ("32768", "ordinary", unsupported),
        ("4", "mixed", unsupported),
        ("4096", "mixed", "mixed own-key gate uses B4"),
        ("65536", "mixed", "mixed own-key gate uses B4"),
        ("", "ordinary", "invalid caller SP_N"),
        ("not-a-count", "ordinary", "invalid caller SP_N"),
        ("0", "ordinary", "invalid trusted batch"),
        ("1", "ordinary", "invalid trusted batch"),
        ("3", "ordinary", "invalid trusted batch"),
        ("65535", "ordinary", "invalid trusted batch"),
        ("65537", "ordinary", "invalid trusted batch"),
        ("131072", "ordinary", "invalid trusted batch"),
        ("65536", "unknown", "unknown source fixture"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "sp_batch", "--ignored", "--nocapture", "--test-threads=1"])
            .env_clear()
            .env("SP_INPUT_PATH", "unused-cache")
            .env("SP_INPUT_PIN_PATH", "unused-caller-pin")
            .env("SP_N", n)
            .env("SP_FIXTURE", fixture)
            .env_remove("SP_SRS_PATH")
            .env_remove("SP_PIN_PATH")
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(error), "N{n} {fixture}: {stderr}");
        assert!(!stderr.contains("enforced resource controls"), "{stderr}");
    }
}

#[test]
fn input_cache_campaign_supported_counts_reach_resource_guard() {
    for n in [4096, 65536] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "sp_batch", "--ignored", "--nocapture", "--test-threads=1"])
            .env_clear()
            .env("SP_INPUT_PATH", "unused-cache")
            .env("SP_INPUT_PIN_PATH", "unused-caller-pin")
            .env("SP_N", n.to_string())
            .env("SP_FIXTURE", "ordinary")
            .output().unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("enforced resource controls"), "N{n}: {stderr}");
    }
}

#[test]
fn input_cache_decoder_supported_counts_reach_exact_length_check() {
    let (vk, _, _) = run::fixtures::original(false);
    for n in [2, 4, 4096, 65536] {
        assert_eq!(run::fixtures::decode_input_cache(&[], [0; 32], n, &vk, &[]).err(),
            Some("input cache exact length"), "N{n}");
    }
    for n in [0, 1, 3, 8, 2048, 8192, 65535, 65537, 131072, usize::MAX] {
        assert_eq!(run::fixtures::decode_input_cache(&[], [0; 32], n, &vk, &[]).err(),
            Some("input cache supports unit N2/N4 or campaign N4096/N65536"), "N{n}");
    }
}

#[test]
fn input_cache_campaign_counts_decode_repeated_source_proof_codec_only() {
    use run::fixtures as f;
    use flock_bn254::snarkpack::wire;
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
        for point in vk.k {
            words.extend(wire::G1::from_value(point).unwrap().words());
        }
        words.extend(&public);
        for _ in 0..n { words.extend(&proof_words); }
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
                assert_eq!(f::input_proof_words(a).unwrap(), f::input_proof_words(b).unwrap());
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
    use run::fixtures as f;
    use ark_ec::{AffineRepr, CurveGroup};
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
    for (word, value, error) in [(0, 2, "input cache count"), (1, 1, "input cache VK"),
        (79 + 12, 16, "input cache publics")] {
        let mut copy = bytes.clone();
        copy[8 * word..8 * word + 8].copy_from_slice(&u64::to_le_bytes(value));
        let digest = *blake3::hash(&copy).as_bytes();
        assert_eq!(f::decode_input_cache(&copy, digest, 4, &vk, &public).err(), Some(error));
    }
    let forged = dir.join("forged.bin");
    let mut copy = bytes.clone();
    // A different, canonical point vector still needs the external caller pin.
    let start = 8 * (79 + 16);
    copy.copy_within(start..start + 35 * 8, start + 35 * 8);
    std::fs::write(&forged, &copy).unwrap();
    assert_eq!(f::load_input_cache(&forged, &pin_path, 4, &vk, &public).err(), Some("input cache caller pin"));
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
    use run::fixtures as f;
    use ark_ff::PrimeField;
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
        assert_eq!(f::decode_input_cache(&copy, digest, 2, &vk, &public).err(), Some(error));
    };
    let last = 79 + 8 + 35;
    for (offset, len) in [(0, 9), (9, 17), (26, 9)] {
        let base = 8 * (last + offset);
        let mut copy = bytes.clone();
        copy[base..base + len * 8].fill(0);
        copy[base] = 1;
        reject(copy, "infinite input proof");
        let mut copy = bytes.clone();
        copy[base + 8..base + 40].copy_from_slice(&flock_bn254::snarkpack::wire::bytes(&ark_bn254::Fq::MODULUS.0));
        reject(copy, "noncanonical Fq");
        let mut copy = bytes.clone();
        copy[base + (len - 1) * 8] ^= 1;
        let digest = *blake3::hash(&copy).as_bytes();
        assert!(f::decode_input_cache(&copy, digest, 2, &vk, &public).is_err());
    }
    let mut copy = bytes.clone();
    copy[79 * 8..83 * 8].copy_from_slice(&flock_bn254::snarkpack::wire::bytes(&ark_bn254::Fr::MODULUS.0));
    reject(copy, "noncanonical Fr");
    // Canonical full-width scalar is checked in full, not truncated to u64.
    let mut copy = bytes.clone();
    copy[80 * 8] = 1;
    reject(copy, "input cache publics");
    // On-curve G2 outside the prime-order subgroup must also reject.
    let bad = (0..100u64).find_map(|i| {
        ark_bn254::G2Affine::get_point_from_x_unchecked(
            ark_bn254::Fq2::new(i.into(), 1u64.into()), false)
            .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
    }).unwrap();
    assert!(bad.is_on_curve());
    let mut raw = vec![0u64];
    for v in [bad.x.c0, bad.x.c1, bad.y.c0, bad.y.c1] { raw.extend(v.into_bigint().0); }
    let mut copy = bytes.clone();
    copy[8 * (last + 9)..8 * (last + 26)].copy_from_slice(&flock_bn254::snarkpack::wire::bytes(&raw));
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
        assert_eq!(f::load_input_cache(&copy_path, &pin_path, 2, &vk, &public).err(), Some("input cache exact length"));
    }
    for tail in [vec![0], vec![0; 8], pin.to_vec()] {
        let mut copy = bytes.clone();
        copy.extend(tail);
        std::fs::write(&copy_path, &copy).unwrap();
        assert_eq!(f::load_input_cache(&copy_path, &pin_path, 2, &vk, &public).err(), Some("input cache exact length"));
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read(&pin_path).unwrap(), pin);
    std::fs::remove_dir_all(dir).unwrap();
}
