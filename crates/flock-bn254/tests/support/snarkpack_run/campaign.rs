//! Test-only orchestration. Existing R16/R14/outer bincode formats unchanged.
use super::{admit, fixtures, hostile, read_exact, read_saved, save_json, save_new, timing};
use ark_ec::{AffineRepr, CurveGroup};
use flock_bn254::{
    backend::Geometry,
    snarkpack::{
        circuit::{
            Circuit, EnforcedAttempt, profile_preflight, trace_preflight, validate_outer_proof,
        },
        native,
        trust::{self, TrustedBundle},
        wire::{self, Aggregate},
    },
};
use snarkpack_native::srs::{GenericSRS, setup_fake_srs};
use std::{
    env,
    fs::{self, File},
    path::{Path, PathBuf},
    time::Instant,
};

pub const CAPACITY: usize = 65536;
fn required(key: &str) -> String {
    env::var(key).unwrap_or_else(|_| panic!("missing caller {key}"))
}
fn number(key: &str) -> usize {
    required(key)
        .parse()
        .unwrap_or_else(|_| panic!("invalid caller {key}"))
}
fn artifact_dir() -> PathBuf {
    PathBuf::from(required("SP_ARTIFACT_DIR"))
}
fn batch() -> (usize, bool) {
    let n = number("SP_N");
    wire::batch(n).unwrap();
    assert!(n <= CAPACITY);
    let mixed = match required("SP_FIXTURE").as_str() {
        "ordinary" => false,
        "mixed" => true,
        _ => panic!("unknown source fixture"),
    };
    if mixed {
        assert_eq!(n, 4, "mixed own-key gate uses B4");
    }
    (n, mixed)
}
fn cached_batch() -> (usize, bool) {
    required("SP_INPUT_PATH");
    required("SP_INPUT_PIN_PATH");
    let (n, mixed) = batch();
    assert!(matches!(n, 4096 | 65536) && !mixed, "cached campaign requires ordinary N4096 or N65536");
    (n, mixed)
}
fn input_paths(out: &Path) -> (PathBuf, PathBuf) {
    let path = PathBuf::from(required("SP_INPUT_PATH"));
    let pin = PathBuf::from(required("SP_INPUT_PIN_PATH"));
    let resolved_pin = if pin.exists() {
        pin.canonicalize().unwrap()
    } else {
        pin.parent().unwrap().canonicalize().unwrap().join(pin.file_name().unwrap())
    };
    assert!(!resolved_pin.starts_with(out.canonicalize().unwrap()),
        "input caller pin must live outside proof artifacts");
    (path, pin)
}
pub fn inputs() {
    let (n, _) = cached_batch();
    let out = artifact_dir();
    fs::create_dir_all(&out).unwrap();
    let (path, pin_path) = input_paths(&out);
    let pin = fixtures::create_input_cache(&path, &pin_path, n).unwrap();
    println!("{}", serde_json::json!({"n":n,"blake3":blake3::Hash::from(pin).to_hex().as_str(),
        "valid_rescaling":true,"fresh_groth16_prover":false,"ordinary_equations_checked":n,
        "controller_must_seal_readonly":true}));
}
fn limit() -> u64 {
    let max = required("SP_MAX_PROOF_BYTES").parse().unwrap();
    assert!(max > 0 && max < u64::MAX);
    max
}
fn workers() {
    assert!(
        env::var_os("FLOCK_NO_GRIND").is_none(),
        "strict production grinding required"
    );
    match env::var("RAYON_NUM_THREADS") {
        Ok(v) => {
            let expected: usize = v.parse().expect("invalid caller RAYON_NUM_THREADS");
            assert!(expected > 0, "invalid caller RAYON_NUM_THREADS");
            assert_eq!(
                rayon::current_num_threads(),
                expected,
                "actual Rayon worker count"
            );
        }
        Err(env::VarError::NotPresent) => {
            assert!(rayon::current_num_threads() > 0, "actual Rayon worker count");
        }
        Err(_) => panic!("invalid caller RAYON_NUM_THREADS"),
    }
}

pub fn setup_at(capacity: usize, srs_path: &Path, pin_path: &Path) -> serde_json::Value {
    wire::batch(capacity).unwrap();
    assert_ne!(srs_path, pin_path);
    assert!(
        !srs_path.exists() && !pin_path.exists(),
        "setup destinations must be new"
    );
    let start = Instant::now();
    // Imported LAB-only single-party routine: OS entropy, group output only.
    // Its transient alpha/beta are zeroized by the imported implementation.
    let srs = setup_fake_srs::<ark04_bn254::Bn254, _>(&mut rand08::rngs::OsRng, capacity);
    let generated = start.elapsed().as_nanos();
    let bytes = wire::bytes(&trust::srs_record(&srs, capacity).unwrap());
    let pin = trust::srs_digest(&srs, capacity).unwrap();
    save_new(srs_path, &bytes);
    // Caller must retain this separate trust pin, outside proof artifacts.
    save_new(pin_path, &pin);
    drop(srs);
    drop(bytes);
    let loaded = read_srs(srs_path, pin_path, capacity);
    assert_eq!(loaded.0.g_alpha_powers.len(), 2 * capacity);
    serde_json::json!({"capacity":capacity,"generation_ns":generated,"setup_validation_readback_ns":start.elapsed().as_nanos(),
        "bytes":264+960*capacity,"single_party_lab":true,"os_random":true,"group_only":true,"validated":true})
}
pub fn setup() {
    workers();
    let out = artifact_dir();
    fs::create_dir_all(&out).unwrap();
    let srs = PathBuf::from(required("SP_SRS_PATH"));
    let pin = PathBuf::from(required("SP_PIN_PATH"));
    let report = setup_at(CAPACITY, &srs, &pin);
    save_json(&out.join("setup.json"), &report);
    println!("{report}");
}
pub fn read_srs(
    srs_path: &Path,
    pin_path: &Path,
    capacity: usize,
) -> (GenericSRS<ark04_bn254::Bn254>, [u8; 32]) {
    let pin = read_exact(pin_path, 32).try_into().unwrap();
    let bytes = read_exact(srs_path, 264 + 960 * capacity);
    (trust::decode_srs(&bytes, capacity, pin).unwrap(), pin)
}
fn caller_srs() -> (GenericSRS<ark04_bn254::Bn254>, [u8; 32]) {
    let srs = PathBuf::from(required("SP_SRS_PATH"));
    let pin = PathBuf::from(required("SP_PIN_PATH"));
    let out = artifact_dir().canonicalize().unwrap();
    assert!(
        !pin.canonicalize().unwrap().starts_with(&out),
        "caller pin must live outside proof artifacts"
    );
    assert_ne!(srs.canonicalize().unwrap(), pin.canonicalize().unwrap());
    read_srs(&srs, &pin, CAPACITY)
}

fn geometry(g: &Geometry, c: &Circuit, n: usize, mixed: bool) -> serde_json::Value {
    serde_json::json!({"n":n,"mixed":mixed,"dense_words":g.dense_words,"committed_words":g.committed_words,
        "padded_bits":g.padded_bits,"copy_cells":g.copy_cells,"capacity":g.capacity,"width_sum":g.width_sum,
        "copy_classes":g.copy_classes,"wired_cells":g.wired_cells,"public_words":c.trace.public.len(),
        "operations":c.trace.ops.len(),"terminal_equations":c.endpoints.terminal_lhs.len(),
        "miller_terms":c.endpoints.miller_terms,"separate_g1":true,
        "tables":g.tables.iter().map(|t|serde_json::json!({"kind":format!("{:?}",t.kind),"operations":t.operations,"pack":t.pack,"rows":t.rows,"useful_bits":t.useful_bits,"width":t.width,"ports":t.ports})).collect::<Vec<_>>()})
}
fn emit(t: &TrustedBundle) -> Circuit {
    let c = Circuit::emit(t).unwrap();
    assert_eq!(c.trace.public.len(), 4 * t.n() * t.l());
    assert_eq!(c.endpoints.terminal_lhs.len(), 10);
    assert_eq!(c.endpoints.miller_terms, 18);
    c
}
fn status(out: &Path, state: &str, detail: &str) {
    save_json(
        &out.join("status.json"),
        &serde_json::json!({"state":state,"detail":detail}),
    );
    println!("{state}: {detail}");
}
fn denial(out: &Path, error: &str) {
    // Policy/unsupported-profile denial is not a measured memory ceiling.
    status(out, "NEEDS_PARENT", error);
}

/// One process owns exactly one shape and warmup + three same-shape samples.
/// Orchestrator waits for exit before independent replay, avoiding two live
/// full compiled circuits and preserving real pool history inside the batch.
pub fn run_batch() {
    let (n, mixed) = cached_batch();
    let attempt = EnforcedAttempt::current().expect("enforced resource controls");
    workers();
    let out = artifact_dir();
    fs::create_dir_all(&out).unwrap();
    if let Err(e) = trace_preflight(n, &attempt) {
        denial(&out, &e);
        return;
    }
    let setup_start = Instant::now();
    let (srs, pin) = caller_srs();
    let (vk, _, _) = fixtures::original(mixed);
    let trust = TrustedBundle::new(&vk, &srs, CAPACITY, n, pin).unwrap();
    let public = fixtures::publics(n, mixed);
    // One bounded decode outside all samples; never regenerate or redo the
    // ordinary equations. Native checked conversion stays inside its clock.
    let (input, input_pin) = input_paths(&out);
    let originals = fixtures::load_input_cache(&input, &input_pin, n, &vk, &public).unwrap();
    let c = emit(&trust);
    let g = Geometry::for_trace(&c.trace);
    save_json(&out.join("geometry.json"), &geometry(&g, &c, n, mixed));
    let mode = required("SP_BATCH_MODE");
    assert!(["metadata", "one", "samples"].contains(&mode.as_str()));
    if mode == "metadata" {
        match profile_preflight(&g) {
            Ok(()) => status(&out, "metadata", "geometry only; no proof attempted"),
            Err(e) => denial(&out, &e),
        }
        return;
    }
    let admission = match admit(&g, &attempt) {
        Ok(v) => v,
        Err(e) => {
            denial(&out, &e);
            return;
        }
    };
    let cap_bytes = admission.cap_bytes();
    let compiled = c.compile(admission).unwrap();
    let compile_ns = setup_start.elapsed().as_nanos();
    save_json(
        &out.join("build.json"),
        &serde_json::json!({"setup_fixture_build_ns":compile_ns,"enforced_cap_bytes":cap_bytes,"whole_runtime_upper":null,
        "rayon_workers":rayon::current_num_threads(),"pid":std::process::id(),"strict_grinding":true}),
    );
    let samples = if mode == "one" { 1 } else { 4 };
    let max = limit();
    for i in 0..samples {
        // Consecutive wall boundaries. Native conversion/export are included.
        // prove() population + prepare + pack are witness; backend prove_ns
        // is all remaining proving-region wall including outer serialization.
        let start = Instant::now();
        let aggregate = native::aggregate(&trust, &public, &originals).unwrap();
        let native_ns = start.elapsed().as_nanos();
        let proof = compiled.prove(&trust, &public, &aggregate).unwrap();
        let joint_ns = start.elapsed().as_nanos();
        let mut ledger = timing(
            native_ns,
            proof.population_ns,
            &proof.backend_timing,
            joint_ns,
        )
        .unwrap();
        // Native verifier is a diagnostic, never witness advice or acceptance.
        native::verify(&trust, &public, &aggregate).unwrap();
        assert!(compiled.verify(&trust, &public, &proof.bytes, max).unwrap());
        let dir = out.join(format!("sample-{i}"));
        fs::create_dir(&dir).unwrap();
        save_new(&dir.join("aggregate.r14"), &aggregate.encode(n).unwrap());
        save_new(&dir.join("outer.bin"), &proof.bytes);
        let saved = read_saved(File::open(dir.join("outer.bin")).unwrap(), max).unwrap();
        assert!(compiled.verify(&trust, &public, &saved, max).unwrap());
        ledger["sample"] = i.into();
        ledger["warmup"] = (mode == "samples" && i == 0).into();
        ledger["n"] = n.into();
        ledger["outer_bytes"] = proof.bytes.len().into();
        ledger["verified"] = true.into();
        save_json(&dir.join("timing.json"), &ledger);
        println!("{ledger}");
    }
    status(
        &out,
        "produced",
        "all outer samples verified and saved; independent replay still required",
    );
}

/// Called from an independently source-built integration-test executable.
pub fn replay_batch() {
    let (n, mixed) = cached_batch();
    let attempt = EnforcedAttempt::current().expect("enforced resource controls");
    workers();
    let out = artifact_dir();
    trace_preflight(n, &attempt).unwrap();
    let (srs, pin) = caller_srs();
    let (vk, _, _) = fixtures::original(mixed);
    let trust = TrustedBundle::new(&vk, &srs, CAPACITY, n, pin).unwrap();
    let public = fixtures::publics(n, mixed);
    let (input, input_pin) = input_paths(&out);
    fixtures::load_input_cache(&input, &input_pin, n, &vk, &public).unwrap();
    let c = emit(&trust);
    let g = Geometry::for_trace(&c.trace);
    let compiled = c.compile(admit(&g, &attempt).unwrap()).unwrap();
    let max = limit();
    let samples = match required("SP_BATCH_MODE").as_str() {
        "one" => 1,
        "samples" => 4,
        _ => panic!("replay mode"),
    };
    for i in 0..samples {
        let dir = out.join(format!("sample-{i}"));
        // R14 length is fixed by the caller n, never a file length claim.
        let bytes = read_exact(
            &dir.join("aggregate.r14"),
            3464 + 4192 * wire::batch(n).unwrap(),
        );
        let aggregate = Aggregate::decode(&bytes, n).unwrap();
        native::verify(&trust, &public, &aggregate).unwrap();
        let outer = read_saved(File::open(dir.join("outer.bin")).unwrap(), max).unwrap();
        assert!(compiled.verify(&trust, &public, &outer, max).unwrap());
        let attacks = hostile(&outer, &public, |bytes, public| {
            if trust.publics(public).is_err() || validate_outer_proof(bytes, max).is_err() {
                return false;
            }
            // Resource denial cannot masquerade as a cryptographic rejection.
            compiled.verify(&trust, public, bytes, max).unwrap()
        });
        if mixed {
            let mut swapped = public.clone();
            swapped.rotate_left(4);
            assert!(!compiled.verify(&trust, &swapped, &outer, max).unwrap());
        }
        save_json(
            &dir.join("replay.json"),
            &serde_json::json!({"verified":true,"hostile_rejections":attacks,"caller_trust":true,"source_publics":true,"pid":std::process::id()}),
        );
    }
    // Caller-trust substitutions hit the production CompiledCircuit verifier.
    let outer = read_saved(File::open(out.join("sample-0/outer.bin")).unwrap(), max).unwrap();
    let (mut wrong_vk, _, _) = fixtures::original(mixed);
    wrong_vk.alpha = (wrong_vk.alpha + ark_bn254::G1Affine::generator()).into_affine();
    let wrong_key = TrustedBundle::new(&wrong_vk, &srs, CAPACITY, n, pin).unwrap();
    assert_eq!(
        compiled
            .verify(&wrong_key, &public, &outer, max)
            .unwrap_err(),
        "circuit caller trust mismatch"
    );
    drop(wrong_key);
    // Valid independent complete group bundle with distinct public bases;
    // no secret scalar or seed reconstruction is needed for this trust attack.
    let mut other = srs.clone();
    use ark04_ec::CurveGroup as _;
    for p in other
        .g_alpha_powers
        .iter_mut()
        .chain(&mut other.g_beta_powers)
    {
        *p = (*p * ark04_bn254::Fr::from(2u64)).into_affine();
    }
    for p in other
        .h_alpha_powers
        .iter_mut()
        .chain(&mut other.h_beta_powers)
    {
        *p = (*p * ark04_bn254::Fr::from(3u64)).into_affine();
    }
    let other_pin = trust::srs_digest(&other, CAPACITY).unwrap();
    let wrong_srs = TrustedBundle::new(&vk, &other, CAPACITY, n, other_pin).unwrap();
    assert_eq!(
        compiled
            .verify(&wrong_srs, &public, &outer, max)
            .unwrap_err(),
        "circuit caller trust mismatch"
    );
    drop(wrong_srs);
    drop(other);
    let other_n = if n == 2 { 4 } else { n / 2 };
    let wrong_count = TrustedBundle::new(&vk, &srs, CAPACITY, other_n, pin).unwrap();
    assert_eq!(
        compiled
            .verify(
                &wrong_count,
                &fixtures::publics(other_n, false),
                &outer,
                max
            )
            .unwrap_err(),
        "circuit caller trust mismatch"
    );
    // Also rebuild the actual outer relation under wrong key and SRS below.
    // They run as separate processes to preserve the single-circuit budget.
    save_json(
        &out.join("replay.json"),
        &serde_json::json!({"samples":samples,"verified":true,"trust_api_rejections":3}),
    );
}

/// Full outer verifier under a separately reconstructed wrong caller context.
/// Parent orchestration runs one mutation per fresh child, never simultaneous.
pub fn wrong_context() {
    let (n, mixed) = cached_batch();
    let attempt = EnforcedAttempt::current().expect("enforced resource controls");
    workers();
    let out = artifact_dir();
    trace_preflight(n, &attempt).unwrap();
    let (mut srs, mut pin) = caller_srs();
    let (mut vk, _, _) = fixtures::original(mixed);
    let (input, input_pin) = input_paths(&out);
    fixtures::load_input_cache(&input, &input_pin, n, &vk, &fixtures::publics(n, mixed)).unwrap();
    let attack = required("SP_TRUST_ATTACK");
    match attack.as_str() {
        "vk" => vk.alpha = (vk.alpha + ark_bn254::G1Affine::generator()).into_affine(),
        "srs" => {
            use ark04_ec::CurveGroup as _;
            for p in srs.g_alpha_powers.iter_mut().chain(&mut srs.g_beta_powers) {
                *p = (*p * ark04_bn254::Fr::from(2u64)).into_affine();
            }
            for p in srs.h_alpha_powers.iter_mut().chain(&mut srs.h_beta_powers) {
                *p = (*p * ark04_bn254::Fr::from(3u64)).into_affine();
            }
            pin = trust::srs_digest(&srs, CAPACITY).unwrap();
        }
        _ => panic!("unknown trust attack"),
    }
    let trust = TrustedBundle::new(&vk, &srs, CAPACITY, n, pin).unwrap();
    let public = fixtures::publics(n, mixed);
    let c = emit(&trust);
    let g = Geometry::for_trace(&c.trace);
    save_json(
        &out.join(format!("geometry-{attack}.json")),
        &geometry(&g, &c, n, mixed),
    );
    if required("SP_BATCH_MODE") == "metadata" {
        println!("hostile metadata {attack}: {:?}", profile_preflight(&g));
        return;
    }
    let compiled = c.compile(admit(&g, &attempt).unwrap()).unwrap();
    let outer = read_saved(File::open(out.join("sample-0/outer.bin")).unwrap(), limit()).unwrap();
    assert!(
        !compiled.verify(&trust, &public, &outer, limit()).unwrap(),
        "wrong reconstructed {attack}"
    );
    save_json(
        &out.join(format!("wrong-{attack}.json")),
        &serde_json::json!({"reconstructed_outer_rejected":true}),
    );
}

fn child(
    exe: &Path,
    test: &str,
    out: &Path,
    n: usize,
    mixed: bool,
    mode: &str,
    attack: Option<&str>,
) -> bool {
    let mut extra = vec![
        ("SP_N", n.to_string()),
        (
            "SP_FIXTURE",
            if mixed { "mixed" } else { "ordinary" }.into(),
        ),
        ("SP_BATCH_MODE", mode.into()),
        ("SP_INPUT_PATH", required("SP_INPUT_PATH")),
        ("SP_INPUT_PIN_PATH", required("SP_INPUT_PIN_PATH")),
    ];
    if let Some(attack) = attack {
        extra.push(("SP_TRUST_ATTACK", attack.into()));
    }
    match super::resources::run(exe, test, out, &extra) {
        Ok(clean) => clean,
        Err(e) => {
            eprintln!("incomplete resource-controlled child: {e}");
            false
        }
    }
}
fn executables(out: &Path) -> (PathBuf, PathBuf) {
    let producer = env::current_exe().unwrap().canonicalize().unwrap();
    let replay = PathBuf::from(required("SP_REPLAY_EXE"))
        .canonicalize()
        .unwrap();
    assert_ne!(
        producer, replay,
        "independently source-built child executable required"
    );
    // Artifact records only basenames and hashes, never ambient env or paths.
    save_json(
        &out.join("executables.json"),
        &serde_json::json!({"producer":producer.file_name().unwrap().to_str().unwrap(),"producer_blake3":blake3::hash(&fs::read(&producer).unwrap()).to_hex().as_str(),
        "replay":replay.file_name().unwrap().to_str().unwrap(),"replay_blake3":blake3::hash(&fs::read(&replay).unwrap()).to_hex().as_str()}),
    );
    (producer, replay)
}
// Explicit caller binaries only, never the controller default.
fn caller_executable(path: Option<&Path>, key: &str) -> Result<(PathBuf, fs::Metadata), String> {
    use std::os::unix::fs::MetadataExt;
    let path = path.filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("missing caller {key}"))?;
    let path = path.canonicalize().map_err(|e| format!("{key}: {e}"))?;
    let metadata = fs::metadata(&path).map_err(|e| format!("{key}: {e}"))?;
    if !metadata.is_file() || metadata.mode() & 0o111 == 0 || metadata.len() == 0 {
        return Err(format!("{key}: nonempty executable file required"));
    }
    Ok((path, metadata))
}
fn executable_name(path: &Path) -> Result<String, String> {
    path.file_name().and_then(|v| v.to_str()).map(str::to_owned)
        .ok_or_else(|| "executable basename must be UTF-8".into())
}
fn executable_blake3(path: &Path) -> Result<String, String> {
    Ok(blake3::hash(&fs::read(path).map_err(|e| e.to_string())?).to_hex().to_string())
}
pub(crate) fn sample_executables(
    out: &Path,
    producer: Option<&Path>,
    replay: Option<&Path>,
) -> Result<(PathBuf, PathBuf), String> {
    use std::os::unix::fs::MetadataExt;
    let (producer, producer_metadata) = caller_executable(producer, "SP_PRODUCER_EXE")?;
    let (replay, replay_metadata) = caller_executable(replay, "SP_REPLAY_EXE")?;
    if producer == replay || (producer_metadata.dev(), producer_metadata.ino())
        == (replay_metadata.dev(), replay_metadata.ino())
    {
        return Err("independently source-built child executable required".into());
    }
    save_json(
        &out.join("executables.json"),
        &serde_json::json!({"producer":executable_name(&producer)?,
        "producer_blake3":executable_blake3(&producer)?,
        "replay":executable_name(&replay)?,
        "replay_blake3":executable_blake3(&replay)?}),
    );
    Ok((producer, replay))
}
/// Producer-only selection records the producer alone; there is no reader.
pub(crate) fn producer_executable(out: &Path, producer: Option<&Path>) -> Result<PathBuf, String> {
    let (producer, _) = caller_executable(producer, "SP_PRODUCER_EXE")?;
    save_json(
        &out.join("executables.json"),
        &serde_json::json!({"producer":executable_name(&producer)?,
        "producer_blake3":executable_blake3(&producer)?}),
    );
    Ok(producer)
}

/// Caller-selected ordinary sample cell, parsed before any artifact or child.
fn sample_n() -> usize {
    match env::var("SP_N").as_deref() {
        Ok("4096") => 4096,
        Ok("65536") => 65536,
        _ => panic!("invalid caller SP_N: sample cells require ordinary 4096 or 65536"),
    }
}
fn read_evidence(out: &Path, path: &str) -> Result<serde_json::Value, String> {
    serde_json::from_slice(&fs::read(out.join(path)).map_err(|e| format!("{path}: {e}"))?)
        .map_err(|e| format!("{path}: {e}"))
}
fn clean_child(out: &Path, child: &str) -> Result<(), String> {
    let evidence = read_evidence(out, &format!("resource-{child}/result.json"))?;
    if evidence["clean"] != true
        || evidence["cleanup"] != true
        || evidence["systemd_result"] != "success"
    {
        return Err(format!("resource abort or incomplete {child} child"));
    }
    Ok(())
}
/// The protected `sp_batch` child exited cleanly and saved warm-up + three
/// inline-verified timing records for exactly the caller's `n`.
fn produced_samples(out: &Path, n: usize) -> Result<(), String> {
    if !matches!(n, 4096 | 65536) {
        return Err("sample cells require ordinary N4096 or N65536".into());
    }
    clean_child(out, "sp_batch")?;
    if read_evidence(out, "status.json")?["state"] != "produced" {
        return Err("unsupported profile or incomplete production; inspect child status".into());
    }
    for i in 0..4 {
        let timing = read_evidence(out, &format!("sample-{i}/timing.json"))?;
        if timing["verified"] != true
            || timing["n"] != n
            || timing["sample"] != i
            || timing["warmup"] != (i == 0)
            || ["native_ns", "witness_ns", "outer_ns", "joint_ns", "outer_bytes"]
                .iter().any(|key| timing[key].as_u64().unwrap_or(0) == 0)
        {
            return Err(format!("incomplete verified sample-{i}"));
        }
    }
    Ok(())
}

/// Only the bounded ordinary N4096/N65536 producer/reload pair; never the full gate.
pub fn finalize_samples(out: &Path, n: usize) -> Result<(), String> {
    produced_samples(out, n)?;
    let replay = read_evidence(out, "replay.json")?;
    if replay["verified"] != true
        || replay["samples"] != 4
        || replay["trust_api_rejections"] != 3
    {
        return Err("incomplete production/replay evidence".into());
    }
    clean_child(out, "sp_reload")?;
    for i in 0..4 {
        let replay = read_evidence(out, &format!("sample-{i}/replay.json"))?;
        if replay["verified"] != true
            || replay["hostile_rejections"].as_u64().unwrap_or(0) < 16
            || replay["caller_trust"] != true
            || replay["source_publics"] != true
        {
            return Err(format!("incomplete verified sample-{i}"));
        }
    }
    save_json(
        &out.join("complete.json"),
        &serde_json::json!({"n":n,"mixed":false,"mode":"samples",
        "samples":4,"warmup_samples":1,"timed_samples":3,"sample_only":true,
        "independent_reload":true,"hostile_outer_verifier":true,"full_context_complete":false,
        "detail":"sample-only; full rebuilt-context replay deferred to full final gate"}),
    );
    Ok(())
}

const PRODUCER_ONLY: &str =
    "producer-only timing; outer proofs verified inline by the producer; no independent reload; not a gate";
/// Producer-only cell. Its record name, fields and controller state differ from
/// sample-only and full-gate completion, which both require an independent reload.
pub fn finalize_production(out: &Path, n: usize) -> Result<(), String> {
    produced_samples(out, n)?;
    save_json(
        &out.join("producer-only.json"),
        &serde_json::json!({"n":n,"mixed":false,"mode":"samples",
        "samples":4,"warmup_samples":1,"timed_samples":3,"producer_only":true,
        "independent_reload":false,"hostile_outer_verifier":false,"full_context_complete":false,
        "detail":PRODUCER_ONLY}),
    );
    Ok(())
}

/// Exactly warmup + three samples, with the existing protected children.
pub fn samples() {
    let n = sample_n();
    let out = artifact_dir();
    fs::create_dir_all(&out).unwrap();
    let producer = env::var_os("SP_PRODUCER_EXE").map(PathBuf::from);
    let replay = env::var_os("SP_REPLAY_EXE").map(PathBuf::from);
    let cell = out.join(format!("ordinary-n{n}"));
    let result = (|| -> Result<(), String> {
        let (producer, replay) = sample_executables(
            &out, producer.as_deref(), replay.as_deref(),
        )?;
        fs::create_dir(&cell).map_err(|e| e.to_string())?;
        if !child(&producer, "sp_batch", &cell, n, false, "samples", None) {
            return Err("incomplete resource-controlled producer".into());
        }
        produced_samples(&cell, n)?;
        if !child(&replay, "sp_reload", &cell, n, false, "samples", None) {
            return Err("incomplete resource-controlled independent reload".into());
        }
        finalize_samples(&cell, n)
    })();
    match result {
        Ok(()) => status(
            &out, "samples_complete",
            "sample-only; full rebuilt-context replay deferred to full final gate",
        ),
        Err(e) => denial(&out, &e),
    }
}

/// Warm-up + three timed joint proofs from the explicit protected producer only,
/// for per-candidate timing. Without an independent reload it never completes a
/// sample-only cell or the full gate.
pub fn produce() {
    let n = sample_n();
    let out = artifact_dir();
    fs::create_dir_all(&out).unwrap();
    let producer = env::var_os("SP_PRODUCER_EXE").map(PathBuf::from);
    let cell = out.join(format!("ordinary-n{n}"));
    let result = (|| -> Result<(), String> {
        let producer = producer_executable(&out, producer.as_deref())?;
        fs::create_dir(&cell).map_err(|e| e.to_string())?;
        if !child(&producer, "sp_batch", &cell, n, false, "samples", None) {
            return Err("incomplete resource-controlled producer".into());
        }
        finalize_production(&cell, n)
    })();
    match result {
        Ok(()) => status(&out, "producer_only", &format!("n={n}; {PRODUCER_ONLY}")),
        Err(e) => denial(&out, &e),
    }
}

pub fn finalize_batch(out: &Path, n: usize, mixed: bool, mode: &str) -> Result<(), String> {
    let samples = match mode {
        "one" => 1,
        "samples" => 4,
        _ => return Err("invalid completion mode".into()),
    };
    let read = |path: &str| -> Result<serde_json::Value, String> {
        serde_json::from_slice(&fs::read(out.join(path)).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    };
    if read("status.json")?["state"] != "produced"
        || read("replay.json")?["verified"] != true
        || read("replay.json")?["samples"] != samples
    {
        return Err("incomplete production/replay evidence".into());
    }
    for child in [
        "sp_batch",
        "sp_reload",
        "sp_wrong_contextvk",
        "sp_wrong_contextsrs",
    ] {
        let evidence = read(&format!("resource-{child}/result.json"))?;
        if evidence["clean"] != true
            || evidence["cleanup"] != true
            || evidence["systemd_result"] != "success"
        {
            return Err("resource abort or incomplete child cannot complete a batch".into());
        }
    }
    for i in 0..samples {
        let replay = read(&format!("sample-{i}/replay.json"))?;
        if replay["verified"] != true
            || replay["hostile_rejections"].as_u64().unwrap_or(0) < 16
            || read(&format!("sample-{i}/timing.json"))?["verified"] != true
        {
            return Err("incomplete verified sample".into());
        }
    }
    for attack in ["vk", "srs"] {
        if read(&format!("wrong-{attack}.json"))?["reconstructed_outer_rejected"] != true {
            return Err("missing reconstructed trust rejection".into());
        }
    }
    save_json(
        &out.join("complete.json"),
        &serde_json::json!({"n":n,"mixed":mixed,"mode":mode,
        "independent_reload":true,"hostile_outer_verifier":true}),
    );
    Ok(())
}
fn complete_batch(
    producer: &Path,
    replay: &Path,
    out: &Path,
    n: usize,
    mixed: bool,
    mode: &str,
) -> bool {
    fs::create_dir(out).unwrap();
    if !child(producer, "sp_batch", out, n, mixed, mode, None) {
        return false;
    }
    let status = fs::read(out.join("status.json"))
        .ok()
        .and_then(|v| serde_json::from_slice::<serde_json::Value>(&v).ok());
    if status.as_ref().is_none_or(|v| v["state"] != "produced") {
        return false;
    }
    if !child(replay, "sp_reload", out, n, mixed, mode, None) {
        return false;
    }
    for attack in ["vk", "srs"] {
        if !child(
            replay,
            "sp_wrong_context",
            out,
            n,
            mixed,
            mode,
            Some(attack),
        ) {
            return false;
        }
    }
    match finalize_batch(out, n, mixed, mode) {
        Ok(()) => true,
        Err(e) => {
            eprintln!("NEEDS_PARENT: {e}");
            false
        }
    }
}

/// None keeps all16; SP_CASES selects a strictly increasing comma-separated list.
/// Parsing precedes artifacts/children and never sorts, deduplicates or trims.
pub fn selected_cases(selection: Option<&str>) -> Result<Vec<usize>, String> {
    let Some(selection) = selection else {
        return Ok((1..=CAPACITY.ilog2())
            .map(|exponent| 1usize << exponent)
            .collect());
    };
    let mut cases = Vec::new();
    for token in selection.split(',') {
        if token.is_empty() || !token.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err("expected nonempty comma-separated decimal cases".into());
        }
        let n: usize = token.parse().map_err(|_| "case exceeds usize")?;
        if token != n.to_string() {
            return Err("expected canonical decimal case spelling".into());
        }
        wire::batch(n).map_err(|e| format!("case {n}: {e}"))?;
        if n > CAPACITY {
            return Err(format!("case {n} exceeds setup capacity {CAPACITY}"));
        }
        if cases.last().is_some_and(|previous| *previous >= n) {
            return Err("cases must be strictly increasing; duplicates forbidden".into());
        }
        cases.push(n);
    }
    Ok(cases)
}

pub fn powers() {
    let selection = match env::var("SP_CASES") {
        Ok(value) => Some(value),
        Err(env::VarError::NotPresent) => None,
        Err(_) => panic!("invalid caller SP_CASES: non-UTF8 selection"),
    };
    let cases = selected_cases(selection.as_deref())
        .unwrap_or_else(|e| panic!("invalid caller SP_CASES: {e}"));
    let full_matrix = cases.len() == CAPACITY.ilog2() as usize;
    let out = artifact_dir();
    fs::create_dir_all(&out).unwrap();
    let (p, r) = executables(&out);
    for n in cases {
        if !complete_batch(
            &p,
            &r,
            &out.join(format!("ordinary-n{n}")),
            n,
            false,
            "samples",
        ) {
            status(
                &out,
                "NEEDS_PARENT",
                &format!("n={n}; incomplete cell; inspect child resource evidence"),
            );
            return;
        }
        if n == 2 {
            assert!(
                complete_batch(&p, &r, &out.join("mixed-n4"), 4, true, "one"),
                "incomplete mixed gate; ordinary B2 artifacts saved"
            );
        }
    }
    if full_matrix {
        status(
            &out,
            "setup_ceiling",
            "all powers through 65536 proved, verified, persisted, independently reloaded; validated setup capacity exhausted",
        );
    } else {
        status(
            &out,
            "selected_complete",
            "selected powers proved, verified, persisted, independently reloaded; full matrix not claimed",
        );
    }
}
