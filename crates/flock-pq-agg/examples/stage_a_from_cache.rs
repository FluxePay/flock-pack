//! End-to-end validation of the client-proof disk cache with Stage A.
//!
//! ```text
//! cargo run --release -p flock-pq-agg --example stage_a_from_cache -- [N] [--path PATH]
//!     [--mode split|api|both]
//! ```
//!
//! Loads `cache/client_proofs_n{N}.bin` (see `gen_client_proofs`), builds
//! `StageAProver::from_pinned_catalog(layout.commit_num_vars)` and runs the Milestone-1 batch
//! pipeline with the golden `DUMMY_NOOP_PROOF` (`GOLDEN_DUMMY_NOOP_PROOF_BYTES`):
//!
//! * `api`   : `prover.prove_and_verify_m1_batch(&pp, &raw_slots, &dummy, DEFAULT_BZ_SQ, session)`
//!   (one call; sanitize/pack/verify time = total - commit - sumcheck - pcs).
//! * `split` : exactly the same steps as `prove_and_verify_m1_batch`, called one by one
//!   (`unpack_and_sanitize_m1_proofs` -> `BatchWitnessData::pack` -> `prove_witness` ->
//!   `local_verifier().verify`) so each phase is timed separately.
//!
//! Asserts `num_valid == #real proofs in cache`, `num_dummy_noop == #dummy`, 0 replaced.

#[path = "common/client_cache.rs"]
mod client_cache;

use client_cache::{default_cache_path, load_client_proofs_with_header};
use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
use fluxe_batch_statement::witness::{BatchLayout, BatchPublicMatrices, BatchWitnessData};
use fluxe_stage_a_prover::{
    GOLDEN_DUMMY_NOOP_PROOF_BYTES, SlotStatus, StageABundle, StageAProver,
};
use pq_lnps_zk::{ClientPublicParams, verify_client_proof};
use pq_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs};
use std::path::PathBuf;
use std::time::Instant;

const SESSION: &[u8] = b"FLXCPC-STAGE-A-FROM-CACHE-V1";

fn vm_hwm_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

fn check_status(label: &str, status: &SlotStatus, n_real: usize, n_dummy: usize) {
    println!(
        "[{label}] status: valid={} dummy_noop={} replaced_malformed={} replaced_invalid={} (replaced total {})",
        status.num_valid,
        status.num_dummy_noop,
        status.num_replaced_malformed,
        status.num_replaced_invalid,
        status.replaced_count()
    );
    assert_eq!(status.num_valid, n_real, "num_valid != #real proofs");
    assert_eq!(status.num_dummy_noop, n_dummy, "num_dummy_noop != #dummy proofs");
    assert_eq!(status.replaced_count(), 0, "some slots were replaced");
}

fn print_bundle(label: &str, b: &StageABundle) {
    println!(
        "[{label}] commit {:.3}s  sumcheck {:.3}s  pcs {:.3}s  (commit+sc+pcs {:.3}s); commit_num_vars={} sumcheck_proof={} B pcs_proof={} B ({:.2} KiB)",
        b.commit_seconds,
        b.sumcheck_seconds,
        b.pcs_prove_seconds,
        b.commit_seconds + b.sumcheck_seconds + b.pcs_prove_seconds,
        b.public_inputs.commit_num_vars,
        b.proof.sumcheck_proof_bytes,
        b.proof.pcs_proof_bytes,
        b.proof.pcs_proof_bytes as f64 / 1024.0
    );
}

fn run_split(
    prover: &StageAProver,
    pp: &ClientPublicParams,
    raw: &[(PublicInputs, ClientPqProof)],
    dummy: &ClientPqProof,
    n_real: usize,
    n_dummy: usize,
) {
    let t_all = Instant::now();
    let t = Instant::now();
    let matrices = BatchPublicMatrices::from_m1_params(pp);
    let t_mat = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (sanitized, status) = prover
        .unpack_and_sanitize_m1_proofs(pp, &matrices, raw, dummy)
        .expect("unpack_and_sanitize_m1_proofs");
    let t_san = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let witness = BatchWitnessData::pack(&sanitized, DEFAULT_BZ_SQ).expect("BatchWitnessData::pack");
    let t_pack = t.elapsed().as_secs_f64();
    drop(sanitized);
    let t = Instant::now();
    let bundle = prover.prove_witness(&matrices, &witness, SESSION).expect("prove_witness");
    let t_prove = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let verifier = prover.local_verifier().expect("local_verifier");
    verifier
        .verify(&matrices, &bundle.public_inputs, &bundle.proof, SESSION)
        .expect("Stage-A local verify");
    let t_ver = t.elapsed().as_secs_f64();
    let total = t_all.elapsed().as_secs_f64();

    check_status("split", &status, n_real, n_dummy);
    println!(
        "[split] matrices {t_mat:.3}s  sanitize+verify-clients {t_san:.3}s ({:.3} ms/slot wall)  pack {t_pack:.3}s  prove_witness {t_prove:.3}s  stage-A verify {t_ver:.3}s  TOTAL {total:.3}s",
        t_san * 1e3 / raw.len() as f64
    );
    print_bundle("split", &bundle);
}

fn run_api(
    prover: &StageAProver,
    pp: &ClientPublicParams,
    raw: &[(PublicInputs, ClientPqProof)],
    dummy: &ClientPqProof,
    n_real: usize,
    n_dummy: usize,
) {
    let t = Instant::now();
    let (bundle, status) = prover
        .prove_and_verify_m1_batch(pp, raw, dummy, DEFAULT_BZ_SQ, SESSION)
        .expect("prove_and_verify_m1_batch");
    let total = t.elapsed().as_secs_f64();
    check_status("api", &status, n_real, n_dummy);
    let core = bundle.commit_seconds + bundle.sumcheck_seconds + bundle.pcs_prove_seconds;
    println!(
        "[api] prove_and_verify_m1_batch TOTAL {total:.3}s; non-(commit/sc/pcs) part (matrices+sanitize+pack+verify) {:.3}s",
        total - core
    );
    print_bundle("api", &bundle);
}

fn main() {
    let mut n: usize = 65_536;
    let mut path: Option<PathBuf> = None;
    let mut mode = String::from("split");
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--path" => path = Some(PathBuf::from(it.next().expect("--path PATH"))),
            "--mode" => mode = it.next().expect("--mode split|api|both"),
            s if !s.starts_with("--") => n = s.parse().expect("N"),
            other => panic!("unknown argument {other}"),
        }
    }
    let path = path.unwrap_or_else(|| default_cache_path(n));
    println!("threads = {}, cache = {}", rayon::current_num_threads(), path.display());

    let t = Instant::now();
    let (hdr, raw) = load_client_proofs_with_header(&path).expect("load cache");
    let t_load = t.elapsed().as_secs_f64();
    assert_eq!(raw.len(), n, "cache length != N");
    let n_dummy = raw.iter().filter(|(p, _)| *p == DUMMY_NOOP_PUB).count();
    let n_real = n - n_dummy;
    println!(
        "loaded {} records ({n_real} real, {n_dummy} dummy_noop) in {t_load:.2}s; VmHWM {} MiB",
        raw.len(),
        vm_hwm_kib() / 1024
    );

    let t = Instant::now();
    let pp = ClientPublicParams::from_seed(hdr.pp_seed);
    let dummy = ClientPqProof::from_bytes(GOLDEN_DUMMY_NOOP_PROOF_BYTES).expect("golden dummy");
    verify_client_proof(&DUMMY_NOOP_PUB, &dummy, &pp).expect("golden dummy verifies");
    let layout = BatchLayout::for_batch_size(n).expect("BatchLayout");
    println!("pp + golden dummy in {:.2}s; layout.commit_num_vars = {}", t.elapsed().as_secs_f64(), layout.commit_num_vars);

    let t = Instant::now();
    let prover = StageAProver::from_pinned_catalog(layout.commit_num_vars).expect("StageAProver");
    println!("StageAProver::from_pinned_catalog({}) in {:.2}s", layout.commit_num_vars, t.elapsed().as_secs_f64());

    if mode == "split" || mode == "both" {
        run_split(&prover, &pp, &raw, &dummy, n_real, n_dummy);
        println!("VmHWM after split: {} MiB", vm_hwm_kib() / 1024);
    }
    if mode == "api" || mode == "both" {
        run_api(&prover, &pp, &raw, &dummy, n_real, n_dummy);
        println!("VmHWM after api: {} MiB", vm_hwm_kib() / 1024);
    }
    println!("stage_a_from_cache OK (N = {n})");
}
