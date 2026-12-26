//! End-to-end validation of the client-proof disk cache with canonical Stage A.
//!
//! ```text
//! cargo run --release -p flock-lnps-agg --example akita_agg_from_cache -- [N] [--path PATH]
//! ```
//!
//! Loads `cache/client_proofs_n{N}.bin` (see `gen_client_proofs`), builds
//! `AkitaAggProver::from_pinned_catalog(nv_g)` and runs `unpack_and_sanitize_proofs` ->
//! `stream_pack_slots_cpu` -> `prove_witness` -> `AkitaAggVerifier::verify`.


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[path = "common/client_cache.rs"]
mod client_cache;

use client_cache::{default_cache_path, load_client_proofs_with_header};
use lnps_batch_statement::layout::{PublicMatrices, batch_nv_gv};
use lnps_akita_agg::{
    SlotStatus, AkitaAggBundle, AkitaAggProver, AkitaAggVerifier, stream_pack_slots_cpu,
};
use lnps_zk::{ClientPublicParams, prove_client_proof};
use lnps_spend_circuit::SpendWitness;
use lnps_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs};
use std::path::PathBuf;
use std::time::Instant;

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

fn print_bundle(label: &str, b: &AkitaAggBundle) {
    println!(
        "[{label}] commit {:.3}s  stmt {:.3}s  pcs {:.3}s  (total {:.3}s); nv_g={} nv_v={} stmt_proof={} B pcs_proof={} B ({:.2} KiB)",
        b.commit_seconds,
        b.statement_seconds,
        b.pcs_prove_seconds,
        b.commit_seconds + b.statement_seconds + b.pcs_prove_seconds,
        b.public_inputs.nv_g,
        b.public_inputs.nv_v,
        b.proof.statement_proof_bytes,
        b.proof.pcs_proof_bytes,
        b.proof.pcs_proof_bytes as f64 / 1024.0
    );
}

fn run_split(
    prover: &AkitaAggProver,
    pp: &ClientPublicParams,
    raw: &[(PublicInputs, ClientPqProof)],
    dummy: &ClientPqProof,
    n_real: usize,
    n_dummy: usize,
) {
    let t_all = Instant::now();
    let t = Instant::now();
    let matrices = PublicMatrices::from_client_pp(pp);
    let t_mat = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (sanitized, status) = prover
        .unpack_and_sanitize_proofs(pp, &matrices, raw, dummy)
        .expect("unpack_and_sanitize_proofs");
    let t_san = t.elapsed().as_secs_f64();
    let pubs: Vec<PublicInputs> = sanitized.iter().map(|s| s.pub_inputs).collect();
    let t = Instant::now();
    let witness = stream_pack_slots_cpu(pp, &sanitized).expect("stream_pack_slots_cpu");
    let digests = witness.digests().to_vec();
    let t_pack = t.elapsed().as_secs_f64();
    drop(sanitized);
    let t = Instant::now();
    let bundle = prover
        .prove_witness(pp, &matrices, &witness)
        .expect("prove_witness");
    let t_prove = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let verifier = AkitaAggVerifier::from_pinned_catalog(prover.verifier_setup.clone())
        .expect("AkitaAggVerifier");
    verifier
        .verify(
            pp,
            &matrices,
            &pubs,
            &digests,
            &bundle.public_inputs,
            &bundle.proof,
        )
        .expect("Stage-A verify");
    let t_ver = t.elapsed().as_secs_f64();
    let total = t_all.elapsed().as_secs_f64();

    check_status("split", &status, n_real, n_dummy);
    println!(
        "[split] matrices {t_mat:.3}s  sanitize+verify-clients {t_san:.3}s ({:.3} ms/slot wall)  pack {t_pack:.3}s  prove_witness {t_prove:.3}s  stage-A verify {t_ver:.3}s  TOTAL {total:.3}s",
        t_san * 1e3 / raw.len() as f64
    );
    print_bundle("split", &bundle);
}

fn main() {
    let mut n: usize = 65_536;
    let mut path: Option<PathBuf> = None;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--path" => path = Some(PathBuf::from(it.next().expect("--path PATH"))),
            s if !s.starts_with("--") => n = s.parse().expect("N"),
            other => panic!("unknown argument {other}"),
        }
    }
    let path = path.unwrap_or_else(|| default_cache_path(n));
    println!(
        "threads = {}, cache = {}",
        rayon::current_num_threads(),
        path.display()
    );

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
    let dummy = prove_client_proof(&pp, &DUMMY_NOOP_PUB, &SpendWitness::dummy_noop(), &[0x66u8; 32])
        .expect("prove dummy");
    let (nv_g, nv_v) = batch_nv_gv(n).expect("batch_nv_gv");
    println!(
        "pp + dummy in {:.2}s; nv_g = {nv_g}, nv_v = {nv_v}",
        t.elapsed().as_secs_f64()
    );

    let t = Instant::now();
    let prover = AkitaAggProver::from_pinned_catalog(nv_g).expect("AkitaAggProver");
    println!(
        "AkitaAggProver::from_pinned_catalog({nv_g}) in {:.2}s",
        t.elapsed().as_secs_f64()
    );

    run_split(&prover, &pp, &raw, &dummy, n_real, n_dummy);
    println!("VmHWM after split: {} MiB", vm_hwm_kib() / 1024);
    println!("akita_agg_from_cache OK (N = {n})");
}
