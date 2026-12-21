//! Full end-to-end 3-stage pipeline (CPU):
//!   N real `ClientPqProof`s (disk cache, not timed)
//!   -> Stage-A: client pre-check/sanitize + `W_w` pack + v1.1 WBIND digest `D` + Akita prove
//!   -> Stage-B: flock-pack outer proof (all N client BLAKE3 FS checks, WBIND chain, dual-point
//!      Ŵ coupling, full in-circuit Stage-A sumcheck + Akita verifier)
//!   -> outer verify: circuit + public values rebuilt from the PUBLIC statement, `verify() == Ok`.
//!
//! Usage: `cargo run --release -p flock-pq-agg --example e2e_pipeline -- [N] [--path CACHE]`

#[path = "common/client_cache.rs"]
mod client_cache;

use client_cache::{default_cache_path, load_client_proofs_with_header};
use flock_pq_agg::backend::{PreparedStageB, prove_cpu, verify_stage_b};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, build_stage_b_trace, compute_batch_digest,
    slot_from_w_words, stage_a_session,
};
use flock_pq_agg::coupling::SlotInput;
use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
use fluxe_batch_statement::witness::{BatchLayout, BatchPublicMatrices, BatchWitnessData};
use fluxe_stage_a_prover::{GOLDEN_DUMMY_NOOP_PROOF_BYTES, StageAProver};
use pq_lnps_zk::ClientPublicParams;
use pq_wire::{ClientPqProof, DUMMY_NOOP_PUB};
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;

fn vm_hwm_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()))
        })
        .unwrap_or(0)
        / 1024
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
    println!("threads={} cache={}", rayon::current_num_threads(), path.display());

    // ---- Setup (not timed): cached real client proofs, public params, pinned Akita setup ----
    let t = Instant::now();
    let (hdr, raw) = load_client_proofs_with_header(&path).expect("load cache");
    assert_eq!(raw.len(), n, "cache length != N");
    let n_dummy = raw.iter().filter(|(p, _)| *p == DUMMY_NOOP_PUB).count();
    let pp = ClientPublicParams::from_seed(hdr.pp_seed);
    let dummy = ClientPqProof::from_bytes(GOLDEN_DUMMY_NOOP_PROOF_BYTES).expect("golden dummy");
    let matrices = BatchPublicMatrices::from_m1_params(&pp);
    let layout = BatchLayout::for_batch_size(n).unwrap();
    let prover = StageAProver::from_pinned_catalog(layout.commit_num_vars).unwrap();
    let tables = PqTables::new();
    println!(
        "[setup] {} client proofs ({} real, {n_dummy} dummy_noop) + params in {:.2}s",
        raw.len(),
        n - n_dummy,
        t.elapsed().as_secs_f64()
    );

    // ---- Stage A ----
    let t = Instant::now();
    let (sanitized, status) = prover
        .unpack_and_sanitize_m1_proofs(&pp, &matrices, &raw, &dummy)
        .expect("sanitize");
    let t_sanitize = t.elapsed().as_secs_f64();
    assert_eq!(status.replaced_count(), 0, "some real client proofs were rejected");
    drop(raw);

    let t_a = Instant::now();
    let witness = BatchWitnessData::pack(&sanitized, DEFAULT_BZ_SQ).expect("pack");
    drop(sanitized);
    let slots: Vec<SlotInput> = witness.w_words.par_iter().map(slot_from_w_words).collect();
    let digest = compute_batch_digest(&slots);
    let session = stage_a_session(n, &digest);
    let t_pack_digest = t_a.elapsed().as_secs_f64();
    let bundle_a = prover.prove_witness(&matrices, &witness, &session).expect("Stage-A prove");
    let t_stage_a = t_a.elapsed().as_secs_f64();
    drop(witness);
    println!(
        "[stage-A] sanitize(verify {} client proofs)={t_sanitize:.3}s | pack+D={t_pack_digest:.3}s commit={:.3}s sumcheck={:.3}s pcs={:.3}s | Stage-A total={t_stage_a:.3}s | proof={} B",
        n,
        bundle_a.commit_seconds,
        bundle_a.sumcheck_seconds,
        bundle_a.pcs_prove_seconds,
        bundle_a.proof.to_bytes().len()
    );

    // ---- Stage B ----
    let st = StageBStatement {
        matrices: &matrices,
        verifier_setup: &prover.verifier_setup,
        stage_a_pub: &bundle_a.public_inputs,
        stage_a_proof: &bundle_a.proof,
        batch_digest: digest,
    };
    let t_b = Instant::now();
    let trace = build_stage_b_trace(&slots, &st, BuildMode::Honest);
    assert_eq!(trace.violations, 0);
    let t_build = t_b.elapsed().as_secs_f64();
    let prepared = PreparedStageB::compile(&tables, trace);
    let t_compile = t_b.elapsed().as_secs_f64() - t_build;
    let (bundle_b, timing) = prove_cpu(&tables, &prepared);
    let t_stage_b = t_b.elapsed().as_secs_f64();
    let g = &prepared.geometry;
    println!(
        "[stage-B] dense_words={} dense_m={} committed_words={} ops={}",
        g.dense_words, g.dense_m, g.committed_words, g.operations
    );
    println!(
        "[stage-B] trace_build={t_build:.3}s compile={t_compile:.3}s pack={:.3}s prove={:.3}s | Stage-B total={t_stage_b:.3}s",
        timing.pack_ns as f64 / 1e9,
        timing.prove_ns as f64 / 1e9,
    );
    drop(prepared);

    // ---- Outer verify (verifier rebuilds circuit + public values from the statement) ----
    let (_, vt) = verify_stage_b(&tables, &st, &bundle_b).expect("outer flock-pack verify");
    println!(
        "[verify] Ok(()) rebuild={:.3}s flock_verify={:.3}ms",
        vt.rebuild_ns as f64 / 1e9,
        vt.flock_verify_ns as f64 / 1e6
    );
    println!(
        "[e2e N={n}] Stage-A + Stage-B = {:.3}s (excl. client-proof sanitize {t_sanitize:.3}s) | peak RSS {} MiB",
        t_stage_a + t_stage_b,
        vm_hwm_mib()
    );
}
