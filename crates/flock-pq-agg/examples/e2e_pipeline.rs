//! Full end-to-end 3-stage pipeline (CPU or `--gpu` Blackwell CUDA):
//!   N real `ClientPqProof`s (disk cache, not timed)
//!   -> Stage-A: client pre-check/sanitize + `W_w` pack + v1.1 WBIND digest `D` + Akita prove (CPU or `prove_stage_a_cuda`)
//!   -> Stage-B: flock-pack outer proof (all N client BLAKE3 FS checks, WBIND chain, dual-point
//!      Ŵ coupling, full in-circuit Stage-A sumcheck + Akita verifier) (CPU or `prove_gpu`)
//!   -> outer verify: circuit + public values rebuilt from the PUBLIC statement, `verify_stage_b() == Ok`.
//!
//! Usage:
//!   CPU: `cargo run --release -p flock-pq-agg --example e2e_pipeline -- [N] [--path CACHE]`
//!   GPU: `cargo run --release -p flock-pq-agg --features cuda-e2e --example e2e_pipeline -- [N] --gpu [--path CACHE]`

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
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};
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
    let mut use_gpu = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--path" => path = Some(PathBuf::from(it.next().expect("--path PATH"))),
            "--gpu" => use_gpu = true,
            s if !s.starts_with("--") => n = s.parse().expect("N"),
            other => panic!("unknown argument {other}"),
        }
    }
    if use_gpu && !cfg!(feature = "cuda-e2e") {
        panic!("--gpu requires building with `--features cuda-e2e`");
    }
    let path = path.unwrap_or_else(|| default_cache_path(n));

    // Spawn on a 32 MiB stack thread so nv=30 (N=65,536) never risks stack overflow.
    std::thread::Builder::new()
        .name("e2e_pipeline".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || run_pipeline(n, path, use_gpu))
        .expect("spawn e2e_pipeline thread")
        .join()
        .expect("e2e_pipeline panicked");
}

fn run_pipeline(n: usize, path: PathBuf, use_gpu: bool) {
    println!(
        "mode={} threads={} cache={}",
        if use_gpu { "GPU" } else { "CPU" },
        rayon::current_num_threads(),
        path.display()
    );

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

    let (bundle_a, slots, digest, t_stage_a) = if use_gpu {
        #[cfg(feature = "cuda-e2e")]
        {
            use fluxe_stage_a_prover::CudaStageAContext;
            let t_ctx = Instant::now();
            let cuda_ctx = prover
                .create_cuda_context(&[layout.commit_num_vars])
                .expect("Stage-A create_cuda_context");
            println!(
                "[stage-A GPU setup] create_cuda_context(nv={}) in {:.3}s",
                layout.commit_num_vars,
                t_ctx.elapsed().as_secs_f64()
            );

            let t_a = Instant::now();
            let witness = BatchWitnessData::pack(&sanitized, DEFAULT_BZ_SQ).expect("pack");
            drop(sanitized);
            let slots: Vec<SlotInput> = witness.w_words.par_iter().map(slot_from_w_words).collect();
            let digest = compute_batch_digest(&slots);
            let session = stage_a_session(n, &digest);
            let t_pack_digest = t_a.elapsed().as_secs_f64();

            let t_pin = Instant::now();
            let pinned = CudaStageAContext::stage_pinned_poly(&witness).expect("stage_pinned_poly");
            let t_pin_s = t_pin.elapsed().as_secs_f64();

            let t_prove = Instant::now();
            let bundle_a = prover
                .prove_stage_a_cuda(&cuda_ctx, &matrices, &witness, Some(&pinned), &session)
                .expect("Stage-A CUDA prove");
            let t_prove_s = t_prove.elapsed().as_secs_f64();
            let t_stage_a = t_a.elapsed().as_secs_f64();

            // Verify native Stage-A verifier accepts the CUDA proof.
            prover
                .local_verifier()
                .unwrap()
                .verify(&matrices, &bundle_a.public_inputs, &bundle_a.proof, &session)
                .expect("native Stage-A verifier must accept CUDA proof");

            // Free Stage-A pinned RAM + VRAM before Stage-B GPU starts!
            drop(pinned);
            drop(cuda_ctx);
            drop(witness);

            println!(
                "[stage-A GPU] sanitize(verify {} client proofs)={t_sanitize:.3}s | pack+D={t_pack_digest:.3}s pin={t_pin_s:.3}s prove_cuda={t_prove_s:.3}s (commit={:.3}s sumcheck={:.3}s pcs={:.3}s) | Stage-A total={t_stage_a:.3}s | proof={} B | RSS {} MiB",
                n,
                bundle_a.commit_seconds,
                bundle_a.sumcheck_seconds,
                bundle_a.pcs_prove_seconds,
                bundle_a.proof.to_bytes().len(),
                vm_hwm_mib()
            );
            (bundle_a, slots, digest, t_stage_a)
        }
        #[cfg(not(feature = "cuda-e2e"))]
        {
            unreachable!()
        }
    } else {
        let t_a = Instant::now();
        let witness = BatchWitnessData::pack(&sanitized, DEFAULT_BZ_SQ).expect("pack");
        drop(sanitized);
        let slots: Vec<SlotInput> = witness.w_words.par_iter().map(slot_from_w_words).collect();
        let digest = compute_batch_digest(&slots);
        let session = stage_a_session(n, &digest);
        let t_pack_digest = t_a.elapsed().as_secs_f64();
        let bundle_a = prover
            .prove_witness(&matrices, &witness, &session)
            .expect("Stage-A prove");
        let t_stage_a = t_a.elapsed().as_secs_f64();
        drop(witness);
        println!(
            "[stage-A CPU] sanitize(verify {} client proofs)={t_sanitize:.3}s | pack+D={t_pack_digest:.3}s commit={:.3}s sumcheck={:.3}s pcs={:.3}s | Stage-A total={t_stage_a:.3}s | proof={} B | RSS {} MiB",
            n,
            bundle_a.commit_seconds,
            bundle_a.sumcheck_seconds,
            bundle_a.pcs_prove_seconds,
            bundle_a.proof.to_bytes().len(),
            vm_hwm_mib()
        );
        (bundle_a, slots, digest, t_stage_a)
    };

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
    drop(slots);
    let t_build = t_b.elapsed().as_secs_f64();
    let prepared = PreparedStageB::compile(&tables, trace);
    let t_compile = t_b.elapsed().as_secs_f64() - t_build;
    let g = prepared.geometry.clone();
    println!(
        "[stage-B] dense_words={} dense_m={} committed_words={} ops={}",
        g.dense_words, g.dense_m, g.committed_words, g.operations
    );

    let (bundle_b, t_stage_b) = if use_gpu {
        #[cfg(feature = "gpu")]
        {
            let (bundle_b, gt) =
                flock_pq_agg::gpu::prove_gpu(&tables, &prepared).expect("Stage-B prove_gpu");
            let t_stage_b = t_b.elapsed().as_secs_f64();
            println!(
                "[stage-B GPU] trace_build={t_build:.3}s compile={t_compile:.3}s ctx={:.3}s pack={:.3}s prove={:.3}s (commit={:.3}s zc={:.3}s lc={:.3}s wir={:.3}s open={:.3}s gpu_tot={:.3}s) | Stage-B total={t_stage_b:.3}s | peak VRAM {:.1} MiB",
                gt.ctx_create_ns as f64 / 1e9,
                gt.pack_ns as f64 / 1e9,
                gt.prove_ns as f64 / 1e9,
                gt.commit_ns as f64 / 1e9,
                gt.zerocheck_ns as f64 / 1e9,
                gt.lincheck_ns as f64 / 1e9,
                gt.wiring_ns as f64 / 1e9,
                gt.merged_open_ns as f64 / 1e9,
                gt.gpu_total_ns as f64 / 1e9,
                gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
            );
            (bundle_b, t_stage_b)
        }
        #[cfg(not(feature = "gpu"))]
        {
            unreachable!()
        }
    } else {
        let (bundle_b, timing) = prove_cpu(&tables, &prepared);
        let t_stage_b = t_b.elapsed().as_secs_f64();
        println!(
            "[stage-B CPU] trace_build={t_build:.3}s compile={t_compile:.3}s pack={:.3}s prove={:.3}s | Stage-B total={t_stage_b:.3}s",
            timing.pack_ns as f64 / 1e9,
            timing.prove_ns as f64 / 1e9,
        );
        (bundle_b, t_stage_b)
    };
    drop(prepared);
    let stage_b_proof_bytes = bincode::serialized_size(&(&bundle_b.proof, &bundle_b.commitment)).unwrap_or(0);

    // ---- Outer verify (verifier rebuilds circuit + public values from the statement) ----
    let (_, vt) = verify_stage_b(&tables, &st, &bundle_b).expect("outer flock-pack verify");
    println!(
        "[verify] Ok(()) rebuild={:.3}s flock_verify={:.3}ms | Stage-B proof={} B",
        vt.rebuild_ns as f64 / 1e9,
        vt.flock_verify_ns as f64 / 1e6,
        stage_b_proof_bytes
    );
    println!(
        "[e2e {} N={n}] Stage-A + Stage-B = {:.3}s (excl. client-proof sanitize {t_sanitize:.3}s) | peak RSS {} MiB",
        if use_gpu { "GPU" } else { "CPU" },
        t_stage_a + t_stage_b,
        vm_hwm_mib()
    );
}
