//! Full end-to-end 3-stage pipeline (CPU or `--gpu` CUDA):
//!
//!   One-time setup (EXCLUDED from per-batch E2E):
//!     - Load cached real client proofs, public params, matrices, pinned Akita setup, PqTables
//!     - Stage-A GPU context (`create_cuda_context`) + reusable pre-allocated pinned poly buffer
//!     - Stage-B batch-invariant compiled circuit shape (`StageBCompiledShape::compile`)
//!     - Stage-B GPU session (`StageBGpuSession::from_shape`)
//!
//!   Pre-batch admission (timed separately, EXCLUDED from per-batch E2E):
//!     - `sanitize`: verify/extract N client proofs (`unpack_and_sanitize_m1_proofs`)
//!
//!   Per-batch E2E (the measured steady-state throughput metric):
//!     - Stage A: `pack+D` (into reused pinned buffer on GPU) + `prove` (`prove_stage_a_cuda` / `prove_witness`)
//!     - Stage B: `trace_build` (`build_stage_b_witness_only`) + `pack` + `prove` (`prove_trace` / `prove_cpu_with_shape`)
//!     - Total Per-Batch E2E = Stage A per-batch + Stage B per-batch
//!
//!   Verify (timed separately):
//!     - `verify_with_shape` (`flock_verify` only; 0.000s circuit rebuild)
//!
//! Usage:
//!   CPU: `cargo run --release -p flock-pq-agg --example e2e_pipeline -- [N] [--iters K] [--path CACHE]`
//!   GPU: `cargo run --release -p flock-pq-agg --features cuda-e2e --example e2e_pipeline -- [N] --gpu [--iters K] [--path CACHE]`

#[path = "common/client_cache.rs"]
mod client_cache;

use client_cache::{default_cache_path, load_client_proofs_with_header};
use flock_pq_agg::backend::{
    StageBCompiledShape, prove_cpu_with_shape, prove_cpu_with_shape_v3, verify_with_shape,
    verify_with_shape_v2, verify_with_shape_v3,
};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, StageBStatementV2, StageBStatementV3,
    build_stage_b_trace, build_stage_b_v2_witness_only, build_stage_b_v3_witness_only,
    build_stage_b_witness_only, compute_batch_digest_from_client_slots, slot_from_w_words,
    stage_a_session,
};
use flock_pq_agg::coupling::SlotInput;
use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
use fluxe_batch_statement::v2_layout::{
    V2PublicMatrices, V3PublicMatrices, batch_nv_gv, batch_nv_gv_v3,
};
use fluxe_batch_statement::v2_statement::V2BatchWitness;
use fluxe_batch_statement::witness::{BatchLayout, BatchPublicMatrices, BatchWitnessData};
use fluxe_stage_a_prover::v2::{StageAProverV2, StageAVerifierV3, stream_pack_v3_slots_cpu};
use fluxe_stage_a_prover::{GOLDEN_DUMMY_NOOP_PROOF_BYTES, StageAProver};
use pq_lnps_zk::ClientPublicParams;
use pq_lnps_zk::v2::{ClientPublicParamsV2, prove_client_proof_v2};
use pq_lnps_zk::v3::{ClientPublicParamsV3, prove_client_proof_v3};
use pq_spend_circuit::SpendWitness;
use pq_wire::v3::ClientPqProofV3;
use pq_wire::{ClientPqProof, DUMMY_NOOP_PUB};
use rayon::prelude::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProtocolMode {
    V3,
    V2,
    V1,
}

fn proc_status_mib(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(field))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()))
        })
        .unwrap_or(0)
        / 1024
}

fn vm_hwm_mib() -> u64 {
    proc_status_mib("VmHWM:")
}

fn vm_rss_mib() -> u64 {
    proc_status_mib("VmRSS:")
}

fn main() {
    let mut n: usize = 65_536;
    let mut path: Option<PathBuf> = None;
    let mut shape_cache: Option<PathBuf> = None;
    let mut v3_proofs_cache: Option<PathBuf> = None;
    let mut use_gpu = false;
    let mut mode = ProtocolMode::V3;
    let mut iters: usize = 2;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--path" => path = Some(PathBuf::from(it.next().expect("--path PATH"))),
            "--shape-cache" => {
                shape_cache = Some(PathBuf::from(it.next().expect("--shape-cache PATH")))
            }
            "--v3-cache-sanitized" | "--v3-cache-proofs" => {
                v3_proofs_cache = Some(PathBuf::from(it.next().expect("--v3-cache-sanitized PATH")))
            }
            "--gpu" => use_gpu = true,
            "--v1" => mode = ProtocolMode::V1,
            "--v2" => mode = ProtocolMode::V2,
            "--v3" => mode = ProtocolMode::V3,
            "--iters" => iters = it.next().expect("--iters K").parse().expect("iters"),
            s if !s.starts_with("--") => n = s.parse().expect("N"),
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(iters >= 1, "--iters must be >= 1");
    if use_gpu && !cfg!(feature = "cuda-e2e") {
        panic!("--gpu requires building with `--features cuda-e2e`");
    }

    // Ensure Rayon worker threads have >= 16 MiB stacks even when the binary is invoked directly
    // (without `cargo run` setting `RUST_MIN_STACK` from `.cargo/config.toml`).
    let _ = rayon::ThreadPoolBuilder::new()
        .stack_size(16 * 1024 * 1024)
        .build_global();

    // Spawn on a 32 MiB stack thread so nv=34 (N=65,536) never risks stack overflow.
    std::thread::Builder::new()
        .name("e2e_pipeline".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || match mode {
            ProtocolMode::V1 => {
                let path = path.unwrap_or_else(|| default_cache_path(n));
                run_pipeline(n, path, use_gpu, iters);
            }
            ProtocolMode::V2 => run_pipeline_v2(n, use_gpu, iters, shape_cache),
            ProtocolMode::V3 => run_pipeline_v3(n, use_gpu, iters, shape_cache, v3_proofs_cache),
        })
        .expect("spawn e2e_pipeline thread")
        .join()
        .expect("e2e_pipeline panicked");
}

fn load_or_generate_v3_client_proofs(
    pp: &ClientPublicParamsV3,
    cache_path: Option<&std::path::Path>,
) -> (ClientPqProofV3, Vec<(pq_wire::PublicInputs, ClientPqProofV3)>, bool) {
    #[derive(serde::Serialize, serde::Deserialize)]
    struct V3ProofCache {
        magic: [u8; 8],
        dummy_proof: Vec<u8>,
        base_proofs: Vec<Vec<u8>>,
    }
    const MAGIC: [u8; 8] = *b"FLKV3PR1";

    if let Some(p) = cache_path {
        if p.exists() {
            if let Ok(file) = std::fs::File::open(p) {
                let reader = std::io::BufReader::new(file);
                if let Ok(c) = bincode::deserialize_from::<_, V3ProofCache>(reader) {
                    if c.magic == MAGIC && c.base_proofs.len() == 64 {
                        if let Ok(dummy) = ClientPqProofV3::from_bytes(&c.dummy_proof) {
                            let parsed: Result<Vec<_>, _> = c
                                .base_proofs
                                .iter()
                                .map(|b| ClientPqProofV3::from_bytes(b).map(|pr| (DUMMY_NOOP_PUB, pr)))
                                .collect();
                            if let Ok(base) = parsed {
                                return (dummy, base, true);
                            }
                        }
                    }
                }
            }
        }
    }

    let dummy_wit = SpendWitness::dummy_noop();
    let dummy_proof = prove_client_proof_v3(pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
        .expect("prove real ClientPqProofV3 dummy_noop");
    let base_proofs: Vec<_> = (0..64usize)
        .into_par_iter()
        .map(|k| {
            let mut rng_seed = [0x66u8; 32];
            rng_seed[0] = k as u8;
            rng_seed[1] = (k >> 8) as u8;
            let pr = prove_client_proof_v3(pp, &DUMMY_NOOP_PUB, &dummy_wit, &rng_seed)
                .expect("prove real ClientPqProofV3");
            (DUMMY_NOOP_PUB, pr)
        })
        .collect();

    if let Some(p) = cache_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let cache = V3ProofCache {
            magic: MAGIC,
            dummy_proof: dummy_proof.to_bytes().expect("serialize dummy_proof"),
            base_proofs: base_proofs
                .iter()
                .map(|(_, pr)| pr.to_bytes().expect("serialize ClientPqProofV3"))
                .collect(),
        };
        if let Ok(file) = std::fs::File::create(p) {
            let mut w = std::io::BufWriter::new(file);
            if let Err(e) = bincode::serialize_into(&mut w, &cache) {
                eprintln!("[warn] failed to write v3 proof cache {}: {e}", p.display());
            }
        }
    }
    (dummy_proof, base_proofs, false)
}

fn run_pipeline_v3(
    n: usize,
    use_gpu: bool,
    iters: usize,
    shape_cache: Option<PathBuf>,
    v3_proofs_cache: Option<PathBuf>,
) {
    let (nv_g, nv_v) = batch_nv_gv_v3(n).expect("supported Wave-3 batch size (64..=65536)");
    println!(
        "protocol=v3 mode={} N={n} nv_G={nv_g} nv_V={nv_v} threads={} iters={iters}",
        if use_gpu { "GPU" } else { "CPU" },
        rayon::current_num_threads(),
    );

    // =========================================================================
    // 1. One-time setup (EXCLUDED from per-batch E2E)
    // =========================================================================
    let t_setup = Instant::now();
    let pp = ClientPublicParamsV3::from_seed([0x42u8; 32]);
    let matrices = V3PublicMatrices::from_client_pp(&pp);
    let (dummy_proof, base_proofs, proofs_from_cache) =
        load_or_generate_v3_client_proofs(&pp, v3_proofs_cache.as_deref());
    let raw: Vec<(pq_wire::PublicInputs, ClientPqProofV3)> =
        (0..n).map(|i| base_proofs[i % base_proofs.len()].clone()).collect();
    drop(base_proofs);
    let prover = StageAProverV2::from_pinned_catalog(nv_g)
        .expect("StageAProverV2::from_pinned_catalog(V3)");
    let verifier_a = StageAVerifierV3::from_pinned_catalog(prover.verifier_setup.clone())
        .expect("StageAVerifierV3::from_pinned_catalog");
    let tables = PqTables::new();
    let t_setup_clients = t_setup.elapsed().as_secs_f64();
    println!(
        "[one-time setup v3] {n} real ClientPqProofV3 slots (64 distinct, {}) + params + B3 catalog in {t_setup_clients:.2}s",
        if proofs_from_cache { "cached" } else { "fresh" }
    );

    // =========================================================================
    // 2. Pre-batch admission (timed separately, EXCLUDED from per-batch E2E)
    //    Retain `sanitized: Vec<V3ClientSlotWitness>` (~11.12 GiB at N=65,536)
    //    and drop `raw` immediately.
    // =========================================================================
    let t_san = Instant::now();
    let (sanitized, status) = prover
        .unpack_and_sanitize_v3_proofs(&pp, &matrices, &raw, &dummy_proof)
        .expect("unpack_and_sanitize_v3_proofs");
    let t_sanitize = t_san.elapsed().as_secs_f64();
    assert_eq!(status.replaced_count(), 0, "some real v3 client proofs were rejected");
    drop(raw);
    let pubs: Vec<_> = sanitized.iter().map(|s| s.pub_inputs).collect();
    let mut sanitized = Some(sanitized);
    println!(
        "[admission v3 (excl. E2E)] sanitize(verify {n} ClientPqProofV3)={t_sanitize:.3}s (slots retained) | liveRSS {} MiB HWM {} MiB",
        vm_rss_mib(),
        vm_hwm_mib()
    );

    // =========================================================================
    // 3. One-time backend contexts, reusable pinned workspace, & Stage-B shape
    // =========================================================================
    #[cfg(feature = "cuda-e2e")]
    let mut gpu_stage_a_state = if use_gpu {
        let t_ctx = Instant::now();
        let cuda_ctx = prover
            .create_cuda_context_v2(&[(nv_g, nv_v)])
            .expect("Stage-A V3 create_cuda_context_v2 (zero silent fallback)");
        let t_ctx_s = t_ctx.elapsed().as_secs_f64();
        let t_ws = Instant::now();
        let pinned_ws = fluxe_stage_a_prover::v2::PinnedV3Workspace::alloc(n)
            .expect("PinnedV3Workspace::alloc");
        let t_ws_s = t_ws.elapsed().as_secs_f64();
        println!(
            "[one-time setup v3] Stage-A GPU ctx={t_ctx_s:.3}s pinned_workspace={t_ws_s:.3}s | RSS {} MiB",
            vm_hwm_mib()
        );
        Some((cuda_ctx, pinned_ws))
    } else {
        None
    };

    let compile_shape = || {
        let t_sh = Instant::now();
        let (shape, from_cache) = if let Some(ref p) = shape_cache {
            if p.exists() {
                match StageBCompiledShape::load_from_file(&tables, p, n) {
                    Ok(sh) => (sh, true),
                    Err(e) => {
                        eprintln!(
                            "[warn] shape cache {} unusable ({e}); recompiling fresh",
                            p.display()
                        );
                        let sh = StageBCompiledShape::compile_v3_from_catalog(
                            &tables,
                            &pp,
                            &matrices,
                            &prover.verifier_setup,
                            n,
                        );
                        if let Err(se) = sh.save_to_file(p) {
                            eprintln!("[warn] failed to save shape cache {}: {se}", p.display());
                        }
                        (sh, false)
                    }
                }
            } else {
                let sh = StageBCompiledShape::compile_v3_from_catalog(
                    &tables,
                    &pp,
                    &matrices,
                    &prover.verifier_setup,
                    n,
                );
                if let Err(se) = sh.save_to_file(p) {
                    eprintln!("[warn] failed to save shape cache {}: {se}", p.display());
                }
                (sh, false)
            }
        } else {
            (
                StageBCompiledShape::compile_v3_from_catalog(
                    &tables,
                    &pp,
                    &matrices,
                    &prover.verifier_setup,
                    n,
                ),
                false,
            )
        };
        let g = &shape.geometry;
        println!(
            "[one-time setup v3] Stage-B shape {} in {:.3}s | dense_words={} ({:.2}M) dense_m={} committed_words={} copy_cells={} cap={} ops={} | liveRSS {} MiB HWM {} MiB",
            if from_cache { "loaded from cache" } else { "compiled" },
            t_sh.elapsed().as_secs_f64(),
            g.dense_words,
            g.dense_words as f64 / 1e6,
            g.dense_m,
            g.committed_words,
            g.copy_cells,
            g.capacity,
            g.operations,
            vm_rss_mib(),
            vm_hwm_mib()
        );
        shape
    };

    let mut shape = if use_gpu || iters > 1 {
        Some(compile_shape())
    } else {
        None
    };

    #[cfg(feature = "cuda-e2e")]
    let mut stage_b_gpu_session = if use_gpu {
        let sess = flock_pq_agg::gpu::StageBGpuSession::from_shape(&tables, shape.as_ref().unwrap())
            .expect("StageBGpuSession::from_shape (zero silent fallback)");
        println!(
            "[one-time setup v3] Stage-B GPU ctx_create={:.3}s | RSS {} MiB",
            sess.ctx_create_ns() as f64 / 1e9,
            vm_hwm_mib()
        );
        Some(sess)
    } else {
        None
    };

    // =========================================================================
    // 4. Per-Batch E2E Benchmark Loop (strictly per-batch work only!)
    // =========================================================================
    for iter in 1..=iters {
        let (bundle_a, digests, t_a_pack_d, t_a_prove, t_stage_a) = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                let (cuda_ctx, pinned_ws) = gpu_stage_a_state.as_mut().unwrap();
                let t_a = Instant::now();
                let (bundle_a, _pubs_a, digests) = prover
                    .prove_v3_slots_with_reused_buffers_cuda(
                        cuda_ctx,
                        &pp,
                        &matrices,
                        sanitized.as_ref().unwrap(),
                        pinned_ws,
                    )
                    .expect("Stage-A V3 CUDA prove_v3_slots_with_reused_buffers_cuda");
                let t_stage_a = t_a.elapsed().as_secs_f64();
                let t_a_prove =
                    bundle_a.commit_seconds + bundle_a.statement_seconds + bundle_a.pcs_prove_seconds;
                let t_a_pack_d = (t_stage_a - t_a_prove).max(0.0);
                if iter == iters {
                    drop(sanitized.take());
                }
                (bundle_a, digests, t_a_pack_d, t_a_prove, t_stage_a)
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!("--gpu requires --features cuda-e2e")
            }
        } else {
            let t_a = Instant::now();
            let witness = stream_pack_v3_slots_cpu(&pp, sanitized.as_ref().unwrap())
                .expect("stream_pack_v3_slots_cpu");
            let digests = witness.digests().to_vec();
            let t_a_pack_d = t_a.elapsed().as_secs_f64();
            if iter == iters {
                drop(sanitized.take());
            }

            let t_p = Instant::now();
            let bundle_a = prover
                .prove_witness_v3(&pp, &matrices, &witness)
                .expect("Stage-A V3 CPU prove_witness_v3");
            let t_a_prove = t_p.elapsed().as_secs_f64();
            let t_stage_a = t_a.elapsed().as_secs_f64();
            // Drop Stage-A witness buffers (`v_cells`, `g_table`, `keccak_witness`) BEFORE Stage B!
            drop(witness);
            (bundle_a, digests, t_a_pack_d, t_a_prove, t_stage_a)
        };

        // Native Stage-A V3 verify check (outside per-batch E2E timer)
        let t_va = Instant::now();
        verifier_a
            .verify(
                &pp,
                &matrices,
                &pubs,
                &digests,
                &bundle_a.public_inputs,
                &bundle_a.proof,
            )
            .expect("native Stage-A V3 verifier must accept");
        let t_verify_a = t_va.elapsed().as_secs_f64();

        println!(
            "[iter {iter} stage-A v3 {}] pack+D={t_a_pack_d:.3}s prove={t_a_prove:.3}s (commit={:.3}s stmt={:.3}s pcs={:.3}s) | Stage-A={t_stage_a:.3}s | verify_a={t_verify_a:.3}s | proof={} B | liveRSS {} MiB HWM {} MiB",
            if use_gpu { "GPU" } else { "CPU" },
            bundle_a.commit_seconds,
            bundle_a.statement_seconds,
            bundle_a.pcs_prove_seconds,
            bundle_a.proof.total_proof_bytes(),
            vm_rss_mib(),
            vm_hwm_mib(),
        );

        let shape_ref = shape.get_or_insert_with(compile_shape);

        let st = StageBStatementV3 {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &bundle_a.public_inputs,
            stage_a_proof: &bundle_a.proof,
            pubs: &pubs,
            digests: &digests,
        };
        let t_b = Instant::now();
        let trace = build_stage_b_v3_witness_only(&st, BuildMode::Honest);
        assert_eq!(trace.violations, 0);
        let t_trace_build = t_b.elapsed().as_secs_f64();

        let (bundle_b, t_b_pack, t_b_prove, t_stage_b) = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                let sess = stage_b_gpu_session.as_mut().unwrap();
                let (bundle_b, gt) = sess
                    .prove_trace(&tables, &trace)
                    .expect("Stage-B V3 GPU prove_trace");
                let t_pack = gt.pack_ns as f64 / 1e9;
                let t_prove = gt.prove_ns as f64 / 1e9;
                let t_total = t_b.elapsed().as_secs_f64();
                println!(
                    "[iter {iter} stage-B v3 GPU] trace_build={t_trace_build:.3}s pack={t_pack:.3}s prove={t_prove:.3}s (gpack={:.3}s commit={:.3}s zc={:.3}s lc={:.3}s wir={:.3}s open={:.3}s gpu_tot={:.3}s) | Stage-B={t_total:.3}s | peak VRAM {:.1} MiB",
                    gt.gpu_pack_ns as f64 / 1e9,
                    gt.commit_ns as f64 / 1e9,
                    gt.zerocheck_ns as f64 / 1e9,
                    gt.lincheck_ns as f64 / 1e9,
                    gt.wiring_ns as f64 / 1e9,
                    gt.merged_open_ns as f64 / 1e9,
                    gt.gpu_total_ns as f64 / 1e9,
                    gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
                );
                (bundle_b, t_pack, t_prove, t_total)
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!()
            }
        } else {
            let (bundle_b, timing) = prove_cpu_with_shape_v3(&tables, shape_ref, &trace);
            let t_pack = timing.pack_ns as f64 / 1e9;
            let t_prove = timing.prove_ns as f64 / 1e9;
            let t_total = t_b.elapsed().as_secs_f64();
            println!(
                "[iter {iter} stage-B v3 CPU] trace_build={t_trace_build:.3}s pack={t_pack:.3}s prove={t_prove:.3}s | Stage-B={t_total:.3}s"
            );
            (bundle_b, t_pack, t_prove, t_total)
        };
        drop(trace);
        let stage_b_proof_bytes =
            bincode::serialized_size(&(&bundle_b.proof, &bundle_b.commitment)).unwrap_or(0);

        // ---- Outer verify (separate: precompiled shape, 0.000s rebuild, D_pub + VPublicBinding + flock_verify) ----
        let t_v = Instant::now();
        let (_, v_ns) = verify_with_shape_v3(&tables, shape_ref, &st, &bundle_b)
            .expect("outer flock-pack v3 verify");
        let t_verify_total = t_v.elapsed().as_secs_f64();
        let t_verify_flock = v_ns as f64 / 1e9;

        let t_e2e = t_stage_a + t_stage_b;
        println!(
            "[iter {iter} per-batch E2E v3 {} N={n}] Stage-A={t_stage_a:.3}s (pack+D={t_a_pack_d:.3}s + prove={t_a_prove:.3}s) + Stage-B={t_stage_b:.3}s (trace_build={t_trace_build:.3}s + pack={t_b_pack:.3}s + prove={t_b_prove:.3}s) => TOTAL={t_e2e:.3}s ({:.0} tx/s) | verify={t_verify_total:.3}s (flock={t_verify_flock:.3}s) | proof={} B | liveRSS {} MiB HWM {} MiB",
            if use_gpu { "GPU" } else { "CPU" },
            n as f64 / t_e2e,
            stage_b_proof_bytes,
            vm_rss_mib(),
            vm_hwm_mib()
        );
    }
}

fn run_pipeline_v2(n: usize, use_gpu: bool, iters: usize, shape_cache: Option<PathBuf>) {
    let (nv_g, nv_v) = batch_nv_gv(n).expect("supported Wave-2 batch size (64..=65536)");
    println!(
        "protocol=v2 mode={} N={n} nv_G={nv_g} nv_V={nv_v} threads={} iters={iters}",
        if use_gpu { "GPU" } else { "CPU" },
        rayon::current_num_threads(),
    );

    // =========================================================================
    // 1. One-time setup (EXCLUDED from per-batch E2E)
    // =========================================================================
    let t_setup = Instant::now();
    let pp = ClientPublicParamsV2::from_seed([0x42u8; 32]);
    let matrices = V2PublicMatrices::from_client_pp(&pp);
    let dummy_wit = SpendWitness::dummy_noop();
    let dummy_proof =
        prove_client_proof_v2(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
            .expect("prove real ClientPqProofV2 dummy_noop");
    // Build N real ClientPqProofV2 slots (64 distinct RNG seeds tiled across N so admission
    // runs real `verify_client_proof_v2_extract` on all N slots!).
    let base_proofs: Vec<_> = (0..64usize)
        .into_par_iter()
        .map(|k| {
            let mut rng_seed = [0x66u8; 32];
            rng_seed[0] = k as u8;
            rng_seed[1] = (k >> 8) as u8;
            let pr = prove_client_proof_v2(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &rng_seed)
                .expect("prove real ClientPqProofV2");
            (DUMMY_NOOP_PUB, pr)
        })
        .collect();
    let raw: Vec<_> = (0..n).map(|i| base_proofs[i % base_proofs.len()].clone()).collect();
    let prover = StageAProverV2::from_pinned_catalog(nv_g)
        .expect("StageAProverV2::from_pinned_catalog");
    let tables = PqTables::new();
    println!(
        "[one-time setup v2] {n} real ClientPqProofV2 slots (64 distinct) + params + B3 catalog in {:.2}s",
        t_setup.elapsed().as_secs_f64()
    );

    // =========================================================================
    // 2. Pre-batch admission (timed separately, EXCLUDED from per-batch E2E)
    // =========================================================================
    let t_san = Instant::now();
    let (sanitized, status) = prover
        .unpack_and_sanitize_v2_proofs(&pp, &matrices, &raw, &dummy_proof)
        .expect("unpack_and_sanitize_v2_proofs");
    let t_sanitize = t_san.elapsed().as_secs_f64();
    assert_eq!(status.replaced_count(), 0, "some real v2 client proofs were rejected");
    drop(raw);
    let pubs: Vec<_> = sanitized.iter().map(|s| s.pub_inputs).collect();
    println!(
        "[admission v2 (excl. E2E)] sanitize(verify {n} ClientPqProofV2)={t_sanitize:.3}s | RSS {} MiB",
        vm_hwm_mib()
    );

    // =========================================================================
    // 3. One-time backend contexts & batch-invariant Stage-B shape compilation
    // =========================================================================
    #[cfg(feature = "cuda-e2e")]
    let gpu_stage_a_ctx = if use_gpu {
        let t_ctx = Instant::now();
        let cuda_ctx = prover
            .create_cuda_context_v2(&[(nv_g, nv_v)])
            .expect("Stage-A v2 create_cuda_context_v2 (zero silent fallback)");
        println!(
            "[one-time setup v2] Stage-A GPU ctx={:.3}s",
            t_ctx.elapsed().as_secs_f64()
        );
        Some(cuda_ctx)
    } else {
        None
    };

    let shape = {
        let t_sh = Instant::now();
        let (shape, from_cache) = if let Some(ref p) = shape_cache {
            if p.exists() {
                match StageBCompiledShape::load_from_file(&tables, p, n) {
                    Ok(sh) => (sh, true),
                    Err(e) => {
                        eprintln!(
                            "[warn] shape cache {} unusable ({e}); recompiling fresh",
                            p.display()
                        );
                        let sh = StageBCompiledShape::compile_v2_from_catalog(
                            &tables,
                            &pp,
                            &matrices,
                            &prover.verifier_setup,
                            n,
                        );
                        let _ = sh.save_to_file(p);
                        (sh, false)
                    }
                }
            } else {
                let sh = StageBCompiledShape::compile_v2_from_catalog(
                    &tables,
                    &pp,
                    &matrices,
                    &prover.verifier_setup,
                    n,
                );
                let _ = sh.save_to_file(p);
                (sh, false)
            }
        } else {
            (
                StageBCompiledShape::compile_v2_from_catalog(
                    &tables,
                    &pp,
                    &matrices,
                    &prover.verifier_setup,
                    n,
                ),
                false,
            )
        };
        let g = &shape.geometry;
        println!(
            "[one-time setup v2] Stage-B shape {} in {:.3}s | dense_words={} ({:.2}M) dense_m={} committed_words={} copy_cells={} cap={} ops={}",
            if from_cache { "loaded from cache" } else { "compiled" },
            t_sh.elapsed().as_secs_f64(),
            g.dense_words,
            g.dense_words as f64 / 1e6,
            g.dense_m,
            g.committed_words,
            g.copy_cells,
            g.capacity,
            g.operations
        );
        shape
    };

    #[cfg(feature = "gpu")]
    let mut stage_b_gpu_session = if use_gpu {
        let sess = flock_pq_agg::gpu::StageBGpuSession::from_shape(&tables, &shape)
            .expect("StageBGpuSession::from_shape (zero silent fallback)");
        println!(
            "[one-time setup v2] Stage-B GPU ctx_create={:.3}s",
            sess.ctx_create_ns() as f64 / 1e9
        );
        Some(sess)
    } else {
        None
    };

    // =========================================================================
    // 4. Per-Batch E2E Benchmark Loop (strictly per-batch work only!)
    // =========================================================================
    let mut sanitized = Some(sanitized);
    for iter in 1..=iters {
        let t_a = Instant::now();
        let batch_slots = if iter == iters {
            sanitized.take().unwrap()
        } else {
            sanitized.as_ref().unwrap().clone()
        };
        let witness = V2BatchWitness::pack(&pp, batch_slots).expect("V2BatchWitness::pack");
        let digests = witness.digests();
        let t_a_pack_d = t_a.elapsed().as_secs_f64();

        let t_p = Instant::now();
        let bundle_a = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                prover
                    .prove_witness_v2_cuda(
                        gpu_stage_a_ctx.as_ref().unwrap(),
                        &pp,
                        &matrices,
                        &witness,
                    )
                    .expect("Stage-A v2 CUDA prove")
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!()
            }
        } else {
            prover
                .prove_witness_v2(&pp, &matrices, &witness)
                .expect("Stage-A v2 CPU prove")
        };
        let t_a_prove = t_p.elapsed().as_secs_f64();
        let t_stage_a = t_a.elapsed().as_secs_f64();
        drop(witness);

        // Native Stage-A v2 verify check (outside per-batch E2E timer)
        prover
            .local_verifier()
            .unwrap()
            .verify(
                &pp,
                &matrices,
                &pubs,
                &digests,
                &bundle_a.public_inputs,
                &bundle_a.proof,
            )
            .expect("native Stage-A v2 verifier must accept");

        println!(
            "[iter {iter} stage-A v2 {}] pack+D={t_a_pack_d:.3}s prove={t_a_prove:.3}s (commit={:.3}s stmt={:.3}s pcs={:.3}s) | Stage-A={t_stage_a:.3}s | proof={} B",
            if use_gpu { "GPU" } else { "CPU" },
            bundle_a.commit_seconds,
            bundle_a.statement_seconds,
            bundle_a.pcs_prove_seconds,
            bundle_a.proof.total_proof_bytes(),
        );

        let st = StageBStatementV2 {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &bundle_a.public_inputs,
            stage_a_proof: &bundle_a.proof,
            pubs: &pubs,
            digests: &digests,
        };
        let t_b = Instant::now();
        let trace = build_stage_b_v2_witness_only(&st, BuildMode::Honest);
        assert_eq!(trace.violations, 0);
        let t_trace_build = t_b.elapsed().as_secs_f64();

        let (bundle_b, t_b_pack, t_b_prove, t_stage_b) = if use_gpu {
            #[cfg(feature = "gpu")]
            {
                let sess = stage_b_gpu_session.as_mut().unwrap();
                let (bundle_b, gt) = sess
                    .prove_trace(&tables, &trace)
                    .expect("Stage-B v2 GPU prove_trace");
                let t_pack = gt.pack_ns as f64 / 1e9;
                let t_prove = gt.prove_ns as f64 / 1e9;
                let t_total = t_b.elapsed().as_secs_f64();
                println!(
                    "[iter {iter} stage-B v2 GPU] trace_build={t_trace_build:.3}s pack={t_pack:.3}s prove={t_prove:.3}s (gpack={:.3}s commit={:.3}s zc={:.3}s lc={:.3}s wir={:.3}s open={:.3}s gpu_tot={:.3}s) | Stage-B={t_total:.3}s | peak VRAM {:.1} MiB",
                    gt.gpu_pack_ns as f64 / 1e9,
                    gt.commit_ns as f64 / 1e9,
                    gt.zerocheck_ns as f64 / 1e9,
                    gt.lincheck_ns as f64 / 1e9,
                    gt.wiring_ns as f64 / 1e9,
                    gt.merged_open_ns as f64 / 1e9,
                    gt.gpu_total_ns as f64 / 1e9,
                    gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
                );
                (bundle_b, t_pack, t_prove, t_total)
            }
            #[cfg(not(feature = "gpu"))]
            {
                unreachable!()
            }
        } else {
            let (bundle_b, timing) = prove_cpu_with_shape(&tables, &shape, &trace);
            let t_pack = timing.pack_ns as f64 / 1e9;
            let t_prove = timing.prove_ns as f64 / 1e9;
            let t_total = t_b.elapsed().as_secs_f64();
            println!(
                "[iter {iter} stage-B v2 CPU] trace_build={t_trace_build:.3}s pack={t_pack:.3}s prove={t_prove:.3}s | Stage-B={t_total:.3}s"
            );
            (bundle_b, t_pack, t_prove, t_total)
        };
        drop(trace);
        let stage_b_proof_bytes =
            bincode::serialized_size(&(&bundle_b.proof, &bundle_b.commitment)).unwrap_or(0);

        // ---- Outer verify (separate: precompiled shape, 0.000s rebuild, D_pub + VPublicBinding + flock_verify) ----
        let t_v = Instant::now();
        let (_, v_ns) =
            verify_with_shape_v2(&tables, &shape, &st, &bundle_b).expect("outer flock-pack v2 verify");
        let t_verify_total = t_v.elapsed().as_secs_f64();
        let t_verify_flock = v_ns as f64 / 1e9;

        let t_e2e = t_stage_a + t_stage_b;
        println!(
            "[iter {iter} per-batch E2E v2 {} N={n}] Stage-A={t_stage_a:.3}s (pack+D={t_a_pack_d:.3}s + prove={t_a_prove:.3}s) + Stage-B={t_stage_b:.3}s (trace_build={t_trace_build:.3}s + pack={t_b_pack:.3}s + prove={t_b_prove:.3}s) => TOTAL={t_e2e:.3}s ({:.0} tx/s) | verify={t_verify_total:.3}s (flock={t_verify_flock:.3}s) | proof={} B | RSS {} MiB",
            if use_gpu { "GPU" } else { "CPU" },
            n as f64 / t_e2e,
            stage_b_proof_bytes,
            vm_hwm_mib()
        );
    }
}

fn run_pipeline(n: usize, path: PathBuf, use_gpu: bool, iters: usize) {
    println!(
        "mode={} threads={} iters={} cache={}",
        if use_gpu { "GPU" } else { "CPU" },
        rayon::current_num_threads(),
        iters,
        path.display()
    );

    // =========================================================================
    // 1. One-time setup (EXCLUDED from per-batch E2E)
    // =========================================================================
    let t_setup = Instant::now();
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
        "[one-time setup] {} client proofs ({} real, {n_dummy} dummy_noop) + params in {:.2}s",
        raw.len(),
        n - n_dummy,
        t_setup.elapsed().as_secs_f64()
    );

    // =========================================================================
    // 2. Pre-batch admission (timed separately, EXCLUDED from per-batch E2E)
    // =========================================================================
    let t_san = Instant::now();
    let (sanitized, status) = prover
        .unpack_and_sanitize_m1_proofs(&pp, &matrices, &raw, &dummy)
        .expect("sanitize");
    let t_sanitize = t_san.elapsed().as_secs_f64();
    assert_eq!(status.replaced_count(), 0, "some real client proofs were rejected");
    drop(raw);
    println!(
        "[admission (excl. E2E)] sanitize(verify {} client proofs)={t_sanitize:.3}s | RSS {} MiB",
        n,
        vm_hwm_mib()
    );

    // =========================================================================
    // 3. One-time backend contexts & batch-invariant Stage-B shape compilation
    // =========================================================================
    #[cfg(feature = "cuda-e2e")]
    let mut gpu_stage_a_state = if use_gpu {
        use fluxe_stage_a_prover::CudaStageAContext;
        let t_ctx = Instant::now();
        let cuda_ctx = prover
            .create_cuda_context(&[layout.commit_num_vars])
            .expect("Stage-A create_cuda_context");
        let t_ctx_s = t_ctx.elapsed().as_secs_f64();
        let t_pin = Instant::now();
        let mut pinned =
            CudaStageAContext::alloc_pinned_poly(layout.commit_poly_len).expect("alloc_pinned_poly");
        // Pre-fault pinned buffer pages once during setup.
        (&mut *pinned).fill(0);
        let t_pin_s = t_pin.elapsed().as_secs_f64();
        println!(
            "[one-time setup] Stage-A GPU ctx={t_ctx_s:.3}s pinned_alloc_prefault({} MiB)={t_pin_s:.3}s",
            (layout.commit_poly_len * 8) / (1024 * 1024)
        );
        Some((cuda_ctx, pinned))
    } else {
        None
    };

    // Pre-allocate reusable Stage-A CPU witness buffer (8 GiB at N=65,536) during one-time setup
    // so steady-state CPU `pack+D` doesn't pay OS page-fault overhead on every batch.
    let mut cpu_poly_buf = if !use_gpu {
        let t_buf = Instant::now();
        let buf = vec![fluxe_batch_statement::field::fp_from_i64(0); layout.commit_poly_len];
        println!(
            "[one-time setup] Stage-A CPU poly_buf_prefault({} MiB)={:.3}s",
            (layout.commit_poly_len * 8) / (1024 * 1024),
            t_buf.elapsed().as_secs_f64()
        );
        Some(buf)
    } else {
        None
    };

    // Compile Stage-B batch-invariant shape ONCE (reused across all batches & verifier).
    let shape = {
        let t_sh = Instant::now();
        let digest = compute_batch_digest_from_client_slots(&sanitized);
        let session = stage_a_session(n, &digest);
        let (bundle_a_warm, slots_warm) = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                use fluxe_stage_a_prover::CudaStageAContext;
                let (cuda_ctx, pinned) = gpu_stage_a_state.as_mut().unwrap();
                let w = CudaStageAContext::pack_into_pinned_poly(&sanitized, DEFAULT_BZ_SQ, pinned)
                    .expect("warmup pack_into_pinned_poly");
                let slots: Vec<SlotInput> = w.w_words.par_iter().map(slot_from_w_words).collect();
                let ba = prover
                    .prove_stage_a_cuda(cuda_ctx, &matrices, &w, Some(pinned), &session)
                    .expect("warmup Stage-A CUDA prove");
                (ba, slots)
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!()
            }
        } else {
            let buf = cpu_poly_buf.take().unwrap();
            let w = BatchWitnessData::pack_reusing(&sanitized, DEFAULT_BZ_SQ, buf)
                .expect("warmup pack_reusing");
            let slots: Vec<SlotInput> = w.w_words.par_iter().map(slot_from_w_words).collect();
            let ba = prover
                .prove_witness(&matrices, &w, &session)
                .expect("warmup Stage-A CPU prove");
            cpu_poly_buf = Some(w.poly_evals);
            (ba, slots)
        };
        let st_warm = StageBStatement {
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &bundle_a_warm.public_inputs,
            stage_a_proof: &bundle_a_warm.proof,
            batch_digest: digest,
        };
        let t_tr = Instant::now();
        let trace_full = build_stage_b_trace(&slots_warm, &st_warm, BuildMode::Honest);
        assert_eq!(trace_full.violations, 0);
        let t_tr_s = t_tr.elapsed().as_secs_f64();
        let t_cmp = Instant::now();
        let shape = StageBCompiledShape::compile(&tables, trace_full);
        let t_cmp_s = t_cmp.elapsed().as_secs_f64();
        let g = &shape.geometry;
        println!(
            "[one-time setup] Stage-B shape compiled in {:.3}s (full_trace={t_tr_s:.3}s compile={t_cmp_s:.3}s) | dense_words={} dense_m={} committed_words={} copy_cells={} cap={} ops={}",
            t_sh.elapsed().as_secs_f64(),
            g.dense_words,
            g.dense_m,
            g.committed_words,
            g.copy_cells,
            g.capacity,
            g.operations
        );
        shape
    };

    #[cfg(feature = "gpu")]
    let mut stage_b_gpu_session = if use_gpu {
        let sess = flock_pq_agg::gpu::StageBGpuSession::from_shape(&tables, &shape)
            .expect("StageBGpuSession::from_shape");
        println!(
            "[one-time setup] Stage-B GPU ctx_create={:.3}s",
            sess.ctx_create_ns() as f64 / 1e9
        );
        Some(sess)
    } else {
        None
    };

    // =========================================================================
    // 4. Per-Batch E2E Benchmark Loop (strictly per-batch work only!)
    // =========================================================================
    for iter in 1..=iters {
        // ---- Stage A per-batch: pack+D + prove ----
        let (bundle_a, slots, digest, t_a_pack_d, t_a_prove, t_stage_a) = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                use fluxe_stage_a_prover::CudaStageAContext;
                let (cuda_ctx, pinned) = gpu_stage_a_state.as_mut().unwrap();

                let t_a = Instant::now();
                let witness =
                    CudaStageAContext::pack_into_pinned_poly(&sanitized, DEFAULT_BZ_SQ, pinned)
                        .expect("pack_into_pinned_poly");
                let slots: Vec<SlotInput> =
                    witness.w_words.par_iter().map(slot_from_w_words).collect();
                let digest = compute_batch_digest_from_client_slots(&sanitized);
                let session = stage_a_session(n, &digest);
                let t_pack_d = t_a.elapsed().as_secs_f64();

                let t_p = Instant::now();
                let bundle_a = prover
                    .prove_stage_a_cuda(cuda_ctx, &matrices, &witness, Some(pinned), &session)
                    .expect("Stage-A CUDA prove");
                let t_prove = t_p.elapsed().as_secs_f64();
                let t_total = t_a.elapsed().as_secs_f64();
                drop(witness);

                // Verify native Stage-A verifier accepts the CUDA proof (outside timer).
                prover
                    .local_verifier()
                    .unwrap()
                    .verify(&matrices, &bundle_a.public_inputs, &bundle_a.proof, &session)
                    .expect("native Stage-A verifier must accept CUDA proof");

                println!(
                    "[iter {iter} stage-A GPU] pack+D(pinned)={t_pack_d:.3}s prove_cuda={t_prove:.3}s (commit={:.3}s sumcheck={:.3}s pcs={:.3}s) | Stage-A={t_total:.3}s | proof={} B",
                    bundle_a.commit_seconds,
                    bundle_a.sumcheck_seconds,
                    bundle_a.pcs_prove_seconds,
                    bundle_a.proof.to_bytes().len(),
                );
                (bundle_a, slots, digest, t_pack_d, t_prove, t_total)
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!()
            }
        } else {
            let buf = cpu_poly_buf.take().unwrap();
            let t_a = Instant::now();
            let witness = BatchWitnessData::pack_reusing(&sanitized, DEFAULT_BZ_SQ, buf)
                .expect("pack_reusing");
            let slots: Vec<SlotInput> =
                witness.w_words.par_iter().map(slot_from_w_words).collect();
            let digest = compute_batch_digest_from_client_slots(&sanitized);
            let session = stage_a_session(n, &digest);
            let t_pack_d = t_a.elapsed().as_secs_f64();

            let t_p = Instant::now();
            let bundle_a = prover
                .prove_witness(&matrices, &witness, &session)
                .expect("Stage-A prove");
            let t_prove = t_p.elapsed().as_secs_f64();
            let t_total = t_a.elapsed().as_secs_f64();
            cpu_poly_buf = Some(witness.poly_evals);

            println!(
                "[iter {iter} stage-A CPU] pack+D={t_pack_d:.3}s prove_cpu={t_prove:.3}s (commit={:.3}s sumcheck={:.3}s pcs={:.3}s) | Stage-A={t_total:.3}s | proof={} B",
                bundle_a.commit_seconds,
                bundle_a.sumcheck_seconds,
                bundle_a.pcs_prove_seconds,
                bundle_a.proof.to_bytes().len(),
            );
            (bundle_a, slots, digest, t_pack_d, t_prove, t_total)
        };

        // ---- Stage B per-batch: trace_build (witness-only) + pack + prove ----
        let st = StageBStatement {
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &bundle_a.public_inputs,
            stage_a_proof: &bundle_a.proof,
            batch_digest: digest,
        };
        let t_b = Instant::now();
        let trace = build_stage_b_witness_only(&slots, &st, BuildMode::Honest);
        assert_eq!(trace.violations, 0);
        drop(slots);
        let t_trace_build = t_b.elapsed().as_secs_f64();

        let (bundle_b, t_b_pack, t_b_prove, t_stage_b) = if use_gpu {
            #[cfg(feature = "gpu")]
            {
                let sess = stage_b_gpu_session.as_mut().unwrap();
                let (bundle_b, gt) = sess
                    .prove_trace(&tables, &trace)
                    .expect("Stage-B GPU prove_trace");
                let t_pack = gt.pack_ns as f64 / 1e9;
                let t_prove = gt.prove_ns as f64 / 1e9;
                let t_total = t_b.elapsed().as_secs_f64();
                println!(
                    "[iter {iter} stage-B GPU] trace_build={t_trace_build:.3}s pack={t_pack:.3}s prove={t_prove:.3}s (gpack={:.3}s commit={:.3}s zc={:.3}s lc={:.3}s wir={:.3}s open={:.3}s gpu_tot={:.3}s) | Stage-B={t_total:.3}s | peak VRAM {:.1} MiB",
                    gt.gpu_pack_ns as f64 / 1e9,
                    gt.commit_ns as f64 / 1e9,
                    gt.zerocheck_ns as f64 / 1e9,
                    gt.lincheck_ns as f64 / 1e9,
                    gt.wiring_ns as f64 / 1e9,
                    gt.merged_open_ns as f64 / 1e9,
                    gt.gpu_total_ns as f64 / 1e9,
                    gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
                );
                (bundle_b, t_pack, t_prove, t_total)
            }
            #[cfg(not(feature = "gpu"))]
            {
                unreachable!()
            }
        } else {
            let (bundle_b, timing) = prove_cpu_with_shape(&tables, &shape, &trace);
            let t_pack = timing.pack_ns as f64 / 1e9;
            let t_prove = timing.prove_ns as f64 / 1e9;
            let t_total = t_b.elapsed().as_secs_f64();
            println!(
                "[iter {iter} stage-B CPU] trace_build={t_trace_build:.3}s pack={t_pack:.3}s prove={t_prove:.3}s | Stage-B={t_total:.3}s"
            );
            (bundle_b, t_pack, t_prove, t_total)
        };
        drop(trace);
        let stage_b_proof_bytes =
            bincode::serialized_size(&(&bundle_b.proof, &bundle_b.commitment)).unwrap_or(0);

        // ---- Outer verify (separate: precompiled shape, 0.000s rebuild, real flock_verify) ----
        let (_, v_ns) =
            verify_with_shape(&tables, &shape, &st, &bundle_b).expect("outer flock-pack verify");
        let t_verify = v_ns as f64 / 1e9;

        let t_e2e = t_stage_a + t_stage_b;
        println!(
            "[iter {iter} per-batch E2E {} N={n}] Stage-A={t_stage_a:.3}s (pack+D={t_a_pack_d:.3}s + prove={t_a_prove:.3}s) + Stage-B={t_stage_b:.3}s (trace_build={t_trace_build:.3}s + pack={t_b_pack:.3}s + prove={t_b_prove:.3}s) => TOTAL={t_e2e:.3}s ({:.0} tx/s) | verify={t_verify:.3}s | proof={} B | RSS {} MiB",
            if use_gpu { "GPU" } else { "CPU" },
            n as f64 / t_e2e,
            stage_b_proof_bytes,
            vm_hwm_mib()
        );
    }
}
