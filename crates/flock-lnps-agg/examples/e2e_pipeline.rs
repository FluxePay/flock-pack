//! Full end-to-end 3-stage pipeline (CPU or `--gpu` CUDA):
//!
//!   One-time setup (EXCLUDED from per-batch E2E):
//!     - Generate/load client proofs, public params, matrices, pinned Akita setup, PqTables
//!     - Stage-A GPU context (`create_cuda_context`)
//!     - Stage-B batch-invariant compiled circuit shape (`FlockLnpsCompiledShape::compile_from_catalog` or `--shape-cache`)
//!     - Stage-B GPU session (`FlockLnpsGpuSession::from_shape`)
//!
//!   Pre-batch admission (timed separately, EXCLUDED from per-batch E2E):
//!     - `sanitize`: verify/extract N client proofs (`sanitize_to_compact_batch` on GPU / `unpack_and_sanitize_proofs` on CPU)
//!
//!   Per-batch E2E (the measured steady-state throughput metric):
//!     - Stage A: `pack+D` + `prove` (`prove_compact_batch_cuda_with_hook` / `stream_pack_slots_cpu` + `prove_witness`)
//!     - Stage B: `trace_build` (Half-1 overlapped concurrently with GPU Akita PCS -> Half-2 -> `prove_trace`, or sequential CPU)
//!     - Total Per-Batch E2E = wall-clock time from Stage-A start to Stage-B proof ready!
//!
//!   Verify (timed separately):
//!     - `verify_with_shape` (`flock_verify` + native public bindings; 0.000s circuit rebuild)
//!
//! Usage:
//!   CPU: `MIMALLOC_PURGE_DELAY=-1 cargo run --release -p flock-lnps-agg --example e2e_pipeline -- [N] [--cpu] [--iters K] [--shape-cache PATH] [--cache-sanitized PATH]`
//!   GPU: `MIMALLOC_PURGE_DELAY=-1 cargo run --release -p flock-lnps-agg --features cuda-e2e --example e2e_pipeline -- [N] --gpu [--iters K] [--shape-cache PATH] [--cache-sanitized PATH]`


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_lnps_agg::backend::{FlockLnpsCompiledShape, prove_cpu_with_shape, verify_with_shape};
#[cfg(feature = "cuda-e2e")]
use flock_lnps_agg::circuit::{
    FlockLnpsWitnessPart1, build_flock_lnps_witness_part1_stmt, build_flock_lnps_witness_part2_pcs,
};
use flock_lnps_agg::circuit::{
    BuildMode, PqTables, FlockLnpsStatement, build_flock_lnps_witness_only,
};
#[cfg(feature = "cuda-e2e")]
use lnps_batch_statement::layout::PROTOCOL_VERSION;
use lnps_batch_statement::layout::{PublicMatrices, batch_nv_gv};
#[cfg(feature = "cuda-e2e")]
use lnps_akita_agg::AkitaAggPublicInputs;
use lnps_akita_agg::{AkitaAggProver, AkitaAggVerifier, stream_pack_slots_cpu};
use lnps_zk::{ClientPublicParams, prove_client_proof};
use lnps_spend_circuit::SpendWitness;
use lnps_wire::{ClientPqProof, DUMMY_NOOP_PUB};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use std::path::PathBuf;
use std::time::Instant;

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
    let mut shape_cache: Option<PathBuf> = None;
    let mut proofs_cache: Option<PathBuf> = None;
    let mut use_gpu = false;
    let mut iters: usize = 2;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--shape-cache" => {
                shape_cache = Some(PathBuf::from(it.next().expect("--shape-cache PATH")))
            }
            "--cache-sanitized" => {
                proofs_cache = Some(PathBuf::from(it.next().expect("--cache-sanitized PATH")))
            }
            "--gpu" => use_gpu = true,
            "--cpu" => use_gpu = false,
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

    // Spawn on a 32 MiB stack thread so nv=33 (N=65,536) never risks stack overflow.
    std::thread::Builder::new()
        .name("e2e_pipeline".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || run_pipeline(n, use_gpu, iters, shape_cache, proofs_cache))
        .expect("spawn e2e_pipeline thread")
        .join()
        .expect("e2e_pipeline panicked");
}

fn load_or_generate_client_proofs(
    pp: &ClientPublicParams,
    cache_path: Option<&std::path::Path>,
) -> (ClientPqProof, Vec<(lnps_wire::PublicInputs, ClientPqProof)>, bool) {
    #[derive(serde::Serialize, serde::Deserialize)]
    struct ClientProofCache {
        magic: [u8; 8],
        dummy_proof: Vec<u8>,
        base_proofs: Vec<Vec<u8>>,
    }
    const MAGIC: [u8; 8] = *b"FLKPR001";

    if let Some(p) = cache_path {
        if p.exists() {
            if let Ok(file) = std::fs::File::open(p) {
                let reader = std::io::BufReader::new(file);
                if let Ok(c) = bincode::deserialize_from::<_, ClientProofCache>(reader) {
                    if c.magic == MAGIC && c.base_proofs.len() == 64 {
                        if let Ok(dummy) = ClientPqProof::from_bytes(&c.dummy_proof) {
                            let parsed: Result<Vec<_>, _> = c
                                .base_proofs
                                .iter()
                                .map(|b| ClientPqProof::from_bytes(b).map(|pr| (DUMMY_NOOP_PUB, pr)))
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
    let dummy_proof = prove_client_proof(pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
        .expect("prove real ClientPqProof dummy_noop");
    let base_proofs: Vec<_> = (0..64usize)
        .into_par_iter()
        .map(|k| {
            let mut rng_seed = [0x66u8; 32];
            rng_seed[0] = k as u8;
            rng_seed[1] = (k >> 8) as u8;
            let pr = prove_client_proof(pp, &DUMMY_NOOP_PUB, &dummy_wit, &rng_seed)
                .expect("prove real ClientPqProof");
            (DUMMY_NOOP_PUB, pr)
        })
        .collect();

    if let Some(p) = cache_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let cache = ClientProofCache {
            magic: MAGIC,
            dummy_proof: dummy_proof.to_bytes().expect("serialize dummy_proof"),
            base_proofs: base_proofs
                .iter()
                .map(|(_, pr)| pr.to_bytes().expect("serialize ClientPqProof"))
                .collect(),
        };
        if let Ok(file) = std::fs::File::create(p) {
            let mut w = std::io::BufWriter::new(file);
            if let Err(e) = bincode::serialize_into(&mut w, &cache) {
                eprintln!("[warn] failed to write proof cache {}: {e}", p.display());
            }
        }
    }
    (dummy_proof, base_proofs, false)
}

fn run_pipeline(
    n: usize,
    use_gpu: bool,
    iters: usize,
    shape_cache: Option<PathBuf>,
    proofs_cache: Option<PathBuf>,
) {
    let (nv_g, nv_v) = batch_nv_gv(n).expect("supported batch size (64..=65536)");
    #[cfg(not(target_arch = "wasm32"))]
    if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
        eprintln!(
            "[note] MIMALLOC_PURGE_DELAY is unset; for steady-state multi-batch throughput, \
             set MIMALLOC_PURGE_DELAY=-1 to avoid cross-batch allocator page-purge stalls."
        );
    }
    println!(
        "mode={} N={n} nv_G={nv_g} nv_V={nv_v} threads={} iters={iters}",
        if use_gpu { "GPU" } else { "CPU" },
        rayon::current_num_threads(),
    );

    // =========================================================================
    // 1. One-time setup (EXCLUDED from per-batch E2E)
    // =========================================================================
    let t_setup = Instant::now();
    let pp = ClientPublicParams::from_seed([0x42u8; 32]);
    let matrices = PublicMatrices::from_client_pp(&pp);
    let (dummy_proof, base_proofs, proofs_from_cache) =
        load_or_generate_client_proofs(&pp, proofs_cache.as_deref());
    let raw: Vec<(lnps_wire::PublicInputs, ClientPqProof)> =
        (0..n).map(|i| base_proofs[i % base_proofs.len()].clone()).collect();
    drop(base_proofs);
    let prover = AkitaAggProver::from_pinned_catalog(nv_g)
        .expect("AkitaAggProver::from_pinned_catalog");
    let verifier_a = AkitaAggVerifier::from_pinned_catalog(prover.verifier_setup.clone())
        .expect("AkitaAggVerifier::from_pinned_catalog");
    let tables = PqTables::new();
    let t_setup_clients = t_setup.elapsed().as_secs_f64();
    println!(
        "[one-time setup] {n} real ClientPqProof slots (64 distinct, {}) + params + B3 catalog in {t_setup_clients:.2}s",
        if proofs_from_cache { "cached" } else { "fresh" }
    );

    // =========================================================================
    // 2. Stage-A GPU context (one-time) + Pre-batch admission (EXCLUDED from E2E)
    //    GPU mode uses `sanitize_to_compact_batch` (~99.5 KiB/slot pinned compact
    //    wire buffers, zero staging copies); CPU mode uses `unpack_and_sanitize_proofs`.
    // =========================================================================
    #[cfg(feature = "cuda-e2e")]
    let gpu_stage_a_ctx = if use_gpu {
        let t_ctx = Instant::now();
        let cuda_ctx = prover
            .create_cuda_context(&[(nv_g, nv_v)])
            .expect("Stage-A create_cuda_context (zero silent fallback)");
        let t_ctx_s = t_ctx.elapsed().as_secs_f64();
        println!(
            "[one-time setup] Stage-A GPU ctx={t_ctx_s:.3}s | RSS {} MiB",
            vm_hwm_mib()
        );
        Some(cuda_ctx)
    } else {
        None
    };

    #[cfg(feature = "cuda-e2e")]
    let (pubs, mut sanitized, mut compact_batch) = if use_gpu {
        let t_san = Instant::now();
        let (compact, status) = prover
            .sanitize_to_compact_batch(&pp, &matrices, &raw, &dummy_proof)
            .expect("sanitize_to_compact_batch");
        let t_sanitize = t_san.elapsed().as_secs_f64();
        assert_eq!(status.replaced_count(), 0, "some real client proofs were rejected");
        drop(raw);
        let pubs = compact.pubs.clone();
        println!(
            "[admission (excl. E2E)] sanitize_to_compact(verify {n} ClientPqProof)={t_sanitize:.3}s (compact pinned slots retained) | liveRSS {} MiB HWM {} MiB",
            vm_rss_mib(),
            vm_hwm_mib()
        );
        (pubs, None, Some(compact))
    } else {
        let t_san = Instant::now();
        let (san, status) = prover
            .unpack_and_sanitize_proofs(&pp, &matrices, &raw, &dummy_proof)
            .expect("unpack_and_sanitize_proofs");
        let t_sanitize = t_san.elapsed().as_secs_f64();
        assert_eq!(status.replaced_count(), 0, "some real client proofs were rejected");
        drop(raw);
        let pubs: Vec<_> = san.iter().map(|s| s.pub_inputs).collect();
        println!(
            "[admission (excl. E2E)] sanitize(verify {n} ClientPqProof)={t_sanitize:.3}s (slots retained) | liveRSS {} MiB HWM {} MiB",
            vm_rss_mib(),
            vm_hwm_mib()
        );
        (pubs, Some(san), None)
    };

    #[cfg(not(feature = "cuda-e2e"))]
    let (pubs, mut sanitized) = {
        let t_san = Instant::now();
        let (san, status) = prover
            .unpack_and_sanitize_proofs(&pp, &matrices, &raw, &dummy_proof)
            .expect("unpack_and_sanitize_proofs");
        let t_sanitize = t_san.elapsed().as_secs_f64();
        assert_eq!(status.replaced_count(), 0, "some real client proofs were rejected");
        drop(raw);
        let pubs: Vec<_> = san.iter().map(|s| s.pub_inputs).collect();
        println!(
            "[admission (excl. E2E)] sanitize(verify {n} ClientPqProof)={t_sanitize:.3}s (slots retained) | liveRSS {} MiB HWM {} MiB",
            vm_rss_mib(),
            vm_hwm_mib()
        );
        (pubs, Some(san))
    };

    // =========================================================================
    // 3. One-time Stage-B compiled shape & Stage-B GPU session
    // =========================================================================

    let compile_shape = || {
        let t_sh = Instant::now();
        let (shape, from_cache) = if let Some(ref p) = shape_cache {
            if p.exists() {
                match FlockLnpsCompiledShape::load_from_file(&tables, p, n) {
                    Ok(sh) => (sh, true),
                    Err(e) => {
                        eprintln!(
                            "[warn] shape cache {} unusable ({e}); recompiling fresh",
                            p.display()
                        );
                        let sh = FlockLnpsCompiledShape::compile_from_catalog(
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
                let sh = FlockLnpsCompiledShape::compile_from_catalog(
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
                FlockLnpsCompiledShape::compile_from_catalog(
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
            "[one-time setup] Stage-B shape {} in {:.3}s | dense_words={} ({:.2}M) dense_m={} committed_words={} copy_cells={} cap={} ops={} | liveRSS {} MiB HWM {} MiB",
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
        let sess = flock_lnps_agg::gpu::FlockLnpsGpuSession::from_shape(&tables, shape.as_ref().unwrap())
            .expect("FlockLnpsGpuSession::from_shape (zero silent fallback)");
        println!(
            "[one-time setup] Stage-B GPU ctx_create={:.3}s | RSS {} MiB",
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
        let t_e2e_start = Instant::now();
        let (
            bundle_a,
            digests,
            trace,
            t_a_pack_d,
            t_a_prove,
            t_stage_a,
            t_part1,
            t_part2,
            t_join_wait,
        ) = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                let cuda_ctx = gpu_stage_a_ctx.as_ref().unwrap();
                let compact_ref = compact_batch.as_ref().unwrap();
                let stage_b_session_resident = stage_b_gpu_session.is_some();
                let pp_ref = &pp;
                let matrices_ref = &matrices;
                let pubs_ref = &pubs;

                let t_a = Instant::now();
                let ((bundle_a, _pubs_a, digests), t_stage_a, (part1, t_part1), t_join_wait) =
                    std::thread::scope(|scope| {
                        let mut part1_handle: Option<
                            std::thread::ScopedJoinHandle<'_, (FlockLnpsWitnessPart1, f64)>,
                        > = None;

                        let stage_a_res = prover
                            .prove_compact_batch_cuda_with_hook(
                                cuda_ctx,
                                pp_ref,
                                matrices_ref,
                                compact_ref,
                                |hook_data| {
                                    let stmt_tx = hook_data.statement_transcript.to_vec();
                                    let stmt_bytes = hook_data.statement_proof_bytes;
                                    let stage_a_pub_hook = AkitaAggPublicInputs {
                                        protocol_version: PROTOCOL_VERSION,
                                        n_slots: hook_data.n_slots,
                                        nv_g: hook_data.nv_g,
                                        nv_v: hook_data.nv_v,
                                        matrix_seed: matrices_ref.matrix_seed,
                                        d_pub: hook_data.d_pub,
                                        commit_g_bytes: hook_data.commit_g_bytes.to_vec(),
                                        commit_v_bytes: hook_data.commit_v_bytes.to_vec(),
                                        digests_check: hook_data.openings.digests_check.clone(),
                                    };
                                    let h = std::thread::Builder::new()
                                        .name("stage_b_part1".into())
                                        .stack_size(32 * 1024 * 1024)
                                        .spawn_scoped(scope, move || {
                                            let t_p1 = Instant::now();
                                            let p1 = build_flock_lnps_witness_part1_stmt(
                                                pp_ref,
                                                matrices_ref,
                                                &stage_a_pub_hook,
                                                &stmt_tx,
                                                stmt_bytes,
                                                pubs_ref,
                                                BuildMode::Honest,
                                            );
                                            (p1, t_p1.elapsed().as_secs_f64())
                                        })
                                        .expect("spawn stage_b_part1 thread");
                                    part1_handle = Some(h);
                                },
                            )
                            .expect("Stage-A CUDA prove_compact_batch_cuda_with_hook");
                        if stage_b_session_resident {
                            // Stage-B GPU context is already resident in VRAM; request only
                            // incremental headroom so the Stage-A async mempool stays warm.
                            const STAGE_B_INCREMENTAL_RESERVE_BYTES: usize = 2usize << 30;
                            cuda_ctx
                                .release_stmt_scratch_with_reserve(STAGE_B_INCREMENTAL_RESERVE_BYTES)
                                .expect("Stage-A release_stmt_scratch_with_reserve");
                        } else {
                            cuda_ctx
                                .release_stmt_scratch()
                                .expect("Stage-A release_stmt_scratch");
                        }
                        let t_stage_a = t_a.elapsed().as_secs_f64();

                        let t_jw = Instant::now();
                        let part1_out = part1_handle
                            .expect("Stage-A on_statement_ready hook must fire")
                            .join()
                            .expect("stage_b_part1 thread panicked");
                        let t_join_wait = t_jw.elapsed().as_secs_f64();
                        (stage_a_res, t_stage_a, part1_out, t_join_wait)
                    });

                let t_p2 = Instant::now();
                let trace = build_flock_lnps_witness_part2_pcs(
                    part1,
                    &prover.verifier_setup,
                    &bundle_a.public_inputs,
                    &bundle_a.proof.selection_bytes,
                    &bundle_a.proof.embedded_transcript,
                );
                assert_eq!(trace.violations, 0);
                let t_part2 = t_p2.elapsed().as_secs_f64();

                let t_a_prove =
                    bundle_a.commit_seconds + bundle_a.statement_seconds + bundle_a.pcs_prove_seconds;
                let t_a_pack_d = (t_stage_a - t_a_prove).max(0.0);
                (
                    bundle_a,
                    digests,
                    trace,
                    t_a_pack_d,
                    t_a_prove,
                    t_stage_a,
                    t_part1,
                    t_part2,
                    t_join_wait,
                )
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!("--gpu requires --features cuda-e2e")
            }
        } else {
            let t_a = Instant::now();
            let witness = stream_pack_slots_cpu(&pp, sanitized.as_ref().unwrap())
                .expect("stream_pack_slots_cpu");
            let digests = witness.digests().to_vec();
            let t_a_pack_d = t_a.elapsed().as_secs_f64();
            if iter == iters {
                drop(sanitized.take());
            }

            let t_p = Instant::now();
            let bundle_a = prover
                .prove_witness(&pp, &matrices, &witness)
                .expect("Stage-A CPU prove_witness");
            let t_a_prove = t_p.elapsed().as_secs_f64();
            let t_stage_a = t_a.elapsed().as_secs_f64();
            // Drop Stage-A witness buffers (`v_cells`, `g_table`) BEFORE Stage B!
            drop(witness);

            let st_tmp = FlockLnpsStatement {
                pp: &pp,
                matrices: &matrices,
                verifier_setup: &prover.verifier_setup,
                stage_a_pub: &bundle_a.public_inputs,
                stage_a_proof: &bundle_a.proof,
                pubs: &pubs,
                digests: &digests,
            };
            let t_tb = Instant::now();
            let trace = build_flock_lnps_witness_only(&st_tmp, BuildMode::Honest);
            assert_eq!(trace.violations, 0);
            let t_tb_s = t_tb.elapsed().as_secs_f64();
            (
                bundle_a,
                digests,
                trace,
                t_a_pack_d,
                t_a_prove,
                t_stage_a,
                t_tb_s,
                0.0,
                0.0,
            )
        };

        let shape_ref = shape.get_or_insert_with(compile_shape);
        let t_trace_build = t_part1 + t_part2;

        let (bundle_b, t_b_pack, t_b_prove, gpu_detail) = if use_gpu {
            #[cfg(feature = "cuda-e2e")]
            {
                let sess = stage_b_gpu_session.as_mut().unwrap();
                let (bundle_b, gt) = sess
                    .prove_trace(&tables, &trace)
                    .expect("Stage-B GPU prove_trace");
                let t_pack = gt.pack_ns as f64 / 1e9;
                let t_prove = gt.prove_ns as f64 / 1e9;
                let detail = format!(
                    " (gpack={:.3}s commit={:.3}s zc={:.3}s lc={:.3}s wir={:.3}s open={:.3}s gpu_tot={:.3}s) | peak VRAM {:.1} MiB",
                    gt.gpu_pack_ns as f64 / 1e9,
                    gt.commit_ns as f64 / 1e9,
                    gt.zerocheck_ns as f64 / 1e9,
                    gt.lincheck_ns as f64 / 1e9,
                    gt.wiring_ns as f64 / 1e9,
                    gt.merged_open_ns as f64 / 1e9,
                    gt.gpu_total_ns as f64 / 1e9,
                    gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
                );
                (bundle_b, t_pack, t_prove, detail)
            }
            #[cfg(not(feature = "cuda-e2e"))]
            {
                unreachable!()
            }
        } else {
            let (bundle_b, timing) = prove_cpu_with_shape(&tables, shape_ref, &trace);
            let t_pack = timing.pack_ns as f64 / 1e9;
            let t_prove = timing.prove_ns as f64 / 1e9;
            (bundle_b, t_pack, t_prove, String::new())
        };
        let t_e2e = if use_gpu {
            t_e2e_start.elapsed().as_secs_f64()
        } else {
            t_stage_a + t_trace_build + t_b_pack + t_b_prove
        };
        drop(trace);
        if iter == iters {
            drop(sanitized.take());
            #[cfg(feature = "cuda-e2e")]
            drop(compact_batch.take());
        }
        let stage_b_proof_bytes =
            bincode::serialized_size(&(&bundle_b.proof, &bundle_b.commitment)).unwrap_or(0);

        let t_stage_b = t_trace_build + t_b_pack + t_b_prove;
        let overlap_saved = (t_stage_a + t_stage_b - t_e2e).max(0.0);

        // Native Stage-A verify check (outside per-batch E2E timer)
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
            .expect("native Stage-A verifier must accept");
        let t_verify_a = t_va.elapsed().as_secs_f64();

        println!(
            "[iter {iter} stage-A {}] pack+D={t_a_pack_d:.3}s prove={t_a_prove:.3}s (commit={:.3}s stmt={:.3}s pcs={:.3}s) | Stage-A={t_stage_a:.3}s | verify_a={t_verify_a:.3}s | proof={} B | liveRSS {} MiB HWM {} MiB",
            if use_gpu { "GPU" } else { "CPU" },
            bundle_a.commit_seconds,
            bundle_a.statement_seconds,
            bundle_a.pcs_prove_seconds,
            bundle_a.proof.total_proof_bytes(),
            vm_rss_mib(),
            vm_hwm_mib(),
        );
        println!(
            "[iter {iter} stage-B {}] trace_build={t_trace_build:.3}s (part1={t_part1:.3}s part2={t_part2:.3}s join_wait={t_join_wait:.3}s) pack={t_b_pack:.3}s prove={t_b_prove:.3}s{gpu_detail} | Stage-B(unoverlapped)={t_stage_b:.3}s | overlap_saved={overlap_saved:.3}s",
            if use_gpu { "GPU" } else { "CPU" },
        );

        // ---- Outer verify (separate: precompiled shape, 0.000s rebuild, D_pub + sponge/fee + digests + flock_verify) ----
        let st = FlockLnpsStatement {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &bundle_a.public_inputs,
            stage_a_proof: &bundle_a.proof,
            pubs: &pubs,
            digests: &digests,
        };
        let t_v = Instant::now();
        let (_, v_ns) = verify_with_shape(&tables, shape_ref, &st, &bundle_b)
            .expect("outer flock-pack verify");
        let t_verify_total = t_v.elapsed().as_secs_f64();
        let t_verify_flock = v_ns as f64 / 1e9;

        println!(
            "[iter {iter} per-batch E2E {} N={n}] Stage-A={t_stage_a:.3}s (pack+D={t_a_pack_d:.3}s + prove={t_a_prove:.3}s) + Stage-B={t_stage_b:.3}s (trace={t_trace_build:.3}s + pack={t_b_pack:.3}s + prove={t_b_prove:.3}s) - overlap={overlap_saved:.3}s => TOTAL={t_e2e:.3}s ({:.0} tx/s) | verify={t_verify_total:.3}s (flock={t_verify_flock:.3}s) | proof={} B | liveRSS {} MiB HWM {} MiB",
            if use_gpu { "GPU" } else { "CPU" },
            n as f64 / t_e2e,
            stage_b_proof_bytes,
            vm_rss_mib(),
            vm_hwm_mib()
        );
    }
}
