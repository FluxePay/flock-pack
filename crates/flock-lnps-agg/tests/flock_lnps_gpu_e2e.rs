//! End-to-end Stage-B GPU integration tests for the canonical Fluxe PQ aggregation pipeline.


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(not(feature = "cuda-e2e"))]
#[test]
fn test_stage_b_gpu_real_stage_a_prove_and_verify_n64() {
    panic!("flock_lnps_gpu_e2e requires `--features cuda-e2e` (silent CPU fallback is disabled)");
}

#[cfg(not(feature = "cuda-e2e"))]
#[test]
fn test_stage_b_gpu_batch_invariant_session_reuse_n64() {
    panic!("flock_lnps_gpu_e2e requires `--features cuda-e2e` (silent CPU fallback is disabled)");
}

#[cfg(not(feature = "cuda-e2e"))]
#[test]
fn test_stage_b_gpu_fault_injection_all_attacks_rejected() {
    panic!("flock_lnps_gpu_e2e requires `--features cuda-e2e` (silent CPU fallback is disabled)");
}

#[cfg(feature = "cuda-e2e")]
mod gpu_e2e {
    use flock_lnps_agg::backend::{
        FlockLnpsCompiledShape, FlockLnpsProofBundle, verify_flock_lnps, verify_with_shape,
    };
    use flock_lnps_agg::circuit::{
        BuildMode, PqTables, FlockLnpsStatement, build_flock_lnps_witness_only,
    };
    use flock_lnps_agg::gpu::{FlockLnpsGpuSession, FlockLnpsGpuTiming};
    use lnps_batch_statement::layout::{PublicMatrices, batch_nv_gv};
    use lnps_akita_agg::{
        CudaAggContext, PinnedBatchWorkspace, AkitaAggBundle, AkitaAggProver, AkitaAggVerifier,
    };
    use lnps_zk::{ClientPublicParams, prove_client_proof};
    use lnps_ring::Fp64;
    use lnps_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
    use lnps_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs};
    use std::sync::{Mutex, OnceLock};

    struct Batch {
        bundle: AkitaAggBundle,
        pubs: Vec<PublicInputs>,
        digests: Vec<SpendPublicDigests>,
    }

    struct SharedGpuN64Fixture {
        tables: PqTables,
        prover: AkitaAggProver,
        stage_a_ctx: CudaAggContext,
        pp: ClientPublicParams,
        matrices: PublicMatrices,
        dummy_proof: ClientPqProof,
        raw2: Vec<(PublicInputs, ClientPqProof)>,
        b1: Batch,
        b2: Batch,
        shape: FlockLnpsCompiledShape,
        session: Mutex<FlockLnpsGpuSession>,
        b1_proof: FlockLnpsProofBundle,
        b1_gpu_timing: FlockLnpsGpuTiming,
    }

    fn sample_real_spend(pp: &ClientPublicParams) -> (PublicInputs, SpendWitness) {
        let params = &pp.circuit;
        let nk = [[0x11u8; 32], [0x12u8; 32]];
        let in0 = NoteWitness {
            value: 700,
            asset_id: 1,
            owner_pk: [0x22u8; 32],
            rho: [0x33u8; 32],
            r_cm: [0x44u8; 32],
        };
        let in1 = NoteWitness {
            value: 350,
            asset_id: 1,
            owner_pk: [0x55u8; 32],
            rho: [0x66u8; 32],
            r_cm: [0x77u8; 32],
        };
        let cm0 = params.ajtai_note_commit(&in0);
        let cm1 = params.ajtai_note_commit(&in1);
        let mut p0_sibs = [[Fp64::ZERO; 14]; 32];
        let mut p1_sibs = [[Fp64::ZERO; 14]; 32];
        let mut cur0 = cm0;
        let mut cur1 = cm1;
        for lvl in 0..31 {
            p0_sibs[lvl] = [Fp64::from_u64((lvl + 10) as u64); 14];
            p1_sibs[lvl] = [Fp64::from_u64((lvl + 50) as u64); 14];
            cur0 = params.ajtai_merkle_compress(&cur0, &p0_sibs[lvl]);
            cur1 = params.ajtai_merkle_compress(&p1_sibs[lvl], &cur1);
        }
        p0_sibs[31] = cur1;
        p1_sibs[31] = cur0;
        let out0 = NoteWitness {
            value: 600,
            asset_id: 1,
            owner_pk: [0x88u8; 32],
            rho: [0x99u8; 32],
            r_cm: [0xAAu8; 32],
        };
        let out1 = NoteWitness {
            value: 440,
            asset_id: 1,
            owner_pk: [0xBBu8; 32],
            rho: [0xCCu8; 32],
            r_cm: [0xDDu8; 32],
        };
        let spend = SpendWitness {
            in_notes: [in0, in1],
            out_notes: [out0, out1],
            nk,
            merkle_paths: [
                MerklePath {
                    siblings: p0_sibs.to_vec(),
                    dir_bits: [0u8; 32],
                },
                MerklePath {
                    siblings: p1_sibs.to_vec(),
                    dir_bits: [1u8; 32],
                },
            ],
            fee: 10,
        };
        let (pub_in, _) = spend
            .compute_public_inputs(params)
            .expect("compute_public_inputs");
        (pub_in, spend)
    }

    fn make_st<'a>(
        prover: &'a AkitaAggProver,
        pp: &'a ClientPublicParams,
        matrices: &'a PublicMatrices,
        b: &'a Batch,
    ) -> FlockLnpsStatement<'a> {
        FlockLnpsStatement {
            pp,
            matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &b.bundle.public_inputs,
            stage_a_proof: &b.bundle.proof,
            pubs: &b.pubs,
            digests: &b.digests,
        }
    }

    fn shared_gpu_n64() -> &'static SharedGpuN64Fixture {
        static FIXTURE: OnceLock<SharedGpuN64Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let n = 64usize;
            let (nv_g, nv_v) = batch_nv_gv(n).unwrap();
            let tables = PqTables::new();
            let prover = AkitaAggProver::from_pinned_catalog(nv_g)
                .expect("AkitaAggProver::from_pinned_catalog");
            let stage_a_ctx = prover
                .create_cuda_context(&[(nv_g, nv_v)])
                .expect("create_cuda_context (zero silent fallback)");
            let pp = ClientPublicParams::from_seed([0x42u8; 32]);
            let matrices = PublicMatrices::from_client_pp(&pp);

            let (spend_pub, spend_wit) = sample_real_spend(&pp);
            let spend_proof = prove_client_proof(&pp, &spend_pub, &spend_wit, &[0x55u8; 32])
                .expect("prove real spend ClientPqProof");
            let dummy_wit = SpendWitness::dummy_noop();
            let dummy_proof = prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                .expect("prove real dummy ClientPqProof");

            let raw1: Vec<(PublicInputs, ClientPqProof)> = (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        (spend_pub, spend_proof.clone())
                    } else {
                        (DUMMY_NOOP_PUB, dummy_proof.clone())
                    }
                })
                .collect();
            let raw2: Vec<(PublicInputs, ClientPqProof)> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        (spend_pub, spend_proof.clone())
                    } else {
                        (DUMMY_NOOP_PUB, dummy_proof.clone())
                    }
                })
                .collect();

            let verifier_a = AkitaAggVerifier::from_pinned_catalog(prover.verifier_setup.clone())
                .expect("AkitaAggVerifier");
            let (bundle1, status1, pubs1, digests1) = prover
                .prove_clients_cuda(&stage_a_ctx, &pp, &matrices, &raw1, &dummy_proof)
                .expect("prove_clients_cuda B1");
            assert_eq!(status1.replaced_count(), 0);
            verifier_a
                .verify(&pp, &matrices, &pubs1, &digests1, &bundle1.public_inputs, &bundle1.proof)
                .expect("AkitaAggVerifier must verify CUDA B1");
            let b1 = Batch {
                bundle: bundle1,
                pubs: pubs1,
                digests: digests1,
            };

            let (bundle2, status2, pubs2, digests2) = prover
                .prove_clients_cuda(&stage_a_ctx, &pp, &matrices, &raw2, &dummy_proof)
                .expect("prove_clients_cuda B2");
            assert_eq!(status2.replaced_count(), 0);
            verifier_a
                .verify(&pp, &matrices, &pubs2, &digests2, &bundle2.public_inputs, &bundle2.proof)
                .expect("AkitaAggVerifier must verify CUDA B2");
            let b2 = Batch {
                bundle: bundle2,
                pubs: pubs2,
                digests: digests2,
            };

            let shape = FlockLnpsCompiledShape::compile_from_catalog(
                &tables,
                &pp,
                &matrices,
                &prover.verifier_setup,
                n,
            );
            // Fails hard if ANY live non-Blake3 table is not ProgramTape::Compact!
            let mut session = FlockLnpsGpuSession::from_shape(&tables, &shape)
                .expect("FlockLnpsGpuSession::from_shape (zero silent fallback)");
            let st1 = make_st(&prover, &pp, &matrices, &b1);
            let wit1 = build_flock_lnps_witness_only(&st1, BuildMode::Honest);
            assert_eq!(wit1.violations, 0);
            let (b1_proof, b1_gpu_timing) = session
                .prove_trace(&tables, &wit1)
                .expect("honest N=64 GPU prove must succeed");

            SharedGpuN64Fixture {
                tables,
                prover,
                stage_a_ctx,
                pp,
                matrices,
                dummy_proof,
                raw2,
                b1,
                b2,
                shape,
                session: Mutex::new(session),
                b1_proof,
                b1_gpu_timing,
            }
        })
    }

    #[test]
    fn test_stage_b_gpu_real_stage_a_prove_and_verify_n64() {
        let fx = shared_gpu_n64();
        let st = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let gt = &fx.b1_gpu_timing;
        println!(
            "[GPU N=64] dense_words={} ({:.2}M) dense_m={} pack={:.1}ms prove={:.1}ms peak_vram={:.1} MiB",
            fx.shape.geometry.dense_words,
            fx.shape.geometry.dense_words as f64 / 1e6,
            fx.shape.geometry.dense_m,
            gt.pack_ns as f64 / 1e6,
            gt.prove_ns as f64 / 1e6,
            gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
        );
        let (_, vt) = verify_flock_lnps(&fx.tables, &st, &fx.b1_proof)
            .expect("honest GPU Stage-B proof must verify");
        verify_with_shape(&fx.tables, &fx.shape, &st, &fx.b1_proof)
            .expect("honest GPU Stage-B verify_with_shape must verify");
        println!(
            "[GPU N=64] verify Ok rebuild={:.1}ms flock={:.1}ms",
            vt.rebuild_ns as f64 / 1e6,
            vt.flock_verify_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_gpu_batch_invariant_session_reuse_n64() {
        let fx = shared_gpu_n64();
        let st1 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);

        let mut ws = PinnedBatchWorkspace::alloc(fx.raw2.len()).expect("PinnedBatchWorkspace::alloc");
        let (b2_reused, status2, pubs2, digests2) = fx
            .prover
            .prove_with_reused_buffers_cuda(
                &fx.stage_a_ctx,
                &fx.pp,
                &fx.matrices,
                &fx.raw2,
                &fx.dummy_proof,
                &mut ws,
            )
            .expect("prove_with_reused_buffers_cuda B2");
        assert_eq!(status2.replaced_count(), 0);
        assert_eq!(b2_reused.public_inputs, fx.b2.bundle.public_inputs);
        assert_eq!(b2_reused.proof, fx.b2.bundle.proof);

        let b2_batch = Batch {
            bundle: b2_reused,
            pubs: pubs2,
            digests: digests2,
        };
        let st2 = make_st(&fx.prover, &fx.pp, &fx.matrices, &b2_batch);

        let wit2 = build_flock_lnps_witness_only(&st2, BuildMode::Honest);
        let (p2, gt2) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &wit2).expect("GPU prove B2")
        };
        let (_, v1_ns) = verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
            .expect("B1 GPU proof must verify");
        let (_, v2_ns) = verify_with_shape(&fx.tables, &fx.shape, &st2, &p2)
            .expect("B2 GPU proof must verify");
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &p2).is_err());
        println!(
            "[GPU session-reuse N=64] B1 verify={:.1}ms | B2 pack={:.1}ms prove={:.1}ms verify={:.1}ms",
            v1_ns as f64 / 1e6,
            gt2.pack_ns as f64 / 1e6,
            gt2.prove_ns as f64 / 1e6,
            v2_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_gpu_fault_injection_all_attacks_rejected() {
        let fx = shared_gpu_n64();
        let st1 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        // 1. Cross-batch mismatch
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());

        // 2. Forged 3-wave Poseidon2-GKR byte
        let mut bad_p2 = fx.b1.bundle.proof.clone();
        bad_p2.embedded_transcript[0] ^= 1;
        let tr_p2 = build_flock_lnps_witness_only(
            &FlockLnpsStatement { stage_a_proof: &bad_p2, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_p2.violations > 0);
        let (b_p2, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_p2).expect("lenient GPU prove")
        };
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &b_p2).is_err());

        // 3. Forged mid-statement (CCS / FoldAlgebra / FastBool / SC_V) byte
        let mut bad_stmt = fx.b1.bundle.proof.clone();
        let mid_pos = bad_stmt.statement_proof_bytes / 2;
        bad_stmt.embedded_transcript[mid_pos] ^= 1;
        let tr_stmt = build_flock_lnps_witness_only(
            &FlockLnpsStatement { stage_a_proof: &bad_stmt, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_stmt.violations > 0);
        let (b_stmt, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_stmt).expect("lenient GPU prove")
        };
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &b_stmt).is_err());

        // 4. Forged Stage-A PCS proof byte
        let mut bad_pcs = fx.b1.bundle.proof.clone();
        let pcs_pos = bad_pcs.statement_proof_bytes + 32;
        bad_pcs.embedded_transcript[pcs_pos] ^= 1;
        let tr_pcs = build_flock_lnps_witness_only(
            &FlockLnpsStatement { stage_a_proof: &bad_pcs, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_pcs.violations > 0);
        let (b_pcs, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_pcs).expect("lenient GPU prove")
        };
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &b_pcs).is_err());

        // 5. Tampered public input `pubs[3].fee` -> REJECT
        let mut bad_pubs = fx.b1.pubs.clone();
        bad_pubs[3].fee ^= 1;
        assert!(
            verify_with_shape(
                &fx.tables,
                &fx.shape,
                &FlockLnpsStatement { pubs: &bad_pubs, ..st1 },
                &fx.b1_proof,
            )
            .is_err()
        );
    }
}
