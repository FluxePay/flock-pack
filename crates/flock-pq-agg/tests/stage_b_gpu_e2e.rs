#![cfg(feature = "gpu")]
//! Stage-B GPU end-to-end tests with REAL Stage-A Akita proofs:
//!   - Honest N=64 GPU prove -> CPU `verify_stage_b` (verifier rebuilds circuit + public values)
//!   - Cross-system coupling fault injection on GPU -> `verify_stage_b` deterministically rejects
//!   - v1.1 WBIND tampered-tx attack on GPU -> `verify_stage_b` deterministically rejects

use flock_pq_agg::backend::{
    StageBCompiledShape, StageBProofBundle, StageBVerifyError, verify_stage_b, verify_with_shape,
};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, build_stage_b_trace, build_stage_b_witness_only,
    compute_batch_digest, slot_from_w_words, stage_a_session,
};
use flock_pq_agg::coupling::{SlotInput, derive_fs_challenge};
use flock_pq_agg::gpu::{StageBGpuSession, StageBGpuTiming};
use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
use fluxe_batch_statement::witness::{
    BatchPublicMatrices, BatchWitnessData, ClientSlotWitness, synthesize_valid_client_slot,
};
use fluxe_stage_a_prover::{StageABundle, StageAProver};
use rayon::prelude::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use std::sync::{Mutex, OnceLock};

struct Batch {
    bundle: StageABundle,
    slots: Vec<SlotInput>,
    digest: [u8; 32],
}

/// Shared read-only `N = 64` GPU fixture: builds `PqTables`, `StageAProver(nv=21)`,
/// two real Stage-A batches (`b1`, `b2`), ONE `StageBCompiledShape`, and ONE reusable
/// `StageBGpuSession` (guarded by `Mutex` so parallel test threads share VRAM safely),
/// plus one pre-proved honest `b1` GPU proof.
struct SharedGpuN64Fixture {
    tables: PqTables,
    prover: StageAProver,
    matrices: BatchPublicMatrices,
    b1: Batch,
    b2: Batch,
    shape: StageBCompiledShape,
    session: Mutex<StageBGpuSession>,
    b1_proof: StageBProofBundle,
    b1_gpu_timing: StageBGpuTiming,
}

fn shared_gpu_n64() -> &'static SharedGpuN64Fixture {
    static FIXTURE: OnceLock<SharedGpuN64Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let n = 64;
        let tables = PqTables::new();
        let prover = StageAProver::from_pinned_catalog(21).unwrap();
        let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
        let b1 = prove_stage_a(&prover, &matrices, n, 0xB1);
        let b2 = prove_stage_a(&prover, &matrices, n, 0xB2);
        let st1 = statement(&prover, &matrices, &b1);

        let full1 = build_stage_b_trace(&b1.slots, &st1, BuildMode::Honest);
        assert_eq!(full1.violations, 0);
        let shape = StageBCompiledShape::compile(&tables, full1);
        let mut session = StageBGpuSession::from_shape(&tables, &shape)
            .expect("StageBGpuSession::from_shape");
        let wit1 = build_stage_b_witness_only(&b1.slots, &st1, BuildMode::Honest);
        let (b1_proof, b1_gpu_timing) = session
            .prove_trace(&tables, &wit1)
            .expect("honest N=64 GPU prove must succeed");

        SharedGpuN64Fixture {
            tables,
            prover,
            matrices,
            b1,
            b2,
            shape,
            session: Mutex::new(session),
            b1_proof,
            b1_gpu_timing,
        }
    })
}

fn synth_client_slots(
    matrices: &BatchPublicMatrices,
    n: usize,
    tag: u64,
) -> Vec<ClientSlotWitness> {
    (0..n)
        .into_par_iter()
        .map(|i| {
            let mut pub_in = pq_wire::DUMMY_NOOP_PUB;
            pub_in.fee = tag * 1_000_000 + i as u64 + 1;
            pub_in.nullifier_0[0] = (i & 0xFF) as u8;
            pub_in.nullifier_0[1] = ((i >> 8) & 0xFF) as u8;
            pub_in.nullifier_0[2] = tag as u8;
            synthesize_valid_client_slot(
                matrices,
                tag.wrapping_mul(0x1_0000) + i as u64 + 7,
                pub_in,
                false,
            )
        })
        .collect()
}

fn prove_stage_a(prover: &StageAProver, matrices: &BatchPublicMatrices, n: usize, tag: u64) -> Batch {
    let client = synth_client_slots(matrices, n, tag);
    let witness = BatchWitnessData::pack(&client, DEFAULT_BZ_SQ).unwrap();
    let slots: Vec<SlotInput> = witness.w_words.par_iter().map(slot_from_w_words).collect();
    let digest = compute_batch_digest(&slots);
    let session = stage_a_session(n, &digest);
    let bundle = prover.prove_witness(matrices, &witness, &session).unwrap();
    prover
        .local_verifier()
        .unwrap()
        .verify(matrices, &bundle.public_inputs, &bundle.proof, &session)
        .expect("native Stage-A verifier must accept");
    Batch {
        bundle,
        slots,
        digest,
    }
}

fn statement<'a>(
    prover: &'a StageAProver,
    matrices: &'a BatchPublicMatrices,
    b: &'a Batch,
) -> StageBStatement<'a> {
    StageBStatement {
        matrices,
        verifier_setup: &prover.verifier_setup,
        stage_a_pub: &b.bundle.public_inputs,
        stage_a_proof: &b.bundle.proof,
        batch_digest: b.digest,
    }
}

#[test]
fn test_stage_b_gpu_real_stage_a_prove_and_verify_n64() {
    let n = 64;
    let fx = shared_gpu_n64();
    let st = statement(&fx.prover, &fx.matrices, &fx.b1);
    let gt = &fx.b1_gpu_timing;
    println!(
        "[GPU N={n}] ctx={:.1}ms pack={:.1}ms prove={:.1}ms (commit={:.1}ms zc={:.1}ms lc={:.1}ms wir={:.1}ms open={:.1}ms) peak_vram={:.1} MiB",
        gt.ctx_create_ns as f64 / 1e6,
        gt.pack_ns as f64 / 1e6,
        gt.prove_ns as f64 / 1e6,
        gt.commit_ns as f64 / 1e6,
        gt.zerocheck_ns as f64 / 1e6,
        gt.lincheck_ns as f64 / 1e6,
        gt.wiring_ns as f64 / 1e6,
        gt.merged_open_ns as f64 / 1e6,
        gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
    );

    let (_, vt) = verify_stage_b(&fx.tables, &st, &fx.b1_proof)
        .expect("honest GPU Stage-B proof must verify on CPU verifier");
    println!(
        "[GPU N={n}] verify Ok(()) rebuild={:.1}ms flock={:.1}ms",
        vt.rebuild_ns as f64 / 1e6,
        vt.flock_verify_ns as f64 / 1e6
    );
}

#[test]
fn test_stage_b_gpu_coupling_fault_injection() {
    let fx = shared_gpu_n64();
    let st1 = statement(&fx.prover, &fx.matrices, &fx.b1);
    let st2 = statement(&fx.prover, &fx.matrices, &fx.b2);

    // 1. Honest B1 GPU proof verifies.
    verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
        .expect("honest B1 GPU proof must verify");

    // 2. Valid Stage-A proof of B1 + valid client slots of B2 (Lenient: no panic in trace/GPU prove).
    let trace_mixed = build_stage_b_witness_only(&fx.b2.slots, &st1, BuildMode::Lenient);
    assert!(trace_mixed.violations > 0);
    let (bundle_mixed, _) = {
        let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.prove_trace(&fx.tables, &trace_mixed)
            .expect("mixed GPU prove should emit invalid proof without panicking")
    };
    let r = verify_with_shape(&fx.tables, &fx.shape, &st1, &bundle_mixed);
    assert!(r.is_err(), "GPU mixed B1 Stage-A + B2 slots passed verification!");
    println!("[GPU mixed] rejected: {:?}", r.err().unwrap());

    // 3. B1 GPU proof checked against B2 statement must reject.
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());

    // 4. Tampered Stage-A hat_w_1 must reject.
    let mut pub_t = fx.b1.bundle.public_inputs.clone();
    pub_t.hat_w_1.c0 += pq_ring::Fp64::from_u64(1);
    let st_t = StageBStatement {
        stage_a_pub: &pub_t,
        ..statement(&fx.prover, &fx.matrices, &fx.b1)
    };
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st_t, &fx.b1_proof).is_err());
}

#[test]
fn test_stage_b_gpu_wbind_attack_rejected() {
    let fx = shared_gpu_n64();
    let st1 = statement(&fx.prover, &fx.matrices, &fx.b1);

    let mut forged = fx.b1.slots.clone();
    forged[5].pub_inputs.fee ^= 0xDEAD;
    forged[5].pub_inputs.nullifier_1[3] ^= 0x5A;
    let (_, c_new) = derive_fs_challenge(&forged[5].pub_inputs, &forged[5].h_lat);
    forged[5].c_trits = c_new;
    let d_forged = compute_batch_digest(&forged);
    assert_ne!(d_forged, fx.b1.digest);

    // (a) Forged witness with honest public D: GPU prove emits proof, verifier MUST reject.
    let tr_a = build_stage_b_witness_only(&forged, &st1, BuildMode::Lenient);
    assert!(tr_a.violations > 0);
    let (bundle_a, _) = {
        let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.prove_trace(&fx.tables, &tr_a)
            .expect("forged GPU prove should emit invalid proof")
    };
    let r_a = verify_with_shape(&fx.tables, &fx.shape, &st1, &bundle_a);
    assert!(r_a.is_err(), "GPU WBIND forged witness with honest D accepted!");
    println!("[GPU wbind a] rejected: {:?}", r_a.err().unwrap());

    // (b) Forged witness claiming D' = D(W'): verifier MUST reject.
    let st_b = StageBStatement {
        batch_digest: d_forged,
        ..statement(&fx.prover, &fx.matrices, &fx.b1)
    };
    match verify_with_shape(&fx.tables, &fx.shape, &st_b, &bundle_a) {
        Err(StageBVerifyError::MalformedStatement(m)) => {
            println!("[GPU wbind b] rejected (statement): {m}")
        }
        Err(StageBVerifyError::Flock(e)) => println!("[GPU wbind b] rejected (flock): {e:?}"),
        Ok(_) => panic!("GPU WBIND forged witness with D' accepted!"),
    }
}

/// Multi-batch GPU reuse of ONE `StageBCompiledShape` + ONE `StageBGpuSession` (with `Blake3Gpu`)
/// across two distinct real Stage-A batches (`B1 != B2`) using `build_stage_b_witness_only` and
/// `verify_with_shape` (`0 ms` rebuild).
#[test]
fn test_stage_b_gpu_batch_invariant_session_reuse_n64() {
    let fx = shared_gpu_n64();
    let st1 = statement(&fx.prover, &fx.matrices, &fx.b1);
    let st2 = statement(&fx.prover, &fx.matrices, &fx.b2);

    // Prove B2 on the SAME GPU session that proved B1!
    let wit2 = build_stage_b_witness_only(&fx.b2.slots, &st2, BuildMode::Honest);
    let (p2, gt2) = {
        let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
        sess.prove_trace(&fx.tables, &wit2).expect("GPU prove B2")
    };

    let (_, v1_ns) =
        verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("B1 GPU proof must verify");
    let (_, v2_ns) =
        verify_with_shape(&fx.tables, &fx.shape, &st2, &p2).expect("B2 GPU proof must verify");
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &p2).is_err());
    println!(
        "[GPU session-reuse N=64] B1: pack={:.1}ms prove={:.1}ms verify={:.1}ms | B2: pack={:.1}ms prove={:.1}ms verify={:.1}ms",
        fx.b1_gpu_timing.pack_ns as f64 / 1e6,
        fx.b1_gpu_timing.prove_ns as f64 / 1e6,
        v1_ns as f64 / 1e6,
        gt2.pack_ns as f64 / 1e6,
        gt2.prove_ns as f64 / 1e6,
        v2_ns as f64 / 1e6,
    );
}

// ============================================================================
// Wave-2 Stage-B GPU E2E Tests (Zero Silent Fallbacks — All New Tables Compact GPU)
// ============================================================================

mod v2_gpu_e2e {
    use flock_pq_agg::backend::{
        StageBCompiledShape, StageBProofBundle, verify_stage_b_v2, verify_with_shape_v2,
    };
    use flock_pq_agg::circuit::{
        BuildMode, PqTables, StageBStatementV2, build_stage_b_v2_trace,
        build_stage_b_v2_witness_only,
    };
    use flock_pq_agg::gpu::{StageBGpuSession, StageBGpuTiming};
    use fluxe_batch_statement::v2_layout::{V2PublicMatrices, batch_nv_gv};
    use fluxe_batch_statement::v2_statement::{V2BatchWitness, V2ClientSlotWitness};
    use fluxe_stage_a_prover::v2::{StageABundleV2, StageAProverV2};
    use pq_lnps_zk::v2::{
        ClientPublicParamsV2, prove_client_proof_v2, verify_client_proof_v2_extract,
    };
    use pq_ring::Fp64;
    use pq_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
    use pq_wire::{DUMMY_NOOP_PUB, PublicInputs};
    use std::sync::{Mutex, OnceLock};

    struct BatchV2 {
        bundle: StageABundleV2,
        pubs: Vec<PublicInputs>,
        digests: Vec<SpendPublicDigests>,
    }

    struct SharedGpuV2N64Fixture {
        tables: PqTables,
        prover: StageAProverV2,
        pp: ClientPublicParamsV2,
        matrices: V2PublicMatrices,
        b1: BatchV2,
        b2: BatchV2,
        shape: StageBCompiledShape,
        session: Mutex<StageBGpuSession>,
        b1_proof: StageBProofBundle,
        b1_gpu_timing: StageBGpuTiming,
    }

    fn sample_real_spend(pp: &ClientPublicParamsV2) -> (PublicInputs, SpendWitness) {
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

    fn prove_stage_a_v2(
        prover: &StageAProverV2,
        pp: &ClientPublicParamsV2,
        matrices: &V2PublicMatrices,
        slots: Vec<V2ClientSlotWitness>,
    ) -> BatchV2 {
        let pubs: Vec<PublicInputs> = slots.iter().map(|s| s.pub_inputs).collect();
        let witness = V2BatchWitness::pack(pp, slots).expect("pack V2BatchWitness");
        let digests = witness.digests();
        let bundle = prover
            .prove_witness_v2(pp, matrices, &witness)
            .expect("Stage-A v2 prove");
        prover
            .local_verifier()
            .unwrap()
            .verify(pp, matrices, &pubs, &digests, &bundle.public_inputs, &bundle.proof)
            .expect("native Stage-A v2 verifier must accept");
        BatchV2 {
            bundle,
            pubs,
            digests,
        }
    }

    fn st_v2<'a>(
        prover: &'a StageAProverV2,
        pp: &'a ClientPublicParamsV2,
        matrices: &'a V2PublicMatrices,
        b: &'a BatchV2,
    ) -> StageBStatementV2<'a> {
        StageBStatementV2 {
            pp,
            matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &b.bundle.public_inputs,
            stage_a_proof: &b.bundle.proof,
            pubs: &b.pubs,
            digests: &b.digests,
        }
    }

    fn shared_gpu_v2_n64() -> &'static SharedGpuV2N64Fixture {
        static FIXTURE: OnceLock<SharedGpuV2N64Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let n = 64usize;
            let (nv_g, _) = batch_nv_gv(n).unwrap();
            let tables = PqTables::new();
            let prover = StageAProverV2::from_pinned_catalog(nv_g)
                .expect("StageAProverV2::from_pinned_catalog");
            let pp = ClientPublicParamsV2::from_seed([0x42u8; 32]);
            let matrices = V2PublicMatrices::from_client_pp(&pp);

            let (spend_pub, spend_wit) = sample_real_spend(&pp);
            let spend_proof = prove_client_proof_v2(&pp, &spend_pub, &spend_wit, &[0x55u8; 32])
                .expect("prove real spend ClientPqProofV2");
            let spend_ext = verify_client_proof_v2_extract(&pp, &spend_pub, &spend_proof)
                .expect("verify real spend extract");
            let real_spend_slot = V2ClientSlotWitness::from_verified_extract_v2(
                &pp,
                &matrices,
                spend_pub,
                &spend_ext,
                false,
            )
            .expect("V2ClientSlotWitness real spend");

            let dummy_wit = SpendWitness::dummy_noop();
            let dummy_proof =
                prove_client_proof_v2(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                    .expect("prove real dummy ClientPqProofV2");
            let dummy_ext = verify_client_proof_v2_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
                .expect("verify real dummy extract");
            let real_dummy_slot = V2ClientSlotWitness::from_verified_extract_v2(
                &pp,
                &matrices,
                DUMMY_NOOP_PUB,
                &dummy_ext,
                true,
            )
            .expect("V2ClientSlotWitness real dummy");

            let slots1: Vec<V2ClientSlotWitness> = (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        real_spend_slot.clone()
                    } else {
                        real_dummy_slot.clone()
                    }
                })
                .collect();
            let slots2: Vec<V2ClientSlotWitness> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        real_spend_slot.clone()
                    } else {
                        real_dummy_slot.clone()
                    }
                })
                .collect();

            let b1 = prove_stage_a_v2(&prover, &pp, &matrices, slots1);
            let b2 = prove_stage_a_v2(&prover, &pp, &matrices, slots2);
            let st1 = st_v2(&prover, &pp, &matrices, &b1);

            let full1 = build_stage_b_v2_trace(&st1, BuildMode::Honest);
            assert_eq!(full1.violations, 0);
            let shape = StageBCompiledShape::compile(&tables, full1);
            // Fails hard if ANY live non-Blake3 table (incl. F128TowerMul, F128LiftEval,
            // LiftCoeffCheck32, FastBoolTernary64) is not ProgramTape::Compact!
            let mut session = StageBGpuSession::from_shape(&tables, &shape)
                .expect("StageBGpuSession::from_shape (zero silent fallback)");
            let wit1 = build_stage_b_v2_witness_only(&st1, BuildMode::Honest);
            let (b1_proof, b1_gpu_timing) = session
                .prove_trace(&tables, &wit1)
                .expect("honest Wave-2 N=64 GPU prove must succeed");

            SharedGpuV2N64Fixture {
                tables,
                prover,
                pp,
                matrices,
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
    fn test_stage_b_v2_gpu_real_stage_a_prove_and_verify_n64() {
        let fx = shared_gpu_v2_n64();
        let st = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let gt = &fx.b1_gpu_timing;
        println!(
            "[GPU V2 N=64] dense_words={} ({:.2}M) dense_m={} pack={:.1}ms prove={:.1}ms peak_vram={:.1} MiB",
            fx.shape.geometry.dense_words,
            fx.shape.geometry.dense_words as f64 / 1e6,
            fx.shape.geometry.dense_m,
            gt.pack_ns as f64 / 1e6,
            gt.prove_ns as f64 / 1e6,
            gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
        );
        let (_, vt) = verify_stage_b_v2(&fx.tables, &st, &fx.b1_proof)
            .expect("honest Wave-2 GPU Stage-B proof must verify");
        println!(
            "[GPU V2 N=64] verify Ok rebuild={:.1}ms flock={:.1}ms",
            vt.rebuild_ns as f64 / 1e6,
            vt.flock_verify_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_v2_gpu_batch_invariant_session_reuse_n64() {
        let fx = shared_gpu_v2_n64();
        let st1 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        let wit2 = build_stage_b_v2_witness_only(&st2, BuildMode::Honest);
        let (p2, gt2) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &wit2).expect("GPU V2 prove B2")
        };
        let (_, v1_ns) = verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
            .expect("B1 GPU proof must verify");
        let (_, v2_ns) = verify_with_shape_v2(&fx.tables, &fx.shape, &st2, &p2)
            .expect("B2 GPU proof must verify");
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &p2).is_err());
        println!(
            "[GPU V2 session-reuse N=64] B1 verify={:.1}ms | B2 pack={:.1}ms prove={:.1}ms verify={:.1}ms",
            v1_ns as f64 / 1e6,
            gt2.pack_ns as f64 / 1e6,
            gt2.prove_ns as f64 / 1e6,
            v2_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_v2_gpu_fault_injection_all_attacks_rejected() {
        let fx = shared_gpu_v2_n64();
        let st1 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        // 1. Cross-batch mismatch
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());

        // 2. Forged lift coeff c'_0
        let mut bad_lift = fx.b1.bundle.proof.clone();
        bad_lift.embedded_transcript[0] ^= 1;
        let tr_lift = build_stage_b_v2_witness_only(
            &StageBStatementV2 { stage_a_proof: &bad_lift, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_lift.violations > 0);
        let (b_lift, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_lift).expect("lenient GPU prove")
        };
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &b_lift).is_err());

        // 3. Forged Keccak-GKR round
        let mut bad_gkr = fx.b1.bundle.proof.clone();
        bad_gkr.statement_proof.gkr_messages[10] += fluxe_keccak_gkr::F::ONE;
        let tr_gkr = build_stage_b_v2_witness_only(
            &StageBStatementV2 { stage_a_proof: &bad_gkr, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_gkr.violations > 0);
        let (b_gkr, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_gkr).expect("lenient GPU prove")
        };
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &b_gkr).is_err());

        // 4. Forged Stage-A PCS proof byte
        let mut bad_pcs = fx.b1.bundle.proof.clone();
        let pcs_pos = bad_pcs.statement_proof_bytes + 32;
        bad_pcs.embedded_transcript[pcs_pos] ^= 1;
        let tr_pcs = build_stage_b_v2_witness_only(
            &StageBStatementV2 { stage_a_proof: &bad_pcs, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_pcs.violations > 0);
        let (b_pcs, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_pcs).expect("lenient GPU prove")
        };
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &b_pcs).is_err());
    }
}

// ============================================================================
// Wave-3 (`V3`) Full-GPU Stage-A + Stage-B E2E Tests (Zero Silent Fallbacks)
// ============================================================================

#[cfg(not(feature = "cuda-e2e"))]
mod v3_gpu_e2e {
    #[test]
    fn test_stage_b_v3_gpu_real_stage_a_prove_and_verify_n64() {
        panic!("v3_gpu_e2e requires `--features cuda-e2e` (silent CPU fallback is disabled)");
    }

    #[test]
    fn test_stage_b_v3_gpu_batch_invariant_session_reuse_n64() {
        panic!("v3_gpu_e2e requires `--features cuda-e2e` (silent CPU fallback is disabled)");
    }

    #[test]
    fn test_stage_b_v3_gpu_fault_injection_all_attacks_rejected() {
        panic!("v3_gpu_e2e requires `--features cuda-e2e` (silent CPU fallback is disabled)");
    }
}

#[cfg(feature = "cuda-e2e")]
mod v3_gpu_e2e {
    use flock_pq_agg::backend::{
        StageBCompiledShape, StageBProofBundle, verify_stage_b_v3, verify_with_shape_v3,
    };
    use flock_pq_agg::circuit::{
        BuildMode, PqTables, StageBStatementV3, build_stage_b_v3_witness_only,
    };
    use flock_pq_agg::gpu::{StageBGpuSession, StageBGpuTiming};
    use fluxe_batch_statement::v2_layout::{V3PublicMatrices, batch_nv_gv_v3};
    use fluxe_stage_a_prover::v2::{
        CudaStageAContextV2, PinnedV3Workspace, StageABundleV3, StageAProverV2, StageAVerifierV3,
    };
    use pq_lnps_zk::v3::{ClientPublicParamsV3, prove_client_proof_v3};
    use pq_ring::Fp64;
    use pq_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
    use pq_wire::{DUMMY_NOOP_PUB, PublicInputs, v3::ClientPqProofV3};
    use std::sync::{Mutex, OnceLock};

    struct BatchV3 {
        bundle: StageABundleV3,
        pubs: Vec<PublicInputs>,
        digests: Vec<SpendPublicDigests>,
    }

    struct SharedGpuV3N64Fixture {
        tables: PqTables,
        prover: StageAProverV2,
        stage_a_ctx: CudaStageAContextV2,
        pp: ClientPublicParamsV3,
        matrices: V3PublicMatrices,
        dummy_proof: ClientPqProofV3,
        raw1: Vec<(PublicInputs, ClientPqProofV3)>,
        raw2: Vec<(PublicInputs, ClientPqProofV3)>,
        b1: BatchV3,
        b2: BatchV3,
        shape: StageBCompiledShape,
        session: Mutex<StageBGpuSession>,
        b1_proof: StageBProofBundle,
        b1_gpu_timing: StageBGpuTiming,
    }

    fn sample_real_spend_v3(pp: &ClientPublicParamsV3) -> (PublicInputs, SpendWitness) {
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

    fn st_v3<'a>(
        prover: &'a StageAProverV2,
        pp: &'a ClientPublicParamsV3,
        matrices: &'a V3PublicMatrices,
        b: &'a BatchV3,
    ) -> StageBStatementV3<'a> {
        StageBStatementV3 {
            pp,
            matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &b.bundle.public_inputs,
            stage_a_proof: &b.bundle.proof,
            pubs: &b.pubs,
            digests: &b.digests,
        }
    }

    fn shared_gpu_v3_n64() -> &'static SharedGpuV3N64Fixture {
        static FIXTURE: OnceLock<SharedGpuV3N64Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let n = 64usize;
            let (nv_g, nv_v) = batch_nv_gv_v3(n).unwrap();
            let tables = PqTables::new();
            let prover = StageAProverV2::from_pinned_catalog(nv_g)
                .expect("StageAProverV2::from_pinned_catalog(V3)");
            let stage_a_ctx = prover
                .create_cuda_context_v2(&[(nv_g, nv_v)])
                .expect("create_cuda_context_v2 (zero silent fallback)");
            let pp = ClientPublicParamsV3::from_seed([0x42u8; 32]);
            let matrices = V3PublicMatrices::from_client_pp(&pp);

            let (spend_pub, spend_wit) = sample_real_spend_v3(&pp);
            let spend_proof = prove_client_proof_v3(&pp, &spend_pub, &spend_wit, &[0x55u8; 32])
                .expect("prove real spend ClientPqProofV3");
            let dummy_wit = SpendWitness::dummy_noop();
            let dummy_proof =
                prove_client_proof_v3(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                    .expect("prove real dummy ClientPqProofV3");

            let raw1: Vec<(PublicInputs, ClientPqProofV3)> = (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        (spend_pub, spend_proof.clone())
                    } else {
                        (DUMMY_NOOP_PUB, dummy_proof.clone())
                    }
                })
                .collect();
            let raw2: Vec<(PublicInputs, ClientPqProofV3)> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        (spend_pub, spend_proof.clone())
                    } else {
                        (DUMMY_NOOP_PUB, dummy_proof.clone())
                    }
                })
                .collect();

            let verifier_a = StageAVerifierV3::from_pinned_catalog(prover.verifier_setup.clone())
                .expect("StageAVerifierV3");
            let (bundle1, status1, pubs1, digests1) = prover
                .prove_clients_v3_cuda(&stage_a_ctx, &pp, &matrices, &raw1, &dummy_proof)
                .expect("prove_clients_v3_cuda B1");
            assert_eq!(status1.replaced_count(), 0);
            verifier_a
                .verify(&pp, &matrices, &pubs1, &digests1, &bundle1.public_inputs, &bundle1.proof)
                .expect("StageAVerifierV3 must verify CUDA B1");
            let b1 = BatchV3 {
                bundle: bundle1,
                pubs: pubs1,
                digests: digests1,
            };

            let (bundle2, status2, pubs2, digests2) = prover
                .prove_clients_v3_cuda(&stage_a_ctx, &pp, &matrices, &raw2, &dummy_proof)
                .expect("prove_clients_v3_cuda B2");
            assert_eq!(status2.replaced_count(), 0);
            verifier_a
                .verify(&pp, &matrices, &pubs2, &digests2, &bundle2.public_inputs, &bundle2.proof)
                .expect("StageAVerifierV3 must verify CUDA B2");
            let b2 = BatchV3 {
                bundle: bundle2,
                pubs: pubs2,
                digests: digests2,
            };

            let shape = StageBCompiledShape::compile_v3_from_catalog(
                &tables,
                &pp,
                &matrices,
                &prover.verifier_setup,
                n,
            );
            // Fails hard if ANY live non-Blake3 table is not ProgramTape::Compact!
            let mut session = StageBGpuSession::from_shape(&tables, &shape)
                .expect("StageBGpuSession::from_shape (zero silent fallback)");
            let st1 = st_v3(&prover, &pp, &matrices, &b1);
            let wit1 = build_stage_b_v3_witness_only(&st1, BuildMode::Honest);
            assert_eq!(wit1.violations, 0);
            let (b1_proof, b1_gpu_timing) = session
                .prove_trace(&tables, &wit1)
                .expect("honest Wave-3 N=64 GPU prove must succeed");

            SharedGpuV3N64Fixture {
                tables,
                prover,
                stage_a_ctx,
                pp,
                matrices,
                dummy_proof,
                raw1,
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
    fn test_stage_b_v3_gpu_real_stage_a_prove_and_verify_n64() {
        let fx = shared_gpu_v3_n64();
        let st = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let gt = &fx.b1_gpu_timing;
        println!(
            "[GPU V3 N=64] dense_words={} ({:.2}M) dense_m={} pack={:.1}ms prove={:.1}ms peak_vram={:.1} MiB",
            fx.shape.geometry.dense_words,
            fx.shape.geometry.dense_words as f64 / 1e6,
            fx.shape.geometry.dense_m,
            gt.pack_ns as f64 / 1e6,
            gt.prove_ns as f64 / 1e6,
            gt.peak_vram_bytes as f64 / (1024.0 * 1024.0),
        );
        let (_, vt) = verify_stage_b_v3(&fx.tables, &st, &fx.b1_proof)
            .expect("honest Wave-3 GPU Stage-B proof must verify");
        verify_with_shape_v3(&fx.tables, &fx.shape, &st, &fx.b1_proof)
            .expect("honest Wave-3 GPU Stage-B verify_with_shape_v3 must verify");
        println!(
            "[GPU V3 N=64] verify Ok rebuild={:.1}ms flock={:.1}ms",
            vt.rebuild_ns as f64 / 1e6,
            vt.flock_verify_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_v3_gpu_batch_invariant_session_reuse_n64() {
        let fx = shared_gpu_v3_n64();
        let st1 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);

        // Re-prove B2 using `PinnedV3Workspace` + `prove_v3_with_reused_buffers_cuda` + `StageBGpuSession`.
        let mut ws = PinnedV3Workspace::alloc(fx.raw2.len()).expect("PinnedV3Workspace::alloc");
        let (b2_reused, status2, pubs2, digests2) = fx
            .prover
            .prove_v3_with_reused_buffers_cuda(
                &fx.stage_a_ctx,
                &fx.pp,
                &fx.matrices,
                &fx.raw2,
                &fx.dummy_proof,
                &mut ws,
            )
            .expect("prove_v3_with_reused_buffers_cuda B2");
        assert_eq!(status2.replaced_count(), 0);
        assert_eq!(b2_reused.public_inputs, fx.b2.bundle.public_inputs);
        assert_eq!(b2_reused.proof, fx.b2.bundle.proof);

        let b2_batch = BatchV3 {
            bundle: b2_reused,
            pubs: pubs2,
            digests: digests2,
        };
        let st2 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &b2_batch);

        let wit2 = build_stage_b_v3_witness_only(&st2, BuildMode::Honest);
        let (p2, gt2) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &wit2).expect("GPU V3 prove B2")
        };
        let (_, v1_ns) = verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
            .expect("B1 GPU V3 proof must verify");
        let (_, v2_ns) = verify_with_shape_v3(&fx.tables, &fx.shape, &st2, &p2)
            .expect("B2 GPU V3 proof must verify");
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &p2).is_err());
        println!(
            "[GPU V3 session-reuse N=64] B1 verify={:.1}ms | B2 pack={:.1}ms prove={:.1}ms verify={:.1}ms",
            v1_ns as f64 / 1e6,
            gt2.pack_ns as f64 / 1e6,
            gt2.prove_ns as f64 / 1e6,
            v2_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_v3_gpu_fault_injection_all_attacks_rejected() {
        let fx = shared_gpu_v3_n64();
        let st1 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        // 1. Cross-batch mismatch
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());

        // 2. Forged lift coeff c'_0
        let mut bad_lift = fx.b1.bundle.proof.clone();
        bad_lift.embedded_transcript[0] ^= 1;
        let tr_lift = build_stage_b_v3_witness_only(
            &StageBStatementV3 { stage_a_proof: &bad_lift, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_lift.violations > 0);
        let (b_lift, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_lift).expect("lenient GPU V3 prove")
        };
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &b_lift).is_err());

        // 3. Forged Keccak-GKR round
        let mut bad_gkr = fx.b1.bundle.proof.clone();
        bad_gkr.statement_proof.gkr_messages[10] += fluxe_keccak_gkr::F::ONE;
        let tr_gkr = build_stage_b_v3_witness_only(
            &StageBStatementV3 { stage_a_proof: &bad_gkr, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_gkr.violations > 0);
        let (b_gkr, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_gkr).expect("lenient GPU V3 prove")
        };
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &b_gkr).is_err());

        // 4. Forged Stage-A PCS proof byte
        let mut bad_pcs = fx.b1.bundle.proof.clone();
        let pcs_pos = bad_pcs.statement_proof_bytes + 32;
        bad_pcs.embedded_transcript[pcs_pos] ^= 1;
        let tr_pcs = build_stage_b_v3_witness_only(
            &StageBStatementV3 { stage_a_proof: &bad_pcs, ..st1 },
            BuildMode::Lenient,
        );
        assert!(tr_pcs.violations > 0);
        let (b_pcs, _) = {
            let mut sess = fx.session.lock().unwrap_or_else(|e| e.into_inner());
            sess.prove_trace(&fx.tables, &tr_pcs).expect("lenient GPU V3 prove")
        };
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &b_pcs).is_err());

        // 5. Tampered public input `pubs[3].fee` -> REJECT
        let mut bad_pubs = fx.b1.pubs.clone();
        bad_pubs[3].fee ^= 1;
        assert!(
            verify_with_shape_v3(
                &fx.tables,
                &fx.shape,
                &StageBStatementV3 { pubs: &bad_pubs, ..st1 },
                &fx.b1_proof,
            )
            .is_err()
        );
    }
}
