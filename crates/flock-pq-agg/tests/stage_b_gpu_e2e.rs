#![cfg(feature = "gpu")]
//! Stage-B GPU end-to-end tests with REAL Stage-A Akita proofs:
//!   - Honest N=64 GPU prove -> CPU `verify_stage_b` (verifier rebuilds circuit + public values)
//!   - Cross-system coupling fault injection on GPU -> `verify_stage_b` deterministically rejects
//!   - v1.1 WBIND tampered-tx attack on GPU -> `verify_stage_b` deterministically rejects

use flock_pq_agg::backend::{
    PreparedStageB, StageBCompiledShape, StageBVerifyError, verify_stage_b, verify_with_shape,
};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, build_stage_b_trace, build_stage_b_witness_only,
    compute_batch_digest, slot_from_w_words, stage_a_session,
};
use flock_pq_agg::coupling::{SlotInput, derive_fs_challenge};
use flock_pq_agg::gpu::{StageBGpuSession, prove_gpu};
use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
use fluxe_batch_statement::witness::{
    BatchPublicMatrices, BatchWitnessData, ClientSlotWitness, synthesize_valid_client_slot,
};
use fluxe_stage_a_prover::{StageABundle, StageAProver};
use rayon::prelude::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};

struct Batch {
    bundle: StageABundle,
    slots: Vec<SlotInput>,
    digest: [u8; 32],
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
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let b1 = prove_stage_a(&prover, &matrices, n, 1);
    let st = statement(&prover, &matrices, &b1);

    let trace = build_stage_b_trace(&b1.slots, &st, BuildMode::Honest);
    assert_eq!(trace.violations, 0);
    let prepared = PreparedStageB::compile(&tables, trace);
    let (bundle, gt) = prove_gpu(&tables, &prepared).expect("honest N=64 prove_gpu must succeed");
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
    drop(prepared);

    let (_, vt) = verify_stage_b(&tables, &st, &bundle)
        .expect("honest GPU Stage-B proof must verify on CPU verifier");
    println!(
        "[GPU N={n}] verify Ok(()) rebuild={:.1}ms flock={:.1}ms",
        vt.rebuild_ns as f64 / 1e6,
        vt.flock_verify_ns as f64 / 1e6
    );
}

#[test]
fn test_stage_b_gpu_coupling_fault_injection() {
    let n = 64;
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let b1 = prove_stage_a(&prover, &matrices, n, 0xB1);
    let b2 = prove_stage_a(&prover, &matrices, n, 0xB2);
    let st1 = statement(&prover, &matrices, &b1);
    let st2 = statement(&prover, &matrices, &b2);

    // 1. Honest B1 GPU proof verifies.
    let (bundle_b1, _) = {
        let prep_b1 = PreparedStageB::compile(
            &tables,
            build_stage_b_trace(&b1.slots, &st1, BuildMode::Honest),
        );
        prove_gpu(&tables, &prep_b1).expect("honest B1 prove_gpu")
    };
    verify_stage_b(&tables, &st1, &bundle_b1).expect("honest B1 GPU proof must verify");

    // 2. Valid Stage-A proof of B1 + valid client slots of B2 (Lenient: no panic in trace/GPU prove).
    let trace_mixed = build_stage_b_trace(&b2.slots, &st1, BuildMode::Lenient);
    assert!(trace_mixed.violations > 0);
    let (bundle_mixed, _) = {
        let prep_mixed = PreparedStageB::compile(&tables, trace_mixed);
        prove_gpu(&tables, &prep_mixed).expect("mixed GPU prove should emit invalid proof without panicking")
    };
    let r = verify_stage_b(&tables, &st1, &bundle_mixed);
    assert!(r.is_err(), "GPU mixed B1 Stage-A + B2 slots passed verification!");
    println!("[GPU mixed] rejected: {:?}", r.err().unwrap());

    // 3. B1 GPU proof checked against B2 statement must reject.
    assert!(verify_stage_b(&tables, &st2, &bundle_b1).is_err());

    // 4. Tampered Stage-A hat_w_1 must reject.
    let mut pub_t = b1.bundle.public_inputs.clone();
    pub_t.hat_w_1.c0 += pq_ring::Fp64::from_u64(1);
    let st_t = StageBStatement {
        stage_a_pub: &pub_t,
        ..statement(&prover, &matrices, &b1)
    };
    assert!(verify_stage_b(&tables, &st_t, &bundle_b1).is_err());
}

#[test]
fn test_stage_b_gpu_wbind_attack_rejected() {
    let n = 64;
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let b1 = prove_stage_a(&prover, &matrices, n, 0xA7);
    let st1 = statement(&prover, &matrices, &b1);

    let mut forged = b1.slots.clone();
    forged[5].pub_inputs.fee ^= 0xDEAD;
    forged[5].pub_inputs.nullifier_1[3] ^= 0x5A;
    let (_, c_new) = derive_fs_challenge(&forged[5].pub_inputs, &forged[5].h_lat);
    forged[5].c_trits = c_new;
    let d_forged = compute_batch_digest(&forged);
    assert_ne!(d_forged, b1.digest);

    // (a) Forged witness with honest public D: GPU prove emits proof, verifier MUST reject.
    let tr_a = build_stage_b_trace(&forged, &st1, BuildMode::Lenient);
    assert!(tr_a.violations > 0);
    let (bundle_a, _) = {
        let prep_a = PreparedStageB::compile(&tables, tr_a);
        prove_gpu(&tables, &prep_a).expect("forged GPU prove should emit invalid proof")
    };
    let r_a = verify_stage_b(&tables, &st1, &bundle_a);
    assert!(r_a.is_err(), "GPU WBIND forged witness with honest D accepted!");
    println!("[GPU wbind a] rejected: {:?}", r_a.err().unwrap());

    // (b) Forged witness claiming D' = D(W'): verifier MUST reject.
    let st_b = StageBStatement {
        batch_digest: d_forged,
        ..statement(&prover, &matrices, &b1)
    };
    match verify_stage_b(&tables, &st_b, &bundle_a) {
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
    let n = 64;
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let b1 = prove_stage_a(&prover, &matrices, n, 0x301);
    let b2 = prove_stage_a(&prover, &matrices, n, 0x302);
    let st1 = statement(&prover, &matrices, &b1);
    let st2 = statement(&prover, &matrices, &b2);

    // Compile shape & create GPU session ONCE on B1
    let full1 = build_stage_b_trace(&b1.slots, &st1, BuildMode::Honest);
    let shape = StageBCompiledShape::compile(&tables, full1);
    let mut sess = StageBGpuSession::from_shape(&tables, &shape)
        .expect("StageBGpuSession::from_shape");

    // Prove B1 and B2 with witness-only traces on the SAME GPU session!
    let wit1 = build_stage_b_witness_only(&b1.slots, &st1, BuildMode::Honest);
    let wit2 = build_stage_b_witness_only(&b2.slots, &st2, BuildMode::Honest);
    let (p1, gt1) = sess.prove_trace(&tables, &wit1).expect("GPU prove B1");
    let (p2, gt2) = sess.prove_trace(&tables, &wit2).expect("GPU prove B2");

    let (_, v1_ns) = verify_with_shape(&tables, &shape, &st1, &p1).expect("B1 GPU proof must verify");
    let (_, v2_ns) = verify_with_shape(&tables, &shape, &st2, &p2).expect("B2 GPU proof must verify");
    assert!(verify_with_shape(&tables, &shape, &st2, &p1).is_err());
    assert!(verify_with_shape(&tables, &shape, &st1, &p2).is_err());
    println!(
        "[GPU session-reuse N=64] B1: pack={:.1}ms prove={:.1}ms verify={:.1}ms | B2: pack={:.1}ms prove={:.1}ms verify={:.1}ms",
        gt1.pack_ns as f64 / 1e6,
        gt1.prove_ns as f64 / 1e6,
        v1_ns as f64 / 1e6,
        gt2.pack_ns as f64 / 1e6,
        gt2.prove_ns as f64 / 1e6,
        v2_ns as f64 / 1e6,
    );
}
