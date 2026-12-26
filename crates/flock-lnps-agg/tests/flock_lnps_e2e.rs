//! End-to-end Stage-B CPU integration tests for the canonical Fluxe PQ aggregation pipeline.


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_lnps_agg::backend::{
    FlockLnpsCompiledShape, FlockLnpsProofBundle, FlockLnpsTiming, prove_cpu_with_shape,
    rebuild_verifier_circuit, verify_flock_lnps, verify_with_shape,
};
use flock_lnps_agg::circuit::{
    BuildMode, CellRef, PqTables, FlockLnpsStatement, build_flock_lnps_trace,
    build_flock_lnps_witness_only,
};
use lnps_batch_statement::layout::{PublicMatrices, batch_nv_gv};
use lnps_batch_statement::statement::{ClientSlotWitness, PackedBatchWitness};
use lnps_akita_agg::{AkitaAggBundle, AkitaAggProver, AkitaAggVerifier};
use lnps_zk::{ClientPublicParams, prove_client_proof, verify_client_proof_extract};
use lnps_ring::Fp64;
use lnps_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
use lnps_wire::{DUMMY_NOOP_PUB, PublicInputs};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

fn hash_wire_classes(classes: &[Vec<CellRef>]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&(classes.len() as u64).to_le_bytes());
    for cls in classes {
        h.update(&(cls.len() as u64).to_le_bytes());
        for c in cls {
            match *c {
                CellRef::Public { idx } => {
                    h.update(&[0u8]);
                    h.update(&idx.to_le_bytes());
                }
                CellRef::Gate { kind, row, io_idx } => {
                    h.update(&[1u8, kind as u8]);
                    h.update(&row.to_le_bytes());
                    h.update(&io_idx.to_le_bytes());
                }
            }
        }
    }
    *h.finalize().as_bytes()
}

struct Batch {
    bundle: AkitaAggBundle,
    pubs: Vec<PublicInputs>,
    digests: Vec<SpendPublicDigests>,
}

struct SharedN64Fixture {
    tables: PqTables,
    prover: AkitaAggProver,
    pp: ClientPublicParams,
    matrices: PublicMatrices,
    real_spend_slot: ClientSlotWitness,
    real_dummy_slot: ClientSlotWitness,
    b1: Batch,
    b2: Batch,
    b1_wire_classes_len: usize,
    b1_wire_classes_digest: [u8; 32],
    shape: FlockLnpsCompiledShape,
    b1_proof: FlockLnpsProofBundle,
    b1_prove_timing: FlockLnpsTiming,
    b1_build_ms: f64,
    prove_lock: Mutex<()>,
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

fn prove_stage_a(
    prover: &AkitaAggProver,
    pp: &ClientPublicParams,
    matrices: &PublicMatrices,
    slots: Vec<ClientSlotWitness>,
) -> Batch {
    let witness = PackedBatchWitness::pack(pp, slots).expect("pack PackedBatchWitness");
    let pubs = witness.meta.pubs.clone();
    let digests = witness.digests().to_vec();
    let bundle = prover
        .prove_witness(pp, matrices, &witness)
        .expect("Stage-A prove");
    let verifier = AkitaAggVerifier::from_pinned_catalog(prover.verifier_setup.clone())
        .expect("AkitaAggVerifier");
    verifier
        .verify(pp, matrices, &pubs, &digests, &bundle.public_inputs, &bundle.proof)
        .expect("native Stage-A verifier must accept");
    Batch {
        bundle,
        pubs,
        digests,
    }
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

fn shared_n64() -> &'static SharedN64Fixture {
    static FIXTURE: OnceLock<SharedN64Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let n = 64usize;
        let (nv_g, _) = batch_nv_gv(n).unwrap();
        let tables = PqTables::new();
        let prover = AkitaAggProver::from_pinned_catalog(nv_g)
            .expect("AkitaAggProver::from_pinned_catalog");
        let pp = ClientPublicParams::from_seed([0x42u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);

        let (spend_pub, spend_wit) = sample_real_spend(&pp);
        let spend_proof = prove_client_proof(&pp, &spend_pub, &spend_wit, &[0x55u8; 32])
            .expect("prove real spend ClientPqProof");
        let spend_ext = verify_client_proof_extract(&pp, &spend_pub, &spend_proof)
            .expect("verify real spend extract");
        let real_spend_slot = ClientSlotWitness::from_verified_extract(
            &pp,
            &matrices,
            spend_pub,
            &spend_ext,
            false,
        )
        .expect("ClientSlotWitness real spend");

        let dummy_wit = SpendWitness::dummy_noop();
        let dummy_proof = prove_client_proof(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
            .expect("prove real dummy ClientPqProof");
        let dummy_ext = verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
            .expect("verify real dummy extract");
        let real_dummy_slot = ClientSlotWitness::from_verified_extract(
            &pp,
            &matrices,
            DUMMY_NOOP_PUB,
            &dummy_ext,
            true,
        )
        .expect("ClientSlotWitness real dummy");

        let slots1: Vec<ClientSlotWitness> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    real_spend_slot.clone()
                } else {
                    real_dummy_slot.clone()
                }
            })
            .collect();
        let slots2: Vec<ClientSlotWitness> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    real_spend_slot.clone()
                } else {
                    real_dummy_slot.clone()
                }
            })
            .collect();

        let b1 = prove_stage_a(&prover, &pp, &matrices, slots1);
        let b2 = prove_stage_a(&prover, &pp, &matrices, slots2);
        assert_ne!(b1.bundle.public_inputs.d_pub, b2.bundle.public_inputs.d_pub);

        let st1 = make_st(&prover, &pp, &matrices, &b1);
        let t = Instant::now();
        let trace1 = build_flock_lnps_trace(&st1, BuildMode::Honest);
        assert_eq!(trace1.violations, 0);
        let b1_build_ms = t.elapsed().as_secs_f64() * 1e3;
        let b1_wire_classes_len = trace1.wire_classes.len();
        let b1_wire_classes_digest = hash_wire_classes(&trace1.wire_classes);
        let shape = FlockLnpsCompiledShape::compile(&tables, trace1);

        let wit1 = build_flock_lnps_witness_only(&st1, BuildMode::Honest);
        assert_eq!(wit1.violations, 0);
        let (b1_proof, b1_prove_timing) = prove_cpu_with_shape(&tables, &shape, &wit1);

        SharedN64Fixture {
            tables,
            prover,
            pp,
            matrices,
            real_spend_slot,
            real_dummy_slot,
            b1,
            b2,
            b1_wire_classes_len,
            b1_wire_classes_digest,
            shape,
            b1_proof,
            b1_prove_timing,
            b1_build_ms,
            prove_lock: Mutex::new(()),
        }
    })
}

#[test]
fn test_stage_b_real_stage_a_prove_and_verify_cpu_n64() {
    let fx = shared_n64();
    let st = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
    let g = &fx.shape.geometry;
    println!(
        "[N=64] build={:.1}ms dense_words={} ({:.2}M) dense_m={} committed_words={} ops={} nu={}",
        fx.b1_build_ms,
        g.dense_words,
        g.dense_words as f64 / 1e6,
        g.dense_m,
        g.committed_words,
        g.operations,
        fx.shape.registry.nu()
    );
    for tg in &g.tables {
        if tg.rows > 0 {
            println!(
                "  {:24} rows={:9} useful_bits={:7}",
                tg.kind, tg.rows, tg.useful_bits
            );
        }
    }

    let t_reb = Instant::now();
    let vprep = rebuild_verifier_circuit(&fx.tables, &st).unwrap();
    let rebuild_ms = t_reb.elapsed().as_secs_f64() * 1e3;
    assert_eq!(vprep.counts, fx.shape.counts, "verifier rebuild: counts differ");
    assert_eq!(
        fx.b1_proof.public_values,
        fx.shape
            .extract_public_values(&st, fx.b1_proof.pub_bindings.as_ref().unwrap())
            .unwrap(),
        "public values differ"
    );
    assert_eq!(vprep.trace.fixed_public, fx.shape.fixed_public, "fixed publics differ");
    assert_eq!(vprep.circuit.wires(), fx.shape.circuit.wires(), "wiring differs");
    drop(vprep);

    let (_, v_timing) = verify_flock_lnps(&fx.tables, &st, &fx.b1_proof)
        .expect("honest Stage-B proof must verify via verify_flock_lnps");
    let flock_verify_ns = v_timing.flock_verify_ns;
    let (_, shape_verify_ns) = verify_with_shape(&fx.tables, &fx.shape, &st, &fx.b1_proof)
        .expect("honest Stage-B verify_with_shape must verify");

    let cat_shape = FlockLnpsCompiledShape::compile_from_catalog(
        &fx.tables,
        &fx.pp,
        &fx.matrices,
        &fx.prover.verifier_setup,
        64,
    );
    assert_eq!(cat_shape.counts, fx.shape.counts, "catalog shape counts differ");
    assert_eq!(
        cat_shape.fixed_public, fx.shape.fixed_public,
        "catalog shape fixed_public differ"
    );
    assert_eq!(
        cat_shape.circuit.wires(),
        fx.shape.circuit.wires(),
        "catalog shape wiring differs"
    );
    assert_eq!(cat_shape.geometry.dense_words, fx.shape.geometry.dense_words);
    assert_eq!(cat_shape.geometry.dense_m, fx.shape.geometry.dense_m);
    verify_with_shape(&fx.tables, &cat_shape, &st, &fx.b1_proof)
        .expect("catalog-compiled shape must verify honest Stage-B proof!");

    // Verify Half-1 / Half-2 threaded overlap witness build (exact `std::thread::scope` +
    // `AggStatementHookData` + `spawn_scoped` pattern used by `--gpu` `e2e_pipeline`)
    // produces bit-identical counts, public values, and public bindings to `build_flock_lnps_witness_only`!
    {
        let pp_ref = st.pp;
        let matrices_ref = st.matrices;
        let pubs_ref = st.pubs;
        let hook_payload = lnps_akita_agg::AggStatementHookData {
            statement_transcript:
                &st.stage_a_proof.embedded_transcript[..st.stage_a_proof.statement_proof_bytes],
            statement_proof_bytes: st.stage_a_proof.statement_proof_bytes,
            openings: &fx.b1.bundle.openings,
            commit_g_bytes: &st.stage_a_pub.commit_g_bytes,
            commit_v_bytes: &st.stage_a_pub.commit_v_bytes,
            d_pub: st.stage_a_pub.d_pub,
            session: lnps_batch_statement::layout::build_session(
                st.stage_a_pub.n_slots,
                &st.stage_a_pub.d_pub,
            ),
            n_slots: st.stage_a_pub.n_slots,
            nv_g: st.stage_a_pub.nv_g,
            nv_v: st.stage_a_pub.nv_v,
        };
        let invoke_hook = |f: Box<dyn FnOnce(&lnps_akita_agg::AggStatementHookData<'_>) + '_>| {
            f(&hook_payload);
        };
        let (part1, _t_p1) = std::thread::scope(|scope| {
            let mut part1_handle: Option<
                std::thread::ScopedJoinHandle<'_, (flock_lnps_agg::circuit::FlockLnpsWitnessPart1, f64)>,
            > = None;
            invoke_hook(Box::new(|hook_data| {
                let stmt_tx = hook_data.statement_transcript.to_vec();
                let stmt_bytes = hook_data.statement_proof_bytes;
                let stage_a_pub_hook = lnps_akita_agg::AkitaAggPublicInputs {
                    protocol_version: lnps_batch_statement::layout::PROTOCOL_VERSION,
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
                    .name("stage_b_part1_test".into())
                    .stack_size(32 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let t_p1 = Instant::now();
                        let p1 = flock_lnps_agg::circuit::build_flock_lnps_witness_part1_stmt(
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
                    .expect("spawn stage_b_part1_test thread");
                part1_handle = Some(h);
            }));
            part1_handle
                .expect("Stage-A on_statement_ready hook must fire")
                .join()
                .expect("stage_b_part1_test panicked")
        });
        let split_tr = flock_lnps_agg::circuit::build_flock_lnps_witness_part2_pcs(
            part1,
            st.verifier_setup,
            st.stage_a_pub,
            &st.stage_a_proof.selection_bytes,
            &st.stage_a_proof.embedded_transcript,
        );
        assert_eq!(split_tr.violations, 0, "split witness trace must have 0 violations");
        assert_eq!(split_tr.counts_for(&fx.tables), fx.shape.counts, "split row counts differ");
        assert_eq!(split_tr.public_values, fx.b1_proof.public_values, "split public_values differ");
        assert_eq!(split_tr.pub_bindings, fx.b1_proof.pub_bindings, "split pub_bindings differ");
    }

    println!(
        "[N=64] prove={:.1}ms (pack {:.1}ms) verify: rebuild={rebuild_ms:.1}ms flock={:.1}ms shape={:.1}ms",
        fx.b1_prove_timing.prove_ns as f64 / 1e6,
        fx.b1_prove_timing.pack_ns as f64 / 1e6,
        flock_verify_ns as f64 / 1e6,
        shape_verify_ns as f64 / 1e6,
    );
}

#[test]
fn test_stage_b_batch_invariant_shape_reuse_cpu_n64() {
    let fx = shared_n64();
    let st1 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
    let st2 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

    let full2 = build_flock_lnps_trace(&st2, BuildMode::Honest);
    assert_eq!(full2.violations, 0);
    assert_eq!(full2.counts_for(&fx.tables), fx.shape.counts, "row counts diverged!");
    assert_eq!(full2.fixed_public, fx.shape.fixed_public, "fixed_public diverged!");
    assert_eq!(full2.wire_classes.len(), fx.b1_wire_classes_len, "wire_classes len diverged!");
    assert_eq!(
        hash_wire_classes(&full2.wire_classes),
        fx.b1_wire_classes_digest,
        "wire_classes diverged between B1 and B2!"
    );

    let wit2 = build_flock_lnps_witness_only(&st2, BuildMode::Honest);
    assert_eq!(wit2.violations, 0);
    assert_eq!(wit2.raw_counts(), full2.raw_counts());
    assert_eq!(wit2.public_values, full2.public_values);
    assert_eq!(
        fx.shape
            .extract_public_values(&st2, wit2.pub_bindings.as_ref().unwrap())
            .unwrap(),
        wit2.public_values
    );
    drop(full2);

    let (proof2, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &wit2)
    };
    verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("B1 must verify");
    verify_with_shape(&fx.tables, &fx.shape, &st2, &proof2).expect("B2 must verify");

    // Cross-batch rejection with shared shape!
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &proof2).is_err());
}

#[test]
fn test_stage_b_fault_injection_all_attacks_rejected() {
    let fx = shared_n64();
    let st1 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
    let st2 = make_st(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

    verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
        .expect("honest must verify");

    // 1. Cross-batch mismatch
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err(),
        "cross-batch B1 proof verified against B2 statement!"
    );

    // 2. 1-bit flip in batch public input `pubs[5].fee` -> REJECT
    let mut bad_pubs = fx.b1.pubs.clone();
    bad_pubs[5].fee ^= 1;
    let st_bad_pub = FlockLnpsStatement { pubs: &bad_pubs, ..st1 };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st_bad_pub, &fx.b1_proof).is_err(),
        "1-bit flipped pub_i accepted!"
    );

    // 2b. 1-bit flip in `digests[4].out_cm0_ajtai[0]` -> REJECT
    let mut bad_digests = fx.b1.digests.clone();
    bad_digests[4].out_cm0_ajtai[0] = bad_digests[4].out_cm0_ajtai[0] + Fp64::from_u64(1);
    let st_bad_dig = FlockLnpsStatement { digests: &bad_digests, ..st1 };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st_bad_dig, &fx.b1_proof).is_err(),
        "tampered SpendPublicDigests accepted!"
    );

    // 2c. Tampered `pub_bindings` in proof bundle -> REJECT
    let mut bad_bindings = fx
        .b1_proof
        .pub_bindings
        .clone()
        .expect("pub bindings present");
    bad_bindings.ccs_fee_binding.pub_fee_val.c0 ^= 1;
    assert!(
        fx.shape
            .extract_public_values(&st1, &bad_bindings)
            .is_err(),
        "tampered pub_bindings accepted!"
    );

    // 2d. Mutated `nv_g`, `nv_v`, and `protocol_version` on `AkitaAggPublicInputs` -> REJECT cleanly
    {
        let mut bad_nv_g = fx.b1.bundle.public_inputs.clone();
        bad_nv_g.nv_g ^= 1;
        let st_nv_g = FlockLnpsStatement { stage_a_pub: &bad_nv_g, ..st1 };
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st_nv_g, &fx.b1_proof).is_err());
        assert!(verify_flock_lnps(&fx.tables, &st_nv_g, &fx.b1_proof).is_err());
        assert!(build_flock_lnps_witness_only(&st_nv_g, BuildMode::Lenient).violations > 0);

        let mut bad_nv_v = fx.b1.bundle.public_inputs.clone();
        bad_nv_v.nv_v ^= 1;
        let st_nv_v = FlockLnpsStatement { stage_a_pub: &bad_nv_v, ..st1 };
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st_nv_v, &fx.b1_proof).is_err());
        assert!(verify_flock_lnps(&fx.tables, &st_nv_v, &fx.b1_proof).is_err());
        assert!(build_flock_lnps_witness_only(&st_nv_v, BuildMode::Lenient).violations > 0);

        let mut bad_ver = fx.b1.bundle.public_inputs.clone();
        bad_ver.protocol_version = 2;
        let st_ver = FlockLnpsStatement { stage_a_pub: &bad_ver, ..st1 };
        assert!(verify_with_shape(&fx.tables, &fx.shape, &st_ver, &fx.b1_proof).is_err());
        assert!(verify_flock_lnps(&fx.tables, &st_ver, &fx.b1_proof).is_err());
        assert!(build_flock_lnps_witness_only(&st_ver, BuildMode::Lenient).violations > 0);
    }

    // 3. Forged 3-wave Poseidon2-GKR byte -> REJECT
    let mut forged_p2_proof = fx.b1.bundle.proof.clone();
    forged_p2_proof.embedded_transcript[0] ^= 1;
    let st_forged_p2 = FlockLnpsStatement {
        stage_a_proof: &forged_p2_proof,
        ..st1
    };
    let tr_p2 = build_flock_lnps_witness_only(&st_forged_p2, BuildMode::Lenient);
    assert!(tr_p2.violations > 0, "forged Poseidon2-GKR byte must violate circuit");
    let (b_p2, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_p2)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st1, &b_p2).is_err(),
        "forged Poseidon2-GKR proof accepted!"
    );

    // 4. Forged mid-statement (CCS / FoldAlgebra / FastBool / SC_V) byte -> REJECT
    let mut forged_stmt_proof = fx.b1.bundle.proof.clone();
    let mid_pos = forged_stmt_proof.statement_proof_bytes / 2;
    forged_stmt_proof.embedded_transcript[mid_pos] ^= 1;
    let st_forged_stmt = FlockLnpsStatement {
        stage_a_proof: &forged_stmt_proof,
        ..st1
    };
    let tr_stmt = build_flock_lnps_witness_only(&st_forged_stmt, BuildMode::Lenient);
    assert!(tr_stmt.violations > 0, "forged statement byte must violate circuit");
    let (b_stmt, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_stmt)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st1, &b_stmt).is_err(),
        "forged statement proof accepted!"
    );

    // 5. Forged Stage-A Akita PCS byte -> REJECT
    let mut forged_pcs_proof = fx.b1.bundle.proof.clone();
    let pcs_pos = forged_pcs_proof.statement_proof_bytes + 32;
    forged_pcs_proof.embedded_transcript[pcs_pos] ^= 1;
    let st_forged_pcs = FlockLnpsStatement {
        stage_a_proof: &forged_pcs_proof,
        ..st1
    };
    let tr_pcs = build_flock_lnps_witness_only(&st_forged_pcs, BuildMode::Lenient);
    assert!(tr_pcs.violations > 0, "forged Stage-A PCS must violate circuit");
    let (b_pcs, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_pcs)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st1, &b_pcs).is_err(),
        "forged Stage-A PCS proof accepted!"
    );

    // 6. Attack 13: zero-witness forged-pub_i slot bypassing sanitize -> REJECT in Stage-B!
    let mut forged_slots: Vec<ClientSlotWitness> = (0..64)
        .map(|i| {
            if i % 2 == 0 {
                fx.real_spend_slot.clone()
            } else {
                fx.real_dummy_slot.clone()
            }
        })
        .collect();
    let mut forged_pub = fx.real_spend_slot.pub_inputs;
    forged_pub.fee = 999_999;
    forged_slots[0] = ClientSlotWitness::build_attack13_zero_witness_forged_slot(
        &fx.pp,
        &fx.matrices,
        forged_pub,
        &fx.real_spend_slot,
    );
    let forged_wit = PackedBatchWitness::pack(&fx.pp, forged_slots).expect("pack Attack 13 batch");
    let forged_pubs = forged_wit.meta.pubs.clone();
    let forged_digs = forged_wit.digests().to_vec();
    let forged_bundle = fx
        .prover
        .prove_witness(&fx.pp, &fx.matrices, &forged_wit)
        .expect("Stage-A prove on Attack 13 forged batch");
    let st_atk13 = FlockLnpsStatement {
        pp: &fx.pp,
        matrices: &fx.matrices,
        verifier_setup: &fx.prover.verifier_setup,
        stage_a_pub: &forged_bundle.public_inputs,
        stage_a_proof: &forged_bundle.proof,
        pubs: &forged_pubs,
        digests: &forged_digs,
    };
    let tr_atk13 = build_flock_lnps_witness_only(&st_atk13, BuildMode::Lenient);
    assert!(
        tr_atk13.violations > 0,
        "Attack 13 zero-witness forged-pub_i slot MUST violate Stage-B circuit!"
    );
    let (b_atk13, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_atk13)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st_atk13, &b_atk13).is_err(),
        "Attack 13 zero-witness forged-pub_i proof was accepted by Stage-B verifier!"
    );
}
