//! Stage-B end-to-end tests with REAL Stage-A Akita proofs (no synthetic transcripts):
//! honest prove/verify (verifier rebuilds the circuit + public values from the public statement),
//! cross-system coupling fault injection, the v1.1 WBIND attack regression, and the N = 65,536
//! geometry report.

use flock_pq_agg::backend::{
    PreparedStageB, StageBCompiledShape, StageBProofBundle, StageBTiming, StageBVerifyError,
    prove_cpu_with_shape, rebuild_verifier_circuit, verify_with_rebuilt, verify_with_shape,
};
use flock_pq_agg::circuit::{
    BuildMode, CellRef, PqTables, StageBStatement, build_stage_b_trace, build_stage_b_witness_only,
    compute_batch_digest, compute_batch_digest_from_client_slots, slot_from_w_words,
    stage_a_session,
};
use flock_pq_agg::coupling::{SlotInput, derive_fs_challenge};
use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
use fluxe_batch_statement::witness::{
    BatchPublicMatrices, BatchWitnessData, ClientSlotWitness, synthesize_valid_client_slot,
};
use fluxe_stage_a_prover::{StageABundle, StageAProver};
use rayon::prelude::*;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct Batch {
    bundle: StageABundle,
    slots: Vec<SlotInput>,
    digest: [u8; 32],
}

/// Shared read-only `N = 64` fixture initialized ONCE per test binary so the four CPU
/// Stage-B e2e tests reuse `PqTables`, `StageAProver(nv=21)`, `BatchPublicMatrices`, two
/// distinct real Stage-A batches (`b1`, `b2`), one precompiled `StageBCompiledShape`, and
/// one honest `b1` Stage-B proof instead of recompiling & reproving from scratch 4x.
///
/// `prove_lock` serializes the ~15 GiB CPU `prove_cpu_with_shape` calls so running
/// `cargo test --test stage_b_e2e` with default parallel test threads cannot OOM.
struct SharedN64Fixture {
    tables: PqTables,
    prover: StageAProver,
    matrices: BatchPublicMatrices,
    c1: Vec<ClientSlotWitness>,
    c2: Vec<ClientSlotWitness>,
    b1: Batch,
    b2: Batch,
    b1_wire_classes_len: usize,
    b1_wire_classes_digest: [u8; 32],
    shape: StageBCompiledShape,
    b1_proof: StageBProofBundle,
    b1_prove_timing: StageBTiming,
    b1_build_ms: f64,
    prove_lock: Mutex<()>,
}

fn hash_wire_classes(wire_classes: &[Vec<CellRef>]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&(wire_classes.len() as u64).to_le_bytes());
    for cls in wire_classes {
        h.update(&(cls.len() as u64).to_le_bytes());
        for c in cls {
            match *c {
                CellRef::Gate { kind, row, io_idx } => {
                    h.update(&[0u8, kind as u8]);
                    h.update(&row.to_le_bytes());
                    h.update(&io_idx.to_le_bytes());
                }
                CellRef::Public { idx } => {
                    h.update(&[1u8]);
                    h.update(&idx.to_le_bytes());
                }
            }
        }
    }
    *h.finalize().as_bytes()
}

fn shared_n64() -> &'static SharedN64Fixture {
    static FIXTURE: OnceLock<SharedN64Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let n = 64;
        let tables = PqTables::new();
        let prover = StageAProver::from_pinned_catalog(21).unwrap();
        let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);

        let c1 = synth_client_slots(&matrices, n, 0xB1);
        let c2 = synth_client_slots(&matrices, n, 0xB2);
        let b1 = prove_stage_a_from_client(&prover, &matrices, &c1);
        let b2 = prove_stage_a_from_client(&prover, &matrices, &c2);
        assert_ne!(b1.digest, b2.digest);
        assert_ne!(b1.bundle.public_inputs.hat_w_1, b2.bundle.public_inputs.hat_w_1);

        let st1 = statement(&prover, &matrices, &b1);
        let t = Instant::now();
        let trace1 = build_stage_b_trace(&b1.slots, &st1, BuildMode::Honest);
        assert_eq!(trace1.violations, 0);
        let b1_build_ms = t.elapsed().as_secs_f64() * 1e3;
        let b1_wire_classes_len = trace1.wire_classes.len();
        let b1_wire_classes_digest = hash_wire_classes(&trace1.wire_classes);
        let prepared1 = PreparedStageB::compile(&tables, trace1);
        let shape = StageBCompiledShape::from_prepared(prepared1);

        let wit1 = build_stage_b_witness_only(&b1.slots, &st1, BuildMode::Honest);
        assert_eq!(wit1.violations, 0);
        let (b1_proof, b1_prove_timing) = prove_cpu_with_shape(&tables, &shape, &wit1);

        SharedN64Fixture {
            tables,
            prover,
            matrices,
            c1,
            c2,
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

fn synth_client_slots(matrices: &BatchPublicMatrices, n: usize, tag: u64) -> Vec<ClientSlotWitness> {
    (0..n)
        .into_par_iter()
        .map(|i| {
            let mut pub_in = pq_wire::DUMMY_NOOP_PUB;
            pub_in.fee = tag * 1_000_000 + i as u64 + 1;
            pub_in.nullifier_0[0] = (i & 0xFF) as u8;
            pub_in.nullifier_0[1] = ((i >> 8) & 0xFF) as u8;
            pub_in.nullifier_0[2] = tag as u8;
            synthesize_valid_client_slot(matrices, tag.wrapping_mul(0x1_0000) + i as u64 + 7, pub_in, false)
        })
        .collect()
}

/// Stage A for one batch from pre-synthesized client slots, with the v1.1 WBIND session
/// `"FLUXE-PQ-WBIND-V1" || N || D(W)`.
fn prove_stage_a_from_client(
    prover: &StageAProver,
    matrices: &BatchPublicMatrices,
    client: &[ClientSlotWitness],
) -> Batch {
    let n = client.len();
    let witness = BatchWitnessData::pack(client, DEFAULT_BZ_SQ).unwrap();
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

/// Stage A for one batch, with the v1.1 WBIND session `"FLUXE-PQ-WBIND-V1" || N || D(W)`.
fn prove_stage_a(prover: &StageAProver, matrices: &BatchPublicMatrices, n: usize, tag: u64) -> Batch {
    let client = synth_client_slots(matrices, n, tag);
    prove_stage_a_from_client(prover, matrices, &client)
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
fn test_stage_b_real_stage_a_prove_and_verify_cpu_n64() {
    let n = 64;
    let fx = shared_n64();
    let st = statement(&fx.prover, &fx.matrices, &fx.b1);
    let g = &fx.shape.geometry;
    println!(
        "[N={n}] build={:.1}ms dense_words={} dense_m={} ops={} nu={}",
        fx.b1_build_ms,
        g.dense_words,
        g.dense_m,
        g.operations,
        fx.shape.registry.nu()
    );
    for tg in &g.tables {
        if tg.rows > 0 {
            println!("  {:24} rows={:9} useful_bits={:7}", tg.kind, tg.rows, tg.useful_bits);
        }
    }

    // Verifier-side rebuild must reproduce exactly the prover's circuit shape & public values,
    // and verify the honest proof directly against that verifier-rebuilt circuit (same codepath
    // as `verify_stage_b` without rebuilding twice).
    let t_reb = Instant::now();
    let vprep = rebuild_verifier_circuit(&fx.tables, &st).unwrap();
    let rebuild_ms = t_reb.elapsed().as_secs_f64() * 1e3;
    assert_eq!(vprep.counts, fx.shape.counts, "verifier rebuild: table counts differ");
    assert_eq!(
        vprep.trace.public_values,
        fx.shape.extract_public_values(&st).unwrap(),
        "public values differ"
    );
    assert_eq!(vprep.trace.fixed_public, fx.shape.fixed_public, "fixed publics differ");
    assert_eq!(vprep.circuit.wires(), fx.shape.circuit.wires(), "copy-constraint wiring differs");

    let (_, flock_verify_ns) =
        verify_with_rebuilt(&fx.tables, &vprep, &fx.b1_proof).expect("honest Stage-B proof must verify");
    println!(
        "[N={n}] prove={:.1}ms (pack {:.1}ms) verify: rebuild={rebuild_ms:.1}ms flock={:.1}ms",
        fx.b1_prove_timing.prove_ns as f64 / 1e6,
        fx.b1_prove_timing.pack_ns as f64 / 1e6,
        flock_verify_ns as f64 / 1e6
    );
}

#[test]
fn test_cross_system_coupling_fault_injection() {
    let fx = shared_n64();
    let st1 = statement(&fx.prover, &fx.matrices, &fx.b1);
    let st2 = statement(&fx.prover, &fx.matrices, &fx.b2);

    // 1. Honest B1 proof verifies.
    verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("honest B1 must verify");

    // 2. Valid Stage-A proof of B1 + valid BLAKE3 transcripts (slots) of B2: a cheating prover
    //    builds the Stage-B witness anyway (Lenient: no panic) and proves; verifier MUST reject.
    let trace_mixed = build_stage_b_witness_only(&fx.b2.slots, &st1, BuildMode::Lenient);
    assert!(trace_mixed.violations > 0, "mixed witness must violate the coupling");
    println!(
        "[mixed] violations={} first={:?}",
        trace_mixed.violations, trace_mixed.first_violation
    );
    let (bundle_mixed, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &trace_mixed)
    };
    let r = verify_with_shape(&fx.tables, &fx.shape, &st1, &bundle_mixed);
    assert!(r.is_err(), "B1 Stage-A + B2 slots passed Stage-B verification!");
    println!("[mixed] rejected: {:?}", r.err().unwrap());

    // 3. B1's honest proof checked against B2's statement must be rejected.
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err(),
        "B1 proof verified against B2 statement"
    );

    // 4. Tampered Stage-A public claim ŷ1 (verifier recomputes ζ / public values itself).
    let mut pub_t = fx.b1.bundle.public_inputs.clone();
    pub_t.hat_w_1.c0 += pq_ring::Fp64::from_u64(1);
    let st_t = StageBStatement {
        stage_a_pub: &pub_t,
        ..statement(&fx.prover, &fx.matrices, &fx.b1)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st_t, &fx.b1_proof).is_err(),
        "tampered ŷ1 accepted"
    );

    // 5. Tampered Stage-A commitment byte.
    let mut pub_c = fx.b1.bundle.public_inputs.clone();
    let last = pub_c.commitment_bytes.len() - 1;
    pub_c.commitment_bytes[last / 2] ^= 1;
    let st_c = StageBStatement {
        stage_a_pub: &pub_c,
        ..statement(&fx.prover, &fx.matrices, &fx.b1)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st_c, &fx.b1_proof).is_err(),
        "tampered commitment accepted"
    );
}

/// v1.1 WBIND regression: a Stage-B witness W' != W_C (one slot's pub_i changed, c_i recomputed
/// so the client BLAKE3 FS check still passes) must be rejected, both when the prover keeps the
/// honest public D (chain mismatch) and when it claims D' = D(W') (Stage A was proven under D, so
/// the verifier's in-circuit re-derivation of ζ from D' diverges).
#[test]
fn test_wbind_attack_modified_pub_rejected() {
    let fx = shared_n64();
    let st1 = statement(&fx.prover, &fx.matrices, &fx.b1);

    let mut forged = fx.b1.slots.clone();
    forged[5].pub_inputs.fee ^= 0xDEAD;
    forged[5].pub_inputs.nullifier_1[3] ^= 0x5A;
    let (_, c_new) = derive_fs_challenge(&forged[5].pub_inputs, &forged[5].h_lat);
    forged[5].c_trits = c_new;
    let d_forged = compute_batch_digest(&forged);
    assert_ne!(d_forged, fx.b1.digest);

    // (a) keep the honest public D: the WBIND chain over W' != D.
    let tr_a = build_stage_b_witness_only(&forged, &st1, BuildMode::Lenient);
    assert!(tr_a.violations > 0);
    let (bundle_a, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_a)
    };
    assert!(
        verify_with_shape(&fx.tables, &fx.shape, &st1, &bundle_a).is_err(),
        "W' with honest D accepted"
    );

    // (b) claim D' = D(W'): the verifier re-extracts public values with D' (session/ζ re-derived
    //     in-circuit); the Stage-A proof was made under D, so it must be rejected.
    let st_b = StageBStatement {
        batch_digest: d_forged,
        ..statement(&fx.prover, &fx.matrices, &fx.b1)
    };
    match verify_with_shape(&fx.tables, &fx.shape, &st_b, &bundle_a) {
        Err(StageBVerifyError::MalformedStatement(m)) => println!("[wbind b] rejected (statement): {m}"),
        Err(StageBVerifyError::Flock(e)) => println!("[wbind b] rejected (flock): {e:?}"),
        Ok(_) => panic!("W' with D' accepted"),
    }
}

/// N = 65,536 (L = 1) geometry of the full Stage-B circuit (real Stage-A proof, full in-circuit
/// Akita verifier, all 65,536 client BLAKE3 FS checks, WBIND chain, dual-point Ŵ coupling).
#[test]
#[ignore = "N=65,536 geometry: run explicitly (needs ~30 GB RAM)"]
fn test_stage_b_n65536_geometry_json() {
    let n = 65_536;
    let tables = PqTables::new();
    let layout = fluxe_batch_statement::witness::BatchLayout::for_batch_size(n).unwrap();
    let prover = StageAProver::from_pinned_catalog(layout.commit_num_vars).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x77u8; 32]);
    let t = Instant::now();
    let b = prove_stage_a(&prover, &matrices, n, 0x65536);
    println!("[N=65536] Stage-A (synthetic client slots) {:.2}s", t.elapsed().as_secs_f64());
    let st = statement(&prover, &matrices, &b);
    let t = Instant::now();
    let trace = build_stage_b_trace(&b.slots, &st, BuildMode::Honest);
    assert_eq!(trace.violations, 0);
    println!("[N=65536] Stage-B trace build {:.2}s", t.elapsed().as_secs_f64());
    let prepared = PreparedStageB::compile(&tables, trace);
    let union = flock_core::union::UnionInstance::new(&prepared.registry, prepared.counts.clone());
    assert!(!union.has_element(), "Stage-B must be 100% TableClass::Boolean");
    let json = prepared.geometry.to_json_pretty();
    let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("geometry_n65536.json");
    std::fs::write(&out_path, &json).unwrap();
    println!("=== N=65,536 Stage-B geometry.json ===\n{json}");
}

/// Multi-batch reuse of ONE precompiled `StageBCompiledShape` + fast witness-only trace builder
/// across two completely distinct real Stage-A batches (`B1 != B2`):
/// 1. Verifies `counts`, `fixed_public`, and `circuit.wires()` are 100% identical between `B1` and `B2`.
/// 2. Verifies `build_stage_b_witness_only` produces bit-identical rows & `public_values` to `build_stage_b_trace`.
/// 3. Verifies `compute_batch_digest_from_client_slots` == `compute_batch_digest`.
/// 4. Compiles `StageBCompiledShape` ONCE on `B1`, proves BOTH `B1` and `B2` with `prove_cpu_with_shape`,
///    and verifies BOTH with `verify_with_shape` (`0 ms` rebuild) + rejects cross-batch & tampered statements!
#[test]
fn test_stage_b_batch_invariant_shape_reuse_cpu_n64() {
    let fx = shared_n64();
    assert_eq!(fx.b1.digest, compute_batch_digest_from_client_slots(&fx.c1));
    assert_eq!(fx.b2.digest, compute_batch_digest_from_client_slots(&fx.c2));
    assert_ne!(fx.b1.digest, fx.b2.digest);

    let st1 = statement(&fx.prover, &fx.matrices, &fx.b1);
    let st2 = statement(&fx.prover, &fx.matrices, &fx.b2);

    // 1. Assert full circuit inputs (counts, fixed_public, and exact wire_classes) for B1 and B2
    //    are 100% BIT-IDENTICAL — since `to_circuit_and_registry` is a pure function of those three
    //    fields, this proves identical compiled `Circuit` & digest without paying a 23s redundant compile.
    let full2 = build_stage_b_trace(&fx.b2.slots, &st2, BuildMode::Honest);
    assert_eq!(full2.counts_for(&fx.tables), fx.shape.counts, "batch-invariant row counts diverged!");
    assert_eq!(full2.fixed_public, fx.shape.fixed_public, "batch-invariant fixed_public diverged!");
    assert_eq!(full2.wire_classes.len(), fx.b1_wire_classes_len, "wire_classes len diverged!");
    assert_eq!(
        hash_wire_classes(&full2.wire_classes),
        fx.b1_wire_classes_digest,
        "wire_classes diverged between B1 and B2!"
    );

    // 2. Assert witness-only builder is bit-identical to full builder for B2
    let wit2 = build_stage_b_witness_only(&fx.b2.slots, &st2, BuildMode::Honest);
    assert_eq!(wit2.violations, 0);
    assert_eq!(wit2.raw_counts(), full2.raw_counts());
    assert_eq!(wit2.public_values, full2.public_values);
    assert_eq!(wit2.blake3_rows.len(), full2.blake3_rows.len());
    for (i, (a, b)) in wit2.blake3_rows.iter().zip(&full2.blake3_rows).enumerate() {
        assert_eq!((a.cv, a.m, a.counter, a.block_len, a.flags), (b.cv, b.m, b.counter, b.block_len, b.flags), "blake3 row {i}");
    }
    for (i, (a, b)) in wit2.slot_dot_rows.iter().zip(&full2.slot_dot_rows).enumerate() {
        assert_eq!((a.chunk, a.w, a.acc_in), (b.chunk, b.w, b.acc_in), "slot_dot row {i}");
    }
    drop(full2);

    // 3. Reuse ONE shape from B1, verify BOTH B1 (pre-proved in shared fixture) and B2 with zero recompilation!
    assert_eq!(
        fx.shape.extract_public_values(&st1).unwrap(),
        build_stage_b_witness_only(&fx.b1.slots, &st1, BuildMode::Honest).public_values
    );
    assert_eq!(fx.shape.extract_public_values(&st2).unwrap(), wit2.public_values);

    let (proof2, _) = {
        let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
        prove_cpu_with_shape(&fx.tables, &fx.shape, &wit2)
    };

    let (_, v1_ns) = verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("B1 must verify with shared shape");
    let (_, v2_ns) = verify_with_shape(&fx.tables, &fx.shape, &st2, &proof2).expect("B2 must verify with shared shape");
    println!(
        "[shape-reuse N=64] B1 verify={:.1}ms | B2 verify={:.1}ms (0.0ms rebuild!)",
        v1_ns as f64 / 1e6,
        v2_ns as f64 / 1e6
    );

    // 4. Cross-batch rejection still holds with shared shape!
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err(), "B1 proof verified against B2 statement!");
    assert!(verify_with_shape(&fx.tables, &fx.shape, &st1, &proof2).is_err(), "B2 proof verified against B1 statement!");
}

// ============================================================================
// Wave-2 Stage-B E2E Tests (`A1 + A2 + A3 + A4` + 2-Group `(G, V)` Akita PCS)
// ============================================================================

mod v2_e2e {
    use super::hash_wire_classes;
    use flock_pq_agg::backend::{
        PreparedStageB, StageBCompiledShape, StageBProofBundle, StageBTiming,
        prove_cpu_with_shape, rebuild_verifier_circuit_v2, verify_stage_b_v2, verify_with_shape_v2,
    };
    use flock_pq_agg::circuit::{
        BuildMode, PqTables, StageBStatementV2, build_stage_b_v2_shape_trace,
        build_stage_b_v2_trace, build_stage_b_v2_witness_only,
    };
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
    use std::time::Instant;

    struct BatchV2 {
        bundle: StageABundleV2,
        pubs: Vec<PublicInputs>,
        digests: Vec<SpendPublicDigests>,
    }

    struct SharedV2N64Fixture {
        tables: PqTables,
        prover: StageAProverV2,
        pp: ClientPublicParamsV2,
        matrices: V2PublicMatrices,
        real_spend_slot: V2ClientSlotWitness,
        real_dummy_slot: V2ClientSlotWitness,
        b1: BatchV2,
        b2: BatchV2,
        b1_wire_classes_len: usize,
        b1_wire_classes_digest: [u8; 32],
        shape: StageBCompiledShape,
        b1_proof: StageBProofBundle,
        b1_prove_timing: StageBTiming,
        b1_build_ms: f64,
        prove_lock: Mutex<()>,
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

    fn shared_v2_n64() -> &'static SharedV2N64Fixture {
        static FIXTURE: OnceLock<SharedV2N64Fixture> = OnceLock::new();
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
            assert_ne!(b1.bundle.public_inputs.d_pub, b2.bundle.public_inputs.d_pub);

            let st1 = st_v2(&prover, &pp, &matrices, &b1);
            let t = Instant::now();
            let trace1 = build_stage_b_v2_trace(&st1, BuildMode::Honest);
            assert_eq!(trace1.violations, 0);
            let b1_build_ms = t.elapsed().as_secs_f64() * 1e3;
            let b1_wire_classes_len = trace1.wire_classes.len();
            let b1_wire_classes_digest = hash_wire_classes(&trace1.wire_classes);
            let shape = StageBCompiledShape::compile(&tables, trace1);

            let wit1 = build_stage_b_v2_witness_only(&st1, BuildMode::Honest);
            assert_eq!(wit1.violations, 0);
            let (b1_proof, b1_prove_timing) = prove_cpu_with_shape(&tables, &shape, &wit1);

            SharedV2N64Fixture {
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
    fn test_stage_b_v2_real_stage_a_prove_and_verify_cpu_n64() {
        let fx = shared_v2_n64();
        let st = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let g = &fx.shape.geometry;
        println!(
            "[V2 N=64] build={:.1}ms dense_words={} ({:.2}M) dense_m={} committed_words={} ops={} nu={}",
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
        let vprep = rebuild_verifier_circuit_v2(&fx.tables, &st).unwrap();
        let rebuild_ms = t_reb.elapsed().as_secs_f64() * 1e3;
        assert_eq!(vprep.counts, fx.shape.counts, "v2 verifier rebuild: counts differ");
        assert_eq!(
            fx.b1_proof.public_values,
            fx.shape
                .extract_public_values_v2(&st, fx.b1_proof.v2_pub_bindings.as_ref().unwrap())
                .unwrap(),
            "v2 public values differ"
        );
        assert_eq!(vprep.trace.fixed_public, fx.shape.fixed_public, "v2 fixed publics differ");
        assert_eq!(vprep.circuit.wires(), fx.shape.circuit.wires(), "v2 wiring differs");
        drop(vprep);

        let (_, v_timing) = verify_stage_b_v2(&fx.tables, &st, &fx.b1_proof)
            .expect("honest v2 Stage-B proof must verify via verify_stage_b_v2");
        let flock_verify_ns = v_timing.flock_verify_ns;
        let (_, shape_verify_ns) = verify_with_shape_v2(&fx.tables, &fx.shape, &st, &fx.b1_proof)
            .expect("honest v2 Stage-B verify_with_shape_v2 must verify");

        // Verify catalog-only shape compilation (no Stage-A proof!) is 100% BIT-IDENTICAL to real Stage-A shape!
        let cat_shape = StageBCompiledShape::compile_v2_from_catalog(
            &fx.tables,
            &fx.pp,
            &fx.matrices,
            &fx.prover.verifier_setup,
            64,
        );
        assert_eq!(cat_shape.counts, fx.shape.counts, "catalog shape counts differ");
        assert_eq!(cat_shape.fixed_public, fx.shape.fixed_public, "catalog shape fixed_public differ");
        assert_eq!(cat_shape.circuit.wires(), fx.shape.circuit.wires(), "catalog shape wiring differs");
        assert_eq!(cat_shape.geometry.dense_words, fx.shape.geometry.dense_words);
        assert_eq!(cat_shape.geometry.dense_m, fx.shape.geometry.dense_m);
        verify_with_shape_v2(&fx.tables, &cat_shape, &st, &fx.b1_proof)
            .expect("catalog-compiled shape must verify honest Stage-B proof!");

        println!(
            "[V2 N=64] prove={:.1}ms (pack {:.1}ms) verify: rebuild={rebuild_ms:.1}ms flock={:.1}ms shape={:.1}ms",
            fx.b1_prove_timing.prove_ns as f64 / 1e6,
            fx.b1_prove_timing.pack_ns as f64 / 1e6,
            flock_verify_ns as f64 / 1e6,
            shape_verify_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_v2_batch_invariant_shape_reuse_cpu_n64() {
        let fx = shared_v2_n64();
        let st1 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        let full2 = build_stage_b_v2_trace(&st2, BuildMode::Honest);
        assert_eq!(full2.violations, 0);
        assert_eq!(full2.counts_for(&fx.tables), fx.shape.counts, "v2 row counts diverged!");
        assert_eq!(full2.fixed_public, fx.shape.fixed_public, "v2 fixed_public diverged!");
        assert_eq!(full2.wire_classes.len(), fx.b1_wire_classes_len, "v2 wire_classes len diverged!");
        assert_eq!(
            hash_wire_classes(&full2.wire_classes),
            fx.b1_wire_classes_digest,
            "v2 wire_classes diverged between B1 and B2!"
        );

        let wit2 = build_stage_b_v2_witness_only(&st2, BuildMode::Honest);
        assert_eq!(wit2.violations, 0);
        assert_eq!(wit2.raw_counts(), full2.raw_counts());
        assert_eq!(wit2.public_values, full2.public_values);
        assert_eq!(
            fx.shape
                .extract_public_values_v2(&st2, wit2.v2_pub_bindings.as_ref().unwrap())
                .unwrap(),
            wit2.public_values
        );
        drop(full2);

        let (proof2, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape(&fx.tables, &fx.shape, &wit2)
        };
        verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("B1 must verify");
        verify_with_shape_v2(&fx.tables, &fx.shape, &st2, &proof2).expect("B2 must verify");

        // Cross-batch rejection with shared shape!
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
        assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &proof2).is_err());
    }

    #[test]
    fn test_stage_b_v2_fault_injection_all_attacks_rejected() {
        let fx = shared_v2_n64();
        let st1 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v2(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        // 0. Honest proof verifies
        verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("honest must verify");

        // 1. Cross-batch mismatch: B1 proof checked against B2 statement -> REJECT
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err(),
            "cross-batch B1 proof verified against B2 statement!"
        );

        // 2. 1-bit flip in batch public input `pubs[5].fee` -> REJECT (`D_pub` + `VPublicBinding` + `CcsFeeBinding`)
        let mut bad_pubs = fx.b1.pubs.clone();
        bad_pubs[5].fee ^= 1;
        let st_bad_pub = StageBStatementV2 { pubs: &bad_pubs, ..st1 };
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st_bad_pub, &fx.b1_proof).is_err(),
            "1-bit flipped pub_i accepted!"
        );

        // 2b. 1-bit flip in `#47` `digests[4].out_cm0_ajtai[0]` -> REJECT (`digests_check.verify_native`)
        let mut bad_digests = fx.b1.digests.clone();
        bad_digests[4].out_cm0_ajtai[0] = bad_digests[4].out_cm0_ajtai[0] + Fp64::from_u64(1);
        let st_bad_dig = StageBStatementV2 { digests: &bad_digests, ..st1 };
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st_bad_dig, &fx.b1_proof).is_err(),
            "tampered SpendPublicDigests accepted!"
        );

        // 2c. Tampered `v2_pub_bindings` in proof bundle -> REJECT
        let mut bad_bindings = fx
            .b1_proof
            .v2_pub_bindings
            .clone()
            .expect("v2_pub_bindings present");
        bad_bindings.ccs_fee_binding.pub_fee_val.c0 ^= 1;
        assert!(
            fx.shape
                .extract_public_values_v2(&st1, &bad_bindings)
                .is_err(),
            "tampered v2_pub_bindings accepted!"
        );

        // 2d. Mutated `nv_g`, `nv_v`, and `protocol_version` on `StageAPublicInputsV2` -> REJECT cleanly
        {
            use flock_pq_agg::backend::verify_stage_b_v2;
            let mut bad_nv_g = fx.b1.bundle.public_inputs.clone();
            bad_nv_g.nv_g ^= 1;
            let st_nv_g = StageBStatementV2 { stage_a_pub: &bad_nv_g, ..st1 };
            assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st_nv_g, &fx.b1_proof).is_err());
            assert!(verify_stage_b_v2(&fx.tables, &st_nv_g, &fx.b1_proof).is_err());
            assert!(build_stage_b_v2_witness_only(&st_nv_g, BuildMode::Lenient).violations > 0);

            let mut bad_nv_v = fx.b1.bundle.public_inputs.clone();
            bad_nv_v.nv_v ^= 1;
            let st_nv_v = StageBStatementV2 { stage_a_pub: &bad_nv_v, ..st1 };
            assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st_nv_v, &fx.b1_proof).is_err());
            assert!(verify_stage_b_v2(&fx.tables, &st_nv_v, &fx.b1_proof).is_err());
            assert!(build_stage_b_v2_witness_only(&st_nv_v, BuildMode::Lenient).violations > 0);

            let mut bad_ver = fx.b1.bundle.public_inputs.clone();
            bad_ver.protocol_version = 3;
            let st_ver = StageBStatementV2 { stage_a_pub: &bad_ver, ..st1 };
            assert!(verify_with_shape_v2(&fx.tables, &fx.shape, &st_ver, &fx.b1_proof).is_err());
            assert!(verify_stage_b_v2(&fx.tables, &st_ver, &fx.b1_proof).is_err());
            assert!(build_stage_b_v2_witness_only(&st_ver, BuildMode::Lenient).violations > 0);
        }

        // 3. Forged lift coeff `c'_0` (first narg byte of embedded_transcript!) -> REJECT
        let mut forged_lift_proof = fx.b1.bundle.proof.clone();
        forged_lift_proof.embedded_transcript[0] ^= 1;
        let st_forged_lift = StageBStatementV2 {
            stage_a_proof: &forged_lift_proof,
            ..st1
        };
        let tr_lift = build_stage_b_v2_witness_only(&st_forged_lift, BuildMode::Lenient);
        assert!(tr_lift.violations > 0, "forged lift coeff must violate circuit");
        let (b_lift, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_lift)
        };
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &b_lift).is_err(),
            "forged lift coeff c'_j proof accepted!"
        );

        // 4. Forged Keccak-GKR round (`gkr_messages[10] += 1`) -> REJECT
        let mut forged_gkr_proof = fx.b1.bundle.proof.clone();
        forged_gkr_proof.statement_proof.gkr_messages[10] += fluxe_keccak_gkr::F::ONE;
        let st_forged_gkr = StageBStatementV2 {
            stage_a_proof: &forged_gkr_proof,
            ..st1
        };
        let tr_gkr = build_stage_b_v2_witness_only(&st_forged_gkr, BuildMode::Lenient);
        assert!(tr_gkr.violations > 0, "forged Keccak-GKR round must violate circuit");
        let (b_gkr, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_gkr)
        };
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &b_gkr).is_err(),
            "forged Keccak-GKR proof accepted!"
        );

        // 5. Forged Stage-A Akita PCS proof byte (in PCS tail after statement_proof_bytes) -> REJECT
        let mut forged_pcs_proof = fx.b1.bundle.proof.clone();
        let pcs_pos = forged_pcs_proof.statement_proof_bytes + 32;
        forged_pcs_proof.embedded_transcript[pcs_pos] ^= 1;
        let st_forged_pcs = StageBStatementV2 {
            stage_a_proof: &forged_pcs_proof,
            ..st1
        };
        let tr_pcs = build_stage_b_v2_witness_only(&st_forged_pcs, BuildMode::Lenient);
        assert!(tr_pcs.violations > 0, "forged Stage-A PCS proof must violate circuit");
        let (b_pcs, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_pcs)
        };
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st1, &b_pcs).is_err(),
            "forged Stage-A PCS proof accepted!"
        );

        // 6. Attack 13 (#44 P0-1): zero-witness forged-pub_i slot bypassing sanitize -> REJECT in Stage-B!
        let mut forged_slots: Vec<V2ClientSlotWitness> = (0..64)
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
        forged_slots[0] = V2ClientSlotWitness::build_attack13_zero_witness_forged_slot(
            &fx.pp,
            &fx.matrices,
            forged_pub,
            &fx.real_spend_slot,
        );
        let forged_pubs: Vec<PublicInputs> = forged_slots.iter().map(|s| s.pub_inputs).collect();
        let forged_wit = V2BatchWitness::pack(&fx.pp, forged_slots).expect("pack Attack 13 batch");
        let forged_digs = forged_wit.digests();
        let forged_bundle = fx
            .prover
            .prove_witness_v2(&fx.pp, &fx.matrices, &forged_wit)
            .expect("Stage-A prove on Attack 13 forged batch");
        let st_atk13 = StageBStatementV2 {
            pp: &fx.pp,
            matrices: &fx.matrices,
            verifier_setup: &fx.prover.verifier_setup,
            stage_a_pub: &forged_bundle.public_inputs,
            stage_a_proof: &forged_bundle.proof,
            pubs: &forged_pubs,
            digests: &forged_digs,
        };
        let tr_atk13 = build_stage_b_v2_witness_only(&st_atk13, BuildMode::Lenient);
        assert!(
            tr_atk13.violations > 0,
            "Attack 13 zero-witness forged-pub_i slot MUST violate Stage-B circuit!"
        );
        let (b_atk13, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape(&fx.tables, &fx.shape, &tr_atk13)
        };
        assert!(
            verify_with_shape_v2(&fx.tables, &fx.shape, &st_atk13, &b_atk13).is_err(),
            "Attack 13 zero-witness forged-pub_i proof was accepted by Stage-B verifier!"
        );
    }

    /// Wave-2 `N = 65,536` (`nv_G = 33, nv_V = 30`) Stage-B geometry emitter asserting
    /// `dense_m <= 36` (`committed_words <= 2^29 = 536,870,912`, `<= 8 GiB`) and 100% boolean union.
    ///
    /// Uses `build_stage_b_v2_shape_trace` (verified 100% bit-identical to real Stage-A traces in
    /// `test_stage_b_v2_real_stage_a_prove_and_verify_cpu_n64`) directly against the pinned B3
    /// `(33, 30)` catalog schedule and real `AkitaVerifierSetup` (`< 10s`, `< 4 GiB RAM`).
    #[test]
    #[ignore = "Wave-2 N=65,536 geometry: run explicitly"]
    fn test_stage_b_v2_n65536_geometry_json() {
        let n = 65_536usize;
        let (nv_g, nv_v) = batch_nv_gv(n).unwrap();
        let tables = PqTables::new();
        let prover = StageAProverV2::from_pinned_catalog(nv_g)
            .expect("StageAProverV2::from_pinned_catalog(33)");
        let pp = ClientPublicParamsV2::from_seed([0x77u8; 32]);
        let matrices = V2PublicMatrices::from_client_pp(&pp);

        let t1 = Instant::now();
        let trace = build_stage_b_v2_shape_trace(&pp, &matrices, &prover.verifier_setup, n);
        println!(
            "[V2 N={n} nv_G={nv_g} nv_V={nv_v}] Stage-B catalog-exact shape trace build {:.2}s",
            t1.elapsed().as_secs_f64()
        );

        let prepared = PreparedStageB::compile(&tables, trace);
        let union = flock_core::union::UnionInstance::new(&prepared.registry, prepared.counts.clone());
        assert!(!union.has_element(), "Stage-B v2 must be 100% TableClass::Boolean");

        let g = &prepared.geometry;
        println!(
            "[V2 N={n} GEOMETRY] dense_words={} ({:.2}M) dense_m={} committed_words={} (<= 2^29={}) copy_cells={} ops={}",
            g.dense_words,
            g.dense_words as f64 / 1e6,
            g.dense_m,
            g.committed_words,
            1usize << 29,
            g.copy_cells,
            g.operations,
        );
        for tg in &g.tables {
            if tg.rows > 0 {
                let words = tg.rows * tg.useful_bits.div_ceil(128);
                println!(
                    "  {:24} rows={:9} words={:10} ({:6.2}M) useful_bits={:7}",
                    tg.kind,
                    tg.rows,
                    words,
                    words as f64 / 1e6,
                    tg.useful_bits,
                );
            }
        }
        assert!(
            g.dense_m <= 36,
            "Wave-2 Stage-B target violated: dense_m={} > 36 (dense_words={})",
            g.dense_m,
            g.dense_words
        );
        assert!(
            g.committed_words <= (1usize << 29),
            "Wave-2 Stage-B target violated: committed_words={} > 2^29",
            g.committed_words
        );

        let json = g.to_json_pretty();
        let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("geometry_n65536.json");
        std::fs::write(&out_path, &json).unwrap();
        println!("Wrote updated Wave-2 geometry to {}", out_path.display());
    }
}

// ============================================================================
// Wave-3 (`V3`) Stage-B CPU E2E Tests (`t=24, K2=4, m_s=32, nv_G=18+logN`)
// ============================================================================

mod v3_e2e {
    use super::hash_wire_classes;
    use flock_pq_agg::backend::{
        StageBCompiledShape, StageBProofBundle, StageBTiming, prove_cpu_with_shape_v3,
        rebuild_verifier_circuit_v3, verify_stage_b_v3, verify_with_shape_v3,
    };
    use flock_pq_agg::circuit::{
        BuildMode, PqTables, StageBStatementV3, build_stage_b_v3_trace,
        build_stage_b_v3_witness_only,
    };
    use fluxe_batch_statement::v2_layout::{V3PublicMatrices, batch_nv_gv_v3};
    use fluxe_batch_statement::v2_statement::{V3BatchWitness, V3ClientSlotWitness};
    use fluxe_stage_a_prover::v2::{StageABundleV3, StageAProverV2, StageAVerifierV3};
    use pq_lnps_zk::v3::{
        ClientPublicParamsV3, prove_client_proof_v3, verify_client_proof_v3_extract,
    };
    use pq_ring::Fp64;
    use pq_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
    use pq_wire::{DUMMY_NOOP_PUB, PublicInputs};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    struct BatchV3 {
        bundle: StageABundleV3,
        pubs: Vec<PublicInputs>,
        digests: Vec<SpendPublicDigests>,
    }

    struct SharedV3N64Fixture {
        tables: PqTables,
        prover: StageAProverV2,
        pp: ClientPublicParamsV3,
        matrices: V3PublicMatrices,
        real_spend_slot: V3ClientSlotWitness,
        real_dummy_slot: V3ClientSlotWitness,
        b1: BatchV3,
        b2: BatchV3,
        b1_wire_classes_len: usize,
        b1_wire_classes_digest: [u8; 32],
        shape: StageBCompiledShape,
        b1_proof: StageBProofBundle,
        b1_prove_timing: StageBTiming,
        b1_build_ms: f64,
        prove_lock: Mutex<()>,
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

    fn prove_stage_a_v3(
        prover: &StageAProverV2,
        pp: &ClientPublicParamsV3,
        matrices: &V3PublicMatrices,
        slots: Vec<V3ClientSlotWitness>,
    ) -> BatchV3 {
        let witness = V3BatchWitness::pack(pp, slots).expect("pack V3BatchWitness");
        let pubs = witness.meta.pubs.clone();
        let digests = witness.digests().to_vec();
        let bundle = prover
            .prove_witness_v3(pp, matrices, &witness)
            .expect("Stage-A V3 prove");
        let verifier = StageAVerifierV3::from_pinned_catalog(prover.verifier_setup.clone())
            .expect("StageAVerifierV3");
        verifier
            .verify(pp, matrices, &pubs, &digests, &bundle.public_inputs, &bundle.proof)
            .expect("native Stage-A V3 verifier must accept");
        BatchV3 {
            bundle,
            pubs,
            digests,
        }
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

    fn shared_v3_n64() -> &'static SharedV3N64Fixture {
        static FIXTURE: OnceLock<SharedV3N64Fixture> = OnceLock::new();
        FIXTURE.get_or_init(|| {
            let n = 64usize;
            let (nv_g, _) = batch_nv_gv_v3(n).unwrap();
            let tables = PqTables::new();
            let prover = StageAProverV2::from_pinned_catalog(nv_g)
                .expect("StageAProverV2::from_pinned_catalog(V3)");
            let pp = ClientPublicParamsV3::from_seed([0x42u8; 32]);
            let matrices = V3PublicMatrices::from_client_pp(&pp);

            let (spend_pub, spend_wit) = sample_real_spend_v3(&pp);
            let spend_proof = prove_client_proof_v3(&pp, &spend_pub, &spend_wit, &[0x55u8; 32])
                .expect("prove real spend ClientPqProofV3");
            let spend_ext = verify_client_proof_v3_extract(&pp, &spend_pub, &spend_proof)
                .expect("verify real spend extract V3");
            let real_spend_slot = V3ClientSlotWitness::from_verified_extract_v3(
                &pp,
                &matrices,
                spend_pub,
                &spend_ext,
                false,
            )
            .expect("V3ClientSlotWitness real spend");

            let dummy_wit = SpendWitness::dummy_noop();
            let dummy_proof =
                prove_client_proof_v3(&pp, &DUMMY_NOOP_PUB, &dummy_wit, &[0x66u8; 32])
                    .expect("prove real dummy ClientPqProofV3");
            let dummy_ext = verify_client_proof_v3_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof)
                .expect("verify real dummy extract V3");
            let real_dummy_slot = V3ClientSlotWitness::from_verified_extract_v3(
                &pp,
                &matrices,
                DUMMY_NOOP_PUB,
                &dummy_ext,
                true,
            )
            .expect("V3ClientSlotWitness real dummy");

            let slots1: Vec<V3ClientSlotWitness> = (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        real_spend_slot.clone()
                    } else {
                        real_dummy_slot.clone()
                    }
                })
                .collect();
            let slots2: Vec<V3ClientSlotWitness> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        real_spend_slot.clone()
                    } else {
                        real_dummy_slot.clone()
                    }
                })
                .collect();

            let b1 = prove_stage_a_v3(&prover, &pp, &matrices, slots1);
            let b2 = prove_stage_a_v3(&prover, &pp, &matrices, slots2);
            assert_ne!(b1.bundle.public_inputs.d_pub, b2.bundle.public_inputs.d_pub);

            let st1 = st_v3(&prover, &pp, &matrices, &b1);
            let t = Instant::now();
            let trace1 = build_stage_b_v3_trace(&st1, BuildMode::Honest);
            assert_eq!(trace1.violations, 0);
            let b1_build_ms = t.elapsed().as_secs_f64() * 1e3;
            let b1_wire_classes_len = trace1.wire_classes.len();
            let b1_wire_classes_digest = hash_wire_classes(&trace1.wire_classes);
            let shape = StageBCompiledShape::compile(&tables, trace1);

            let wit1 = build_stage_b_v3_witness_only(&st1, BuildMode::Honest);
            assert_eq!(wit1.violations, 0);
            let (b1_proof, b1_prove_timing) = prove_cpu_with_shape_v3(&tables, &shape, &wit1);

            SharedV3N64Fixture {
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
    fn test_stage_b_v3_real_stage_a_prove_and_verify_cpu_n64() {
        let fx = shared_v3_n64();
        let st = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let g = &fx.shape.geometry;
        println!(
            "[V3 N=64] build={:.1}ms dense_words={} ({:.2}M) dense_m={} committed_words={} ops={} nu={}",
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
        let vprep = rebuild_verifier_circuit_v3(&fx.tables, &st).unwrap();
        let rebuild_ms = t_reb.elapsed().as_secs_f64() * 1e3;
        assert_eq!(vprep.counts, fx.shape.counts, "v3 verifier rebuild: counts differ");
        assert_eq!(
            fx.b1_proof.public_values,
            fx.shape
                .extract_public_values_v3(&st, fx.b1_proof.v2_pub_bindings.as_ref().unwrap())
                .unwrap(),
            "v3 public values differ"
        );
        assert_eq!(vprep.trace.fixed_public, fx.shape.fixed_public, "v3 fixed publics differ");
        assert_eq!(vprep.circuit.wires(), fx.shape.circuit.wires(), "v3 wiring differs");
        drop(vprep);

        let (_, v_timing) = verify_stage_b_v3(&fx.tables, &st, &fx.b1_proof)
            .expect("honest v3 Stage-B proof must verify via verify_stage_b_v3");
        let flock_verify_ns = v_timing.flock_verify_ns;
        let (_, shape_verify_ns) = verify_with_shape_v3(&fx.tables, &fx.shape, &st, &fx.b1_proof)
            .expect("honest v3 Stage-B verify_with_shape_v3 must verify");

        let cat_shape = StageBCompiledShape::compile_v3_from_catalog(
            &fx.tables,
            &fx.pp,
            &fx.matrices,
            &fx.prover.verifier_setup,
            64,
        );
        assert_eq!(cat_shape.counts, fx.shape.counts, "catalog shape v3 counts differ");
        assert_eq!(
            cat_shape.fixed_public, fx.shape.fixed_public,
            "catalog shape v3 fixed_public differ"
        );
        assert_eq!(
            cat_shape.circuit.wires(),
            fx.shape.circuit.wires(),
            "catalog shape v3 wiring differs"
        );
        assert_eq!(cat_shape.geometry.dense_words, fx.shape.geometry.dense_words);
        assert_eq!(cat_shape.geometry.dense_m, fx.shape.geometry.dense_m);
        verify_with_shape_v3(&fx.tables, &cat_shape, &st, &fx.b1_proof)
            .expect("catalog-compiled v3 shape must verify honest Stage-B proof!");

        println!(
            "[V3 N=64] prove={:.1}ms (pack {:.1}ms) verify: rebuild={rebuild_ms:.1}ms flock={:.1}ms shape={:.1}ms",
            fx.b1_prove_timing.prove_ns as f64 / 1e6,
            fx.b1_prove_timing.pack_ns as f64 / 1e6,
            flock_verify_ns as f64 / 1e6,
            shape_verify_ns as f64 / 1e6,
        );
    }

    #[test]
    fn test_stage_b_v3_batch_invariant_shape_reuse_cpu_n64() {
        let fx = shared_v3_n64();
        let st1 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        let full2 = build_stage_b_v3_trace(&st2, BuildMode::Honest);
        assert_eq!(full2.violations, 0);
        assert_eq!(full2.counts_for(&fx.tables), fx.shape.counts, "v3 row counts diverged!");
        assert_eq!(full2.fixed_public, fx.shape.fixed_public, "v3 fixed_public diverged!");
        assert_eq!(full2.wire_classes.len(), fx.b1_wire_classes_len, "v3 wire_classes len diverged!");
        assert_eq!(
            hash_wire_classes(&full2.wire_classes),
            fx.b1_wire_classes_digest,
            "v3 wire_classes diverged between B1 and B2!"
        );

        let wit2 = build_stage_b_v3_witness_only(&st2, BuildMode::Honest);
        assert_eq!(wit2.violations, 0);
        assert_eq!(wit2.raw_counts(), full2.raw_counts());
        assert_eq!(wit2.public_values, full2.public_values);
        assert_eq!(
            fx.shape
                .extract_public_values_v3(&st2, wit2.v2_pub_bindings.as_ref().unwrap())
                .unwrap(),
            wit2.public_values
        );
        drop(full2);

        let (proof2, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape_v3(&fx.tables, &fx.shape, &wit2)
        };
        verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &fx.b1_proof).expect("B1 V3 must verify");
        verify_with_shape_v3(&fx.tables, &fx.shape, &st2, &proof2).expect("B2 V3 must verify");

        // Cross-batch rejection with shared shape!
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err());
        assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &proof2).is_err());
    }

    #[test]
    fn test_stage_b_v3_fault_injection_all_attacks_rejected() {
        let fx = shared_v3_n64();
        let st1 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b1);
        let st2 = st_v3(&fx.prover, &fx.pp, &fx.matrices, &fx.b2);

        verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
            .expect("honest V3 must verify");

        // 1. Cross-batch mismatch
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st2, &fx.b1_proof).is_err(),
            "cross-batch V3 B1 proof verified against B2 statement!"
        );

        // 2. 1-bit flip in batch public input `pubs[5].fee` -> REJECT
        let mut bad_pubs = fx.b1.pubs.clone();
        bad_pubs[5].fee ^= 1;
        let st_bad_pub = StageBStatementV3 { pubs: &bad_pubs, ..st1 };
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st_bad_pub, &fx.b1_proof).is_err(),
            "1-bit flipped V3 pub_i accepted!"
        );

        // 2b. 1-bit flip in `digests[4].out_cm0_ajtai[0]` -> REJECT
        let mut bad_digests = fx.b1.digests.clone();
        bad_digests[4].out_cm0_ajtai[0] = bad_digests[4].out_cm0_ajtai[0] + Fp64::from_u64(1);
        let st_bad_dig = StageBStatementV3 { digests: &bad_digests, ..st1 };
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st_bad_dig, &fx.b1_proof).is_err(),
            "tampered V3 SpendPublicDigests accepted!"
        );

        // 2c. Tampered `v2_pub_bindings` in proof bundle -> REJECT
        let mut bad_bindings = fx
            .b1_proof
            .v2_pub_bindings
            .clone()
            .expect("pub bindings present");
        bad_bindings.ccs_fee_binding.pub_fee_val.c0 ^= 1;
        assert!(
            fx.shape
                .extract_public_values_v3(&st1, &bad_bindings)
                .is_err(),
            "tampered V3 pub_bindings accepted!"
        );

        // 2d. Mutated `nv_g`, `nv_v`, and `protocol_version` on `StageAPublicInputsV3` -> REJECT cleanly
        {
            let mut bad_nv_g = fx.b1.bundle.public_inputs.clone();
            bad_nv_g.nv_g ^= 1;
            let st_nv_g = StageBStatementV3 { stage_a_pub: &bad_nv_g, ..st1 };
            assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st_nv_g, &fx.b1_proof).is_err());
            assert!(verify_stage_b_v3(&fx.tables, &st_nv_g, &fx.b1_proof).is_err());
            assert!(build_stage_b_v3_witness_only(&st_nv_g, BuildMode::Lenient).violations > 0);

            let mut bad_nv_v = fx.b1.bundle.public_inputs.clone();
            bad_nv_v.nv_v ^= 1;
            let st_nv_v = StageBStatementV3 { stage_a_pub: &bad_nv_v, ..st1 };
            assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st_nv_v, &fx.b1_proof).is_err());
            assert!(verify_stage_b_v3(&fx.tables, &st_nv_v, &fx.b1_proof).is_err());
            assert!(build_stage_b_v3_witness_only(&st_nv_v, BuildMode::Lenient).violations > 0);

            let mut bad_ver = fx.b1.bundle.public_inputs.clone();
            bad_ver.protocol_version = 2;
            let st_ver = StageBStatementV3 { stage_a_pub: &bad_ver, ..st1 };
            assert!(verify_with_shape_v3(&fx.tables, &fx.shape, &st_ver, &fx.b1_proof).is_err());
            assert!(verify_stage_b_v3(&fx.tables, &st_ver, &fx.b1_proof).is_err());
            assert!(build_stage_b_v3_witness_only(&st_ver, BuildMode::Lenient).violations > 0);
        }

        // 3. Forged lift coeff `c'_0` -> REJECT
        let mut forged_lift_proof = fx.b1.bundle.proof.clone();
        forged_lift_proof.embedded_transcript[0] ^= 1;
        let st_forged_lift = StageBStatementV3 {
            stage_a_proof: &forged_lift_proof,
            ..st1
        };
        let tr_lift = build_stage_b_v3_witness_only(&st_forged_lift, BuildMode::Lenient);
        assert!(tr_lift.violations > 0, "forged V3 lift coeff must violate circuit");
        let (b_lift, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape_v3(&fx.tables, &fx.shape, &tr_lift)
        };
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &b_lift).is_err(),
            "forged V3 lift coeff proof accepted!"
        );

        // 4. Forged Keccak-GKR round -> REJECT
        let mut forged_gkr_proof = fx.b1.bundle.proof.clone();
        forged_gkr_proof.statement_proof.gkr_messages[10] += fluxe_keccak_gkr::F::ONE;
        let st_forged_gkr = StageBStatementV3 {
            stage_a_proof: &forged_gkr_proof,
            ..st1
        };
        let tr_gkr = build_stage_b_v3_witness_only(&st_forged_gkr, BuildMode::Lenient);
        assert!(tr_gkr.violations > 0, "forged V3 Keccak-GKR must violate circuit");
        let (b_gkr, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape_v3(&fx.tables, &fx.shape, &tr_gkr)
        };
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &b_gkr).is_err(),
            "forged V3 Keccak-GKR proof accepted!"
        );

        // 5. Forged Stage-A Akita PCS byte -> REJECT
        let mut forged_pcs_proof = fx.b1.bundle.proof.clone();
        let pcs_pos = forged_pcs_proof.statement_proof_bytes + 32;
        forged_pcs_proof.embedded_transcript[pcs_pos] ^= 1;
        let st_forged_pcs = StageBStatementV3 {
            stage_a_proof: &forged_pcs_proof,
            ..st1
        };
        let tr_pcs = build_stage_b_v3_witness_only(&st_forged_pcs, BuildMode::Lenient);
        assert!(tr_pcs.violations > 0, "forged V3 Stage-A PCS must violate circuit");
        let (b_pcs, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape_v3(&fx.tables, &fx.shape, &tr_pcs)
        };
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st1, &b_pcs).is_err(),
            "forged V3 Stage-A PCS proof accepted!"
        );

        // 6. Attack 13: zero-witness forged-pub_i slot bypassing sanitize -> REJECT in Stage-B!
        let mut forged_slots: Vec<V3ClientSlotWitness> = (0..64)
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
        forged_slots[0] = V3ClientSlotWitness::build_attack13_zero_witness_forged_slot(
            &fx.pp,
            &fx.matrices,
            forged_pub,
            &fx.real_spend_slot,
        );
        let forged_wit = V3BatchWitness::pack(&fx.pp, forged_slots).expect("pack Attack 13 V3 batch");
        let forged_pubs = forged_wit.meta.pubs.clone();
        let forged_digs = forged_wit.digests().to_vec();
        let forged_bundle = fx
            .prover
            .prove_witness_v3(&fx.pp, &fx.matrices, &forged_wit)
            .expect("Stage-A V3 prove on Attack 13 forged batch");
        let st_atk13 = StageBStatementV3 {
            pp: &fx.pp,
            matrices: &fx.matrices,
            verifier_setup: &fx.prover.verifier_setup,
            stage_a_pub: &forged_bundle.public_inputs,
            stage_a_proof: &forged_bundle.proof,
            pubs: &forged_pubs,
            digests: &forged_digs,
        };
        let tr_atk13 = build_stage_b_v3_witness_only(&st_atk13, BuildMode::Lenient);
        assert!(
            tr_atk13.violations > 0,
            "Attack 13 zero-witness forged-pub_i V3 slot MUST violate Stage-B circuit!"
        );
        let (b_atk13, _) = {
            let _guard = fx.prove_lock.lock().unwrap_or_else(|e| e.into_inner());
            prove_cpu_with_shape_v3(&fx.tables, &fx.shape, &tr_atk13)
        };
        assert!(
            verify_with_shape_v3(&fx.tables, &fx.shape, &st_atk13, &b_atk13).is_err(),
            "Attack 13 zero-witness forged-pub_i V3 proof was accepted by Stage-B verifier!"
        );
    }
}
