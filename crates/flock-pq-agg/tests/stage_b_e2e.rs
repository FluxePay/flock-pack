//! Stage-B end-to-end tests with REAL Stage-A Akita proofs (no synthetic transcripts):
//! honest prove/verify (verifier rebuilds the circuit + public values from the public statement),
//! cross-system coupling fault injection, the v1.1 WBIND attack regression, and the N = 65,536
//! geometry report.

use flock_pq_agg::backend::{
    PreparedStageB, StageBCompiledShape, StageBVerifyError, prove_cpu, prove_cpu_with_shape,
    rebuild_verifier_circuit, verify_stage_b, verify_with_shape,
};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, build_stage_b_trace, build_stage_b_witness_only,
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
use std::time::Instant;

struct Batch {
    bundle: StageABundle,
    slots: Vec<SlotInput>,
    digest: [u8; 32],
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

/// Stage A for one batch, with the v1.1 WBIND session `"FLUXE-PQ-WBIND-V1" || N || D(W)`.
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
fn test_stage_b_real_stage_a_prove_and_verify_cpu_n64() {
    let n = 64;
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let b1 = prove_stage_a(&prover, &matrices, n, 1);
    let st = statement(&prover, &matrices, &b1);

    let t = Instant::now();
    let trace = build_stage_b_trace(&b1.slots, &st, BuildMode::Honest);
    assert_eq!(trace.violations, 0);
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    let prepared = PreparedStageB::compile(&tables, trace);
    let g = &prepared.geometry;
    println!(
        "[N={n}] build={build_ms:.1}ms dense_words={} dense_m={} ops={} nu={}",
        g.dense_words,
        g.dense_m,
        g.operations,
        prepared.registry.nu()
    );
    for tg in &g.tables {
        if tg.rows > 0 {
            println!("  {:24} rows={:9} useful_bits={:7}", tg.kind, tg.rows, tg.useful_bits);
        }
    }

    // Verifier-side rebuild must reproduce exactly the prover's circuit shape & public values.
    {
        let vprep = rebuild_verifier_circuit(&tables, &st).unwrap();
        assert_eq!(vprep.counts, prepared.counts, "verifier rebuild: table counts differ");
        assert_eq!(vprep.trace.public_values, prepared.trace.public_values, "public values differ");
        assert_eq!(vprep.trace.fixed_public, prepared.trace.fixed_public, "fixed publics differ");
        assert_eq!(vprep.circuit.wires(), prepared.circuit.wires(), "copy-constraint wiring differs");
    }

    let (bundle, timing) = prove_cpu(&tables, &prepared);
    drop(prepared);
    let (_, vt) = verify_stage_b(&tables, &st, &bundle).expect("honest Stage-B proof must verify");
    println!(
        "[N={n}] prove={:.1}ms (pack {:.1}ms) verify: rebuild={:.1}ms flock={:.1}ms",
        timing.prove_ns as f64 / 1e6,
        timing.pack_ns as f64 / 1e6,
        vt.rebuild_ns as f64 / 1e6,
        vt.flock_verify_ns as f64 / 1e6
    );
}

#[test]
fn test_cross_system_coupling_fault_injection() {
    let n = 64;
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let b1 = prove_stage_a(&prover, &matrices, n, 0xB1);
    let b2 = prove_stage_a(&prover, &matrices, n, 0xB2);
    assert_ne!(b1.bundle.public_inputs.hat_w_1, b2.bundle.public_inputs.hat_w_1);
    let st1 = statement(&prover, &matrices, &b1);
    let st2 = statement(&prover, &matrices, &b2);

    // 1. Honest B1 proof verifies.
    let (bundle_b1, _) = {
        let prep_b1 = PreparedStageB::compile(&tables, build_stage_b_trace(&b1.slots, &st1, BuildMode::Honest));
        prove_cpu(&tables, &prep_b1)
    };
    verify_stage_b(&tables, &st1, &bundle_b1).expect("honest B1 must verify");

    // 2. Valid Stage-A proof of B1 + valid BLAKE3 transcripts (slots) of B2: a cheating prover
    //    builds the Stage-B witness anyway (Lenient: no panic) and proves; verifier MUST reject.
    let trace_mixed = build_stage_b_trace(&b2.slots, &st1, BuildMode::Lenient);
    assert!(trace_mixed.violations > 0, "mixed witness must violate the coupling");
    println!(
        "[mixed] violations={} first={:?}",
        trace_mixed.violations, trace_mixed.first_violation
    );
    let (bundle_mixed, _) = {
        let prep_mixed = PreparedStageB::compile(&tables, trace_mixed);
        prove_cpu(&tables, &prep_mixed)
    };
    let r = verify_stage_b(&tables, &st1, &bundle_mixed);
    assert!(r.is_err(), "B1 Stage-A + B2 slots passed Stage-B verification!");
    println!("[mixed] rejected: {:?}", r.err().unwrap());

    // 3. B1's honest proof checked against B2's statement must be rejected.
    assert!(verify_stage_b(&tables, &st2, &bundle_b1).is_err(), "B1 proof verified against B2 statement");

    // 4. Tampered Stage-A public claim ŷ1 (verifier recomputes ζ / public values itself).
    let mut pub_t = b1.bundle.public_inputs.clone();
    pub_t.hat_w_1.c0 += pq_ring::Fp64::from_u64(1);
    let st_t = StageBStatement {
        stage_a_pub: &pub_t,
        ..statement(&prover, &matrices, &b1)
    };
    assert!(verify_stage_b(&tables, &st_t, &bundle_b1).is_err(), "tampered ŷ1 accepted");

    // 5. Tampered Stage-A commitment byte.
    let mut pub_c = b1.bundle.public_inputs.clone();
    let last = pub_c.commitment_bytes.len() - 1;
    pub_c.commitment_bytes[last / 2] ^= 1;
    let st_c = StageBStatement {
        stage_a_pub: &pub_c,
        ..statement(&prover, &matrices, &b1)
    };
    assert!(verify_stage_b(&tables, &st_c, &bundle_b1).is_err(), "tampered commitment accepted");
}

/// v1.1 WBIND regression: a Stage-B witness W' != W_C (one slot's pub_i changed, c_i recomputed
/// so the client BLAKE3 FS check still passes) must be rejected, both when the prover keeps the
/// honest public D (chain mismatch) and when it claims D' = D(W') (Stage A was proven under D, so
/// the verifier's in-circuit re-derivation of ζ from D' diverges).
#[test]
fn test_wbind_attack_modified_pub_rejected() {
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

    // (a) keep the honest public D: the WBIND chain over W' != D.
    let tr_a = build_stage_b_trace(&forged, &st1, BuildMode::Lenient);
    assert!(tr_a.violations > 0);
    let (bundle_a, _) = {
        let prep_a = PreparedStageB::compile(&tables, tr_a);
        prove_cpu(&tables, &prep_a)
    };
    assert!(verify_stage_b(&tables, &st1, &bundle_a).is_err(), "W' with honest D accepted");

    // (b) claim D' = D(W'): the verifier rebuilds with D' (session/ζ re-derived in-circuit);
    //     the Stage-A proof was made under D, so it must be rejected (either the rebuild detects
    //     an inconsistent statement or the Flock proof fails).
    let st_b = StageBStatement {
        batch_digest: d_forged,
        ..statement(&prover, &matrices, &b1)
    };
    match verify_stage_b(&tables, &st_b, &bundle_a) {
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
    let n = 64;
    let tables = PqTables::new();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let matrices = BatchPublicMatrices::from_seed([0x17u8; 32]);

    let c1 = synth_client_slots(&matrices, n, 0x101);
    let c2 = synth_client_slots(&matrices, n, 0x202);
    let w1 = BatchWitnessData::pack(&c1, DEFAULT_BZ_SQ).unwrap();
    let w2 = BatchWitnessData::pack(&c2, DEFAULT_BZ_SQ).unwrap();
    let slots1: Vec<SlotInput> = w1.w_words.par_iter().map(slot_from_w_words).collect();
    let slots2: Vec<SlotInput> = w2.w_words.par_iter().map(slot_from_w_words).collect();
    let d1 = compute_batch_digest(&slots1);
    let d2 = compute_batch_digest(&slots2);
    assert_eq!(d1, compute_batch_digest_from_client_slots(&c1));
    assert_eq!(d2, compute_batch_digest_from_client_slots(&c2));
    assert_ne!(d1, d2);

    let b1 = Batch {
        bundle: prover
            .prove_witness(&matrices, &w1, &stage_a_session(n, &d1))
            .unwrap(),
        slots: slots1,
        digest: d1,
    };
    let b2 = Batch {
        bundle: prover
            .prove_witness(&matrices, &w2, &stage_a_session(n, &d2))
            .unwrap(),
        slots: slots2,
        digest: d2,
    };
    let st1 = statement(&prover, &matrices, &b1);
    let st2 = statement(&prover, &matrices, &b2);

    // 1. Assert full compiled circuits for B1 and B2 are 100% IDENTICAL!
    let full1 = build_stage_b_trace(&b1.slots, &st1, BuildMode::Honest);
    let full2 = build_stage_b_trace(&b2.slots, &st2, BuildMode::Honest);
    assert_eq!(full1.raw_counts(), full2.raw_counts(), "batch-invariant row counts diverged!");
    assert_eq!(full1.fixed_public, full2.fixed_public, "batch-invariant fixed_public diverged!");
    assert_eq!(full1.wire_classes.len(), full2.wire_classes.len(), "wire_classes len diverged!");
    let prep1 = PreparedStageB::compile(&tables, full1);
    let prep2 = PreparedStageB::compile(&tables, full2);
    assert_eq!(prep1.circuit.wires(), prep2.circuit.wires(), "compiled circuit wiring diverged between B1 and B2!");
    assert_eq!(prep1.circuit.digest(), prep2.circuit.digest(), "circuit digest diverged between B1 and B2!");

    // 2. Assert witness-only builder is bit-identical to full builder for B2
    let wit2 = build_stage_b_witness_only(&b2.slots, &st2, BuildMode::Honest);
    assert_eq!(wit2.violations, 0);
    assert_eq!(wit2.raw_counts(), prep2.trace.raw_counts());
    assert_eq!(wit2.public_values, prep2.trace.public_values);
    assert_eq!(wit2.blake3_rows.len(), prep2.trace.blake3_rows.len());
    for (i, (a, b)) in wit2.blake3_rows.iter().zip(&prep2.trace.blake3_rows).enumerate() {
        assert_eq!((a.cv, a.m, a.counter, a.block_len, a.flags), (b.cv, b.m, b.counter, b.block_len, b.flags), "blake3 row {i}");
    }
    for (i, (a, b)) in wit2.slot_dot_rows.iter().zip(&prep2.trace.slot_dot_rows).enumerate() {
        assert_eq!((a.chunk, a.w, a.acc_in), (b.chunk, b.w, b.acc_in), "slot_dot row {i}");
    }
    drop(prep2);

    // 3. Compile ONE shape from B1, prove & verify BOTH B1 and B2 with zero recompilation!
    let shape = StageBCompiledShape::from_prepared(prep1);
    assert_eq!(shape.extract_public_values(&st1).unwrap(), build_stage_b_witness_only(&b1.slots, &st1, BuildMode::Honest).public_values);
    assert_eq!(shape.extract_public_values(&st2).unwrap(), wit2.public_values);

    let wit1 = build_stage_b_witness_only(&b1.slots, &st1, BuildMode::Honest);
    let (proof1, _) = prove_cpu_with_shape(&tables, &shape, &wit1);
    let (proof2, _) = prove_cpu_with_shape(&tables, &shape, &wit2);

    let (_, v1_ns) = verify_with_shape(&tables, &shape, &st1, &proof1).expect("B1 must verify with shared shape");
    let (_, v2_ns) = verify_with_shape(&tables, &shape, &st2, &proof2).expect("B2 must verify with shared shape");
    println!(
        "[shape-reuse N=64] B1 verify={:.1}ms | B2 verify={:.1}ms (0.0ms rebuild!)",
        v1_ns as f64 / 1e6,
        v2_ns as f64 / 1e6
    );

    // 4. Cross-batch rejection still holds with shared shape!
    assert!(verify_with_shape(&tables, &shape, &st2, &proof1).is_err(), "B1 proof verified against B2 statement!");
    assert!(verify_with_shape(&tables, &shape, &st1, &proof2).is_err(), "B2 proof verified against B1 statement!");
}
