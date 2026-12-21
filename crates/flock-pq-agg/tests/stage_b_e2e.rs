//! Stage-B end-to-end tests with REAL Stage-A Akita proofs (no synthetic transcripts):
//! honest prove/verify (verifier rebuilds the circuit + public values from the public statement),
//! cross-system coupling fault injection, the v1.1 WBIND attack regression, and the N = 65,536
//! geometry report.

use flock_pq_agg::backend::{
    PreparedStageB, StageBVerifyError, prove_cpu, rebuild_verifier_circuit, verify_stage_b,
};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, build_stage_b_trace, compute_batch_digest,
    slot_from_w_words, stage_a_session,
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
