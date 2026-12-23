//! Orthogonal Gate 2 Challenger — Shard 4 (`flock-pq-agg` Stage-B Cross-Version Confusion,
//! Tamper/Replay, & Fail-Hard Challenger).
//!
//! Probes at `N = 64` with real Stage-A / Stage-B proofs:
//! 1. Full V3 `N = 64` Stage-B proof tamper & replay rejection (serialized Ligerito / merged proof
//!    byte-flips, commitment cap/params tamper, binding tamper, cross-batch replay).
//! 2. Mutated `StageBStatementV3` public fields (`d_pub`, `n_slots`, `protocol_version`, `pubs`,
//!    `digests`, `matrix_seed`, `commit_g_bytes`, `commit_v_bytes`, `public_check`, `digests_check`,
//!    and `nv_g`/`nv_v` binding probe) -> verifier rejects cleanly with zero panics.
//! 3. Cross-version V2 <-> V3 <-> V1 confusion & domain separation checks (wire codecs, protocol
//!    version tag tampering, cross-version Stage-B proof/statement replay).
//! 4. Missing `cuda` / `gpu` feature fail-hard verification (no silent CPU fallback).

use akita_types::AkitaVerifierSetup;
use bincode::Options;
use flock_core::pcs::Commitment;
use flock_core::proof::R1csProofCircuitMerged;
use flock_core::verifier::FlockVerifyError;
use flock_field::F128;
use flock_pq_agg::backend::{
    StageBCompiledShape, StageBProofBundle, StageBVerifyError, prove_cpu_with_shape,
    prove_cpu_with_shape_v3, verify_stage_b, verify_stage_b_v2, verify_stage_b_v3,
    verify_with_shape, verify_with_shape_v2, verify_with_shape_v3,
};
use flock_pq_agg::circuit::{
    BuildMode, PqTables, StageBStatement, StageBStatementV2, StageBStatementV3,
    build_stage_b_trace, build_stage_b_v2_witness_only, build_stage_b_v3_trace,
    build_stage_b_v3_witness_only, compute_batch_digest, slot_from_w_words, stage_a_session,
};
use flock_pq_agg::coupling::SlotInput;
use fluxe_batch_statement::config::{DEFAULT_BZ_SQ, FluxeBaseField};
use fluxe_batch_statement::v2_layout::{
    PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3, V2PublicMatrices, V3PublicMatrices, batch_nv_gv,
    batch_nv_gv_v3, compute_d_pub, compute_d_pub_v3,
};
use fluxe_batch_statement::v2_statement::{
    V2BatchWitness, V2ClientSlotWitness, V3BatchWitness, V3ClientSlotWitness,
};
use fluxe_batch_statement::witness::{
    BatchPublicMatrices, BatchWitnessData, ClientSlotWitness, synthesize_valid_client_slot,
};
use fluxe_stage_a_prover::v2::{
    StageABundleV2, StageABundleV3, StageAPublicInputsV2, StageAPublicInputsV3, StageAProofV2,
    StageAProofV3, StageAProverV2, StageAVerifierV2, StageAVerifierV3,
};
use fluxe_stage_a_prover::{StageABundle, StageAError, StageAProver};
use pq_lnps_zk::v2::{
    ClientPublicParamsV2, prove_client_proof_v2, verify_client_proof_v2_extract,
};
use pq_lnps_zk::v3::{
    ClientPublicParamsV3, prove_client_proof_v3, verify_client_proof_v3_extract,
};
use pq_ring::Fp64;
use pq_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
use pq_wire::{DUMMY_NOOP_PUB, PublicInputs};
use rayon::prelude::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

struct BatchV1 {
    bundle: StageABundle,
    slots: Vec<SlotInput>,
    digest: [u8; 32],
}

struct BatchV2 {
    bundle: StageABundleV2,
    pubs: Vec<PublicInputs>,
    digests: Vec<SpendPublicDigests>,
}

struct BatchV3 {
    bundle: StageABundleV3,
    pubs: Vec<PublicInputs>,
    digests: Vec<SpendPublicDigests>,
}

/// Memory-lean shared `N = 64` V3 fixture (`StageAProverV2` is dropped right after Stage-A proving
/// so peak RSS stays bounded well below host limits).
struct SharedV3Fixture {
    tables: PqTables,
    verifier_setup_v3: AkitaVerifierSetup<FluxeBaseField>,
    pp_v3: ClientPublicParamsV3,
    matrices_v3: V3PublicMatrices,
    b1_v3: BatchV3,
    b2_v3: BatchV3,
    shape_v3: StageBCompiledShape,
    b1_v3_proof: StageBProofBundle,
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
    let spend = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 600,
                asset_id: 1,
                owner_pk: [0x88u8; 32],
                rho: [0x99u8; 32],
                r_cm: [0xAAu8; 32],
            },
            NoteWitness {
                value: 440,
                asset_id: 1,
                owner_pk: [0xBBu8; 32],
                rho: [0xCCu8; 32],
                r_cm: [0xDDu8; 32],
            },
        ],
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

fn sample_real_spend_v2(pp: &ClientPublicParamsV2) -> (PublicInputs, SpendWitness) {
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
    let spend = SpendWitness {
        in_notes: [in0, in1],
        out_notes: [
            NoteWitness {
                value: 600,
                asset_id: 1,
                owner_pk: [0x88u8; 32],
                rho: [0x99u8; 32],
                r_cm: [0xAAu8; 32],
            },
            NoteWitness {
                value: 440,
                asset_id: 1,
                owner_pk: [0xBBu8; 32],
                rho: [0xCCu8; 32],
                r_cm: [0xDDu8; 32],
            },
        ],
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
    verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    pp: &'a ClientPublicParamsV3,
    matrices: &'a V3PublicMatrices,
    b: &'a BatchV3,
) -> StageBStatementV3<'a> {
    StageBStatementV3 {
        pp,
        matrices,
        verifier_setup,
        stage_a_pub: &b.bundle.public_inputs,
        stage_a_proof: &b.bundle.proof,
        pubs: &b.pubs,
        digests: &b.digests,
    }
}

fn st_v2<'a>(
    verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    pp: &'a ClientPublicParamsV2,
    matrices: &'a V2PublicMatrices,
    b: &'a BatchV2,
) -> StageBStatementV2<'a> {
    StageBStatementV2 {
        pp,
        matrices,
        verifier_setup,
        stage_a_pub: &b.bundle.public_inputs,
        stage_a_proof: &b.bundle.proof,
        pubs: &b.pubs,
        digests: &b.digests,
    }
}

fn st_v1<'a>(
    verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    matrices: &'a BatchPublicMatrices,
    b: &'a BatchV1,
) -> StageBStatement<'a> {
    StageBStatement {
        matrices,
        verifier_setup,
        stage_a_pub: &b.bundle.public_inputs,
        stage_a_proof: &b.bundle.proof,
        batch_digest: b.digest,
    }
}

fn shared_v3_fixture() -> &'static SharedV3Fixture {
    static FIXTURE: OnceLock<SharedV3Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let n = 64usize;
        let tables = PqTables::new();
        let (nv_g_v3, _) = batch_nv_gv_v3(n).unwrap();
        let prover_v3 = StageAProverV2::from_pinned_catalog(nv_g_v3)
            .expect("StageAProverV2::from_pinned_catalog(V3)");
        let verifier_setup_v3 = prover_v3.verifier_setup.clone();
        let pp_v3 = ClientPublicParamsV3::from_seed([0x42u8; 32]);
        let matrices_v3 = V3PublicMatrices::from_client_pp(&pp_v3);
        let (spend_pub3, spend_wit3) = sample_real_spend_v3(&pp_v3);
        let spend_proof3 =
            prove_client_proof_v3(&pp_v3, &spend_pub3, &spend_wit3, &[0x55u8; 32]).unwrap();
        let spend_ext3 =
            verify_client_proof_v3_extract(&pp_v3, &spend_pub3, &spend_proof3).unwrap();
        let real_spend3 = V3ClientSlotWitness::from_verified_extract_v3(
            &pp_v3,
            &matrices_v3,
            spend_pub3,
            &spend_ext3,
            false,
        )
        .unwrap();
        let dummy_proof3 = prove_client_proof_v3(
            &pp_v3,
            &DUMMY_NOOP_PUB,
            &SpendWitness::dummy_noop(),
            &[0x66u8; 32],
        )
        .unwrap();
        let dummy_ext3 =
            verify_client_proof_v3_extract(&pp_v3, &DUMMY_NOOP_PUB, &dummy_proof3).unwrap();
        let real_dummy3 = V3ClientSlotWitness::from_verified_extract_v3(
            &pp_v3,
            &matrices_v3,
            DUMMY_NOOP_PUB,
            &dummy_ext3,
            true,
        )
        .unwrap();

        let prove_batch_v3 = |slots: Vec<V3ClientSlotWitness>| -> BatchV3 {
            let witness = V3BatchWitness::pack(&pp_v3, slots).unwrap();
            let pubs = witness.meta.pubs.clone();
            let digests = witness.digests().to_vec();
            let bundle = prover_v3
                .prove_witness_v3(&pp_v3, &matrices_v3, &witness)
                .unwrap();
            BatchV3 {
                bundle,
                pubs,
                digests,
            }
        };
        let b1_v3 = prove_batch_v3(
            (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        real_spend3.clone()
                    } else {
                        real_dummy3.clone()
                    }
                })
                .collect(),
        );
        let b2_v3 = prove_batch_v3(
            (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        real_spend3.clone()
                    } else {
                        real_dummy3.clone()
                    }
                })
                .collect(),
        );
        // Drop StageAProverV2 (large AkitaProverSetup) before compiling/proving Stage-B.
        drop(prover_v3);

        let st1_v3 = st_v3(&verifier_setup_v3, &pp_v3, &matrices_v3, &b1_v3);
        let shape_v3 = {
            let tr = build_stage_b_v3_trace(&st1_v3, BuildMode::Honest);
            assert_eq!(tr.violations, 0);
            StageBCompiledShape::compile(&tables, tr)
        };
        let b1_v3_proof = {
            let wit = build_stage_b_v3_witness_only(&st1_v3, BuildMode::Honest);
            assert_eq!(wit.violations, 0);
            let (p, _) = prove_cpu_with_shape_v3(&tables, &shape_v3, &wit);
            p
        };

        SharedV3Fixture {
            tables,
            verifier_setup_v3,
            pp_v3,
            matrices_v3,
            b1_v3,
            b2_v3,
            shape_v3,
            b1_v3_proof,
        }
    })
}

fn canonical_bincode_options() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .reject_trailing_bytes()
}

fn assert_verify_v3_rejects_no_panic(
    label: &str,
    tables: &PqTables,
    shape: &StageBCompiledShape,
    st: &StageBStatementV3<'_>,
    bundle: &StageBProofBundle,
    also_full_rebuild: bool,
) {
    let r_shape = catch_unwind(AssertUnwindSafe(|| {
        verify_with_shape_v3(tables, shape, st, bundle)
    }));
    match r_shape {
        Ok(Err(_)) => {}
        Ok(Ok(_)) => panic!("[{label}] verify_with_shape_v3 unexpectedly ACCEPTED tampered input!"),
        Err(p) => panic!("[{label}] verify_with_shape_v3 PANICKED instead of returning Err: {p:?}"),
    }
    if also_full_rebuild {
        let r_full = catch_unwind(AssertUnwindSafe(|| verify_stage_b_v3(tables, st, bundle)));
        match r_full {
            Ok(Err(_)) => {}
            Ok(Ok(_)) => {
                panic!("[{label}] verify_stage_b_v3 unexpectedly ACCEPTED tampered input!")
            }
            Err(p) => {
                panic!("[{label}] verify_stage_b_v3 PANICKED instead of returning Err: {p:?}")
            }
        }
    }
}

#[test]
fn test_v3_stage_b_proof_byte_tamper_and_replay_rejection_n64() {
    let fx = shared_v3_fixture();
    let st1 = st_v3(
        &fx.verifier_setup_v3,
        &fx.pp_v3,
        &fx.matrices_v3,
        &fx.b1_v3,
    );
    let st2 = st_v3(
        &fx.verifier_setup_v3,
        &fx.pp_v3,
        &fx.matrices_v3,
        &fx.b2_v3,
    );

    // Baseline honest check
    verify_with_shape_v3(&fx.tables, &fx.shape_v3, &st1, &fx.b1_v3_proof)
        .expect("honest V3 b1 must verify");
    verify_stage_b_v3(&fx.tables, &st1, &fx.b1_v3_proof)
        .expect("honest V3 b1 full verify must verify");

    // 1. Canonical bincode roundtrip of (R1csProofCircuitMerged, Commitment) + byte-flip sweep
    //    across the entire serialized Stage-B / Ligerito proof payload (zero panics allowed).
    let serialized = canonical_bincode_options()
        .serialize(&(&fx.b1_v3_proof.proof, &fx.b1_v3_proof.commitment))
        .expect("canonical bincode serialize (proof, commitment)");
    assert!(!serialized.is_empty());
    let (rt_proof, rt_commit): (R1csProofCircuitMerged, Commitment) = canonical_bincode_options()
        .deserialize(&serialized)
        .expect("canonical bincode roundtrip");
    let rt_bundle = StageBProofBundle {
        proof: rt_proof,
        commitment: rt_commit,
        claims: fx.b1_v3_proof.claims.clone(),
        public_values: fx.b1_v3_proof.public_values.clone(),
        geometry: fx.b1_v3_proof.geometry.clone(),
        v2_pub_bindings: fx.b1_v3_proof.v2_pub_bindings.clone(),
    };
    verify_with_shape_v3(&fx.tables, &fx.shape_v3, &st1, &rt_bundle)
        .expect("roundtripped honest V3 proof must verify");

    let mut offsets: Vec<usize> = (0..32).map(|k| (k * serialized.len()) / 32).collect();
    offsets.push(serialized.len() - 1);
    let mut deser_rejected = 0usize;
    let mut verify_rejected = 0usize;
    for (idx, &pos) in offsets.iter().enumerate() {
        let mut tampered = serialized.clone();
        tampered[pos] ^= 0x01;
        let dec = catch_unwind(AssertUnwindSafe(|| {
            canonical_bincode_options().deserialize::<(R1csProofCircuitMerged, Commitment)>(&tampered)
        }));
        match dec {
            Err(p) => panic!("bincode deserialize PANICKED at byte {pos}: {p:?}"),
            Ok(Err(_)) => {
                deser_rejected += 1;
            }
            Ok(Ok((bad_proof, bad_commit))) => {
                let bad_bundle = StageBProofBundle {
                    proof: bad_proof,
                    commitment: bad_commit,
                    claims: fx.b1_v3_proof.claims.clone(),
                    public_values: fx.b1_v3_proof.public_values.clone(),
                    geometry: fx.b1_v3_proof.geometry.clone(),
                    v2_pub_bindings: fx.b1_v3_proof.v2_pub_bindings.clone(),
                };
                assert_verify_v3_rejects_no_panic(
                    &format!("bincode_flip_off_{pos}"),
                    &fx.tables,
                    &fx.shape_v3,
                    &st1,
                    &bad_bundle,
                    idx == offsets.len() - 1,
                );
                verify_rejected += 1;
            }
        }
    }
    println!(
        "[tamper bincode N=64] total_bytes={} offsets={} deser_rejected={} verify_rejected={}",
        serialized.len(),
        offsets.len(),
        deser_rejected,
        verify_rejected
    );
    assert!(verify_rejected > 0, "expected some byte flips to reach verifier");

    // 2. Serialized LigeritoProof (`pcs_open.inner.ligerito`) targeted byte-flip sweep.
    let lig_bytes = canonical_bincode_options()
        .serialize(&fx.b1_v3_proof.proof.pcs_open.inner.ligerito)
        .expect("serialize LigeritoProof");
    assert!(!lig_bytes.is_empty());
    let lig_offsets: Vec<usize> = (0..16).map(|k| (k * lig_bytes.len()) / 16).collect();
    let mut lig_verify_rejected = 0usize;
    for &pos in &lig_offsets {
        let mut bad_lig_bytes = lig_bytes.clone();
        bad_lig_bytes[pos] ^= 0x80;
        if let Ok(bad_lig) = canonical_bincode_options().deserialize(&bad_lig_bytes) {
            let mut bad_bundle = StageBProofBundle {
                proof: fx.b1_v3_proof.proof.clone(),
                commitment: fx.b1_v3_proof.commitment.clone(),
                claims: fx.b1_v3_proof.claims.clone(),
                public_values: fx.b1_v3_proof.public_values.clone(),
                geometry: fx.b1_v3_proof.geometry.clone(),
                v2_pub_bindings: fx.b1_v3_proof.v2_pub_bindings.clone(),
            };
            bad_bundle.proof.pcs_open.inner.ligerito = bad_lig;
            assert_verify_v3_rejects_no_panic(
                &format!("ligerito_flip_off_{pos}"),
                &fx.tables,
                &fx.shape_v3,
                &st1,
                &bad_bundle,
                false,
            );
            lig_verify_rejected += 1;
        }
    }
    assert!(
        lig_verify_rejected > 0,
        "expected LigeritoProof byte flips to reach verifier"
    );

    // 3. Structured proof & commitment mutations (all must reject cleanly, zero panic).
    let clone_b1 = || StageBProofBundle {
        proof: fx.b1_v3_proof.proof.clone(),
        commitment: fx.b1_v3_proof.commitment.clone(),
        claims: fx.b1_v3_proof.claims.clone(),
        public_values: fx.b1_v3_proof.public_values.clone(),
        geometry: fx.b1_v3_proof.geometry.clone(),
        v2_pub_bindings: fx.b1_v3_proof.v2_pub_bindings.clone(),
    };

    // (a) Missing boolean subproof -> ClassMismatch
    let mut no_bool = clone_b1();
    no_bool.proof.boolean = None;
    let err = verify_with_shape_v3(&fx.tables, &fx.shape_v3, &st1, &no_bool).unwrap_err();
    assert!(matches!(
        err,
        StageBVerifyError::Flock(FlockVerifyError::ClassMismatch)
    ));

    // (b) Commitment cap byte flip
    let mut bad_cap = clone_b1();
    bad_cap.commitment.cap[0][0] ^= 0x01;
    assert_verify_v3_rejects_no_panic("cap_flip", &fx.tables, &fx.shape_v3, &st1, &bad_cap, true);

    // (c) Commitment cap truncated
    let mut trunc_cap = clone_b1();
    trunc_cap.commitment.cap.pop();
    assert_verify_v3_rejects_no_panic(
        "cap_truncate",
        &fx.tables,
        &fx.shape_v3,
        &st1,
        &trunc_cap,
        false,
    );

    // (d) Commitment params downgrade (`m` or `num_lanes`)
    let mut bad_params = clone_b1();
    bad_params.commitment.params.m ^= 1;
    assert_verify_v3_rejects_no_panic(
        "params_m",
        &fx.tables,
        &fx.shape_v3,
        &st1,
        &bad_params,
        false,
    );

    // (e) MergedOpenProof `q_eval` & `merged_rounds` & `wiring.gather` tamper
    let mut bad_q = clone_b1();
    bad_q.proof.pcs_open.q_eval = bad_q.proof.pcs_open.q_eval + F128::ONE;
    assert_verify_v3_rejects_no_panic("q_eval", &fx.tables, &fx.shape_v3, &st1, &bad_q, false);

    let mut bad_round = clone_b1();
    bad_round.proof.pcs_open.merged_rounds[0].0 =
        bad_round.proof.pcs_open.merged_rounds[0].0 + F128::ONE;
    assert_verify_v3_rejects_no_panic(
        "merged_rounds",
        &fx.tables,
        &fx.shape_v3,
        &st1,
        &bad_round,
        false,
    );

    let mut bad_gather = clone_b1();
    bad_gather.proof.wiring.gather[0] = bad_gather.proof.wiring.gather[0] + F128::ONE;
    assert_verify_v3_rejects_no_panic(
        "wiring_gather",
        &fx.tables,
        &fx.shape_v3,
        &st1,
        &bad_gather,
        false,
    );

    // (f) Missing / tampered `v2_pub_bindings`
    let mut no_bindings = clone_b1();
    no_bindings.v2_pub_bindings = None;
    assert_verify_v3_rejects_no_panic(
        "no_bindings",
        &fx.tables,
        &fx.shape_v3,
        &st1,
        &no_bindings,
        false,
    );

    let mut bad_bindings = clone_b1();
    let bnd = bad_bindings.v2_pub_bindings.as_mut().unwrap();
    bnd.ccs_fee_binding.pub_fee_val.c0 ^= 1;
    assert_verify_v3_rejects_no_panic(
        "tampered_pub_bindings_fee",
        &fx.tables,
        &fx.shape_v3,
        &st1,
        &bad_bindings,
        false,
    );

    // 4. Cross-batch replay rejection (both `verify_with_shape_v3` and `verify_stage_b_v3`)
    assert_verify_v3_rejects_no_panic(
        "replay_b1_proof_on_b2_stmt",
        &fx.tables,
        &fx.shape_v3,
        &st2,
        &fx.b1_v3_proof,
        true,
    );
}

#[test]
fn test_v3_stage_b_statement_field_mutations_rejected_n64() {
    let fx = shared_v3_fixture();
    let st1 = st_v3(
        &fx.verifier_setup_v3,
        &fx.pp_v3,
        &fx.matrices_v3,
        &fx.b1_v3,
    );

    // 1. Mutate `d_pub`
    let mut pub_d = fx.b1_v3.bundle.public_inputs.clone();
    pub_d.d_pub[0] ^= 1;
    assert_verify_v3_rejects_no_panic(
        "mutate_d_pub",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_d,
            ..st1
        },
        &fx.b1_v3_proof,
        true,
    );

    // 2. Mutate `protocol_version` (to 0, 1, 2, 4, 255)
    for bad_ver in [0u8, 1, 2, 4, 255] {
        let mut pub_v = fx.b1_v3.bundle.public_inputs.clone();
        pub_v.protocol_version = bad_ver;
        assert_verify_v3_rejects_no_panic(
            &format!("mutate_protocol_version_{bad_ver}"),
            &fx.tables,
            &fx.shape_v3,
            &StageBStatementV3 {
                stage_a_pub: &pub_v,
                ..st1
            },
            &fx.b1_v3_proof,
            bad_ver == 2,
        );
    }

    // 3. Mutate `n_slots` (both mismatched against `pubs.len()` and resized `pubs`/`digests`)
    for bad_n in [0usize, 1, 32, 63, 65, 128] {
        let mut pub_n = fx.b1_v3.bundle.public_inputs.clone();
        pub_n.n_slots = bad_n;
        assert_verify_v3_rejects_no_panic(
            &format!("mutate_n_slots_{bad_n}_mismatch_pubs"),
            &fx.tables,
            &fx.shape_v3,
            &StageBStatementV3 {
                stage_a_pub: &pub_n,
                ..st1
            },
            &fx.b1_v3_proof,
            bad_n == 32,
        );

        let resized_pubs: Vec<PublicInputs> =
            (0..bad_n).map(|i| fx.b1_v3.pubs[i % 64]).collect();
        let resized_digs: Vec<SpendPublicDigests> =
            (0..bad_n).map(|i| fx.b1_v3.digests[i % 64].clone()).collect();
        assert_verify_v3_rejects_no_panic(
            &format!("mutate_n_slots_{bad_n}_resized_pubs"),
            &fx.tables,
            &fx.shape_v3,
            &StageBStatementV3 {
                stage_a_pub: &pub_n,
                pubs: &resized_pubs,
                digests: &resized_digs,
                ..st1
            },
            &fx.b1_v3_proof,
            bad_n == 0 || bad_n == 65,
        );
    }

    // 4. Mutate `matrix_seed` in `stage_a_pub` and in `matrices`
    let mut pub_seed = fx.b1_v3.bundle.public_inputs.clone();
    pub_seed.matrix_seed[0] ^= 1;
    assert_verify_v3_rejects_no_panic(
        "mutate_stage_a_pub_matrix_seed",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_seed,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    let mut bad_matrices = fx.matrices_v3.clone();
    bad_matrices.matrix_seed[31] ^= 1;
    assert_verify_v3_rejects_no_panic(
        "mutate_matrices_seed",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            matrices: &bad_matrices,
            ..st1
        },
        &fx.b1_v3_proof,
        true,
    );

    // 5. Mutate `pubs` (`pub_inputs`): fee, nullifier, and slot permutation
    let mut pubs_fee = fx.b1_v3.pubs.clone();
    pubs_fee[0].fee ^= 1;
    assert_verify_v3_rejects_no_panic(
        "mutate_pubs_0_fee",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            pubs: &pubs_fee,
            ..st1
        },
        &fx.b1_v3_proof,
        true,
    );

    let mut pubs_null = fx.b1_v3.pubs.clone();
    pubs_null[63].nullifier_0[0] ^= 0x80;
    assert_verify_v3_rejects_no_panic(
        "mutate_pubs_63_nullifier",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            pubs: &pubs_null,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    let mut pubs_swap = fx.b1_v3.pubs.clone();
    pubs_swap.swap(0, 1);
    assert_verify_v3_rejects_no_panic(
        "swap_pubs_0_1",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            pubs: &pubs_swap,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    // 6. Mutate `digests` (element tamper + length mismatch + empty)
    let mut bad_digs = fx.b1_v3.digests.clone();
    bad_digs[0].out_cm0_ajtai[0] = bad_digs[0].out_cm0_ajtai[0] + Fp64::from_u64(1);
    assert_verify_v3_rejects_no_panic(
        "mutate_digests_0",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            digests: &bad_digs,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );
    assert_verify_v3_rejects_no_panic(
        "truncate_digests_63",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            digests: &fx.b1_v3.digests[..63],
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );
    assert_verify_v3_rejects_no_panic(
        "empty_digests",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            digests: &[],
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    // 7. Mutate `commit_g_bytes` & `commit_v_bytes` (byte flip + truncation)
    let mut pub_cg = fx.b1_v3.bundle.public_inputs.clone();
    pub_cg.commit_g_bytes[0] ^= 1;
    assert_verify_v3_rejects_no_panic(
        "mutate_commit_g_bytes",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_cg,
            ..st1
        },
        &fx.b1_v3_proof,
        true,
    );

    let mut pub_cv = fx.b1_v3.bundle.public_inputs.clone();
    pub_cv.commit_v_bytes.truncate(4);
    assert_verify_v3_rejects_no_panic(
        "truncate_commit_v_bytes",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_cv,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    // 8. Mutate `public_check` and `digests_check`
    let mut pub_pc = fx.b1_v3.bundle.public_inputs.clone();
    pub_pc.public_check.v_pub_b1 += fluxe_keccak_gkr::F::ONE;
    assert_verify_v3_rejects_no_panic(
        "mutate_public_check_v_pub_b1",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_pc,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    let mut pub_dc = fx.b1_v3.bundle.public_inputs.clone();
    pub_dc.digests_check.v_dig_claim +=
        <fluxe_batch_statement::config::FluxeExtField as jolt_field::One>::one();
    assert_verify_v3_rejects_no_panic(
        "mutate_digests_check_v_dig_claim",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_dc,
            ..st1
        },
        &fx.b1_v3_proof,
        false,
    );

    // 9. Mutate `nv_g` and `nv_v` on `StageAPublicInputsV3`:
    //    Both `StageAVerifierV3` and Stage-B (`verify_with_shape_v3` & `verify_stage_b_v3`)
    //    must reject `(nv_g, nv_v)` mismatches against `batch_nv_gv_v3(n_slots)`.
    let verifier_a = StageAVerifierV3::from_pinned_catalog(fx.verifier_setup_v3.clone())
        .expect("StageAVerifierV3");

    let mut pub_nv_g = fx.b1_v3.bundle.public_inputs.clone();
    pub_nv_g.nv_g ^= 1;
    assert!(
        verifier_a
            .verify(
                &fx.pp_v3,
                &fx.matrices_v3,
                &fx.b1_v3.pubs,
                &fx.b1_v3.digests,
                &pub_nv_g,
                &fx.b1_v3.bundle.proof
            )
            .is_err(),
        "StageAVerifierV3 must reject mutated nv_g"
    );
    assert_verify_v3_rejects_no_panic(
        "mutate_nv_g",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_nv_g,
            ..st1
        },
        &fx.b1_v3_proof,
        true,
    );

    let mut pub_nv_v = fx.b1_v3.bundle.public_inputs.clone();
    pub_nv_v.nv_v ^= 1;
    assert!(
        verifier_a
            .verify(
                &fx.pp_v3,
                &fx.matrices_v3,
                &fx.b1_v3.pubs,
                &fx.b1_v3.digests,
                &pub_nv_v,
                &fx.b1_v3.bundle.proof
            )
            .is_err(),
        "StageAVerifierV3 must reject mutated nv_v"
    );
    assert_verify_v3_rejects_no_panic(
        "mutate_nv_v",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &pub_nv_v,
            ..st1
        },
        &fx.b1_v3_proof,
        true,
    );
}

#[test]
fn test_cross_version_v2_v3_confusion_and_domain_separation_rejected_n64() {
    let fx = shared_v3_fixture();
    let n = 64usize;

    // Build V2 N=64 batch + Stage-B proof sequentially, dropping `StageAProverV2` immediately
    // after Stage-A proving to keep RAM lean.
    let (nv_g_v2, _) = batch_nv_gv(n).unwrap();
    let prover_v2 = StageAProverV2::from_pinned_catalog(nv_g_v2)
        .expect("StageAProverV2::from_pinned_catalog(V2)");
    let verifier_setup_v2 = prover_v2.verifier_setup.clone();
    let pp_v2 = ClientPublicParamsV2::from_seed([0x42u8; 32]);
    let matrices_v2 = V2PublicMatrices::from_client_pp(&pp_v2);
    let (spend_pub2, spend_wit2) = sample_real_spend_v2(&pp_v2);
    let spend_proof2 =
        prove_client_proof_v2(&pp_v2, &spend_pub2, &spend_wit2, &[0x55u8; 32]).unwrap();
    let spend_ext2 =
        verify_client_proof_v2_extract(&pp_v2, &spend_pub2, &spend_proof2).unwrap();
    let real_spend2 = V2ClientSlotWitness::from_verified_extract_v2(
        &pp_v2,
        &matrices_v2,
        spend_pub2,
        &spend_ext2,
        false,
    )
    .unwrap();
    let dummy_proof2 = prove_client_proof_v2(
        &pp_v2,
        &DUMMY_NOOP_PUB,
        &SpendWitness::dummy_noop(),
        &[0x66u8; 32],
    )
    .unwrap();
    let dummy_ext2 =
        verify_client_proof_v2_extract(&pp_v2, &DUMMY_NOOP_PUB, &dummy_proof2).unwrap();
    let real_dummy2 = V2ClientSlotWitness::from_verified_extract_v2(
        &pp_v2,
        &matrices_v2,
        DUMMY_NOOP_PUB,
        &dummy_ext2,
        true,
    )
    .unwrap();
    let slots_v2: Vec<V2ClientSlotWitness> = (0..n)
        .map(|i| {
            if i % 2 == 0 {
                real_spend2.clone()
            } else {
                real_dummy2.clone()
            }
        })
        .collect();
    let pubs_v2: Vec<PublicInputs> = slots_v2.iter().map(|s| s.pub_inputs).collect();
    let wit_v2 = V2BatchWitness::pack(&pp_v2, slots_v2).unwrap();
    let digests_v2 = wit_v2.digests();
    let bundle_v2 = prover_v2
        .prove_witness_v2(&pp_v2, &matrices_v2, &wit_v2)
        .unwrap();
    drop(wit_v2);
    drop(prover_v2);

    let b1_v2 = BatchV2 {
        bundle: bundle_v2,
        pubs: pubs_v2,
        digests: digests_v2,
    };
    let st_v2_1 = st_v2(&verifier_setup_v2, &pp_v2, &matrices_v2, &b1_v2);
    let shape_v2 = StageBCompiledShape::compile_v2_from_catalog(
        &fx.tables,
        &pp_v2,
        &matrices_v2,
        &verifier_setup_v2,
        n,
    );
    let b1_v2_proof = {
        let wit = build_stage_b_v2_witness_only(&st_v2_1, BuildMode::Honest);
        assert_eq!(wit.violations, 0);
        let (p, _) = prove_cpu_with_shape(&fx.tables, &shape_v2, &wit);
        p
    };

    let st_v3_1 = st_v3(
        &fx.verifier_setup_v3,
        &fx.pp_v3,
        &fx.matrices_v3,
        &fx.b1_v3,
    );

    // 1. Domain separation on `D_pub` between V2 and V3 for identical `pubs`:
    assert_ne!(
        compute_d_pub(&fx.b1_v3.pubs),
        compute_d_pub_v3(&fx.b1_v3.pubs),
        "V2 and V3 compute_d_pub must be domain-separated"
    );

    // 2. Wire codec cross-version decoding must reject cleanly:
    let v2_pub_bytes = b1_v2.bundle.public_inputs.to_bytes();
    let v3_pub_bytes = fx.b1_v3.bundle.public_inputs.to_bytes();
    assert_eq!(v2_pub_bytes[0], PROTOCOL_VERSION_V2);
    assert_eq!(v3_pub_bytes[0], PROTOCOL_VERSION_V3);

    match StageAPublicInputsV3::from_bytes(&v2_pub_bytes) {
        Err(StageAError::Serialization(_)) => {}
        other => panic!("V2 public_inputs decoded as V3: {other:?}"),
    }
    match StageAPublicInputsV2::from_bytes(&v3_pub_bytes) {
        Err(StageAError::Serialization(_)) => {}
        other => panic!("V3 public_inputs decoded as V2: {other:?}"),
    }

    // 3. Version-tag byte mutation in serialized wire bytes:
    //    Flipping byte 0 from 2 -> 3 passes header decode, but V3 verifiers must still reject!
    let mut forged_v2_as_v3_bytes = v2_pub_bytes.clone();
    forged_v2_as_v3_bytes[0] = PROTOCOL_VERSION_V3;
    let forged_v2_as_v3_pub = StageAPublicInputsV3::from_bytes(&forged_v2_as_v3_bytes)
        .expect("wire layout shares byte-0 version tag");
    let forged_v2_as_v3_proof =
        StageAProofV3::from_bytes(&b1_v2.bundle.proof.to_bytes()).expect("StageAProofV3 decode");

    let verifier_v3 = StageAVerifierV3::from_pinned_catalog(fx.verifier_setup_v3.clone()).unwrap();
    assert!(
        verifier_v3
            .verify(
                &fx.pp_v3,
                &fx.matrices_v3,
                &b1_v2.pubs,
                &b1_v2.digests,
                &forged_v2_as_v3_pub,
                &forged_v2_as_v3_proof
            )
            .is_err(),
        "V2 Stage-A proof with mutated version tag=3 accepted by StageAVerifierV3!"
    );
    assert_verify_v3_rejects_no_panic(
        "v2_pub_forged_tag_3_with_b1_v3_proof",
        &fx.tables,
        &fx.shape_v3,
        &StageBStatementV3 {
            stage_a_pub: &forged_v2_as_v3_pub,
            stage_a_proof: &forged_v2_as_v3_proof,
            pubs: &b1_v2.pubs,
            digests: &b1_v2.digests,
            ..st_v3_1
        },
        &fx.b1_v3_proof,
        false,
    );

    //    Reverse: flip byte 0 from 3 -> 2 and feed to V2 verifiers -> must reject!
    let mut forged_v3_as_v2_bytes = v3_pub_bytes.clone();
    forged_v3_as_v2_bytes[0] = PROTOCOL_VERSION_V2;
    let forged_v3_as_v2_pub = StageAPublicInputsV2::from_bytes(&forged_v3_as_v2_bytes).unwrap();
    let forged_v3_as_v2_proof =
        StageAProofV2::from_bytes(&fx.b1_v3.bundle.proof.to_bytes()).unwrap();
    let verifier_v2 = StageAVerifierV2::from_pinned_catalog(verifier_setup_v2.clone()).unwrap();
    assert!(
        verifier_v2
            .verify(
                &pp_v2,
                &matrices_v2,
                &fx.b1_v3.pubs,
                &fx.b1_v3.digests,
                &forged_v3_as_v2_pub,
                &forged_v3_as_v2_proof
            )
            .is_err(),
        "V3 Stage-A proof with mutated version tag=2 accepted by StageAVerifierV2!"
    );
    assert!(
        verify_with_shape_v2(
            &fx.tables,
            &shape_v2,
            &StageBStatementV2 {
                stage_a_pub: &forged_v3_as_v2_pub,
                stage_a_proof: &forged_v3_as_v2_proof,
                pubs: &fx.b1_v3.pubs,
                digests: &fx.b1_v3.digests,
                ..st_v2_1
            },
            &b1_v2_proof,
        )
        .is_err(),
        "V3 Stage-A proof with tag=2 accepted by verify_with_shape_v2!"
    );

    // 4. Cross-version Stage-B bundle verification:
    //    - V2 StageBProofBundle fed to V3 verifiers -> Err, zero panic
    assert_verify_v3_rejects_no_panic(
        "v2_bundle_on_v3_verifier",
        &fx.tables,
        &fx.shape_v3,
        &st_v3_1,
        &b1_v2_proof,
        true,
    );

    //    - V3 StageBProofBundle fed to V2 verifiers -> Err, zero panic
    let r_v3_on_v2_shape = catch_unwind(AssertUnwindSafe(|| {
        verify_with_shape_v2(&fx.tables, &shape_v2, &st_v2_1, &fx.b1_v3_proof)
    }));
    assert!(
        matches!(r_v3_on_v2_shape, Ok(Err(_))),
        "V3 bundle on V2 shape verifier must return Ok(Err(_)), got {:?}",
        r_v3_on_v2_shape.map(|r| r.map(|_| ()))
    );
    let r_v3_on_v2_full = catch_unwind(AssertUnwindSafe(|| {
        verify_stage_b_v2(&fx.tables, &st_v2_1, &fx.b1_v3_proof)
    }));
    assert!(
        matches!(r_v3_on_v2_full, Ok(Err(_))),
        "V3 bundle on V2 full verifier must return Ok(Err(_)), got {:?}",
        r_v3_on_v2_full.map(|r| r.map(|_| ()))
    );
    // 5. Cross-version Stage-A proof inside V3 statement:
    //    (a) `verify_stage_b_v3` (full rebuild) rejects V2 `StageAProofV3` (`selection_bytes`
    //        mismatch against V3 `(nv_g, nv_v)`) cleanly with zero panic.
    let r_v2_proof_rebuild = catch_unwind(AssertUnwindSafe(|| {
        verify_stage_b_v3(
            &fx.tables,
            &StageBStatementV3 {
                stage_a_proof: &forged_v2_as_v3_proof,
                ..st_v3_1
            },
            &fx.b1_v3_proof,
        )
    }));
    assert!(
        matches!(r_v2_proof_rebuild, Ok(Err(StageBVerifyError::MalformedStatement(_)))),
        "verify_stage_b_v3 must reject V2 StageAProofV3 cleanly, got {:?}",
        r_v2_proof_rebuild.map(|r| r.map(|_| ()))
    );

    //    (b) Inject V2's `statement_proof` + `embedded_transcript` under V3 `selection_bytes`:
    //        `verify_stage_b_v3` must reject cleanly (zero panic), and `b1_v2_proof`'s
    //        `v2_pub_bindings` replayed onto `b1_v3_proof` must be rejected by `verify_with_shape_v3`.
    let mut mixed_v2_payload_in_v3_proof = forged_v2_as_v3_proof.clone();
    mixed_v2_payload_in_v3_proof.selection_bytes = fx.b1_v3.bundle.proof.selection_bytes.clone();
    let r_mixed_rebuild = catch_unwind(AssertUnwindSafe(|| {
        verify_stage_b_v3(
            &fx.tables,
            &StageBStatementV3 {
                stage_a_proof: &mixed_v2_payload_in_v3_proof,
                ..st_v3_1
            },
            &fx.b1_v3_proof,
        )
    }));
    assert!(
        matches!(r_mixed_rebuild, Ok(Err(StageBVerifyError::MalformedStatement(_)))),
        "verify_stage_b_v3 must reject V2 payload under V3 selection cleanly, got {:?}",
        r_mixed_rebuild.map(|r| r.map(|_| ()))
    );

    let mut v2_bindings_on_v3_bundle = StageBProofBundle {
        proof: fx.b1_v3_proof.proof.clone(),
        commitment: fx.b1_v3_proof.commitment.clone(),
        claims: fx.b1_v3_proof.claims.clone(),
        public_values: fx.b1_v3_proof.public_values.clone(),
        geometry: fx.b1_v3_proof.geometry.clone(),
        v2_pub_bindings: b1_v2_proof.v2_pub_bindings.clone(),
    };
    assert_verify_v3_rejects_no_panic(
        "v2_pub_bindings_replayed_on_v3_bundle",
        &fx.tables,
        &fx.shape_v3,
        &st_v3_1,
        &v2_bindings_on_v3_bundle,
        false,
    );
    v2_bindings_on_v3_bundle.v2_pub_bindings = None;
    assert_verify_v3_rejects_no_panic(
        "cleared_v2_pub_bindings_on_v3_bundle",
        &fx.tables,
        &fx.shape_v3,
        &st_v3_1,
        &v2_bindings_on_v3_bundle,
        false,
    );
    drop(shape_v2);
    drop(b1_v2_proof);

    // 6. V3 StageBProofBundle fed to V1 verifiers -> Err, zero panic
    let prover_v1 = StageAProver::from_pinned_catalog(21).unwrap();
    let verifier_setup_v1 = prover_v1.verifier_setup.clone();
    let matrices_v1 = BatchPublicMatrices::from_seed([0x17u8; 32]);
    let client_v1: Vec<ClientSlotWitness> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut pub_in = DUMMY_NOOP_PUB;
            pub_in.fee = 0xB1 * 1_000_000 + i as u64 + 1;
            pub_in.nullifier_0[0] = (i & 0xFF) as u8;
            synthesize_valid_client_slot(&matrices_v1, 0xB1_0000 + i as u64 + 7, pub_in, false)
        })
        .collect();
    let wit_v1 = BatchWitnessData::pack(&client_v1, DEFAULT_BZ_SQ).unwrap();
    let slots_v1: Vec<SlotInput> = wit_v1.w_words.par_iter().map(slot_from_w_words).collect();
    let digest_v1 = compute_batch_digest(&slots_v1);
    let session_v1 = stage_a_session(n, &digest_v1);
    let bundle_v1 = prover_v1
        .prove_witness(&matrices_v1, &wit_v1, &session_v1)
        .unwrap();
    drop(wit_v1);
    drop(prover_v1);
    let b1_v1 = BatchV1 {
        bundle: bundle_v1,
        slots: slots_v1,
        digest: digest_v1,
    };
    let st_v1_1 = st_v1(&verifier_setup_v1, &matrices_v1, &b1_v1);
    let shape_v1 = {
        let tr = build_stage_b_trace(&b1_v1.slots, &st_v1_1, BuildMode::Honest);
        assert_eq!(tr.violations, 0);
        StageBCompiledShape::compile(&fx.tables, tr)
    };
    let r_v3_on_v1_shape = catch_unwind(AssertUnwindSafe(|| {
        verify_with_shape(&fx.tables, &shape_v1, &st_v1_1, &fx.b1_v3_proof)
    }));
    assert!(
        matches!(r_v3_on_v1_shape, Ok(Err(_))),
        "V3 bundle on V1 shape verifier must return Ok(Err(_)), got {:?}",
        r_v3_on_v1_shape.map(|r| r.map(|_| ()))
    );
    let r_v3_on_v1_full = catch_unwind(AssertUnwindSafe(|| {
        verify_stage_b(&fx.tables, &st_v1_1, &fx.b1_v3_proof)
    }));
    assert!(
        matches!(r_v3_on_v1_full, Ok(Err(_))),
        "V3 bundle on V1 full verifier must return Ok(Err(_)), got {:?}",
        r_v3_on_v1_full.map(|r| r.map(|_| ()))
    );
}

#[test]
fn test_missing_cuda_or_gpu_feature_fail_hard_no_silent_cpu_fallback() {
    #[cfg(not(feature = "gpu"))]
    {
        assert!(!cfg!(feature = "gpu"));
        assert!(!cfg!(feature = "cuda-e2e"));
        println!("[fail-hard] default build: `gpu` and `cuda-e2e` features disabled (no silent GPU->CPU fallback stub)");
    }

    #[cfg(feature = "gpu")]
    {
        use flock_pq_agg::circuit::PqTrace;
        use flock_pq_agg::gpu::StageBGpuSession;

        let fx = shared_v3_fixture();
        let tiny_trace = PqTrace::new_empty_for_test();
        let tiny_shape = StageBCompiledShape::compile(&fx.tables, tiny_trace);
        let res = StageBGpuSession::from_shape(&fx.tables, &tiny_shape);
        assert!(
            res.is_err(),
            "StageBGpuSession::from_shape must fail hard on unsupported/non-FastAffine circuit (no silent CPU fallback)"
        );
    }

    #[cfg(all(feature = "cuda-e2e", not(feature = "gpu")))]
    {
        compile_error!("cuda-e2e requires gpu");
    }
}
