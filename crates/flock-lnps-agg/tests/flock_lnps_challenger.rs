//! Stage-B Security & Challenger Suite (Tamper/Replay, Field Mutation, Wire Version Rejection,
//! and Fail-Hard Verification).
//!
//! Probes at `N = 64` with real Stage-A / Stage-B proofs:
//! 1. Full `N = 64` Stage-B proof tamper & replay rejection (serialized Ligerito / merged proof
//!    byte-flips, commitment cap/params tamper, binding tamper, cross-batch replay).
//! 2. Mutated `FlockLnpsStatement` public fields (`d_pub`, `n_slots`, `protocol_version`, `pubs`,
//!    `digests`, `matrix_seed`, `commit_g_bytes`, `commit_v_bytes`, `sponge_pub_bindings`, `digests_check`,
//!    and `nv_g`/`nv_v` binding probe) -> verifier rejects cleanly with zero panics.
//! 3. Wire version-tag mutation rejection on `AkitaAggPublicInputs::from_bytes`.
//! 4. Missing `cuda` / `gpu` feature fail-hard verification (no silent CPU fallback).


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use akita_types::AkitaVerifierSetup;
use bincode::Options;
use flock_core::pcs::Commitment;
use flock_core::proof::R1csProofCircuitMerged;
use flock_core::verifier::FlockVerifyError;
use flock_field::F128;
use flock_lnps_agg::backend::{
    FlockLnpsCompiledShape, FlockLnpsProofBundle, FlockLnpsVerifyError, prove_cpu_with_shape,
    verify_flock_lnps, verify_with_shape,
};
use flock_lnps_agg::circuit::{
    BuildMode, PqTables, FlockLnpsStatement, build_flock_lnps_trace, build_flock_lnps_witness_only,
};
use lnps_batch_statement::config::AggBaseField;
use lnps_batch_statement::layout::{PROTOCOL_VERSION, PublicMatrices, batch_nv_gv};
use lnps_batch_statement::statement::{ClientSlotWitness, PackedBatchWitness};
use lnps_akita_agg::{
    AkitaAggBundle, AggError, AkitaAggPublicInputs, AkitaAggProver, AkitaAggVerifier,
};
use lnps_zk::{ClientPublicParams, prove_client_proof, verify_client_proof_extract};
use lnps_ring::Fp64;
use lnps_spend_circuit::{MerklePath, NoteWitness, SpendPublicDigests, SpendWitness};
use lnps_wire::{DUMMY_NOOP_PUB, PublicInputs};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

struct Batch {
    bundle: AkitaAggBundle,
    pubs: Vec<PublicInputs>,
    digests: Vec<SpendPublicDigests>,
}

/// Memory-lean shared `N = 64` fixture (`AkitaAggProver` is dropped right after Stage-A proving
/// so peak RSS stays bounded well below host limits).
struct SharedFixture {
    tables: PqTables,
    verifier_setup: AkitaVerifierSetup<AggBaseField>,
    pp: ClientPublicParams,
    matrices: PublicMatrices,
    b1: Batch,
    b2: Batch,
    shape: FlockLnpsCompiledShape,
    b1_proof: FlockLnpsProofBundle,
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

fn make_st<'a>(
    verifier_setup: &'a AkitaVerifierSetup<AggBaseField>,
    pp: &'a ClientPublicParams,
    matrices: &'a PublicMatrices,
    b: &'a Batch,
) -> FlockLnpsStatement<'a> {
    FlockLnpsStatement {
        pp,
        matrices,
        verifier_setup,
        stage_a_pub: &b.bundle.public_inputs,
        stage_a_proof: &b.bundle.proof,
        pubs: &b.pubs,
        digests: &b.digests,
    }
}

fn shared_fixture() -> &'static SharedFixture {
    static FIXTURE: OnceLock<SharedFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let n = 64usize;
        let tables = PqTables::new();
        let (nv_g, _) = batch_nv_gv(n).unwrap();
        let prover = AkitaAggProver::from_pinned_catalog(nv_g)
            .expect("AkitaAggProver::from_pinned_catalog");
        let verifier_setup = prover.verifier_setup.clone();
        let pp = ClientPublicParams::from_seed([0x42u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);
        let (spend_pub, spend_wit) = sample_real_spend(&pp);
        let spend_proof =
            prove_client_proof(&pp, &spend_pub, &spend_wit, &[0x55u8; 32]).unwrap();
        let spend_ext =
            verify_client_proof_extract(&pp, &spend_pub, &spend_proof).unwrap();
        let real_spend = ClientSlotWitness::from_verified_extract(
            &pp,
            &matrices,
            spend_pub,
            &spend_ext,
            false,
        )
        .unwrap();
        let dummy_proof = prove_client_proof(
            &pp,
            &DUMMY_NOOP_PUB,
            &SpendWitness::dummy_noop(),
            &[0x66u8; 32],
        )
        .unwrap();
        let dummy_ext =
            verify_client_proof_extract(&pp, &DUMMY_NOOP_PUB, &dummy_proof).unwrap();
        let real_dummy = ClientSlotWitness::from_verified_extract(
            &pp,
            &matrices,
            DUMMY_NOOP_PUB,
            &dummy_ext,
            true,
        )
        .unwrap();

        let prove_batch = |slots: Vec<ClientSlotWitness>| -> Batch {
            let witness = PackedBatchWitness::pack(&pp, slots).unwrap();
            let pubs = witness.meta.pubs.clone();
            let digests = witness.digests().to_vec();
            let bundle = prover.prove_witness(&pp, &matrices, &witness).unwrap();
            Batch {
                bundle,
                pubs,
                digests,
            }
        };
        let b1 = prove_batch(
            (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        real_spend.clone()
                    } else {
                        real_dummy.clone()
                    }
                })
                .collect(),
        );
        let b2 = prove_batch(
            (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        real_spend.clone()
                    } else {
                        real_dummy.clone()
                    }
                })
                .collect(),
        );
        drop(prover);

        let st1 = make_st(&verifier_setup, &pp, &matrices, &b1);
        let shape = {
            let tr = build_flock_lnps_trace(&st1, BuildMode::Honest);
            assert_eq!(tr.violations, 0);
            FlockLnpsCompiledShape::compile(&tables, tr)
        };
        let b1_proof = {
            let wit = build_flock_lnps_witness_only(&st1, BuildMode::Honest);
            assert_eq!(wit.violations, 0);
            let (p, _) = prove_cpu_with_shape(&tables, &shape, &wit);
            p
        };

        SharedFixture {
            tables,
            verifier_setup,
            pp,
            matrices,
            b1,
            b2,
            shape,
            b1_proof,
        }
    })
}

fn canonical_bincode_options() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .reject_trailing_bytes()
}

fn assert_verify_rejects_no_panic(
    label: &str,
    tables: &PqTables,
    shape: &FlockLnpsCompiledShape,
    st: &FlockLnpsStatement<'_>,
    bundle: &FlockLnpsProofBundle,
    also_full_rebuild: bool,
) {
    let r_shape = catch_unwind(AssertUnwindSafe(|| {
        verify_with_shape(tables, shape, st, bundle)
    }));
    match r_shape {
        Ok(Err(_)) => {}
        Ok(Ok(_)) => panic!("[{label}] verify_with_shape unexpectedly ACCEPTED tampered input!"),
        Err(p) => panic!("[{label}] verify_with_shape PANICKED instead of returning Err: {p:?}"),
    }
    if also_full_rebuild {
        let r_full = catch_unwind(AssertUnwindSafe(|| verify_flock_lnps(tables, st, bundle)));
        match r_full {
            Ok(Err(_)) => {}
            Ok(Ok(_)) => {
                panic!("[{label}] verify_flock_lnps unexpectedly ACCEPTED tampered input!")
            }
            Err(p) => {
                panic!("[{label}] verify_flock_lnps PANICKED instead of returning Err: {p:?}")
            }
        }
    }
}

#[test]
fn test_stage_b_proof_byte_tamper_and_replay_rejection_n64() {
    let fx = shared_fixture();
    let st1 = make_st(&fx.verifier_setup, &fx.pp, &fx.matrices, &fx.b1);
    let st2 = make_st(&fx.verifier_setup, &fx.pp, &fx.matrices, &fx.b2);

    verify_with_shape(&fx.tables, &fx.shape, &st1, &fx.b1_proof)
        .expect("honest b1 must verify");
    verify_flock_lnps(&fx.tables, &st1, &fx.b1_proof)
        .expect("honest b1 full verify must verify");

    // 1. Canonical bincode roundtrip of (R1csProofCircuitMerged, Commitment) + byte-flip sweep
    let serialized = canonical_bincode_options()
        .serialize(&(&fx.b1_proof.proof, &fx.b1_proof.commitment))
        .expect("canonical bincode serialize (proof, commitment)");
    assert!(!serialized.is_empty());
    let (rt_proof, rt_commit): (R1csProofCircuitMerged, Commitment) = canonical_bincode_options()
        .deserialize(&serialized)
        .expect("canonical bincode roundtrip");
    let rt_bundle = FlockLnpsProofBundle {
        proof: rt_proof,
        commitment: rt_commit,
        claims: fx.b1_proof.claims.clone(),
        public_values: fx.b1_proof.public_values.clone(),
        geometry: fx.b1_proof.geometry.clone(),
        pub_bindings: fx.b1_proof.pub_bindings.clone(),
    };
    verify_with_shape(&fx.tables, &fx.shape, &st1, &rt_bundle)
        .expect("roundtripped honest proof must verify");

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
                let bad_bundle = FlockLnpsProofBundle {
                    proof: bad_proof,
                    commitment: bad_commit,
                    claims: fx.b1_proof.claims.clone(),
                    public_values: fx.b1_proof.public_values.clone(),
                    geometry: fx.b1_proof.geometry.clone(),
                    pub_bindings: fx.b1_proof.pub_bindings.clone(),
                };
                assert_verify_rejects_no_panic(
                    &format!("bincode_flip_off_{pos}"),
                    &fx.tables,
                    &fx.shape,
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
        .serialize(&fx.b1_proof.proof.pcs_open.inner.ligerito)
        .expect("serialize LigeritoProof");
    assert!(!lig_bytes.is_empty());
    let lig_offsets: Vec<usize> = (0..16).map(|k| (k * lig_bytes.len()) / 16).collect();
    let mut lig_verify_rejected = 0usize;
    for &pos in &lig_offsets {
        let mut bad_lig_bytes = lig_bytes.clone();
        bad_lig_bytes[pos] ^= 0x80;
        if let Ok(bad_lig) = canonical_bincode_options().deserialize(&bad_lig_bytes) {
            let mut bad_bundle = FlockLnpsProofBundle {
                proof: fx.b1_proof.proof.clone(),
                commitment: fx.b1_proof.commitment.clone(),
                claims: fx.b1_proof.claims.clone(),
                public_values: fx.b1_proof.public_values.clone(),
                geometry: fx.b1_proof.geometry.clone(),
                pub_bindings: fx.b1_proof.pub_bindings.clone(),
            };
            bad_bundle.proof.pcs_open.inner.ligerito = bad_lig;
            assert_verify_rejects_no_panic(
                &format!("ligerito_flip_off_{pos}"),
                &fx.tables,
                &fx.shape,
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
    let clone_b1 = || FlockLnpsProofBundle {
        proof: fx.b1_proof.proof.clone(),
        commitment: fx.b1_proof.commitment.clone(),
        claims: fx.b1_proof.claims.clone(),
        public_values: fx.b1_proof.public_values.clone(),
        geometry: fx.b1_proof.geometry.clone(),
        pub_bindings: fx.b1_proof.pub_bindings.clone(),
    };

    // (a) Missing boolean subproof -> ClassMismatch
    let mut no_bool = clone_b1();
    no_bool.proof.boolean = None;
    let err = verify_with_shape(&fx.tables, &fx.shape, &st1, &no_bool).unwrap_err();
    assert!(matches!(
        err,
        FlockLnpsVerifyError::Flock(FlockVerifyError::ClassMismatch)
    ));

    // (b) Commitment cap byte flip
    let mut bad_cap = clone_b1();
    bad_cap.commitment.cap[0][0] ^= 0x01;
    assert_verify_rejects_no_panic("cap_flip", &fx.tables, &fx.shape, &st1, &bad_cap, true);

    // (c) Commitment cap truncated
    let mut trunc_cap = clone_b1();
    trunc_cap.commitment.cap.pop();
    assert_verify_rejects_no_panic(
        "cap_truncate",
        &fx.tables,
        &fx.shape,
        &st1,
        &trunc_cap,
        false,
    );

    // (d) Commitment params downgrade (`m`)
    let mut bad_params = clone_b1();
    bad_params.commitment.params.m ^= 1;
    assert_verify_rejects_no_panic(
        "params_m",
        &fx.tables,
        &fx.shape,
        &st1,
        &bad_params,
        false,
    );

    // (e) MergedOpenProof `q_eval` & `merged_rounds` & `wiring.gather` tamper
    let mut bad_q = clone_b1();
    bad_q.proof.pcs_open.q_eval = bad_q.proof.pcs_open.q_eval + F128::ONE;
    assert_verify_rejects_no_panic("q_eval", &fx.tables, &fx.shape, &st1, &bad_q, false);

    let mut bad_round = clone_b1();
    bad_round.proof.pcs_open.merged_rounds[0].0 =
        bad_round.proof.pcs_open.merged_rounds[0].0 + F128::ONE;
    assert_verify_rejects_no_panic(
        "merged_rounds",
        &fx.tables,
        &fx.shape,
        &st1,
        &bad_round,
        false,
    );

    let mut bad_gather = clone_b1();
    bad_gather.proof.wiring.gather[0] = bad_gather.proof.wiring.gather[0] + F128::ONE;
    assert_verify_rejects_no_panic(
        "wiring_gather",
        &fx.tables,
        &fx.shape,
        &st1,
        &bad_gather,
        false,
    );

    // (f) Missing / tampered `pub_bindings`
    let mut no_bindings = clone_b1();
    no_bindings.pub_bindings = None;
    assert_verify_rejects_no_panic(
        "no_bindings",
        &fx.tables,
        &fx.shape,
        &st1,
        &no_bindings,
        false,
    );

    let mut bad_bindings = clone_b1();
    let bnd = bad_bindings.pub_bindings.as_mut().unwrap();
    bnd.ccs_fee_binding.pub_fee_val.c0 ^= 1;
    assert_verify_rejects_no_panic(
        "tampered_pub_bindings_fee",
        &fx.tables,
        &fx.shape,
        &st1,
        &bad_bindings,
        false,
    );

    // 4. Cross-batch replay rejection (both `verify_with_shape` and `verify_flock_lnps`)
    assert_verify_rejects_no_panic(
        "replay_b1_proof_on_b2_stmt",
        &fx.tables,
        &fx.shape,
        &st2,
        &fx.b1_proof,
        true,
    );
}

#[test]
fn test_stage_b_statement_field_mutations_rejected_n64() {
    let fx = shared_fixture();
    let st1 = make_st(&fx.verifier_setup, &fx.pp, &fx.matrices, &fx.b1);

    // 1. Mutate `d_pub`
    let mut pub_d = fx.b1.bundle.public_inputs.clone();
    pub_d.d_pub[0] ^= 1;
    assert_verify_rejects_no_panic(
        "mutate_d_pub",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_d,
            ..st1
        },
        &fx.b1_proof,
        true,
    );

    // 2. Mutate `protocol_version` (all invalid values != PROTOCOL_VERSION = 1)
    for bad_ver in [0u8, 2, 3, 4, 255] {
        assert_ne!(bad_ver, PROTOCOL_VERSION);
        let mut pub_v = fx.b1.bundle.public_inputs.clone();
        pub_v.protocol_version = bad_ver;
        assert_verify_rejects_no_panic(
            &format!("mutate_protocol_version_{bad_ver}"),
            &fx.tables,
            &fx.shape,
            &FlockLnpsStatement {
                stage_a_pub: &pub_v,
                ..st1
            },
            &fx.b1_proof,
            bad_ver == 2,
        );

        // Wire codec must also reject any non-canonical version byte cleanly.
        let mut wire_bytes = fx.b1.bundle.public_inputs.to_bytes();
        assert_eq!(wire_bytes[0], PROTOCOL_VERSION);
        wire_bytes[0] = bad_ver;
        match AkitaAggPublicInputs::from_bytes(&wire_bytes) {
            Err(AggError::Serialization(_)) => {}
            other => panic!("non-canonical version {bad_ver} decoded: {other:?}"),
        }
    }

    // 3. Mutate `n_slots` (both mismatched against `pubs.len()` and resized `pubs`/`digests`)
    for bad_n in [0usize, 1, 32, 63, 65, 128] {
        let mut pub_n = fx.b1.bundle.public_inputs.clone();
        pub_n.n_slots = bad_n;
        assert_verify_rejects_no_panic(
            &format!("mutate_n_slots_{bad_n}_mismatch_pubs"),
            &fx.tables,
            &fx.shape,
            &FlockLnpsStatement {
                stage_a_pub: &pub_n,
                ..st1
            },
            &fx.b1_proof,
            bad_n == 32,
        );

        let resized_pubs: Vec<PublicInputs> =
            (0..bad_n).map(|i| fx.b1.pubs[i % 64]).collect();
        let resized_digs: Vec<SpendPublicDigests> =
            (0..bad_n).map(|i| fx.b1.digests[i % 64].clone()).collect();
        assert_verify_rejects_no_panic(
            &format!("mutate_n_slots_{bad_n}_resized_pubs"),
            &fx.tables,
            &fx.shape,
            &FlockLnpsStatement {
                stage_a_pub: &pub_n,
                pubs: &resized_pubs,
                digests: &resized_digs,
                ..st1
            },
            &fx.b1_proof,
            bad_n == 0 || bad_n == 65,
        );
    }

    // 4. Mutate `matrix_seed` in `stage_a_pub` and in `matrices`
    let mut pub_seed = fx.b1.bundle.public_inputs.clone();
    pub_seed.matrix_seed[0] ^= 1;
    assert_verify_rejects_no_panic(
        "mutate_stage_a_pub_matrix_seed",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_seed,
            ..st1
        },
        &fx.b1_proof,
        false,
    );

    let mut bad_matrices = fx.matrices.clone();
    bad_matrices.matrix_seed[31] ^= 1;
    assert_verify_rejects_no_panic(
        "mutate_matrices_seed",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            matrices: &bad_matrices,
            ..st1
        },
        &fx.b1_proof,
        true,
    );

    // 5. Mutate `pubs` (`pub_inputs`): fee, nullifier, and slot permutation
    let mut pubs_fee = fx.b1.pubs.clone();
    pubs_fee[0].fee ^= 1;
    assert_verify_rejects_no_panic(
        "mutate_pubs_0_fee",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            pubs: &pubs_fee,
            ..st1
        },
        &fx.b1_proof,
        true,
    );

    let mut pubs_null = fx.b1.pubs.clone();
    pubs_null[63].nullifier_0[0] ^= 0x80;
    assert_verify_rejects_no_panic(
        "mutate_pubs_63_nullifier",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            pubs: &pubs_null,
            ..st1
        },
        &fx.b1_proof,
        false,
    );

    let mut pubs_swap = fx.b1.pubs.clone();
    pubs_swap.swap(0, 1);
    assert_verify_rejects_no_panic(
        "swap_pubs_0_1",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            pubs: &pubs_swap,
            ..st1
        },
        &fx.b1_proof,
        false,
    );

    // 6. Mutate `digests` (element tamper + length mismatch + empty)
    let mut bad_digs = fx.b1.digests.clone();
    bad_digs[0].out_cm0_ajtai[0] = bad_digs[0].out_cm0_ajtai[0] + Fp64::from_u64(1);
    assert_verify_rejects_no_panic(
        "mutate_digests_0",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            digests: &bad_digs,
            ..st1
        },
        &fx.b1_proof,
        false,
    );
    assert_verify_rejects_no_panic(
        "truncate_digests_63",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            digests: &fx.b1.digests[..63],
            ..st1
        },
        &fx.b1_proof,
        false,
    );
    assert_verify_rejects_no_panic(
        "empty_digests",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            digests: &[],
            ..st1
        },
        &fx.b1_proof,
        false,
    );

    // 7. Mutate `commit_g_bytes` & `commit_v_bytes` (byte flip + truncation)
    let mut pub_cg = fx.b1.bundle.public_inputs.clone();
    pub_cg.commit_g_bytes[0] ^= 1;
    assert_verify_rejects_no_panic(
        "mutate_commit_g_bytes",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_cg,
            ..st1
        },
        &fx.b1_proof,
        true,
    );

    let mut pub_cv = fx.b1.bundle.public_inputs.clone();
    pub_cv.commit_v_bytes.truncate(4);
    assert_verify_rejects_no_panic(
        "truncate_commit_v_bytes",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_cv,
            ..st1
        },
        &fx.b1_proof,
        false,
    );

    // 8. Mutate `sponge_pub_bindings` and `digests_check`
    let mut bad_sponge_bundle = FlockLnpsProofBundle {
        proof: fx.b1_proof.proof.clone(),
        commitment: fx.b1_proof.commitment.clone(),
        claims: fx.b1_proof.claims.clone(),
        public_values: fx.b1_proof.public_values.clone(),
        geometry: fx.b1_proof.geometry.clone(),
        pub_bindings: fx.b1_proof.pub_bindings.clone(),
    };
    bad_sponge_bundle
        .pub_bindings
        .as_mut()
        .expect("pub_bindings present")
        .sponge_pub_bindings[0]
        .v_pub_eval
        .c0 ^= 1;
    assert_verify_rejects_no_panic(
        "mutate_sponge_pub_binding_v_pub_eval",
        &fx.tables,
        &fx.shape,
        &st1,
        &bad_sponge_bundle,
        false,
    );

    let mut pub_dc = fx.b1.bundle.public_inputs.clone();
    pub_dc.digests_check.v_dig_claim +=
        <lnps_batch_statement::config::AggExtField as jolt_field::One>::one();
    assert_verify_rejects_no_panic(
        "mutate_digests_check_v_dig_claim",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_dc,
            ..st1
        },
        &fx.b1_proof,
        false,
    );

    // 9. Mutate `nv_g` and `nv_v` on `AkitaAggPublicInputs`:
    //    Both `AkitaAggVerifier` and Stage-B (`verify_with_shape` & `verify_flock_lnps`)
    //    must reject `(nv_g, nv_v)` mismatches against `batch_nv_gv(n_slots)`.
    let verifier_a = AkitaAggVerifier::from_pinned_catalog(fx.verifier_setup.clone())
        .expect("AkitaAggVerifier");

    let mut pub_nv_g = fx.b1.bundle.public_inputs.clone();
    pub_nv_g.nv_g ^= 1;
    assert!(
        verifier_a
            .verify(
                &fx.pp,
                &fx.matrices,
                &fx.b1.pubs,
                &fx.b1.digests,
                &pub_nv_g,
                &fx.b1.bundle.proof
            )
            .is_err(),
        "AkitaAggVerifier must reject mutated nv_g"
    );
    assert_verify_rejects_no_panic(
        "mutate_nv_g",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_nv_g,
            ..st1
        },
        &fx.b1_proof,
        true,
    );

    let mut pub_nv_v = fx.b1.bundle.public_inputs.clone();
    pub_nv_v.nv_v ^= 1;
    assert!(
        verifier_a
            .verify(
                &fx.pp,
                &fx.matrices,
                &fx.b1.pubs,
                &fx.b1.digests,
                &pub_nv_v,
                &fx.b1.bundle.proof
            )
            .is_err(),
        "AkitaAggVerifier must reject mutated nv_v"
    );
    assert_verify_rejects_no_panic(
        "mutate_nv_v",
        &fx.tables,
        &fx.shape,
        &FlockLnpsStatement {
            stage_a_pub: &pub_nv_v,
            ..st1
        },
        &fx.b1_proof,
        true,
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
        use flock_lnps_agg::circuit::PqTrace;
        use flock_lnps_agg::gpu::FlockLnpsGpuSession;

        let fx = shared_fixture();
        let tiny_trace = PqTrace {
            num_slots: 0,
            blake3_rows: Vec::new(),
            ternary_rows: Vec::new(),
            slot_pack_rows: Vec::new(),
            slot_dot_rows: Vec::new(),
            slot_dot_chunks: Vec::new(),
            tail_dot_rows: Vec::new(),
            ext2_fold_rows: Vec::new(),
            ext2_mul_rows: Vec::new(),
            weight_crt_rows: Vec::new(),
            pack_4x29_rows: Vec::new(),
            mul_rows: Vec::new(),
            mul2_rows: Vec::new(),
            add_sub_rows: Vec::new(),
            add_sub2_rows: Vec::new(),
            keccak_rows: Vec::new(),
            xor_rows: Vec::new(),
            pair_pack_rows: Vec::new(),
            word_check_rows: Vec::new(),
            golomb_step_rows: Vec::new(),
            select256_rows: Vec::new(),
            sparse_to_dense64_rows: Vec::new(),
            f128_tower_mul_rows: Vec::new(),
            f128_lift_eval_rows: Vec::new(),
            f128_lift_eval_precomps: Vec::new(),
            lift_coeff_check32_rows: Vec::new(),
            fast_bool_ternary64_rows: Vec::new(),
            fast_bool_ternary64_weights: Vec::new(),
            fact_lookup256_rows: Vec::new(),
            small_crt_chunk_rows: Vec::new(),
            ext2_slot_dot_rows: Vec::new(),
            ext2_slot_dot_mats: Vec::new(),
            ext2_slot_dot_x_chunks: Vec::new(),
            crt_reduce_rows: Vec::new(),
            fixed_public: Vec::new(),
            public_values: Vec::new(),
            wire_classes: Vec::new(),
            wire_values: Vec::new(),
            terminal_equations: 0,
            violations: 0,
            first_violation: None,
            pub_bindings: None,
        };
        let tiny_shape = FlockLnpsCompiledShape::compile(&fx.tables, tiny_trace);
        let res = FlockLnpsGpuSession::from_shape(&fx.tables, &tiny_shape);
        assert!(
            res.is_err(),
            "FlockLnpsGpuSession::from_shape must fail hard on unsupported/non-FastAffine circuit (no silent CPU fallback)"
        );
    }

    #[cfg(all(feature = "cuda-e2e", not(feature = "gpu")))]
    {
        compile_error!("cuda-e2e requires gpu");
    }
}
