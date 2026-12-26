//! Bounded parameter/metadata audit. No witness, commitment, or proof allocation.

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_core::{
    challenger::FsChallenger,
    field::{F128, F256},
    merkle::HashKind,
    pcs::{
        commit::PcsParams,
        ligerito::{
            LigeritoProfile, LigeritoSecurityConfig, SoundnessRegime, embedded_security_config,
            prover_config_for, verifier_config_for,
        },
    },
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, mem::size_of, path::PathBuf};

#[test]
fn m36_fast_strict_registration() {
    let prover = prover_config_for(29, 6, LigeritoProfile::Fast);
    let verifier = verifier_config_for(29, 6, LigeritoProfile::Fast);
    assert!(
        prover.is_ok() && verifier.is_ok(),
        "m36 Fast strict lookup must succeed: prover={prover:?}, verifier={verifier:?}"
    );
    let prover = prover.unwrap();
    let verifier = verifier.unwrap();
    assert_eq!(
        (
            prover.initial_log_msg_cols + prover.initial_k,
            prover.initial_k
        ),
        (29, 6)
    );
    assert_eq!(
        (
            verifier.initial_log_msg_cols + verifier.initial_k,
            verifier.initial_k
        ),
        (29, 6)
    );
}

#[test]
fn m36_fast_existing_api_and_guards() {
    let baseline = LigeritoSecurityConfig::from_toml_str(
        embedded_security_config(35, LigeritoProfile::Fast).unwrap(),
    )
    .unwrap();
    let cfg = LigeritoSecurityConfig::derive_profile(36, LigeritoProfile::Fast)
        .expect("existing m36 Fast derivation");
    cfg.validate().unwrap();
    assert_eq!((cfg.m, cfg.log_n, cfg.initial_k), (36, 29, 6));
    assert_eq!(cfg.target_security_bits, baseline.target_security_bits);
    assert_eq!(cfg.target_security_bits, 100); // Historical field; not strict floors.
    assert_eq!(cfg.analysis_version, baseline.analysis_version);
    assert_eq!(cfg.field, baseline.field);
    assert_eq!(cfg.field, "f256");
    assert_eq!(cfg.hash, baseline.hash);
    assert_eq!(cfg.hash, "blake3");
    assert_eq!(cfg.levels[0].log_inv_rate, 1);
    let toml = cfg.to_toml_string().unwrap();
    assert_eq!(
        embedded_security_config(36, LigeritoProfile::Fast),
        Some(toml.as_str())
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(toml.as_bytes())),
        "341aaa6efca8fea738b5380cc85479543b714fa0e9929e2eeca7222cdd258fbc"
    );
    let reload = LigeritoSecurityConfig::from_toml_str(&toml).unwrap();
    assert_eq!(reload.to_toml_string().unwrap(), toml);
    let (pv, vv) = reload.to_prover_verifier_configs().unwrap();
    pv.validate_stratified().unwrap();
    vv.validate_stratified().unwrap();
    assert_eq!(pv.initial_k, 6);
    assert_eq!(pv.recursive_ks, vec![4; 6]);
    assert_eq!(cfg.final_block.yr_log_n, 5);
    assert_eq!(
        cfg.initial_k
            + pv.recursive_ks.iter().map(|k| k - 1).sum::<usize>()
            + cfg.final_block.yr_log_n,
        cfg.log_n
    );
    assert_eq!(pv.level_block_logs(), vec![24, 23, 22, 21, 20, 19, 18]);
    assert_eq!(pv.level_block_logs(), vv.level_block_logs());
    assert_eq!(pv.stratified, vv.stratified);
    assert_eq!(
        pv.stratified
            .iter()
            .map(|s| s.cap_depth())
            .collect::<Vec<_>>(),
        vec![7, 6, 5, 5, 4, 4, 4]
    );
    assert_eq!(pv.queries.iter().sum::<usize>(), 483);
    assert_eq!(pv.ood_samples.iter().sum::<usize>(), 13);
    assert_eq!(HashKind::default(), HashKind::Blake3);
    assert_eq!(FsChallenger::new(b"d").hash_kind(), HashKind::Blake3);
    assert_eq!(
        pv.merkle_hash,
        baseline.to_prover_verifier_configs().unwrap().0.merkle_hash
    );
    assert_eq!(pv.queries, vv.queries);
    assert_eq!(pv.log_inv_rates, vv.log_inv_rates);
    assert_eq!(pv.grinding_bits, vv.grinding_bits);
    assert_eq!(pv.fold_grinding_bits, vv.fold_grinding_bits);
    assert_eq!(pv.claim_batch_grinding_bits, vv.claim_batch_grinding_bits);
    assert_eq!(
        pv.consistency_batch_grinding_bits,
        vv.consistency_batch_grinding_bits
    );
    assert_eq!(pv.ood_samples, vv.ood_samples);
    let mut guards = Vec::new();
    let mut reject = |label: String, bad: LigeritoSecurityConfig, expected: &str| {
        let error = bad.validate().expect_err(&label);
        assert!(error.contains(expected), "{label}: {error}");
        assert!(LigeritoSecurityConfig::from_toml_str(&bad.to_toml_string().unwrap()).is_err());
        guards.push(json!({"guard": label, "error": error}));
    };
    let mut exact = Vec::new();
    for (i, lv) in cfg.levels.iter().enumerate() {
        assert_eq!(lv.regime, SoundnessRegime::JohnsonOod);
        assert_eq!(lv.eta, Some(0.02));
        assert_eq!(lv.grinding_bits, 16);
        let (pg, query) = lv.paper_predicted_bits();
        let ood = lv.paper_predicted_ood_bits(i == 0).unwrap();
        assert!(pg + lv.fold_grinding_bits as f64 > 128.0);
        assert!(query + lv.grinding_bits as f64 > 128.0);
        assert!(ood > 128.0);
        exact.push(json!({"level": i, "mca_after_grind_bits": pg + lv.fold_grinding_bits as f64,
            "query_after_grind_bits": query + lv.grinding_bits as f64, "ood_bits": ood,
            "algebraic_exact_floors": "existing validate(): claim, sumcheck, consistency >128; private prediction API"}));
        let mut bad = cfg.clone();
        bad.levels[i].queries -= 1;
        bad.levels[i].expected_eps_query_bits = bad.levels[i].paper_predicted_bits().1;
        reject(
            format!("L{i}: one fewer query, diagnostic recomputed"),
            bad,
            "query soundness",
        );
        let mut bad = cfg.clone();
        bad.levels[i].grinding_bits = 0;
        reject(
            format!("L{i}: remove query grinding"),
            bad,
            "query soundness",
        );
        let mut bad = cfg.clone();
        bad.levels[i].claim_batch_grinding_bits -= 1;
        reject(
            format!("L{i}: one fewer claim grind bit"),
            bad,
            "claim_batch_grinding_bits",
        );
        let mut bad = cfg.clone();
        bad.levels[i].consistency_batch_grinding_bits -= 1;
        reject(
            format!("L{i}: one fewer consistency grind bit"),
            bad,
            "consistency_batch_grinding_bits",
        );
        let mut bad = cfg.clone();
        bad.levels[i].ood_samples -= 1;
        reject(
            format!("L{i}: one fewer OOD sample"),
            bad,
            "binding requires",
        );
    }
    let mut bad = cfg.clone();
    bad.field = "f128".into();
    reject("wrong fold field".into(), bad, "must be f256");
    let mut bad = cfg.clone();
    bad.hash = "invalid".into();
    reject("unknown hash".into(), bad, "hash");
    let mut bad = cfg.clone();
    bad.log_n -= 1;
    reject("wrong packed domain".into(), bad, "LOG_PACKING");
    let mut bad = cfg.clone();
    bad.levels[0].log_num_interleaved -= 1;
    reject("wrong L0 lanes".into(), bad, "log_num_interleaved");
    let mut bad = cfg.clone();
    bad.analysis_version = "invalid".into();
    reject(
        "unknown analysis".into(),
        bad,
        "unrecognized analysis_version",
    );
    assert_eq!(guards.len(), 40);
    for profile in [
        LigeritoProfile::Fast100,
        LigeritoProfile::Slim,
        LigeritoProfile::Slim100,
        LigeritoProfile::Secure,
    ] {
        assert!(embedded_security_config(36, profile).is_none());
        assert!(
            prover_config_for(29, 6, profile)
                .unwrap_err()
                .contains("no security config registered")
        );
        assert!(
            verifier_config_for(29, 6, profile)
                .unwrap_err()
                .contains("no security config registered")
        );
    }
    // m37..m44 are registered for Fast only.
    for m in 37..=44 {
        let log_n = m - 7;
        assert!(embedded_security_config(m, LigeritoProfile::Fast).is_some());
        let prover = prover_config_for(log_n, 6, LigeritoProfile::Fast).unwrap();
        let verifier = verifier_config_for(log_n, 6, LigeritoProfile::Fast).unwrap();
        assert_eq!(prover.initial_log_msg_cols + prover.initial_k, log_n);
        assert_eq!(verifier.initial_log_msg_cols + verifier.initial_k, log_n);
        for profile in [
            LigeritoProfile::Fast100,
            LigeritoProfile::Slim,
            LigeritoProfile::Slim100,
            LigeritoProfile::Secure,
        ] {
            assert!(embedded_security_config(m, profile).is_none());
            assert!(
                prover_config_for(log_n, 6, profile)
                    .unwrap_err()
                    .contains("no security config registered")
            );
            assert!(
                verifier_config_for(log_n, 6, profile)
                    .unwrap_err()
                    .contains("no security config registered")
            );
        }
    }
    // m45 is above every registered dimension, for every profile.
    for profile in [
        LigeritoProfile::Fast,
        LigeritoProfile::Fast100,
        LigeritoProfile::Slim,
        LigeritoProfile::Slim100,
        LigeritoProfile::Secure,
    ] {
        assert!(embedded_security_config(45, profile).is_none());
        assert!(
            prover_config_for(38, 6, profile)
                .unwrap_err()
                .contains("no security config registered")
        );
        assert!(
            verifier_config_for(38, 6, profile)
                .unwrap_err()
                .contains("no security config registered")
        );
    }
    for batch in [0, 5, 7] {
        for err in [
            prover_config_for(29, batch, LigeritoProfile::Fast).unwrap_err(),
            verifier_config_for(29, batch, LigeritoProfile::Fast).unwrap_err(),
        ] {
            assert!(err.contains("initial_k=6"));
        }
    }
    let wrong_batch = prover_config_for(28, 5, LigeritoProfile::Fast).unwrap_err();
    assert!(wrong_batch.contains("log_batch_size=5"));
    assert!(prover_config_for(28, 6, LigeritoProfile::Fast).is_ok());
    assert!(verifier_config_for(28, 6, LigeritoProfile::Fast).is_ok());
    assert!(verifier_config_for(28, 5, LigeritoProfile::Fast).is_err());
    let mut sizes = Vec::new();
    for (label, dense_words) in [
        ("old baseline", 366_728_865usize),
        ("old combined", 330_200_131),
    ] {
        let lanes = dense_words.div_ceil(1 << 23);
        let mut params = PcsParams {
            m: 36,
            log_inv_rate: 1,
            log_batch_size: 6,
            profile: LigeritoProfile::Fast,
            num_lanes: Some(lanes),
            merkle_hash: pv.merkle_hash,
        };
        assert_eq!(params.log_dim(), 23);
        assert_eq!(params.n_positions(), 1 << 24);
        for hash in [HashKind::Blake3, HashKind::Sha256] {
            params.merkle_hash = hash;
            let prover = params.ligerito_prover_config().unwrap();
            let verifier = params.ligerito_verifier_config().unwrap();
            prover.validate_stratified().unwrap();
            verifier.validate_stratified().unwrap();
            assert_eq!(prover.merkle_hash, hash);
            assert_eq!(verifier.merkle_hash, hash);
            assert_eq!(prover.initial_k, 6);
            assert_eq!(verifier.initial_k, 6);
            assert_eq!(prover.stratified, pv.stratified);
            assert_eq!(verifier.stratified, vv.stratified);
        }
        params.log_batch_size = 5;
        assert!(params.ligerito_prover_config().is_err());
        assert!(params.ligerito_verifier_config().is_err());
        params.log_batch_size = 6;
        sizes.push(json!({"label": label, "dense_words": dense_words, "lanes": params.num_ntts(),
            "message_bytes": params.msg_len_f128() * size_of::<F128>(),
            "codeword_bytes": params.codeword_len_f128() * size_of::<F128>(),
            "merkle_leaves": params.n_leaves(), "leaf_bytes": params.leaf_size_bytes(),
            "dense_virtual_words": 1usize << 29, "f128_bytes": size_of::<F128>(), "f256_bytes": size_of::<F256>()}));
    }
    let report = json!({"config": cfg, "exact_public_predictions": exact, "negative_guards": guards,
        "negative_guard_count": guards.len(), "strict_m36_prover_and_verifier": "registered",
        "strict_m35_wrong_batch_error": wrong_batch, "metadata_only_old_shapes": sizes,
        "roundtrip": "pass", "prover_verifier_conversion": "pass", "proofs_run": 0});
    if let Some(out) = std::env::var_os("SNARKPACK_CAPACITY_OUTDIR") {
        let out = PathBuf::from(out);
        assert!(out.is_absolute());
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join("m36_fast.proposed.toml"), &toml).unwrap();
        assert_eq!(
            LigeritoSecurityConfig::from_toml_str(
                &fs::read_to_string(out.join("m36_fast.proposed.toml")).unwrap()
            )
            .unwrap()
            .to_toml_string()
            .unwrap(),
            toml
        );
        fs::write(
            out.join("parameter-report.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    println!(
        "m36 Fast PASS; {} negative mutations rejected; strict prover/verifier registration present; metadata={sizes:?}",
        guards.len()
    );
}

#[test]
#[ignore = "external old-geometry audit; requires SNARKPACK_CAPACITY_OUTDIR and both geometry JSON inputs"]
fn old_shape_allocation_metadata_only() {
    use flock_core::{
        r1cs::SparseBinaryMatrix,
        schedule::{Registry, TableClass, TableType},
        union::UnionInstance,
        zerocheck::SPARSE_TAIL_GATE,
    };
    let out = std::env::var_os("SNARKPACK_CAPACITY_OUTDIR").expect(
        "old-geometry audit requires SNARKPACK_CAPACITY_OUTDIR and both geometry JSON inputs",
    );
    let out = PathBuf::from(out);
    let mut reports = Vec::new();
    for label in ["baseline", "combined"] {
        let input: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(out.join(format!("old-{label}-geometry.json"))).unwrap(),
        )
        .unwrap();
        let get = |v: &serde_json::Value, key: &str| v[key].as_u64().unwrap() as usize;
        let mut tables = input["tables"].as_array().unwrap().clone();
        tables.sort_by_key(|v| std::cmp::Reverse(get(v, "width")));
        // Empty matrices: metadata only; no relation construction or proof.
        let stub = || SparseBinaryMatrix::new(0, 0, Vec::new());
        let types = tables
            .iter()
            .map(|v| TableType {
                k_log: get(v, "width").ilog2() as usize,
                useful_bits: get(v, "useful_bits"),
                a_0: stub(),
                b_0: stub(),
                c_0: stub(),
                const_pin: None,
                class: TableClass::Boolean,
                io_schema: Vec::new(),
            })
            .collect();
        let capacity = get(&input, "capacity");
        let reg = Registry::new(types, capacity.ilog2() as usize);
        let union = UnionInstance::new(&reg, tables.iter().map(|v| get(v, "rows")).collect());
        assert_eq!(union.dense_words(), get(&input, "dense_words"));
        assert_eq!(union.committed_words(), get(&input, "committed_words"));
        assert_eq!(union.packed_len() * 128, get(&input, "padded_bits"));
        assert_eq!(union.commit_lanes(6), Some(get(&input, "lanes")));
        assert!(!union.compaction_is_identity());
        let padding = union.boolean_padding_spec();
        let live64: usize = padding
            .useful_block_intervals(6)
            .iter()
            .map(|(s, e)| e - s)
            .sum();
        let pairs = padding.useful_block_intervals(7);
        let live128: usize = pairs.iter().map(|(s, e)| e - s).sum();
        assert_eq!(live128, union.dense_words());
        let domain = 1usize << (union.m_bool() - 6);
        assert!(padding.as_single_run().is_none() && live64 * SPARSE_TAIL_GATE <= domain);
        let generic_width: usize = tables
            .iter()
            .filter(|v| v["kind"] != "Blake3")
            .map(|v| get(v, "width"))
            .sum();
        let generic_three = 3 * generic_width * capacity / 8;
        let codeword = get(&input, "lanes") * (1usize << 24) * size_of::<F128>();
        let merkle = ((2usize << 24) - 1) * 32;
        let commit_lower = generic_three + 16 * union.committed_words() + codeword + merkle;
        reports.push(json!({"scope": "old-schedule metadata with empty matrices; no new relation geometry",
            "label": label, "padded_buffer_bytes": union.packed_len() * 16,
            "generic_three_touched_bytes": generic_three, "stripe_logical_bytes": get(&input,"width_sum")*capacity/8,
            "dense_q_bytes": union.committed_words()*16, "codeword_bytes":codeword, "merkle_bytes":merkle,
            "commit_touched_payload_lower_bytes":commit_lower,
            "commit_lower_with_20pct_and_8gib_bytes": (commit_lower*6).div_ceil(5)+(8usize<<30),
            "sparse_tail_gate_default":SPARSE_TAIL_GATE, "live64":live64, "live128_pairs":live128,
            "sparse_round2_two_output_bytes":2*2*live128*16,
            "initial_pingpong_bytes":2*live128*16,
            "first_sparse_tail_replacement_requested_bytes":2*(2*live128+2*pairs.len()+2)*16,
            "pair_interval_count":pairs.len(), "fold_domain":domain}));
    }
    fs::write(
        out.join("allocation-metadata.json"),
        serde_json::to_string_pretty(&reports).unwrap(),
    )
    .unwrap();
    println!("old-shape metadata PASS; no witness/CSR/commit/proof buffers");
}
