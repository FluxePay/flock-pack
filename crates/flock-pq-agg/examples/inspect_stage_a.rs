use akita_config::TrustedScheduleCatalog;
use akita_params::{
    ChunkedWitnessCfg, OpeningClaimsLayout, PolynomialGroupLayout, RelationQuotientPlan,
    RelationWitnessGeometry, ScheduleLookupKey, WitnessLayout,
};
use akita_types::{
    PreparedRelationAddress, SetupContributionGroupInputs, SetupContributionPlan,
    shared_setup_fold_gadget,
};
use fluxe_batch_statement::config::{
    FluxeBaseField, FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
};
use jolt_field::{CanonicalEncoding, One};

fn inspect_level(
    label: &str,
    lp: &akita_params::CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    next_d: usize,
    out_w: usize,
) {
    let geom = lp
        .relation_address_geometry(opening_batch, 2, next_d, out_w)
        .unwrap();
    let lane_vars = geom.relation_lane_variable_count();
    let coeff_vars = geom.relation_coefficient_variable_count();
    let n_groups = opening_batch.num_groups();
    let order = opening_batch.root_group_order().unwrap();
    let mut g_inputs = Vec::new();
    for &g in &order {
        let glp = lp.group_params(opening_batch, g).unwrap();
        g_inputs.push(SetupContributionGroupInputs {
            group_id: g,
            num_claims: 1,
            depth_fold: glp.num_digits_fold(),
            a_row_start: lp.a_row_range(opening_batch, g).unwrap().start,
            b_row_start: lp.commitment_row_range(opening_batch, g).unwrap().start,
        });
    }
    let rel_geom = match RelationWitnessGeometry::for_level(lp, opening_batch, 2) {
        Ok(g) => g,
        Err(e) => {
            println!("  {label}: RelationWitnessGeometry err={e:?}");
            return;
        }
    };
    let q_plan = match RelationQuotientPlan::for_field_bits(lp, FluxeBaseField::MODULUS_BITS) {
        Ok(q) => q,
        Err(e) => {
            println!("  {label}: RelationQuotientPlan err={e:?}");
            return;
        }
    };
    let w_layout = match WitnessLayout::new(
        lp,
        opening_batch,
        &rel_geom,
        lp.witness_chunk.num_chunks,
        q_plan,
    ) {
        Ok(w) => w,
        Err(e) => {
            println!("  {label}: WitnessLayout err={e:?}");
            return;
        }
    };
    let fold_gadget = shared_setup_fold_gadget::<FluxeBaseField>(lp, opening_batch, &g_inputs);
    let eq_tau1 = vec![FluxeExtField::one(); 1 << lp.relation_row_index_num_vars(opening_batch).unwrap()];
    let x_chal = vec![FluxeExtField::one(); lane_vars];
    let plan = match SetupContributionPlan::prepare::<FluxeBaseField>(
        lp,
        opening_batch,
        2,
        eq_tau1.into(),
        &w_layout,
        &g_inputs,
        PreparedRelationAddress::new(&x_chal).unwrap(),
        fold_gadget.as_deref(),
        geom,
    ) {
        Ok(p) => p,
        Err(e) => {
            println!("  {label}: SetupContributionPlan err={e:?}");
            return;
        }
    };
    let pg = plan.projection_geometry();
    let mut b_cov = 0usize;
    let mut a_req_sum = 0usize;
    for group in plan.groups() {
        let b_cov_g: usize = group
            .physical_b()
            .weight_segments()
            .iter()
            .map(|s| s.len * group.b_ratio())
            .sum();
        b_cov += b_cov_g;
        let a_req = group.a_row_weights().len() * group.z_cols() * group.a_ratio();
        a_req_sum += a_req;
    }
    let gp = lp.group_params_geometry(opening_batch, 0).unwrap();
    let fam = gp.fold_challenge_family().unwrap();
    let stream = fam.stream(gp.num_live_blocks()).unwrap();
    let in_lb = gp.profile.inner_digits().log_basis;
    let out_lb = lp.open().digits.log_basis;
    let l2_route = gp.inner_commit_matrix_params().security_route();
    println!(
        "  {label}: base_d={} required_rings={} natural_field_len={} mode={:?} opening={:?} chal=(d={}, pm1={}, pm2={}, rej={:?}, cand={}, cbits={}, mlen={}) in_lb={in_lb} out_lb={out_lb} route={l2_route:?}",
        pg.base_ring_dim(),
        pg.required(),
        pg.natural_field_len(),
        lp.ring_relation_mode,
        gp.opening_method(),
        fam.ring_d(),
        fam.config().count_pm1,
        fam.config().count_pm2,
        fam.rejection(),
        stream.candidates(),
        stream.candidate_bits(),
        stream.message_len(),
    );
}

fn main() {
    let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
        PINNED_SCHEDULE_ARTIFACT_BYTES,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .unwrap();
    for nv in [21usize, 30usize] {
        let row = catalog
            .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(nv, 1)))
            .unwrap();
        let sched = row.schedule();
        println!("=== nv={nv} SetupContributionPlan breakdown ===");
        let root_layout = row.profiles().opening_layout().unwrap();
        inspect_level(
            "root",
            &sched.root_fold().params,
            &root_layout,
            sched.recursive_folds[0].params.d_a(),
            sched.root_fold().output_witness_len,
        );
        for (i, rf) in sched.recursive_folds.iter().enumerate() {
            let next_d = sched
                .recursive_folds
                .get(i + 1)
                .map(|n| n.params.d_a())
                .unwrap_or_else(|| sched.terminal.d_a());
            let v_num = rf.params.recursive_opening_num_vars().unwrap();
            let layout = if let Some(sp) = rf.params.setup_prefix() {
                println!("  rec[{i}] setup_prefix={sp:?} v_num={v_num}");
                OpeningClaimsLayout::from_groups(vec![
                    PolynomialGroupLayout::new(23, 1),
                    PolynomialGroupLayout::new(v_num, 1),
                ])
                .unwrap()
            } else {
                OpeningClaimsLayout::new(v_num, 1).unwrap()
            };
            inspect_level(
                &format!("rec[{i}] ({:?})", rf.predecessor_setup_contribution_mode()),
                &rf.params,
                &layout,
                next_d,
                rf.output_witness_len,
            );
        }
        let tfam = sched.terminal.fold_challenge_family().unwrap();
        let tstream = tfam.stream(sched.terminal.blocks.live_blocks).unwrap();
        println!(
            "  terminal: d_a={} blocks={:?} inner_width={} shape={:?} l2_cap={:?} tfam=(d={}, pm1={}, pm2={}, rej={:?}, cand={}, mlen={})",
            sched.terminal.d_a(),
            sched.terminal.blocks,
            sched.terminal.inner_width(),
            sched.terminal.response_shape.layout.groups,
            sched.terminal.response_l2_sq_cap(),
            tfam.ring_d(),
            tfam.config().count_pm1,
            tfam.config().count_pm2,
            tfam.rejection(),
            tstream.candidates(),
            tstream.message_len(),
        );
    }
    if false {
        return;
    }
    use fluxe_batch_statement::config::DEFAULT_BZ_SQ;
    use fluxe_batch_statement::witness::{
        BatchPublicMatrices, BatchWitnessData, synthesize_valid_client_slot,
    };
    use fluxe_stage_a_prover::StageAProver;
    use pq_wire::DUMMY_NOOP_PUB;

    let matrices = BatchPublicMatrices::from_seed([0x11; 32]);
    let slots: Vec<_> = (0..64)
        .map(|i| synthesize_valid_client_slot(&matrices, i as u64 + 1, DUMMY_NOOP_PUB, false))
        .collect();
    let witness = BatchWitnessData::pack(&slots, DEFAULT_BZ_SQ).unwrap();
    let prover = StageAProver::from_pinned_catalog(21).unwrap();
    let session = b"FLUXE-PQ-STAGE-A-TEST";
    let bundle = prover.prove_witness(&matrices, &witness, session).unwrap();
    let verifier = prover.local_verifier().unwrap();

    akita_transcript::clear_thread_events();
    verifier
        .verify(&matrices, &bundle.public_inputs, &bundle.proof, session)
        .unwrap();
    let events = akita_transcript::thread_events();
    let ranges = akita_transcript::thread_proof_ranges();
    println!("=== Real N=64 StageA verify transcript ===");
    println!(
        "  embedded_transcript={} B, pcs_proof_bytes={}, sc_proof_bytes={}, events={}, ranges={}",
        bundle.proof.embedded_transcript.len(),
        bundle.proof.pcs_proof_bytes,
        bundle.proof.sumcheck_proof_bytes,
        events.len(),
        ranges.len(),
    );
    for (idx, ev) in events.iter().enumerate() {
        println!("  ev[{idx}]: {ev:?}");
    }
    println!("  ... total events = {}", events.len());
}
