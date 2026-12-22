#![cfg(feature = "gpu")]
//! Stage-B Blackwell (`sm_120`) GPU Prover Module (`flock-cuda-ffi` / `cuda-ghash`).
//!
//! Compiles a [`PreparedStageB`] union circuit into a `UnionGpuContext`, registers all
//! `ProgramTape::Compact` boolean table `GateProgram`s for direct-to-`d_q` GPU witness
//! packing (and native `Blake3Gpu` packing for `TableKind::Blake3`, failing hard if any live
//! table is not GPU-packable), executes the full 5-phase GPU proving pipeline
//! (`commit -> zerocheck -> lincheck -> wiring Product-GKR -> merged opening + affine Ligerito`),
//! and deserializes the canonical bincode v1 `(R1csProofCircuitMerged, Commitment)` proof
//! into a [`StageBProofBundle`] compatible with `verify_stage_b` / `verify_ligerito_union_circuit`.

use std::time::Instant;

use bincode::Options;
use flock_core::{
    circuit::CellSlot,
    merkle::HashKind,
    pcs::{Commitment, PcsParams, jagged::rectangular_prefix_columns, ligerito::LigeritoProfile},
    proof::{R1csProofCircuitMerged, UnionClassClaims},
    r1cs::SparseBinaryMatrix,
    union::UnionInstance,
    zerocheck::K_SKIP,
};
use flock_cuda_ffi::union_ffi::{
    FLOCK_MAX_LADDERS, FLOCK_MAX_STRATA, FLOCK_UNION_ABI_VERSION, FlockBlake3Input,
    FlockCellSlotDesc, FlockCellSlotKind, FlockF128, FlockGpuPackMode, FlockGpuPackTableInput,
    FlockGrindingConfig, FlockHashKind, FlockLiveInterval, FlockPackGate, FlockPackProgramDesc,
    FlockPaddingRun, FlockPcsConfig, FlockPcsProfileKind, FlockQInput, FlockTableDesc,
    FlockUnionCtxConfig, FlockWiringDesc, UnionGpuContext,
};
use flock_field::F128;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, ParallelExtend, ParallelIterator,
    ParallelSliceMut,
};

use crate::{
    backend::{PreparedStageB, STAGE_B_DOMAIN, StageBProofBundle, pcs_params, program_for_kind},
    circuit::{PqTables, PqTrace, TableKind},
    tables::{
        CompactGate, Fp64Ext2FoldTable, Fp64Ext2MulTable, Fp64ModAddSub2Table, Fp64ModAddSubTable,
        Fp64Mul2Table, Fp64PseudoMersenneMulTable, Fp64SlotDotTable, Fp64TailDotTable,
        GateProgram, GolombStepTable, NO_REG_WIDE, ProgramTape, TernaryFsDeriveTable,
        Word64CheckTable,
    },
};

// Compile-time ABI guard ensuring `CompactGate` can be zero-copy cast to `FlockPackGate`.
const _: () = {
    assert!(core::mem::size_of::<CompactGate>() == core::mem::size_of::<FlockPackGate>());
    assert!(
        core::mem::offset_of!(CompactGate, gate_dst)
            == core::mem::offset_of!(FlockPackGate, gate_dst)
    );
    assert!(
        core::mem::offset_of!(CompactGate, expr0_dst)
            == core::mem::offset_of!(FlockPackGate, expr0_dst)
    );
    assert!(
        core::mem::offset_of!(CompactGate, expr1_dst)
            == core::mem::offset_of!(FlockPackGate, expr1_dst)
    );
    assert!(
        core::mem::offset_of!(CompactGate, tag) == core::mem::offset_of!(FlockPackGate, tag)
    );
    assert!(
        core::mem::offset_of!(CompactGate, len0) == core::mem::offset_of!(FlockPackGate, len0)
    );
    assert!(
        core::mem::offset_of!(CompactGate, len1) == core::mem::offset_of!(FlockPackGate, len1)
    );
};

/// Host + GPU phase timing and VRAM telemetry for a Stage-B GPU proof run.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageBGpuTiming {
    pub ctx_create_ns: u128,
    pub pack_ns: u128,
    pub prove_ns: u128,
    pub commit_ns: u64,
    pub zerocheck_ns: u64,
    pub lincheck_ns: u64,
    pub wiring_ns: u64,
    pub merged_open_ns: u64,
    pub gpu_total_ns: u64,
    pub peak_vram_bytes: u64,
}

fn csr_from_sparse(m: &SparseBinaryMatrix) -> (Vec<u32>, Vec<u32>) {
    let nnz: usize = m.rows.iter().map(Vec::len).sum();
    let mut row_ptr = Vec::with_capacity(m.num_rows + 1);
    let mut col_idx = Vec::with_capacity(nnz);
    row_ptr.push(0u32);
    for row in m.rows.iter() {
        for &c in row {
            col_idx.push(c as u32);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    assert_eq!(row_ptr.len(), m.num_rows + 1);
    (row_ptr, col_idx)
}

/// Build a [`UnionGpuContext`] for `prepared` and register all eligible `ProgramTape::Compact`
/// GPU witness-pack programs.
pub(crate) fn build_union_gpu_context(
    tables: &PqTables,
    prepared: &PreparedStageB,
    union: &UnionInstance<'_>,
    params: &PcsParams,
) -> Result<UnionGpuContext, String> {
    build_union_gpu_context_parts(
        tables,
        &prepared.order,
        &prepared.registry,
        &prepared.circuit,
        &prepared.counts,
        prepared.trace.public_values.len(),
        union,
        params,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_union_gpu_context_parts(
    tables: &PqTables,
    order: &[TableKind; crate::circuit::NUM_TABLE_KINDS],
    registry: &flock_core::schedule::Registry,
    circuit: &flock_core::circuit::Circuit,
    counts: &[usize],
    num_public_vals: usize,
    union: &UnionInstance<'_>,
    params: &PcsParams,
) -> Result<UnionGpuContext, String> {
    let nu = registry.nu();
    let m_total = union.m_total();
    let m_bool = union.m_bool();
    let nb = union.num_boolean();

    if nb == 0 || union.has_element() {
        return Err("GPU union prover supports boolean-only union circuits".into());
    }
    if nb != order.len() || nb != counts.len() {
        return Err(format!(
            "boolean table count mismatch: nb={nb}, order={}, counts={}",
            order.len(),
            counts.len()
        ));
    }
    if !circuit.check_instance(union) {
        return Err("Stage-B circuit does not match UnionInstance".into());
    }
    if num_public_vals != circuit.num_public() {
        return Err(format!(
            "public value count {} != circuit.num_public() {}",
            num_public_vals,
            circuit.num_public()
        ));
    }
    if nu < 6 || m_bool < 13 || m_bool < nu + 7 || m_total < m_bool {
        return Err(format!(
            "unsupported GPU union dimensions: nu={nu}, m_bool={m_bool}, m_total={m_total} \
             (require nu >= 6, m_bool >= max(13, nu + 7), m_total >= m_bool)"
        ));
    }
    if !matches!(
        params.profile,
        LigeritoProfile::FastAffine | LigeritoProfile::SlimAffine
    ) {
        return Err(format!(
            "GPU union prover requires FastAffine/SlimAffine profile (dense_m >= 24), got {:?} (dense_m={})",
            params.profile, params.m
        ));
    }
    if params.merkle_hash != HashKind::Blake3 {
        return Err(format!(
            "GPU union prover requires Blake3 Merkle hash, got {:?}",
            params.merkle_hash
        ));
    }
    if rectangular_prefix_columns(&union.jagged_heights(), union.n_log()).is_some() {
        return Err(
            "rectangular_prefix_columns configuration is unsupported on GPU; use CPU prover".into(),
        );
    }

    let dense_slots = union.boolean_dense_slots();

    // Build all CSR buffers up front so backing Vecs cannot reallocate while raw pointers are held.
    let mut csr_storage: Vec<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::with_capacity(nb);
    for t in 0..nb {
        let ty = &registry.types()[t];
        let (a_row_ptr, a_col_idx) = csr_from_sparse(&ty.a_0);
        let (b_row_ptr, b_col_idx) = csr_from_sparse(&ty.b_0);
        csr_storage.push((a_row_ptr, a_col_idx, b_row_ptr, b_col_idx));
    }

    let mut table_descs = Vec::with_capacity(nb);
    for (t, (a_rp, a_ci, b_rp, b_ci)) in csr_storage.iter().enumerate() {
        let ty = &registry.types()[t];
        let slot = &registry.slots()[t];
        let dense_slot = &dense_slots[t];
        table_descs.push(FlockTableDesc {
            k_log: ty.k_log as u32,
            useful_bits: ty.useful_bits as u32,
            slot_offset_bits: slot.offset as u64,
            n_t: counts[t] as u64,
            dense_word_start: dense_slot.dense_word_start as u64,
            used_cols: dense_slot.used_cols as u32,
            const_pin_col: ty.const_pin.map(|c| c as i32).unwrap_or(-1),
            slot_prefix: slot.prefix as u64,
            slot_prefix_bits: slot.prefix_bits as u32,
            _pad0: 0,
            a_num_rows: ty.a_0.num_rows as u32,
            a_num_cols: ty.a_0.num_cols as u32,
            a_nnz: a_ci.len() as u64,
            a_row_ptr: a_rp.as_ptr(),
            a_col_idx: a_ci.as_ptr(),
            a_csc_col_ptr: core::ptr::null(),
            a_csc_row_idx: core::ptr::null(),
            b_num_rows: ty.b_0.num_rows as u32,
            b_num_cols: ty.b_0.num_cols as u32,
            b_nnz: b_ci.len() as u64,
            b_row_ptr: b_rp.as_ptr(),
            b_col_idx: b_ci.as_ptr(),
            b_csc_col_ptr: core::ptr::null(),
            b_csc_row_idx: core::ptr::null(),
        });
    }

    let bool_padding_spec = union.boolean_padding_spec();
    let mut bool_padding_runs: Vec<FlockPaddingRun> = bool_padding_spec
        .runs()
        .iter()
        .map(|r| FlockPaddingRun {
            k_log: r.k_log as u32,
            _pad0: 0,
            useful_bits_per_block: r.useful_bits_per_block as u64,
            n_blocks: r.n_blocks as u64,
        })
        .collect();
    if bool_padding_runs.is_empty() {
        bool_padding_runs.push(FlockPaddingRun {
            k_log: m_bool as u32,
            _pad0: 0,
            useful_bits_per_block: 0,
            n_blocks: 1,
        });
    }

    let union_padding_spec = union.padding_spec();
    let union_padding_runs: Vec<FlockPaddingRun> = union_padding_spec
        .runs()
        .iter()
        .map(|r| FlockPaddingRun {
            k_log: r.k_log as u32,
            _pad0: 0,
            useful_bits_per_block: r.useful_bits_per_block as u64,
            n_blocks: r.n_blocks as u64,
        })
        .collect();

    let live_intervals: Vec<FlockLiveInterval> = bool_padding_spec
        .useful_intervals()
        .into_iter()
        .map(|(start, end)| FlockLiveInterval {
            start: start as u64,
            end: end as u64,
        })
        .collect();

    // Circuit wiring descriptor
    let cells = circuit.cells();
    let mu = cells.mu();
    if mu > 31 {
        return Err(format!(
            "circuit cell space mu={mu} exceeds GPU u32 sigma limit (mu <= 31)"
        ));
    }
    let c_bits = cells.c_bits();
    let num_cell_slots = 1usize << c_bits;
    let num_gate_slots = cells.num_gate_slots();
    let num_public_slots = cells.num_public_slots();
    let num_public = circuit.num_public();

    let gathered_slots: Vec<u32> = circuit
        .gathered_slots()
        .into_iter()
        .map(|i| i as u32)
        .collect();
    let public_col_slots: Vec<u32> = circuit
        .public_columns()
        .map(|(i, _)| i as u32)
        .collect();

    let mut is_gathered = vec![false; num_cell_slots];
    for &iota in &gathered_slots {
        is_gathered[iota as usize] = true;
    }
    let mut is_public_col = vec![false; num_cell_slots];
    for &iota in &public_col_slots {
        is_public_col[iota as usize] = true;
    }

    let mut cell_slots = Vec::with_capacity(num_cell_slots);
    let mut gkr_owner_slots = vec![0u32; num_cell_slots];
    for (iota, slot_kind) in cells.slots().iter().enumerate() {
        let gkr_slot = circuit.gkr_slot(iota);
        gkr_owner_slots[gkr_slot] = iota as u32;
        let desc = match *slot_kind {
            CellSlot::Gate { ty, word } => {
                let live_count = counts[ty].min(1usize << nu) as u64;
                let dense_q_base = union.dense_col_base(ty, word.word_col).ok_or_else(|| {
                    format!(
                        "gate slot iota={iota} (ty={ty}, word_col={}) outside used_cols",
                        word.word_col
                    )
                })? as u64;
                let padded_word_base = cells.gate_word_addr(iota, 0) as u64;
                let reg_slot = registry.slots()[ty];
                let reg_ty = &registry.types()[ty];
                FlockCellSlotDesc {
                    kind: FlockCellSlotKind::Gate as u8,
                    pruned: u8::from(!is_gathered[iota] && !is_public_col[iota]),
                    is_gathered: u8::from(is_gathered[iota]),
                    is_public_col: u8::from(is_public_col[iota]),
                    ty_or_pub_idx: ty as u32,
                    word_col: word.word_col as u32,
                    gkr_slot: gkr_slot as u32,
                    live_count,
                    dense_q_base,
                    padded_word_base,
                    slot_prefix: reg_slot.prefix as u64,
                    slot_prefix_bits: reg_slot.prefix_bits as u32,
                    col_bits: (reg_ty.k_log - 7) as u32,
                }
            }
            CellSlot::Public { s } => {
                let live_count = (1usize << nu).min(num_public.saturating_sub(s << nu)) as u64;
                FlockCellSlotDesc {
                    kind: FlockCellSlotKind::Public as u8,
                    pruned: 0,
                    is_gathered: 0,
                    is_public_col: 0,
                    ty_or_pub_idx: s as u32,
                    word_col: 0,
                    gkr_slot: gkr_slot as u32,
                    live_count,
                    dense_q_base: 0,
                    padded_word_base: 0,
                    slot_prefix: 0,
                    slot_prefix_bits: 0,
                    col_bits: 0,
                }
            }
            CellSlot::Pad => FlockCellSlotDesc {
                kind: FlockCellSlotKind::Pad as u8,
                pruned: 0,
                is_gathered: 0,
                is_public_col: 0,
                ty_or_pub_idx: 0,
                word_col: 0,
                gkr_slot: gkr_slot as u32,
                live_count: 0,
                dense_q_base: 0,
                padded_word_base: 0,
                slot_prefix: 0,
                slot_prefix_bits: 0,
                col_bits: 0,
            },
        };
        cell_slots.push(desc);
    }

    let gkr_live_counts: Vec<u64> = circuit
        .live_mask()
        .counts
        .into_iter()
        .map(|c| c as u64)
        .collect();

    // Exclude opened public-column cells from wire classes (mirrors Circuit::with_public_columns_opened)
    // and omit singleton classes since GPU sigma starts as identity.
    let mut copy_class_ptr = Vec::with_capacity(circuit.wires().len() + 1);
    let mut copy_class_cells = Vec::new();
    copy_class_ptr.push(0u32);
    for class in circuit.wires() {
        let start = copy_class_cells.len();
        for &cell in class {
            let iota = cell >> nu;
            if !is_public_col.get(iota).copied().unwrap_or(false) {
                let cell_u32 = u32::try_from(cell).map_err(|_| {
                    format!("wired cell index {cell} exceeds u32 capacity")
                })?;
                copy_class_cells.push(cell_u32);
            }
        }
        if copy_class_cells.len() - start <= 1 {
            copy_class_cells.truncate(start);
        } else {
            let ptr_u32 = u32::try_from(copy_class_cells.len()).map_err(|_| {
                format!(
                    "total wired cells {} exceeds u32 copy_class_ptr capacity",
                    copy_class_cells.len()
                )
            })?;
            copy_class_ptr.push(ptr_u32);
        }
    }
    let num_copy_classes = (copy_class_ptr.len() - 1) as u32;
    let num_wired_cells = copy_class_cells.len() as u64;

    let wiring = FlockWiringDesc {
        mu: mu as u32,
        c_bits: c_bits as u32,
        num_cell_slots: num_cell_slots as u32,
        num_gate_slots: num_gate_slots as u32,
        num_public_slots: num_public_slots as u32,
        _pad0: 0,
        num_public_words: num_public as u64,
        cell_slots: cell_slots.as_ptr(),
        gkr_live_counts: gkr_live_counts.as_ptr(),
        gkr_owner_slots: gkr_owner_slots.as_ptr(),
        gathered_slots: gathered_slots.as_ptr(),
        num_gathered_slots: gathered_slots.len() as u32,
        num_public_col_slots: public_col_slots.len() as u32,
        public_col_slots: public_col_slots.as_ptr(),
        sigma: core::ptr::null(),
        sigma_len: 0,
        copy_class_ptr: copy_class_ptr.as_ptr(),
        copy_class_cells: copy_class_cells.as_ptr(),
        num_copy_classes,
        _pad1: 0,
        num_wired_cells,
    };

    // PCS config
    let lig_cfg = params.ligerito_prover_config()?;
    let num_levels = lig_cfg.queries.len();
    if num_levels > FLOCK_MAX_LADDERS || lig_cfg.recursive_steps > FLOCK_MAX_LADDERS {
        return Err(format!(
            "Ligerito level count {} / recursive_steps {} exceeds FLOCK_MAX_LADDERS={}",
            num_levels, lig_cfg.recursive_steps, FLOCK_MAX_LADDERS
        ));
    }
    let mut pcs = FlockPcsConfig {
        m: params.m as u32,
        log_inv_rate: params.log_inv_rate as u32,
        log_batch_size: params.log_batch_size as u32,
        num_lanes: params.num_lanes.unwrap_or(0) as u32,
        profile: match params.profile {
            LigeritoProfile::Fast => FlockPcsProfileKind::Fast as u32,
            LigeritoProfile::FastAffine => FlockPcsProfileKind::FastAffine as u32,
            LigeritoProfile::Fast100 => FlockPcsProfileKind::Fast100 as u32,
            LigeritoProfile::Slim => FlockPcsProfileKind::Slim as u32,
            LigeritoProfile::SlimAffine => FlockPcsProfileKind::SlimAffine as u32,
            LigeritoProfile::Slim100 => FlockPcsProfileKind::Slim100 as u32,
            LigeritoProfile::Secure => FlockPcsProfileKind::Secure as u32,
        },
        merkle_hash: match params.merkle_hash {
            HashKind::Blake3 => FlockHashKind::Blake3 as u32,
            HashKind::Sha256 => FlockHashKind::Sha256 as u32,
        },
        initial_log_msg_cols: lig_cfg.initial_log_msg_cols as u32,
        initial_log_num_interleaved: lig_cfg.initial_log_num_interleaved as u32,
        initial_k: lig_cfg.initial_k as u32,
        recursive_steps: lig_cfg.recursive_steps as u32,
        num_levels: num_levels as u32,
        _pad0: 0,
        ..Default::default()
    };
    for i in 0..lig_cfg.recursive_steps {
        pcs.recursive_log_msg_cols[i] = lig_cfg.recursive_log_msg_cols[i] as u32;
        pcs.recursive_ks[i] = lig_cfg.recursive_ks[i] as u32;
    }
    for i in 0..num_levels {
        pcs.log_inv_rates[i] = lig_cfg.log_inv_rates[i] as u32;
        pcs.queries[i] = lig_cfg.queries[i] as u32;
        pcs.grinding_bits[i] = lig_cfg.grinding_bits[i] as u32;
        pcs.fold_grinding_bits[i] = lig_cfg.fold_grinding_bits[i] as u32;
        pcs.claim_batch_grinding_bits[i] = lig_cfg.claim_batch_grinding_bits[i] as u32;
        pcs.consistency_batch_grinding_bits[i] = lig_cfg.consistency_batch_grinding_bits[i] as u32;
        pcs.ood_samples[i] = lig_cfg.ood_samples[i] as u32;

        let sched = &lig_cfg.stratified[i];
        if sched.summand_depths.len() > FLOCK_MAX_STRATA {
            return Err(format!(
                "stratified summand count {} exceeds FLOCK_MAX_STRATA={}",
                sched.summand_depths.len(),
                FLOCK_MAX_STRATA
            ));
        }
        pcs.stratified[i].log_block_len = sched.log_block_len as u32;
        pcs.stratified[i].num_summands = sched.summand_depths.len() as u32;
        for (j, &d) in sched.summand_depths.iter().enumerate() {
            pcs.stratified[i].summand_depths[j] = d as u32;
        }
    }

    // Grinding schedules
    let zc = params.zerocheck_grinding();
    let lc = params.lincheck_grinding();
    let og = params.opening_grinding();
    let gkr = params.product_gkr_grinding();
    let fold = params.matrix_fold_grinding();
    let grinding = FlockGrindingConfig {
        zc_enabled: u8::from(zc.initial_bits(m_bool).is_some()),
        elem_enabled: 0,
        _pad0: [0; 2],
        zc_initial_bits: zc.initial_bits(m_bool).unwrap_or(0),
        zc_skip_bits: zc.skip_bits().unwrap_or(0),
        zc_round_bits: zc.multilinear_round_bits().unwrap_or(0),
        lc_alpha_bits: lc.alpha_bits().unwrap_or(0),
        lc_beta_bits: lc.beta_bits().unwrap_or(0),
        lc_round_bits: lc.multilinear_round_bits().unwrap_or(0),
        lc_skip_bits: lc.skip_bits(K_SKIP).unwrap_or(0),
        elem_initial_bits: 0,
        elem_round_bits: 0,
        elem_alpha_bits: 0,
        open_ring_switch_bits: og.ring_switch_bits,
        open_claim_batch_bits: og.claim_batch_bits,
        open_merged_round_bits: og.merged_round_bits,
        open_mp_gamma_bits: og.multipoint.gamma_bits,
        open_mp_round_bits: og.multipoint.round_bits,
        open_mp_anchor_round_bits: og.multipoint.anchor_round_bits,
        gkr_fingerprint_bits: gkr.fingerprint_bits,
        gkr_lambda_bits: gkr.lambda_bits,
        gkr_round_bits: gkr.round_bits,
        gkr_close_bits: gkr.close_bits,
        fold_combination_bits: fold.combination_bits,
        fold_round_bits: fold.round_bits,
    };

    let ctx_cfg = FlockUnionCtxConfig {
        device_id: 0,
        abi_version: FLOCK_UNION_ABI_VERSION,
        max_scratch_bytes: 0,
        nu: nu as u32,
        m_total: m_total as u32,
        m_bool: m_bool as u32,
        dense_m: params.m as u32,
        dense_words: union.dense_words() as u64,
        committed_words: union.committed_words() as u64,
        registry_digest: registry.digest(),
        circuit_digest: circuit.digest(),
        domain: STAGE_B_DOMAIN.as_ptr(),
        domain_len: STAGE_B_DOMAIN.len() as u32,
        num_tables: table_descs.len() as u32,
        tables: table_descs.as_ptr(),
        zc_mcol: core::ptr::null(),
        zc_f8mul: core::ptr::null(),
        bool_padding_runs: bool_padding_runs.as_ptr(),
        num_bool_padding_runs: bool_padding_runs.len() as u32,
        num_union_padding_runs: union_padding_runs.len() as u32,
        union_padding_runs: union_padding_runs.as_ptr(),
        live_intervals: live_intervals.as_ptr(),
        num_live_intervals: live_intervals.len() as u32,
        _pad0: 0,
        wiring,
        pcs,
        grinding,
    };

    // SAFETY: All host pointers in `ctx_cfg` remain alive for the entire `create` call.
    let mut ctx = unsafe { UnionGpuContext::create(&ctx_cfg) }.map_err(|e| e.to_string())?;

    // Register one `FlockPackProgramDesc` per boolean table in `order` (= `dense_slots` order).
    // `Blake3` uses `FlockGpuPackMode::Blake3Gpu`; empty tables use `Skip`; every other live
    // table MUST be `ProgramTape::Compact` so all witness packing runs on GPU (no silent CPU
    // `HostWords` fallback).
    let mut pack_descs = Vec::with_capacity(nb);
    for (&kind, slot) in order.iter().zip(dense_slots.iter()) {
        if kind != TableKind::Blake3 && slot.n_t > 0 && slot.used_cols > 0 {
            let (prog, _, gates_len) = program_for_kind(tables, kind);
            if gates_len > 0 && prog.num_regs > 0 && prog.num_input_regs > 0 {
                if let ProgramTape::Compact { gates, sources } = &prog.tape {
                    debug_assert_eq!(gates.len(), gates_len);
                    debug_assert_eq!(gates_len.div_ceil(128), slot.used_cols);
                    pack_descs.push(FlockPackProgramDesc {
                        dense_word_start: slot.dense_word_start as u64,
                        n_t: slot.n_t as u32,
                        real_used_words: slot.used_cols as u32,
                        gates_len: gates_len as u32,
                        sources_len: sources.len() as u32,
                        num_regs: prog.num_regs as u32,
                        input_u32s: prog.num_input_regs.div_ceil(32) as u32,
                        gates: gates.as_ptr().cast::<FlockPackGate>(),
                        sources: sources.as_ptr(),
                    });
                    continue;
                }
            }
            return Err(format!(
                "Stage-B GPU context: live table {} (n_t={}, used_cols={}, num_regs={}) is not ProgramTape::Compact; silent CPU HostWords fallback is disabled",
                kind.name(),
                slot.n_t,
                slot.used_cols,
                prog.num_regs
            ));
        }
        pack_descs.push(FlockPackProgramDesc {
            dense_word_start: slot.dense_word_start as u64,
            n_t: slot.n_t as u32,
            real_used_words: slot.used_cols as u32,
            gates_len: 0,
            sources_len: 0,
            num_regs: 0,
            input_u32s: 0,
            gates: core::ptr::null(),
            sources: core::ptr::null(),
        });
    }

    // SAFETY: All pointers in `pack_descs` reference `tables` which stays alive for this call.
    unsafe { ctx.register_pack_programs(&pack_descs) }.map_err(|e| e.to_string())?;
    Ok(ctx)
}

// ---------------------------------------------------------------------------
// Per-row bit-packed GPU input staging (exact mirror of `backend::stage_rows_for_kind`)
// ---------------------------------------------------------------------------

#[inline(always)]
fn stage_u64_bits(
    program: &GateProgram,
    gate_base: usize,
    nbits: usize,
    val: u64,
    row_bits: &mut [u32],
) {
    let mut v = if nbits >= 64 {
        val
    } else if nbits == 0 {
        return;
    } else {
        val & ((1u64 << nbits) - 1)
    };
    while v != 0 {
        let b = v.trailing_zeros() as usize;
        v &= v - 1;
        let reg = program.input_regs[gate_base + b];
        if reg != NO_REG_WIDE {
            let r = reg as usize;
            row_bits[r >> 5] |= 1u32 << (r & 31);
        }
    }
}

#[inline(always)]
fn stage_u128_bits(
    program: &GateProgram,
    gate_base: usize,
    nbits: usize,
    val: u128,
    row_bits: &mut [u32],
) {
    let lo_bits = nbits.min(64);
    stage_u64_bits(program, gate_base, lo_bits, val as u64, row_bits);
    if nbits > 64 {
        stage_u64_bits(
            program,
            gate_base + 64,
            nbits - 64,
            (val >> 64) as u64,
            row_bits,
        );
    }
}

#[inline(always)]
fn stage_bytes_bits(
    program: &GateProgram,
    gate_base: usize,
    bytes: &[u8],
    row_bits: &mut [u32],
) {
    for (byte_idx, &byte) in bytes.iter().enumerate() {
        let mut bmask = byte;
        if bmask == 0 {
            continue;
        }
        let base = gate_base + byte_idx * 8;
        while bmask != 0 {
            let b = bmask.trailing_zeros() as usize;
            bmask &= bmask - 1;
            let reg = program.input_regs[base + b];
            if reg != NO_REG_WIDE {
                let r = reg as usize;
                row_bits[r >> 5] |= 1u32 << (r & 31);
            }
        }
    }
}

/// Stage per-row bit-packed input registers (`n_t * prog.num_input_regs.div_ceil(32)` `u32`s)
/// in parallel for direct GPU `GateProgram` execution (`gpu_pack.cuh`).
///
/// Sets `one_reg = prog.input_regs[one_gate]` and every input register bit for all 15 non-Blake3
/// tables identically to `stage_const_one` + `stage_rows_for_kind` in `backend.rs`.
fn stage_gpu_input_bits(
    trace: &PqTrace,
    kind: TableKind,
    prog: &GateProgram,
    one_gate: usize,
    n_t: usize,
    out_bits: &mut [u32],
) {
    let input_u32s = prog.num_input_regs.div_ceil(32);
    assert_eq!(out_bits.len(), n_t * input_u32s);
    if n_t == 0 || input_u32s == 0 {
        return;
    }

    let one_reg = prog.input_regs[one_gate];
    let chunk_rows = if n_t >= 2048 {
        (n_t / (rayon::current_num_threads().max(1) * 4)).clamp(256, 4096)
    } else {
        n_t
    };

    out_bits
        .par_chunks_mut(chunk_rows * input_u32s)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            chunk.fill(0);
            let row_base = chunk_idx * chunk_rows;
            let rows_in_chunk = chunk.len() / input_u32s;

            for local_row in 0..rows_in_chunk {
                let global_row = row_base + local_row;
                let row_bits = &mut chunk[local_row * input_u32s..(local_row + 1) * input_u32s];

                if one_reg != NO_REG_WIDE {
                    let r = one_reg as usize;
                    row_bits[r >> 5] |= 1u32 << (r & 31);
                }

                match kind {
                    TableKind::TernaryFsDerive => {
                        let row = &trace.ternary_rows[global_row];
                        stage_bytes_bits(prog, 0, &row.xof_bytes, row_bits);
                        let mut xof100 = [0u8; 100];
                        xof100.copy_from_slice(&row.xof_bytes[..100]);
                        let trits = TernaryFsDeriveTable::derive_native(&xof100);
                        let packed = TernaryFsDeriveTable::pack_trits_62(&trits);
                        stage_u64_bits(prog, 7 * 128, 62, packed[0], row_bits);
                        stage_u64_bits(prog, 7 * 128 + 64, 62, packed[1], row_bits);
                        stage_u64_bits(prog, 8 * 128, 4, packed[2], row_bits);
                    }
                    TableKind::SlotPack62 => {
                        let row = &trace.slot_pack_rows[global_row];
                        stage_bytes_bits(prog, 0, &row.fs_preimage, row_bits);
                        stage_u64_bits(prog, 28 * 128, 10, row.header, row_bits);
                        let c_packed = TernaryFsDeriveTable::pack_trits_62(&row.c_trits);
                        stage_u64_bits(prog, 29 * 128, 62, c_packed[0], row_bits);
                        stage_u64_bits(prog, 29 * 128 + 64, 62, c_packed[1], row_bits);
                        stage_u64_bits(prog, 30 * 128, 4, c_packed[2], row_bits);
                        stage_bytes_bits(prog, 31 * 128, &row.z_digest, row_bits);
                    }
                    TableKind::Fp64SlotDot => {
                        let row = &trace.slot_dot_rows[global_row];
                        let pre = &trace.slot_dot_chunks[row.chunk as usize];
                        let (q_lo, q_hi, acc_out) =
                            Fp64SlotDotTable::advice(&row.w, &pre.w1, &pre.w2, &row.acc_in);
                        for k in 0..Fp64SlotDotTable::M_WORDS {
                            let wi = k / 2;
                            let off = (k % 2) * 64;
                            stage_u64_bits(prog, wi * 128 + off, 64, row.w[k], row_bits);
                            for r in 0..4 {
                                let w_idx =
                                    Fp64SlotDotTable::WGT_CRT_START + r * Fp64SlotDotTable::M_WORDS + k;
                                stage_u128_bits(
                                    prog,
                                    w_idx * 128,
                                    Fp64SlotDotTable::CRT_TOTAL_BITS,
                                    pre.wgt_crt[r / 2][k][r % 2],
                                    row_bits,
                                );
                            }
                            stage_u128_bits(
                                prog,
                                (Fp64SlotDotTable::WGT_MOD29_START + k) * 128,
                                Fp64SlotDotTable::CRT_POW2_PACK_BITS,
                                pre.wgt_mod29[k],
                                row_bits,
                            );
                        }
                        for idx in 0..2 {
                            let bi = (Fp64SlotDotTable::ACC_IN_START + idx) * 128;
                            let bo = (Fp64SlotDotTable::ACC_OUT_START + idx) * 128;
                            stage_u64_bits(prog, bi, 64, row.acc_in[idx][0], row_bits);
                            stage_u64_bits(prog, bi + 64, 64, row.acc_in[idx][1], row_bits);
                            stage_u64_bits(prog, bo, 64, acc_out[idx][0], row_bits);
                            stage_u64_bits(prog, bo + 64, 64, acc_out[idx][1], row_bits);
                        }
                        for r in 0..4 {
                            stage_u128_bits(
                                prog,
                                (Fp64SlotDotTable::BIAS_CRT_START + r) * 128,
                                Fp64SlotDotTable::CRT_TOTAL_BITS,
                                pre.bias_crt[r],
                                row_bits,
                            );
                        }
                        stage_u128_bits(
                            prog,
                            Fp64SlotDotTable::BIAS_MOD29_WORD * 128,
                            Fp64SlotDotTable::CRT_POW2_PACK_BITS,
                            pre.bias_mod29,
                            row_bits,
                        );
                        for r in 0..4 {
                            let qbase = Fp64SlotDotTable::QUOTIENT_BIT
                                + r * Fp64SlotDotTable::Q_BITS_PER_COORD;
                            stage_u64_bits(prog, qbase, 64, q_lo[r], row_bits);
                            stage_u64_bits(
                                prog,
                                qbase + 64,
                                Fp64SlotDotTable::Q_BITS_PER_COORD - 64,
                                q_hi[r],
                                row_bits,
                            );
                        }
                    }
                    TableKind::Fp64TailDot => {
                        let row = &trace.tail_dot_rows[global_row];
                        let (q, acc_out) =
                            Fp64TailDotTable::advice(row.w, &row.w1, &row.w2, &row.acc_in);
                        let packed = Fp64TailDotTable::pack_tail_words(row.w);
                        stage_u128_bits(prog, 0, 66, packed, row_bits);
                        for t in 0..5 {
                            let b1 = (Fp64TailDotTable::W1_START + t) * 128;
                            let b2 = (Fp64TailDotTable::W2_START + t) * 128;
                            stage_u64_bits(prog, b1, 64, row.w1[t][0], row_bits);
                            stage_u64_bits(prog, b1 + 64, 64, row.w1[t][1], row_bits);
                            stage_u64_bits(prog, b2, 64, row.w2[t][0], row_bits);
                            stage_u64_bits(prog, b2 + 64, 64, row.w2[t][1], row_bits);
                        }
                        for coord in 0..2 {
                            let bi = (Fp64TailDotTable::ACC_IN_START + coord) * 128;
                            let bo = (Fp64TailDotTable::ACC_OUT_START + coord) * 128;
                            stage_u64_bits(prog, bi, 64, row.acc_in[coord][0], row_bits);
                            stage_u64_bits(prog, bi + 64, 64, row.acc_in[coord][1], row_bits);
                            stage_u64_bits(prog, bo, 64, acc_out[coord][0], row_bits);
                            stage_u64_bits(prog, bo + 64, 64, acc_out[coord][1], row_bits);
                        }
                        for r in 0..4 {
                            stage_u64_bits(
                                prog,
                                Fp64TailDotTable::QUOTIENT_BIT
                                    + r * Fp64TailDotTable::Q_BITS_PER_COORD,
                                Fp64TailDotTable::Q_BITS_PER_COORD,
                                q[r],
                                row_bits,
                            );
                        }
                    }
                    TableKind::Fp64Ext2Fold => {
                        let row = &trace.ext2_fold_rows[global_row];
                        let (d, qd, q0, q1, c) =
                            Fp64Ext2FoldTable::advice(row.a, row.b, row.r);
                        stage_u64_bits(prog, 0, 64, row.a[0], row_bits);
                        stage_u64_bits(prog, 64, 64, row.a[1], row_bits);
                        stage_u64_bits(prog, 128, 64, row.b[0], row_bits);
                        stage_u64_bits(prog, 192, 64, row.b[1], row_bits);
                        stage_u64_bits(prog, 256, 64, row.r[0], row_bits);
                        stage_u64_bits(prog, 320, 64, row.r[1], row_bits);
                        stage_u64_bits(prog, 384, 64, c[0], row_bits);
                        stage_u64_bits(prog, 448, 64, c[1], row_bits);
                        stage_u64_bits(prog, Fp64Ext2FoldTable::D0_BIT, 64, d[0], row_bits);
                        stage_u64_bits(prog, Fp64Ext2FoldTable::D1_BIT, 64, d[1], row_bits);
                        stage_u64_bits(
                            prog,
                            Fp64Ext2FoldTable::QD0_BIT,
                            1,
                            u64::from(qd[0]),
                            row_bits,
                        );
                        stage_u64_bits(
                            prog,
                            Fp64Ext2FoldTable::QD1_BIT,
                            1,
                            u64::from(qd[1]),
                            row_bits,
                        );
                        stage_u128_bits(prog, Fp64Ext2FoldTable::Q0_BIT, 66, q0, row_bits);
                        stage_u128_bits(prog, Fp64Ext2FoldTable::Q1_BIT, 65, q1, row_bits);
                    }
                    TableKind::Fp64Ext2Mul => {
                        let row = &trace.ext2_mul_rows[global_row];
                        let (q0, q1, c0, c1) =
                            Fp64Ext2MulTable::advice(row.a0, row.a1, row.b0, row.b1);
                        stage_u64_bits(prog, 0, 64, row.a0, row_bits);
                        stage_u64_bits(prog, 128, 64, row.a1, row_bits);
                        stage_u64_bits(prog, 256, 64, row.b0, row_bits);
                        stage_u64_bits(prog, 384, 64, row.b1, row_bits);
                        stage_u64_bits(prog, 512, 64, c0, row_bits);
                        stage_u64_bits(prog, 640, 64, c1, row_bits);
                        stage_u128_bits(prog, Fp64Ext2MulTable::Q0_BIT, 66, q0, row_bits);
                        stage_u128_bits(prog, Fp64Ext2MulTable::Q1_BIT, 65, q1, row_bits);
                    }
                    TableKind::WeightCrt => {
                        let row = &trace.weight_crt_rows[global_row];
                        stage_u64_bits(prog, 0, 64, row.x, row_bits);
                    }
                    TableKind::Pack4x29 => {
                        let row = &trace.pack_4x29_rows[global_row];
                        for r in 0..4 {
                            stage_u64_bits(prog, r * 128, 64, row.v[r], row_bits);
                        }
                    }
                    TableKind::Fp64PseudoMersenneMul => {
                        let row = &trace.mul_rows[global_row];
                        let (q, c) = Fp64PseudoMersenneMulTable::advice(row.a, row.b);
                        stage_u64_bits(prog, 0, 64, row.a, row_bits);
                        stage_u64_bits(prog, 128, 64, row.b, row_bits);
                        stage_u64_bits(prog, 256, 64, c, row_bits);
                        stage_u64_bits(
                            prog,
                            Fp64PseudoMersenneMulTable::QUOTIENT_BIT,
                            64,
                            q,
                            row_bits,
                        );
                    }
                    TableKind::Fp64Mul2 => {
                        let row = &trace.mul2_rows[global_row];
                        let (q0, c0) = Fp64PseudoMersenneMulTable::advice(row.a0, row.b0);
                        let (q1, c1) = Fp64PseudoMersenneMulTable::advice(row.a1, row.b1);
                        stage_u64_bits(prog, 0, 64, row.a0, row_bits);
                        stage_u64_bits(prog, 128, 64, row.b0, row_bits);
                        stage_u64_bits(prog, 256, 64, row.a1, row_bits);
                        stage_u64_bits(prog, 384, 64, row.b1, row_bits);
                        stage_u64_bits(prog, 512, 64, c0, row_bits);
                        stage_u64_bits(prog, 640, 64, c1, row_bits);
                        stage_u64_bits(prog, Fp64Mul2Table::QUOTIENT0_BIT, 64, q0, row_bits);
                        stage_u64_bits(prog, Fp64Mul2Table::QUOTIENT1_BIT, 64, q1, row_bits);
                    }
                    TableKind::Fp64ModAddSub => {
                        let row = &trace.add_sub_rows[global_row];
                        let (q, c) = Fp64ModAddSubTable::advice(row.a, row.b, row.is_sub);
                        stage_u64_bits(prog, 0, 64, row.a, row_bits);
                        stage_u64_bits(prog, 128, 64, row.b, row_bits);
                        stage_u64_bits(prog, 256, 1, u64::from(row.is_sub), row_bits);
                        stage_u64_bits(prog, 384, 64, c, row_bits);
                        stage_u64_bits(prog, Fp64ModAddSubTable::QUOTIENT_BIT, 1, q, row_bits);
                    }
                    TableKind::Fp64ModAddSub2 => {
                        let row = &trace.add_sub2_rows[global_row];
                        let (q0, c0) = Fp64ModAddSubTable::advice(row.a0, row.b0, row.is_sub0);
                        let (q1, c1) = Fp64ModAddSubTable::advice(row.a1, row.b1, row.is_sub1);
                        let flags = u64::from(row.is_sub0) | (u64::from(row.is_sub1) << 1);
                        stage_u64_bits(prog, 0, 64, row.a0, row_bits);
                        stage_u64_bits(prog, 128, 64, row.b0, row_bits);
                        stage_u64_bits(prog, 256, 64, row.a1, row_bits);
                        stage_u64_bits(prog, 384, 64, row.b1, row_bits);
                        stage_u64_bits(prog, 512, 2, flags, row_bits);
                        stage_u64_bits(prog, 640, 64, c0, row_bits);
                        stage_u64_bits(prog, 768, 64, c1, row_bits);
                        stage_u64_bits(prog, Fp64ModAddSub2Table::QUOTIENT0_BIT, 1, q0, row_bits);
                        stage_u64_bits(prog, Fp64ModAddSub2Table::QUOTIENT1_BIT, 1, q1, row_bits);
                    }
                    TableKind::KeccakF1600 => {
                        let row = &trace.keccak_rows[global_row];
                        for st_lane in 0..25 {
                            let w = st_lane / 2;
                            let off = (st_lane % 2) * 64;
                            stage_u64_bits(
                                prog,
                                w * 128 + off,
                                64,
                                row.state_in[st_lane],
                                row_bits,
                            );
                        }
                    }
                    TableKind::Word64Xor => {
                        let row = &trace.xor_rows[global_row];
                        stage_u64_bits(prog, 0, 64, row.x.lo, row_bits);
                        stage_u64_bits(prog, 64, 64, row.x.hi, row_bits);
                        stage_u64_bits(prog, 128, 64, row.y.lo, row_bits);
                        stage_u64_bits(prog, 192, 64, row.y.hi, row_bits);
                    }
                    TableKind::PairPack64 => {
                        let row = &trace.pair_pack_rows[global_row];
                        stage_u64_bits(prog, 0, 64, row.a, row_bits);
                        stage_u64_bits(prog, 128, 64, row.b, row_bits);
                    }
                    TableKind::Word64Check => {
                        let row = &trace.word_check_rows[global_row];
                        let (canon, is_canon) = Word64CheckTable::advice(row.val);
                        stage_u64_bits(prog, 0, 64, row.val, row_bits);
                        stage_u64_bits(prog, 64, 64, row.mask, row_bits);
                        stage_u64_bits(prog, 128, 64, row.flags, row_bits);
                        stage_u64_bits(prog, 256, 64, canon, row_bits);
                        stage_u64_bits(prog, 320, 64, is_canon, row_bits);
                    }
                    TableKind::GolombStep => {
                        let row = &trace.golomb_step_rows[global_row];
                        let st_in = GolombStepTable::pack_state_in(
                            row.bit_pos,
                            row.q_acc,
                            row.is_active,
                        );
                        let (z_fp64, acc_l2_out, st_out) = GolombStepTable::advice(
                            row.w0,
                            row.w1,
                            row.bit_pos,
                            row.q_acc,
                            row.is_active,
                            row.acc_l2_in,
                        );
                        let bit_pos_out = (st_out & 63) as u8;
                        let q_acc_out = ((st_out >> 6) & 0xff) as u8;
                        let is_cont_out = ((st_out >> 15) & 1) != 0;
                        let word_adv = ((st_out >> 17) & 1) != 0;
                        let (next_st_in, chain_flags) = GolombStepTable::pack_chain_out(
                            bit_pos_out,
                            q_acc_out,
                            row.is_active,
                            word_adv,
                            is_cont_out,
                        );
                        stage_u64_bits(prog, 0, 64, row.w0, row_bits);
                        stage_u64_bits(prog, 64, 64, row.w1, row_bits);
                        stage_u64_bits(prog, 128, 64, st_in, row_bits);
                        stage_u64_bits(prog, 192, 64, row.acc_l2_in, row_bits);
                        stage_u64_bits(prog, 256, 64, z_fp64, row_bits);
                        stage_u64_bits(prog, 320, 64, acc_l2_out, row_bits);
                        stage_u64_bits(prog, 384, 64, st_out, row_bits);
                        stage_u64_bits(prog, 512, 64, next_st_in, row_bits);
                        stage_u64_bits(prog, 576, 64, chain_flags, row_bits);
                    }
                    TableKind::Select256 => {
                        let row = &trace.select256_rows[global_row];
                        let o0 = if row.cond { row.a0 } else { row.b0 };
                        let o1 = if row.cond { row.a1 } else { row.b1 };
                        stage_u64_bits(prog, 0, 1, u64::from(row.cond), row_bits);
                        stage_u64_bits(prog, 128, 64, row.a0.lo, row_bits);
                        stage_u64_bits(prog, 192, 64, row.a0.hi, row_bits);
                        stage_u64_bits(prog, 256, 64, row.a1.lo, row_bits);
                        stage_u64_bits(prog, 320, 64, row.a1.hi, row_bits);
                        stage_u64_bits(prog, 384, 64, row.b0.lo, row_bits);
                        stage_u64_bits(prog, 448, 64, row.b0.hi, row_bits);
                        stage_u64_bits(prog, 512, 64, row.b1.lo, row_bits);
                        stage_u64_bits(prog, 576, 64, row.b1.hi, row_bits);
                        stage_u64_bits(prog, 640, 64, o0.lo, row_bits);
                        stage_u64_bits(prog, 704, 64, o0.hi, row_bits);
                        stage_u64_bits(prog, 768, 64, o1.lo, row_bits);
                        stage_u64_bits(prog, 832, 64, o1.hi, row_bits);
                    }
                    TableKind::SparseToDense64 => {
                        let row = &trace.sparse_to_dense64_rows[global_row];
                        let (dense, sel) = crate::tables::SparseToDense64Table::advice_with_sel(
                            row.pos_u64,
                            row.signs,
                            row.active_mask,
                            row.pm2_mask,
                            row.block_idx,
                        );
                        for chunk in 0..8usize {
                            let base = (chunk / 2) * 128 + (chunk % 2) * 64;
                            stage_u64_bits(prog, base, 48, row.pos_u64[chunk], row_bits);
                        }
                        stage_u64_bits(prog, 4 * 128, 48, row.signs, row_bits);
                        stage_u64_bits(prog, 4 * 128 + 64, 48, row.active_mask, row_bits);
                        stage_u64_bits(prog, 5 * 128, 48, row.pm2_mask, row_bits);
                        stage_u64_bits(prog, 5 * 128 + 64, 2, u64::from(row.block_idx), row_bits);
                        for j in 0..64usize {
                            let base =
                                (crate::tables::SparseToDense64Table::OUT_WORD_START + j) * 128;
                            stage_u64_bits(prog, base, 64, dense[j], row_bits);
                        }
                        for w in 0..4usize {
                            let base =
                                (crate::tables::SparseToDense64Table::SEL_WORD_START + w) * 128;
                            stage_u64_bits(prog, base, 64, sel[w].lo, row_bits);
                            stage_u64_bits(prog, base + 64, 64, sel[w].hi, row_bits);
                        }
                    }
                    TableKind::F128TowerMul => {
                        let row = &trace.f128_tower_mul_rows[global_row];
                        stage_u64_bits(prog, 0, 64, row.a.lo, row_bits);
                        stage_u64_bits(prog, 64, 64, row.a.hi, row_bits);
                        stage_u64_bits(prog, 128, 64, row.b.lo, row_bits);
                        stage_u64_bits(prog, 192, 64, row.b.hi, row_bits);
                        stage_u64_bits(prog, 256, 64, row.c.lo, row_bits);
                        stage_u64_bits(prog, 320, 64, row.c.hi, row_bits);
                    }
                    TableKind::F128LiftEval => {
                        use crate::tables::F128LiftEvalTable;
                        let row = &trace.f128_lift_eval_rows[global_row];
                        let xi_pows = &trace.f128_lift_eval_precomps[row.precomp as usize].xi_pows;
                        let (q, out) = F128LiftEvalTable::advice(row.e, xi_pows);
                        stage_u64_bits(prog, 0, 64, row.e.lo, row_bits);
                        stage_u64_bits(prog, 64, 64, row.e.hi, row_bits);
                        for idx in 0..128 {
                            let base = (F128LiftEvalTable::XI_POW_START + idx) * 128;
                            stage_u64_bits(prog, base, 64, xi_pows[idx][0], row_bits);
                            stage_u64_bits(prog, base + 64, 64, xi_pows[idx][1], row_bits);
                        }
                        let out_base = F128LiftEvalTable::OUT_WORD * 128;
                        stage_u64_bits(prog, out_base, 64, out[0], row_bits);
                        stage_u64_bits(prog, out_base + 64, 64, out[1], row_bits);
                        for coord in 0..2 {
                            let q_base = F128LiftEvalTable::QUOTIENT_BIT
                                + coord * F128LiftEvalTable::Q_BITS_PER_COORD;
                            stage_u64_bits(
                                prog,
                                q_base,
                                F128LiftEvalTable::Q_BITS_PER_COORD,
                                u64::from(q[coord]),
                                row_bits,
                            );
                        }
                    }
                    TableKind::LiftCoeffCheck32 => {
                        use crate::tables::LiftCoeffCheck32Table;
                        let row = &trace.lift_coeff_check32_rows[global_row];
                        for j in 0..LiftCoeffCheck32Table::NUM_COEFFS {
                            stage_u64_bits(prog, j * 128, 64, row.coeffs[j], row_bits);
                        }
                    }
                    TableKind::FastBoolTernary64 => {
                        use crate::tables::FastBoolTernary64Table;
                        let row = &trace.fast_bool_ternary64_rows[global_row];
                        let weights = &trace.fast_bool_ternary64_weights[row.weights_idx as usize];
                        let (q_u, acc_out) =
                            FastBoolTernary64Table::advice(&row.sel, weights, &row.acc_in);
                        for i in 0..4 {
                            let base = (FastBoolTernary64Table::SEL_START + i) * 128;
                            stage_u64_bits(prog, base, 64, row.sel[i].lo, row_bits);
                            stage_u64_bits(prog, base + 64, 64, row.sel[i].hi, row_bits);
                        }
                        for j in 0..64 {
                            let base = (FastBoolTernary64Table::WEIGHTS_START + j / 2) * 128
                                + (j % 2) * 64;
                            stage_u64_bits(prog, base, 64, weights[j], row_bits);
                        }
                        for c in 0..4 {
                            let in_base = (FastBoolTernary64Table::ACC_IN_START + c / 2) * 128
                                + (c % 2) * 64;
                            let out_base = (FastBoolTernary64Table::ACC_OUT_START + c / 2) * 128
                                + (c % 2) * 64;
                            let q_base = FastBoolTernary64Table::QUOTIENT_BIT
                                + c * FastBoolTernary64Table::Q_BITS_PER_CHAN;
                            stage_u64_bits(prog, in_base, 64, row.acc_in[c], row_bits);
                            stage_u64_bits(prog, out_base, 64, acc_out[c], row_bits);
                            stage_u64_bits(
                                prog,
                                q_base,
                                FastBoolTernary64Table::Q_BITS_PER_CHAN,
                                u64::from(q_u[c]),
                                row_bits,
                            );
                        }
                    }
                    TableKind::FactLookup256 => {
                        let x = trace.fact_lookup256_rows[global_row];
                        stage_u64_bits(prog, 0, 8, u64::from(x), row_bits);
                    }
                    TableKind::Blake3 => {
                        unreachable!("Blake3 uses FlockGpuPackMode::Blake3Gpu")
                    }
                }
            }
        });
}

/// Reusable Stage-B GPU proving session holding a compiled `UnionGpuContext` and pre-allocated
/// host staging buffers so repeated per-batch proves incur zero `ctx_create` and zero host
/// buffer reallocations.
pub struct StageBGpuSession {
    ctx: UnionGpuContext,
    order: [TableKind; crate::circuit::NUM_TABLE_KINDS],
    counts: Vec<usize>,
    dense_words: usize,
    dense_slots: Vec<flock_core::union::BooleanDenseSlot>,
    geometry: crate::circuit::GeometryReport,
    ctx_create_ns: u128,
    gpu_input_bufs: Vec<Vec<u32>>,
    b3_input_bufs: Vec<Vec<FlockBlake3Input>>,
    host_z_bufs: Vec<Vec<F128>>,
    host_a_bufs: Vec<Vec<F128>>,
    host_b_bufs: Vec<Vec<F128>>,
}

impl StageBGpuSession {
    /// One-time setup from a batch-invariant [`StageBCompiledShape`]: upload circuit wiring,
    /// CSR tables, and compact GPU `GateProgram`s to VRAM once per `(N, schedule)`.
    pub fn from_shape(
        tables: &PqTables,
        shape: &crate::backend::StageBCompiledShape,
    ) -> Result<Self, String> {
        let union = UnionInstance::new(&shape.registry, shape.counts.clone());
        let params = pcs_params(&union);
        let ctx_t0 = Instant::now();
        let ctx = build_union_gpu_context_parts(
            tables,
            &shape.order,
            &shape.registry,
            &shape.circuit,
            &shape.counts,
            shape.public_template.len(),
            &union,
            &params,
        )?;
        let ctx_create_ns = ctx_t0.elapsed().as_nanos();
        let dense_words = union.dense_words();
        let dense_slots = union.boolean_dense_slots();
        let nb = shape.order.len();
        Ok(Self {
            ctx,
            order: shape.order,
            counts: shape.counts.clone(),
            dense_words,
            dense_slots,
            geometry: shape.geometry.clone(),
            ctx_create_ns,
            gpu_input_bufs: vec![Vec::new(); nb],
            b3_input_bufs: vec![Vec::new(); nb],
            host_z_bufs: vec![Vec::new(); nb],
            host_a_bufs: vec![Vec::new(); nb],
            host_b_bufs: vec![Vec::new(); nb],
        })
    }

    /// One-time setup: upload circuit wiring, CSR tables, and compact GPU `GateProgram`s to VRAM.
    pub fn new(tables: &PqTables, prepared: &PreparedStageB) -> Result<Self, String> {
        let union = UnionInstance::new(&prepared.registry, prepared.counts.clone());
        let params = pcs_params(&union);
        let ctx_t0 = Instant::now();
        let ctx = build_union_gpu_context(tables, prepared, &union, &params)?;
        let ctx_create_ns = ctx_t0.elapsed().as_nanos();
        let dense_words = union.dense_words();
        let dense_slots = union.boolean_dense_slots();
        let nb = prepared.order.len();
        Ok(Self {
            ctx,
            order: prepared.order,
            counts: prepared.counts.clone(),
            dense_words,
            dense_slots,
            geometry: prepared.geometry.clone(),
            ctx_create_ns,
            gpu_input_bufs: vec![Vec::new(); nb],
            b3_input_bufs: vec![Vec::new(); nb],
            host_z_bufs: vec![Vec::new(); nb],
            host_a_bufs: vec![Vec::new(); nb],
            host_b_bufs: vec![Vec::new(); nb],
        })
    }

    pub fn ctx_create_ns(&self) -> u128 {
        self.ctx_create_ns
    }

    /// Per-batch GPU prove against this pre-created session using witness rows + public values
    /// from `trace` (no circuit recompilation, no `ctx_create`).
    pub fn prove_trace(
        &mut self,
        tables: &PqTables,
        trace: &PqTrace,
    ) -> Result<(StageBProofBundle, StageBGpuTiming), String> {
        let raw_counts = trace.raw_counts();
        for (t_idx, &kind) in self.order.iter().enumerate() {
            if raw_counts[kind as usize] != self.counts[t_idx] {
                return Err(format!(
                    "StageBGpuSession row count mismatch for {}: expected {}, got {}",
                    kind.name(),
                    self.counts[t_idx],
                    raw_counts[kind as usize]
                ));
            }
        }
        let public = &trace.public_values;
        let public_ffi: Vec<FlockF128> = public
            .iter()
            .map(|v| FlockF128 { lo: v.lo, hi: v.hi })
            .collect();

        let (out, pack_ns, prove_ns) = if self.dense_words == 0 {
            let prove_t0 = Instant::now();
            let dummy = FlockF128::default();
            let q_in = FlockQInput {
                q_host: &dummy as *const _,
                q_len: 0,
                q_chunk_cb: None,
                q_cb_user_data: core::ptr::null_mut(),
            };
            // SAFETY: `q_in` and `public_ffi` remain valid for the duration of `prove`.
            let out = unsafe { self.ctx.prove(&q_in, &public_ffi) }.map_err(|e| e.to_string())?;
            let prove_ns = prove_t0.elapsed().as_nanos();
            (out, 0u128, prove_ns)
        } else {
            let pack_t0 = Instant::now();
            let nb = self.order.len();
            let mut modes: Vec<FlockGpuPackMode> = vec![FlockGpuPackMode::Skip; nb];

            for (t_idx, (&kind, slot)) in self.order.iter().zip(self.dense_slots.iter()).enumerate()
            {
                let n_t = self.counts[t_idx];
                let word_len = slot.used_cols * n_t;
                if word_len == 0 {
                    modes[t_idx] = FlockGpuPackMode::Skip;
                    continue;
                }

                if kind == TableKind::Blake3 {
                    let b3_buf = &mut self.b3_input_bufs[t_idx];
                    b3_buf.clear();
                    b3_buf.reserve(n_t);
                    b3_buf.par_extend(trace.blake3_rows.par_iter().map(|r| FlockBlake3Input {
                        cv: r.cv,
                        m: r.m,
                        counter: r.counter,
                        block_len: r.block_len,
                        flags: r.flags,
                    }));
                    modes[t_idx] = FlockGpuPackMode::Blake3Gpu;
                    continue;
                }

                let (prog, one_gate, gates_len) = program_for_kind(tables, kind);
                let can_gpu = matches!(prog.tape, ProgramTape::Compact { .. })
                    && gates_len > 0
                    && prog.num_regs > 0
                    && prog.num_input_regs > 0;

                if can_gpu {
                    let input_u32s = prog.num_input_regs.div_ceil(32);
                    let total_u32s = n_t * input_u32s;
                    let buf = &mut self.gpu_input_bufs[t_idx];
                    buf.resize(total_u32s, 0);
                    stage_gpu_input_bits(trace, kind, prog, one_gate, n_t, buf);
                    modes[t_idx] = FlockGpuPackMode::Gpu;
                } else {
                    return Err(format!(
                        "StageBGpuSession::prove_trace: table {} (n_t={n_t}, num_regs={}) is not GPU-packable; silent CPU HostWords fallback is disabled",
                        kind.name(),
                        prog.num_regs
                    ));
                }
            }

            let mut table_inputs = Vec::with_capacity(nb);
            for (t_idx, slot) in self.dense_slots.iter().enumerate() {
                match modes[t_idx] {
                    FlockGpuPackMode::Skip => {
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Skip as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: 0,
                            data: core::ptr::null(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Gpu => {
                        let buf = &self.gpu_input_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Gpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: buf.len() as u64,
                            data: buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Blake3Gpu => {
                        let b3_buf = &self.b3_input_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Blake3Gpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: b3_buf.len() as u64,
                            data: b3_buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::HostWords => {
                        let z = &self.host_z_bufs[t_idx];
                        let a = &self.host_a_bufs[t_idx];
                        let b = &self.host_b_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::HostWords as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: z.len() as u64,
                            data: z.as_ptr().cast(),
                            a_data: a.as_ptr().cast(),
                            b_data: b.as_ptr().cast(),
                        });
                    }
                }
            }
            let pack_ns = pack_t0.elapsed().as_nanos();

            let prove_t0 = Instant::now();
            // SAFETY: All backing buffers (`gpu_input_bufs`, `b3_input_bufs`, `host_{z,a,b}_bufs`,
            // `public_ffi`) remain alive and immutable for the entire duration of `prove_gpu_pack`.
            let out = unsafe {
                self.ctx
                    .prove_gpu_pack(&table_inputs, self.dense_words as u64, &public_ffi)
            }
            .map_err(|e| e.to_string())?;
            let prove_ns = prove_t0.elapsed().as_nanos();
            (out, pack_ns, prove_ns)
        };

        let timing = StageBGpuTiming {
            ctx_create_ns: 0,
            pack_ns,
            prove_ns,
            commit_ns: out.commit_ns(),
            zerocheck_ns: out.zerocheck_ns(),
            lincheck_ns: out.lincheck_ns(),
            wiring_ns: out.wiring_ns(),
            merged_open_ns: out.merged_open_ns(),
            gpu_total_ns: out.total_ns(),
            peak_vram_bytes: out.peak_vram_bytes(),
        };

        let bytes = out.as_bytes();
        let options = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_little_endian()
            .with_limit(bytes.len() as u64)
            .reject_trailing_bytes();
        let (proof, commitment): (R1csProofCircuitMerged, Commitment) = options
            .deserialize(bytes)
            .map_err(|e| format!("GPU union prover emitted non-canonical proof encoding: {e}"))?;
        drop(out);

        let bundle = StageBProofBundle {
            proof,
            commitment,
            claims: UnionClassClaims {
                boolean: None,
                element: None,
            },
            public_values: public.clone(),
            geometry: self.geometry.clone(),
            v2_pub_bindings: trace.v2_pub_bindings.clone(),
        };

        Ok((bundle, timing))
    }
}

/// Prove a [`PreparedStageB`] union circuit on the GPU (one-shot convenience wrapper around
/// [`StageBGpuSession`]).
pub fn prove_gpu(
    tables: &PqTables,
    prepared: &PreparedStageB,
) -> Result<(StageBProofBundle, StageBGpuTiming), String> {
    let mut session = StageBGpuSession::new(tables, prepared)?;
    let ctx_create_ns = session.ctx_create_ns();
    let (bundle, mut timing) = session.prove_trace(tables, &prepared.trace)?;
    timing.ctx_create_ns = ctx_create_ns;
    Ok((bundle, timing))
}
