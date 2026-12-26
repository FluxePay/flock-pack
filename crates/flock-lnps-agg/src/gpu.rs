#![cfg(feature = "gpu")]
//! Stage-B GPU Prover Module (`flock-cuda-ffi` / `cuda-ghash`).
//!
//! Compiles a [`PreparedFlockLnps`] union circuit into a `UnionGpuContext`, dispatches native
//! compiled CUDA witness packers with on-GPU advice generation for `Blake3`, `KeccakF1600`,
//! `Fp64PseudoMersenneMul`, `Fp64Mul2`, `Fp64Ext2Mul`, `Fp64SlotDot`, and `Fp64Ext2SlotDot`,
//! and registers `ProgramTape::Compact` boolean table `GateProgram`s for all remaining live
//! tables (failing hard if any live table is not GPU-packable), executes the full 5-phase GPU
//! proving pipeline (`commit -> zerocheck -> lincheck -> wiring Product-GKR -> merged opening +
//! affine Ligerito`), and deserializes the canonical bincode v1 `(R1csProofCircuitMerged, Commitment)`
//! proof into a [`FlockLnpsProofBundle`] compatible with `verify_flock_lnps` /
//! `verify_ligerito_union_circuit`.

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
    FlockCellSlotDesc, FlockCellSlotKind, FlockF128, FlockFp64Ext2MulInput,
    FlockFp64Ext2SlotDotInput, FlockFp64Ext2SlotDotRow, FlockFp64Ext2SlotDotWChunk,
    FlockFp64Ext2SlotDotXChunk, FlockFp64Mul2Input, FlockFp64MulInput, FlockFp64SlotDotChunk,
    FlockFp64SlotDotInput, FlockFp64SlotDotRow, FlockGpuPackMode, FlockGpuPackTableInput,
    FlockGrindingConfig, FlockHashKind, FlockKeccakInput, FlockLiveInterval, FlockPackGate,
    FlockPackProgramDesc, FlockPaddingRun, FlockPcsConfig, FlockPcsProfileKind, FlockQInput,
    FlockTableDesc, FlockUnionCtxConfig, FlockWiringDesc, UnionGpuContext,
};
use flock_field::F128;
use rayon::prelude::{IntoParallelRefIterator, ParallelExtend, ParallelIterator};

use crate::{
    backend::{PreparedFlockLnps, STAGE_B_DOMAIN, FlockLnpsProofBundle, pcs_params, program_for_kind},
    circuit::{PqTables, PqTrace, TableKind},
    gpu_stage::stage_gpu_input_bits,
    tables::{CompactGate, ProgramTape},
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
pub struct FlockLnpsGpuTiming {
    pub ctx_create_ns: u128,
    pub pack_ns: u128,
    pub prove_ns: u128,
    pub commit_ns: u64,
    pub zerocheck_ns: u64,
    pub lincheck_ns: u64,
    pub wiring_ns: u64,
    pub merged_open_ns: u64,
    pub gpu_pack_ns: u64,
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

#[inline]
fn is_native_gpu_pack_kind(kind: TableKind) -> bool {
    matches!(
        kind,
        TableKind::Blake3
            | TableKind::KeccakF1600
            | TableKind::Fp64PseudoMersenneMul
            | TableKind::Fp64Mul2
            | TableKind::Fp64Ext2Mul
            | TableKind::Fp64SlotDot
            | TableKind::Fp64Ext2SlotDot
    )
}

/// Build a [`UnionGpuContext`] for `prepared` and register all eligible `ProgramTape::Compact`
/// GPU witness-pack programs.
pub(crate) fn build_union_gpu_context(
    tables: &PqTables,
    prepared: &PreparedFlockLnps,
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
    // Native CUDA-packed tables (`Blake3`, `KeccakF1600`, `Fp64PseudoMersenneMul`, `Fp64Mul2`,
    // `Fp64Ext2Mul`, `Fp64SlotDot`, `Fp64Ext2SlotDot`) dispatch directly by `FlockGpuPackMode`
    // without bytecode tape upload; empty tables use `Skip`; every other live table MUST be
    // `ProgramTape::Compact` so all witness packing runs on GPU (zero silent CPU fallback).
    let mut pack_descs = Vec::with_capacity(nb);
    for (&kind, slot) in order.iter().zip(dense_slots.iter()) {
        if !is_native_gpu_pack_kind(kind) && slot.n_t > 0 && slot.used_cols > 0 {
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

/// Reusable Stage-B GPU proving session holding a compiled `UnionGpuContext` and pre-allocated
/// host staging buffers so repeated per-batch proves incur zero `ctx_create` and zero host
/// buffer reallocations.
pub struct FlockLnpsGpuSession {
    ctx: UnionGpuContext,
    order: [TableKind; crate::circuit::NUM_TABLE_KINDS],
    counts: Vec<usize>,
    dense_words: usize,
    dense_slots: Vec<flock_core::union::BooleanDenseSlot>,
    geometry: crate::circuit::GeometryReport,
    ctx_create_ns: u128,
    b3_input_bufs: Vec<Vec<FlockBlake3Input>>,
    keccak_input_bufs: Vec<Vec<FlockKeccakInput>>,
    fp64_mul_bufs: Vec<Vec<FlockFp64MulInput>>,
    fp64_mul2_bufs: Vec<Vec<FlockFp64Mul2Input>>,
    fp64_ext2_mul_bufs: Vec<Vec<FlockFp64Ext2MulInput>>,
    slot_dot_row_bufs: Vec<Vec<FlockFp64SlotDotRow>>,
    slot_dot_chunk_bufs: Vec<Vec<FlockFp64SlotDotChunk>>,
    ext2_slot_dot_row_bufs: Vec<Vec<FlockFp64Ext2SlotDotRow>>,
    ext2_slot_dot_wchunk_bufs: Vec<Vec<FlockFp64Ext2SlotDotWChunk>>,
    ext2_slot_dot_xchunk_bufs: Vec<Vec<FlockFp64Ext2SlotDotXChunk>>,
    host_z_bufs: Vec<Vec<F128>>,
    host_a_bufs: Vec<Vec<F128>>,
    host_b_bufs: Vec<Vec<F128>>,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<FlockLnpsGpuSession>();
};

impl FlockLnpsGpuSession {
    fn from_ctx(
        ctx: UnionGpuContext,
        order: [TableKind; crate::circuit::NUM_TABLE_KINDS],
        counts: Vec<usize>,
        dense_words: usize,
        dense_slots: Vec<flock_core::union::BooleanDenseSlot>,
        geometry: crate::circuit::GeometryReport,
        ctx_create_ns: u128,
    ) -> Self {
        let nb = order.len();
        Self {
            ctx,
            order,
            counts,
            dense_words,
            dense_slots,
            geometry,
            ctx_create_ns,
            b3_input_bufs: vec![Vec::new(); nb],
            keccak_input_bufs: vec![Vec::new(); nb],
            fp64_mul_bufs: vec![Vec::new(); nb],
            fp64_mul2_bufs: vec![Vec::new(); nb],
            fp64_ext2_mul_bufs: vec![Vec::new(); nb],
            slot_dot_row_bufs: vec![Vec::new(); nb],
            slot_dot_chunk_bufs: vec![Vec::new(); nb],
            ext2_slot_dot_row_bufs: vec![Vec::new(); nb],
            ext2_slot_dot_wchunk_bufs: vec![Vec::new(); nb],
            ext2_slot_dot_xchunk_bufs: vec![Vec::new(); nb],
            host_z_bufs: vec![Vec::new(); nb],
            host_a_bufs: vec![Vec::new(); nb],
            host_b_bufs: vec![Vec::new(); nb],
        }
    }

    /// One-time setup from a batch-invariant [`FlockLnpsCompiledShape`]: upload circuit wiring,
    /// CSR tables, and compact GPU `GateProgram`s to VRAM once per `(N, schedule)`.
    pub fn from_shape(
        tables: &PqTables,
        shape: &crate::backend::FlockLnpsCompiledShape,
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
        Ok(Self::from_ctx(
            ctx,
            shape.order,
            shape.counts.clone(),
            dense_words,
            dense_slots,
            shape.geometry.clone(),
            ctx_create_ns,
        ))
    }

    /// One-time setup: upload circuit wiring, CSR tables, and compact GPU `GateProgram`s to VRAM.
    pub fn new(tables: &PqTables, prepared: &PreparedFlockLnps) -> Result<Self, String> {
        let union = UnionInstance::new(&prepared.registry, prepared.counts.clone());
        let params = pcs_params(&union);
        let ctx_t0 = Instant::now();
        let ctx = build_union_gpu_context(tables, prepared, &union, &params)?;
        let ctx_create_ns = ctx_t0.elapsed().as_nanos();
        let dense_words = union.dense_words();
        let dense_slots = union.boolean_dense_slots();
        Ok(Self::from_ctx(
            ctx,
            prepared.order,
            prepared.counts.clone(),
            dense_words,
            dense_slots,
            prepared.geometry.clone(),
            ctx_create_ns,
        ))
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
    ) -> Result<(FlockLnpsProofBundle, FlockLnpsGpuTiming), String> {
        let raw_counts = trace.raw_counts();
        for (t_idx, &kind) in self.order.iter().enumerate() {
            if raw_counts[kind as usize] != self.counts[t_idx] {
                return Err(format!(
                    "FlockLnpsGpuSession row count mismatch for {}: expected {}, got {}",
                    kind.name(),
                    self.counts[t_idx],
                    raw_counts[kind as usize]
                ));
            }
        }
        let pack_t0 = Instant::now();
        let public = &trace.public_values;
        // Stage public words directly into persistent context-owned pinned host memory
        // (eliminates fresh 52 MiB pageable `Vec<FlockF128>` allocation + ~11 ms pageable H2D stall).
        const _: () = {
            assert!(core::mem::size_of::<F128>() == core::mem::size_of::<FlockF128>());
            assert!(core::mem::offset_of!(F128, lo) == core::mem::offset_of!(FlockF128, lo));
            assert!(core::mem::offset_of!(F128, hi) == core::mem::offset_of!(FlockF128, hi));
        };
        let pub_pinned_ptr: *mut FlockF128 = if !public.is_empty() {
            // SAFETY: Pointer stays valid until a larger `public_staging_ptr` call or context drop.
            let p = unsafe { self.ctx.public_staging_ptr(public.len()) }
                .map_err(|e| e.to_string())?;
            // SAFETY: `F128` and `FlockF128` are layout-identical `{ lo: u64, hi: u64 }`; `p`
            // owns at least `public.len()` contiguous elements and no GPU DMA reads it yet.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    public.as_ptr().cast::<FlockF128>(),
                    p,
                    public.len(),
                );
            }
            p
        } else {
            core::ptr::null_mut()
        };
        let public_ffi: &[FlockF128] = if public.is_empty() {
            &[]
        } else {
            // SAFETY: `pub_pinned_ptr` was just initialized with `public.len()` elements.
            unsafe { core::slice::from_raw_parts(pub_pinned_ptr, public.len()) }
        };

        let (out, pack_ns, prove_t0) = if self.dense_words == 0 {
            let pack_ns = pack_t0.elapsed().as_nanos();
            let prove_t0 = Instant::now();
            let dummy = FlockF128::default();
            let q_in = FlockQInput {
                q_host: &dummy as *const _,
                q_len: 0,
                q_chunk_cb: None,
                q_cb_user_data: core::ptr::null_mut(),
            };
            // SAFETY: `q_in` and `public_ffi` remain valid for the duration of `prove`.
            let out = unsafe { self.ctx.prove(&q_in, public_ffi) }.map_err(|e| e.to_string())?;
            (out, pack_ns, prove_t0)
        } else {
            let nb = self.order.len();
            let mut modes: Vec<FlockGpuPackMode> = vec![FlockGpuPackMode::Skip; nb];
            let mut gpu_offs: Vec<usize> = vec![0usize; nb];
            let mut gpu_lens: Vec<usize> = vec![0usize; nb];
            let mut slot_dot_descs: Vec<Option<FlockFp64SlotDotInput>> = vec![None; nb];
            let mut ext2_slot_dot_descs: Vec<Option<FlockFp64Ext2SlotDotInput>> = vec![None; nb];
            let mut total_in_u32s: usize = 0;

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

                if kind == TableKind::KeccakF1600 {
                    let kec_buf = &mut self.keccak_input_bufs[t_idx];
                    kec_buf.clear();
                    kec_buf.reserve(n_t);
                    kec_buf.par_extend(
                        trace
                            .keccak_rows
                            .par_iter()
                            .map(|r| FlockKeccakInput { state: r.state_in }),
                    );
                    modes[t_idx] = FlockGpuPackMode::KeccakGpu;
                    continue;
                }

                if kind == TableKind::Fp64PseudoMersenneMul {
                    let buf = &mut self.fp64_mul_bufs[t_idx];
                    buf.clear();
                    buf.reserve(n_t);
                    buf.par_extend(
                        trace
                            .mul_rows
                            .par_iter()
                            .map(|r| FlockFp64MulInput { a: r.a, b: r.b }),
                    );
                    modes[t_idx] = FlockGpuPackMode::Fp64MulGpu;
                    continue;
                }

                if kind == TableKind::Fp64Mul2 {
                    let buf = &mut self.fp64_mul2_bufs[t_idx];
                    buf.clear();
                    buf.reserve(n_t);
                    buf.par_extend(trace.mul2_rows.par_iter().map(|r| FlockFp64Mul2Input {
                        a0: r.a0,
                        b0: r.b0,
                        a1: r.a1,
                        b1: r.b1,
                    }));
                    modes[t_idx] = FlockGpuPackMode::Fp64Mul2Gpu;
                    continue;
                }

                if kind == TableKind::Fp64Ext2Mul {
                    let buf = &mut self.fp64_ext2_mul_bufs[t_idx];
                    buf.clear();
                    buf.reserve(n_t);
                    buf.par_extend(trace.ext2_mul_rows.par_iter().map(|r| {
                        FlockFp64Ext2MulInput {
                            a0: r.a0,
                            a1: r.a1,
                            b0: r.b0,
                            b1: r.b1,
                        }
                    }));
                    modes[t_idx] = FlockGpuPackMode::Fp64Ext2MulGpu;
                    continue;
                }

                if kind == TableKind::Fp64SlotDot {
                    let r_buf = &mut self.slot_dot_row_bufs[t_idx];
                    let c_buf = &mut self.slot_dot_chunk_bufs[t_idx];
                    c_buf.clear();
                    c_buf.reserve(trace.slot_dot_chunks.len());
                    for ch in &trace.slot_dot_chunks {
                        c_buf.push(FlockFp64SlotDotChunk {
                            w1: ch.w1,
                            w2: ch.w2,
                            bias: ch.bias,
                            wgt_crt: core::array::from_fn(|r| {
                                core::array::from_fn(|k| {
                                    FlockF128::from_u128(ch.wgt_crt[r / 2][k][r % 2])
                                })
                            }),
                            bias_crt: core::array::from_fn(|r| FlockF128::from_u128(ch.bias_crt[r])),
                            wgt_mod29: core::array::from_fn(|k| {
                                FlockF128::from_u128(ch.wgt_mod29[k])
                            }),
                            bias_mod29: FlockF128::from_u128(ch.bias_mod29),
                        });
                    }
                    r_buf.clear();
                    r_buf.reserve(n_t);
                    r_buf.par_extend(trace.slot_dot_rows.par_iter().map(|r| FlockFp64SlotDotRow {
                        w: r.w,
                        acc_in: [r.acc_in[0][0], r.acc_in[0][1], r.acc_in[1][0], r.acc_in[1][1]],
                        chunk: r.chunk,
                        _pad0: 0,
                    }));
                    slot_dot_descs[t_idx] = Some(FlockFp64SlotDotInput {
                        rows: r_buf.as_ptr(),
                        num_rows: r_buf.len() as u64,
                        chunks: c_buf.as_ptr(),
                        num_chunks: c_buf.len() as u64,
                    });
                    modes[t_idx] = FlockGpuPackMode::Fp64SlotDotGpu;
                    continue;
                }

                if kind == TableKind::Fp64Ext2SlotDot {
                    let r_buf = &mut self.ext2_slot_dot_row_bufs[t_idx];
                    let w_buf = &mut self.ext2_slot_dot_wchunk_bufs[t_idx];
                    let x_buf = &mut self.ext2_slot_dot_xchunk_bufs[t_idx];

                    let mut mat_bases = Vec::with_capacity(trace.ext2_slot_dot_mats.len());
                    let mut total_wchunks = 0usize;
                    for mat in &trace.ext2_slot_dot_mats {
                        mat_bases.push(total_wchunks as u32);
                        total_wchunks += mat.chunks.len();
                    }
                    w_buf.clear();
                    w_buf.reserve(total_wchunks);
                    for mat in &trace.ext2_slot_dot_mats {
                        for ch in &mat.chunks {
                            w_buf.push(FlockFp64Ext2SlotDotWChunk {
                                w_crt_odd: core::array::from_fn(|r| {
                                    core::array::from_fn(|j| {
                                        FlockF128::from_u128(ch.w_crt_odd[r][j])
                                    })
                                }),
                                w_mod16: core::array::from_fn(|r| {
                                    core::array::from_fn(|g| FlockF128::from_u128(ch.w_mod16[r][g]))
                                }),
                                bw_odd: core::array::from_fn(|r| FlockF128::from_u128(ch.bw_odd[r])),
                                bw_pow2: ch.bw_pow2,
                            });
                        }
                    }
                    x_buf.clear();
                    x_buf.reserve(trace.ext2_slot_dot_x_chunks.len());
                    x_buf.par_extend(trace.ext2_slot_dot_x_chunks.par_iter().map(|xc| {
                        FlockFp64Ext2SlotDotXChunk {
                            x_crt_odd: core::array::from_fn(|c| {
                                core::array::from_fn(|j| FlockF128::from_u128(xc.x_crt_odd[c][j]))
                            }),
                            x_mod16: core::array::from_fn(|c| {
                                core::array::from_fn(|g| FlockF128::from_u128(xc.x_mod16[c][g]))
                            }),
                            bx_odd: core::array::from_fn(|c| FlockF128::from_u128(xc.bx_odd[c])),
                            bx_pow2: xc.bx_pow2,
                            _pad0: 0,
                        }
                    }));
                    r_buf.clear();
                    r_buf.reserve(n_t);
                    r_buf.par_extend(trace.ext2_slot_dot_rows.par_iter().map(|r| {
                        FlockFp64Ext2SlotDotRow {
                            acc_in_odd: core::array::from_fn(|l| {
                                FlockF128::from_u128(r.acc_in_odd[l])
                            }),
                            acc_in_pow2: FlockF128::from_u128(r.acc_in_pow2),
                            w_chunk_idx: mat_bases[r.mat_idx as usize] + r.chunk_idx,
                            x_chunk_idx: r.x_chunk_idx,
                        }
                    }));
                    ext2_slot_dot_descs[t_idx] = Some(FlockFp64Ext2SlotDotInput {
                        rows: r_buf.as_ptr(),
                        num_rows: r_buf.len() as u64,
                        w_chunks: w_buf.as_ptr(),
                        num_w_chunks: w_buf.len() as u64,
                        x_chunks: x_buf.as_ptr(),
                        num_x_chunks: x_buf.len() as u64,
                    });
                    modes[t_idx] = FlockGpuPackMode::Fp64Ext2SlotDotGpu;
                    continue;
                }

                let (prog, _one_gate, gates_len) = program_for_kind(tables, kind);
                let can_gpu = matches!(prog.tape, ProgramTape::Compact { .. })
                    && gates_len > 0
                    && prog.num_regs > 0
                    && prog.num_input_regs > 0;

                if can_gpu {
                    let input_u32s = prog.num_input_regs.div_ceil(32);
                    let len_u32s = n_t * input_u32s;
                    gpu_offs[t_idx] = total_in_u32s;
                    gpu_lens[t_idx] = len_u32s;
                    total_in_u32s += (len_u32s + 3) & !3;
                    modes[t_idx] = FlockGpuPackMode::Gpu;
                } else {
                    return Err(format!(
                        "FlockLnpsGpuSession::prove_trace: table {} (n_t={n_t}, num_regs={}) is not GPU-packable; silent CPU HostWords fallback is disabled",
                        kind.name(),
                        prog.num_regs
                    ));
                }
            }

            // Acquire context-owned cached pinned DMA staging buffer so `stage_gpu_input_bits`
            // writes directly into pinned memory with zero intermediate `Vec<u32>` or `memcpy`.
            let staging_base: *mut u32 = if total_in_u32s > 0 {
                // SAFETY: Pointer stays valid until a larger `pack_staging_ptr` call or context drop.
                unsafe { self.ctx.pack_staging_ptr(total_in_u32s) }.map_err(|e| e.to_string())?
            } else {
                core::ptr::null_mut()
            };

            if total_in_u32s > 0 {
                // SAFETY: `staging_base` owns at least `total_in_u32s` contiguous `u32` words
                // and no GPU DMA reads it until `prove_gpu_pack` is invoked below.
                let staging = unsafe { core::slice::from_raw_parts_mut(staging_base, total_in_u32s) };
                for (t_idx, &kind) in self.order.iter().enumerate() {
                    if modes[t_idx] != FlockGpuPackMode::Gpu {
                        continue;
                    }
                    let n_t = self.counts[t_idx];
                    let off = gpu_offs[t_idx];
                    let len = gpu_lens[t_idx];
                    let (prog, one_gate, _) = program_for_kind(tables, kind);
                    stage_gpu_input_bits(trace, kind, prog, one_gate, n_t, &mut staging[off..off + len]);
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
                        let ptr = if gpu_lens[t_idx] > 0 {
                            // SAFETY: `gpu_offs[t_idx] + gpu_lens[t_idx] <= total_in_u32s`.
                            unsafe { staging_base.add(gpu_offs[t_idx]) }.cast()
                        } else {
                            core::ptr::null()
                        };
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Gpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: gpu_lens[t_idx] as u64,
                            data: ptr,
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
                    FlockGpuPackMode::KeccakGpu => {
                        let kec_buf = &self.keccak_input_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::KeccakGpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: kec_buf.len() as u64,
                            data: kec_buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Fp64MulGpu => {
                        let buf = &self.fp64_mul_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Fp64MulGpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: buf.len() as u64,
                            data: buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Fp64Mul2Gpu => {
                        let buf = &self.fp64_mul2_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Fp64Mul2Gpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: buf.len() as u64,
                            data: buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Fp64Ext2MulGpu => {
                        let buf = &self.fp64_ext2_mul_bufs[t_idx];
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Fp64Ext2MulGpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: buf.len() as u64,
                            data: buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Fp64SlotDotGpu => {
                        let desc = slot_dot_descs[t_idx].as_ref().expect("slot_dot desc");
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Fp64SlotDotGpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: desc.num_rows,
                            data: (desc as *const FlockFp64SlotDotInput).cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                    }
                    FlockGpuPackMode::Fp64Ext2SlotDotGpu => {
                        let desc = ext2_slot_dot_descs[t_idx]
                            .as_ref()
                            .expect("ext2_slot_dot desc");
                        table_inputs.push(FlockGpuPackTableInput {
                            mode: FlockGpuPackMode::Fp64Ext2SlotDotGpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: desc.num_rows,
                            data: (desc as *const FlockFp64Ext2SlotDotInput).cast(),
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
            // SAFETY: All backing buffers (`h_pinned_pack` via `staging_base`, `b3_input_bufs`,
            // `keccak_input_bufs`, `fp64_*_bufs`, `slot_dot_*`, `ext2_slot_dot_*`, `host_{z,a,b}_bufs`,
            // `public_ffi`) remain alive and unmodified during `prove_gpu_pack`.
            let out = unsafe {
                self.ctx
                    .prove_gpu_pack(&table_inputs, self.dense_words as u64, public_ffi)
            }
            .map_err(|e| e.to_string())?;
            (out, pack_ns, prove_t0)
        };

        let commit_ns = out.commit_ns();
        let zerocheck_ns = out.zerocheck_ns();
        let lincheck_ns = out.lincheck_ns();
        let wiring_ns = out.wiring_ns();
        let merged_open_ns = out.merged_open_ns();
        let gpu_pack_ns = out.gpu_pack_ns();
        let gpu_total_ns = out.total_ns();
        let peak_vram_bytes = out.peak_vram_bytes();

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

        let bundle = FlockLnpsProofBundle {
            proof,
            commitment,
            claims: UnionClassClaims {
                boolean: None,
                element: None,
            },
            public_values: public.clone(),
            geometry: self.geometry.clone(),
            pub_bindings: trace.pub_bindings.clone(),
        };

        let timing = FlockLnpsGpuTiming {
            ctx_create_ns: 0,
            pack_ns,
            prove_ns: prove_t0.elapsed().as_nanos(),
            commit_ns,
            zerocheck_ns,
            lincheck_ns,
            wiring_ns,
            merged_open_ns,
            gpu_pack_ns,
            gpu_total_ns,
            peak_vram_bytes,
        };

        Ok((bundle, timing))
    }
}

/// Prove a [`PreparedFlockLnps`] union circuit on the GPU (one-shot convenience wrapper around
/// [`FlockLnpsGpuSession`]).
pub fn prove_gpu(
    tables: &PqTables,
    prepared: &PreparedFlockLnps,
) -> Result<(FlockLnpsProofBundle, FlockLnpsGpuTiming), String> {
    let mut session = FlockLnpsGpuSession::new(tables, prepared)?;
    let ctx_create_ns = session.ctx_create_ns();
    let (bundle, mut timing) = session.prove_trace(tables, &prepared.trace)?;
    timing.ctx_create_ns = ctx_create_ns;
    Ok((bundle, timing))
}
