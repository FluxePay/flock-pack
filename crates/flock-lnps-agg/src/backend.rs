//! Stage-B Flock Backend: `Registry` / `Circuit` / `UnionInstance` compilation,
//! CPU streaming & non-streaming `prove_fast_ligerito_union_circuit` +
//! `verify_ligerito_union_circuit`, and Blackwell CUDA GPU-pack descriptor builder.

use std::time::Instant;

use flock_core::{
    circuit::{Cell, Circuit},
    lincheck::LincheckCircuit,
    pcs::{
        Commitment, PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::{R1csProofCircuitMerged, UnionClassClaims},
    schedule::Registry,
    union::{BooleanDenseSlot, UnionInstance},
    verifier::{FlockVerifyError, verify_ligerito_union_circuit},
    zerocheck::AbTileStream,
};
use flock_field::F128;
use flock_prover::{
    challenger::FsChallenger,
    prover::{
        UnionSlotProverInput, prove_fast_ligerito_union_circuit,
        prove_fast_ligerito_union_circuit_streaming,
    },
    r1cs_hashes::blake3 as hash,
};
use rayon::prelude::*;

use crate::circuit::{
    GeometryReport, NUM_TABLE_KINDS, PqTables, PqTrace, FlockLnpsStatement, TableKind,
    try_build_flock_lnps_verifier_trace, validate_stage_b_metadata,
};
use crate::tables::{
    Fp64Ext2FoldTable, Fp64Ext2MulTable, Fp64ModAddSub2Table, Fp64ModAddSubTable, Fp64Mul2Table,
    Fp64PseudoMersenneMulTable, Fp64SlotDotTable, Fp64TailDotTable, GateProgram, NO_REG_WIDE,
    Plane, ROWS, TernaryFsDeriveTable, fill_z_dense_from_program, fill_zab_slot_from_program,
    stage_const_one, stream_ab_tiles_from_program,
};

pub const STAGE_B_DOMAIN: &[u8] = b"fluxe-pq-stage-b-v1";

pub fn pcs_params(union: &UnionInstance<'_>) -> PcsParams {
    let m = union.dense_m();
    let profile = if m >= 24 {
        LigeritoProfile::FastAffine
    } else {
        LigeritoProfile::Fast
    };
    let log_batch_size = embedded_initial_k_or_default(m, profile);
    PcsParams {
        m,
        log_inv_rate: 1,
        log_batch_size,
        profile,
        num_lanes: union.commit_lanes(log_batch_size),
        merkle_hash: Default::default(),
    }
}

pub struct FlockLnpsProofBundle {
    pub proof: R1csProofCircuitMerged,
    pub commitment: Commitment,
    pub claims: UnionClassClaims,
    pub public_values: Vec<F128>,
    pub geometry: GeometryReport,
    /// Native Stage-B public bindings (`FoldSponge` `PubWord` waves + `SpendCcs` `fee`),
    /// verified natively against `pubs` by `verify_with_shape` / `verify_flock_lnps`.
    pub pub_bindings: Option<crate::akita_agg_verifier::FlockLnpsPublicBindings>,
}

#[derive(Clone, Copy, Debug)]
pub struct FlockLnpsTiming {
    pub prepare_ns: u128,
    pub pack_ns: u128,
    pub prove_ns: u128,
    pub verify_ns: u128,
}

/// Batch-invariant precompiled Stage-B circuit shape (compiled ONCE per `(N, schedule)` and reused
/// across arbitrary batches for both proving and verification with zero recompilation).
pub struct FlockLnpsCompiledShape {
    pub num_slots: usize,
    pub order: [TableKind; NUM_TABLE_KINDS],
    pub registry: Registry,
    pub circuit: Circuit,
    pub counts: Vec<usize>,
    pub fixed_public: Vec<Option<F128>>,
    pub public_template: Vec<F128>,
    pub pub_input_indices: Vec<usize>,
    pub geometry: GeometryReport,
}

impl FlockLnpsCompiledShape {
    pub fn from_prepared(prepared: PreparedFlockLnps) -> Self {
        let pub_input_indices: Vec<usize> = prepared
            .trace
            .fixed_public
            .iter()
            .enumerate()
            .filter_map(|(idx, opt)| opt.is_none().then_some(idx))
            .collect();
        Self {
            num_slots: prepared.trace.num_slots,
            order: prepared.order,
            registry: prepared.registry,
            circuit: prepared.circuit,
            counts: prepared.counts,
            fixed_public: prepared.trace.fixed_public,
            public_template: prepared.trace.public_values,
            pub_input_indices,
            geometry: prepared.geometry,
        }
    }

    pub fn compile(tables: &PqTables, trace: PqTrace) -> Self {
        Self::from_prepared(PreparedFlockLnps::compile(tables, trace))
    }

    /// Compiles the batch-invariant Stage-B circuit shape directly from the pinned B3
    /// catalog row `(nv_G, nv_V)` without needing a warmup Stage-A proof!
    pub fn compile_from_catalog(
        tables: &PqTables,
        pp: &lnps_zk::ClientPublicParams,
        matrices: &lnps_batch_statement::layout::PublicMatrices,
        verifier_setup: &akita_types::AkitaVerifierSetup<lnps_batch_statement::config::AggBaseField>,
        n_slots: usize,
    ) -> Self {
        let trace =
            crate::circuit::build_flock_lnps_shape_trace(pp, matrices, verifier_setup, n_slots);
        Self::compile(tables, trace)
    }

    /// Persist this precompiled Stage-B circuit shape to disk (cryptographically pinned by
    /// `registry.digest()` and `circuit.digest()`) so repeated benchmark runs skip tracing
    /// the batch-invariant shape circuit.
    pub fn save_to_file(&self, path: &std::path::Path) -> Result<(), String> {
        #[derive(serde::Serialize)]
        struct ShapeCacheWire<'a> {
            magic: [u8; 8],
            num_slots: usize,
            nu: usize,
            registry_digest: [u8; 32],
            circuit_digest: [u8; 32],
            counts: &'a [usize],
            fixed_public: Vec<Option<(u64, u64)>>,
            public_template: Vec<(u64, u64)>,
            pub_input_indices: &'a [usize],
            geometry: &'a GeometryReport,
            wire_offsets: Vec<u32>,
            wire_cells: Vec<u32>,
        }

        let wires = self.circuit.wires();
        let total_cells: usize = wires.iter().map(Vec::len).sum();
        let mut wire_offsets = Vec::with_capacity(wires.len() + 1);
        let mut wire_cells = Vec::with_capacity(total_cells);
        wire_offsets.push(0u32);
        for class in wires {
            for &idx in class {
                wire_cells.push(idx as u32);
            }
            wire_offsets.push(wire_cells.len() as u32);
        }

        let payload = ShapeCacheWire {
            magic: *b"FLKSHP01",
            num_slots: self.num_slots,
            nu: self.registry.nu(),
            registry_digest: self.registry.digest(),
            circuit_digest: self.circuit.digest(),
            counts: &self.counts,
            fixed_public: self
                .fixed_public
                .iter()
                .map(|o| o.map(|v| (v.lo, v.hi)))
                .collect(),
            public_template: self.public_template.iter().map(|v| (v.lo, v.hi)).collect(),
            pub_input_indices: &self.pub_input_indices,
            geometry: &self.geometry,
            wire_offsets,
            wire_cells,
        };

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
            }
        }
        let file = std::fs::File::create(path)
            .map_err(|e| format!("create shape cache {}: {e}", path.display()))?;
        let mut writer = std::io::BufWriter::new(file);
        bincode::serialize_into(&mut writer, &payload)
            .map_err(|e| format!("serialize shape cache {}: {e}", path.display()))?;
        std::io::Write::flush(&mut writer)
            .map_err(|e| format!("flush shape cache {}: {e}", path.display()))?;
        Ok(())
    }

    /// Load a precompiled Stage-B circuit shape from disk and verify exact `num_slots`,
    /// `registry.digest()`, and `circuit.digest()` parity.
    pub fn load_from_file(
        tables: &PqTables,
        path: &std::path::Path,
        expected_num_slots: usize,
    ) -> Result<Self, String> {
        #[derive(serde::Deserialize)]
        struct ShapeCacheOwned {
            magic: [u8; 8],
            num_slots: usize,
            nu: usize,
            registry_digest: [u8; 32],
            circuit_digest: [u8; 32],
            counts: Vec<usize>,
            fixed_public: Vec<Option<(u64, u64)>>,
            public_template: Vec<(u64, u64)>,
            pub_input_indices: Vec<usize>,
            geometry: GeometryReport,
            wire_offsets: Vec<u32>,
            wire_cells: Vec<u32>,
        }

        let file = std::fs::File::open(path)
            .map_err(|e| format!("open shape cache {}: {e}", path.display()))?;
        let reader = std::io::BufReader::new(file);
        let cached: ShapeCacheOwned = bincode::deserialize_from(reader)
            .map_err(|e| format!("deserialize shape cache {}: {e}", path.display()))?;
        if cached.magic != *b"FLKSHP01" {
            return Err("invalid FlockLnpsCompiledShape cache magic".to_string());
        }
        if cached.num_slots != expected_num_slots {
            return Err(format!(
                "shape cache num_slots {} != expected {}",
                cached.num_slots, expected_num_slots
            ));
        }

        let order = tables.ordered_kinds();
        let registry = Registry::new(tables.table_types(), cached.nu);
        if registry.digest() != cached.registry_digest {
            return Err("shape cache registry_digest mismatch (PqTables changed)".to_string());
        }

        let fixed_public: Vec<Option<F128>> = cached
            .fixed_public
            .into_iter()
            .map(|o| o.map(|(lo, hi)| F128::new(lo, hi)))
            .collect();
        let public_template: Vec<F128> = cached
            .public_template
            .into_iter()
            .map(|(lo, hi)| F128::new(lo, hi))
            .collect();

        let nu = cached.nu;
        let row_mask = (1usize << nu) - 1;
        let mut wires: Vec<Vec<Cell>> = Vec::with_capacity(cached.wire_offsets.len().saturating_sub(1));
        for win in cached.wire_offsets.windows(2) {
            let start = win[0] as usize;
            let end = win[1] as usize;
            if end < start || end > cached.wire_cells.len() {
                return Err("corrupt wire_offsets in shape cache".to_string());
            }
            let class = cached.wire_cells[start..end]
                .iter()
                .map(|&idx| {
                    let u = idx as usize;
                    Cell {
                        slot: u >> nu,
                        row: u & row_mask,
                    }
                })
                .collect();
            wires.push(class);
        }

        let circuit = Circuit::new_with_fixed_public(
            &registry,
            cached.counts.clone(),
            fixed_public.clone(),
            wires,
        )
        .map_err(|e| format!("cached circuit invalid: {e:?}"))?
        .with_unwired_pruned()
        .with_public_columns_opened()
        .with_live_slots_packed();

        if circuit.digest() != cached.circuit_digest {
            return Err("shape cache circuit_digest mismatch after reconstruction".to_string());
        }

        Ok(Self {
            num_slots: cached.num_slots,
            order,
            registry,
            circuit,
            counts: cached.counts,
            fixed_public,
            public_template,
            pub_input_indices: cached.pub_input_indices,
            geometry: cached.geometry,
        })
    }

    /// Reconstructs the exact Stage-B public-value vector for any batch statement `st`
    /// without rebuilding the circuit or reading `stage_a_proof`, enforcing:
    /// 1. `D_pub == compute_d_pub(pubs)`
    /// 2. `FlockLnpsPublicBindings` (`FoldSponge` `PubWord` wave + `SpendCcs` `fee`)
    /// 3. `BatchDigestsCheck::verify_native(pubs, digests)` (`digests <-> pubs` + MLE)
    pub fn extract_public_values(
        &self,
        st: &FlockLnpsStatement<'_>,
        bindings: &crate::akita_agg_verifier::FlockLnpsPublicBindings,
    ) -> Result<Vec<F128>, FlockLnpsVerifyError> {
        use akita_serialization::{AkitaDeserialize, Compress, Validate};
        use akita_types::CommittedGroup;
        use lnps_batch_statement::config::AggBaseField;
        use lnps_batch_statement::layout::compute_d_pub;

        let pa = st.stage_a_pub;
        let (expected_nv_g, expected_nv_v) =
            validate_stage_b_metadata(st).map_err(FlockLnpsVerifyError::MalformedStatement)?;
        if pa.n_slots != self.num_slots || st.pubs.len() != self.num_slots {
            return Err(FlockLnpsVerifyError::MalformedStatement(format!(
                "statement n_slots {} / pubs.len() {} != shape num_slots {}",
                pa.n_slots,
                st.pubs.len(),
                self.num_slots
            )));
        }
        if pa.matrix_seed != st.matrices.matrix_seed || st.matrices.matrix_seed != st.pp.seed_32b {
            return Err(FlockLnpsVerifyError::MalformedStatement(
                "Stage-A matrix_seed mismatch".into(),
            ));
        }
        // Overlap single-threaded `D_pub` SHAKE256 hashing with the independent native public
        // binding checks while enforcing every check unconditionally with identical precedence.
        let (expected_d_pub, native_checks_res) = rayon::join(
            || compute_d_pub(st.pubs),
            || -> Result<&crate::sponge_circuit::SetupMleBinding, FlockLnpsVerifyError> {
                // 1. Native Stage-B verifier `FoldSponge` `PubWord` + `SpendCcs` `fee` checks.
                if !bindings.verify_against_pubs(st.pubs) {
                    return Err(FlockLnpsVerifyError::MalformedStatement(
                        "Stage-B native sponge/fee public binding check failed against batch public inputs"
                            .into(),
                    ));
                }
                // 1b. Native Stage-B verifier `SetupMleBinding` check against `setup_exp.shared_matrix`.
                let setup_mle = bindings.setup_mle_binding.as_ref().ok_or_else(|| {
                    FlockLnpsVerifyError::MalformedStatement(
                        "Stage-B public bindings missing required SetupMleBinding".into(),
                    )
                })?;
                let setup_u64s =
                    crate::akita_verifier_circuit::cached_setup_u64s(st.verifier_setup);
                if !setup_mle.verify_against_setup(&setup_u64s) {
                    return Err(FlockLnpsVerifyError::MalformedStatement(
                        "Stage-B native SetupMleBinding evaluation failed against verifier setup matrix"
                            .into(),
                    ));
                }
                // 2. Native `digests` <-> `pubs` + MLE check.
                pa.digests_check
                    .verify_native(st.pubs, st.digests)
                    .map_err(|e| {
                        FlockLnpsVerifyError::MalformedStatement(format!(
                            "Stage-B native digests_check failed: {e}"
                        ))
                    })?;
                Ok(setup_mle)
            },
        );
        if expected_d_pub != pa.d_pub {
            return Err(FlockLnpsVerifyError::MalformedStatement(
                "Stage-A D_pub mismatch against batch public inputs".into(),
            ));
        }
        let setup_mle = native_checks_res?;

        let commit_g = CommittedGroup::<AggBaseField>::deserialize_with_mode(
            &pa.commit_g_bytes[..],
            Compress::Yes,
            Validate::Yes,
            &(),
        )
        .map_err(|e| FlockLnpsVerifyError::MalformedStatement(format!("invalid commit_g: {e}")))?;
        let commit_v = CommittedGroup::<AggBaseField>::deserialize_with_mode(
            &pa.commit_v_bytes[..],
            Compress::Yes,
            Validate::Yes,
            &(),
        )
        .map_err(|e| FlockLnpsVerifyError::MalformedStatement(format!("invalid commit_v: {e}")))?;
        if commit_g.profile().group.num_vars() != expected_nv_g
            || commit_v.profile().group.num_vars() != expected_nv_v
        {
            return Err(FlockLnpsVerifyError::MalformedStatement(format!(
                "Stage-A commitment num_vars ({}, {}) != expected ({expected_nv_g}, {expected_nv_v})",
                commit_g.profile().group.num_vars(),
                commit_v.profile().group.num_vars()
            )));
        }

        let push_ext2 = |dst: &mut Vec<F128>, e: crate::tables::Fp64Ext2| {
            dst.push(F128::new(e.c0, 0));
            dst.push(F128::new(e.c1, 0));
        };
        let push_jolt_ext2 =
            |dst: &mut Vec<F128>, e: lnps_batch_statement::config::AggExtField| {
                dst.push(F128::new(e.c0().to_canonical_u64(), 0));
                dst.push(F128::new(e.c1().to_canonical_u64(), 0));
            };

        let mut dyn_vals = Vec::with_capacity(self.pub_input_indices.len());
        // 1. d_pub (2 F128s)
        dyn_vals.push(F128::new(
            u64::from_le_bytes(pa.d_pub[0..8].try_into().unwrap()),
            u64::from_le_bytes(pa.d_pub[8..16].try_into().unwrap()),
        ));
        dyn_vals.push(F128::new(
            u64::from_le_bytes(pa.d_pub[16..24].try_into().unwrap()),
            u64::from_le_bytes(pa.d_pub[24..32].try_into().unwrap()),
        ));
        // 2. matrix_seed (4 u64s)
        for i in 0..4 {
            dyn_vals.push(F128::new(
                u64::from_le_bytes(st.matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ));
        }
        // 3. commit_g_bytes & commit_v_bytes chunks (u64s)
        for raw in [&pa.commit_g_bytes[..], &pa.commit_v_bytes[..]] {
            for chunk in raw.chunks(8) {
                let mut buf = [0u8; 8];
                buf[..chunk.len()].copy_from_slice(chunk);
                dyn_vals.push(F128::new(u64::from_le_bytes(buf), 0));
            }
        }
        // 4. FoldSponge `PubWord` wave bindings
        for sb in &bindings.sponge_pub_bindings {
            for &x in &sb.r_slot {
                push_ext2(&mut dyn_vals, x);
            }
            for &x in &sb.word_weights {
                push_ext2(&mut dyn_vals, x);
            }
            push_ext2(&mut dyn_vals, sb.v_pub_eval);
        }
        // 6. SpendCcs `fee` binding
        for &x in &bindings.ccs_fee_binding.r_i_reg2 {
            push_ext2(&mut dyn_vals, x);
        }
        for &x in &bindings.ccs_fee_binding.eq_fee_bits {
            push_ext2(&mut dyn_vals, x);
        }
        push_ext2(&mut dyn_vals, bindings.ccs_fee_binding.pub_fee_val);
        // 7. DigestsCheck wires (`r_dig_slot`, `r_dig_idx`, `v_dig_claim`)
        for &x in &pa.digests_check.r_dig_slot {
            push_jolt_ext2(&mut dyn_vals, x);
        }
        for &x in &pa.digests_check.r_dig_idx {
            push_jolt_ext2(&mut dyn_vals, x);
        }
        push_jolt_ext2(&mut dyn_vals, pa.digests_check.v_dig_claim);
        // 8. Root commitment digests + coefficients for `(G, V)` in group order
        for cg in [&commit_g, &commit_v] {
            let dig_bytes = cg.digest().as_bytes();
            for k in 0..4 {
                dyn_vals.push(F128::new(
                    u64::from_le_bytes(dig_bytes[k * 8..(k + 1) * 8].try_into().unwrap()),
                    0,
                ));
            }
            for c in cg.commitment().rows().coeffs() {
                dyn_vals.push(F128::new(c.to_canonical_u64(), 0));
            }
        }
        // 9. Batched `setup_exp.shared_matrix` MLE opening `(point, eval)`
        for &x in &setup_mle.point {
            push_ext2(&mut dyn_vals, x);
        }
        push_ext2(&mut dyn_vals, setup_mle.eval);

        if dyn_vals.len() != self.pub_input_indices.len() {
            return Err(FlockLnpsVerifyError::MalformedStatement(format!(
                "dynamic pub_input count {} != shape pub_input_indices {}",
                dyn_vals.len(),
                self.pub_input_indices.len()
            )));
        }

        let mut pub_vals = self.public_template.clone();
        for (&idx, val) in self.pub_input_indices.iter().zip(dyn_vals) {
            pub_vals[idx] = val;
        }
        Ok(pub_vals)
    }
}

pub struct PreparedFlockLnps {
    pub trace: PqTrace,
    pub order: [TableKind; NUM_TABLE_KINDS],
    pub registry: Registry,
    pub circuit: Circuit,
    pub counts: Vec<usize>,
    pub geometry: GeometryReport,
}

impl PreparedFlockLnps {
    pub fn compile(tables: &PqTables, trace: PqTrace) -> Self {
        let order = tables.ordered_kinds();
        let counts = trace.counts_for(tables);
        let (registry, circuit) = trace.to_circuit_and_registry(tables);
        let geometry = {
            let union = UnionInstance::new(&registry, counts.clone());
            let dense_words = union.dense_words();
            let committed_words = union.committed_words();
            let dense_m = union.dense_m();
            let nu = registry.nu();
            let table_geoms: Vec<crate::circuit::TableGeometry> = order
                .iter()
                .zip(registry.types())
                .zip(&counts)
                .map(|((&kind, ty), &rows)| crate::circuit::TableGeometry {
                    kind: kind.name().to_string(),
                    operations: rows,
                    pack: 1,
                    ports: ty.io_schema.len(),
                    rows,
                    useful_bits: ty.useful_bits,
                    width: 1usize << ty.k_log,
                })
                .collect();
            let total_ops: usize = counts.iter().sum();
            let width_sum: usize = table_geoms.iter().map(|t| t.width).sum();
            let copy_classes = circuit.wires().len();
            let wired_cells: usize = circuit.wires().iter().map(|c| c.len()).sum();
            GeometryReport {
                capacity: 1usize << nu,
                committed_words,
                copy_cells: 1usize << circuit.cells().mu(),
                copy_classes,
                dense_words,
                dense_m,
                miller_terms: 0,
                mixed: union.has_element(),
                n: trace.num_slots,
                operations: total_ops,
                padded_bits: 1usize << dense_m,
                public_words: trace.public_values.len().next_power_of_two(),
                separate_g1: false,
                tables: table_geoms,
                terminal_equations: trace.terminal_equations,
                width_sum,
                wired_cells,
            }
        };
        Self {
            trace,
            order,
            registry,
            circuit,
            counts,
            geometry,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-table GateProgram row staging helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn stage_bits(
    program: &GateProgram,
    gate_base: usize,
    nbits: usize,
    val: u64,
    lane: usize,
    bit_pos: usize,
    regs: &mut [Plane],
) {
    let mask_bit = 1u64 << bit_pos;
    for b in 0..nbits {
        if (val >> b) & 1 != 0 {
            let reg = program.input_regs[gate_base + b];
            if reg != NO_REG_WIDE {
                regs[reg as usize][lane] |= mask_bit;
            }
        }
    }
}

#[inline(always)]
fn stage_bytes(
    program: &GateProgram,
    gate_base: usize,
    bytes: &[u8],
    lane: usize,
    bit_pos: usize,
    regs: &mut [Plane],
) {
    let mask_bit = 1u64 << bit_pos;
    for (byte_idx, &byte) in bytes.iter().enumerate() {
        if byte == 0 {
            continue;
        }
        for b in 0..8 {
            if (byte >> b) & 1 != 0 {
                let reg = program.input_regs[gate_base + byte_idx * 8 + b];
                if reg != NO_REG_WIDE {
                    regs[reg as usize][lane] |= mask_bit;
                }
            }
        }
    }
}

#[inline(always)]
fn stage_bits_u128(
    program: &GateProgram,
    gate_base: usize,
    nbits: usize,
    val: u128,
    lane: usize,
    bit_pos: usize,
    regs: &mut [Plane],
) {
    let lo_bits = nbits.min(64);
    stage_bits(program, gate_base, lo_bits, val as u64, lane, bit_pos, regs);
    if nbits > 64 {
        stage_bits(
            program,
            gate_base + 64,
            nbits - 64,
            (val >> 64) as u64,
            lane,
            bit_pos,
            regs,
        );
    }
}

pub(crate) fn program_for_kind(tables: &PqTables, kind: TableKind) -> (&GateProgram, usize, usize) {
    match kind {
        TableKind::TernaryFsDerive => (
            &tables.ternary.program,
            tables.ternary.table.one,
            tables.ternary.table.gates.len(),
        ),
        TableKind::SlotPack62 => (
            &tables.slot_pack.program,
            tables.slot_pack.table.one,
            tables.slot_pack.table.gates.len(),
        ),
        TableKind::Fp64SlotDot => (
            &tables.slot_dot.program,
            tables.slot_dot.table.one,
            tables.slot_dot.table.gates.len(),
        ),
        TableKind::Fp64TailDot => (
            &tables.tail_dot.program,
            tables.tail_dot.table.one,
            tables.tail_dot.table.gates.len(),
        ),
        TableKind::Fp64Ext2Fold => (
            &tables.ext2_fold.program,
            tables.ext2_fold.table.one,
            tables.ext2_fold.table.gates.len(),
        ),
        TableKind::Fp64Ext2Mul => (
            &tables.ext2_mul.program,
            tables.ext2_mul.table.one,
            tables.ext2_mul.table.gates.len(),
        ),
        TableKind::WeightCrt => (
            &tables.weight_crt.program,
            tables.weight_crt.table.one,
            tables.weight_crt.table.gates.len(),
        ),
        TableKind::Pack4x29 => (
            &tables.pack_4x29.program,
            tables.pack_4x29.table.one,
            tables.pack_4x29.table.gates.len(),
        ),
        TableKind::Fp64PseudoMersenneMul => (
            &tables.mul.program,
            tables.mul.table.one,
            tables.mul.table.gates.len(),
        ),
        TableKind::Fp64Mul2 => (
            &tables.mul2.program,
            tables.mul2.table.one,
            tables.mul2.table.gates.len(),
        ),
        TableKind::Fp64ModAddSub => (
            &tables.add_sub.program,
            tables.add_sub.table.one,
            tables.add_sub.table.gates.len(),
        ),
        TableKind::Fp64ModAddSub2 => (
            &tables.add_sub2.program,
            tables.add_sub2.table.one,
            tables.add_sub2.table.gates.len(),
        ),
        TableKind::KeccakF1600 => (
            &tables.keccak.program,
            tables.keccak.table.one,
            tables.keccak.table.gates.len(),
        ),
        TableKind::Word64Xor => (
            &tables.xor.program,
            tables.xor.table.one,
            tables.xor.table.gates.len(),
        ),
        TableKind::PairPack64 => (
            &tables.pair_pack.program,
            tables.pair_pack.table.one,
            tables.pair_pack.table.gates.len(),
        ),
        TableKind::Word64Check => (
            &tables.word_check.program,
            tables.word_check.table.one,
            tables.word_check.table.gates.len(),
        ),
        TableKind::GolombStep => (
            &tables.golomb_step.program,
            tables.golomb_step.table.one,
            tables.golomb_step.table.gates.len(),
        ),
        TableKind::Select256 => (
            &tables.select256.program,
            tables.select256.table.one,
            tables.select256.table.gates.len(),
        ),
        TableKind::SparseToDense64 => (
            &tables.sparse_to_dense64.program,
            tables.sparse_to_dense64.table.one,
            tables.sparse_to_dense64.table.gates.len(),
        ),
        TableKind::F128TowerMul => (
            &tables.f128_tower_mul.program,
            tables.f128_tower_mul.table.one,
            tables.f128_tower_mul.table.gates.len(),
        ),
        TableKind::F128LiftEval => (
            &tables.f128_lift_eval.program,
            tables.f128_lift_eval.table.one,
            tables.f128_lift_eval.table.gates.len(),
        ),
        TableKind::LiftCoeffCheck32 => (
            &tables.lift_coeff_check32.program,
            tables.lift_coeff_check32.table.one,
            tables.lift_coeff_check32.table.gates.len(),
        ),
        TableKind::FastBoolTernary64 => (
            &tables.fast_bool_ternary64.program,
            tables.fast_bool_ternary64.table.one,
            tables.fast_bool_ternary64.table.gates.len(),
        ),
        TableKind::FactLookup256 => (
            &tables.fact_lookup256.program,
            tables.fact_lookup256.table.one,
            tables.fact_lookup256.table.gates.len(),
        ),
        TableKind::Fp64SmallCrtChunk => (
            &tables.small_crt_chunk.program,
            tables.small_crt_chunk.table.one,
            tables.small_crt_chunk.table.gates.len(),
        ),
        TableKind::Fp64Ext2SlotDot => (
            &tables.ext2_slot_dot.program,
            tables.ext2_slot_dot.table.one,
            tables.ext2_slot_dot.table.gates.len(),
        ),
        TableKind::Fp64CrtReduce => (
            &tables.crt_reduce.program,
            tables.crt_reduce.table.one,
            tables.crt_reduce.table.gates.len(),
        ),
        TableKind::Blake3 => unreachable!("Blake3 uses hash::generate_z_dense_into_indexed"),
    }
}

pub(crate) fn stage_rows_for_kind(
    tables: &PqTables,
    trace: &PqTrace,
    kind: TableKind,
    start_row: usize,
    live: usize,
    regs: &mut [Plane],
) {
    let (prog, _, _) = program_for_kind(tables, kind);
    match kind {
        TableKind::TernaryFsDerive => {
            for r_off in 0..live {
                let row = &trace.ternary_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bytes(prog, 0, &row.xof_bytes, lane, bp, regs);
                let mut xof100 = [0u8; 100];
                xof100.copy_from_slice(&row.xof_bytes[..100]);
                let trits = TernaryFsDeriveTable::derive_native(&xof100);
                let packed = TernaryFsDeriveTable::pack_trits_62(&trits);
                stage_bits(prog, 7 * 128, 62, packed[0], lane, bp, regs);
                stage_bits(prog, 7 * 128 + 64, 62, packed[1], lane, bp, regs);
                stage_bits(prog, 8 * 128, 4, packed[2], lane, bp, regs);
            }
        }
        TableKind::SlotPack62 => {
            for r_off in 0..live {
                let row = &trace.slot_pack_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bytes(prog, 0, &row.fs_preimage, lane, bp, regs);
                stage_bits(prog, 28 * 128, 10, row.header, lane, bp, regs);
                let c_packed = TernaryFsDeriveTable::pack_trits_62(&row.c_trits);
                stage_bits(prog, 29 * 128, 62, c_packed[0], lane, bp, regs);
                stage_bits(prog, 29 * 128 + 64, 62, c_packed[1], lane, bp, regs);
                stage_bits(prog, 30 * 128, 4, c_packed[2], lane, bp, regs);
                stage_bytes(prog, 31 * 128, &row.z_digest, lane, bp, regs);
            }
        }
        TableKind::Fp64SlotDot => {
            for r_off in 0..live {
                let row = &trace.slot_dot_rows[start_row + r_off];
                let pre = &trace.slot_dot_chunks[row.chunk as usize];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q_lo, q_hi, acc_out) =
                    Fp64SlotDotTable::advice(&row.w, &pre.w1, &pre.w2, &row.acc_in);
                for k in 0..Fp64SlotDotTable::M_WORDS {
                    let wi = k / 2;
                    let off = (k % 2) * 64;
                    stage_bits(prog, wi * 128 + off, 64, row.w[k], lane, bp, regs);
                    for r in 0..4 {
                        let w_idx = Fp64SlotDotTable::WGT_CRT_START + r * Fp64SlotDotTable::M_WORDS + k;
                        stage_bits_u128(
                            prog,
                            w_idx * 128,
                            Fp64SlotDotTable::CRT_TOTAL_BITS,
                            pre.wgt_crt[r / 2][k][r % 2],
                            lane,
                            bp,
                            regs,
                        );
                    }
                    stage_bits_u128(
                        prog,
                        (Fp64SlotDotTable::WGT_MOD29_START + k) * 128,
                        Fp64SlotDotTable::CRT_POW2_PACK_BITS,
                        pre.wgt_mod29[k],
                        lane,
                        bp,
                        regs,
                    );
                }
                for idx in 0..2 {
                    let bi = (Fp64SlotDotTable::ACC_IN_START + idx) * 128;
                    let bo = (Fp64SlotDotTable::ACC_OUT_START + idx) * 128;
                    stage_bits(prog, bi, 64, row.acc_in[idx][0], lane, bp, regs);
                    stage_bits(prog, bi + 64, 64, row.acc_in[idx][1], lane, bp, regs);
                    stage_bits(prog, bo, 64, acc_out[idx][0], lane, bp, regs);
                    stage_bits(prog, bo + 64, 64, acc_out[idx][1], lane, bp, regs);
                }
                for r in 0..4 {
                    stage_bits_u128(
                        prog,
                        (Fp64SlotDotTable::BIAS_CRT_START + r) * 128,
                        Fp64SlotDotTable::CRT_TOTAL_BITS,
                        pre.bias_crt[r],
                        lane,
                        bp,
                        regs,
                    );
                }
                stage_bits_u128(
                    prog,
                    Fp64SlotDotTable::BIAS_MOD29_WORD * 128,
                    Fp64SlotDotTable::CRT_POW2_PACK_BITS,
                    pre.bias_mod29,
                    lane,
                    bp,
                    regs,
                );
                for r in 0..4 {
                    let qbase = Fp64SlotDotTable::QUOTIENT_BIT + r * Fp64SlotDotTable::Q_BITS_PER_COORD;
                    stage_bits(prog, qbase, 64, q_lo[r], lane, bp, regs);
                    stage_bits(
                        prog,
                        qbase + 64,
                        Fp64SlotDotTable::Q_BITS_PER_COORD - 64,
                        q_hi[r],
                        lane,
                        bp,
                        regs,
                    );
                }
            }
        }
        TableKind::Fp64TailDot => {
            for r_off in 0..live {
                let row = &trace.tail_dot_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q, acc_out) =
                    Fp64TailDotTable::advice(row.w, &row.w1, &row.w2, &row.acc_in);
                let packed = Fp64TailDotTable::pack_tail_words(row.w);
                stage_bits_u128(prog, 0, 66, packed, lane, bp, regs);
                for t in 0..5 {
                    let b1 = (Fp64TailDotTable::W1_START + t) * 128;
                    let b2 = (Fp64TailDotTable::W2_START + t) * 128;
                    stage_bits(prog, b1, 64, row.w1[t][0], lane, bp, regs);
                    stage_bits(prog, b1 + 64, 64, row.w1[t][1], lane, bp, regs);
                    stage_bits(prog, b2, 64, row.w2[t][0], lane, bp, regs);
                    stage_bits(prog, b2 + 64, 64, row.w2[t][1], lane, bp, regs);
                }
                for coord in 0..2 {
                    let bi = (Fp64TailDotTable::ACC_IN_START + coord) * 128;
                    let bo = (Fp64TailDotTable::ACC_OUT_START + coord) * 128;
                    stage_bits(prog, bi, 64, row.acc_in[coord][0], lane, bp, regs);
                    stage_bits(prog, bi + 64, 64, row.acc_in[coord][1], lane, bp, regs);
                    stage_bits(prog, bo, 64, acc_out[coord][0], lane, bp, regs);
                    stage_bits(prog, bo + 64, 64, acc_out[coord][1], lane, bp, regs);
                }
                for r in 0..4 {
                    stage_bits(
                        prog,
                        Fp64TailDotTable::QUOTIENT_BIT + r * Fp64TailDotTable::Q_BITS_PER_COORD,
                        Fp64TailDotTable::Q_BITS_PER_COORD,
                        q[r],
                        lane,
                        bp,
                        regs,
                    );
                }
            }
        }
        TableKind::Fp64Ext2Fold => {
            for r_off in 0..live {
                let row = &trace.ext2_fold_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (d, qd, q0, q1, c) = Fp64Ext2FoldTable::advice(row.a, row.b, row.r);
                stage_bits(prog, 0, 64, row.a[0], lane, bp, regs);
                stage_bits(prog, 64, 64, row.a[1], lane, bp, regs);
                stage_bits(prog, 128, 64, row.b[0], lane, bp, regs);
                stage_bits(prog, 192, 64, row.b[1], lane, bp, regs);
                stage_bits(prog, 256, 64, row.r[0], lane, bp, regs);
                stage_bits(prog, 320, 64, row.r[1], lane, bp, regs);
                stage_bits(prog, 384, 64, c[0], lane, bp, regs);
                stage_bits(prog, 448, 64, c[1], lane, bp, regs);
                stage_bits(prog, Fp64Ext2FoldTable::D0_BIT, 64, d[0], lane, bp, regs);
                stage_bits(prog, Fp64Ext2FoldTable::D1_BIT, 64, d[1], lane, bp, regs);
                stage_bits(prog, Fp64Ext2FoldTable::QD0_BIT, 1, u64::from(qd[0]), lane, bp, regs);
                stage_bits(prog, Fp64Ext2FoldTable::QD1_BIT, 1, u64::from(qd[1]), lane, bp, regs);
                stage_bits_u128(prog, Fp64Ext2FoldTable::Q0_BIT, 66, q0, lane, bp, regs);
                stage_bits_u128(prog, Fp64Ext2FoldTable::Q1_BIT, 65, q1, lane, bp, regs);
            }
        }
        TableKind::Fp64Ext2Mul => {
            for r_off in 0..live {
                let row = &trace.ext2_mul_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q0, q1, c0, c1) =
                    Fp64Ext2MulTable::advice(row.a0, row.a1, row.b0, row.b1);
                stage_bits(prog, 0, 64, row.a0, lane, bp, regs);
                stage_bits(prog, 128, 64, row.a1, lane, bp, regs);
                stage_bits(prog, 256, 64, row.b0, lane, bp, regs);
                stage_bits(prog, 384, 64, row.b1, lane, bp, regs);
                stage_bits(prog, 512, 64, c0, lane, bp, regs);
                stage_bits(prog, 640, 64, c1, lane, bp, regs);
                stage_bits_u128(prog, Fp64Ext2MulTable::Q0_BIT, 66, q0, lane, bp, regs);
                stage_bits_u128(prog, Fp64Ext2MulTable::Q1_BIT, 65, q1, lane, bp, regs);
            }
        }
        TableKind::WeightCrt => {
            for r_off in 0..live {
                let row = &trace.weight_crt_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bits(prog, 0, 64, row.x, lane, bp, regs);
            }
        }
        TableKind::Pack4x29 => {
            for r_off in 0..live {
                let row = &trace.pack_4x29_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                for r in 0..4 {
                    stage_bits(prog, r * 128, 64, row.v[r], lane, bp, regs);
                }
            }
        }
        TableKind::Fp64PseudoMersenneMul => {
            for r_off in 0..live {
                let row = &trace.mul_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q, c) = Fp64PseudoMersenneMulTable::advice(row.a, row.b);
                stage_bits(prog, 0, 64, row.a, lane, bp, regs);
                stage_bits(prog, 128, 64, row.b, lane, bp, regs);
                stage_bits(prog, 256, 64, c, lane, bp, regs);
                stage_bits(
                    prog,
                    Fp64PseudoMersenneMulTable::QUOTIENT_BIT,
                    64,
                    q,
                    lane,
                    bp,
                    regs,
                );
            }
        }
        TableKind::Fp64Mul2 => {
            for r_off in 0..live {
                let row = &trace.mul2_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q0, c0) = Fp64PseudoMersenneMulTable::advice(row.a0, row.b0);
                let (q1, c1) = Fp64PseudoMersenneMulTable::advice(row.a1, row.b1);
                stage_bits(prog, 0, 64, row.a0, lane, bp, regs);
                stage_bits(prog, 128, 64, row.b0, lane, bp, regs);
                stage_bits(prog, 256, 64, row.a1, lane, bp, regs);
                stage_bits(prog, 384, 64, row.b1, lane, bp, regs);
                stage_bits(prog, 512, 64, c0, lane, bp, regs);
                stage_bits(prog, 640, 64, c1, lane, bp, regs);
                stage_bits(prog, Fp64Mul2Table::QUOTIENT0_BIT, 64, q0, lane, bp, regs);
                stage_bits(prog, Fp64Mul2Table::QUOTIENT1_BIT, 64, q1, lane, bp, regs);
            }
        }
        TableKind::Fp64ModAddSub => {
            for r_off in 0..live {
                let row = &trace.add_sub_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q, c) = Fp64ModAddSubTable::advice(row.a, row.b, row.is_sub);
                stage_bits(prog, 0, 64, row.a, lane, bp, regs);
                stage_bits(prog, 128, 64, row.b, lane, bp, regs);
                stage_bits(prog, 256, 1, u64::from(row.is_sub), lane, bp, regs);
                stage_bits(prog, 384, 64, c, lane, bp, regs);
                stage_bits(
                    prog,
                    Fp64ModAddSubTable::QUOTIENT_BIT,
                    1,
                    q,
                    lane,
                    bp,
                    regs,
                );
            }
        }
        TableKind::Fp64ModAddSub2 => {
            for r_off in 0..live {
                let row = &trace.add_sub2_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (q0, c0) = Fp64ModAddSubTable::advice(row.a0, row.b0, row.is_sub0);
                let (q1, c1) = Fp64ModAddSubTable::advice(row.a1, row.b1, row.is_sub1);
                let flags = u64::from(row.is_sub0) | (u64::from(row.is_sub1) << 1);
                stage_bits(prog, 0, 64, row.a0, lane, bp, regs);
                stage_bits(prog, 128, 64, row.b0, lane, bp, regs);
                stage_bits(prog, 256, 64, row.a1, lane, bp, regs);
                stage_bits(prog, 384, 64, row.b1, lane, bp, regs);
                stage_bits(prog, 512, 2, flags, lane, bp, regs);
                stage_bits(prog, 640, 64, c0, lane, bp, regs);
                stage_bits(prog, 768, 64, c1, lane, bp, regs);
                stage_bits(prog, Fp64ModAddSub2Table::QUOTIENT0_BIT, 1, q0, lane, bp, regs);
                stage_bits(prog, Fp64ModAddSub2Table::QUOTIENT1_BIT, 1, q1, lane, bp, regs);
            }
        }
        TableKind::KeccakF1600 => {
            for r_off in 0..live {
                let row = &trace.keccak_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                for st_lane in 0..25 {
                    let w = st_lane / 2;
                    let off = (st_lane % 2) * 64;
                    stage_bits(prog, w * 128 + off, 64, row.state_in[st_lane], lane, bp, regs);
                }
            }
        }
        TableKind::Word64Xor => {
            for r_off in 0..live {
                let row = &trace.xor_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bits(prog, 0, 64, row.x.lo, lane, bp, regs);
                stage_bits(prog, 64, 64, row.x.hi, lane, bp, regs);
                stage_bits(prog, 128, 64, row.y.lo, lane, bp, regs);
                stage_bits(prog, 192, 64, row.y.hi, lane, bp, regs);
            }
        }
        TableKind::PairPack64 => {
            for r_off in 0..live {
                let row = &trace.pair_pack_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bits(prog, 0, 64, row.a, lane, bp, regs);
                stage_bits(prog, 128, 64, row.b, lane, bp, regs);
            }
        }
        TableKind::Word64Check => {
            for r_off in 0..live {
                let row = &trace.word_check_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (canon, is_canon) = crate::tables::Word64CheckTable::advice(row.val);
                stage_bits(prog, 0, 64, row.val, lane, bp, regs);
                stage_bits(prog, 64, 64, row.mask, lane, bp, regs);
                stage_bits(prog, 128, 64, row.flags, lane, bp, regs);
                stage_bits(prog, 256, 64, canon, lane, bp, regs);
                stage_bits(prog, 320, 64, is_canon, lane, bp, regs);
            }
        }
        TableKind::GolombStep => {
            for r_off in 0..live {
                let row = &trace.golomb_step_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let st_in = crate::tables::GolombStepTable::pack_state_in(
                    row.bit_pos,
                    row.q_acc,
                    row.is_active,
                );
                let (z_fp64, acc_l2_out, st_out) = crate::tables::GolombStepTable::advice(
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
                let (next_st_in, chain_flags) = crate::tables::GolombStepTable::pack_chain_out(
                    bit_pos_out,
                    q_acc_out,
                    row.is_active,
                    word_adv,
                    is_cont_out,
                );
                stage_bits(prog, 0, 64, row.w0, lane, bp, regs);
                stage_bits(prog, 64, 64, row.w1, lane, bp, regs);
                stage_bits(prog, 128, 64, st_in, lane, bp, regs);
                stage_bits(prog, 192, 64, row.acc_l2_in, lane, bp, regs);
                stage_bits(prog, 256, 64, z_fp64, lane, bp, regs);
                stage_bits(prog, 320, 64, acc_l2_out, lane, bp, regs);
                stage_bits(prog, 384, 64, st_out, lane, bp, regs);
                stage_bits(prog, 512, 64, next_st_in, lane, bp, regs);
                stage_bits(prog, 576, 64, chain_flags, lane, bp, regs);
            }
        }
        TableKind::Select256 => {
            for r_off in 0..live {
                let row = &trace.select256_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let o0 = if row.cond { row.a0 } else { row.b0 };
                let o1 = if row.cond { row.a1 } else { row.b1 };
                stage_bits(prog, 0, 1, u64::from(row.cond), lane, bp, regs);
                stage_bits(prog, 128, 64, row.a0.lo, lane, bp, regs);
                stage_bits(prog, 192, 64, row.a0.hi, lane, bp, regs);
                stage_bits(prog, 256, 64, row.a1.lo, lane, bp, regs);
                stage_bits(prog, 320, 64, row.a1.hi, lane, bp, regs);
                stage_bits(prog, 384, 64, row.b0.lo, lane, bp, regs);
                stage_bits(prog, 448, 64, row.b0.hi, lane, bp, regs);
                stage_bits(prog, 512, 64, row.b1.lo, lane, bp, regs);
                stage_bits(prog, 576, 64, row.b1.hi, lane, bp, regs);
                stage_bits(prog, 640, 64, o0.lo, lane, bp, regs);
                stage_bits(prog, 704, 64, o0.hi, lane, bp, regs);
                stage_bits(prog, 768, 64, o1.lo, lane, bp, regs);
                stage_bits(prog, 832, 64, o1.hi, lane, bp, regs);
            }
        }
        TableKind::SparseToDense64 => {
            for r_off in 0..live {
                let row = &trace.sparse_to_dense64_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (dense, sel) = crate::tables::SparseToDense64Table::advice_with_sel(
                    row.pos_u64,
                    row.signs,
                    row.active_mask,
                    row.pm2_mask,
                    row.block_idx,
                );
                for chunk in 0..8usize {
                    let base = (chunk / 2) * 128 + (chunk % 2) * 64;
                    stage_bits(prog, base, 48, row.pos_u64[chunk], lane, bp, regs);
                }
                stage_bits(prog, 4 * 128, 48, row.signs, lane, bp, regs);
                stage_bits(prog, 4 * 128 + 64, 48, row.active_mask, lane, bp, regs);
                stage_bits(prog, 5 * 128, 48, row.pm2_mask, lane, bp, regs);
                stage_bits(prog, 5 * 128 + 64, 2, u64::from(row.block_idx), lane, bp, regs);
                for j in 0..64usize {
                    let base = (crate::tables::SparseToDense64Table::OUT_WORD_START + j) * 128;
                    stage_bits(prog, base, 64, dense[j], lane, bp, regs);
                }
                for w in 0..4usize {
                    let base = (crate::tables::SparseToDense64Table::SEL_WORD_START + w) * 128;
                    stage_bits(prog, base, 64, sel[w].lo, lane, bp, regs);
                    stage_bits(prog, base + 64, 64, sel[w].hi, lane, bp, regs);
                }
            }
        }
        TableKind::F128TowerMul => {
            for r_off in 0..live {
                let row = &trace.f128_tower_mul_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bits(prog, 0, 64, row.a.lo, lane, bp, regs);
                stage_bits(prog, 64, 64, row.a.hi, lane, bp, regs);
                stage_bits(prog, 128, 64, row.b.lo, lane, bp, regs);
                stage_bits(prog, 192, 64, row.b.hi, lane, bp, regs);
                stage_bits(prog, 256, 64, row.c.lo, lane, bp, regs);
                stage_bits(prog, 320, 64, row.c.hi, lane, bp, regs);
            }
        }
        TableKind::F128LiftEval => {
            use crate::tables::F128LiftEvalTable;
            for r_off in 0..live {
                let row = &trace.f128_lift_eval_rows[start_row + r_off];
                let xi_pows = &trace.f128_lift_eval_precomps[row.precomp as usize].xi_pows;
                let (q, out) = F128LiftEvalTable::advice(row.e, xi_pows);
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bits(prog, 0, 64, row.e.lo, lane, bp, regs);
                stage_bits(prog, 64, 64, row.e.hi, lane, bp, regs);
                for idx in 0..128 {
                    let base = (F128LiftEvalTable::XI_POW_START + idx) * 128;
                    stage_bits(prog, base, 64, xi_pows[idx][0], lane, bp, regs);
                    stage_bits(prog, base + 64, 64, xi_pows[idx][1], lane, bp, regs);
                }
                let out_base = F128LiftEvalTable::OUT_WORD * 128;
                stage_bits(prog, out_base, 64, out[0], lane, bp, regs);
                stage_bits(prog, out_base + 64, 64, out[1], lane, bp, regs);
                for coord in 0..2 {
                    let q_base =
                        F128LiftEvalTable::QUOTIENT_BIT + coord * F128LiftEvalTable::Q_BITS_PER_COORD;
                    stage_bits(
                        prog,
                        q_base,
                        F128LiftEvalTable::Q_BITS_PER_COORD,
                        u64::from(q[coord]),
                        lane,
                        bp,
                        regs,
                    );
                }
            }
        }
        TableKind::LiftCoeffCheck32 => {
            use crate::tables::LiftCoeffCheck32Table;
            for r_off in 0..live {
                let row = &trace.lift_coeff_check32_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                for j in 0..LiftCoeffCheck32Table::NUM_COEFFS {
                    stage_bits(prog, j * 128, 64, row.coeffs[j], lane, bp, regs);
                }
            }
        }
        TableKind::FastBoolTernary64 => {
            use crate::tables::FastBoolTernary64Table;
            for r_off in 0..live {
                let row = &trace.fast_bool_ternary64_rows[start_row + r_off];
                let weights = &trace.fast_bool_ternary64_weights[row.weights_idx as usize];
                let (q_u, acc_out) =
                    FastBoolTernary64Table::advice(&row.sel, weights, &row.acc_in);
                let lane = r_off / 64;
                let bp = r_off % 64;
                for i in 0..4 {
                    let base = (FastBoolTernary64Table::SEL_START + i) * 128;
                    stage_bits(prog, base, 64, row.sel[i].lo, lane, bp, regs);
                    stage_bits(prog, base + 64, 64, row.sel[i].hi, lane, bp, regs);
                }
                for j in 0..64 {
                    let base = (FastBoolTernary64Table::WEIGHTS_START + j / 2) * 128 + (j % 2) * 64;
                    stage_bits(prog, base, 64, weights[j], lane, bp, regs);
                }
                for c in 0..4 {
                    let in_base = (FastBoolTernary64Table::ACC_IN_START + c / 2) * 128 + (c % 2) * 64;
                    let out_base = (FastBoolTernary64Table::ACC_OUT_START + c / 2) * 128 + (c % 2) * 64;
                    let q_base = FastBoolTernary64Table::QUOTIENT_BIT + c * FastBoolTernary64Table::Q_BITS_PER_CHAN;
                    stage_bits(prog, in_base, 64, row.acc_in[c], lane, bp, regs);
                    stage_bits(prog, out_base, 64, acc_out[c], lane, bp, regs);
                    stage_bits(prog, q_base, FastBoolTernary64Table::Q_BITS_PER_CHAN, u64::from(q_u[c]), lane, bp, regs);
                }
            }
        }
        TableKind::FactLookup256 => {
            for r_off in 0..live {
                let x = trace.fact_lookup256_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                stage_bits(prog, 0, 8, u64::from(x), lane, bp, regs);
            }
        }
        TableKind::Fp64SmallCrtChunk => {
            use crate::tables::{
                Fp64SmallCrtChunkTable, SMALL_CRT_M, SMALL_CRT_NUM_ODD, SMALL_CRT_ODD_BITS,
                SMALL_CRT_POW2_BITS, SMALL_CRT_TOTAL_ODD_BITS,
            };
            for r_off in 0..live {
                let row = &trace.small_crt_chunk_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (x_crt_odd, _x_mod16, bx_odd, bx_pow2, qx, qbx) =
                    Fp64SmallCrtChunkTable::advice(&row.x);
                for j in 0..SMALL_CRT_M {
                    stage_bits(prog, (Fp64SmallCrtChunkTable::X_START + j) * 128, 64, row.x[j], lane, bp, regs);
                    stage_bits_u128(
                        prog,
                        (Fp64SmallCrtChunkTable::X_CRT_ODD_START + j) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        x_crt_odd[j],
                        lane,
                        bp,
                        regs,
                    );
                    for i in 0..SMALL_CRT_NUM_ODD {
                        let q_base = Fp64SmallCrtChunkTable::QX_BIT_START
                            + (j * SMALL_CRT_NUM_ODD + i) * Fp64SmallCrtChunkTable::QX_BITS;
                        stage_bits(
                            prog,
                            q_base,
                            Fp64SmallCrtChunkTable::QX_BITS,
                            u64::from(qx[j][i]),
                            lane,
                            bp,
                            regs,
                        );
                    }
                }
                stage_bits_u128(
                    prog,
                    Fp64SmallCrtChunkTable::BX_ODD_WORD * 128,
                    SMALL_CRT_TOTAL_ODD_BITS,
                    bx_odd,
                    lane,
                    bp,
                    regs,
                );
                stage_bits(
                    prog,
                    Fp64SmallCrtChunkTable::BX_POW2_WORD * 128,
                    SMALL_CRT_POW2_BITS,
                    u64::from(bx_pow2),
                    lane,
                    bp,
                    regs,
                );
                for i in 0..SMALL_CRT_NUM_ODD {
                    stage_bits(
                        prog,
                        Fp64SmallCrtChunkTable::qbx_bit_offset(i),
                        SMALL_CRT_ODD_BITS[i] + 4,
                        u64::from(qbx[i]),
                        lane,
                        bp,
                        regs,
                    );
                }
            }
        }
        TableKind::Fp64Ext2SlotDot => {
            use crate::tables::{
                Fp64Ext2SlotDotTable, SMALL_CRT_M, SMALL_CRT_NUM_ODD, SMALL_CRT_ODD_BITS,
                SMALL_CRT_TOTAL_ODD_BITS,
            };
            for r_off in 0..live {
                let row = &trace.ext2_slot_dot_rows[start_row + r_off];
                let mat = &trace.ext2_slot_dot_mats[row.mat_idx as usize];
                let w_pre = &mat.chunks[row.chunk_idx as usize];
                let x_pre = &trace.ext2_slot_dot_x_chunks[row.x_chunk_idx as usize];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (acc_out_odd, acc_out_pow2, q_dot) = Fp64Ext2SlotDotTable::advice(
                    &x_pre.x_crt_odd,
                    &x_pre.x_mod16,
                    &x_pre.bx_odd,
                    &x_pre.bx_pow2,
                    &w_pre.w_crt_odd,
                    &w_pre.w_mod16,
                    &w_pre.bw_odd,
                    w_pre.bw_pow2,
                    &row.acc_in_odd,
                    row.acc_in_pow2,
                );
                for j in 0..SMALL_CRT_M {
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::X0_CRT_ODD_START + j) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        x_pre.x_crt_odd[0][j],
                        lane,
                        bp,
                        regs,
                    );
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::X1_CRT_ODD_START + j) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        x_pre.x_crt_odd[1][j],
                        lane,
                        bp,
                        regs,
                    );
                }
                for g in 0..4 {
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::X0_MOD16_START + g) * 128,
                        128,
                        x_pre.x_mod16[0][g],
                        lane,
                        bp,
                        regs,
                    );
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::X1_MOD16_START + g) * 128,
                        128,
                        x_pre.x_mod16[1][g],
                        lane,
                        bp,
                        regs,
                    );
                }
                for c in 0..2 {
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::BX_ODD_START + c) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        x_pre.bx_odd[c],
                        lane,
                        bp,
                        regs,
                    );
                    stage_bits(
                        prog,
                        (Fp64Ext2SlotDotTable::BX_POW2_START + c) * 128,
                        16,
                        u64::from(x_pre.bx_pow2[c]),
                        lane,
                        bp,
                        regs,
                    );
                }
                for r in 0..4 {
                    for j in 0..SMALL_CRT_M {
                        stage_bits_u128(
                            prog,
                            (Fp64Ext2SlotDotTable::W_CRT_ODD_START + r * SMALL_CRT_M + j) * 128,
                            SMALL_CRT_TOTAL_ODD_BITS,
                            w_pre.w_crt_odd[r][j],
                            lane,
                            bp,
                            regs,
                        );
                    }
                    for g in 0..4 {
                        stage_bits_u128(
                            prog,
                            (Fp64Ext2SlotDotTable::W_MOD16_START + r * 4 + g) * 128,
                            128,
                            w_pre.w_mod16[r][g],
                            lane,
                            bp,
                            regs,
                        );
                    }
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::BW_ODD_START + r) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        w_pre.bw_odd[r],
                        lane,
                        bp,
                        regs,
                    );
                }
                stage_bits(
                    prog,
                    Fp64Ext2SlotDotTable::BW_POW2_WORD * 128,
                    64,
                    w_pre.bw_pow2,
                    lane,
                    bp,
                    regs,
                );
                for l in 0..8 {
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::ACC_IN_ODD_START + l) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        row.acc_in_odd[l],
                        lane,
                        bp,
                        regs,
                    );
                    stage_bits_u128(
                        prog,
                        (Fp64Ext2SlotDotTable::ACC_OUT_ODD_START + l) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        acc_out_odd[l],
                        lane,
                        bp,
                        regs,
                    );
                    for i in 0..SMALL_CRT_NUM_ODD {
                        stage_bits(
                            prog,
                            Fp64Ext2SlotDotTable::q_bit_offset(l, i),
                            SMALL_CRT_ODD_BITS[i] + 6,
                            u64::from(q_dot[l][i]),
                            lane,
                            bp,
                            regs,
                        );
                    }
                }
                stage_bits_u128(
                    prog,
                    Fp64Ext2SlotDotTable::ACC_IN_POW2_WORD * 128,
                    128,
                    row.acc_in_pow2,
                    lane,
                    bp,
                    regs,
                );
                stage_bits_u128(
                    prog,
                    Fp64Ext2SlotDotTable::ACC_OUT_POW2_WORD * 128,
                    128,
                    acc_out_pow2,
                    lane,
                    bp,
                    regs,
                );
            }
        }
        TableKind::Fp64CrtReduce => {
            use crate::tables::{
                Fp64CrtReduceTable, SMALL_CRT_NUM_ODD, SMALL_CRT_Q_BITS, SMALL_CRT_TOTAL_ODD_BITS,
            };
            for r_off in 0..live {
                let row = &trace.crt_reduce_rows[start_row + r_off];
                let lane = r_off / 64;
                let bp = r_off % 64;
                let (acc_next, q_arr, q_red) = Fp64CrtReduceTable::advice(
                    &row.acc_prev,
                    &row.dot_u192,
                    &row.dot_crt_odd,
                );
                for l in 0..8 {
                    let prev_base = (Fp64CrtReduceTable::ACC_PREV_START + l / 2) * 128 + (l % 2) * 64;
                    let next_base = (Fp64CrtReduceTable::ACC_NEXT_START + l / 2) * 128 + (l % 2) * 64;
                    stage_bits(prog, prev_base, 64, row.acc_prev[l], lane, bp, regs);
                    stage_bits(prog, next_base, 64, acc_next[l], lane, bp, regs);
                    stage_bits_u128(
                        prog,
                        (Fp64CrtReduceTable::DOT_CRT_ODD_START + l) * 128,
                        SMALL_CRT_TOTAL_ODD_BITS,
                        row.dot_crt_odd[l],
                        lane,
                        bp,
                        regs,
                    );
                    stage_bits_u128(
                        prog,
                        Fp64CrtReduceTable::q_bit_offset(l),
                        SMALL_CRT_Q_BITS,
                        q_arr[l],
                        lane,
                        bp,
                        regs,
                    );
                    for i in 0..SMALL_CRT_NUM_ODD {
                        stage_bits(
                            prog,
                            Fp64CrtReduceTable::q_red_bit_offset(l, i),
                            Fp64CrtReduceTable::Q_RED_BITS,
                            u64::from(q_red[l][i]),
                            lane,
                            bp,
                            regs,
                        );
                    }
                }
                stage_bits_u128(
                    prog,
                    Fp64CrtReduceTable::DOT_CRT_POW2_WORD * 128,
                    128,
                    row.dot_crt_pow2,
                    lane,
                    bp,
                    regs,
                );
            }
        }
        TableKind::Blake3 => unreachable!(),
    }
}

struct PqAbTileStream<'a> {
    tables: &'a PqTables,
    trace: &'a PqTrace,
    order: &'a [TableKind; NUM_TABLE_KINDS],
    dense_slots: &'a [BooleanDenseSlot],
    nu: usize,
}

enum AbTask {
    Hash {
        slot_idx: usize,
        first: usize,
        count: usize,
    },
    Gate {
        slot_idx: usize,
        kind: TableKind,
        first: usize,
        count: usize,
    },
}

impl AbTileStream for PqAbTileStream<'_> {
    fn stream_ab_tiles<S, Init, OnTile, Merge>(
        &self,
        init_state: Init,
        on_tile: OnTile,
        merge: Merge,
    ) -> S
    where
        S: Send,
        Init: Fn() -> S + Sync + Send,
        OnTile: Fn(&mut S, usize, usize, usize, &[u8], &[u8]) + Sync + Send,
        Merge: Fn(S, S) -> S + Sync + Send,
    {
        let threads = rayon::current_num_threads().max(1);
        let mut tasks = Vec::new();
        for (slot_idx, (&kind, slot)) in self.order.iter().zip(self.dense_slots).enumerate() {
            let live_rows = slot.n_t;
            if live_rows == 0 {
                continue;
            }
            if kind == TableKind::Blake3 {
                let chunk = if threads == 1 {
                    live_rows
                } else if live_rows >= threads * ROWS {
                    (live_rows / (threads * 4)).next_multiple_of(64).max(ROWS)
                } else {
                    live_rows
                        .div_ceil(threads)
                        .next_multiple_of(64)
                        .clamp(64, ROWS)
                };
                let mut first = 0;
                while first < live_rows {
                    let c = (live_rows - first).min(chunk);
                    tasks.push(AbTask::Hash {
                        slot_idx,
                        first,
                        count: c,
                    });
                    first += c;
                }
            } else {
                let chunk = if threads == 1 {
                    live_rows
                } else if live_rows >= threads * ROWS {
                    (live_rows / (threads * 4) / ROWS * ROWS).max(ROWS)
                } else {
                    live_rows.div_ceil(threads).next_multiple_of(64).min(ROWS)
                };
                let mut first = 0;
                while first < live_rows {
                    let c = (live_rows - first).min(chunk);
                    tasks.push(AbTask::Gate {
                        slot_idx,
                        kind,
                        first,
                        count: c,
                    });
                    first += c;
                }
            }
        }

        if tasks.is_empty() {
            return init_state();
        }

        tasks
            .into_par_iter()
            .fold(&init_state, |mut state, task| match task {
                AbTask::Hash {
                    slot_idx,
                    first,
                    count,
                } => {
                    let slot = &self.dense_slots[slot_idx];
                    let s_hash = hash::stream_ab_tiles_indexed(
                        count,
                        self.nu,
                        slot.padded_word_start + first,
                        |local_idx| {
                            let r = &self.trace.blake3_rows[first + local_idx];
                            (r.cv, r.m, r.counter, r.block_len, r.flags)
                        },
                        &init_state,
                        &on_tile,
                        &merge,
                    );
                    merge(state, s_hash)
                }
                AbTask::Gate {
                    slot_idx,
                    kind,
                    first,
                    count,
                } => {
                    let slot = &self.dense_slots[slot_idx];
                    let (prog, one_gate, gates_len) = program_for_kind(self.tables, kind);
                    stream_ab_tiles_from_program(
                        prog,
                        one_gate,
                        gates_len,
                        slot.used_cols,
                        first,
                        count,
                        self.nu,
                        slot.padded_word_start,
                        &mut state,
                        &on_tile,
                        |start_row, live, regs| {
                            stage_rows_for_kind(self.tables, self.trace, kind, start_row, live, regs);
                        },
                    );
                    state
                }
            })
            .reduce(&init_state, &merge)
    }
}

pub fn bool_lincheck_circuits<'a>(
    tables: &'a PqTables,
    order: &[TableKind; NUM_TABLE_KINDS],
) -> Vec<&'a dyn LincheckCircuit> {
    order
        .iter()
        .map(|&k| -> &'a dyn LincheckCircuit {
            match k {
                TableKind::Blake3 => &hash::Blake3LincheckCircuit,
                TableKind::TernaryFsDerive => tables.ternary.table.r1cs.csc_lincheck_circuit(),
                TableKind::SlotPack62 => tables.slot_pack.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64SlotDot => tables.slot_dot.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64TailDot => tables.tail_dot.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64Ext2Fold => tables.ext2_fold.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64Ext2Mul => tables.ext2_mul.table.r1cs.csc_lincheck_circuit(),
                TableKind::WeightCrt => tables.weight_crt.table.r1cs.csc_lincheck_circuit(),
                TableKind::Pack4x29 => tables.pack_4x29.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64PseudoMersenneMul => tables.mul.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64Mul2 => tables.mul2.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64ModAddSub => tables.add_sub.table.r1cs.csc_lincheck_circuit(),
                TableKind::Fp64ModAddSub2 => tables.add_sub2.table.r1cs.csc_lincheck_circuit(),
                TableKind::KeccakF1600 => tables.keccak.table.r1cs.csc_lincheck_circuit(),
                TableKind::Word64Xor => tables.xor.table.r1cs.csc_lincheck_circuit(),
                TableKind::PairPack64 => tables.pair_pack.table.r1cs.csc_lincheck_circuit(),
                TableKind::Word64Check => tables.word_check.table.r1cs.csc_lincheck_circuit(),
                TableKind::GolombStep => tables.golomb_step.table.r1cs.csc_lincheck_circuit(),
                TableKind::Select256 => tables.select256.table.r1cs.csc_lincheck_circuit(),
                TableKind::SparseToDense64 => {
                    tables.sparse_to_dense64.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::F128TowerMul => {
                    tables.f128_tower_mul.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::F128LiftEval => {
                    tables.f128_lift_eval.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::LiftCoeffCheck32 => {
                    tables.lift_coeff_check32.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::FastBoolTernary64 => {
                    tables.fast_bool_ternary64.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::FactLookup256 => {
                    tables.fact_lookup256.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::Fp64SmallCrtChunk => {
                    tables.small_crt_chunk.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::Fp64Ext2SlotDot => {
                    tables.ext2_slot_dot.table.r1cs.csc_lincheck_circuit()
                }
                TableKind::Fp64CrtReduce => {
                    tables.crt_reduce.table.r1cs.csc_lincheck_circuit()
                }
            }
        })
        .collect()
}

pub fn prove_cpu(
    tables: &PqTables,
    prepared: &PreparedFlockLnps,
) -> (FlockLnpsProofBundle, FlockLnpsTiming) {
    prove_cpu_parts(
        tables,
        &prepared.order,
        &prepared.registry,
        &prepared.circuit,
        &prepared.counts,
        &prepared.geometry,
        &prepared.trace,
    )
}

/// Per-batch CPU Stage-B prove reusing a precompiled [`FlockLnpsCompiledShape`] and a fast
/// witness-only `PqTrace` built by [`crate::circuit::build_flock_lnps_witness_only`] (zero circuit recompilation).
pub fn prove_cpu_with_shape(
    tables: &PqTables,
    shape: &FlockLnpsCompiledShape,
    trace: &PqTrace,
) -> (FlockLnpsProofBundle, FlockLnpsTiming) {
    assert!(
        trace.pub_bindings.is_some(),
        "Stage-B PqTrace missing required public bindings"
    );
    let raw_counts = trace.raw_counts();
    for (t_idx, &kind) in shape.order.iter().enumerate() {
        assert_eq!(
            raw_counts[kind as usize],
            shape.counts[t_idx],
            "FlockLnpsCompiledShape row count mismatch for {}",
            kind.name()
        );
    }
    prove_cpu_parts(
        tables,
        &shape.order,
        &shape.registry,
        &shape.circuit,
        &shape.counts,
        &shape.geometry,
        trace,
    )
}

fn prove_cpu_parts(
    tables: &PqTables,
    order: &[TableKind; NUM_TABLE_KINDS],
    registry: &Registry,
    circuit: &Circuit,
    counts: &[usize],
    geometry: &GeometryReport,
    trace: &PqTrace,
) -> (FlockLnpsProofBundle, FlockLnpsTiming) {
    let t0 = Instant::now();
    let union = UnionInstance::new(registry, counts.to_vec());
    let params = pcs_params(&union);
    let nu = registry.nu();
    let public = &trace.public_values;
    let bool_circuits = bool_lincheck_circuits(tables, order);

    let (pack_ns, prove_ns, proof, commitment, claims) = if nu >= 8 {
        let dense_words = union.dense_words();
        let q_len = match params.num_lanes {
            Some(num_lanes) => {
                let c0 = params.log_dim();
                dense_words.max(num_lanes * (1usize << c0))
            }
            None => union.committed_words(),
        };
        let mut q = flock_core::scratch::take_f128_persistent(q_len);
        q[dense_words..]
            .par_chunks_mut(1 << 16)
            .for_each(|c| c.fill(F128::ZERO));

        let pack_start = Instant::now();
        {
            let q_slots = union.boolean_dense_slot_slices(&mut q);
            (*order)
                .into_par_iter()
                .zip(q_slots)
                .zip(counts)
                .for_each(|((kind, q_slot), &n_t)| {
                    if n_t == 0 {
                        return;
                    }
                    if kind == TableKind::Blake3 {
                        hash::generate_z_dense_into_indexed(n_t, q_slot, |idx| {
                            let r = &trace.blake3_rows[idx];
                            (r.cv, r.m, r.counter, r.block_len, r.flags)
                        });
                    } else {
                        let (prog, one_gate, gates_len) = program_for_kind(tables, kind);
                        let real_used_words = gates_len.div_ceil(128);
                        fill_z_dense_from_program(prog, gates_len, real_used_words, n_t, q_slot, |start_row, live, regs| {
                            stage_const_one(prog, one_gate, live, regs);
                            stage_rows_for_kind(tables, trace, kind, start_row, live, regs);
                        });
                    }
                });
        }
        let pack_ns = pack_start.elapsed().as_nanos();
        let dense_slots = union.boolean_dense_slots();
        let ab_stream = PqAbTileStream {
            tables,
            trace,
            order,
            dense_slots: &dense_slots,
            nu,
        };
        let prove_start = Instant::now();
        let (proof, commitment, claims) = prove_fast_ligerito_union_circuit_streaming(
            &union,
            circuit,
            public,
            &params,
            q,
            &bool_circuits,
            &ab_stream,
            &mut FsChallenger::new(STAGE_B_DOMAIN),
        );
        let prove_ns = prove_start.elapsed().as_nanos();
        (pack_ns, prove_ns, proof, commitment, claims)
    } else {
        let pack_start = Instant::now();
        let inputs: Vec<UnionSlotProverInput<'_>> = order
            .iter()
            .zip(bool_circuits.iter())
            .enumerate()
            .map(|(slot_idx, (&kind, &circ))| {
                let n_t = counts[slot_idx];
                let k_words = 1usize << (registry.types()[slot_idx].k_log - 7);
                UnionSlotProverInput::in_place(
                    move |dst| {
                        if kind == TableKind::Blake3 {
                            let blocks: Vec<hash::Compression> = trace
                                .blake3_rows
                                .iter()
                                .map(|r| (r.cv, r.m, r.counter, r.block_len, r.flags))
                                .collect();
                            hash::generate_witness_batch_major_partial_into(&blocks, nu, dst)
                        } else {
                            let (prog, one_gate, gates_len) = program_for_kind(tables, kind);
                            fill_zab_slot_from_program(
                                prog,
                                one_gate,
                                gates_len,
                                k_words,
                                nu,
                                n_t,
                                dst.z,
                                dst.a,
                                dst.b,
                                |start_row, live, regs| {
                                    stage_rows_for_kind(tables, trace, kind, start_row, live, regs);
                                },
                            );
                            Vec::new()
                        }
                    },
                    circ,
                )
            })
            .collect();
        let pack_ns = pack_start.elapsed().as_nanos();
        let prove_start = Instant::now();
        let (proof, commitment, claims) = prove_fast_ligerito_union_circuit(
            &union,
            circuit,
            public,
            &params,
            inputs,
            vec![],
            &mut FsChallenger::new(STAGE_B_DOMAIN),
        );
        let prove_ns = prove_start.elapsed().as_nanos();
        (pack_ns, prove_ns, proof, commitment, claims)
    };

    let prepare_ns = t0.elapsed().as_nanos().saturating_sub(pack_ns + prove_ns);
    let bundle = FlockLnpsProofBundle {
        proof,
        commitment,
        claims,
        public_values: public.clone(),
        geometry: geometry.clone(),
        pub_bindings: trace.pub_bindings.clone(),
    };
    let timing = FlockLnpsTiming {
        prepare_ns,
        pack_ns,
        prove_ns,
        verify_ns: 0,
    };
    (bundle, timing)
}

pub fn verify_cpu(
    tables: &PqTables,
    prepared: &PreparedFlockLnps,
    bundle: &FlockLnpsProofBundle,
) -> Result<(UnionClassClaims, u128), FlockVerifyError> {
    let t0 = Instant::now();
    let union = UnionInstance::new(&prepared.registry, prepared.counts.clone());
    let params = pcs_params(&union);
    let circuits = bool_lincheck_circuits(tables, &prepared.order);
    let claims = verify_ligerito_union_circuit(
        &union,
        &prepared.circuit,
        &bundle.public_values,
        &circuits,
        &bundle.commitment,
        &bundle.proof,
        &params,
        &mut FsChallenger::new(STAGE_B_DOMAIN),
    )?;
    Ok((claims, t0.elapsed().as_nanos()))
}

#[derive(Debug)]
pub enum FlockLnpsVerifyError {
    /// The public statement is malformed / internally inconsistent (circuit rebuild failed).
    MalformedStatement(String),
    /// The outer Flock proof does not verify against the verifier-rebuilt circuit.
    Flock(FlockVerifyError),
}

impl core::fmt::Display for FlockLnpsVerifyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FlockLnpsVerifyError {}

#[derive(Clone, Copy, Debug, Default)]
pub struct FlockLnpsVerifyTiming {
    /// Verifier-side circuit + public-value rebuild from the public statement.
    pub rebuild_ns: u128,
    /// `verify_ligerito_union_circuit` proper.
    pub flock_verify_ns: u128,
}

/// Verifier-side compiled Stage-B circuit rebuilt strictly from `st`.
pub fn rebuild_verifier_circuit(
    tables: &PqTables,
    st: &FlockLnpsStatement<'_>,
) -> Result<PreparedFlockLnps, FlockLnpsVerifyError> {
    validate_stage_b_metadata(st).map_err(FlockLnpsVerifyError::MalformedStatement)?;
    let trace = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        try_build_flock_lnps_verifier_trace(st)
    }))
    .map_err(|e| {
        let msg = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic during circuit rebuild".into());
        FlockLnpsVerifyError::MalformedStatement(msg)
    })?
    .map_err(FlockLnpsVerifyError::MalformedStatement)?;
    Ok(PreparedFlockLnps::compile(tables, trace))
}

/// Verifies a Stage-B proof against a precompiled batch-invariant [`FlockLnpsCompiledShape`],
/// enforcing `D_pub`, sponge/fee bindings, and `digests_check` with zero circuit rebuild.
pub fn verify_with_shape(
    tables: &PqTables,
    shape: &FlockLnpsCompiledShape,
    st: &FlockLnpsStatement<'_>,
    bundle: &FlockLnpsProofBundle,
) -> Result<(UnionClassClaims, u128), FlockLnpsVerifyError> {
    let bindings = bundle.pub_bindings.as_ref().ok_or_else(|| {
        FlockLnpsVerifyError::MalformedStatement(
            "FlockLnpsProofBundle missing required public bindings".into(),
        )
    })?;
    let public_values = shape.extract_public_values(st, bindings)?;
    let t0 = Instant::now();
    let union = UnionInstance::new(&shape.registry, shape.counts.clone());
    let params = pcs_params(&union);
    let circuits = bool_lincheck_circuits(tables, &shape.order);
    let claims = verify_ligerito_union_circuit(
        &union,
        &shape.circuit,
        &public_values,
        &circuits,
        &bundle.commitment,
        &bundle.proof,
        &params,
        &mut FsChallenger::new(STAGE_B_DOMAIN),
    )
    .map_err(FlockLnpsVerifyError::Flock)?;
    Ok((claims, t0.elapsed().as_nanos()))
}

/// Full standalone Stage-B verifier: rebuilds circuit shape from `st`, verifies all native public
/// bindings (`D_pub`, sponge/fee, `digests`), and verifies `bundle` against the rebuilt circuit.
pub fn verify_flock_lnps(
    tables: &PqTables,
    st: &FlockLnpsStatement<'_>,
    bundle: &FlockLnpsProofBundle,
) -> Result<(UnionClassClaims, FlockLnpsVerifyTiming), FlockLnpsVerifyError> {
    let t0 = Instant::now();
    let prepared = rebuild_verifier_circuit(tables, st)?;
    let shape = FlockLnpsCompiledShape::from_prepared(prepared);
    let rebuild_ns = t0.elapsed().as_nanos();
    let (claims, flock_verify_ns) = verify_with_shape(tables, &shape, st, bundle)?;
    Ok((
        claims,
        FlockLnpsVerifyTiming {
            rebuild_ns,
            flock_verify_ns,
        },
    ))
}

/// GPU-pack readiness descriptor builder for Blackwell `union_prove_ffi.cu`:
/// maps every `TableKind::ALL` `ProgramTape::Compact` table (`9` GateProgram tables)
/// to `FlockPackProgramDesc` + `FlockGpuPackTableInput::HostWords / Gpu` without any
/// custom `TableClass::Element` kernel needed.
#[cfg(feature = "gpu")]
pub mod gpu_ready {
    use super::*;
    use flock_cuda_ffi::union_ffi::{
        FlockGpuPackMode, FlockGpuPackTableInput, FlockPackGate, FlockPackProgramDesc,
    };

    pub struct PqGpuProgramTable {
        pub kind: TableKind,
        pub gates: Vec<FlockPackGate>,
        pub sources: Vec<u16>,
        pub num_regs: u32,
        pub gates_len: u32,
        pub real_used_words: u32,
        pub dense_word_start: u64,
        pub n_t: u32,
    }

    pub fn build_gpu_program_tables(
        tables: &PqTables,
        order: &[TableKind; NUM_TABLE_KINDS],
        union: &UnionInstance<'_>,
    ) -> Vec<PqGpuProgramTable> {
        let dense_slots = union.boolean_dense_slots();
        order
            .iter()
            .zip(dense_slots.iter())
            .filter_map(|(&kind, slot)| {
                if kind == TableKind::Blake3 || slot.n_t == 0 {
                    return None;
                }
                let (prog, _, gates_len) = program_for_kind(tables, kind);
                let crate::tables::ProgramTape::Compact { gates, sources } = &prog.tape else {
                    panic!("{} must compile to ProgramTape::Compact for GPU pack", kind.name());
                };
                let f_gates: Vec<FlockPackGate> = gates
                    .iter()
                    .map(|g| FlockPackGate {
                        gate_dst: g.gate_dst,
                        expr0_dst: g.expr0_dst,
                        expr1_dst: g.expr1_dst,
                        tag: g.tag,
                        len0: g.len0,
                        len1: g.len1,
                        _pad: 0,
                    })
                    .collect();
                Some(PqGpuProgramTable {
                    kind,
                    gates: f_gates,
                    sources: sources.clone(),
                    num_regs: prog.num_regs as u32,
                    gates_len: gates_len as u32,
                    real_used_words: slot.used_cols as u32,
                    dense_word_start: slot.padded_word_start as u64,
                    n_t: slot.n_t as u32,
                })
            })
            .collect()
    }

    pub fn as_pack_descs(items: &[PqGpuProgramTable]) -> Vec<FlockPackProgramDesc> {
        items
            .iter()
            .map(|it| FlockPackProgramDesc {
                dense_word_start: it.dense_word_start,
                n_t: it.n_t,
                real_used_words: it.real_used_words,
                gates_len: it.gates_len,
                sources_len: it.sources.len() as u32,
                num_regs: it.num_regs,
                input_u32s: 0,
                gates: it.gates.as_ptr(),
                sources: it.sources.as_ptr(),
            })
            .collect()
    }

    pub fn host_words_input(
        dense_word_start: u64,
        z: &[F128],
        a: &[F128],
        b: &[F128],
    ) -> FlockGpuPackTableInput {
        FlockGpuPackTableInput {
            mode: FlockGpuPackMode::HostWords as u32,
            _pad0: 0,
            dense_word_start,
            len: z.len() as u64,
            data: z.as_ptr().cast(),
            a_data: a.as_ptr().cast(),
            b_data: b.as_ptr().cast(),
        }
    }
}

#[cfg(test)]
pub(crate) fn debug_check_wiring_values(tables: &PqTables, prepared: &PreparedFlockLnps) {
    let union = UnionInstance::new(&prepared.registry, prepared.counts.clone());
    let dense_words = union.dense_words();
    let mut q = vec![F128::ZERO; dense_words.max(union.committed_words())];
    let mut slot_vecs: Vec<Vec<F128>> = Vec::with_capacity(prepared.counts.len());
    {
        let q_slots = union.boolean_dense_slot_slices(&mut q);
        for ((&kind, q_slot), &n_t) in prepared
            .order
            .iter()
            .zip(q_slots)
            .zip(&prepared.counts)
        {
            if n_t > 0 {
                if kind == TableKind::Blake3 {
                    hash::generate_z_dense_into_indexed(n_t, q_slot, |idx| {
                        let r = &prepared.trace.blake3_rows[idx];
                        (r.cv, r.m, r.counter, r.block_len, r.flags)
                    });
                } else {
                    let (prog, one_gate, gates_len) = program_for_kind(tables, kind);
                    let real_used_words = gates_len.div_ceil(128);
                    fill_z_dense_from_program(prog, gates_len, real_used_words, n_t, q_slot, |start_row, live, regs| {
                        stage_const_one(prog, one_gate, live, regs);
                        stage_rows_for_kind(tables, &prepared.trace, kind, start_row, live, regs);
                    });
                }
            }
            slot_vecs.push(q_slot.to_vec());
        }
    }
    for (ci, cls) in prepared.trace.wire_classes.iter().enumerate() {
        if cls.len() <= 1 {
            continue;
        }
        let mut vals = Vec::new();
        for c in cls {
            let v = match *c {
                crate::circuit::CellRef::Public { idx } => prepared.trace.public_values[idx as usize],
                crate::circuit::CellRef::Gate { kind, row, io_idx } => {
                    let pos = prepared.order.iter().position(|&k| k == kind).unwrap();
                    let io_col = prepared.registry.types()[pos].io_schema[io_idx as usize].word_col;
                    let n_t = prepared.counts[pos];
                    let w_idx = io_col * n_t + row as usize;
                    slot_vecs[pos][w_idx]
                }
            };
            vals.push((*c, v));
        }
        let first = vals[0].1;
        if vals.iter().any(|(_, v)| *v != first) {
            panic!("Wire class {ci} mismatch: {vals:#?}");
        }
    }
}
