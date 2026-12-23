//! Stage-B Circuit Trace Builder, cross-system coupling + `akita-verifier`
//! typed-table graph, and `geometry.json` telemetry.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

#[derive(Default, Clone, Copy)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_ne_bytes(c.try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

#[derive(Default, Clone, Copy)]
struct BuildFxHasher;

impl BuildHasher for BuildFxHasher {
    type Hasher = FxHasher;
    #[inline(always)]
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

const CONST_CACHE_SHARDS: usize = 64;

#[inline(always)]
fn const_cache_shard(v: F128) -> usize {
    let h = (v.lo ^ v.hi.rotate_left(17)).wrapping_mul(0x517c_c1b7_2722_0a95);
    ((h >> 58) as usize) & (CONST_CACHE_SHARDS - 1)
}

type FastHashMap<K, V> = HashMap<K, V, BuildFxHasher>;

use flock_core::{
    circuit::{Cell, Circuit},
    schedule::{Registry, TableType},
    union::UnionInstance,
};
use flock_field::F128;
use flock_hash::blake3_compress;
use flock_prover::r1cs_hashes::blake3 as hash;
use serde::{Deserialize, Serialize};

use crate::coupling::{
    CHALLENGE_HAMMING_WEIGHT, DOMAIN_CHAL, Fp64Ext2, SLOT_K_ACTIVE, SlotInput, compute_fs_hash,
    fs_preimage,
};
use crate::akita_verifier_circuit::{verify_akita_groups_proof_circuit, verify_akita_proof_circuit};
use crate::sponge_circuit::{CircuitExt2, KeccakSpongeCircuit, pq_to_ext2};
use crate::stage_a_v2_verifier::{verify_stage_a_v2_statement_circuit, verify_stage_a_v3_statement_circuit};
use crate::stage_a_verifier::verify_stage_a_sumchecks_circuit;
use akita_types::AkitaVerifierSetup;
use fluxe_batch_statement::config::FluxeBaseField;
use fluxe_batch_statement::v2_layout::{
    PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3, V2PublicMatrices, V3PublicMatrices,
};
use fluxe_batch_statement::witness::BatchPublicMatrices;
use fluxe_stage_a_prover::v2::{
    StageAProofV2, StageAProofV3, StageAPublicInputsV2, StageAPublicInputsV3,
};
use fluxe_stage_a_prover::{StageAProof, StageAPublicInputs};
use crate::tables::{
    F128LiftEvalTable, F128TowerMulTable, FactLookup256Table, FastBoolTernary64Table,
    Fp64Ext2FoldTable, Fp64Ext2MulTable, Fp64ModAddSub2Table, Fp64ModAddSubTable, Fp64Mul2Table,
    Fp64PseudoMersenneMulTable, Fp64SlotDotTable, Fp64TailDotTable, GolombStepTable,
    KeccakF1600Table, LiftCoeffCheck32Table, Pack4x29Table, PairPack64Table, Select256Table,
    SlotPack62Table, SparseToDense64Table, TernaryFsDeriveTable, WeightCrtTable,
    Word64CheckTable, Word64XorTable, fp64_add, fp64_mul, fp64_sub, keccak_f1600_native,
};

pub const NUM_TABLE_KINDS: usize = 25;

#[repr(usize)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum TableKind {
    Blake3 = 0,
    TernaryFsDerive = 1,
    SlotPack62 = 2,
    Fp64SlotDot = 3,
    Fp64TailDot = 4,
    Fp64Ext2Fold = 5,
    WeightCrt = 6,
    Pack4x29 = 7,
    Fp64PseudoMersenneMul = 8,
    Fp64ModAddSub = 9,
    KeccakF1600 = 10,
    Word64Xor = 11,
    PairPack64 = 12,
    Word64Check = 13,
    GolombStep = 14,
    Fp64Ext2Mul = 15,
    Fp64ModAddSub2 = 16,
    Fp64Mul2 = 17,
    Select256 = 18,
    SparseToDense64 = 19,
    F128TowerMul = 20,
    F128LiftEval = 21,
    LiftCoeffCheck32 = 22,
    FastBoolTernary64 = 23,
    FactLookup256 = 24,
}

impl TableKind {
    pub const ALL: [Self; NUM_TABLE_KINDS] = [
        Self::Blake3,
        Self::TernaryFsDerive,
        Self::SlotPack62,
        Self::Fp64SlotDot,
        Self::Fp64TailDot,
        Self::Fp64Ext2Fold,
        Self::WeightCrt,
        Self::Pack4x29,
        Self::Fp64PseudoMersenneMul,
        Self::Fp64ModAddSub,
        Self::KeccakF1600,
        Self::Word64Xor,
        Self::PairPack64,
        Self::Word64Check,
        Self::GolombStep,
        Self::Fp64Ext2Mul,
        Self::Fp64ModAddSub2,
        Self::Fp64Mul2,
        Self::Select256,
        Self::SparseToDense64,
        Self::F128TowerMul,
        Self::F128LiftEval,
        Self::LiftCoeffCheck32,
        Self::FastBoolTernary64,
        Self::FactLookup256,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Blake3 => "Blake3",
            Self::TernaryFsDerive => "TernaryFsDerive",
            Self::SlotPack62 => "SlotPack62",
            Self::Fp64SlotDot => "Fp64SlotDot",
            Self::Fp64TailDot => "Fp64TailDot",
            Self::Fp64Ext2Fold => "Fp64Ext2Fold",
            Self::WeightCrt => "WeightCrt",
            Self::Pack4x29 => "Pack4x29",
            Self::Fp64PseudoMersenneMul => "Fp64PseudoMersenneMul",
            Self::Fp64ModAddSub => "Fp64ModAddSub",
            Self::KeccakF1600 => "KeccakF1600",
            Self::Word64Xor => "Word64Xor",
            Self::PairPack64 => "PairPack64",
            Self::Word64Check => "Word64Check",
            Self::GolombStep => "GolombStep",
            Self::Fp64Ext2Mul => "Fp64Ext2Mul",
            Self::Fp64ModAddSub2 => "Fp64ModAddSub2",
            Self::Fp64Mul2 => "Fp64Mul2",
            Self::Select256 => "Select256",
            Self::SparseToDense64 => "SparseToDense64",
            Self::F128TowerMul => "F128TowerMul",
            Self::F128LiftEval => "F128LiftEval",
            Self::LiftCoeffCheck32 => "LiftCoeffCheck32",
            Self::FastBoolTernary64 => "FastBoolTernary64",
            Self::FactLookup256 => "FactLookup256",
        }
    }
}

/// Shared instantiated `TableClass::Boolean` table definitions.
pub struct PqTables {
    pub blake3_r1cs: flock_core::r1cs::BlockR1cs,
    pub ternary: TernaryFsDeriveTable,
    pub slot_pack: SlotPack62Table,
    pub slot_dot: Fp64SlotDotTable,
    pub tail_dot: Fp64TailDotTable,
    pub ext2_fold: Fp64Ext2FoldTable,
    pub ext2_mul: Fp64Ext2MulTable,
    pub weight_crt: WeightCrtTable,
    pub pack_4x29: Pack4x29Table,
    pub mul: Fp64PseudoMersenneMulTable,
    pub mul2: Fp64Mul2Table,
    pub add_sub: Fp64ModAddSubTable,
    pub add_sub2: Fp64ModAddSub2Table,
    pub keccak: KeccakF1600Table,
    pub xor: Word64XorTable,
    pub pair_pack: PairPack64Table,
    pub word_check: Word64CheckTable,
    pub golomb_step: GolombStepTable,
    pub select256: Select256Table,
    pub sparse_to_dense64: SparseToDense64Table,
    pub f128_tower_mul: F128TowerMulTable,
    pub f128_lift_eval: F128LiftEvalTable,
    pub lift_coeff_check32: LiftCoeffCheck32Table,
    pub fast_bool_ternary64: FastBoolTernary64Table,
    pub fact_lookup256: FactLookup256Table,
}

impl PqTables {
    pub fn new() -> Self {
        Self {
            blake3_r1cs: hash::build_block_r1cs(3),
            ternary: TernaryFsDeriveTable::new(),
            slot_pack: SlotPack62Table::new(),
            slot_dot: Fp64SlotDotTable::new(),
            tail_dot: Fp64TailDotTable::new(),
            ext2_fold: Fp64Ext2FoldTable::new(),
            ext2_mul: Fp64Ext2MulTable::new(),
            weight_crt: WeightCrtTable::new(),
            pack_4x29: Pack4x29Table::new(),
            mul: Fp64PseudoMersenneMulTable::new(),
            mul2: Fp64Mul2Table::new(),
            add_sub: Fp64ModAddSubTable::new(),
            add_sub2: Fp64ModAddSub2Table::new(),
            keccak: KeccakF1600Table::new(),
            xor: Word64XorTable::new(),
            pair_pack: PairPack64Table::new(),
            word_check: Word64CheckTable::new(),
            golomb_step: GolombStepTable::new(),
            select256: Select256Table::new(),
            sparse_to_dense64: SparseToDense64Table::new(),
            f128_tower_mul: F128TowerMulTable::new(),
            f128_lift_eval: F128LiftEvalTable::new(),
            lift_coeff_check32: LiftCoeffCheck32Table::new(),
            fast_bool_ternary64: FastBoolTernary64Table::new(),
            fact_lookup256: FactLookup256Table::new(),
        }
    }

    pub fn ordered_kinds(&self) -> [TableKind; NUM_TABLE_KINDS] {
        let raw_types = self.raw_table_types();
        let mut order = TableKind::ALL;
        order.sort_by_key(|&k| std::cmp::Reverse(raw_types[k as usize].k_log));
        order
    }

    pub fn raw_table_types(&self) -> Vec<TableType> {
        vec![
            TableType::from_block_r1cs(&self.blake3_r1cs).with_io_schema(hash::io_schema()),
            self.ternary
                .table
                .to_table_type(TernaryFsDeriveTable::io_schema()),
            self.slot_pack
                .table
                .to_table_type(SlotPack62Table::io_schema()),
            self.slot_dot
                .table
                .to_table_type(Fp64SlotDotTable::io_schema()),
            self.tail_dot
                .table
                .to_table_type(Fp64TailDotTable::io_schema()),
            self.ext2_fold
                .table
                .to_table_type(Fp64Ext2FoldTable::io_schema()),
            self.weight_crt
                .table
                .to_table_type(self.weight_crt.io_schema()),
            self.pack_4x29
                .table
                .to_table_type(Pack4x29Table::io_schema()),
            self.mul
                .table
                .to_table_type(Fp64PseudoMersenneMulTable::io_schema()),
            self.add_sub
                .table
                .to_table_type(Fp64ModAddSubTable::io_schema()),
            self.keccak
                .table
                .to_table_type(self.keccak.io_schema()),
            self.xor.table.to_table_type(Word64XorTable::io_schema()),
            self.pair_pack
                .table
                .to_table_type(PairPack64Table::io_schema()),
            self.word_check
                .table
                .to_table_type(Word64CheckTable::io_schema()),
            self.golomb_step
                .table
                .to_table_type(GolombStepTable::io_schema()),
            self.ext2_mul
                .table
                .to_table_type(Fp64Ext2MulTable::io_schema()),
            self.add_sub2
                .table
                .to_table_type(Fp64ModAddSub2Table::io_schema()),
            self.mul2.table.to_table_type(Fp64Mul2Table::io_schema()),
            self.select256
                .table
                .to_table_type(Select256Table::io_schema()),
            self.sparse_to_dense64
                .table
                .to_table_type(SparseToDense64Table::io_schema()),
            self.f128_tower_mul
                .table
                .to_table_type(self.f128_tower_mul.io_schema()),
            self.f128_lift_eval
                .table
                .to_table_type(F128LiftEvalTable::io_schema()),
            self.lift_coeff_check32
                .table
                .to_table_type(LiftCoeffCheck32Table::io_schema()),
            self.fast_bool_ternary64
                .table
                .to_table_type(FastBoolTernary64Table::io_schema()),
            self.fact_lookup256
                .table
                .to_table_type(self.fact_lookup256.io_schema()),
        ]
    }

    pub fn table_types(&self) -> Vec<TableType> {
        let raw = self.raw_table_types();
        self.ordered_kinds()
            .into_iter()
            .map(|k| raw[k as usize].clone())
            .collect()
    }
}

impl Default for PqTables {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct WireId(pub u32);

#[derive(Copy, Clone, Debug)]
pub enum CellRef {
    Gate {
        kind: TableKind,
        row: u32,
        io_idx: u16,
    },
    Public {
        idx: u32,
    },
}

pub(crate) struct WireEntry {
    pub(crate) val: F128,
    cells: Vec<CellRef>,
}

/// Per-table row payload stored compactly for `GateProgram` & `Blake3` witness generation.
#[derive(Clone, Debug)]
pub struct Blake3RowData {
    pub cv: [u32; 8],
    pub m: [u32; 16],
    pub counter: u64,
    pub block_len: u32,
    pub flags: u32,
}

#[derive(Clone, Debug)]
pub struct TernaryRowData {
    pub xof_bytes: [u8; 112],
}

#[derive(Clone, Debug)]
pub struct SlotPackRowData {
    pub fs_preimage: [u8; 448],
    pub header: u64,
    pub c_trits: [i8; 64],
    pub z_digest: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct SlotDotRowData {
    pub chunk: u32,
    pub w: [u64; Fp64SlotDotTable::M_WORDS],
    pub acc_in: [[u64; 2]; 2],
}

#[derive(Clone, Debug)]
pub struct SlotDotChunkPrecomp {
    pub w1: [[u64; 2]; Fp64SlotDotTable::M_WORDS],
    pub w2: [[u64; 2]; Fp64SlotDotTable::M_WORDS],
    pub bias: [u64; 4],
    pub wgt_crt: [[[u128; 2]; Fp64SlotDotTable::M_WORDS]; 2],
    pub bias_crt: [u128; 4],
    pub wgt_mod29: [u128; Fp64SlotDotTable::M_WORDS],
    pub bias_mod29: u128,
}

#[derive(Clone, Debug)]
pub struct TailDotRowData {
    pub w: [u64; 5],
    pub w1: [[u64; 2]; 5],
    pub w2: [[u64; 2]; 5],
    pub acc_in: [[u64; 2]; 2],
}

#[derive(Clone, Debug)]
pub struct Ext2FoldRowData {
    pub a: [u64; 2],
    pub b: [u64; 2],
    pub r: [u64; 2],
}

#[derive(Clone, Debug)]
pub struct Ext2MulRowData {
    pub a0: u64,
    pub a1: u64,
    pub b0: u64,
    pub b1: u64,
}

#[derive(Clone, Debug)]
pub struct WeightCrtRowData {
    pub x: u64,
}

#[derive(Clone, Debug)]
pub struct Pack4x29RowData {
    pub v: [u64; 4],
}

#[derive(Clone, Debug)]
pub struct MulRowData {
    pub a: u64,
    pub b: u64,
}

#[derive(Clone, Debug)]
pub struct Mul2RowData {
    pub a0: u64,
    pub b0: u64,
    pub a1: u64,
    pub b1: u64,
}

#[derive(Clone, Debug)]
pub struct AddSubRowData {
    pub a: u64,
    pub b: u64,
    pub is_sub: bool,
}

#[derive(Clone, Debug)]
pub struct AddSub2RowData {
    pub a0: u64,
    pub b0: u64,
    pub is_sub0: bool,
    pub a1: u64,
    pub b1: u64,
    pub is_sub1: bool,
}

#[derive(Clone, Debug)]
pub struct KeccakRowData {
    pub state_in: [u64; 25],
}

#[derive(Clone, Debug)]
pub struct XorRowData {
    pub x: F128,
    pub y: F128,
}

#[derive(Clone, Debug)]
pub struct PairPackRowData {
    pub a: u64,
    pub b: u64,
}

#[derive(Clone, Debug)]
pub struct Word64CheckRowData {
    pub val: u64,
    pub mask: u64,
    pub flags: u64,
}

#[derive(Clone, Debug)]
pub struct GolombStepRowData {
    pub w0: u64,
    pub w1: u64,
    pub bit_pos: u8,
    pub q_acc: u8,
    pub is_active: bool,
    pub acc_l2_in: u64,
}

#[derive(Clone, Debug)]
pub struct Select256RowData {
    pub cond: bool,
    pub a0: F128,
    pub a1: F128,
    pub b0: F128,
    pub b1: F128,
}

#[derive(Clone, Debug)]
pub struct SparseToDense64RowData {
    pub pos_u64: [u64; 8],
    pub signs: u64,
    pub active_mask: u64,
    pub pm2_mask: u64,
    pub block_idx: u8,
}

#[derive(Clone, Debug)]
pub struct F128TowerMulRowData {
    pub a: F128,
    pub b: F128,
    pub c: F128,
}

#[derive(Clone, Debug)]
pub struct F128LiftEvalPrecomp {
    pub xi_pows: [[u64; 2]; 128],
}

#[derive(Clone, Debug)]
pub struct F128LiftEvalRowData {
    pub e: F128,
    pub precomp: u32,
}

#[derive(Clone, Debug)]
pub struct LiftCoeffCheck32RowData {
    pub coeffs: [u64; LiftCoeffCheck32Table::NUM_COEFFS],
}

#[derive(Clone, Debug)]
pub struct FastBoolTernary64RowData {
    pub sel: [F128; 4],
    pub weights_idx: u32,
    pub acc_in: [u64; 4],
}

/// Complete Stage-B witness trace + structural wiring ready to compile into `Circuit` / `UnionInstance`.
pub struct PqTrace {
    pub num_slots: usize,
    pub blake3_rows: Vec<Blake3RowData>,
    pub ternary_rows: Vec<TernaryRowData>,
    pub slot_pack_rows: Vec<SlotPackRowData>,
    pub slot_dot_rows: Vec<SlotDotRowData>,
    pub slot_dot_chunks: Vec<SlotDotChunkPrecomp>,
    pub tail_dot_rows: Vec<TailDotRowData>,
    pub ext2_fold_rows: Vec<Ext2FoldRowData>,
    pub ext2_mul_rows: Vec<Ext2MulRowData>,
    pub weight_crt_rows: Vec<WeightCrtRowData>,
    pub pack_4x29_rows: Vec<Pack4x29RowData>,
    pub mul_rows: Vec<MulRowData>,
    pub mul2_rows: Vec<Mul2RowData>,
    pub add_sub_rows: Vec<AddSubRowData>,
    pub add_sub2_rows: Vec<AddSub2RowData>,
    pub keccak_rows: Vec<KeccakRowData>,
    pub xor_rows: Vec<XorRowData>,
    pub pair_pack_rows: Vec<PairPackRowData>,
    pub word_check_rows: Vec<Word64CheckRowData>,
    pub golomb_step_rows: Vec<GolombStepRowData>,
    pub select256_rows: Vec<Select256RowData>,
    pub sparse_to_dense64_rows: Vec<SparseToDense64RowData>,
    pub f128_tower_mul_rows: Vec<F128TowerMulRowData>,
    pub f128_lift_eval_rows: Vec<F128LiftEvalRowData>,
    pub f128_lift_eval_precomps: Vec<F128LiftEvalPrecomp>,
    pub lift_coeff_check32_rows: Vec<LiftCoeffCheck32RowData>,
    pub fast_bool_ternary64_rows: Vec<FastBoolTernary64RowData>,
    pub fast_bool_ternary64_weights: Vec<[u64; 64]>,
    pub fact_lookup256_rows: Vec<u8>,
    pub fixed_public: Vec<Option<F128>>,
    pub public_values: Vec<F128>,
    pub wire_classes: Vec<Vec<CellRef>>,
    pub wire_values: Vec<F128>,
    pub terminal_equations: usize,
    /// Value-level violations recorded while building (always 0 for `BuildMode::Honest`).
    pub violations: usize,
    pub first_violation: Option<String>,
    /// Native Stage-B v2 P0-1 public bindings (`FoldSponge` `PubWord` waves + `SpendCcs` `fee`),
    /// populated by `build_stage_b_v2_*` and verified natively against `pubs` in `< 2 ms`.
    pub v2_pub_bindings: Option<crate::stage_a_v2_verifier::StageBPublicBindingsV2>,
}

impl PqTrace {
    pub fn raw_counts(&self) -> [usize; NUM_TABLE_KINDS] {
        [
            self.blake3_rows.len(),
            self.ternary_rows.len(),
            self.slot_pack_rows.len(),
            self.slot_dot_rows.len(),
            self.tail_dot_rows.len(),
            self.ext2_fold_rows.len(),
            self.weight_crt_rows.len(),
            self.pack_4x29_rows.len(),
            self.mul_rows.len(),
            self.add_sub_rows.len(),
            self.keccak_rows.len(),
            self.xor_rows.len(),
            self.pair_pack_rows.len(),
            self.word_check_rows.len(),
            self.golomb_step_rows.len(),
            self.ext2_mul_rows.len(),
            self.add_sub2_rows.len(),
            self.mul2_rows.len(),
            self.select256_rows.len(),
            self.sparse_to_dense64_rows.len(),
            self.f128_tower_mul_rows.len(),
            self.f128_lift_eval_rows.len(),
            self.lift_coeff_check32_rows.len(),
            self.fast_bool_ternary64_rows.len(),
            self.fact_lookup256_rows.len(),
        ]
    }

    pub fn counts_for(&self, tables: &PqTables) -> Vec<usize> {
        let raw = self.raw_counts();
        tables
            .ordered_kinds()
            .into_iter()
            .map(|k| raw[k as usize])
            .collect()
    }

    pub fn min_nu(&self) -> usize {
        let max_count = self.raw_counts().into_iter().max().unwrap_or(1).max(1);
        max_count.next_power_of_two().trailing_zeros().max(1) as usize
    }

    pub fn to_circuit_and_registry(&self, tables: &PqTables) -> (Registry, Circuit) {
        let order = tables.ordered_kinds();
        let counts = self.counts_for(tables);
        let nu = self.min_nu();
        let registry = Registry::new(tables.table_types(), nu);

        let mut slot_base = [0usize; NUM_TABLE_KINDS];
        let mut cur_slot = 0usize;
        for (&kind, ty) in order.iter().zip(registry.types().iter()) {
            slot_base[kind as usize] = cur_slot;
            cur_slot += ty.io_schema.len();
        }
        let num_gate_slots = cur_slot;
        let row_mask = (1usize << nu) - 1;

        let mut wires: Vec<Vec<Cell>> = Vec::new();
        for class in &self.wire_classes {
            if class.len() <= 1 {
                continue;
            }
            let cells: Vec<Cell> = class
                .iter()
                .map(|c| match *c {
                    CellRef::Gate { kind, row, io_idx } => Cell {
                        slot: slot_base[kind as usize] + io_idx as usize,
                        row: row as usize,
                    },
                    CellRef::Public { idx } => Cell {
                        slot: num_gate_slots + ((idx as usize) >> nu),
                        row: (idx as usize) & row_mask,
                    },
                })
                .collect();
            wires.push(cells);
        }

        let circuit = Circuit::new_with_fixed_public(
            &registry,
            counts,
            self.fixed_public.clone(),
            wires,
        )
        .expect("Stage-B circuit must be acyclic and well-formed")
        .with_unwired_pruned()
        .with_public_columns_opened()
        .with_live_slots_packed();

        (registry, circuit)
    }

    pub fn geometry(&self, tables: &PqTables) -> GeometryReport {
        let order = tables.ordered_kinds();
        let (registry, circuit) = self.to_circuit_and_registry(tables);
        let counts = self.counts_for(tables);
        let union = UnionInstance::new(&registry, counts.clone());
        let dense_words = union.dense_words();
        let committed_words = union.committed_words();
        let dense_m = union.dense_m();
        let nu = registry.nu();

        let table_geoms: Vec<TableGeometry> = order
            .iter()
            .zip(registry.types())
            .zip(&counts)
            .map(|((&kind, ty), &rows)| TableGeometry {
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
            n: self.num_slots,
            operations: total_ops,
            padded_bits: 1usize << dense_m,
            public_words: self.public_values.len().next_power_of_two(),
            separate_g1: false,
            tables: table_geoms,
            terminal_equations: self.terminal_equations,
            width_sum,
            wired_cells,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableGeometry {
    pub kind: String,
    pub operations: usize,
    pub pack: usize,
    pub ports: usize,
    pub rows: usize,
    pub useful_bits: usize,
    pub width: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeometryReport {
    pub capacity: usize,
    pub committed_words: usize,
    pub copy_cells: usize,
    pub copy_classes: usize,
    pub dense_words: usize,
    pub dense_m: usize,
    pub miller_terms: usize,
    pub mixed: bool,
    pub n: usize,
    pub operations: usize,
    pub padded_bits: usize,
    pub public_words: usize,
    pub separate_g1: bool,
    pub tables: Vec<TableGeometry>,
    pub terminal_equations: usize,
    pub width_sum: usize,
    pub wired_cells: usize,
}

impl GeometryReport {
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize geometry")
    }
}

pub(crate) struct TraceBuilder<'a> {
    pub(crate) wcrt: &'a WeightCrtTable,
    pub(crate) mode: BuildMode,
    pub(crate) record_wiring: bool,
    /// Number of value-level constraint violations recorded in non-`Honest` modes.
    pub(crate) violations: usize,
    pub(crate) first_violation: Option<String>,
    profile_last: [usize; NUM_TABLE_KINDS],
    profile_t: Option<std::time::Instant>,
    pub(crate) wires: Vec<WireEntry>,
    uf_parent: Vec<u32>,
    const_cache: Box<[FastHashMap<F128, WireId>; CONST_CACHE_SHARDS]>,
    sink_const_cache: FastHashMap<F128, WireId>,
    is_shared_const: Vec<bool>,
    fixed_public: Vec<Option<F128>>,
    public_values: Vec<F128>,
    pub(crate) blake3_rows: Vec<Blake3RowData>,
    pub(crate) ternary_rows: Vec<TernaryRowData>,
    pub(crate) slot_pack_rows: Vec<SlotPackRowData>,
    pub(crate) slot_dot_rows: Vec<SlotDotRowData>,
    pub(crate) slot_dot_chunks: Vec<SlotDotChunkPrecomp>,
    pub(crate) tail_dot_rows: Vec<TailDotRowData>,
    pub(crate) ext2_fold_rows: Vec<Ext2FoldRowData>,
    pub(crate) weight_crt_rows: Vec<WeightCrtRowData>,
    pub(crate) pack_4x29_rows: Vec<Pack4x29RowData>,
    pub(crate) mul_rows: Vec<MulRowData>,
    pub(crate) mul2_rows: Vec<Mul2RowData>,
    pub(crate) add_sub_rows: Vec<AddSubRowData>,
    pub(crate) add_sub2_rows: Vec<AddSub2RowData>,
    pub(crate) keccak_rows: Vec<KeccakRowData>,
    pub(crate) xor_rows: Vec<XorRowData>,
    pub(crate) pair_pack_rows: Vec<PairPackRowData>,
    pub(crate) word_check_rows: Vec<Word64CheckRowData>,
    pub(crate) golomb_step_rows: Vec<GolombStepRowData>,
    pub(crate) select256_rows: Vec<Select256RowData>,
    pub(crate) sparse_to_dense64_rows: Vec<SparseToDense64RowData>,
    pub(crate) f128_tower_mul_rows: Vec<F128TowerMulRowData>,
    pub(crate) f128_lift_eval_rows: Vec<F128LiftEvalRowData>,
    pub(crate) f128_lift_eval_precomps: Vec<F128LiftEvalPrecomp>,
    pub(crate) lift_coeff_check32_rows: Vec<LiftCoeffCheck32RowData>,
    pub(crate) fast_bool_ternary64_rows: Vec<FastBoolTernary64RowData>,
    pub(crate) fast_bool_ternary64_weights: Vec<[u64; 64]>,
    pub(crate) fact_lookup256_rows: Vec<u8>,
    pub(crate) ext2_mul_rows: Vec<Ext2MulRowData>,
    pub(crate) terminal_equations: usize,
}

impl<'a> TraceBuilder<'a> {
    pub(crate) fn new(wcrt: &'a WeightCrtTable) -> Self {
        Self::new_with_mode(wcrt, BuildMode::Honest)
    }

    pub(crate) fn new_with_mode(wcrt: &'a WeightCrtTable, mode: BuildMode) -> Self {
        Self::new_inner(wcrt, mode, true)
    }

    pub(crate) fn new_witness_only(wcrt: &'a WeightCrtTable, mode: BuildMode) -> Self {
        Self::new_inner(wcrt, mode, false)
    }

    fn new_inner(wcrt: &'a WeightCrtTable, mode: BuildMode, record_wiring: bool) -> Self {
        Self {
            wcrt,
            mode,
            record_wiring,
            violations: 0,
            first_violation: None,
            profile_last: [0; NUM_TABLE_KINDS],
            profile_t: std::env::var_os("PQ_PROFILE").map(|_| std::time::Instant::now()),
            wires: Vec::new(),
            uf_parent: Vec::new(),
            const_cache: Box::new(std::array::from_fn(|_| {
                FastHashMap::with_hasher(BuildFxHasher)
            })),
            sink_const_cache: FastHashMap::with_hasher(BuildFxHasher),
            is_shared_const: Vec::new(),
            fixed_public: Vec::new(),
            public_values: Vec::new(),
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
            terminal_equations: 0,
        }
    }

    pub(crate) fn new_wire(&mut self, val: F128) -> WireId {
        let id = self.wires.len() as u32;
        self.wires.push(WireEntry {
            val,
            cells: Vec::new(),
        });
        if self.record_wiring {
            self.uf_parent.push(id);
        }
        self.is_shared_const.push(false);
        WireId(id)
    }

    fn uf_find(&mut self, mut x: u32) -> u32 {
        while self.uf_parent[x as usize] != x {
            let p = self.uf_parent[x as usize];
            let gp = self.uf_parent[p as usize];
            self.uf_parent[x as usize] = gp;
            x = p;
        }
        x
    }

    pub(crate) fn bind_gate(&mut self, w: WireId, kind: TableKind, row: usize, io_idx: usize) {
        if self.record_wiring {
            self.wires[w.0 as usize].cells.push(CellRef::Gate {
                kind,
                row: row as u32,
                io_idx: io_idx as u16,
            });
        }
    }

    pub(crate) fn pub_const(&mut self, val: F128) -> WireId {
        use std::collections::hash_map::Entry;
        let shard = const_cache_shard(val);
        match self.const_cache[shard].entry(val) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(v) => {
                let pub_idx = self.public_values.len() as u32;
                self.fixed_public.push(Some(val));
                self.public_values.push(val);
                let id = self.wires.len() as u32;
                let mut cells = Vec::new();
                if self.record_wiring {
                    cells.push(CellRef::Public { idx: pub_idx });
                    self.uf_parent.push(id);
                }
                self.wires.push(WireEntry { val, cells });
                self.is_shared_const.push(true);
                let w = WireId(id);
                v.insert(w);
                w
            }
        }
    }

    /// Batch-registers `vals` as `pub_const`s in exact first-occurrence order when `!record_wiring`,
    /// using parallel 64-shard dedup & insertion across all CPU cores while preserving 100%
    /// bit-exact `public_values`, `fixed_public`, `wires`, and `const_cache` state!
    pub(crate) fn pub_const_batch_ignore_wires(&mut self, vals: &[F128]) {
        use rayon::prelude::{
            IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
            IntoParallelRefMutIterator, ParallelIterator, ParallelSlice,
        };
        if vals.len() < 4096 || self.record_wiring {
            for &v in vals {
                let _ = self.pub_const(v);
            }
            return;
        }
        let n = vals.len();
        // 1. Parallel chunked bucketing of `(idx, val)` into 64 shards (preserves ascending `idx`).
        let chunk_sz = (n / (rayon::current_num_threads().max(1) * 2)).clamp(4096, 65536);
        let chunk_buckets: Vec<Vec<Vec<(u32, F128)>>> = vals
            .par_chunks(chunk_sz)
            .enumerate()
            .map(|(ci, ch)| {
                let base = ci * chunk_sz;
                let mut local: Vec<Vec<(u32, F128)>> = (0..CONST_CACHE_SHARDS)
                    .map(|_| Vec::with_capacity(ch.len() / CONST_CACHE_SHARDS + 16))
                    .collect();
                for (off, &v) in ch.iter().enumerate() {
                    local[const_cache_shard(v)].push(((base + off) as u32, v));
                }
                local
            })
            .collect();
        // 2. Parallel per-shard membership + intra-batch dedup (read-only against `const_cache[s]`).
        let mut is_new = vec![0u8; n];
        let shard_new_lists: Vec<Vec<(u32, F128)>> = (0..CONST_CACHE_SHARDS)
            .into_par_iter()
            .map(|s| {
                let existing = &self.const_cache[s];
                let est: usize = chunk_buckets.iter().map(|cb| cb[s].len()).sum();
                let mut seen: FastHashMap<F128, ()> =
                    FastHashMap::with_capacity_and_hasher(est.min(65536), BuildFxHasher);
                let mut newly = Vec::new();
                for cb in &chunk_buckets {
                    for &(idx, v) in &cb[s] {
                        if !existing.contains_key(&v) && seen.insert(v, ()).is_none() {
                            newly.push((idx, v));
                        }
                    }
                }
                newly
            })
            .collect();
        let total_new: usize = shard_new_lists.iter().map(Vec::len).sum();
        if total_new == 0 {
            return;
        }
        for newly in &shard_new_lists {
            for &(idx, _) in newly {
                is_new[idx as usize] = 1;
            }
        }
        // 3. Linear sequential allocation in exact first-occurrence order (100% cache-prefetchable).
        self.fixed_public.reserve(total_new);
        self.public_values.reserve(total_new);
        self.wires.reserve(total_new);
        self.is_shared_const.reserve(total_new);
        let mut assigned_wire = vec![0u32; n];
        for (idx, &flag) in is_new.iter().enumerate() {
            if flag != 0 {
                let v = vals[idx];
                self.fixed_public.push(Some(v));
                self.public_values.push(v);
                let id = self.wires.len() as u32;
                self.wires.push(WireEntry {
                    val: v,
                    cells: Vec::new(),
                });
                self.is_shared_const.push(true);
                assigned_wire[idx] = id;
            }
        }
        // 4. Parallel per-shard insertion of `(val, WireId)` into `const_cache[s]`.
        self.const_cache
            .par_iter_mut()
            .zip(shard_new_lists.par_iter())
            .for_each(|(map, newly)| {
                if !newly.is_empty() {
                    map.reserve(newly.len());
                    for &(idx, v) in newly {
                        map.insert(v, WireId(assigned_wire[idx as usize]));
                    }
                }
            });
    }

    fn sink_const(&mut self, val: F128) -> WireId {
        if let Some(&w) = self.sink_const_cache.get(&val) {
            return w;
        }
        let pub_idx = self.public_values.len() as u32;
        self.fixed_public.push(Some(val));
        self.public_values.push(val);
        let w = self.new_wire(val);
        if self.record_wiring {
            self.wires[w.0 as usize]
                .cells
                .push(CellRef::Public { idx: pub_idx });
        }
        self.sink_const_cache.insert(val, w);
        w
    }

    pub(crate) fn pub_input(&mut self, val: F128) -> WireId {
        let pub_idx = self.public_values.len() as u32;
        self.fixed_public.push(None);
        self.public_values.push(val);
        let w = self.new_wire(val);
        if self.record_wiring {
            self.wires[w.0 as usize]
                .cells
                .push(CellRef::Public { idx: pub_idx });
        }
        w
    }

    pub(crate) fn assert_eq_wires(&mut self, a: WireId, b: WireId) {
        // Redirect any shared read-only `pub_const` wire to `sink_const_cache` (which has
        // zero `In` gate cells) so asserting equality against `0`/`1` never creates a cycle
        // back into unrelated downstream gates sharing the same `pub_const` wire.
        let a = if self.is_shared_const[a.0 as usize] {
            let v = self.wires[a.0 as usize].val;
            self.sink_const(v)
        } else {
            a
        };
        let b = if self.is_shared_const[b.0 as usize] {
            let v = self.wires[b.0 as usize].val;
            self.sink_const(v)
        } else {
            b
        };
        if !self.record_wiring {
            if self.wires[a.0 as usize].val != self.wires[b.0 as usize].val {
                let msg = format!(
                    "assert_eq_wires mismatch: {:?} ({:?}) != {:?} ({:?}) at term_eq={}",
                    a, self.wires[a.0 as usize].val, b, self.wires[b.0 as usize].val, self.terminal_equations
                );
                self.record_violation(msg);
            }
            self.terminal_equations += 1;
            return;
        }
        let ra = self.uf_find(a.0);
        let rb = self.uf_find(b.0);
        if self.wires[ra as usize].val != self.wires[rb as usize].val {
            let msg = format!(
                "assert_eq_wires mismatch: {:?} ({:?}) != {:?} ({:?}) at term_eq={}",
                a, self.wires[ra as usize].val, b, self.wires[rb as usize].val, self.terminal_equations
            );
            self.record_violation(msg);
        }
        if ra != rb {
            self.uf_parent[rb as usize] = ra;
        }
        self.terminal_equations += 1;
    }

    /// Records a value-level inconsistency. In `BuildMode::Honest` this is a bug in the honest
    /// witness and panics. In `Lenient` (malicious-prover simulation) and `VerifierShape`
    /// (verifier-side circuit rebuild, where private witness values are dummies) the circuit
    /// STRUCTURE is still emitted identically (the copy constraint is kept), and the violation is
    /// only counted: the constraint itself is enforced by the outer Flock proof, not here.
    pub(crate) fn record_violation(&mut self, msg: String) {
        if self.mode == BuildMode::Honest {
            panic!("{msg}");
        }
        self.violations += 1;
        if self.first_violation.is_none() {
            self.first_violation = Some(msg);
        }
    }

    /// Value-level consistency check used by native mirrors/diagnostics inside the in-circuit
    /// verifiers (never a substitute for a circuit constraint).
    pub(crate) fn soft_assert(&mut self, cond: bool, msg: impl FnOnce() -> String) {
        if !cond {
            self.record_violation(msg());
        }
    }

    pub(crate) fn assert_eq_public(&mut self, w: WireId, expected_public: WireId) {
        self.assert_eq_wires(w, expected_public);
    }

    #[inline]
    fn u64_wire_val(w: &WireEntry) -> u64 {
        w.val.lo
    }

    #[inline]
    fn pair_wire_val(w: &WireEntry) -> [u64; 2] {
        [w.val.lo, w.val.hi]
    }

    #[inline]
    pub(crate) fn const_u64(&self, w: WireId) -> Option<u64> {
        let idx = w.0 as usize;
        if self.is_shared_const[idx] && self.wires[idx].val.hi == 0 {
            Some(self.wires[idx].val.lo)
        } else {
            None
        }
    }

    pub(crate) fn emit_mul(&mut self, a: WireId, b: WireId) -> WireId {
        match (self.const_u64(a), self.const_u64(b)) {
            (Some(av), Some(bv)) => return self.pub_const(F128::new(fp64_mul(av, bv), 0)),
            (Some(0), _) | (_, Some(0)) => return self.pub_const(F128::ZERO),
            (Some(1), _) => return b,
            (_, Some(1)) => return a,
            (Some(2), _) => return self.emit_add_sub(b, b, false),
            (_, Some(2)) => return self.emit_add_sub(a, a, false),
            _ => {}
        }
        let av = Self::u64_wire_val(&self.wires[a.0 as usize]);
        let bv = Self::u64_wire_val(&self.wires[b.0 as usize]);
        let cv = fp64_mul(av, bv);
        let row = self.mul_rows.len();
        self.mul_rows.push(MulRowData { a: av, b: bv });
        let c = self.new_wire(F128::new(cv, 0));
        self.bind_gate(a, TableKind::Fp64PseudoMersenneMul, row, 0);
        self.bind_gate(b, TableKind::Fp64PseudoMersenneMul, row, 1);
        self.bind_gate(c, TableKind::Fp64PseudoMersenneMul, row, 2);
        c
    }

    /// Emits two guaranteed-independent `Fp64` multiplications in one 2-lane `Fp64Mul2` row
    /// (falls back to constant-folded `emit_mul` if either lane folds to a constant/shift).
    pub(crate) fn emit_mul_pair(
        &mut self,
        a0: WireId,
        b0: WireId,
        a1: WireId,
        b1: WireId,
    ) -> (WireId, WireId) {
        let trivial = |x: Option<u64>, y: Option<u64>| {
            matches!(
                (x, y),
                (Some(_), Some(_))
                    | (Some(0 | 1 | 2), _)
                    | (_, Some(0 | 1 | 2))
            )
        };
        if trivial(self.const_u64(a0), self.const_u64(b0))
            || trivial(self.const_u64(a1), self.const_u64(b1))
        {
            return (self.emit_mul(a0, b0), self.emit_mul(a1, b1));
        }
        let a0v = Self::u64_wire_val(&self.wires[a0.0 as usize]);
        let b0v = Self::u64_wire_val(&self.wires[b0.0 as usize]);
        let a1v = Self::u64_wire_val(&self.wires[a1.0 as usize]);
        let b1v = Self::u64_wire_val(&self.wires[b1.0 as usize]);
        let c0v = fp64_mul(a0v, b0v);
        let c1v = fp64_mul(a1v, b1v);
        let row = self.mul2_rows.len();
        self.mul2_rows.push(Mul2RowData {
            a0: a0v,
            b0: b0v,
            a1: a1v,
            b1: b1v,
        });
        let c0 = self.new_wire(F128::new(c0v, 0));
        let c1 = self.new_wire(F128::new(c1v, 0));
        self.bind_gate(a0, TableKind::Fp64Mul2, row, 0);
        self.bind_gate(b0, TableKind::Fp64Mul2, row, 1);
        self.bind_gate(a1, TableKind::Fp64Mul2, row, 2);
        self.bind_gate(b1, TableKind::Fp64Mul2, row, 3);
        self.bind_gate(c0, TableKind::Fp64Mul2, row, 4);
        self.bind_gate(c1, TableKind::Fp64Mul2, row, 5);
        (c0, c1)
    }

    pub(crate) fn emit_add_sub(&mut self, a: WireId, b: WireId, is_sub: bool) -> WireId {
        match (self.const_u64(a), self.const_u64(b)) {
            (Some(av), Some(bv)) => {
                let cv = if is_sub { fp64_sub(av, bv) } else { fp64_add(av, bv) };
                return self.pub_const(F128::new(cv, 0));
            }
            (Some(0), _) if !is_sub => return b,
            (_, Some(0)) => return a,
            _ => {}
        }
        let av = Self::u64_wire_val(&self.wires[a.0 as usize]);
        let bv = Self::u64_wire_val(&self.wires[b.0 as usize]);
        let cv = if is_sub {
            fp64_sub(av, bv)
        } else {
            fp64_add(av, bv)
        };
        let flag_val = F128::new(u64::from(is_sub), 0);
        let flag = self.pub_const(flag_val);
        let row = self.add_sub_rows.len();
        self.add_sub_rows.push(AddSubRowData { a: av, b: bv, is_sub });
        let c = self.new_wire(F128::new(cv, 0));
        self.bind_gate(a, TableKind::Fp64ModAddSub, row, 0);
        self.bind_gate(b, TableKind::Fp64ModAddSub, row, 1);
        self.bind_gate(flag, TableKind::Fp64ModAddSub, row, 2);
        self.bind_gate(c, TableKind::Fp64ModAddSub, row, 3);
        c
    }

    /// Emits two guaranteed-independent `Fp64` add/sub ops in one 2-lane `Fp64ModAddSub2` row.
    pub(crate) fn emit_add_sub_pair(
        &mut self,
        a0: WireId,
        b0: WireId,
        is_sub0: bool,
        a1: WireId,
        b1: WireId,
        is_sub1: bool,
    ) -> (WireId, WireId) {
        let trivial = |x: Option<u64>, y: Option<u64>, sub: bool| {
            matches!((x, y), (Some(_), Some(_)) | (_, Some(0)))
                || (!sub && matches!(x, Some(0)))
        };
        if trivial(self.const_u64(a0), self.const_u64(b0), is_sub0)
            || trivial(self.const_u64(a1), self.const_u64(b1), is_sub1)
        {
            return (
                self.emit_add_sub(a0, b0, is_sub0),
                self.emit_add_sub(a1, b1, is_sub1),
            );
        }
        let a0v = Self::u64_wire_val(&self.wires[a0.0 as usize]);
        let b0v = Self::u64_wire_val(&self.wires[b0.0 as usize]);
        let a1v = Self::u64_wire_val(&self.wires[a1.0 as usize]);
        let b1v = Self::u64_wire_val(&self.wires[b1.0 as usize]);
        let c0v = if is_sub0 { fp64_sub(a0v, b0v) } else { fp64_add(a0v, b0v) };
        let c1v = if is_sub1 { fp64_sub(a1v, b1v) } else { fp64_add(a1v, b1v) };
        let flags = u64::from(is_sub0) | (u64::from(is_sub1) << 1);
        let flag_w = self.pub_const(F128::new(flags, 0));
        let row = self.add_sub2_rows.len();
        self.add_sub2_rows.push(AddSub2RowData {
            a0: a0v,
            b0: b0v,
            is_sub0,
            a1: a1v,
            b1: b1v,
            is_sub1,
        });
        let c0 = self.new_wire(F128::new(c0v, 0));
        let c1 = self.new_wire(F128::new(c1v, 0));
        self.bind_gate(a0, TableKind::Fp64ModAddSub2, row, 0);
        self.bind_gate(b0, TableKind::Fp64ModAddSub2, row, 1);
        self.bind_gate(a1, TableKind::Fp64ModAddSub2, row, 2);
        self.bind_gate(b1, TableKind::Fp64ModAddSub2, row, 3);
        self.bind_gate(flag_w, TableKind::Fp64ModAddSub2, row, 4);
        self.bind_gate(c0, TableKind::Fp64ModAddSub2, row, 5);
        self.bind_gate(c1, TableKind::Fp64ModAddSub2, row, 6);
        (c0, c1)
    }

    pub(crate) fn emit_ext2_sub(&mut self, a: [WireId; 2], b: [WireId; 2]) -> [WireId; 2] {
        let (c0, c1) = self.emit_add_sub_pair(a[0], b[0], true, a[1], b[1], true);
        [c0, c1]
    }

    /// 3-mul Karatsuba multiplication in $\mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2 - 2)$.
    pub(crate) fn emit_ext2_mul(&mut self, a: [WireId; 2], b: [WireId; 2]) -> [WireId; 2] {
        let p0 = self.emit_mul(a[0], b[0]);
        let p1 = self.emit_mul(a[1], b[1]);
        let sa = self.emit_add_sub(a[0], a[1], false);
        let sb = self.emit_add_sub(b[0], b[1], false);
        let p2 = self.emit_mul(sa, sb);
        let two_p1 = self.emit_add_sub(p1, p1, false);
        let c0 = self.emit_add_sub(p0, two_p1, false);
        let t1 = self.emit_add_sub(p2, p0, true);
        let c1 = self.emit_add_sub(t1, p1, true);
        [c0, c1]
    }

    pub(crate) fn emit_ext2_mul_u64(
        &mut self,
        a0: WireId,
        a1: WireId,
        b0: WireId,
        b1: WireId,
    ) -> (WireId, WireId) {
        let a0v = Self::u64_wire_val(&self.wires[a0.0 as usize]);
        let a1v = Self::u64_wire_val(&self.wires[a1.0 as usize]);
        let b0v = Self::u64_wire_val(&self.wires[b0.0 as usize]);
        let b1v = Self::u64_wire_val(&self.wires[b1.0 as usize]);
        let (_, _, c0v, c1v) = Fp64Ext2MulTable::advice(a0v, a1v, b0v, b1v);
        let row = self.ext2_mul_rows.len();
        self.ext2_mul_rows.push(Ext2MulRowData {
            a0: a0v,
            a1: a1v,
            b0: b0v,
            b1: b1v,
        });
        let c0 = self.new_wire(F128::new(c0v, 0));
        let c1 = self.new_wire(F128::new(c1v, 0));
        self.bind_gate(a0, TableKind::Fp64Ext2Mul, row, 0);
        self.bind_gate(a1, TableKind::Fp64Ext2Mul, row, 1);
        self.bind_gate(b0, TableKind::Fp64Ext2Mul, row, 2);
        self.bind_gate(b1, TableKind::Fp64Ext2Mul, row, 3);
        self.bind_gate(c0, TableKind::Fp64Ext2Mul, row, 4);
        self.bind_gate(c1, TableKind::Fp64Ext2Mul, row, 5);
        (c0, c1)
    }

    /// Evaluates `a + r * (b - a)` on packed `F128(c0, c1)` wires in one `Fp64Ext2Fold` row.
    pub(crate) fn emit_ext2_fold(&mut self, a: WireId, b: WireId, r: WireId) -> WireId {
        let av = Self::pair_wire_val(&self.wires[a.0 as usize]);
        let bv = Self::pair_wire_val(&self.wires[b.0 as usize]);
        let rv = Self::pair_wire_val(&self.wires[r.0 as usize]);
        let (_, _, _, _, cv) = Fp64Ext2FoldTable::advice(av, bv, rv);
        let row = self.ext2_fold_rows.len();
        self.ext2_fold_rows
            .push(Ext2FoldRowData { a: av, b: bv, r: rv });
        let out = self.new_wire(F128::new(cv[0], cv[1]));
        self.bind_gate(a, TableKind::Fp64Ext2Fold, row, 0);
        self.bind_gate(b, TableKind::Fp64Ext2Fold, row, 1);
        self.bind_gate(r, TableKind::Fp64Ext2Fold, row, 2);
        self.bind_gate(out, TableKind::Fp64Ext2Fold, row, 3);
        out
    }

    pub(crate) fn emit_weight_crt(&mut self, x: WireId) -> WireId {
        let xv = Self::u64_wire_val(&self.wires[x.0 as usize]);
        let crt = self.wcrt.eval_crt_109(xv);
        let row = self.weight_crt_rows.len();
        self.weight_crt_rows.push(WeightCrtRowData { x: xv });
        let out = self.new_wire(F128::new(crt as u64, (crt >> 64) as u64));
        self.bind_gate(x, TableKind::WeightCrt, row, 0);
        self.bind_gate(out, TableKind::WeightCrt, row, 1);
        out
    }

    pub(crate) fn emit_pack_4x29(&mut self, v: [WireId; 4]) -> WireId {
        let vals = [
            Self::u64_wire_val(&self.wires[v[0].0 as usize]),
            Self::u64_wire_val(&self.wires[v[1].0 as usize]),
            Self::u64_wire_val(&self.wires[v[2].0 as usize]),
            Self::u64_wire_val(&self.wires[v[3].0 as usize]),
        ];
        let packed = Fp64SlotDotTable::pack_4x29(vals);
        let row = self.pack_4x29_rows.len();
        self.pack_4x29_rows.push(Pack4x29RowData { v: vals });
        let out = self.new_wire(F128::new(packed as u64, (packed >> 64) as u64));
        for (i, &w) in v.iter().enumerate() {
            self.bind_gate(w, TableKind::Pack4x29, row, i);
        }
        self.bind_gate(out, TableKind::Pack4x29, row, 4);
        out
    }

    pub(crate) fn emit_xor(&mut self, x: WireId, y: WireId) -> WireId {
        let xv = self.wires[x.0 as usize].val;
        let yv = self.wires[y.0 as usize].val;
        let zv = F128::new(xv.lo ^ yv.lo, xv.hi ^ yv.hi);
        let row = self.xor_rows.len();
        self.xor_rows.push(XorRowData { x: xv, y: yv });
        let z = self.new_wire(zv);
        self.bind_gate(x, TableKind::Word64Xor, row, 0);
        self.bind_gate(y, TableKind::Word64Xor, row, 1);
        self.bind_gate(z, TableKind::Word64Xor, row, 2);
        z
    }

    pub(crate) fn emit_pair_pack(&mut self, a: WireId, b: WireId) -> WireId {
        let av = Self::u64_wire_val(&self.wires[a.0 as usize]);
        let bv = Self::u64_wire_val(&self.wires[b.0 as usize]);
        let row = self.pair_pack_rows.len();
        self.pair_pack_rows.push(PairPackRowData { a: av, b: bv });
        let out = self.new_wire(F128::new(av, bv));
        self.bind_gate(a, TableKind::PairPack64, row, 0);
        self.bind_gate(b, TableKind::PairPack64, row, 1);
        self.bind_gate(out, TableKind::PairPack64, row, 2);
        out
    }

    pub(crate) fn emit_keccak(&mut self, state_in: &[WireId; 13]) -> [WireId; 13] {
        let mut st = [0u64; 25];
        for lane in 0..25 {
            let v = self.wires[state_in[lane / 2].0 as usize].val;
            st[lane] = if lane % 2 == 0 { v.lo } else { v.hi };
        }
        let mut st_out = st;
        keccak_f1600_native(&mut st_out);
        let row = self.keccak_rows.len();
        self.keccak_rows.push(KeccakRowData { state_in: st });
        for i in 0..13 {
            self.bind_gate(state_in[i], TableKind::KeccakF1600, row, i);
        }
        let mut out_wires = [WireId(0); 13];
        for i in 0..13 {
            let lo = st_out[2 * i];
            let hi = if 2 * i + 1 < 25 { st_out[2 * i + 1] } else { 0 };
            let w = self.new_wire(F128::new(lo, hi));
            self.bind_gate(w, TableKind::KeccakF1600, row, 13 + i);
            out_wires[i] = w;
        }
        out_wires
    }

    pub(crate) fn emit_blake3_block(
        &mut self,
        cv: [WireId; 2],
        m: [WireId; 4],
        counter: u64,
        block_len: u32,
        flags: u32,
    ) -> ([WireId; 2], [WireId; 2]) {
        let f128_to_u32s = |v: F128| -> [u32; 4] {
            [
                v.lo as u32,
                (v.lo >> 32) as u32,
                v.hi as u32,
                (v.hi >> 32) as u32,
            ]
        };
        let c0 = f128_to_u32s(self.wires[cv[0].0 as usize].val);
        let c1 = f128_to_u32s(self.wires[cv[1].0 as usize].val);
        let cv_u32: [u32; 8] = [c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]];
        let mut m_u32 = [0u32; 16];
        for j in 0..4 {
            let parts = f128_to_u32s(self.wires[m[j].0 as usize].val);
            m_u32[j * 4..(j + 1) * 4].copy_from_slice(&parts);
        }

        let params_val = F128::new(counter, (block_len as u64) | ((flags as u64) << 32));
        let params_w = self.pub_const(params_val);
        let out_state = blake3_compress(&cv_u32, &m_u32, counter, block_len, flags);

        let u32s_to_f128 = |s: &[u32]| -> F128 {
            let lo = (s[0] as u64) | ((s[1] as u64) << 32);
            let hi = (s[2] as u64) | ((s[3] as u64) << 32);
            F128::new(lo, hi)
        };
        let out_lo_0 = self.new_wire(u32s_to_f128(&out_state[0..4]));
        let out_lo_1 = self.new_wire(u32s_to_f128(&out_state[4..8]));
        let out_hi_0 = self.new_wire(u32s_to_f128(&out_state[8..12]));
        let out_hi_1 = self.new_wire(u32s_to_f128(&out_state[12..16]));

        let row = self.blake3_rows.len();
        self.blake3_rows.push(Blake3RowData {
            cv: cv_u32,
            m: m_u32,
            counter,
            block_len,
            flags,
        });

        self.bind_gate(cv[0], TableKind::Blake3, row, hash::IO_CV0);
        self.bind_gate(cv[1], TableKind::Blake3, row, hash::IO_CV0 + 1);
        for j in 0..4 {
            self.bind_gate(m[j], TableKind::Blake3, row, hash::IO_M0 + j);
        }
        self.bind_gate(params_w, TableKind::Blake3, row, hash::IO_PARAMS);
        self.bind_gate(out_lo_0, TableKind::Blake3, row, hash::IO_OUT_LO0);
        self.bind_gate(out_lo_1, TableKind::Blake3, row, hash::IO_OUT_LO0 + 1);
        self.bind_gate(out_hi_0, TableKind::Blake3, row, hash::IO_OUT_HI0);
        self.bind_gate(out_hi_1, TableKind::Blake3, row, hash::IO_OUT_HI0 + 1);

        ([out_lo_0, out_lo_1], [out_hi_0, out_hi_1])
    }

    pub(crate) fn emit_word_check(
        &mut self,
        val: WireId,
        mask: WireId,
        flags: u64,
    ) -> (WireId, WireId) {
        let vv = Self::u64_wire_val(&self.wires[val.0 as usize]);
        let mv = Self::u64_wire_val(&self.wires[mask.0 as usize]);
        let (canon, is_canon) = Word64CheckTable::advice(vv);
        let vm_w = self.emit_pair_pack(val, mask);
        let flags_w = self.pub_const(F128::new(flags, 0));
        let out_w = self.new_wire(F128::new(canon, is_canon));
        let row = self.word_check_rows.len();
        self.word_check_rows.push(Word64CheckRowData {
            val: vv,
            mask: mv,
            flags,
        });
        self.bind_gate(vm_w, TableKind::Word64Check, row, 0);
        self.bind_gate(flags_w, TableKind::Word64Check, row, 1);
        self.bind_gate(out_w, TableKind::Word64Check, row, 2);
        let canon_w = self.new_wire(F128::new(canon, 0));
        let is_canon_w = self.new_wire(F128::new(is_canon, 0));
        let pair_out = self.emit_pair_pack(canon_w, is_canon_w);
        self.assert_eq_wires(out_w, pair_out);
        (canon_w, is_canon_w)
    }

    pub(crate) fn emit_golomb_step(
        &mut self,
        w0: WireId,
        w1: WireId,
        bit_pos: u8,
        q_acc: u8,
        is_active: bool,
        acc_l2_in: u64,
        state_in_w: WireId,
        acc_l2_in_w: WireId,
    ) -> (WireId, WireId, WireId) {
        let win_w = self.emit_pair_pack(w0, w1);
        let (z_w, acc_l2_out_w, st_out_w, _, _) = self.emit_golomb_step_chained(
            win_w,
            bit_pos,
            q_acc,
            is_active,
            acc_l2_in,
            state_in_w,
            acc_l2_in_w,
        );
        (z_w, acc_l2_out_w, st_out_w)
    }

    pub(crate) fn emit_golomb_step_chained(
        &mut self,
        win_w: WireId,
        bit_pos: u8,
        q_acc: u8,
        is_active: bool,
        acc_l2_in: u64,
        state_in_w: WireId,
        acc_l2_in_w: WireId,
    ) -> (WireId, WireId, WireId, WireId, WireId) {
        let win_val = self.wires[win_w.0 as usize].val;
        let w0v = win_val.lo;
        let w1v = win_val.hi;
        let (z_fp64, acc_l2_out, st_out) =
            GolombStepTable::advice(w0v, w1v, bit_pos, q_acc, is_active, acc_l2_in);
        let bit_pos_out = (st_out & 63) as u8;
        let q_acc_out = ((st_out >> 6) & 0xff) as u8;
        let is_cont_out = ((st_out >> 15) & 1) != 0;
        let word_adv = ((st_out >> 17) & 1) != 0;
        let (next_st_in, chain_flags) =
            GolombStepTable::pack_chain_out(bit_pos_out, q_acc_out, is_active, word_adv, is_cont_out);

        let in1_w = self.emit_pair_pack(state_in_w, acc_l2_in_w);
        let z_w = self.new_wire(F128::new(z_fp64, 0));
        let acc_l2_out_w = self.new_wire(F128::new(acc_l2_out, 0));
        let out2_w = self.emit_pair_pack(z_w, acc_l2_out_w);
        let st_out_w = self.new_wire(F128::new(st_out, 0));
        let next_st_in_w = self.new_wire(F128::new(next_st_in, 0));
        let chain_flags_w = self.new_wire(F128::new(chain_flags, 0));
        let out4_w = self.emit_pair_pack(next_st_in_w, chain_flags_w);

        let row = self.golomb_step_rows.len();
        self.golomb_step_rows.push(GolombStepRowData {
            w0: w0v,
            w1: w1v,
            bit_pos,
            q_acc,
            is_active,
            acc_l2_in,
        });
        self.bind_gate(win_w, TableKind::GolombStep, row, 0);
        self.bind_gate(in1_w, TableKind::GolombStep, row, 1);
        self.bind_gate(out2_w, TableKind::GolombStep, row, 2);
        self.bind_gate(st_out_w, TableKind::GolombStep, row, 3);
        self.bind_gate(out4_w, TableKind::GolombStep, row, 4);
        (z_w, acc_l2_out_w, st_out_w, next_st_in_w, chain_flags_w)
    }

    pub(crate) fn emit_select256(
        &mut self,
        cond: WireId,
        a: [WireId; 2],
        b: [WireId; 2],
    ) -> [WireId; 2] {
        let cv = Self::u64_wire_val(&self.wires[cond.0 as usize]);
        let cond_b = (cv & 1) != 0;
        let a0 = self.wires[a[0].0 as usize].val;
        let a1 = self.wires[a[1].0 as usize].val;
        let b0 = self.wires[b[0].0 as usize].val;
        let b1 = self.wires[b[1].0 as usize].val;
        let o0 = if cond_b { a0 } else { b0 };
        let o1 = if cond_b { a1 } else { b1 };
        let row = self.select256_rows.len();
        self.select256_rows.push(Select256RowData {
            cond: cond_b,
            a0,
            a1,
            b0,
            b1,
        });
        let w0 = self.new_wire(o0);
        let w1 = self.new_wire(o1);
        self.bind_gate(cond, TableKind::Select256, row, 0);
        self.bind_gate(a[0], TableKind::Select256, row, 1);
        self.bind_gate(a[1], TableKind::Select256, row, 2);
        self.bind_gate(b[0], TableKind::Select256, row, 3);
        self.bind_gate(b[1], TableKind::Select256, row, 4);
        self.bind_gate(w0, TableKind::Select256, row, 5);
        self.bind_gate(w1, TableKind::Select256, row, 6);
        [w0, w1]
    }

    pub(crate) fn emit_sparse_to_dense64(
        &mut self,
        pos_words: [WireId; 4],
        signs_active_w: WireId,
        pm2_blk_w: WireId,
    ) -> ([WireId; 64], [WireId; 4]) {
        let mut pos_u64 = [0u64; 8];
        for i in 0..4 {
            let v = self.wires[pos_words[i].0 as usize].val;
            pos_u64[2 * i] = v.lo;
            pos_u64[2 * i + 1] = v.hi;
        }
        let sa = self.wires[signs_active_w.0 as usize].val;
        let pb = self.wires[pm2_blk_w.0 as usize].val;
        let signs = sa.lo;
        let active_mask = sa.hi;
        let pm2_mask = pb.lo;
        let block_idx = (pb.hi & 3) as u8;
        let (dense, sel) =
            SparseToDense64Table::advice_with_sel(pos_u64, signs, active_mask, pm2_mask, block_idx);

        let row = self.sparse_to_dense64_rows.len();
        self.sparse_to_dense64_rows.push(SparseToDense64RowData {
            pos_u64,
            signs,
            active_mask,
            pm2_mask,
            block_idx,
        });
        for i in 0..4 {
            self.bind_gate(pos_words[i], TableKind::SparseToDense64, row, i);
        }
        self.bind_gate(signs_active_w, TableKind::SparseToDense64, row, 4);
        self.bind_gate(pm2_blk_w, TableKind::SparseToDense64, row, 5);
        let dense_w = std::array::from_fn(|j| {
            let w = self.new_wire(F128::new(dense[j], 0));
            self.bind_gate(
                w,
                TableKind::SparseToDense64,
                row,
                SparseToDense64Table::OUT_WORD_START + j,
            );
            w
        });
        let sel_w = std::array::from_fn(|k| {
            let w = self.new_wire(sel[k]);
            self.bind_gate(
                w,
                TableKind::SparseToDense64,
                row,
                SparseToDense64Table::SEL_WORD_START + k,
            );
            w
        });
        (dense_w, sel_w)
    }

    #[inline]
    pub(crate) fn const_f128(&self, w: WireId) -> Option<F128> {
        let idx = w.0 as usize;
        if self.is_shared_const[idx] {
            Some(self.wires[idx].val)
        } else {
            None
        }
    }

    /// General GF(2^128) addition (`a + b = a ^ b`) with constant folding.
    pub(crate) fn emit_f128_add(&mut self, a: WireId, b: WireId) -> WireId {
        match (self.const_f128(a), self.const_f128(b)) {
            (Some(av), Some(bv)) => return self.pub_const(av + bv),
            (Some(av), _) if av.is_zero() => return b,
            (_, Some(bv)) if bv.is_zero() => return a,
            _ => {}
        }
        self.emit_xor(a, b)
    }

    /// General GF(2^128) FMA `out = a * b + c` via `F128TowerMulTable` (with constant folding).
    pub(crate) fn emit_f128_fma(&mut self, a: WireId, b: WireId, c: WireId) -> WireId {
        match (self.const_f128(a), self.const_f128(b), self.const_f128(c)) {
            (Some(av), Some(bv), Some(cv)) => return self.pub_const(av * bv + cv),
            (Some(av), _, _) if av.is_zero() => return c,
            (_, Some(bv), _) if bv.is_zero() => return c,
            (Some(av), _, _) if av == F128::ONE => return self.emit_f128_add(b, c),
            (_, Some(bv), _) if bv == F128::ONE => return self.emit_f128_add(a, c),
            _ => {}
        }
        let av = self.wires[a.0 as usize].val;
        let bv = self.wires[b.0 as usize].val;
        let cv = self.wires[c.0 as usize].val;
        let out_v = F128TowerMulTable::eval_native(av, bv, cv);
        let row = self.f128_tower_mul_rows.len();
        self.f128_tower_mul_rows
            .push(F128TowerMulRowData { a: av, b: bv, c: cv });
        let out = self.new_wire(out_v);
        self.bind_gate(a, TableKind::F128TowerMul, row, 0);
        self.bind_gate(b, TableKind::F128TowerMul, row, 1);
        self.bind_gate(c, TableKind::F128TowerMul, row, 2);
        self.bind_gate(out, TableKind::F128TowerMul, row, 3);
        out
    }

    /// General GF(2^128) multiplication `out = a * b` via `F128TowerMulTable`.
    pub(crate) fn emit_f128_mul(&mut self, a: WireId, b: WireId) -> WireId {
        let zero = self.pub_const(F128::ZERO);
        self.emit_f128_fma(a, b, zero)
    }

    /// Register a shared `xi_pows[0..128]` precomp table for `F128LiftEval`.
    pub(crate) fn register_f128_lift_precomp(&mut self, xi_pow_wires: &[WireId; 128]) -> u32 {
        let mut xi_pows = [[0u64; 2]; 128];
        for b in 0..128 {
            let v = self.wires[xi_pow_wires[b].0 as usize].val;
            xi_pows[b] = [v.lo, v.hi];
        }
        let idx = self.f128_lift_eval_precomps.len() as u32;
        self.f128_lift_eval_precomps
            .push(F128LiftEvalPrecomp { xi_pows });
        idx
    }

    /// Packed-wire 3-chunk binary-to-prime lift: `out = sum_{b=0}^{127} bit_b(e) * xi_pow_wires[b] (mod p)` in F_{p^2}.
    pub(crate) fn emit_f128_lift_eval(
        &mut self,
        e: WireId,
        xi_pow_wires: &[WireId; 128],
        precomp_idx: u32,
    ) -> WireId {
        let ev = self.wires[e.0 as usize].val;
        let xi_pows = &self.f128_lift_eval_precomps[precomp_idx as usize].xi_pows;
        let (_, out_pair) = F128LiftEvalTable::advice(ev, xi_pows);
        let row = self.f128_lift_eval_rows.len();
        self.f128_lift_eval_rows.push(F128LiftEvalRowData {
            e: ev,
            precomp: precomp_idx,
        });
        self.bind_gate(e, TableKind::F128LiftEval, row, 0);
        for b in 0..128 {
            self.bind_gate(
                xi_pow_wires[b],
                TableKind::F128LiftEval,
                row,
                F128LiftEvalTable::XI_POW_START + b,
            );
        }
        let out = self.new_wire(F128::new(out_pair[0], out_pair[1]));
        self.bind_gate(out, TableKind::F128LiftEval, row, F128LiftEvalTable::OUT_WORD);
        out
    }

    /// Enforces canonical `c_j < p` on 32 lift coefficient wires and packs their 32 LSB parity bits.
    pub(crate) fn emit_lift_coeff_check32(
        &mut self,
        coeff_wires: &[WireId; LiftCoeffCheck32Table::NUM_COEFFS],
    ) -> WireId {
        let mut coeffs = [0u64; LiftCoeffCheck32Table::NUM_COEFFS];
        for j in 0..LiftCoeffCheck32Table::NUM_COEFFS {
            let v = self.wires[coeff_wires[j].0 as usize].val;
            if v.hi != 0 || v.lo >= crate::tables::FP64_MODULUS {
                self.record_violation(format!(
                    "lift coeff {j} non-canonical: lo={} hi={}",
                    v.lo, v.hi
                ));
            }
            coeffs[j] = v.lo;
        }
        let lsb32 = LiftCoeffCheck32Table::pack_lsbs(&coeffs);
        let row = self.lift_coeff_check32_rows.len();
        self.lift_coeff_check32_rows
            .push(LiftCoeffCheck32RowData { coeffs });
        for (j, &cw) in coeff_wires.iter().enumerate() {
            self.bind_gate(cw, TableKind::LiftCoeffCheck32, row, j);
        }
        let out = self.new_wire(lsb32);
        self.bind_gate(
            out,
            TableKind::LiftCoeffCheck32,
            row,
            LiftCoeffCheck32Table::OUT_WORD,
        );
        out
    }

    /// Registers a shared 64-weight vector (packed as 32 `F128(w[2k], w[2k+1])` wires) for `FastBoolTernary64`.
    pub(crate) fn register_fast_bool_ternary64_weights(
        &mut self,
        w_pair_wires: &[WireId; 32],
    ) -> u32 {
        let mut weights = [0u64; 64];
        for k in 0..32 {
            let v = self.wires[w_pair_wires[k].0 as usize].val;
            weights[2 * k] = v.lo;
            weights[2 * k + 1] = v.hi;
        }
        let idx = self.fast_bool_ternary64_weights.len() as u32;
        self.fast_bool_ternary64_weights.push(weights);
        idx
    }

    /// Emits one `FastBoolTernary64` row updating 4 packed `Fp64` channel accumulators (`[F128; 2]`)
    /// from 4 `F128` BLAKE3 selector words (`64` bytes) and 32 packed `F128` weight pairs (`64` `u64`s).
    pub(crate) fn emit_fast_bool_ternary64(
        &mut self,
        sel_wires: &[WireId; 4],
        w_pair_wires: &[WireId; 32],
        weights_idx: u32,
        acc_in_wires: &[WireId; 2],
    ) -> [WireId; 2] {
        let sel: [F128; 4] = std::array::from_fn(|i| self.wires[sel_wires[i].0 as usize].val);
        let a0 = self.wires[acc_in_wires[0].0 as usize].val;
        let a1 = self.wires[acc_in_wires[1].0 as usize].val;
        let acc_in = [a0.lo, a0.hi, a1.lo, a1.hi];
        let weights = &self.fast_bool_ternary64_weights[weights_idx as usize];
        let (_, acc_out) = FastBoolTernary64Table::advice(&sel, weights, &acc_in);

        let row = self.fast_bool_ternary64_rows.len();
        self.fast_bool_ternary64_rows.push(FastBoolTernary64RowData {
            sel,
            weights_idx,
            acc_in,
        });
        for i in 0..4 {
            self.bind_gate(sel_wires[i], TableKind::FastBoolTernary64, row, FastBoolTernary64Table::SEL_START + i);
        }
        for k in 0..32 {
            self.bind_gate(w_pair_wires[k], TableKind::FastBoolTernary64, row, FastBoolTernary64Table::WEIGHTS_START + k);
        }
        self.bind_gate(acc_in_wires[0], TableKind::FastBoolTernary64, row, FastBoolTernary64Table::ACC_IN_START);
        self.bind_gate(acc_in_wires[1], TableKind::FastBoolTernary64, row, FastBoolTernary64Table::ACC_IN_START + 1);
        let o0 = self.new_wire(F128::new(acc_out[0], acc_out[1]));
        let o1 = self.new_wire(F128::new(acc_out[2], acc_out[3]));
        self.bind_gate(o0, TableKind::FastBoolTernary64, row, FastBoolTernary64Table::ACC_OUT_START);
        self.bind_gate(o1, TableKind::FastBoolTernary64, row, FastBoolTernary64Table::ACC_OUT_START + 1);
        [o0, o1]
    }

    /// Emits one `FactLookup256` row returning `(x! mod p, if x==0 {0} else {((x-1)!)^{-1} mod p})`
    /// and constraining `x < 256` (bits 8..128 == 0).
    pub(crate) fn emit_fact_lookup256(&mut self, x_wire: WireId) -> (WireId, WireId) {
        let xv = self.wires[x_wire.0 as usize].val;
        self.soft_assert(xv.hi == 0 && xv.lo < 256, || {
            format!("FactLookup256 input out of range [0, 256): {xv:?}")
        });
        let x_u8 = (xv.lo & 0xFF) as u8;
        let (f_val, inv_val) = FactLookup256Table::eval(x_u8);
        let row = self.fact_lookup256_rows.len();
        self.fact_lookup256_rows.push(x_u8);
        self.bind_gate(x_wire, TableKind::FactLookup256, row, 0);
        let f_w = self.new_wire(F128::new(f_val, 0));
        let inv_w = self.new_wire(F128::new(inv_val, 0));
        self.bind_gate(f_w, TableKind::FactLookup256, row, 1);
        self.bind_gate(inv_w, TableKind::FactLookup256, row, 2);
        (f_w, inv_w)
    }

    /// Current row counts per `TableKind` (index = `TableKind as usize`).
    pub(crate) fn row_counts(&self) -> [usize; NUM_TABLE_KINDS] {
        [
            self.blake3_rows.len(),
            self.ternary_rows.len(),
            self.slot_pack_rows.len(),
            self.slot_dot_rows.len(),
            self.tail_dot_rows.len(),
            self.ext2_fold_rows.len(),
            self.weight_crt_rows.len(),
            self.pack_4x29_rows.len(),
            self.mul_rows.len(),
            self.add_sub_rows.len(),
            self.keccak_rows.len(),
            self.xor_rows.len(),
            self.pair_pack_rows.len(),
            self.word_check_rows.len(),
            self.golomb_step_rows.len(),
            self.ext2_mul_rows.len(),
            self.add_sub2_rows.len(),
            self.mul2_rows.len(),
            self.select256_rows.len(),
            self.sparse_to_dense64_rows.len(),
            self.f128_tower_mul_rows.len(),
            self.f128_lift_eval_rows.len(),
            self.lift_coeff_check32_rows.len(),
            self.fast_bool_ternary64_rows.len(),
            self.fact_lookup256_rows.len(),
        ]
    }

    /// Size profiler (enabled with `PQ_PROFILE=1`): prints dense words added since the last call.
    pub(crate) fn profile(&mut self, label: &str) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var_os("PQ_PROFILE").is_some()) {
            return;
        }
        let dt_ms = if let Some(ref mut t) = self.profile_t {
            t.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        static BITS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
        let bits = BITS.get_or_init(|| {
            PqTables::new()
                .raw_table_types()
                .iter()
                .map(|t| t.useful_bits.div_ceil(128))
                .collect()
        });
        let now = self.row_counts();
        let mut total = 0usize;
        let mut parts = Vec::new();
        for k in TableKind::ALL {
            let d = now[k as usize] - self.profile_last[k as usize];
            if d > 0 {
                let w = d * bits[k as usize];
                total += w;
                parts.push((w, format!("{}:{}r/{:.1}Mw", k.name(), d, w as f64 / 1e6)));
            }
        }
        parts.sort_by(|a, b| b.0.cmp(&a.0));
        let s: Vec<String> = parts.into_iter().map(|p| p.1).collect();
        eprintln!(
            "[PQ_PROFILE] {label:<40} {dt_ms:7.1}ms +{:.2}M words  {}",
            total as f64 / 1e6,
            s.join(" ")
        );
        self.profile_last = now;
        if let Some(ref mut t) = self.profile_t {
            *t = std::time::Instant::now();
        }
    }

    pub(crate) fn finish(mut self, num_slots: usize, mut extra_slot_dot_chunks: Vec<SlotDotChunkPrecomp>) -> PqTrace {
        let mut all_chunks = std::mem::take(&mut self.slot_dot_chunks);
        all_chunks.append(&mut extra_slot_dot_chunks);
        let (wire_values, wire_classes) = if self.record_wiring {
            let n_wires = self.wires.len();
            for i in 0..n_wires {
                let root = self.uf_find(i as u32) as usize;
                if root != i {
                    let cells = std::mem::take(&mut self.wires[i].cells);
                    self.wires[root].cells.extend(cells);
                }
            }
            let vals: Vec<F128> = self.wires.iter().map(|w| w.val).collect();
            let classes: Vec<Vec<CellRef>> = self.wires.into_iter().map(|w| w.cells).collect();
            (vals, classes)
        } else {
            (Vec::new(), Vec::new())
        };
        PqTrace {
            num_slots,
            blake3_rows: self.blake3_rows,
            ternary_rows: self.ternary_rows,
            slot_pack_rows: self.slot_pack_rows,
            slot_dot_rows: self.slot_dot_rows,
            slot_dot_chunks: all_chunks,
            tail_dot_rows: self.tail_dot_rows,
            ext2_fold_rows: self.ext2_fold_rows,
            ext2_mul_rows: self.ext2_mul_rows,
            weight_crt_rows: self.weight_crt_rows,
            pack_4x29_rows: self.pack_4x29_rows,
            mul_rows: self.mul_rows,
            mul2_rows: self.mul2_rows,
            add_sub_rows: self.add_sub_rows,
            add_sub2_rows: self.add_sub2_rows,
            keccak_rows: self.keccak_rows,
            xor_rows: self.xor_rows,
            pair_pack_rows: self.pair_pack_rows,
            word_check_rows: self.word_check_rows,
            golomb_step_rows: self.golomb_step_rows,
            select256_rows: self.select256_rows,
            sparse_to_dense64_rows: self.sparse_to_dense64_rows,
            f128_tower_mul_rows: self.f128_tower_mul_rows,
            f128_lift_eval_rows: self.f128_lift_eval_rows,
            f128_lift_eval_precomps: self.f128_lift_eval_precomps,
            lift_coeff_check32_rows: self.lift_coeff_check32_rows,
            fast_bool_ternary64_rows: self.fast_bool_ternary64_rows,
            fast_bool_ternary64_weights: self.fast_bool_ternary64_weights,
            fact_lookup256_rows: self.fact_lookup256_rows,
            fixed_public: self.fixed_public,
            public_values: self.public_values,
            wire_classes,
            wire_values,
            terminal_equations: self.terminal_equations,
            violations: self.violations,
            first_violation: self.first_violation,
            v2_pub_bindings: None,
        }
    }
}

static GLOBAL_WEIGHT_CRT: std::sync::OnceLock<WeightCrtTable> = std::sync::OnceLock::new();

/// Trace-builder operating mode.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BuildMode {
    /// Honest prover: every value-level check must hold (panics otherwise).
    Honest,
    /// Malicious-prover simulation (fault injection): the circuit structure is emitted exactly as
    /// in `Honest`, value mismatches are only counted. The resulting proof MUST be rejected.
    Lenient,
    /// Verifier-side circuit rebuild from PUBLIC data only (Stage-A public inputs + Stage-A proof
    /// transcript + batch digest `D`); private slot witnesses are replaced by a fixed dummy slot.
    VerifierShape,
}

// ---------------------------------------------------------------------------
// v1.1 WBIND: batch digest `D` binding Stage-B's slot witness `W'` into the Stage-A transcript.
// ---------------------------------------------------------------------------

/// Domain tag of the batch digest `D` (PROTOCOL_CONTRACT §5, v1.1: WBIND).
pub const DOMAIN_WBIND: &[u8; 17] = b"FLUXE-PQ-WBIND-V1";

const WBIND_COUNTER: u64 = 0;
const WBIND_BLOCK_LEN: u32 = 64;
const WBIND_FLAGS: u32 = 0;

fn bytes64_to_u32x16(b: &[u8; 64]) -> [u32; 16] {
    std::array::from_fn(|k| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))
}

/// Domain-tag first block of the `D` chain: `"FLUXE-PQ-WBIND-V1" || 0^7 || N (u64 LE) || 0^32`.
pub fn wbind_tag_block(n: usize) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[..DOMAIN_WBIND.len()].copy_from_slice(DOMAIN_WBIND);
    b[24..32].copy_from_slice(&(n as u64).to_le_bytes());
    b
}

/// Slot header word (`W'[i][0]`).
pub fn slot_header_word(slot: &SlotInput) -> u64 {
    (slot.slot_valid as u64) | ((slot.is_dummy_noop as u64) << 1) | ((slot.version as u64) << 2)
}

/// Native batch digest `D` (32 bytes) over the Stage-B slot witness `W'`:
/// fixed-length Merkle–Damgård chain of `BLAKE3` compressions (ctr = 0, len = 64, flags = 0)
/// starting from the `BLAKE3` IV over `1 + N + N/8` blocks:
///   1. domain-tag block [`wbind_tag_block`],
///   2. per slot `i`: `h_fs_i (32 B) || z_digest_i (32 B)`,
///   3. per 8 slots: the 8 header words (`u64` LE).
/// `D` is the final chaining value.
pub fn compute_batch_digest(slots: &[SlotInput]) -> [u8; 32] {
    let n = slots.len();
    assert!(n.is_power_of_two() && n >= 8, "batch size must be a power of two >= 8");
    let mut cv = hash::BLAKE3_IV;
    let step = |cv: &mut [u32; 8], block: &[u8; 64]| {
        let out = blake3_compress(cv, &bytes64_to_u32x16(block), WBIND_COUNTER, WBIND_BLOCK_LEN, WBIND_FLAGS);
        cv.copy_from_slice(&out[0..8]);
    };
    step(&mut cv, &wbind_tag_block(n));
    let h_fs: Vec<[u8; 32]> = {
        use rayon::prelude::*;
        slots
            .par_iter()
            .map(|s| compute_fs_hash(&s.pub_inputs, &s.h_lat))
            .collect()
    };
    for (s, h) in slots.iter().zip(&h_fs) {
        let mut block = [0u8; 64];
        block[..32].copy_from_slice(h);
        block[32..].copy_from_slice(&s.z_digest);
        step(&mut cv, &block);
    }
    for chunk in slots.chunks(8) {
        let mut block = [0u8; 64];
        for (t, s) in chunk.iter().enumerate() {
            block[8 * t..8 * t + 8].copy_from_slice(&slot_header_word(s).to_le_bytes());
        }
        step(&mut cv, &block);
    }
    let mut out = [0u8; 32];
    for (k, w) in cv.iter().enumerate() {
        out[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Fast batch digest `D` reusing precomputed `ClientSlotWitness::h_fs` (skips 7*N redundant
/// BLAKE3 compressions on the per-batch critical path).
pub fn compute_batch_digest_from_client_slots(
    slots: &[fluxe_batch_statement::witness::ClientSlotWitness],
) -> [u8; 32] {
    let n = slots.len();
    assert!(n.is_power_of_two() && n >= 8, "batch size must be a power of two >= 8");
    let mut cv = hash::BLAKE3_IV;
    let step = |cv: &mut [u32; 8], block: &[u8; 64]| {
        let out = blake3_compress(
            cv,
            &bytes64_to_u32x16(block),
            WBIND_COUNTER,
            WBIND_BLOCK_LEN,
            WBIND_FLAGS,
        );
        cv.copy_from_slice(&out[0..8]);
    };
    step(&mut cv, &wbind_tag_block(n));
    for s in slots {
        let mut block = [0u8; 64];
        block[..32].copy_from_slice(&s.h_fs);
        block[32..].copy_from_slice(&s.z_digest);
        step(&mut cv, &block);
    }
    for chunk in slots.chunks(8) {
        let mut block = [0u8; 64];
        for (t, s) in chunk.iter().enumerate() {
            let hdr = 1u64 | ((s.is_dummy_noop as u64) << 1) | ((pq_wire::PROTOCOL_VERSION as u64) << 2);
            block[8 * t..8 * t + 8].copy_from_slice(&hdr.to_le_bytes());
        }
        step(&mut cv, &block);
    }
    let mut out = [0u8; 32];
    for (k, w) in cv.iter().enumerate() {
        out[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Stage-A transcript session binding `D`: `"FLUXE-PQ-WBIND-V1" || N (u64 LE) || D` (57 bytes).
pub fn stage_a_session(n: usize, batch_digest: &[u8; 32]) -> Vec<u8> {
    let mut s = Vec::with_capacity(DOMAIN_WBIND.len() + 8 + 32);
    s.extend_from_slice(DOMAIN_WBIND);
    s.extend_from_slice(&(n as u64).to_le_bytes());
    s.extend_from_slice(batch_digest);
    s
}

/// Converts a `pq-wire` slot (Stage-A `W_w` source of truth) into the Stage-B `SlotInput`.
pub fn slot_from_w_words(words: &[u64; crate::coupling::WORDS_PER_SLOT]) -> SlotInput {
    SlotInput::unpack_words(words).expect("Stage-A W_w slot must unpack canonically")
}

/// Canonical dummy private slot used by the verifier-side circuit rebuild
/// (`BuildMode::VerifierShape`); its values never influence the circuit structure.
pub fn verifier_dummy_slot() -> SlotInput {
    let h_lat = [0u8; crate::coupling::H_LAT_BYTES];
    SlotInput::dummy_noop(h_lat, [0u8; 32])
}

/// Public Stage-B statement. Everything the outer verifier needs to rebuild the circuit and the
/// public-value vector, without any prover-supplied circuit, `ζ`, or public values.
pub struct StageBStatement<'a> {
    /// Client/batch public matrices (`A_cm`, seed) used by the Stage-A batch statement.
    pub matrices: &'a BatchPublicMatrices,
    /// Pinned Akita verifier setup (`fluxe_fp64_n65536.aks` schedule + setup seed).
    pub verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    /// Stage-A public inputs (Akita commitment, `n_slots`, `nv`, `bz_sq`, `(ŷ1, ŷ2)`, ...).
    pub stage_a_pub: &'a StageAPublicInputs,
    /// Stage-A proof transcript. Read by the in-circuit verifier as WITNESS wires; the verifier
    /// uses it only to rebuild the (value-independent) circuit shape.
    pub stage_a_proof: &'a StageAProof,
    /// v1.1 WBIND batch digest `D` of the slot witness (public).
    pub batch_digest: [u8; 32],
}

pub fn build_stage_b_trace(slots: &[SlotInput], st: &StageBStatement<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_trace_inner(wcrt, slots, st, mode, true)
}

/// Per-batch fast witness-only Stage-B trace builder (skips wire-class/union-find construction
/// and runs the `N`-slot FS/Ternary/SlotPack/SlotDot/TailDot loop + `Fp64Ext2Fold` slot tree
/// in parallel with Rayon). Produces bit-identical table rows and `public_values` to
/// [`build_stage_b_trace`], ready to pass directly into `prove_cpu_with_shape` or
/// `StageBGpuSession::prove_trace`.
pub fn build_stage_b_witness_only(
    slots: &[SlotInput],
    st: &StageBStatement<'_>,
    mode: BuildMode,
) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_trace_inner(wcrt, slots, st, mode, false)
}

/// Verifier-side circuit + public-value rebuild from the public statement only.
pub fn build_stage_b_verifier_trace(st: &StageBStatement<'_>) -> PqTrace {
    let n = st.stage_a_pub.n_slots;
    let slots = vec![verifier_dummy_slot(); n];
    build_stage_b_trace(&slots, st, BuildMode::VerifierShape)
}

pub fn build_stage_b_trace_with_wcrt(
    wcrt: &WeightCrtTable,
    slots: &[SlotInput],
    st: &StageBStatement<'_>,
    mode: BuildMode,
) -> PqTrace {
    build_stage_b_trace_inner(wcrt, slots, st, mode, true)
}

fn build_stage_b_trace_inner(
    wcrt: &WeightCrtTable,
    slots: &[SlotInput],
    st: &StageBStatement<'_>,
    mode: BuildMode,
    record_wiring: bool,
) -> PqTrace {
    let pa = st.stage_a_pub;
    let n = slots.len();
    assert!(n.is_power_of_two() && n >= 8);
    assert_eq!(pa.n_slots, n, "statement n_slots != number of slots");
    let log_n = n.trailing_zeros() as usize;

    let mut tb = if record_wiring {
        TraceBuilder::new_with_mode(wcrt, mode)
    } else {
        let mut tb = TraceBuilder::new_witness_only(wcrt, mode);
        if n >= 1024 {
            tb.slot_dot_rows.reserve(90_000);
            tb.slot_dot_chunks.reserve(45_000);
            tb.fast_bool_ternary64_rows.reserve(220_000);
            tb.blake3_rows.reserve(120_000);
            tb.ext2_mul_rows.reserve(700_000);
        }
        tb
    };

    // ---- Public inputs (all derived from the public statement) ----
    let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        tb.pub_input(F128::new(
            u64::from_le_bytes(st.matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    let y1_pub = CircuitExt2::from_public(&mut tb, pq_to_ext2(pa.hat_w_1));
    let y2_pub = CircuitExt2::from_public(&mut tb, pq_to_ext2(pa.hat_w_2));
    let d = &st.batch_digest;
    let d_pub = [
        tb.pub_input(F128::new(
            u64::from_le_bytes(d[0..8].try_into().unwrap()),
            u64::from_le_bytes(d[8..16].try_into().unwrap()),
        )),
        tb.pub_input(F128::new(
            u64::from_le_bytes(d[16..24].try_into().unwrap()),
            u64::from_le_bytes(d[24..32].try_into().unwrap()),
        )),
    ];

    // In-circuit Stage-A Keccak transcript, initialised with the WBIND session (binds `d_pub`
    // directly as public input wires rather than batch-specific `pub_const`s).
    let mut ks = KeccakSpongeCircuit::new_standalone_verifier_with_wbind(&mut tb, n, d_pub);

    // ζ witness wires (constrained == in-circuit derived ζ by the Stage-A verifier below).
    let to_ext = |z: &pq_ring::Fp64Ext2| pq_to_ext2(*z);
    let z1_c: Vec<CircuitExt2> = pa.zeta_1.iter().map(|z| CircuitExt2::from_witness(&mut tb, to_ext(z))).collect();
    let z2_c: Vec<CircuitExt2> = pa.zeta_2.iter().map(|z| CircuitExt2::from_witness(&mut tb, to_ext(z))).collect();
    assert!(z1_c.len() >= 7 + log_n && z2_c.len() >= 7 + log_n);
    let z1_wires: Vec<[WireId; 2]> = z1_c.iter().map(|z| [z.c0, z.c1]).collect();
    let z2_wires: Vec<[WireId; 2]> = z2_c.iter().map(|z| [z.c0, z.c1]).collect();
    let zeta_1: Vec<Fp64Ext2> = pa.zeta_1.iter().map(to_ext).collect();
    let zeta_2: Vec<Fp64Ext2> = pa.zeta_2.iter().map(to_ext).collect();

    let zero_w = tb.pub_const(F128::ZERO);
    let one_w = tb.pub_const(F128::ONE);

    // Precompute eq_word_1[0..128], eq_word_2[0..128] in F_{p^2} via 1-mul binary tree over word vars [0..7]
    let compute_eq_word_wires = |tb: &mut TraceBuilder<'_>, z_vars: &[[WireId; 2]]| -> Vec<[WireId; 2]> {
        let mut cur = vec![[one_w, zero_w]];
        for &r in z_vars {
            let mut next = vec![[zero_w, zero_w]; cur.len() * 2];
            let half = cur.len();
            for j in 0..half {
                let hi = tb.emit_ext2_mul(cur[j], r);
                next[j + half] = hi;
                next[j] = tb.emit_ext2_sub(cur[j], hi);
            }
            cur = next;
        }
        cur
    };
    let eq_word_1 = compute_eq_word_wires(&mut tb, &z1_wires[0..7]);
    let eq_word_2 = compute_eq_word_wires(&mut tb, &z2_wires[0..7]);

    let iv_0 = tb.pub_const(F128::new(
        (hash::BLAKE3_IV[0] as u64) | ((hash::BLAKE3_IV[1] as u64) << 32),
        (hash::BLAKE3_IV[2] as u64) | ((hash::BLAKE3_IV[3] as u64) << 32),
    ));
    let iv_1 = tb.pub_const(F128::new(
        (hash::BLAKE3_IV[4] as u64) | ((hash::BLAKE3_IV[5] as u64) << 32),
        (hash::BLAKE3_IV[6] as u64) | ((hash::BLAKE3_IV[7] as u64) << 32),
    ));
    let domain_chal_w = tb.pub_const(F128::new(
        u64::from_le_bytes(DOMAIN_CHAL[0..8].try_into().unwrap()),
        u64::from_le_bytes(DOMAIN_CHAL[8..16].try_into().unwrap()),
    ));

    // WBIND chain: domain-tag block.
    let tag = wbind_tag_block(n);
    let tag_words: [WireId; 4] = std::array::from_fn(|j| {
        tb.pub_const(F128::new(
            u64::from_le_bytes(tag[16 * j..16 * j + 8].try_into().unwrap()),
            u64::from_le_bytes(tag[16 * j + 8..16 * j + 16].try_into().unwrap()),
        ))
    });
    let (mut chain_cv, _) =
        tb.emit_blake3_block([iv_0, iv_1], tag_words, WBIND_COUNTER, WBIND_BLOCK_LEN, WBIND_FLAGS);

    // Precompute CRT & 4x29 weight/bias wires across the 2 chunks (30 full 62-bit words each) + 5 tail words.
    let native_eq1 = crate::coupling::eval_eq_word(&zeta_1[0..7].try_into().unwrap());
    let native_eq2 = crate::coupling::eval_eq_word(&zeta_2[0..7].try_into().unwrap());

    let mut chunk_wgt_crt_wires = [[[WireId(0); Fp64SlotDotTable::M_WORDS]; 4]; 2];
    let mut chunk_wgt_mod29_wires = [[WireId(0); Fp64SlotDotTable::M_WORDS]; 2];
    let mut chunk_bias_crt_wires = [[WireId(0); 4]; 2];
    let mut chunk_bias_mod29_wires = [WireId(0); 2];

    let chunk_precomp: [SlotDotChunkPrecomp; 2] = std::array::from_fn(|chunk| {
        let mut w1 = [[0u64; 2]; Fp64SlotDotTable::M_WORDS];
        let mut w2 = [[0u64; 2]; Fp64SlotDotTable::M_WORDS];
        let mut wgt_crt = [[[0u128; 2]; Fp64SlotDotTable::M_WORDS]; 2];
        let mut wgt_mod29 = [0u128; Fp64SlotDotTable::M_WORDS];

        for m in 0..Fp64SlotDotTable::M_WORDS {
            let k = SlotPack62Table::FULL_WORD_INDICES[chunk * Fp64SlotDotTable::M_WORDS + m];
            w1[m] = native_eq1[k].as_pair();
            w2[m] = native_eq2[k].as_pair();
            let coords = [
                eq_word_1[k][0],
                eq_word_1[k][1],
                eq_word_2[k][0],
                eq_word_2[k][1],
            ];
            for (r, &cw) in coords.iter().enumerate() {
                chunk_wgt_crt_wires[chunk][r][m] = tb.emit_weight_crt(cw);
            }
            wgt_crt[0][m] = [wcrt.eval_crt_109(w1[m][0]), wcrt.eval_crt_109(w1[m][1])];
            wgt_crt[1][m] = [wcrt.eval_crt_109(w2[m][0]), wcrt.eval_crt_109(w2[m][1])];
            chunk_wgt_mod29_wires[chunk][m] = tb.emit_pack_4x29(coords);
            wgt_mod29[m] = Fp64SlotDotTable::pack_4x29([w1[m][0], w1[m][1], w2[m][0], w2[m][1]]);
        }

        let bias = Fp64SlotDotTable::compute_bias(&w1, &w2);
        let mut b_acc = [zero_w; 4];
        for r in 0..4 {
            for m in 0..15 {
                let k0 = SlotPack62Table::FULL_WORD_INDICES[chunk * Fp64SlotDotTable::M_WORDS + 2 * m];
                let k1 = SlotPack62Table::FULL_WORD_INDICES[chunk * Fp64SlotDotTable::M_WORDS + 2 * m + 1];
                let coord = r % 2;
                let u = if r < 2 { eq_word_1[k0][coord] } else { eq_word_2[k0][coord] };
                let v = if r < 2 { eq_word_1[k1][coord] } else { eq_word_2[k1][coord] };
                let prod = tb.emit_mul(u, v);
                b_acc[r] = tb.emit_add_sub(b_acc[r], prod, false);
            }
            chunk_bias_crt_wires[chunk][r] = tb.emit_weight_crt(b_acc[r]);
        }
        chunk_bias_mod29_wires[chunk] = tb.emit_pack_4x29(b_acc);
        let bias_crt = std::array::from_fn(|r| wcrt.eval_crt_109(bias[r]));
        let bias_mod29 = Fp64SlotDotTable::pack_4x29(bias);

        SlotDotChunkPrecomp {
            w1,
            w2,
            bias,
            wgt_crt,
            bias_crt,
            wgt_mod29,
            bias_mod29,
        }
    });
    debug_assert!(tb.slot_dot_chunks.is_empty());
    tb.slot_dot_chunks.extend_from_slice(&chunk_precomp);

    let tail_w1_nat: [[u64; 2]; 5] = std::array::from_fn(|t| {
        native_eq1[Fp64TailDotTable::TAIL_INDICES[t]].as_pair()
    });
    let tail_w2_nat: [[u64; 2]; 5] = std::array::from_fn(|t| {
        native_eq2[Fp64TailDotTable::TAIL_INDICES[t]].as_pair()
    });
    let tail_w1_wires: [WireId; 5] = std::array::from_fn(|t| {
        let k = Fp64TailDotTable::TAIL_INDICES[t];
        tb.emit_pair_pack(eq_word_1[k][0], eq_word_1[k][1])
    });
    let tail_w2_wires: [WireId; 5] = std::array::from_fn(|t| {
        let k = Fp64TailDotTable::TAIL_INDICES[t];
        tb.emit_pair_pack(eq_word_2[k][0], eq_word_2[k][1])
    });

    tb.profile("stage-B setup (eq words, weights, tag)");
    let mut slot_evals_1: Vec<WireId> = Vec::with_capacity(n);
    let mut slot_evals_2: Vec<WireId> = Vec::with_capacity(n);
    let mut header_wires: Vec<WireId> = Vec::with_capacity(n);

    // Per-slot client FS + Ternary + SlotPack62 + WBIND chain + Fp64SlotDot x 2 + Fp64TailDot x 1
    if !record_wiring {
        use rayon::prelude::*;
        // Intern the exact 5 unique `BLAKE3` params `pub_const`s in the exact same order as slot 0
        // of the sequential loop so `public_values` is 100% bit-for-bit identical!
        let _ = tb.pub_const(F128::new(0, 64u64 | (1u64 << 32)));
        let _ = tb.pub_const(F128::new(0, 64u64 | (0u64 << 32)));
        let _ = tb.pub_const(F128::new(0, 54u64 | ((2u64 | 8u64) << 32)));
        let _ = tb.pub_const(F128::new(0, 48u64 | ((1u64 | 2u64 | 8u64) << 32)));
        let _ = tb.pub_const(F128::new(1, 48u64 | ((1u64 | 2u64 | 8u64) << 32)));

        let dom_u32: [u32; 4] = std::array::from_fn(|k| {
            u32::from_le_bytes(DOMAIN_CHAL[4 * k..4 * k + 4].try_into().unwrap())
        });
        struct ParSlotOut {
            b3_9: [Blake3RowData; 9],
            h_fs_u32: [u32; 8],
            zd_u32: [u32; 8],
            ternary: TernaryRowData,
            slot_pack: SlotPackRowData,
            slot_dots: [SlotDotRowData; 2],
            tail_dot: TailDotRowData,
            eval1: F128,
            eval2: F128,
            hdr_val: u64,
        }
        let par_out: Vec<ParSlotOut> = slots
            .par_iter()
            .map(|slot| {
                let mut preimage448 = [0u8; 448];
                let pre438 = fs_preimage(&slot.pub_inputs, &slot.h_lat);
                preimage448[0..438].copy_from_slice(&pre438);
                let mut cv = hash::BLAKE3_IV;
                let mut b3_9: Vec<Blake3RowData> = Vec::with_capacity(9);
                for blk in 0..7usize {
                    let mut m_u32 = [0u32; 16];
                    for k in 0..16 {
                        let off = blk * 64 + k * 4;
                        m_u32[k] = u32::from_le_bytes(preimage448[off..off + 4].try_into().unwrap());
                    }
                    let block_len = if blk < 6 { 64 } else { 54 };
                    let flags = match blk {
                        0 => 1u32,
                        6 => 2u32 | 8,
                        _ => 0u32,
                    };
                    b3_9.push(Blake3RowData {
                        cv,
                        m: m_u32,
                        counter: 0,
                        block_len,
                        flags,
                    });
                    let out = blake3_compress(&cv, &m_u32, 0, block_len, flags);
                    cv.copy_from_slice(&out[0..8]);
                }
                let h_fs_u32 = cv;
                let mut xof_m = [0u32; 16];
                xof_m[0..4].copy_from_slice(&dom_u32);
                xof_m[4..12].copy_from_slice(&h_fs_u32);
                b3_9.push(Blake3RowData {
                    cv: hash::BLAKE3_IV,
                    m: xof_m,
                    counter: 0,
                    block_len: 48,
                    flags: 1 | 2 | 8,
                });
                b3_9.push(Blake3RowData {
                    cv: hash::BLAKE3_IV,
                    m: xof_m,
                    counter: 1,
                    block_len: 48,
                    flags: 1 | 2 | 8,
                });
                let xof0 = blake3_compress(&hash::BLAKE3_IV, &xof_m, 0, 48, 1 | 2 | 8);
                let xof1 = blake3_compress(&hash::BLAKE3_IV, &xof_m, 1, 48, 1 | 2 | 8);
                let mut xof_bytes = [0u8; 112];
                for k in 0..16 {
                    xof_bytes[4 * k..4 * k + 4].copy_from_slice(&xof0[k].to_le_bytes());
                }
                for k in 0..12 {
                    xof_bytes[64 + 4 * k..64 + 4 * k + 4].copy_from_slice(&xof1[k].to_le_bytes());
                }
                let hdr_val = slot_header_word(slot);
                let zd_u32: [u32; 8] = std::array::from_fn(|k| {
                    u32::from_le_bytes(slot.z_digest[4 * k..4 * k + 4].try_into().unwrap())
                });
                let slot_words = slot.pack_words().expect("valid canonical slot");
                let mut acc_nat = [[0u64; 2]; 2];
                let w0: [u64; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|m| {
                    slot_words[SlotPack62Table::FULL_WORD_INDICES[m]]
                });
                let (_, _, acc1) = Fp64SlotDotTable::advice(
                    &w0,
                    &chunk_precomp[0].w1,
                    &chunk_precomp[0].w2,
                    &acc_nat,
                );
                let dot0 = SlotDotRowData {
                    chunk: 0,
                    w: w0,
                    acc_in: acc_nat,
                };
                acc_nat = acc1;
                let w1: [u64; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|m| {
                    slot_words[SlotPack62Table::FULL_WORD_INDICES[Fp64SlotDotTable::M_WORDS + m]]
                });
                let (_, _, acc2) = Fp64SlotDotTable::advice(
                    &w1,
                    &chunk_precomp[1].w1,
                    &chunk_precomp[1].w2,
                    &acc_nat,
                );
                let dot1 = SlotDotRowData {
                    chunk: 1,
                    w: w1,
                    acc_in: acc_nat,
                };
                acc_nat = acc2;
                let tail_vals: [u64; 5] =
                    std::array::from_fn(|t| slot_words[Fp64TailDotTable::TAIL_INDICES[t]]);
                let (_, final_acc) =
                    Fp64TailDotTable::advice(tail_vals, &tail_w1_nat, &tail_w2_nat, &acc_nat);
                ParSlotOut {
                    b3_9: b3_9.try_into().unwrap(),
                    h_fs_u32,
                    zd_u32,
                    ternary: TernaryRowData { xof_bytes },
                    slot_pack: SlotPackRowData {
                        fs_preimage: preimage448,
                        header: hdr_val,
                        c_trits: slot.c_trits,
                        z_digest: slot.z_digest,
                    },
                    slot_dots: [dot0, dot1],
                    tail_dot: TailDotRowData {
                        w: tail_vals,
                        w1: tail_w1_nat,
                        w2: tail_w2_nat,
                        acc_in: acc_nat,
                    },
                    eval1: F128::new(final_acc[0][0], final_acc[0][1]),
                    eval2: F128::new(final_acc[1][0], final_acc[1][1]),
                    hdr_val,
                }
            })
            .collect();

        // Fast sequential WBIND chain + row append (exact same row order as `record_wiring == true`).
        tb.blake3_rows.reserve(n * 10);
        tb.ternary_rows.reserve(n);
        tb.slot_pack_rows.reserve(n);
        tb.slot_dot_rows.reserve(n * 2);
        tb.tail_dot_rows.reserve(n);

        let f128_to_u32s = |v: F128| -> [u32; 4] {
            [
                v.lo as u32,
                (v.lo >> 32) as u32,
                v.hi as u32,
                (v.hi >> 32) as u32,
            ]
        };
        let c0 = f128_to_u32s(tb.wires[chain_cv[0].0 as usize].val);
        let c1 = f128_to_u32s(tb.wires[chain_cv[1].0 as usize].val);
        let mut chain_u32: [u32; 8] = [c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]];
        for r in par_out {
            tb.blake3_rows.extend(r.b3_9);
            let mut wm = [0u32; 16];
            wm[0..8].copy_from_slice(&r.h_fs_u32);
            wm[8..16].copy_from_slice(&r.zd_u32);
            tb.blake3_rows.push(Blake3RowData {
                cv: chain_u32,
                m: wm,
                counter: WBIND_COUNTER,
                block_len: WBIND_BLOCK_LEN,
                flags: WBIND_FLAGS,
            });
            let next_st = blake3_compress(&chain_u32, &wm, WBIND_COUNTER, WBIND_BLOCK_LEN, WBIND_FLAGS);
            chain_u32.copy_from_slice(&next_st[0..8]);
            tb.ternary_rows.push(r.ternary);
            tb.slot_pack_rows.push(r.slot_pack);
            tb.slot_dot_rows.extend(r.slot_dots);
            tb.tail_dot_rows.push(r.tail_dot);
            slot_evals_1.push(tb.new_wire(r.eval1));
            slot_evals_2.push(tb.new_wire(r.eval2));
            header_wires.push(tb.new_wire(F128::new(r.hdr_val, 0)));
        }
        let u32s_to_f128 = |s: &[u32]| -> F128 {
            F128::new(
                (s[0] as u64) | ((s[1] as u64) << 32),
                (s[2] as u64) | ((s[3] as u64) << 32),
            )
        };
        chain_cv = [
            tb.new_wire(u32s_to_f128(&chain_u32[0..4])),
            tb.new_wire(u32s_to_f128(&chain_u32[4..8])),
        ];
    } else {
        for slot in slots {
            let mut preimage448 = [0u8; 448];
            let pre438 = fs_preimage(&slot.pub_inputs, &slot.h_lat);
            preimage448[0..438].copy_from_slice(&pre438);
            let msg_wires: [WireId; 28] = std::array::from_fn(|w| {
                let b = w * 16;
                let lo = u64::from_le_bytes(preimage448[b..b + 8].try_into().unwrap());
                let hi = u64::from_le_bytes(preimage448[b + 8..b + 16].try_into().unwrap());
                tb.new_wire(F128::new(lo, hi))
            });

            // 7 BLAKE3 FS blocks
            let mut cv = [iv_0, iv_1];
            for blk in 0..7 {
                let m: [WireId; 4] = std::array::from_fn(|j| msg_wires[blk * 4 + j]);
                let block_len = if blk < 6 { 64 } else { 54 };
                let flags = match blk {
                    0 => 1u32,      // CHUNK_START
                    6 => 2u32 | 8,  // CHUNK_END | ROOT
                    _ => 0u32,
                };
                let (out_lo, _) = tb.emit_blake3_block(cv, m, 0, block_len, flags);
                cv = out_lo;
            }
            let h_fs_wires = cv;

            // 2 BLAKE3-XOF blocks for c_i
            let xof_m = [domain_chal_w, h_fs_wires[0], h_fs_wires[1], zero_w];
            let (xof0_lo, xof0_hi) = tb.emit_blake3_block([iv_0, iv_1], xof_m, 0, 48, 1 | 2 | 8);
            let (xof1_lo, xof1_hi) = tb.emit_blake3_block([iv_0, iv_1], xof_m, 1, 48, 1 | 2 | 8);

            let xof_7_wires = [
                xof0_lo[0],
                xof0_lo[1],
                xof0_hi[0],
                xof0_hi[1],
                xof1_lo[0],
                xof1_lo[1],
                xof1_hi[0],
            ];
            let mut xof_bytes = [0u8; 112];
            let h_fs = compute_fs_hash(&slot.pub_inputs, &slot.h_lat);
            {
                let mut hasher = blake3::Hasher::new();
                hasher.update(DOMAIN_CHAL);
                hasher.update(&h_fs);
                hasher.finalize_xof().fill(&mut xof_bytes);
            }
            let c_packed = TernaryFsDeriveTable::pack_trits_62(&slot.c_trits);
            let tern_row = tb.ternary_rows.len();
            tb.ternary_rows.push(TernaryRowData { xof_bytes });
            for i in 0..7 {
                tb.bind_gate(xof_7_wires[i], TableKind::TernaryFsDerive, tern_row, i);
            }
            let chal_w0 = tb.new_wire(F128::new(c_packed[0], c_packed[1]));
            let chal_w1 = tb.new_wire(F128::new(c_packed[2], 0));
            tb.bind_gate(chal_w0, TableKind::TernaryFsDerive, tern_row, 7);
            tb.bind_gate(chal_w1, TableKind::TernaryFsDerive, tern_row, 8);

            // SlotPack62
            let hdr_val = slot_header_word(slot);
            let hdr_w = tb.new_wire(F128::new(hdr_val, 0));
            header_wires.push(hdr_w);
            let zd0 = tb.new_wire(F128::new(
                u64::from_le_bytes(slot.z_digest[0..8].try_into().unwrap()),
                u64::from_le_bytes(slot.z_digest[8..16].try_into().unwrap()),
            ));
            let zd1 = tb.new_wire(F128::new(
                u64::from_le_bytes(slot.z_digest[16..24].try_into().unwrap()),
                u64::from_le_bytes(slot.z_digest[24..32].try_into().unwrap()),
            ));

            // WBIND chain step: h_fs_i || z_digest_i
            let (next_cv, _) = tb.emit_blake3_block(
                chain_cv,
                [h_fs_wires[0], h_fs_wires[1], zd0, zd1],
                WBIND_COUNTER,
                WBIND_BLOCK_LEN,
                WBIND_FLAGS,
            );
            chain_cv = next_cv;

            let pack_row = tb.slot_pack_rows.len();
            tb.slot_pack_rows.push(SlotPackRowData {
                fs_preimage: preimage448,
                header: hdr_val,
                c_trits: slot.c_trits,
                z_digest: slot.z_digest,
            });
            for i in 0..28 {
                tb.bind_gate(msg_wires[i], TableKind::SlotPack62, pack_row, i);
            }
            tb.bind_gate(hdr_w, TableKind::SlotPack62, pack_row, 28);
            tb.bind_gate(chal_w0, TableKind::SlotPack62, pack_row, 29);
            tb.bind_gate(chal_w1, TableKind::SlotPack62, pack_row, 30);
            tb.bind_gate(zd0, TableKind::SlotPack62, pack_row, 31);
            tb.bind_gate(zd1, TableKind::SlotPack62, pack_row, 32);

            let slot_words = slot.pack_words().expect("valid canonical slot");
            let mut w_chunk_wires = [[WireId(0); Fp64SlotDotTable::PACKED_W_WORDS]; 2];
            for chunk in 0..2 {
                for j in 0..Fp64SlotDotTable::PACKED_W_WORDS {
                    let p0 = chunk * Fp64SlotDotTable::M_WORDS + 2 * j;
                    let lo = slot_words[SlotPack62Table::FULL_WORD_INDICES[p0]];
                    let hi = slot_words[SlotPack62Table::FULL_WORD_INDICES[p0 + 1]];
                    let wire = tb.new_wire(F128::new(lo, hi));
                    tb.bind_gate(
                        wire,
                        TableKind::SlotPack62,
                        pack_row,
                        SlotPack62Table::OUT_WORD_START + chunk * Fp64SlotDotTable::PACKED_W_WORDS + j,
                    );
                    w_chunk_wires[chunk][j] = wire;
                }
            }
            let tail_vals: [u64; 5] =
                std::array::from_fn(|t| slot_words[Fp64TailDotTable::TAIL_INDICES[t]]);
            let tail_packed = Fp64TailDotTable::pack_tail_words(tail_vals);
            let w_tail_wire = tb.new_wire(F128::new(tail_packed as u64, (tail_packed >> 64) as u64));
            tb.bind_gate(
                w_tail_wire,
                TableKind::SlotPack62,
                pack_row,
                SlotPack62Table::OUT_WORD_START + 30,
            );

            // 2 Fp64SlotDot chunks chaining acc_in -> acc_out
            let mut acc_nat = [[0u64; 2]; 2];
            let mut acc_wires = [zero_w, zero_w];
            for chunk in 0..2 {
                let w_slice: [u64; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|m| {
                    slot_words[SlotPack62Table::FULL_WORD_INDICES[chunk * Fp64SlotDotTable::M_WORDS + m]]
                });
                let (_, _, next_acc) = Fp64SlotDotTable::advice(
                    &w_slice,
                    &chunk_precomp[chunk].w1,
                    &chunk_precomp[chunk].w2,
                    &acc_nat,
                );
                let dot_row = tb.slot_dot_rows.len();
                tb.slot_dot_rows.push(SlotDotRowData {
                    chunk: chunk as u32,
                    w: w_slice,
                    acc_in: acc_nat,
                });
                for j in 0..Fp64SlotDotTable::PACKED_W_WORDS {
                    tb.bind_gate(w_chunk_wires[chunk][j], TableKind::Fp64SlotDot, dot_row, j);
                }
                for r in 0..4 {
                    for m in 0..Fp64SlotDotTable::M_WORDS {
                        tb.bind_gate(
                            chunk_wgt_crt_wires[chunk][r][m],
                            TableKind::Fp64SlotDot,
                            dot_row,
                            Fp64SlotDotTable::WGT_CRT_START + r * Fp64SlotDotTable::M_WORDS + m,
                        );
                    }
                }
                for m in 0..Fp64SlotDotTable::M_WORDS {
                    tb.bind_gate(
                        chunk_wgt_mod29_wires[chunk][m],
                        TableKind::Fp64SlotDot,
                        dot_row,
                        Fp64SlotDotTable::WGT_MOD29_START + m,
                    );
                }
                tb.bind_gate(acc_wires[0], TableKind::Fp64SlotDot, dot_row, Fp64SlotDotTable::ACC_IN_START);
                tb.bind_gate(acc_wires[1], TableKind::Fp64SlotDot, dot_row, Fp64SlotDotTable::ACC_IN_START + 1);
                for r in 0..4 {
                    tb.bind_gate(
                        chunk_bias_crt_wires[chunk][r],
                        TableKind::Fp64SlotDot,
                        dot_row,
                        Fp64SlotDotTable::BIAS_CRT_START + r,
                    );
                }
                tb.bind_gate(
                    chunk_bias_mod29_wires[chunk],
                    TableKind::Fp64SlotDot,
                    dot_row,
                    Fp64SlotDotTable::BIAS_MOD29_WORD,
                );

                let out0 = tb.new_wire(F128::new(next_acc[0][0], next_acc[0][1]));
                let out1 = tb.new_wire(F128::new(next_acc[1][0], next_acc[1][1]));
                tb.bind_gate(out0, TableKind::Fp64SlotDot, dot_row, Fp64SlotDotTable::ACC_OUT_START);
                tb.bind_gate(out1, TableKind::Fp64SlotDot, dot_row, Fp64SlotDotTable::ACC_OUT_START + 1);
                acc_nat = next_acc;
                acc_wires = [out0, out1];
            }

            // Final 5-word Fp64TailDot row -> packed (z1, z2) slot evals
            let (_, final_acc) =
                Fp64TailDotTable::advice(tail_vals, &tail_w1_nat, &tail_w2_nat, &acc_nat);
            let tail_row = tb.tail_dot_rows.len();
            tb.tail_dot_rows.push(TailDotRowData {
                w: tail_vals,
                w1: tail_w1_nat,
                w2: tail_w2_nat,
                acc_in: acc_nat,
            });
            tb.bind_gate(w_tail_wire, TableKind::Fp64TailDot, tail_row, 0);
            for t in 0..5 {
                tb.bind_gate(tail_w1_wires[t], TableKind::Fp64TailDot, tail_row, Fp64TailDotTable::W1_START + t);
                tb.bind_gate(tail_w2_wires[t], TableKind::Fp64TailDot, tail_row, Fp64TailDotTable::W2_START + t);
            }
            tb.bind_gate(acc_wires[0], TableKind::Fp64TailDot, tail_row, Fp64TailDotTable::ACC_IN_START);
            tb.bind_gate(acc_wires[1], TableKind::Fp64TailDot, tail_row, Fp64TailDotTable::ACC_IN_START + 1);
            let eval1 = tb.new_wire(F128::new(final_acc[0][0], final_acc[0][1]));
            let eval2 = tb.new_wire(F128::new(final_acc[1][0], final_acc[1][1]));
            tb.bind_gate(eval1, TableKind::Fp64TailDot, tail_row, Fp64TailDotTable::ACC_OUT_START);
            tb.bind_gate(eval2, TableKind::Fp64TailDot, tail_row, Fp64TailDotTable::ACC_OUT_START + 1);
            slot_evals_1.push(eval1);
            slot_evals_2.push(eval2);
        }
    }

    tb.profile("slots: FS+ternary+pack+WBIND+slotdot+tail");
    // WBIND chain: header blocks (8 header words per block), then assert chain == public D.
    for hdrs in header_wires.chunks(8) {
        let m: [WireId; 4] = std::array::from_fn(|t| tb.emit_pair_pack(hdrs[2 * t], hdrs[2 * t + 1]));
        let (next_cv, _) = tb.emit_blake3_block(chain_cv, m, WBIND_COUNTER, WBIND_BLOCK_LEN, WBIND_FLAGS);
        chain_cv = next_cv;
    }
    tb.assert_eq_wires(chain_cv[0], d_pub[0]);
    tb.assert_eq_wires(chain_cv[1], d_pub[1]);

    // log_n-level F_{p^2} slot folding tree via 1-row Fp64Ext2Fold
    let mut cur1 = slot_evals_1;
    let mut cur2 = slot_evals_2;
    for level in 0..log_n {
        let r1 = tb.emit_pair_pack(z1_wires[7 + level][0], z1_wires[7 + level][1]);
        let r2 = tb.emit_pair_pack(z2_wires[7 + level][0], z2_wires[7 + level][1]);
        let half = cur1.len() / 2;
        let mut next1 = Vec::with_capacity(half);
        let mut next2 = Vec::with_capacity(half);
        for j in 0..half {
            next1.push(tb.emit_ext2_fold(cur1[2 * j], cur1[2 * j + 1], r1));
            next2.push(tb.emit_ext2_fold(cur2[2 * j], cur2[2 * j + 1], r2));
        }
        cur1 = next1;
        cur2 = next2;
    }

    // Ŵ'(ζ1) == ŷ1, Ŵ'(ζ2) == ŷ2 (Stage-A public claims).
    let y1_packed = tb.emit_pair_pack(y1_pub.c0, y1_pub.c1);
    let y2_packed = tb.emit_pair_pack(y2_pub.c0, y2_pub.c1);
    tb.assert_eq_public(cur1[0], y1_packed);
    tb.assert_eq_public(cur2[0], y2_packed);

    tb.profile("WBIND headers + slot tree + link asserts");
    // Full in-circuit Stage-A verifier (batch sumchecks + LINK + Akita PCS).
    let proof = st.stage_a_proof;
    let out = verify_stage_a_sumchecks_circuit(
        &mut tb,
        &mut ks,
        st.matrices,
        pa,
        &proof.embedded_transcript,
        &z1_c,
        &z2_c,
        y1_pub,
        y2_pub,
        &seed_wires,
    );
    tb.profile("Stage-A batch sumchecks SC1..SC5 + LINK");
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == proof.sumcheck_proof_bytes, || {
        format!("Stage-A sumcheck transcript length {cursor} != {}", proof.sumcheck_proof_bytes)
    });
    let setup_seed_bytes = st.verifier_setup.expanded().descriptor().setup_seed.seed;
    let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        tb.pub_const(F128::new(
            u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    verify_akita_proof_circuit(
        &mut tb,
        &mut ks,
        wcrt,
        &setup_seed_wires,
        st.verifier_setup,
        pa,
        proof,
        &out.r_akita,
        out.v_akita,
    );
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == proof.embedded_transcript.len(), || {
        format!(
            "Stage-A transcript has {} trailing unread bytes",
            proof.embedded_transcript.len().saturating_sub(cursor)
        )
    });

    tb.profile("akita tail");
    let _ = (CHALLENGE_HAMMING_WEIGHT, SLOT_K_ACTIVE);
    tb.finish(n, Vec::new())
}

// ============================================================================
// Wave-2 Generalized Stage-B Pipeline (`A1 + A2 + A3 + A4` + 2-Group `(G, V)` Akita PCS)
// ============================================================================

/// Wave-2 Stage-B statement (`PROTOCOL_CONTRACT_V2.md`).
///
/// Removes the v1 65,536-row per-client FS/Ternary/SlotPack/SlotDot/TailDot/Ext2Fold loop
/// completely from Stage B: all per-client Fiat-Shamir hashing, `Poseidon2-GKR`, `FoldProof` v2,
/// Transport `UseHint` / `L2` / `Fold255` / parity, `A_ring` `h_U`, `FastBool` (`Sampler::Blake3`),
/// and 2-group `(G, V)` Akita PCS openings are verified directly inside `flock-pack`!
pub struct StageBStatementV2<'a> {
    /// Wave-2 client public params (`circuit`, `fold`, `seed_32b`).
    pub pp: &'a pq_lnps_zk::v2::ClientPublicParamsV2,
    /// Wave-2 public matrices (`A_1`, `A_0`, `delta`, `A_ring`, `matrix_seed`).
    pub matrices: &'a V2PublicMatrices,
    /// Pinned B3 3-slot Akita verifier setup (`fluxe_fp64_n65536.aks`).
    pub verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    /// Stage-A v2 public inputs (`n_slots`, `nv_g`, `nv_v`, `matrix_seed`, `d_pub`, `commit_{g,v}`, `public_check`, `digests_check`).
    pub stage_a_pub: &'a StageAPublicInputsV2,
    /// Stage-A v2 proof (`gkr_messages`, `binary_batch_rounds`, `v_h`, `selection_bytes`, `embedded_transcript`).
    pub stage_a_proof: &'a StageAProofV2,
    /// Batch public inputs `pub_0..pub_{N-1}` (verified natively by the outer Stage-B verifier via
    /// `D_pub` + `VPublicBinding` + `StageBPublicBindingsV2` + `digests_check` at 0 extra dense words).
    pub pubs: &'a [pq_wire::PublicInputs],
    /// Batch public Ajtai digests `digests_0..digests_{N-1}` verified natively via
    /// `digests_check.verify_native(pubs, digests)` (#47).
    pub digests: &'a [pq_spend_circuit::SpendPublicDigests],
}

/// Builds a full Wave-2 Stage-B trace (including copy-constraint wiring) for one-time
/// batch-invariant [`crate::backend::StageBCompiledShape`] compilation.
pub fn build_stage_b_v2_trace(st: &StageBStatementV2<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_v2_trace_inner(wcrt, st, mode, true)
}

/// Fast per-batch witness-only Wave-2 Stage-B trace builder (skips union-find wiring construction,
/// producing bit-identical table rows and `public_values` to [`build_stage_b_v2_trace`]).
pub fn build_stage_b_v2_witness_only(st: &StageBStatementV2<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_v2_trace_inner(wcrt, st, mode, false)
}

/// Verifier-side Wave-2 Stage-B circuit + public-value rebuild from the public statement.
pub fn build_stage_b_v2_verifier_trace(st: &StageBStatementV2<'_>) -> PqTrace {
    build_stage_b_v2_trace(st, BuildMode::VerifierShape)
}

/// Builds the exact batch-invariant Wave-2 Stage-B circuit shape trace directly from the pinned
/// B3 catalog row `(nv_G, nv_V)` + `verifier_setup` + `matrices` without needing a live Stage-A
/// proof (takes `< 3s` and `< 3 GiB` RAM even at `N = 65,536`!).
pub fn build_stage_b_v2_shape_trace(
    pp: &pq_lnps_zk::v2::ClientPublicParamsV2,
    matrices: &V2PublicMatrices,
    verifier_setup: &AkitaVerifierSetup<FluxeBaseField>,
    n_slots: usize,
) -> PqTrace {
    use akita_config::TrustedScheduleCatalog;
    use akita_params::{
        ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest,
    };
    use akita_serialization::{AkitaSerialize, Compress};
    use akita_types::{Commitment, CommittedGroup, RingVec};
    use fluxe_keccak_gkr::F as Gf128;
    use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
    use fluxe_batch_statement::config::{
        FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
    };
    use fluxe_batch_statement::v2_layout::batch_nv_gv;
    use fluxe_batch_statement::v2_statement::{
        StageAV2DigestsCheck, StageAV2PublicCheck, StageAV2StatementProof,
    };
    use jolt_field::Zero;

    let (nv_g, nv_v) = batch_nv_gv(n_slots).expect("supported Wave-2 batch size");
    let log_n = n_slots.ilog2() as usize;

    let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
        PINNED_SCHEDULE_ARTIFACT_BYTES,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("pinned B3 schedule catalog");
    let row = catalog
        .catalog()
        .rows()
        .find(|r| {
            r.profiles().precommitteds.len() == 1
                && r.profiles().precommitteds[0].group.num_vars() == nv_g
                && r.profiles().final_group.group.num_vars() == nv_v
        })
        .unwrap_or_else(|| {
            panic!("catalog missing Wave-2 2-group (nv_G={nv_g}, nv_V={nv_v}) schedule row")
        });

    let g_prof = row.profiles().precommitteds[0];
    let v_prof = row.profiles().final_group;
    let make_zero_commit = |prof: akita_params::GroupCommitPhaseParams| -> Vec<u8> {
        let n_coeffs = prof
            .outer_compression_plan()
            .expect("outer_compression_plan")
            .terminal_coefficients();
        let cg = CommittedGroup::new(
            prof,
            Commitment::new(RingVec::from_coeffs(vec![FluxeBaseField::zero(); n_coeffs])),
        )
        .expect("zero CommittedGroup");
        let mut out = Vec::new();
        cg.serialize_with_mode(&mut out, Compress::Yes)
            .expect("serialize CommittedGroup");
        out
    };
    let commit_g_bytes = make_zero_commit(g_prof);
    let commit_v_bytes = make_zero_commit(v_prof);

    let selection = OpeningScheduleSelection {
        row_digest: schedule_row_digest(row.profiles(), row.schedule())
            .expect("schedule_row_digest"),
    };
    let mut selection_bytes = Vec::new();
    selection
        .serialize_with_mode(&mut selection_bytes, Compress::Yes)
        .expect("serialize OpeningScheduleSelection");

    let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE_V2).expect("ChainShape");
    let statement_proof = StageAV2StatementProof {
        gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
        binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
        v_h: Gf128::ZERO,
    };
    let stage_a_pub = StageAPublicInputsV2 {
        protocol_version: PROTOCOL_VERSION_V2,
        n_slots,
        nv_g,
        nv_v,
        matrix_seed: matrices.matrix_seed,
        d_pub: [0u8; 32],
        commit_g_bytes,
        commit_v_bytes,
        public_check: StageAV2PublicCheck {
            r_bot: vec![Gf128::ZERO; log_n],
            w_bot_pub: vec![Gf128::ZERO; 15 * 64],
            v_pub_bot: Gf128::ZERO,
            r_b1: vec![Gf128::ZERO; log_n],
            w_b1_pub: vec![Gf128::ZERO; 6 * 64],
            v_pub_b1: Gf128::ZERO,
        },
        digests_check: StageAV2DigestsCheck {
            r_dig_slot: vec![FluxeExtField::zero(); log_n],
            r_dig_idx: vec![FluxeExtField::zero(); 7],
            v_dig_claim: FluxeExtField::zero(),
        },
    };
    let stage_a_proof = StageAProofV2 {
        selection_bytes,
        statement_proof,
        embedded_transcript: vec![0u8; 8 * 1024 * 1024],
        statement_proof_bytes: 0,
        pcs_proof_bytes: 0,
    };
    let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
    let st = StageBStatementV2 {
        pp,
        matrices,
        verifier_setup,
        stage_a_pub: &stage_a_pub,
        stage_a_proof: &stage_a_proof,
        pubs: &pubs,
        digests: &[],
    };
    build_stage_b_v2_trace(&st, BuildMode::VerifierShape)
}

pub(crate) fn validate_stage_b_v2_metadata(
    st: &StageBStatementV2<'_>,
) -> Result<(usize, usize), String> {
    let pa = st.stage_a_pub;
    if pa.protocol_version != PROTOCOL_VERSION_V2 {
        return Err(format!(
            "StageBStatementV2 requires protocol_version == {PROTOCOL_VERSION_V2}, got {}",
            pa.protocol_version
        ));
    }
    let (expected_nv_g, expected_nv_v) =
        fluxe_batch_statement::v2_layout::batch_nv_gv(pa.n_slots).map_err(|e| {
            format!("invalid Stage-A v2 n_slots {}: {e}", pa.n_slots)
        })?;
    if pa.nv_g != expected_nv_g || pa.nv_v != expected_nv_v {
        return Err(format!(
            "Stage-A v2 geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={}",
            pa.nv_g, pa.nv_v, pa.n_slots
        ));
    }
    if st.pubs.len() != pa.n_slots {
        return Err(format!(
            "StageBStatementV2 pubs.len() {} != n_slots {}",
            st.pubs.len(),
            pa.n_slots
        ));
    }
    Ok((expected_nv_g, expected_nv_v))
}

pub(crate) fn try_build_stage_b_v2_verifier_trace(
    st: &StageBStatementV2<'_>,
) -> Result<PqTrace, String> {
    validate_stage_b_v2_metadata(st)?;
    Ok(build_stage_b_v2_verifier_trace(st))
}

fn build_stage_b_v2_trace_inner(
    wcrt: &WeightCrtTable,
    st: &StageBStatementV2<'_>,
    mode: BuildMode,
    record_wiring: bool,
) -> PqTrace {
    let pa = st.stage_a_pub;
    let n = pa.n_slots;
    let (expected_nv_g, expected_nv_v) =
        fluxe_batch_statement::v2_layout::batch_nv_gv(n).unwrap_or_else(|e| {
            panic!("invalid Stage-A v2 n_slots {n}: {e}");
        });
    assert_eq!(st.pubs.len(), n, "StageBStatementV2 pubs.len() != n_slots");
    if mode != BuildMode::Lenient {
        validate_stage_b_v2_metadata(st).unwrap_or_else(|msg| panic!("{msg}"));
    }

    let mut tb = if record_wiring {
        TraceBuilder::new_with_mode(wcrt, mode)
    } else {
        let mut tb = TraceBuilder::new_witness_only(wcrt, mode);
        if n >= 1024 {
            tb.slot_dot_rows.reserve(90_000);
            tb.slot_dot_chunks.reserve(45_000);
            tb.fast_bool_ternary64_rows.reserve(220_000);
            tb.blake3_rows.reserve(120_000);
            tb.ext2_mul_rows.reserve(700_000);
        }
        tb
    };
    if mode == BuildMode::Lenient {
        tb.soft_assert(pa.protocol_version == PROTOCOL_VERSION_V2, || {
            format!(
                "StageBStatementV2 requires protocol_version == {PROTOCOL_VERSION_V2}, got {}",
                pa.protocol_version
            )
        });
        tb.soft_assert(pa.nv_g == expected_nv_g && pa.nv_v == expected_nv_v, || {
            format!(
                "Stage-A v2 geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={n}",
                pa.nv_g, pa.nv_v
            )
        });
    }

    // 1. Dynamic batch-invariant public inputs (exact order matched by `extract_public_values_v2`):
    //    (a) `d_pub` (2 F128s)
    let d_pub_w = [
        tb.pub_input(F128::new(
            u64::from_le_bytes(pa.d_pub[0..8].try_into().unwrap()),
            u64::from_le_bytes(pa.d_pub[8..16].try_into().unwrap()),
        )),
        tb.pub_input(F128::new(
            u64::from_le_bytes(pa.d_pub[16..24].try_into().unwrap()),
            u64::from_le_bytes(pa.d_pub[24..32].try_into().unwrap()),
        )),
    ];
    //    (b) `matrix_seed` (4 u64s)
    let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        tb.pub_input(F128::new(
            u64::from_le_bytes(st.matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    //    (c) `commit_g_bytes` & `commit_v_bytes` (packed u64 words)
    let pack_pub_words = |tb: &mut TraceBuilder<'_>, raw: &[u8]| -> Vec<WireId> {
        raw.chunks(8)
            .map(|c| {
                let mut b = [0u8; 8];
                b[..c.len()].copy_from_slice(c);
                tb.pub_input(F128::new(u64::from_le_bytes(b), 0))
            })
            .collect()
    };
    let commit_g_words = pack_pub_words(&mut tb, &pa.commit_g_bytes);
    let commit_v_words = pack_pub_words(&mut tb, &pa.commit_v_bytes);

    // 2. Complete Stage-A v2 Statement Verifier (`A1 + A2 + A3 + A4` + `SC_V`):
    let mut ks = KeccakSpongeCircuit::new_standalone_verifier_with_v2_session(&mut tb, n, d_pub_w);
    let proof = st.stage_a_proof;
    let out = verify_stage_a_v2_statement_circuit(
        &mut tb,
        wcrt,
        &mut ks,
        st.pp,
        st.matrices,
        n,
        d_pub_w,
        &seed_wires,
        &commit_g_words,
        pa.commit_g_bytes.len(),
        &commit_v_words,
        pa.commit_v_bytes.len(),
        &proof.embedded_transcript,
        &proof.statement_proof,
        st.pubs,
    );
    tb.profile("Stage-A v2 statement (Keccak-GKR + Lift + 8-wave P2 + CCS + FoldAlg + SC_A1..PAR + FastBool + SC_V)");
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == proof.statement_proof_bytes, || {
        format!(
            "Stage-A v2 statement transcript length {cursor} != {}",
            proof.statement_proof_bytes
        )
    });

    // 3. Joint 2-Group `(G, V)` Akita PCS Verifier (B3 3-slot setup offload):
    let setup_seed_bytes = st.verifier_setup.expanded().descriptor().setup_seed.seed;
    let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        tb.pub_const(F128::new(
            u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    let root_groups = [
        (&pa.commit_g_bytes[..], out.g_point_lsb.as_slice(), out.g_negated_eval),
        (&pa.commit_v_bytes[..], out.v_point_lsb.as_slice(), out.v_eval),
    ];
    verify_akita_groups_proof_circuit(
        &mut tb,
        &mut ks,
        wcrt,
        &setup_seed_wires,
        st.verifier_setup,
        &proof.selection_bytes,
        &proof.embedded_transcript,
        &root_groups,
    );
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == proof.embedded_transcript.len(), || {
        format!(
            "Stage-A v2 transcript has {} trailing unread bytes",
            proof.embedded_transcript.len().saturating_sub(cursor)
        )
    });

    tb.profile("Stage-A v2 2-group (G, V) Akita PCS tail");
    let mut trace = tb.finish(n, Vec::new());
    trace.v2_pub_bindings = Some(out.p0_pub_bindings);
    trace
}

// ============================================================================
// Wave-3 (`V3`) Generalized Stage-B Pipeline (`t=24, K2=4, m_s=32, nv_G=18+logN`)
// ============================================================================

/// Wave-3 Stage-B statement (`K1=4, K2=4, m_s=32`, `Poseidon2-V3` `t=24`, `nv_G=18+log2(N)`).
pub struct StageBStatementV3<'a> {
    /// Wave-3 client public params (`circuit`, `fold`, `seed_32b`).
    pub pp: &'a pq_lnps_zk::v3::ClientPublicParamsV3,
    /// Wave-3 public matrices (`A_1`, `A_0`, `delta`, `A_ring`, `matrix_seed`).
    pub matrices: &'a V3PublicMatrices,
    /// Pinned B3 3-slot Akita verifier setup (`fluxe_fp64_n65536.aks`).
    pub verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    /// Stage-A V3 public inputs (`n_slots`, `nv_g`, `nv_v`, `matrix_seed`, `d_pub`, `commit_{g,v}`, `public_check`, `digests_check`).
    pub stage_a_pub: &'a StageAPublicInputsV3,
    /// Stage-A V3 proof (`gkr_messages`, `binary_batch_rounds`, `v_h`, `selection_bytes`, `embedded_transcript`).
    pub stage_a_proof: &'a StageAProofV3,
    /// Batch public inputs `pub_0..pub_{N-1}` (verified natively by the outer Stage-B verifier via
    /// `D_pub` + `VPublicBinding` + `StageBPublicBindingsV2` + `digests_check` at 0 extra dense words).
    pub pubs: &'a [pq_wire::PublicInputs],
    /// Batch public Ajtai digests `digests_0..digests_{N-1}` verified natively via
    /// `digests_check.verify_native(pubs, digests)`.
    pub digests: &'a [pq_spend_circuit::SpendPublicDigests],
}

/// Builds a full Wave-3 Stage-B trace (including copy-constraint wiring) for one-time
/// batch-invariant [`crate::backend::StageBCompiledShape`] compilation.
pub fn build_stage_b_v3_trace(st: &StageBStatementV3<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_v3_trace_inner(wcrt, st, mode, true)
}

/// Fast per-batch witness-only Wave-3 Stage-B trace builder (skips union-find wiring construction,
/// producing bit-identical table rows and `public_values` to [`build_stage_b_v3_trace`]).
pub fn build_stage_b_v3_witness_only(st: &StageBStatementV3<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_v3_trace_inner(wcrt, st, mode, false)
}

/// Verifier-side Wave-3 Stage-B circuit + public-value rebuild from the public statement.
pub fn build_stage_b_v3_verifier_trace(st: &StageBStatementV3<'_>) -> PqTrace {
    build_stage_b_v3_trace(st, BuildMode::VerifierShape)
}

/// Builds the exact batch-invariant Wave-3 Stage-B circuit shape trace directly from the pinned
/// B3 catalog row `(nv_G, nv_V)` + `verifier_setup` + `matrices` without needing a live Stage-A proof.
pub fn build_stage_b_v3_shape_trace(
    pp: &pq_lnps_zk::v3::ClientPublicParamsV3,
    matrices: &V3PublicMatrices,
    verifier_setup: &AkitaVerifierSetup<FluxeBaseField>,
    n_slots: usize,
) -> PqTrace {
    use akita_config::TrustedScheduleCatalog;
    use akita_params::{
        ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest,
    };
    use akita_serialization::{AkitaSerialize, Compress};
    use akita_types::{Commitment, CommittedGroup, RingVec};
    use fluxe_keccak_gkr::F as Gf128;
    use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
    use fluxe_batch_statement::config::{
        FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
    };
    use fluxe_batch_statement::v2_layout::batch_nv_gv_v3;
    use fluxe_batch_statement::v2_statement::{
        StageAV3DigestsCheck, StageAV3PublicCheck, StageAV3StatementProof,
    };
    use jolt_field::Zero;

    let (nv_g, nv_v) = batch_nv_gv_v3(n_slots).expect("supported Wave-3 batch size");
    let log_n = n_slots.ilog2() as usize;

    let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
        PINNED_SCHEDULE_ARTIFACT_BYTES,
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .expect("pinned B3 schedule catalog");
    let row = catalog
        .catalog()
        .rows()
        .find(|r| {
            r.profiles().precommitteds.len() == 1
                && r.profiles().precommitteds[0].group.num_vars() == nv_g
                && r.profiles().final_group.group.num_vars() == nv_v
        })
        .unwrap_or_else(|| {
            panic!("catalog missing Wave-3 2-group (nv_G={nv_g}, nv_V={nv_v}) schedule row")
        });

    let g_prof = row.profiles().precommitteds[0];
    let v_prof = row.profiles().final_group;
    let make_zero_commit = |prof: akita_params::GroupCommitPhaseParams| -> Vec<u8> {
        let n_coeffs = prof
            .outer_compression_plan()
            .expect("outer_compression_plan")
            .terminal_coefficients();
        let cg = CommittedGroup::new(
            prof,
            Commitment::new(RingVec::from_coeffs(vec![FluxeBaseField::zero(); n_coeffs])),
        )
        .expect("zero CommittedGroup");
        let mut out = Vec::new();
        cg.serialize_with_mode(&mut out, Compress::Yes)
            .expect("serialize CommittedGroup");
        out
    };
    let commit_g_bytes = make_zero_commit(g_prof);
    let commit_v_bytes = make_zero_commit(v_prof);

    let selection = OpeningScheduleSelection {
        row_digest: schedule_row_digest(row.profiles(), row.schedule())
            .expect("schedule_row_digest"),
    };
    let mut selection_bytes = Vec::new();
    selection
        .serialize_with_mode(&mut selection_bytes, Compress::Yes)
        .expect("serialize OpeningScheduleSelection");

    let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE_V2).expect("ChainShape");
    let statement_proof = StageAV3StatementProof {
        gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
        binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
        v_h: Gf128::ZERO,
    };
    let stage_a_pub = StageAPublicInputsV3 {
        protocol_version: PROTOCOL_VERSION_V3,
        n_slots,
        nv_g,
        nv_v,
        matrix_seed: matrices.matrix_seed,
        d_pub: [0u8; 32],
        commit_g_bytes,
        commit_v_bytes,
        public_check: StageAV3PublicCheck {
            r_bot: vec![Gf128::ZERO; log_n],
            w_bot_pub: vec![Gf128::ZERO; 15 * 64],
            v_pub_bot: Gf128::ZERO,
            r_b1: vec![Gf128::ZERO; log_n],
            w_b1_pub: vec![Gf128::ZERO; 6 * 64],
            v_pub_b1: Gf128::ZERO,
        },
        digests_check: StageAV3DigestsCheck {
            r_dig_slot: vec![FluxeExtField::zero(); log_n],
            r_dig_idx: vec![FluxeExtField::zero(); 7],
            v_dig_claim: FluxeExtField::zero(),
        },
    };
    let stage_a_proof = StageAProofV3 {
        selection_bytes,
        statement_proof,
        embedded_transcript: vec![0u8; 8 * 1024 * 1024],
        statement_proof_bytes: 0,
        pcs_proof_bytes: 0,
    };
    let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
    let st = StageBStatementV3 {
        pp,
        matrices,
        verifier_setup,
        stage_a_pub: &stage_a_pub,
        stage_a_proof: &stage_a_proof,
        pubs: &pubs,
        digests: &[],
    };
    build_stage_b_v3_trace(&st, BuildMode::VerifierShape)
}

pub(crate) fn validate_stage_b_v3_metadata(
    st: &StageBStatementV3<'_>,
) -> Result<(usize, usize), String> {
    let pa = st.stage_a_pub;
    if pa.protocol_version != PROTOCOL_VERSION_V3 {
        return Err(format!(
            "StageBStatementV3 requires protocol_version == {PROTOCOL_VERSION_V3}, got {}",
            pa.protocol_version
        ));
    }
    let (expected_nv_g, expected_nv_v) =
        fluxe_batch_statement::v2_layout::batch_nv_gv_v3(pa.n_slots).map_err(|e| {
            format!("invalid Stage-A V3 n_slots {}: {e}", pa.n_slots)
        })?;
    if pa.nv_g != expected_nv_g || pa.nv_v != expected_nv_v {
        return Err(format!(
            "Stage-A V3 geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={}",
            pa.nv_g, pa.nv_v, pa.n_slots
        ));
    }
    if st.pubs.len() != pa.n_slots {
        return Err(format!(
            "StageBStatementV3 pubs.len() {} != n_slots {}",
            st.pubs.len(),
            pa.n_slots
        ));
    }
    Ok((expected_nv_g, expected_nv_v))
}

pub(crate) fn try_build_stage_b_v3_verifier_trace(
    st: &StageBStatementV3<'_>,
) -> Result<PqTrace, String> {
    validate_stage_b_v3_metadata(st)?;
    Ok(build_stage_b_v3_verifier_trace(st))
}

fn build_stage_b_v3_trace_inner(
    wcrt: &WeightCrtTable,
    st: &StageBStatementV3<'_>,
    mode: BuildMode,
    record_wiring: bool,
) -> PqTrace {
    let pa = st.stage_a_pub;
    let n = pa.n_slots;
    let (expected_nv_g, expected_nv_v) =
        fluxe_batch_statement::v2_layout::batch_nv_gv_v3(n).unwrap_or_else(|e| {
            panic!("invalid Stage-A V3 n_slots {n}: {e}");
        });
    assert_eq!(st.pubs.len(), n, "StageBStatementV3 pubs.len() != n_slots");
    if mode != BuildMode::Lenient {
        validate_stage_b_v3_metadata(st).unwrap_or_else(|msg| panic!("{msg}"));
    }

    let mut tb = if record_wiring {
        TraceBuilder::new_with_mode(wcrt, mode)
    } else {
        let mut tb = TraceBuilder::new_witness_only(wcrt, mode);
        if n >= 1024 {
            tb.slot_dot_rows.reserve(90_000);
            tb.slot_dot_chunks.reserve(45_000);
            tb.fast_bool_ternary64_rows.reserve(220_000);
            tb.blake3_rows.reserve(120_000);
            tb.ext2_mul_rows.reserve(700_000);
        }
        tb
    };
    if mode == BuildMode::Lenient {
        tb.soft_assert(pa.protocol_version == PROTOCOL_VERSION_V3, || {
            format!(
                "StageBStatementV3 requires protocol_version == {PROTOCOL_VERSION_V3}, got {}",
                pa.protocol_version
            )
        });
        tb.soft_assert(pa.nv_g == expected_nv_g && pa.nv_v == expected_nv_v, || {
            format!(
                "Stage-A V3 geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={n}",
                pa.nv_g, pa.nv_v
            )
        });
    }

    // 1. Dynamic batch-invariant public inputs (exact order matched by `extract_public_values_v3`):
    //    (a) `d_pub` (2 F128s)
    let d_pub_w = [
        tb.pub_input(F128::new(
            u64::from_le_bytes(pa.d_pub[0..8].try_into().unwrap()),
            u64::from_le_bytes(pa.d_pub[8..16].try_into().unwrap()),
        )),
        tb.pub_input(F128::new(
            u64::from_le_bytes(pa.d_pub[16..24].try_into().unwrap()),
            u64::from_le_bytes(pa.d_pub[24..32].try_into().unwrap()),
        )),
    ];
    //    (b) `matrix_seed` (4 u64s)
    let seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        tb.pub_input(F128::new(
            u64::from_le_bytes(st.matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    //    (c) `commit_g_bytes` & `commit_v_bytes` (packed u64 words)
    let pack_pub_words = |tb: &mut TraceBuilder<'_>, raw: &[u8]| -> Vec<WireId> {
        raw.chunks(8)
            .map(|c| {
                let mut b = [0u8; 8];
                b[..c.len()].copy_from_slice(c);
                tb.pub_input(F128::new(u64::from_le_bytes(b), 0))
            })
            .collect()
    };
    let commit_g_words = pack_pub_words(&mut tb, &pa.commit_g_bytes);
    let commit_v_words = pack_pub_words(&mut tb, &pa.commit_v_bytes);

    // 2. Complete Stage-A V3 Statement Verifier (`A1 + A2 + A3 + A4` + `SC_V`):
    let mut ks = KeccakSpongeCircuit::new_standalone_verifier_with_v3_session(&mut tb, n, d_pub_w);
    let proof = st.stage_a_proof;
    let out = verify_stage_a_v3_statement_circuit(
        &mut tb,
        wcrt,
        &mut ks,
        st.pp,
        st.matrices,
        n,
        d_pub_w,
        &seed_wires,
        &commit_g_words,
        pa.commit_g_bytes.len(),
        &commit_v_words,
        pa.commit_v_bytes.len(),
        &proof.embedded_transcript,
        &proof.statement_proof,
        st.pubs,
    );
    tb.profile("Stage-A V3 statement (Keccak-GKR + Lift + 8-wave P2-V3(t=24) + CCS + FoldAlg + SC_A1..PAR + FastBool + SC_V)");
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == proof.statement_proof_bytes, || {
        format!(
            "Stage-A V3 statement transcript length {cursor} != {}",
            proof.statement_proof_bytes
        )
    });

    // 3. Joint 2-Group `(G, V)` Akita PCS Verifier (B3 3-slot setup offload):
    let setup_seed_bytes = st.verifier_setup.expanded().descriptor().setup_seed.seed;
    let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        tb.pub_const(F128::new(
            u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    let root_groups = [
        (&pa.commit_g_bytes[..], out.g_point_lsb.as_slice(), out.g_negated_eval),
        (&pa.commit_v_bytes[..], out.v_point_lsb.as_slice(), out.v_eval),
    ];
    verify_akita_groups_proof_circuit(
        &mut tb,
        &mut ks,
        wcrt,
        &setup_seed_wires,
        st.verifier_setup,
        &proof.selection_bytes,
        &proof.embedded_transcript,
        &root_groups,
    );
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == proof.embedded_transcript.len(), || {
        format!(
            "Stage-A V3 transcript has {} trailing unread bytes",
            proof.embedded_transcript.len().saturating_sub(cursor)
        )
    });

    tb.profile("Stage-A V3 2-group (G, V) Akita PCS tail");
    let mut trace = tb.finish(n, Vec::new());
    trace.v2_pub_bindings = Some(out.p0_pub_bindings);
    trace
}

#[cfg(test)]
mod perf_profile_tests {
    use super::*;

    #[test]
    #[ignore]
    fn profile_v3_n65536_trace_and_tables() {
        use akita_config::TrustedScheduleCatalog;
        use akita_params::{ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest};
        use akita_serialization::{AkitaSerialize, Compress};
        use akita_types::{Commitment, CommittedGroup, RingVec};
        use fluxe_batch_statement::config::{
            FluxeBaseField, FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
        };
        use fluxe_batch_statement::v2_layout::{V3PublicMatrices, batch_nv_gv_v3};
        use fluxe_batch_statement::v2_statement::{
            StageAV3DigestsCheck, StageAV3PublicCheck, StageAV3StatementProof,
        };
        use fluxe_keccak_gkr::F as Gf128;
        use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
        use fluxe_stage_a_prover::v2::StageAProverV2;
        use jolt_field::Zero;
        use pq_lnps_zk::v3::ClientPublicParamsV3;

        let n_slots = 65_536usize;
        let (nv_g, nv_v) = batch_nv_gv_v3(n_slots).unwrap();
        let log_n = n_slots.ilog2() as usize;
        let pp = ClientPublicParamsV3::from_seed([0x42u8; 32]);
        let matrices = V3PublicMatrices::from_client_pp(&pp);
        let prover = StageAProverV2::from_pinned_catalog(nv_g).unwrap();
        let tables = PqTables::new();

        let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
            PINNED_SCHEDULE_ARTIFACT_BYTES,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .unwrap();
        let row = catalog
            .catalog()
            .rows()
            .find(|r| {
                r.profiles().precommitteds.len() == 1
                    && r.profiles().precommitteds[0].group.num_vars() == nv_g
                    && r.profiles().final_group.group.num_vars() == nv_v
            })
            .unwrap();
        let make_zero_commit = |prof: akita_params::GroupCommitPhaseParams| -> Vec<u8> {
            let n_coeffs = prof.outer_compression_plan().unwrap().terminal_coefficients();
            let cg = CommittedGroup::new(
                prof,
                Commitment::new(RingVec::from_coeffs(vec![FluxeBaseField::zero(); n_coeffs])),
            )
            .unwrap();
            let mut out = Vec::new();
            cg.serialize_with_mode(&mut out, Compress::Yes).unwrap();
            out
        };
        let commit_g_bytes = make_zero_commit(row.profiles().precommitteds[0]);
        let commit_v_bytes = make_zero_commit(row.profiles().final_group);
        let selection = OpeningScheduleSelection {
            row_digest: schedule_row_digest(row.profiles(), row.schedule()).unwrap(),
        };
        let mut selection_bytes = Vec::new();
        selection.serialize_with_mode(&mut selection_bytes, Compress::Yes).unwrap();
        let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE_V2).unwrap();
        let statement_proof = StageAV3StatementProof {
            gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
            binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
            v_h: Gf128::ZERO,
        };
        let stage_a_pub = StageAPublicInputsV3 {
            protocol_version: PROTOCOL_VERSION_V3,
            n_slots,
            nv_g,
            nv_v,
            matrix_seed: matrices.matrix_seed,
            d_pub: [0u8; 32],
            commit_g_bytes,
            commit_v_bytes,
            public_check: StageAV3PublicCheck {
                r_bot: vec![Gf128::ZERO; log_n],
                w_bot_pub: vec![Gf128::ZERO; 15 * 64],
                v_pub_bot: Gf128::ZERO,
                r_b1: vec![Gf128::ZERO; log_n],
                w_b1_pub: vec![Gf128::ZERO; 6 * 64],
                v_pub_b1: Gf128::ZERO,
            },
            digests_check: StageAV3DigestsCheck {
                r_dig_slot: vec![FluxeExtField::zero(); log_n],
                r_dig_idx: vec![FluxeExtField::zero(); 7],
                v_dig_claim: FluxeExtField::zero(),
            },
        };
        let stage_a_proof = StageAProofV3 {
            selection_bytes,
            statement_proof,
            embedded_transcript: vec![0u8; 8 * 1024 * 1024],
            statement_proof_bytes: 0,
            pcs_proof_bytes: 0,
        };
        let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
        let st = StageBStatementV3 {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &stage_a_pub,
            stage_a_proof: &stage_a_proof,
            pubs: &pubs,
            digests: &[],
        };

        let t0 = std::time::Instant::now();
        let trace1 = build_stage_b_v3_witness_only(&st, BuildMode::VerifierShape);
        let dt1 = t0.elapsed().as_secs_f64() * 1e3;
        drop(trace1);
        let t1 = std::time::Instant::now();
        let trace = build_stage_b_v3_witness_only(&st, BuildMode::VerifierShape);
        let dt = t1.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "\n=== N=65536 build_stage_b_v3_witness_only: cold={dt1:.1}ms warm={dt:.1}ms | slot_dot_chunks={} fast_bool_weights={} public_values={} ===",
            trace.slot_dot_chunks.len(),
            trace.fast_bool_ternary64_weights.len(),
            trace.public_values.len(),
        );
        let raw_counts = trace.raw_counts();
        for kind in TableKind::ALL {
            let n_t = raw_counts[kind as usize];
            if n_t == 0 {
                continue;
            }
            if kind == TableKind::Blake3 {
                eprintln!("  {:24} n_t={:8} [Blake3Gpu]", kind.name(), n_t);
                continue;
            }
            let (prog, _one, gates_len) = crate::backend::program_for_kind(&tables, kind);
            let sources_len = match &prog.tape {
                crate::tables::ProgramTape::Compact { sources, .. } => sources.len(),
                crate::tables::ProgramTape::Wide { sources, .. } => sources.len(),
            };
            let smem_ab = 12672 + prog.num_regs * 128;
            let spills = if smem_ab > 101376 { "SPILL!" } else { "smem" };
            let tiles = (n_t + 1023) / 1024;
            let work = (gates_len as u64) * (tiles as u64);
            eprintln!(
                "  {:24} n_t={:8} tiles={:4} gates={:7} srcs={:8} in_regs={:6} num_regs={:6} smem_ab={:7}B ({:6}) work={:7.2}M",
                kind.name(),
                n_t,
                tiles,
                gates_len,
                sources_len,
                prog.num_input_regs,
                prog.num_regs,
                smem_ab,
                spills,
                work as f64 / 1e6,
            );
        }

        // Analyze register access heatmap for top spilling tables
        // Benchmark `stage_gpu_input_bits` across all non-Blake3 tables at N=65,536 (32T and 8T)
        let mut total_in_u32s = 0usize;
        for kind in TableKind::ALL {
            let n_t = raw_counts[kind as usize];
            if n_t == 0 || kind == TableKind::Blake3 {
                continue;
            }
            let (prog, _, _) = crate::backend::program_for_kind(&tables, kind);
            let len = n_t * prog.num_input_regs.div_ceil(32);
            total_in_u32s += (len + 3) & !3;
        }
        let mut staging = vec![0u32; total_in_u32s];
        let run_stage_all = |buf: &mut [u32]| {
            let mut off = 0usize;
            for kind in TableKind::ALL {
                let n_t = raw_counts[kind as usize];
                if n_t == 0 || kind == TableKind::Blake3 {
                    continue;
                }
                let (prog, one_gate, _) = crate::backend::program_for_kind(&tables, kind);
                let len = n_t * prog.num_input_regs.div_ceil(32);
                crate::gpu_stage::stage_gpu_input_bits(
                    &trace,
                    kind,
                    prog,
                    one_gate,
                    n_t,
                    &mut buf[off..off + len],
                );
                off += (len + 3) & !3;
            }
        };
        let ts0 = std::time::Instant::now();
        run_stage_all(&mut staging);
        let stage_32t_cold_ms = ts0.elapsed().as_secs_f64() * 1e3;
        let ts1 = std::time::Instant::now();
        run_stage_all(&mut staging);
        let stage_32t_warm_ms = ts1.elapsed().as_secs_f64() * 1e3;

        let pool8 = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .stack_size(16 * 1024 * 1024)
            .build()
            .unwrap();
        let (trace_8t_ms, stage_8t_ms) = pool8.install(|| {
            let tb0 = std::time::Instant::now();
            let tr8 = build_stage_b_v3_witness_only(&st, BuildMode::VerifierShape);
            let tb_ms = tb0.elapsed().as_secs_f64() * 1e3;
            drop(tr8);
            let ts8 = std::time::Instant::now();
            run_stage_all(&mut staging);
            let s8_ms = ts8.elapsed().as_secs_f64() * 1e3;
            (tb_ms, s8_ms)
        });
        eprintln!(
            "\n=== N=65536 stage_gpu_input_bits ({:.1} MiB): 32T cold={stage_32t_cold_ms:.1}ms warm={stage_32t_warm_ms:.1}ms | 8T (g7e-like): trace_build={trace_8t_ms:.1}ms stage_pack={stage_8t_ms:.1}ms ===",
            (total_in_u32s * 4) as f64 / (1024.0 * 1024.0),
        );
    }

    #[test]
    fn test_stage_b_v3_witness_only_bit_exact_and_shape_cache() {
        use akita_config::TrustedScheduleCatalog;
        use akita_params::{ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest};
        use akita_serialization::{AkitaSerialize, Compress};
        use akita_types::{Commitment, CommittedGroup, RingVec};
        use fluxe_batch_statement::config::{
            FluxeBaseField, FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
        };
        use fluxe_batch_statement::v2_layout::{V3PublicMatrices, batch_nv_gv_v3};
        use fluxe_batch_statement::v2_statement::{
            StageAV3DigestsCheck, StageAV3PublicCheck, StageAV3StatementProof,
        };
        use fluxe_keccak_gkr::F as Gf128;
        use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
        use fluxe_stage_a_prover::v2::StageAProverV2;
        use jolt_field::Zero;
        use pq_lnps_zk::v3::ClientPublicParamsV3;

        let n_slots = 64usize;
        let (nv_g, nv_v) = batch_nv_gv_v3(n_slots).unwrap();
        let log_n = n_slots.ilog2() as usize;
        let pp = ClientPublicParamsV3::from_seed([0x42u8; 32]);
        let matrices = V3PublicMatrices::from_client_pp(&pp);
        let prover = StageAProverV2::from_pinned_catalog(nv_g).unwrap();
        let tables = PqTables::new();

        let catalog = TrustedScheduleCatalog::<FluxeFp64Config>::from_artifact_bytes(
            PINNED_SCHEDULE_ARTIFACT_BYTES,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .unwrap();
        let row = catalog
            .catalog()
            .rows()
            .find(|r| {
                r.profiles().precommitteds.len() == 1
                    && r.profiles().precommitteds[0].group.num_vars() == nv_g
                    && r.profiles().final_group.group.num_vars() == nv_v
            })
            .unwrap();
        let make_zero_commit = |prof: akita_params::GroupCommitPhaseParams| -> Vec<u8> {
            let n_coeffs = prof.outer_compression_plan().unwrap().terminal_coefficients();
            let cg = CommittedGroup::new(
                prof,
                Commitment::new(RingVec::from_coeffs(vec![FluxeBaseField::zero(); n_coeffs])),
            )
            .unwrap();
            let mut out = Vec::new();
            cg.serialize_with_mode(&mut out, Compress::Yes).unwrap();
            out
        };
        let commit_g_bytes = make_zero_commit(row.profiles().precommitteds[0]);
        let commit_v_bytes = make_zero_commit(row.profiles().final_group);
        let selection = OpeningScheduleSelection {
            row_digest: schedule_row_digest(row.profiles(), row.schedule()).unwrap(),
        };
        let mut selection_bytes = Vec::new();
        selection.serialize_with_mode(&mut selection_bytes, Compress::Yes).unwrap();
        let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE_V2).unwrap();
        let statement_proof = StageAV3StatementProof {
            gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
            binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
            v_h: Gf128::ZERO,
        };
        let stage_a_pub = StageAPublicInputsV3 {
            protocol_version: PROTOCOL_VERSION_V3,
            n_slots,
            nv_g,
            nv_v,
            matrix_seed: matrices.matrix_seed,
            d_pub: [0u8; 32],
            commit_g_bytes,
            commit_v_bytes,
            public_check: StageAV3PublicCheck {
                r_bot: vec![Gf128::ZERO; log_n],
                w_bot_pub: vec![Gf128::ZERO; 15 * 64],
                v_pub_bot: Gf128::ZERO,
                r_b1: vec![Gf128::ZERO; log_n],
                w_b1_pub: vec![Gf128::ZERO; 6 * 64],
                v_pub_b1: Gf128::ZERO,
            },
            digests_check: StageAV3DigestsCheck {
                r_dig_slot: vec![FluxeExtField::zero(); log_n],
                r_dig_idx: vec![FluxeExtField::zero(); 7],
                v_dig_claim: FluxeExtField::zero(),
            },
        };
        let stage_a_proof = StageAProofV3 {
            selection_bytes,
            statement_proof,
            embedded_transcript: vec![0u8; 2 * 1024 * 1024],
            statement_proof_bytes: 0,
            pcs_proof_bytes: 0,
        };
        let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
        let st = StageBStatementV3 {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &stage_a_pub,
            stage_a_proof: &stage_a_proof,
            pubs: &pubs,
            digests: &[],
        };

        // Full wiring trace (`record_wiring = true`) vs parallel witness-only (`record_wiring = false`)
        let full = build_stage_b_v3_trace_inner(&tables.weight_crt, &st, BuildMode::VerifierShape, true);
        let wit = build_stage_b_v3_witness_only(&st, BuildMode::VerifierShape);

        assert_eq!(full.raw_counts(), wit.raw_counts(), "raw_counts mismatch");
        assert_eq!(full.public_values, wit.public_values, "public_values mismatch");
        assert_eq!(full.fixed_public, wit.fixed_public, "fixed_public mismatch");
        assert_eq!(full.blake3_rows.len(), wit.blake3_rows.len());
        for (i, (a, b)) in full.blake3_rows.iter().zip(&wit.blake3_rows).enumerate() {
            assert_eq!(
                (a.cv, a.m, a.counter, a.block_len, a.flags),
                (b.cv, b.m, b.counter, b.block_len, b.flags),
                "blake3 row {i}"
            );
        }
        assert_eq!(full.slot_dot_chunks.len(), wit.slot_dot_chunks.len());
        assert_eq!(full.slot_dot_rows.len(), wit.slot_dot_rows.len());
        for (i, (a, b)) in full.slot_dot_rows.iter().zip(&wit.slot_dot_rows).enumerate() {
            assert_eq!((a.w, a.acc_in, a.chunk), (b.w, b.acc_in, b.chunk), "slot_dot row {i}");
        }
        assert_eq!(full.fast_bool_ternary64_weights, wit.fast_bool_ternary64_weights);
        assert_eq!(full.fast_bool_ternary64_rows.len(), wit.fast_bool_ternary64_rows.len());
        for (i, (a, b)) in full
            .fast_bool_ternary64_rows
            .iter()
            .zip(&wit.fast_bool_ternary64_rows)
            .enumerate()
        {
            assert_eq!(
                (a.sel, a.weights_idx, a.acc_in),
                (b.sel, b.weights_idx, b.acc_in),
                "fast_bool row {i}"
            );
        }
        assert_eq!(full.ext2_mul_rows.len(), wit.ext2_mul_rows.len());
        for (i, (a, b)) in full.ext2_mul_rows.iter().zip(&wit.ext2_mul_rows).enumerate() {
            assert_eq!((a.a0, a.a1, a.b0, a.b1), (b.a0, b.a1, b.b0, b.b1), "ext2_mul row {i}");
        }
        assert_eq!(full.mul2_rows.len(), wit.mul2_rows.len());
        assert_eq!(full.mul_rows.len(), wit.mul_rows.len());
        assert_eq!(full.keccak_rows.len(), wit.keccak_rows.len());
        assert_eq!(full.f128_tower_mul_rows.len(), wit.f128_tower_mul_rows.len());
        assert_eq!(full.golomb_step_rows.len(), wit.golomb_step_rows.len());
        assert_eq!(full.fact_lookup256_rows, wit.fact_lookup256_rows);

        // Verify StageBCompiledShape save/load round-trip preserves exact digests & metadata
        let shape = crate::backend::StageBCompiledShape::compile(&tables, full);
        let cache_path = std::env::temp_dir().join(format!(
            "flock_stage_b_shape_cache_test_{}.bin",
            std::process::id()
        ));
        shape.save_to_file(&cache_path).expect("save_to_file");
        let loaded =
            crate::backend::StageBCompiledShape::load_from_file(&tables, &cache_path, n_slots)
                .expect("load_from_file");
        let _ = std::fs::remove_file(&cache_path);
        assert_eq!(shape.registry.digest(), loaded.registry.digest());
        assert_eq!(shape.circuit.digest(), loaded.circuit.digest());
        assert_eq!(shape.counts, loaded.counts);
        assert_eq!(shape.fixed_public, loaded.fixed_public);
        assert_eq!(shape.public_template, loaded.public_template);
        assert_eq!(shape.pub_input_indices, loaded.pub_input_indices);
        assert_eq!(shape.geometry.dense_words, loaded.geometry.dense_words);
        assert_eq!(shape.geometry.copy_classes, loaded.geometry.copy_classes);
    }
}
