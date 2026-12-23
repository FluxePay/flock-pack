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

pub(crate) const CONST_CACHE_SHARDS: usize = 64;

#[inline(always)]
pub(crate) fn const_cache_shard(v: F128) -> usize {
    let h = (v.lo ^ v.hi.rotate_left(17)).wrapping_mul(0x517c_c1b7_2722_0a95);
    ((h >> 58) as usize) & (CONST_CACHE_SHARDS - 1)
}

/// Pre-deduplicates `vals` in exact first-occurrence order and partitions `(unique_idx, val)`
/// across the `CONST_CACHE_SHARDS` shards so repeated witness builds skip bucketing and
/// intra-batch deduplication completely.
pub(crate) fn prebucket_unique_consts(
    vals: &[F128],
) -> (Vec<F128>, Box<[Vec<(u32, F128)>; CONST_CACHE_SHARDS]>) {
    use rayon::prelude::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSlice};

    if vals.is_empty() {
        return (
            Vec::new(),
            Box::new(std::array::from_fn(|_| Vec::new())),
        );
    }
    let n = vals.len();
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
    let shard_firsts: Vec<Vec<(u32, F128)>> = (0..CONST_CACHE_SHARDS)
        .into_par_iter()
        .map(|s| {
            let est: usize = chunk_buckets.iter().map(|cb| cb[s].len()).sum();
            let mut seen: FastHashMap<F128, ()> =
                FastHashMap::with_capacity_and_hasher(est, BuildFxHasher);
            let mut out = Vec::with_capacity(est);
            for cb in &chunk_buckets {
                for &(idx, v) in &cb[s] {
                    if seen.insert(v, ()).is_none() {
                        out.push((idx, v));
                    }
                }
            }
            out
        })
        .collect();
    let total_unique: usize = shard_firsts.iter().map(Vec::len).sum();
    let mut is_first = vec![0u8; n];
    for list in &shard_firsts {
        for &(idx, _) in list {
            is_first[idx as usize] = 1;
        }
    }
    let mut unique_vals = Vec::with_capacity(total_unique);
    let mut shard_buckets: Box<[Vec<(u32, F128)>; CONST_CACHE_SHARDS]> =
        Box::new(std::array::from_fn(|s| Vec::with_capacity(shard_firsts[s].len())));
    for (idx, &flag) in is_first.iter().enumerate() {
        if flag != 0 {
            let v = vals[idx];
            let uid = unique_vals.len() as u32;
            unique_vals.push(v);
            shard_buckets[const_cache_shard(v)].push((uid, v));
        }
    }
    (unique_vals, shard_buckets)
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

use crate::akita_verifier_circuit::verify_akita_groups_proof_circuit;
use crate::sponge_circuit::KeccakSpongeCircuit;
use crate::stage_a_verifier::verify_stage_a_statement_circuit;
use akita_types::AkitaVerifierSetup;
use fluxe_batch_statement::config::FluxeBaseField;
use fluxe_batch_statement::layout::{PROTOCOL_VERSION, PublicMatrices};
use fluxe_stage_a_prover::{StageAProof, StageAPublicInputs};
use crate::tables::{
    F128LiftEvalTable, F128TowerMulTable, FactLookup256Table, FastBoolTernary64Table,
    Fp64CrtReduceTable, Fp64Ext2FoldTable, Fp64Ext2MulTable, Fp64Ext2SlotDotTable,
    Fp64ModAddSub2Table, Fp64ModAddSubTable, Fp64Mul2Table, Fp64PseudoMersenneMulTable,
    Fp64SlotDotTable, Fp64SmallCrtChunkTable, Fp64TailDotTable, GolombStepTable,
    KeccakF1600Table, LiftCoeffCheck32Table, Pack4x29Table, PairPack64Table, SMALL_CRT_M,
    Select256Table, SlotPack62Table, SparseToDense64Table, TernaryFsDeriveTable, WeightCrtTable,
    Word64CheckTable, Word64XorTable, fp64_add, fp64_mul, fp64_sub, keccak_f1600_native,
};

pub const NUM_TABLE_KINDS: usize = 28;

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
    Fp64SmallCrtChunk = 25,
    Fp64Ext2SlotDot = 26,
    Fp64CrtReduce = 27,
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
        Self::Fp64SmallCrtChunk,
        Self::Fp64Ext2SlotDot,
        Self::Fp64CrtReduce,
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
            Self::Fp64SmallCrtChunk => "Fp64SmallCrtChunk",
            Self::Fp64Ext2SlotDot => "Fp64Ext2SlotDot",
            Self::Fp64CrtReduce => "Fp64CrtReduce",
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
    pub small_crt_chunk: Fp64SmallCrtChunkTable,
    pub ext2_slot_dot: Fp64Ext2SlotDotTable,
    pub crt_reduce: Fp64CrtReduceTable,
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
            small_crt_chunk: Fp64SmallCrtChunkTable::new(),
            ext2_slot_dot: Fp64Ext2SlotDotTable::new(),
            crt_reduce: Fp64CrtReduceTable::new(),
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
            self.small_crt_chunk
                .table
                .to_table_type(Fp64SmallCrtChunkTable::io_schema()),
            self.ext2_slot_dot
                .table
                .to_table_type(Fp64Ext2SlotDotTable::io_schema()),
            self.crt_reduce
                .table
                .to_table_type(Fp64CrtReduceTable::io_schema()),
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

#[derive(Clone, Copy)]
pub(crate) struct WireEntry {
    pub(crate) val: F128,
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

#[derive(Clone, Debug)]
pub struct SmallCrtChunkRowData {
    pub x: [u64; SMALL_CRT_M],
}

#[derive(Clone, Debug)]
pub struct Ext2SlotDotChunkPrecomp {
    pub w: [[u64; SMALL_CRT_M]; 4],
    pub w_crt_odd: [[u128; SMALL_CRT_M]; 4],
    pub w_mod16: [[u128; 4]; 4],
    pub bw_odd: [u128; 4],
    pub bw_pow2: u64,
}

pub struct CachedPublicExt2SlotDotMatrix {
    pub num_cols: usize,
    pub len: usize,
    pub num_quads: usize,
    pub num_chunks: usize,
    pub tail_start: usize,
    /// Flat row-major `[q * num_chunks + c]` precomputed chunk descriptors (shared zero-clone via `Arc`).
    pub chunks: Vec<Ext2SlotDotChunkPrecomp>,
    pub tail_cols: Vec<Vec<u64>>,
    pub unique_consts: Vec<F128>,
    pub shard_buckets: Box<[Vec<(u32, F128)>; CONST_CACHE_SHARDS]>,
}

#[derive(Clone, Debug)]
pub struct Ext2SlotDotXChunkPrecomp {
    pub x_crt_odd: [[u128; SMALL_CRT_M]; 2],
    pub x_mod16: [[u128; 4]; 2],
    pub bx_odd: [u128; 2],
    pub bx_pow2: [u16; 2],
}

#[derive(Clone, Debug)]
pub struct Ext2SlotDotRowData {
    pub mat_idx: u32,
    pub chunk_idx: u32,
    pub x_chunk_idx: u32,
    pub acc_in_odd: [u128; 8],
    pub acc_in_pow2: u128,
}

#[derive(Clone, Debug)]
pub struct CrtReduceRowData {
    pub acc_prev: [u64; 8],
    pub dot_u192: [(u64, u128); 8],
    pub dot_crt_odd: [u128; 8],
    pub dot_crt_pow2: u128,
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
    pub small_crt_chunk_rows: Vec<SmallCrtChunkRowData>,
    pub ext2_slot_dot_rows: Vec<Ext2SlotDotRowData>,
    pub ext2_slot_dot_mats: Vec<std::sync::Arc<CachedPublicExt2SlotDotMatrix>>,
    pub ext2_slot_dot_x_chunks: Vec<Ext2SlotDotXChunkPrecomp>,
    pub crt_reduce_rows: Vec<CrtReduceRowData>,
    pub fixed_public: Vec<Option<F128>>,
    pub public_values: Vec<F128>,
    pub wire_classes: Vec<Vec<CellRef>>,
    pub wire_values: Vec<F128>,
    pub terminal_equations: usize,
    /// Value-level violations recorded while building (always 0 for `BuildMode::Honest`).
    pub violations: usize,
    pub first_violation: Option<String>,
    /// Native Stage-B public bindings (`FoldSponge` `PubWord` waves + `SpendCcs` `fee`),
    /// populated by `build_stage_b_*` and verified natively against `pubs` in `< 2 ms`.
    pub pub_bindings: Option<crate::stage_a_verifier::StageBPublicBindings>,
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
            self.small_crt_chunk_rows.len(),
            self.ext2_slot_dot_rows.len(),
            self.crt_reduce_rows.len(),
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
    wire_cells: Vec<Vec<CellRef>>,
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
    pub(crate) small_crt_chunk_rows: Vec<SmallCrtChunkRowData>,
    pub(crate) ext2_slot_dot_rows: Vec<Ext2SlotDotRowData>,
    pub(crate) ext2_slot_dot_mats: Vec<std::sync::Arc<CachedPublicExt2SlotDotMatrix>>,
    pub(crate) ext2_slot_dot_x_chunks: Vec<Ext2SlotDotXChunkPrecomp>,
    pub(crate) crt_reduce_rows: Vec<CrtReduceRowData>,
    pub(crate) ext2_mul_rows: Vec<Ext2MulRowData>,
    pub(crate) terminal_equations: usize,
}

impl<'a> TraceBuilder<'a> {
    #[cfg(test)]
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
            wire_cells: Vec::new(),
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
            small_crt_chunk_rows: Vec::new(),
            ext2_slot_dot_rows: Vec::new(),
            ext2_slot_dot_mats: Vec::new(),
            ext2_slot_dot_x_chunks: Vec::new(),
            crt_reduce_rows: Vec::new(),
            terminal_equations: 0,
        }
    }

    pub(crate) fn new_wire(&mut self, val: F128) -> WireId {
        let id = self.wires.len() as u32;
        self.wires.push(WireEntry { val });
        if self.record_wiring {
            self.wire_cells.push(Vec::new());
            self.uf_parent.push(id);
        }
        self.is_shared_const.push(false);
        WireId(id)
    }

    #[inline(always)]
    pub(crate) fn is_shared_const_wire(&self, w: WireId) -> bool {
        self.is_shared_const[w.0 as usize]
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
            self.wire_cells[w.0 as usize].push(CellRef::Gate {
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
                if self.record_wiring {
                    self.wire_cells.push(vec![CellRef::Public { idx: pub_idx }]);
                    self.uf_parent.push(id);
                }
                self.wires.push(WireEntry { val });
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
                self.wires.push(WireEntry { val: v });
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

    /// Ultra-fast batch `pub_const` registration for pre-deduplicated, pre-bucketed static
    /// constant tables (built once via [`prebucket_unique_consts`]). Preserves 100% bit-exact
    /// `public_values`, `fixed_public`, `wires`, and `const_cache` order.
    pub(crate) fn pub_const_batch_prebucketed(
        &mut self,
        unique_vals: &[F128],
        shard_buckets: &[Vec<(u32, F128)>; CONST_CACHE_SHARDS],
    ) {
        use rayon::prelude::{
            IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
            IntoParallelRefMutIterator, ParallelIterator,
        };
        if unique_vals.is_empty() {
            return;
        }
        if unique_vals.len() < 4096 || self.record_wiring {
            for &v in unique_vals {
                let _ = self.pub_const(v);
            }
            return;
        }
        let n = unique_vals.len();
        let shard_new_lists: Vec<Vec<(u32, F128)>> = (0..CONST_CACHE_SHARDS)
            .into_par_iter()
            .map(|s| {
                let existing = &self.const_cache[s];
                let bucket = &shard_buckets[s];
                let mut newly = Vec::with_capacity(bucket.len());
                for &(idx, v) in bucket {
                    if !existing.contains_key(&v) {
                        newly.push((idx, v));
                    }
                }
                newly
            })
            .collect();
        let total_new: usize = shard_new_lists.iter().map(Vec::len).sum();
        if total_new == 0 {
            return;
        }
        self.fixed_public.reserve(total_new);
        self.public_values.reserve(total_new);
        self.wires.reserve(total_new);
        self.is_shared_const.reserve(total_new);

        use rayon::prelude::ParallelExtend;
        if total_new == n {
            let base_wire = self.wires.len() as u32;
            let pv = &mut self.public_values;
            let fp = &mut self.fixed_public;
            let wr = &mut self.wires;
            let isc = &mut self.is_shared_const;
            let cc = &mut self.const_cache;
            rayon::join(
                || {
                    pv.par_extend(unique_vals.par_iter().copied());
                    fp.par_extend(unique_vals.par_iter().map(|&v| Some(v)));
                    wr.par_extend(unique_vals.par_iter().map(|&v| WireEntry { val: v }));
                    isc.resize(isc.len() + n, true);
                },
                || {
                    cc.par_iter_mut()
                        .zip(shard_buckets.par_iter())
                        .for_each(|(map, bucket)| {
                            if !bucket.is_empty() {
                                map.reserve(bucket.len());
                                for &(idx, v) in bucket {
                                    map.insert(v, WireId(base_wire + idx));
                                }
                            }
                        });
                },
            );
            return;
        }

        let n_collided = n - total_new;
        if n_collided * 8 <= n {
            // Sparse collisions: collect the collided indices in parallel across shards,
            // then directly fill `pv`/`fp`/`wr` spare capacity in parallel chunks while
            // inserting into `const_cache` concurrently.
            let per_shard_collided: Vec<Vec<u32>> = (0..CONST_CACHE_SHARDS)
                .into_par_iter()
                .map(|s| {
                    let bucket = &shard_buckets[s];
                    let newly = &shard_new_lists[s];
                    let mut col = Vec::with_capacity(bucket.len() - newly.len());
                    if newly.len() < bucket.len() {
                        let mut ni = 0usize;
                        for &(idx, _) in bucket {
                            if ni < newly.len() && newly[ni].0 == idx {
                                ni += 1;
                            } else {
                                col.push(idx);
                            }
                        }
                    }
                    col
                })
                .collect();
            let mut collided: Vec<u32> = Vec::with_capacity(n_collided);
            for col in per_shard_collided {
                collided.extend_from_slice(&col);
            }
            if n_collided > 16384 {
                use rayon::slice::ParallelSliceMut;
                collided.par_sort_unstable();
            } else {
                collided.sort_unstable();
            }
            debug_assert_eq!(collided.len(), n_collided);

            let base_wire = self.wires.len() as u32;
            let pv = &mut self.public_values;
            let fp = &mut self.fixed_public;
            let wr = &mut self.wires;
            let isc = &mut self.is_shared_const;
            let cc = &mut self.const_cache;
            rayon::join(
                || {
                    const CHUNK: usize = 32_768;
                    let num_chunks = n.div_ceil(CHUNK);
                    let old_pv = pv.len();
                    let old_fp = fp.len();
                    let old_wr = wr.len();
                    let mut pv_rem = &mut pv.spare_capacity_mut()[..total_new];
                    let mut fp_rem = &mut fp.spare_capacity_mut()[..total_new];
                    let mut wr_rem = &mut wr.spare_capacity_mut()[..total_new];
                    let mut chunk_jobs = Vec::with_capacity(num_chunks);
                    for c in 0..num_chunks {
                        let lo = c * CHUNK;
                        let hi = (lo + CHUNK).min(n);
                        let c_lo = collided.partition_point(|&x| (x as usize) < lo);
                        let c_hi = collided.partition_point(|&x| (x as usize) < hi);
                        let chunk_new = (hi - lo) - (c_hi - c_lo);
                        let (pv_c, pv_rest) = pv_rem.split_at_mut(chunk_new);
                        let (fp_c, fp_rest) = fp_rem.split_at_mut(chunk_new);
                        let (wr_c, wr_rest) = wr_rem.split_at_mut(chunk_new);
                        pv_rem = pv_rest;
                        fp_rem = fp_rest;
                        wr_rem = wr_rest;
                        if chunk_new > 0 {
                            chunk_jobs.push((lo, hi, c_lo, c_hi, pv_c, fp_c, wr_c));
                        }
                    }
                    debug_assert!(pv_rem.is_empty());
                    chunk_jobs
                        .into_par_iter()
                        .for_each(|(lo, hi, c_lo, c_hi, pv_c, fp_c, wr_c)| {
                            let mut out_pos = 0usize;
                            let mut prev = lo;
                            for &c_idx in &collided[c_lo..c_hi] {
                                let c_u = c_idx as usize;
                                for &v in &unique_vals[prev..c_u] {
                                    pv_c[out_pos].write(v);
                                    fp_c[out_pos].write(Some(v));
                                    wr_c[out_pos].write(WireEntry { val: v });
                                    out_pos += 1;
                                }
                                prev = c_u + 1;
                            }
                            for &v in &unique_vals[prev..hi] {
                                pv_c[out_pos].write(v);
                                fp_c[out_pos].write(Some(v));
                                wr_c[out_pos].write(WireEntry { val: v });
                                out_pos += 1;
                            }
                            debug_assert_eq!(out_pos, pv_c.len());
                        });
                    // SAFETY: every element in `0..total_new` of spare capacity was initialized once.
                    unsafe {
                        pv.set_len(old_pv + total_new);
                        fp.set_len(old_fp + total_new);
                        wr.set_len(old_wr + total_new);
                    }
                    isc.resize(isc.len() + total_new, true);
                },
                || {
                    cc.par_iter_mut()
                        .zip(shard_new_lists.par_iter())
                        .for_each(|(map, newly)| {
                            if !newly.is_empty() {
                                map.reserve(newly.len());
                                let mut ci = 0usize;
                                let clen = collided.len();
                                for &(idx, v) in newly {
                                    if ci < clen && collided[ci] < idx {
                                        ci += collided[ci..].partition_point(|&c| c < idx);
                                    }
                                    map.insert(v, WireId(base_wire + idx - ci as u32));
                                }
                            }
                        });
                },
            );
            return;
        }

        // Dense collisions: gather only the `total_new` surviving `(idx, val)` pairs,
        // parallel-sort by `idx`, then extend `pv`/`fp`/`wr` and insert into `const_cache`
        // concurrently.
        let mut all_new: Vec<(u32, F128)> = Vec::with_capacity(total_new);
        for newly in &shard_new_lists {
            all_new.extend_from_slice(newly);
        }
        {
            use rayon::slice::ParallelSliceMut;
            all_new.par_sort_unstable_by_key(|&(idx, _)| idx);
        }
        let base_wire = self.wires.len() as u32;
        let pv = &mut self.public_values;
        let fp = &mut self.fixed_public;
        let wr = &mut self.wires;
        let isc = &mut self.is_shared_const;
        let cc = &mut self.const_cache;
        rayon::join(
            || {
                pv.par_extend(all_new.par_iter().map(|&(_, v)| v));
                fp.par_extend(all_new.par_iter().map(|&(_, v)| Some(v)));
                wr.par_extend(all_new.par_iter().map(|&(_, v)| WireEntry { val: v }));
                isc.resize(isc.len() + total_new, true);
            },
            || {
                const CHUNK: usize = 8192;
                let num_chunks = total_new.div_ceil(CHUNK);
                let chunk_buckets: Vec<[Vec<(F128, WireId)>; CONST_CACHE_SHARDS]> =
                    (0..num_chunks)
                        .into_par_iter()
                        .map(|c| {
                            let lo = c * CHUNK;
                            let hi = (lo + CHUNK).min(total_new);
                            let mut local: [Vec<(F128, WireId)>; CONST_CACHE_SHARDS] =
                                std::array::from_fn(|_| Vec::new());
                            for (off, &(_, v)) in all_new[lo..hi].iter().enumerate() {
                                local[const_cache_shard(v)]
                                    .push((v, WireId(base_wire + (lo + off) as u32)));
                            }
                            local
                        })
                        .collect();
                cc.par_iter_mut().enumerate().for_each(|(s, map)| {
                    let add: usize = chunk_buckets.iter().map(|cb| cb[s].len()).sum();
                    if add > 0 {
                        map.reserve(add);
                        for cb in &chunk_buckets {
                            for &(v, w) in &cb[s] {
                                map.insert(v, w);
                            }
                        }
                    }
                });
            },
        );
    }

    /// Merges a witness-only worker `TraceBuilder` chunk into `self` in deterministic order.
    /// Replays `chunk.public_values` via `pub_const` (caller must guarantee `chunk` only emitted
    /// `pub_const`, never `pub_input` or `sink_const`) and appends all table row vectors verbatim.
    pub(crate) fn merge_witness_chunk(&mut self, mut chunk: TraceBuilder<'_>) {
        debug_assert!(!self.record_wiring && !chunk.record_wiring);
        debug_assert!(chunk
            .sink_const_cache
            .keys()
            .all(|k| *k == F128::ZERO || *k == F128::ONE));
        debug_assert!(chunk.slot_dot_chunks.is_empty());
        debug_assert!(chunk.ext2_slot_dot_mats.is_empty());
        debug_assert!(chunk.ext2_slot_dot_x_chunks.is_empty());
        debug_assert!(chunk.f128_lift_eval_precomps.is_empty());
        debug_assert!(chunk.fast_bool_ternary64_weights.is_empty());
        for &v in &chunk.public_values {
            let _ = self.pub_const(v);
        }
        self.blake3_rows.append(&mut chunk.blake3_rows);
        self.ternary_rows.append(&mut chunk.ternary_rows);
        self.slot_pack_rows.append(&mut chunk.slot_pack_rows);
        self.slot_dot_rows.append(&mut chunk.slot_dot_rows);
        self.tail_dot_rows.append(&mut chunk.tail_dot_rows);
        self.ext2_fold_rows.append(&mut chunk.ext2_fold_rows);
        self.ext2_mul_rows.append(&mut chunk.ext2_mul_rows);
        self.weight_crt_rows.append(&mut chunk.weight_crt_rows);
        self.pack_4x29_rows.append(&mut chunk.pack_4x29_rows);
        self.mul_rows.append(&mut chunk.mul_rows);
        self.mul2_rows.append(&mut chunk.mul2_rows);
        self.add_sub_rows.append(&mut chunk.add_sub_rows);
        self.add_sub2_rows.append(&mut chunk.add_sub2_rows);
        self.keccak_rows.append(&mut chunk.keccak_rows);
        self.xor_rows.append(&mut chunk.xor_rows);
        self.pair_pack_rows.append(&mut chunk.pair_pack_rows);
        self.word_check_rows.append(&mut chunk.word_check_rows);
        self.golomb_step_rows.append(&mut chunk.golomb_step_rows);
        self.select256_rows.append(&mut chunk.select256_rows);
        self.sparse_to_dense64_rows
            .append(&mut chunk.sparse_to_dense64_rows);
        self.f128_tower_mul_rows
            .append(&mut chunk.f128_tower_mul_rows);
        self.f128_lift_eval_rows
            .append(&mut chunk.f128_lift_eval_rows);
        self.lift_coeff_check32_rows
            .append(&mut chunk.lift_coeff_check32_rows);
        self.fast_bool_ternary64_rows
            .append(&mut chunk.fast_bool_ternary64_rows);
        self.fact_lookup256_rows
            .append(&mut chunk.fact_lookup256_rows);
        self.small_crt_chunk_rows
            .append(&mut chunk.small_crt_chunk_rows);
        self.ext2_slot_dot_rows
            .append(&mut chunk.ext2_slot_dot_rows);
        self.crt_reduce_rows.append(&mut chunk.crt_reduce_rows);
        self.terminal_equations += chunk.terminal_equations;
        self.violations += chunk.violations;
        if self.first_violation.is_none() {
            self.first_violation = chunk.first_violation;
        }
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
            self.wire_cells[w.0 as usize].push(CellRef::Public { idx: pub_idx });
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
            self.wire_cells[w.0 as usize].push(CellRef::Public { idx: pub_idx });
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
            self.small_crt_chunk_rows.len(),
            self.ext2_slot_dot_rows.len(),
            self.crt_reduce_rows.len(),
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
                    let cells = std::mem::take(&mut self.wire_cells[i]);
                    self.wire_cells[root].extend(cells);
                }
            }
            let vals: Vec<F128> = self.wires.iter().map(|w| w.val).collect();
            (vals, self.wire_cells)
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
            small_crt_chunk_rows: self.small_crt_chunk_rows,
            ext2_slot_dot_rows: self.ext2_slot_dot_rows,
            ext2_slot_dot_mats: self.ext2_slot_dot_mats,
            ext2_slot_dot_x_chunks: self.ext2_slot_dot_x_chunks,
            crt_reduce_rows: self.crt_reduce_rows,
            fixed_public: self.fixed_public,
            public_values: self.public_values,
            wire_classes,
            wire_values,
            terminal_equations: self.terminal_equations,
            violations: self.violations,
            first_violation: self.first_violation,
            pub_bindings: None,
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

// ============================================================================
// Canonical Stage-B Pipeline (`t=24, K2=4, m_s=32, nv_G=18+logN`)
// ============================================================================

/// Canonical Stage-B statement (`K1=4, K2=4, m_s=32`, `Poseidon2` `t=24`, `nv_G=18+log2(N)`).
pub struct StageBStatement<'a> {
    /// Client public params (`circuit`, `fold`, `seed_32b`).
    pub pp: &'a pq_lnps_zk::ClientPublicParams,
    /// Public matrices (`A_1`, `A_0`, `delta`, `A_ring`, `matrix_seed`).
    pub matrices: &'a PublicMatrices,
    /// Pinned B3 3-slot Akita verifier setup (`fluxe_fp64_n65536.aks`).
    pub verifier_setup: &'a AkitaVerifierSetup<FluxeBaseField>,
    /// Stage-A public inputs (`n_slots`, `nv_g`, `nv_v`, `matrix_seed`, `d_pub`, `commit_{g,v}`, `public_check`, `digests_check`).
    pub stage_a_pub: &'a StageAPublicInputs,
    /// Stage-A proof (`gkr_messages`, `binary_batch_rounds`, `v_h`, `selection_bytes`, `embedded_transcript`).
    pub stage_a_proof: &'a StageAProof,
    /// Batch public inputs `pub_0..pub_{N-1}` (verified natively by the outer Stage-B verifier via
    /// `D_pub` + `VPublicBinding` + `StageBPublicBindings` + `digests_check` at 0 extra dense words).
    pub pubs: &'a [pq_wire::PublicInputs],
    /// Batch public Ajtai digests `digests_0..digests_{N-1}` verified natively via
    /// `digests_check.verify_native(pubs, digests)`.
    pub digests: &'a [pq_spend_circuit::SpendPublicDigests],
}

/// Builds a full Stage-B trace (including copy-constraint wiring) for one-time
/// batch-invariant [`crate::backend::StageBCompiledShape`] compilation.
pub fn build_stage_b_trace(st: &StageBStatement<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_trace_inner(wcrt, st, mode, true)
}

/// Fast per-batch witness-only Stage-B trace builder (skips union-find wiring construction,
/// producing bit-identical table rows and `public_values` to [`build_stage_b_trace`]).
pub fn build_stage_b_witness_only(st: &StageBStatement<'_>, mode: BuildMode) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_trace_inner(wcrt, st, mode, false)
}

/// Intermediate Stage-B witness state produced after verifying the Stage-A statement
/// (`A1 + A2 + A3 + A4 + SC_V`), ready to overlap with Stage-A Akita PCS proving and finish
/// via [`build_stage_b_witness_part2_pcs`].
pub struct StageBWitnessPart1 {
    tb: TraceBuilder<'static>,
    ks: KeccakSpongeCircuit,
    out: crate::stage_a_verifier::StageACircuitOutput,
    n_slots: usize,
}

/// Half 1 of Stage-B witness-only trace build: runs `verify_stage_a_statement_circuit` using
/// only the Stage-A statement outputs + transcript prefix (can run concurrently with Stage-A PCS!).
#[allow(clippy::too_many_arguments)]
pub fn build_stage_b_witness_part1_stmt(
    pp: &pq_lnps_zk::ClientPublicParams,
    matrices: &PublicMatrices,
    stage_a_pub: &StageAPublicInputs,
    statement_proof: &fluxe_batch_statement::statement::BatchStatementProof,
    statement_transcript_prefix: &[u8],
    statement_proof_bytes: usize,
    pubs: &[pq_wire::PublicInputs],
    mode: BuildMode,
) -> StageBWitnessPart1 {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_part1_inner(
        wcrt,
        pp,
        matrices,
        stage_a_pub,
        statement_proof,
        statement_transcript_prefix,
        statement_proof_bytes,
        pubs,
        mode,
        false,
    )
}

/// Half 2 of Stage-B witness-only trace build: finishes the 2-group `(G, V)` Akita PCS verifier
/// tail from [`StageBWitnessPart1`], producing a `PqTrace` bit-identical to [`build_stage_b_witness_only`].
pub fn build_stage_b_witness_part2_pcs(
    part1: StageBWitnessPart1,
    verifier_setup: &AkitaVerifierSetup<FluxeBaseField>,
    stage_a_pub: &StageAPublicInputs,
    selection_bytes: &[u8],
    embedded_transcript: &[u8],
) -> PqTrace {
    let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
    build_stage_b_part2_inner(
        wcrt,
        part1,
        verifier_setup,
        stage_a_pub,
        selection_bytes,
        embedded_transcript,
    )
}

/// Verifier-side Stage-B circuit + public-value rebuild from the public statement.
pub fn build_stage_b_verifier_trace(st: &StageBStatement<'_>) -> PqTrace {
    build_stage_b_trace(st, BuildMode::VerifierShape)
}

/// Builds the exact batch-invariant Stage-B circuit shape trace directly from the pinned
/// B3 catalog row `(nv_G, nv_V)` + `verifier_setup` + `matrices` without needing a live Stage-A proof.
pub fn build_stage_b_shape_trace(
    pp: &pq_lnps_zk::ClientPublicParams,
    matrices: &PublicMatrices,
    verifier_setup: &AkitaVerifierSetup<FluxeBaseField>,
    n_slots: usize,
) -> PqTrace {
    use akita_config::TrustedScheduleCatalog;
    use akita_params::{
        ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest,
    };
    use akita_serialization::{AkitaSerialize, Compress};
    use akita_types::{Commitment, CommittedGroup, RingVec};
    use fluxe_batch_statement::config::{
        FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
    };
    use fluxe_batch_statement::layout::batch_nv_gv;
    use fluxe_batch_statement::statement::{
        BatchDigestsCheck, BatchPublicCheck, BatchStatementProof,
    };
    use fluxe_keccak_gkr::F as Gf128;
    use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
    use jolt_field::Zero;

    let (nv_g, nv_v) = batch_nv_gv(n_slots).expect("supported batch size");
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
            panic!("catalog missing 2-group (nv_G={nv_g}, nv_V={nv_v}) schedule row")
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

    let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE).expect("ChainShape");
    let statement_proof = BatchStatementProof {
        gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
        binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
        v_h: Gf128::ZERO,
    };
    let stage_a_pub = StageAPublicInputs {
        protocol_version: PROTOCOL_VERSION,
        n_slots,
        nv_g,
        nv_v,
        matrix_seed: matrices.matrix_seed,
        d_pub: [0u8; 32],
        commit_g_bytes,
        commit_v_bytes,
        public_check: BatchPublicCheck {
            r_bot: vec![Gf128::ZERO; log_n],
            w_bot_pub: vec![Gf128::ZERO; 15 * 64],
            v_pub_bot: Gf128::ZERO,
            r_b1: vec![Gf128::ZERO; log_n],
            w_b1_pub: vec![Gf128::ZERO; 6 * 64],
            v_pub_b1: Gf128::ZERO,
        },
        digests_check: BatchDigestsCheck {
            r_dig_slot: vec![FluxeExtField::zero(); log_n],
            r_dig_idx: vec![FluxeExtField::zero(); 7],
            v_dig_claim: FluxeExtField::zero(),
        },
    };
    let stage_a_proof = StageAProof {
        selection_bytes,
        statement_proof,
        embedded_transcript: vec![0u8; 8 * 1024 * 1024],
        statement_proof_bytes: 0,
        pcs_proof_bytes: 0,
    };
    let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
    let st = StageBStatement {
        pp,
        matrices,
        verifier_setup,
        stage_a_pub: &stage_a_pub,
        stage_a_proof: &stage_a_proof,
        pubs: &pubs,
        digests: &[],
    };
    build_stage_b_trace(&st, BuildMode::VerifierShape)
}

pub(crate) fn validate_stage_b_metadata(
    st: &StageBStatement<'_>,
) -> Result<(usize, usize), String> {
    let pa = st.stage_a_pub;
    if pa.protocol_version != PROTOCOL_VERSION {
        return Err(format!(
            "StageBStatement requires protocol_version == {PROTOCOL_VERSION}, got {}",
            pa.protocol_version
        ));
    }
    let (expected_nv_g, expected_nv_v) =
        fluxe_batch_statement::layout::batch_nv_gv(pa.n_slots).map_err(|e| {
            format!("invalid Stage-A n_slots {}: {e}", pa.n_slots)
        })?;
    if pa.nv_g != expected_nv_g || pa.nv_v != expected_nv_v {
        return Err(format!(
            "Stage-A geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={}",
            pa.nv_g, pa.nv_v, pa.n_slots
        ));
    }
    if st.pubs.len() != pa.n_slots {
        return Err(format!(
            "StageBStatement pubs.len() {} != n_slots {}",
            st.pubs.len(),
            pa.n_slots
        ));
    }
    Ok((expected_nv_g, expected_nv_v))
}

pub(crate) fn try_build_stage_b_verifier_trace(
    st: &StageBStatement<'_>,
) -> Result<PqTrace, String> {
    validate_stage_b_metadata(st)?;
    Ok(build_stage_b_verifier_trace(st))
}

#[allow(clippy::too_many_arguments)]
fn build_stage_b_part1_inner(
    wcrt: &'static WeightCrtTable,
    pp: &pq_lnps_zk::ClientPublicParams,
    matrices: &PublicMatrices,
    pa: &StageAPublicInputs,
    statement_proof: &fluxe_batch_statement::statement::BatchStatementProof,
    statement_transcript: &[u8],
    statement_proof_bytes: usize,
    pubs: &[pq_wire::PublicInputs],
    mode: BuildMode,
    record_wiring: bool,
) -> StageBWitnessPart1 {
    let n = pa.n_slots;
    let (expected_nv_g, expected_nv_v) =
        fluxe_batch_statement::layout::batch_nv_gv(n).unwrap_or_else(|e| {
            panic!("invalid Stage-A n_slots {n}: {e}");
        });
    assert_eq!(pubs.len(), n, "StageBStatement pubs.len() != n_slots");
    if mode != BuildMode::Lenient {
        assert_eq!(
            pa.protocol_version, PROTOCOL_VERSION,
            "StageBStatement requires protocol_version == {PROTOCOL_VERSION}, got {}",
            pa.protocol_version
        );
        assert!(
            pa.nv_g == expected_nv_g && pa.nv_v == expected_nv_v,
            "Stage-A geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={n}",
            pa.nv_g, pa.nv_v
        );
    }

    let mut tb = if record_wiring {
        TraceBuilder::new_with_mode(wcrt, mode)
    } else {
        let mut tb = TraceBuilder::new_witness_only(wcrt, mode);
        if n >= 1024 {
            tb.wires.reserve(10_500_000);
            tb.is_shared_const.reserve(10_500_000);
            tb.public_values.reserve(3_500_000);
            tb.fixed_public.reserve(3_500_000);
            tb.ext2_slot_dot_rows.reserve(45_000);
            tb.small_crt_chunk_rows.reserve(6_000);
            tb.crt_reduce_rows.reserve(6_000);
            tb.fast_bool_ternary64_rows.reserve(220_000);
            tb.blake3_rows.reserve(120_000);
            tb.ext2_mul_rows.reserve(700_000);
            tb.pair_pack_rows.reserve(1_250_000);
            tb.add_sub_rows.reserve(750_000);
            tb.add_sub2_rows.reserve(660_000);
            tb.word_check_rows.reserve(480_000);
            tb.mul_rows.reserve(420_000);
            tb.mul2_rows.reserve(270_000);
            tb.f128_tower_mul_rows.reserve(210_000);
            tb.fact_lookup256_rows.reserve(190_000);
            tb.xor_rows.reserve(140_000);
        }
        tb
    };
    if mode == BuildMode::Lenient {
        tb.soft_assert(pa.protocol_version == PROTOCOL_VERSION, || {
            format!(
                "StageBStatement requires protocol_version == {PROTOCOL_VERSION}, got {}",
                pa.protocol_version
            )
        });
        tb.soft_assert(pa.nv_g == expected_nv_g && pa.nv_v == expected_nv_v, || {
            format!(
                "Stage-A geometry mismatch: (nv_g, nv_v)=({}, {}) != expected ({expected_nv_g}, {expected_nv_v}) for n_slots={n}",
                pa.nv_g, pa.nv_v
            )
        });
    }

    // 1. Dynamic batch-invariant public inputs (exact order matched by `extract_public_values`):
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
            u64::from_le_bytes(matrices.matrix_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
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

    // 2. Complete Stage-A Statement Verifier (`A1 + A2 + A3 + A4` + `SC_V`):
    let mut ks = KeccakSpongeCircuit::new_standalone_verifier_with_session(&mut tb, n, d_pub_w);
    let out = verify_stage_a_statement_circuit(
        &mut tb,
        wcrt,
        &mut ks,
        pp,
        matrices,
        n,
        d_pub_w,
        &seed_wires,
        &commit_g_words,
        pa.commit_g_bytes.len(),
        &commit_v_words,
        pa.commit_v_bytes.len(),
        statement_transcript,
        statement_proof,
        pubs,
    );
    tb.profile("Stage-A statement (Keccak-GKR + Lift + 8-wave P2(t=24) + CCS + FoldAlg + SC_A1..PAR + FastBool + SC_V)");
    let cursor = ks.proof_cursor;
    tb.soft_assert(cursor == statement_proof_bytes, || {
        format!("Stage-A statement transcript length {cursor} != {statement_proof_bytes}")
    });

    StageBWitnessPart1 {
        tb,
        ks,
        out,
        n_slots: n,
    }
}

fn build_stage_b_part2_inner(
    wcrt: &WeightCrtTable,
    mut part1: StageBWitnessPart1,
    verifier_setup: &AkitaVerifierSetup<FluxeBaseField>,
    pa: &StageAPublicInputs,
    selection_bytes: &[u8],
    embedded_transcript: &[u8],
) -> PqTrace {
    let setup_seed_bytes = verifier_setup.expanded().descriptor().setup_seed.seed;
    let setup_seed_wires: [WireId; 4] = std::array::from_fn(|i| {
        part1.tb.pub_const(F128::new(
            u64::from_le_bytes(setup_seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
            0,
        ))
    });
    let root_groups = [
        (
            &pa.commit_g_bytes[..],
            part1.out.g_point_lsb.as_slice(),
            part1.out.g_negated_eval,
        ),
        (
            &pa.commit_v_bytes[..],
            part1.out.v_point_lsb.as_slice(),
            part1.out.v_eval,
        ),
    ];
    verify_akita_groups_proof_circuit(
        &mut part1.tb,
        &mut part1.ks,
        wcrt,
        &setup_seed_wires,
        verifier_setup,
        selection_bytes,
        embedded_transcript,
        &root_groups,
    );
    let cursor = part1.ks.proof_cursor;
    part1.tb.soft_assert(cursor == embedded_transcript.len(), || {
        format!(
            "Stage-A transcript has {} trailing unread bytes",
            embedded_transcript.len().saturating_sub(cursor)
        )
    });

    part1.tb.profile("Stage-A 2-group (G, V) Akita PCS tail");
    let mut trace = part1.tb.finish(part1.n_slots, Vec::new());
    trace.pub_bindings = Some(part1.out.pub_bindings);
    trace
}

fn build_stage_b_trace_inner(
    wcrt: &'static WeightCrtTable,
    st: &StageBStatement<'_>,
    mode: BuildMode,
    record_wiring: bool,
) -> PqTrace {
    let proof = st.stage_a_proof;
    let part1 = build_stage_b_part1_inner(
        wcrt,
        st.pp,
        st.matrices,
        st.stage_a_pub,
        &proof.statement_proof,
        &proof.embedded_transcript,
        proof.statement_proof_bytes,
        st.pubs,
        mode,
        record_wiring,
    );
    build_stage_b_part2_inner(
        wcrt,
        part1,
        st.verifier_setup,
        st.stage_a_pub,
        &proof.selection_bytes,
        &proof.embedded_transcript,
    )
}

#[cfg(test)]
mod perf_profile_tests {
    use super::*;

    #[test]
    #[ignore]
    fn profile_n65536_trace_and_tables() {
        use akita_config::TrustedScheduleCatalog;
        use akita_params::{ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest};
        use akita_serialization::{AkitaSerialize, Compress};
        use akita_types::{Commitment, CommittedGroup, RingVec};
        use fluxe_batch_statement::config::{
            FluxeBaseField, FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
        };
        use fluxe_batch_statement::layout::{PublicMatrices, batch_nv_gv};
        use fluxe_batch_statement::statement::{
            BatchDigestsCheck, BatchPublicCheck, BatchStatementProof,
        };
        use fluxe_keccak_gkr::F as Gf128;
        use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
        use fluxe_stage_a_prover::StageAProver;
        use jolt_field::Zero;
        use pq_lnps_zk::ClientPublicParams;

        let n_slots = 65_536usize;
        let (nv_g, nv_v) = batch_nv_gv(n_slots).unwrap();
        let log_n = n_slots.ilog2() as usize;
        let pp = ClientPublicParams::from_seed([0x42u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);
        let prover = StageAProver::from_pinned_catalog(nv_g).unwrap();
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
        let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE).unwrap();
        let statement_proof = BatchStatementProof {
            gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
            binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
            v_h: Gf128::ZERO,
        };
        let stage_a_pub = StageAPublicInputs {
            protocol_version: PROTOCOL_VERSION,
            n_slots,
            nv_g,
            nv_v,
            matrix_seed: matrices.matrix_seed,
            d_pub: [0u8; 32],
            commit_g_bytes,
            commit_v_bytes,
            public_check: BatchPublicCheck {
                r_bot: vec![Gf128::ZERO; log_n],
                w_bot_pub: vec![Gf128::ZERO; 15 * 64],
                v_pub_bot: Gf128::ZERO,
                r_b1: vec![Gf128::ZERO; log_n],
                w_b1_pub: vec![Gf128::ZERO; 6 * 64],
                v_pub_b1: Gf128::ZERO,
            },
            digests_check: BatchDigestsCheck {
                r_dig_slot: vec![FluxeExtField::zero(); log_n],
                r_dig_idx: vec![FluxeExtField::zero(); 7],
                v_dig_claim: FluxeExtField::zero(),
            },
        };
        let stage_a_proof = StageAProof {
            selection_bytes,
            statement_proof,
            embedded_transcript: vec![0u8; 8 * 1024 * 1024],
            statement_proof_bytes: 0,
            pcs_proof_bytes: 0,
        };
        let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
        let st = StageBStatement {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &stage_a_pub,
            stage_a_proof: &stage_a_proof,
            pubs: &pubs,
            digests: &[],
        };

        let t0 = std::time::Instant::now();
        let trace1 = build_stage_b_witness_only(&st, BuildMode::VerifierShape);
        let dt1 = t0.elapsed().as_secs_f64() * 1e3;
        drop(trace1);
        let t1 = std::time::Instant::now();
        let trace = build_stage_b_witness_only(&st, BuildMode::VerifierShape);
        let dt = t1.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "\n=== N=65536 build_stage_b_witness_only: cold={dt1:.1}ms warm={dt:.1}ms | slot_dot_chunks={} fast_bool_weights={} public_values={} ===",
            trace.slot_dot_chunks.len(),
            trace.fast_bool_ternary64_weights.len(),
            trace.public_values.len(),
        );
        let nu = trace.min_nu();
        let registry = Registry::new(tables.table_types(), nu);
        let counts = trace.counts_for(&tables);
        let union = UnionInstance::new(&registry, counts.clone());
        let num_gate_slots: usize = registry.types().iter().map(|t| t.io_schema.len()).sum();
        let num_pub_slots = trace.public_values.len().div_ceil(1usize << nu);
        let c_bits = (num_gate_slots + num_pub_slots)
            .max(1)
            .next_power_of_two()
            .trailing_zeros() as usize;
        let mu = nu + c_bits;
        eprintln!(
            "=== N=65536 GEOMETRY: dense_words={} ({:.2}M) committed_words={} dense_m={} | nu={} (cap={}) gate_slots={} pub_slots={} c={} mu={} copy_cells={} ===",
            union.dense_words(),
            union.dense_words() as f64 / 1e6,
            union.committed_words(),
            union.dense_m(),
            nu,
            1usize << nu,
            num_gate_slots,
            num_pub_slots,
            c_bits,
            mu,
            1usize << mu,
        );
        let raw_counts = trace.raw_counts();
        let raw_types = tables.raw_table_types();
        for kind in TableKind::ALL {
            let n_t = raw_counts[kind as usize];
            if n_t == 0 {
                continue;
            }
            let ty = &raw_types[kind as usize];
            let used_cols = ty.useful_bits.div_ceil(128);
            let table_dense_words = n_t * used_cols;
            if kind == TableKind::Blake3 {
                eprintln!(
                    "  {:24} n_t={:8} used_cols={:4} dense_words={:9} ({:6.2}M) [Blake3Gpu]",
                    kind.name(),
                    n_t,
                    used_cols,
                    table_dense_words,
                    table_dense_words as f64 / 1e6
                );
                continue;
            }
            let (prog, _one, gates_len) = crate::backend::program_for_kind(&tables, kind);
            let sources_len = match &prog.tape {
                crate::tables::ProgramTape::Compact { sources, .. } => sources.len(),
                crate::tables::ProgramTape::Wide { sources, .. } => sources.len(),
            };
            let smem_ab = 12672 + prog.num_regs * 128;
            let spills = if kind == TableKind::KeccakF1600 {
                "KecGpu"
            } else if smem_ab > 101376 {
                "SPILL!"
            } else {
                "smem"
            };
            let tiles = (n_t + 1023) / 1024;
            let work = (gates_len as u64) * (tiles as u64);
            eprintln!(
                "  {:24} n_t={:8} cols={:4} dw={:6.2}M tiles={:4} gates={:7} srcs={:8} in_regs={:6} regs={:6} ({:6}) work={:7.2}M",
                kind.name(),
                n_t,
                used_cols,
                table_dense_words as f64 / 1e6,
                tiles,
                gates_len,
                sources_len,
                prog.num_input_regs,
                prog.num_regs,
                spills,
                work as f64 / 1e6,
            );
        }

        // Analyze register access heatmap for top spilling tables
        for kind in [
            TableKind::Fp64Ext2SlotDot,
            TableKind::Fp64SmallCrtChunk,
            TableKind::Fp64CrtReduce,
            TableKind::Fp64SlotDot,
            TableKind::Fp64Ext2Mul,
            TableKind::FastBoolTernary64,
            TableKind::Fp64Mul2,
            TableKind::Fp64PseudoMersenneMul,
            TableKind::KeccakF1600,
        ] {
            let (prog, _, _) = crate::backend::program_for_kind(&tables, kind);
            if let crate::tables::ProgramTape::Compact { gates, sources } = &prog.tape {
                let sink = prog.num_regs - 1;
                let mut cnt = vec![0u64; prog.num_regs];
                let mut cur = 0usize;
                for g in gates {
                    match g.tag {
                        0 => cnt[g.gate_dst as usize] += 1,
                        1 => {
                            for &s in &sources[cur..cur + g.len0 as usize] {
                                cnt[s as usize] += 1;
                            }
                            cur += g.len0 as usize;
                            if (g.expr0_dst as usize) < sink {
                                cnt[g.expr0_dst as usize] += 1;
                            }
                            if (g.gate_dst as usize) < sink && g.gate_dst != g.expr0_dst {
                                cnt[g.gate_dst as usize] += 1;
                            }
                        }
                        2 => {
                            let tot = g.len0 as usize + g.len1 as usize;
                            for &s in &sources[cur..cur + tot] {
                                cnt[s as usize] += 1;
                            }
                            cur += tot;
                            if (g.expr0_dst as usize) < sink {
                                cnt[g.expr0_dst as usize] += 1;
                            }
                            if (g.expr1_dst as usize) < sink {
                                cnt[g.expr1_dst as usize] += 1;
                            }
                            if (g.gate_dst as usize) < sink {
                                cnt[g.gate_dst as usize] += 1;
                            }
                        }
                        _ => {
                            for &s in &sources[cur..cur + g.len0 as usize] {
                                cnt[s as usize] += 1;
                            }
                            cur += g.len0 as usize;
                            if (g.expr0_dst as usize) < sink {
                                cnt[g.expr0_dst as usize] += 1;
                            }
                        }
                    }
                }
                let mut sorted = cnt[..sink].to_vec();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                let total_acc: u64 = sorted.iter().sum();
                let pct = |k: usize| -> f64 {
                    let s: u64 = sorted.iter().take(k).sum();
                    100.0 * s as f64 / total_acc.max(1) as f64
                };
                eprintln!(
                    "  [HEATMAP] {:22} regs={:5} tot_acc={:7} | top293={:5.1}% top685={:5.1}% top1466={:5.1}% top3028={:5.1}%",
                    kind.name(),
                    prog.num_regs,
                    total_acc,
                    pct(293),
                    pct(685),
                    pct(1466),
                    pct(3028),
                );
            }
        }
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
            let tr8 = build_stage_b_witness_only(&st, BuildMode::VerifierShape);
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
    fn test_stage_b_witness_only_bit_exact_and_shape_cache() {
        use akita_config::TrustedScheduleCatalog;
        use akita_params::{ChunkedWitnessCfg, OpeningScheduleSelection, schedule_row_digest};
        use akita_serialization::{AkitaSerialize, Compress};
        use akita_types::{Commitment, CommittedGroup, RingVec};
        use fluxe_batch_statement::config::{
            FluxeBaseField, FluxeExtField, FluxeFp64Config, PINNED_SCHEDULE_ARTIFACT_BYTES,
        };
        use fluxe_batch_statement::layout::{PublicMatrices, batch_nv_gv};
        use fluxe_batch_statement::statement::{
            BatchDigestsCheck, BatchPublicCheck, BatchStatementProof,
        };
        use fluxe_keccak_gkr::F as Gf128;
        use fluxe_keccak_gkr::chain::{ChainParams, ChainShape};
        use fluxe_stage_a_prover::StageAProver;
        use jolt_field::Zero;
        use pq_lnps_zk::ClientPublicParams;

        let n_slots = 64usize;
        let (nv_g, nv_v) = batch_nv_gv(n_slots).unwrap();
        let log_n = n_slots.ilog2() as usize;
        let pp = ClientPublicParams::from_seed([0x42u8; 32]);
        let matrices = PublicMatrices::from_client_pp(&pp);
        let prover = StageAProver::from_pinned_catalog(nv_g).unwrap();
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
        let gkr_shape = ChainShape::with_params(log_n, ChainParams::FLUXE).unwrap();
        let statement_proof = BatchStatementProof {
            gkr_messages: vec![Gf128::ZERO; gkr_shape.proof_len()],
            binary_batch_rounds: vec![[Gf128::ZERO; 2]; 14 + log_n],
            v_h: Gf128::ZERO,
        };
        let stage_a_pub = StageAPublicInputs {
            protocol_version: PROTOCOL_VERSION,
            n_slots,
            nv_g,
            nv_v,
            matrix_seed: matrices.matrix_seed,
            d_pub: [0u8; 32],
            commit_g_bytes,
            commit_v_bytes,
            public_check: BatchPublicCheck {
                r_bot: vec![Gf128::ZERO; log_n],
                w_bot_pub: vec![Gf128::ZERO; 15 * 64],
                v_pub_bot: Gf128::ZERO,
                r_b1: vec![Gf128::ZERO; log_n],
                w_b1_pub: vec![Gf128::ZERO; 6 * 64],
                v_pub_b1: Gf128::ZERO,
            },
            digests_check: BatchDigestsCheck {
                r_dig_slot: vec![FluxeExtField::zero(); log_n],
                r_dig_idx: vec![FluxeExtField::zero(); 7],
                v_dig_claim: FluxeExtField::zero(),
            },
        };
        let stage_a_proof = StageAProof {
            selection_bytes,
            statement_proof,
            embedded_transcript: vec![0u8; 2 * 1024 * 1024],
            statement_proof_bytes: 0,
            pcs_proof_bytes: 0,
        };
        let pubs = vec![pq_wire::DUMMY_NOOP_PUB; n_slots];
        let st = StageBStatement {
            pp: &pp,
            matrices: &matrices,
            verifier_setup: &prover.verifier_setup,
            stage_a_pub: &stage_a_pub,
            stage_a_proof: &stage_a_proof,
            pubs: &pubs,
            digests: &[],
        };

        // Full wiring trace (`record_wiring = true`) vs parallel witness-only (`record_wiring = false`)
        let wcrt = GLOBAL_WEIGHT_CRT.get_or_init(WeightCrtTable::new);
        let wit = build_stage_b_witness_only(&st, BuildMode::VerifierShape);
        // Split Half-1 / Half-2 witness build must ALSO be 100% bit-identical to `wit`!
        {
            let part1 = build_stage_b_witness_part1_stmt(
                st.pp,
                st.matrices,
                st.stage_a_pub,
                &st.stage_a_proof.statement_proof,
                &st.stage_a_proof.embedded_transcript,
                st.stage_a_proof.statement_proof_bytes,
                st.pubs,
                BuildMode::VerifierShape,
            );
            let split_wit = build_stage_b_witness_part2_pcs(
                part1,
                st.verifier_setup,
                st.stage_a_pub,
                &st.stage_a_proof.selection_bytes,
                &st.stage_a_proof.embedded_transcript,
            );
            assert_eq!(wit.raw_counts(), split_wit.raw_counts(), "split raw_counts mismatch");
            assert_eq!(wit.public_values, split_wit.public_values, "split public_values mismatch");
            assert_eq!(wit.fixed_public, split_wit.fixed_public, "split fixed_public mismatch");
        }
        let full = build_stage_b_trace_inner(wcrt, &st, BuildMode::VerifierShape, true);

        assert_eq!(full.raw_counts(), wit.raw_counts(), "raw_counts mismatch");
        assert_eq!(full.public_values, wit.public_values, "public_values mismatch");
        assert_eq!(full.fixed_public, wit.fixed_public, "fixed_public mismatch");
        assert_eq!(full.small_crt_chunk_rows.len(), wit.small_crt_chunk_rows.len());
        assert_eq!(full.ext2_slot_dot_rows.len(), wit.ext2_slot_dot_rows.len());
        assert_eq!(full.crt_reduce_rows.len(), wit.crt_reduce_rows.len());
        for (i, (a, b)) in full.ext2_slot_dot_rows.iter().zip(&wit.ext2_slot_dot_rows).enumerate() {
            assert_eq!(
                (a.mat_idx, a.chunk_idx, a.x_chunk_idx, a.acc_in_odd, a.acc_in_pow2),
                (b.mat_idx, b.chunk_idx, b.x_chunk_idx, b.acc_in_odd, b.acc_in_pow2),
                "ext2_slot_dot row {i}"
            );
        }
        for (i, (a, b)) in full.crt_reduce_rows.iter().zip(&wit.crt_reduce_rows).enumerate() {
            assert_eq!(
                (a.acc_prev, a.dot_u192, a.dot_crt_odd, a.dot_crt_pow2),
                (b.acc_prev, b.dot_u192, b.dot_crt_odd, b.dot_crt_pow2),
                "crt_reduce row {i}"
            );
        }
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
        drop(wit);

        // Verify StageBCompiledShape save/load round-trip preserves exact digests & metadata
        let shape = crate::backend::StageBCompiledShape::compile(&tables, full);
        let cache_path = std::env::temp_dir().join(format!(
            "flock_stage_b_shape_cache_test_{}.bin",
            std::process::id()
        ));
        shape.save_to_file(&cache_path).expect("save_to_file");
        let exp_reg_digest = shape.registry.digest();
        let exp_circ_digest = shape.circuit.digest();
        let exp_counts = shape.counts.clone();
        let exp_fixed_public = shape.fixed_public.clone();
        let exp_public_template = shape.public_template.clone();
        let exp_pub_input_indices = shape.pub_input_indices.clone();
        let exp_dense_words = shape.geometry.dense_words;
        let exp_copy_classes = shape.geometry.copy_classes;
        drop(shape);
        let loaded =
            crate::backend::StageBCompiledShape::load_from_file(&tables, &cache_path, n_slots)
                .expect("load_from_file");
        let _ = std::fs::remove_file(&cache_path);
        assert_eq!(exp_reg_digest, loaded.registry.digest());
        assert_eq!(exp_circ_digest, loaded.circuit.digest());
        assert_eq!(exp_counts, loaded.counts);
        assert_eq!(exp_fixed_public, loaded.fixed_public);
        assert_eq!(exp_public_template, loaded.public_template);
        assert_eq!(exp_pub_input_indices, loaded.pub_input_indices);
        assert_eq!(exp_dense_words, loaded.geometry.dense_words);
        assert_eq!(exp_copy_classes, loaded.geometry.copy_classes);
    }
}
