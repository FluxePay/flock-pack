//! Balanced bounded tables, word-aligned IO, and production Flock composition.
use crate::transcript::{self, DOMAIN};
use crate::weighted_scalar::ScalarTable;
use crate::{
    tables::{
        ArithmeticTable, BooleanBuilder, BooleanTable, Combination, Fp2FrobeniusTable, Fp2MulTable,
        Fp2NonresidueTable, FpMulConstTable, FrobFp2Id, FrobFpId, Gate, Kind, LinearTable,
        Select16Table,
    },
    trace::{FieldModulus, FlatPopulate, OpKind, Trace, WitnessFiller, WordKind, WordTable},
};
use flock_core::{
    circuit::{Cell, CellSpace, Circuit},
    field::F128,
    pcs::{Commitment, PcsParams, ligerito::LigeritoProfile},
    proof::R1csProofCircuitMerged,
    schedule::{IoWord, Registry, TableType},
    union::{SlotWitnessDest, UnionInstance},
    verifier::verify_ligerito_union_circuit,
    zerocheck::AbTileStream,
};
use flock_prover::r1cs_hashes::blake3 as hash;
use flock_prover::{
    challenger::FsChallenger,
    prover::{
        UnionSlotProverInput, prove_fast_ligerito_union_circuit,
        prove_fast_ligerito_union_circuit_streaming,
    },
};
use rayon::prelude::*;
use std::{collections::HashMap, sync::Mutex, time::Instant};

unsafe extern "C" {
    fn mi_collect(force: bool);
}

#[inline]
fn purge_mimalloc() {
    let _ = core::any::type_name::<mimalloc::MiMalloc>();
    // SAFETY: `mi_collect` is safe to invoke with `force = true` from any thread;
    // when `MiMalloc` is the global allocator (e.g. `snarkpack_run`), it purges
    // freed segments back to the OS.
    unsafe { mi_collect(true) };
}
enum Source {
    Arithmetic {
        kind: Kind,
        modulus: [u64; 4],
    },
    Word {
        inputs: usize,
        outputs: usize,
    },
    Hash,
    Bridge,
    Scalar,
    Fp2Mul,
    Fp2Nonresidue,
    FpMulConst {
        id: FrobFpId,
    },
    Fp2Frobenius {
        id: FrobFp2Id,
    },
    Linear {
        inputs: usize,
        outputs: &'static [Combination],
    },
    Select16,
}
struct Template {
    kind: OpKind,
    source: Source,
    table: BooleanTable,
    gates_len: usize,
    pack: usize,
    base_k: usize,
    ports: Vec<usize>,
    operations: Vec<usize>,
    compacted: bool,
    num_ops: usize,
    op_stride: usize,
    compact_wires: Vec<u32>,
    compact_is_inverse: Vec<bool>,
    program: GateProgram,
    #[cfg(test)]
    task_rows: Mutex<Vec<usize>>,
    #[cfg(test)]
    scalar_rows: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    stored_words: std::sync::atomic::AtomicUsize,
}

#[derive(Clone, Copy)]
enum OpRef<'a> {
    Compact {
        wires: &'a [u32],
        is_inverse: bool,
        in_len: usize,
    },
    Trace(&'a crate::trace::Operation),
}

impl OpRef<'_> {
    #[inline(always)]
    fn read_wire(w: &WitnessFiller, wire: u32) -> u64 {
        if wire == u32::MAX {
            0
        } else {
            w[wire as usize]
        }
    }

    #[inline(always)]
    fn is_inverse(&self) -> bool {
        match *self {
            OpRef::Compact { is_inverse, .. } => is_inverse,
            OpRef::Trace(op) => op.kind == OpKind::InverseFq,
        }
    }

    #[inline(always)]
    fn input(&self, w: &WitnessFiller, j: usize) -> u64 {
        match *self {
            OpRef::Compact { wires, .. } => Self::read_wire(w, wires[j]),
            OpRef::Trace(op) => w[op.inputs[j]],
        }
    }

    #[inline(always)]
    fn inputs_len(&self) -> usize {
        match *self {
            OpRef::Compact { in_len, .. } => in_len,
            OpRef::Trace(op) => op.inputs.len(),
        }
    }

    #[inline(always)]
    fn output(&self, w: &WitnessFiller, j: usize) -> u64 {
        match *self {
            OpRef::Compact { wires, in_len, .. } => Self::read_wire(w, wires[in_len + j]),
            OpRef::Trace(op) => w[op.outputs[j]],
        }
    }

    #[inline(always)]
    fn outputs_len(&self) -> usize {
        match *self {
            OpRef::Compact { wires, in_len, .. } => wires.len() - in_len,
            OpRef::Trace(op) => op.outputs.len(),
        }
    }
}
fn expanded(i: usize) -> usize {
    if i < 1024 {
        (i / 64) * 128 + i % 64
    } else {
        i + 1024
    }
}
fn mapped(g: &Gate, map: impl Fn(usize) -> usize) -> Gate {
    let e = |v: &Vec<usize>| v.iter().copied().map(&map).collect();
    match g {
        Gate::Input => Gate::Input,
        Gate::Linear(a) => Gate::Linear(e(a)),
        Gate::Zero(a) => Gate::Zero(e(a)),
        Gate::Product(a, b) => Gate::Product(e(a), e(b)),
    }
}
/// Bit-plane lanes per column: each lane holds 64 rows.
const LANES: usize = 4;
/// Rows evaluated per gate-program pass.
const ROWS: usize = 64 * LANES;
/// One column's bits for `ROWS` rows; lane `t` holds rows `64t..64t + 64`.
/// 32-byte aligned so every `Plane` maps directly to AVX2 YMM registers with zero cache-line splits.
#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Plane([u64; LANES]);

impl Plane {
    const ZERO: Self = Self([0u64; LANES]);
}

impl std::ops::Index<usize> for Plane {
    type Output = u64;
    #[inline(always)]
    fn index(&self, idx: usize) -> &u64 {
        &self.0[idx]
    }
}

impl std::ops::IndexMut<usize> for Plane {
    #[inline(always)]
    fn index_mut(&mut self, idx: usize) -> &mut u64 {
        &mut self.0[idx]
    }
}

#[inline(always)]
fn xor(x: Plane, y: Plane) -> Plane {
    Plane(std::array::from_fn(|t| x.0[t] ^ y.0[t]))
}

#[inline(always)]
fn and(x: Plane, y: Plane) -> Plane {
    Plane(std::array::from_fn(|t| x.0[t] & y.0[t]))
}

/// Scalar reference: exchange the bit and row axes of `LANES` 64 by 64 Boolean tiles at once:
/// lane `t` of `tiles[i]` is word `i` of tile `t`.
fn transpose_scalar(tiles: &mut [Plane; 64]) {
    for (shift, mask) in [
        (1, 0x5555_5555_5555_5555),
        (2, 0x3333_3333_3333_3333),
        (4, 0x0f0f_0f0f_0f0f_0f0f),
        (8, 0x00ff_00ff_00ff_00ff),
        (16, 0x0000_ffff_0000_ffff),
        (32, 0x0000_0000_ffff_ffff),
    ] {
        for block in tiles.chunks_exact_mut(2 * shift) {
            let (low, high) = block.split_at_mut(shift);
            for (x, y) in low.iter_mut().zip(high) {
                for t in 0..LANES {
                    let d = ((x.0[t] >> shift) ^ y.0[t]) & mask;
                    x.0[t] ^= d << shift;
                    y.0[t] ^= d;
                }
            }
        }
    }
}

/// Scalar reference: exchange the byte and word axes of `LANES` 8 by 8 byte tiles at once:
/// lane `t` of `tiles[j]` is word `j` of tile `t`.
fn transpose_bytes_scalar(tiles: &mut [Plane; 8]) {
    for (shift, mask) in [(8, 0x00ff_00ff_00ff_00ff), (16, 0x0000_ffff_0000_ffff), (32, 0x0000_0000_ffff_ffff)] {
        let distance = shift / 8;
        for block in tiles.chunks_exact_mut(2 * distance) {
            let (low, high) = block.split_at_mut(distance);
            for (x, y) in low.iter_mut().zip(high) {
                for t in 0..LANES {
                    let d = ((x.0[t] >> shift) ^ y.0[t]) & mask;
                    x.0[t] ^= d << shift;
                    y.0[t] ^= d;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_avx2(tiles: &mut [Plane; 64]) {
    use std::arch::x86_64::*;

    const VEC_CHUNKS: usize = LANES / 4;
    debug_assert_eq!(LANES % 4, 0);

    let m1 = _mm256_set1_epi64x(0x5555_5555_5555_5555u64 as i64);
    let m2 = _mm256_set1_epi64x(0x3333_3333_3333_3333u64 as i64);
    let m4 = _mm256_set1_epi64x(0x0f0f_0f0f_0f0f_0f0fu64 as i64);
    let m8 = _mm256_set1_epi64x(0x00ff_00ff_00ff_00ffu64 as i64);

    macro_rules! swap_bits {
        ($x:ident, $y:ident, $shift:literal, $mask:ident) => {
            let d = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64($x, $shift), $y), $mask);
            $x = _mm256_xor_si256($x, _mm256_slli_epi64(d, $shift));
            $y = _mm256_xor_si256($y, d);
        };
    }
    macro_rules! swap_16 {
        ($x:ident, $y:ident) => {
            let nx = _mm256_blend_epi16::<0b1010_1010>($x, _mm256_slli_epi32($y, 16));
            let ny = _mm256_blend_epi16::<0b0101_0101>($y, _mm256_srli_epi32($x, 16));
            $x = nx;
            $y = ny;
        };
    }
    macro_rules! swap_32 {
        ($x:ident, $y:ident) => {
            let nx = _mm256_blend_epi32::<0b1010_1010>($x, _mm256_slli_epi64($y, 32));
            let ny = _mm256_blend_epi32::<0b0101_0101>($y, _mm256_srli_epi64($x, 32));
            $x = nx;
            $y = ny;
        };
    }

    let base = tiles.as_mut_ptr() as *mut __m256i;
    // SAFETY: `tiles` has 64 32-byte-aligned `Plane`s = `64 * VEC_CHUNKS` `__m256i`s.
    unsafe {
        for chunk in 0..VEC_CHUNKS {
            // Pass 1: in-register 8x8 bit transpose (shifts 1, 2, 4) across 8 blocks of 8 rows.
            for b in 0..8 {
                let off = b * 8 * VEC_CHUNKS + chunk;
                let mut r0 = _mm256_load_si256(base.add(off));
                let mut r1 = _mm256_load_si256(base.add(off + VEC_CHUNKS));
                let mut r2 = _mm256_load_si256(base.add(off + 2 * VEC_CHUNKS));
                let mut r3 = _mm256_load_si256(base.add(off + 3 * VEC_CHUNKS));
                let mut r4 = _mm256_load_si256(base.add(off + 4 * VEC_CHUNKS));
                let mut r5 = _mm256_load_si256(base.add(off + 5 * VEC_CHUNKS));
                let mut r6 = _mm256_load_si256(base.add(off + 6 * VEC_CHUNKS));
                let mut r7 = _mm256_load_si256(base.add(off + 7 * VEC_CHUNKS));

                swap_bits!(r0, r1, 1, m1);
                swap_bits!(r2, r3, 1, m1);
                swap_bits!(r4, r5, 1, m1);
                swap_bits!(r6, r7, 1, m1);

                swap_bits!(r0, r2, 2, m2);
                swap_bits!(r1, r3, 2, m2);
                swap_bits!(r4, r6, 2, m2);
                swap_bits!(r5, r7, 2, m2);

                swap_bits!(r0, r4, 4, m4);
                swap_bits!(r1, r5, 4, m4);
                swap_bits!(r2, r6, 4, m4);
                swap_bits!(r3, r7, 4, m4);

                _mm256_store_si256(base.add(off), r0);
                _mm256_store_si256(base.add(off + VEC_CHUNKS), r1);
                _mm256_store_si256(base.add(off + 2 * VEC_CHUNKS), r2);
                _mm256_store_si256(base.add(off + 3 * VEC_CHUNKS), r3);
                _mm256_store_si256(base.add(off + 4 * VEC_CHUNKS), r4);
                _mm256_store_si256(base.add(off + 5 * VEC_CHUNKS), r5);
                _mm256_store_si256(base.add(off + 6 * VEC_CHUNKS), r6);
                _mm256_store_si256(base.add(off + 7 * VEC_CHUNKS), r7);
            }

            // Pass 2: in-register 8x8 byte transpose (shifts 8, 16, 32) across 8 stride-8 slices.
            for k in 0..8 {
                let off = k * VEC_CHUNKS + chunk;
                let stride = 8 * VEC_CHUNKS;
                let mut r0 = _mm256_load_si256(base.add(off));
                let mut r1 = _mm256_load_si256(base.add(off + stride));
                let mut r2 = _mm256_load_si256(base.add(off + 2 * stride));
                let mut r3 = _mm256_load_si256(base.add(off + 3 * stride));
                let mut r4 = _mm256_load_si256(base.add(off + 4 * stride));
                let mut r5 = _mm256_load_si256(base.add(off + 5 * stride));
                let mut r6 = _mm256_load_si256(base.add(off + 6 * stride));
                let mut r7 = _mm256_load_si256(base.add(off + 7 * stride));

                swap_bits!(r0, r1, 8, m8);
                swap_bits!(r2, r3, 8, m8);
                swap_bits!(r4, r5, 8, m8);
                swap_bits!(r6, r7, 8, m8);

                swap_16!(r0, r2);
                swap_16!(r1, r3);
                swap_16!(r4, r6);
                swap_16!(r5, r7);

                swap_32!(r0, r4);
                swap_32!(r1, r5);
                swap_32!(r2, r6);
                swap_32!(r3, r7);

                _mm256_store_si256(base.add(off), r0);
                _mm256_store_si256(base.add(off + stride), r1);
                _mm256_store_si256(base.add(off + 2 * stride), r2);
                _mm256_store_si256(base.add(off + 3 * stride), r3);
                _mm256_store_si256(base.add(off + 4 * stride), r4);
                _mm256_store_si256(base.add(off + 5 * stride), r5);
                _mm256_store_si256(base.add(off + 6 * stride), r6);
                _mm256_store_si256(base.add(off + 7 * stride), r7);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_bytes_avx2(tiles: &mut [Plane; 8]) {
    use std::arch::x86_64::*;

    const VEC_CHUNKS: usize = LANES / 4;
    let m8 = _mm256_set1_epi64x(0x00ff_00ff_00ff_00ffu64 as i64);

    macro_rules! swap_8 {
        ($x:ident, $y:ident) => {
            let d = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64($x, 8), $y), m8);
            $x = _mm256_xor_si256($x, _mm256_slli_epi64(d, 8));
            $y = _mm256_xor_si256($y, d);
        };
    }
    macro_rules! swap_16 {
        ($x:ident, $y:ident) => {
            let nx = _mm256_blend_epi16::<0b1010_1010>($x, _mm256_slli_epi32($y, 16));
            let ny = _mm256_blend_epi16::<0b0101_0101>($y, _mm256_srli_epi32($x, 16));
            $x = nx;
            $y = ny;
        };
    }
    macro_rules! swap_32 {
        ($x:ident, $y:ident) => {
            let nx = _mm256_blend_epi32::<0b1010_1010>($x, _mm256_slli_epi64($y, 32));
            let ny = _mm256_blend_epi32::<0b0101_0101>($y, _mm256_srli_epi64($x, 32));
            $x = nx;
            $y = ny;
        };
    }

    let base = tiles.as_mut_ptr() as *mut __m256i;
    // SAFETY: `tiles` has 8 32-byte-aligned `Plane`s = `8 * VEC_CHUNKS` `__m256i`s.
    unsafe {
        for chunk in 0..VEC_CHUNKS {
            let mut r0 = _mm256_load_si256(base.add(chunk));
            let mut r1 = _mm256_load_si256(base.add(VEC_CHUNKS + chunk));
            let mut r2 = _mm256_load_si256(base.add(2 * VEC_CHUNKS + chunk));
            let mut r3 = _mm256_load_si256(base.add(3 * VEC_CHUNKS + chunk));
            let mut r4 = _mm256_load_si256(base.add(4 * VEC_CHUNKS + chunk));
            let mut r5 = _mm256_load_si256(base.add(5 * VEC_CHUNKS + chunk));
            let mut r6 = _mm256_load_si256(base.add(6 * VEC_CHUNKS + chunk));
            let mut r7 = _mm256_load_si256(base.add(7 * VEC_CHUNKS + chunk));

            swap_8!(r0, r1);
            swap_8!(r2, r3);
            swap_8!(r4, r5);
            swap_8!(r6, r7);

            swap_16!(r0, r2);
            swap_16!(r1, r3);
            swap_16!(r4, r6);
            swap_16!(r5, r7);

            swap_32!(r0, r4);
            swap_32!(r1, r5);
            swap_32!(r2, r6);
            swap_32!(r3, r7);

            _mm256_store_si256(base.add(chunk), r0);
            _mm256_store_si256(base.add(VEC_CHUNKS + chunk), r1);
            _mm256_store_si256(base.add(2 * VEC_CHUNKS + chunk), r2);
            _mm256_store_si256(base.add(3 * VEC_CHUNKS + chunk), r3);
            _mm256_store_si256(base.add(4 * VEC_CHUNKS + chunk), r4);
            _mm256_store_si256(base.add(5 * VEC_CHUNKS + chunk), r5);
            _mm256_store_si256(base.add(6 * VEC_CHUNKS + chunk), r6);
            _mm256_store_si256(base.add(7 * VEC_CHUNKS + chunk), r7);
        }
    }
}

/// Exchange the bit and row axes of `LANES` 64 by 64 Boolean tiles at once:
/// lane `t` of `tiles[i]` is word `i` of tile `t`.
#[inline]
fn transpose(tiles: &mut [Plane; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above and `Plane` is 32-byte aligned.
            unsafe { transpose_avx2(tiles) };
            return;
        }
    }
    transpose_scalar(tiles);
}

/// Exchange the byte and word axes of `LANES` 8 by 8 byte tiles at once:
/// lane `t` of `tiles[j]` is word `j` of tile `t`.
#[inline]
fn transpose_bytes(tiles: &mut [Plane; 8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above and `Plane` is 32-byte aligned.
            unsafe { transpose_bytes_avx2(tiles) };
            return;
        }
    }
    transpose_bytes_scalar(tiles);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store_f128_full_avx2<const STREAM: bool>(
    low: &[Plane; 64],
    high: &[Plane; 64],
    dst: &mut [F128],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(dst.len(), ROWS);
    // SAFETY: `low` and `high` are 64 aligned `Plane`s; `dst` has `ROWS` 16-byte-aligned `F128`s.
    unsafe {
        if STREAM {
            // Write one contiguous 1 KiB lane (16 consecutive 64B cache lines) at a time so
            // Zen 3 uses a single write-combining stream with zero partial-line evictions,
            // regardless of 16B vs 32B `dst` alignment.
            let out128 = dst.as_mut_ptr() as *mut __m128i;
            for t in 0..LANES {
                let lane_dst = out128.add(t * 64);
                for r in 0..64 {
                    let lo = *low.get_unchecked(r).0.get_unchecked(t) as i64;
                    let hi = *high.get_unchecked(r).0.get_unchecked(t) as i64;
                    _mm_stream_si128(lane_dst.add(r), _mm_set_epi64x(hi, lo));
                }
            }
        } else {
            const VEC_CHUNKS: usize = LANES / 4;
            let lo_ptr = low.as_ptr() as *const __m256i;
            let hi_ptr = high.as_ptr() as *const __m256i;
            let out_ptr = dst.as_mut_ptr() as *mut __m256i;
            for chunk in 0..VEC_CHUNKS {
                let base_row = chunk * 256;
                for r in (0..64).step_by(2) {
                    let l0 = _mm256_load_si256(lo_ptr.add(r * VEC_CHUNKS + chunk));
                    let h0 = _mm256_load_si256(hi_ptr.add(r * VEC_CHUNKS + chunk));
                    let l1 = _mm256_load_si256(lo_ptr.add((r + 1) * VEC_CHUNKS + chunk));
                    let h1 = _mm256_load_si256(hi_ptr.add((r + 1) * VEC_CHUNKS + chunk));

                    let u00 = _mm256_unpacklo_epi64(l0, h0);
                    let u01 = _mm256_unpackhi_epi64(l0, h0);
                    let u10 = _mm256_unpacklo_epi64(l1, h1);
                    let u11 = _mm256_unpackhi_epi64(l1, h1);

                    let p0 = _mm256_permute2x128_si256::<0x20>(u00, u10);
                    let p1 = _mm256_permute2x128_si256::<0x20>(u01, u11);
                    let p2 = _mm256_permute2x128_si256::<0x31>(u00, u10);
                    let p3 = _mm256_permute2x128_si256::<0x31>(u01, u11);

                    _mm256_storeu_si256(out_ptr.add((base_row + r) / 2), p0);
                    _mm256_storeu_si256(out_ptr.add((base_row + 64 + r) / 2), p1);
                    _mm256_storeu_si256(out_ptr.add((base_row + 128 + r) / 2), p2);
                    _mm256_storeu_si256(out_ptr.add((base_row + 192 + r) / 2), p3);
                }
            }
        }
    }
}

/// Ring of recent expression values considered when choosing a symmetric-difference base.
const RING: usize = 1024;
/// Recent expressions remembered per term when choosing a base.
const RECENT: usize = 4;

const TAG_INPUT: u32 = 0;
const TAG_LINEAR: u32 = 1;
const TAG_PRODUCT: u32 = 2;
const TAG_ZERO: u32 = 3;
const NO_REG_WIDE: u32 = 0x3fff_ffff;

#[derive(Clone, Copy)]
enum Step {
    Input,
    Linear,
    Product,
    Zero,
}

/// Compact 10-byte gate instruction used when `num_regs < 65535 && max_expr_len <= 255`.
/// Supports up to 65,534 live registers (covers Fp2Mul, BaseMul, ScalarMul, etc.) with `u16` sources.
#[repr(C)]
#[derive(Clone, Copy)]
struct CompactGate {
    /// Register index for gate output (or input_reg for Input; `u16::MAX` = none).
    gate_dst: u16,
    /// Register index to cache expr 0 (`u16::MAX` if never reused).
    expr0_dst: u16,
    /// Register index to cache expr 1 (`u16::MAX` if never reused).
    expr1_dst: u16,
    tag: u8,
    len0: u8,
    len1: u8,
    _pad: u8,
}

/// Wide 16-byte fallback gate instruction for arbitrarily large register files or expressions.
#[repr(C)]
#[derive(Clone, Copy)]
struct WideGate {
    /// Top 2 bits: tag (0..3); low 30 bits: gate_dst (or input_reg for Input; `0x3fff_ffff` = none).
    tag_and_dst: u32,
    /// Register index to cache expr 0 (`NO_REG_WIDE` if never reused).
    expr0_dst: u32,
    /// Register index to cache expr 1 (`NO_REG_WIDE` if never reused).
    expr1_dst: u32,
    len0: u16,
    len1: u16,
}

enum ProgramTape {
    Compact {
        gates: Vec<CompactGate>,
        sources: Vec<u16>,
    },
    Wide {
        gates: Vec<WideGate>,
        sources: Vec<u32>,
    },
}

/// `Gate` evaluation compiled via symmetric-difference deduplication and liveness
/// register allocation into a compact straight-line register program.
///
/// Only live gate outputs and actually-reused intermediate expressions occupy slots in
/// the register file `regs[0..num_regs]`, keeping hot working sets inside per-core L2 cache.
struct GateProgram {
    tape: ProgramTape,
    /// Maps gate index `i` -> initial register slot (for `Gate::Input` gates; `NO_REG_WIDE` otherwise).
    input_regs: Vec<u32>,
    /// Number of `Gate::Input` gates, occupying `regs[0..num_input_regs]` at block start.
    num_input_regs: usize,
    /// Total peak live register slots required.
    num_regs: usize,
    /// Total operand reads across all expressions (for test assertions).
    #[cfg(test)]
    total_reads: usize,
}

impl GateProgram {
    fn new(gates: &[Gate], planes: usize) -> Self {
        let num_gates = gates.len();
        if num_gates == 0 {
            return Self {
                tape: ProgramTape::Compact {
                    gates: Vec::new(),
                    sources: Vec::new(),
                },
                input_regs: Vec::new(),
                num_input_regs: 0,
                num_regs: 0,
                #[cfg(test)]
                total_reads: 0,
            };
        }

        // Phase 1: symmetric-difference expression deduplication.
        // Raw SSA IDs: `0..num_gates` = gate output; `num_gates + e` = expression `e`.
        let mut steps = Vec::with_capacity(num_gates);
        let mut expr_ends = vec![0u32];
        let mut raw_sources: Vec<u32> = Vec::new();
        let mut window = vec![Vec::new(); RING];
        let mut recent = vec![[u32::MAX; RECENT]; planes];
        let mut terms = Vec::new();

        for (i, gate) in gates.iter().enumerate() {
            let step = match gate {
                Gate::Input => Step::Input,
                Gate::Linear(x) => {
                    Self::push_raw(
                        x,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Step::Linear
                }
                Gate::Product(x, y) => {
                    Self::push_raw(
                        x,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Self::push_raw(
                        y,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Step::Product
                }
                Gate::Zero(x) => {
                    Self::push_raw(
                        x,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Step::Zero
                }
            };
            steps.push(step);
        }

        let num_exprs = expr_ends.len() - 1;
        let total_ssa = num_gates + num_exprs;

        // Phase 2: exact liveness analysis over straight-line execution timestamps.
        let mut last_use = vec![0u32; total_ssa];
        let mut t = 0u32;
        let mut e = 0usize;
        for (i, &step) in steps.iter().enumerate() {
            match step {
                Step::Input => {
                    t += 1;
                    last_use[i] = last_use[i].max(t);
                }
                Step::Linear => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    for &s in &raw_sources[start..end] {
                        last_use[s as usize] = last_use[s as usize].max(t);
                    }
                    e += 1;
                    t += 1;
                }
                Step::Product => {
                    for _ in 0..2 {
                        t += 1;
                        let start = expr_ends[e] as usize;
                        let end = expr_ends[e + 1] as usize;
                        for &s in &raw_sources[start..end] {
                            last_use[s as usize] = last_use[s as usize].max(t);
                        }
                        e += 1;
                    }
                    t += 1;
                }
                Step::Zero => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    for &s in &raw_sources[start..end] {
                        last_use[s as usize] = last_use[s as usize].max(t);
                    }
                    e += 1;
                }
            }
        }
        debug_assert_eq!(e, num_exprs);

        // Phase 3: min-index register allocation.
        // Assign `0..num_input_regs` to all `Step::Input` gates in ascending gate order so
        // every 64-bit input word occupies 64 consecutive register slots for in-place transpose.
        let mut ssa_reg = vec![NO_REG_WIDE; total_ssa];
        let mut input_regs = vec![NO_REG_WIDE; num_gates];
        let mut next_reg = 0u32;
        for (i, &step) in steps.iter().enumerate() {
            if matches!(step, Step::Input) {
                ssa_reg[i] = next_reg;
                input_regs[i] = next_reg;
                next_reg += 1;
            }
        }
        let num_input_regs = next_reg as usize;

        // LIFO free-list: immediately reuses the most recently freed register, which is still hot in L1D.
        let mut free_regs: Vec<u32> = Vec::new();
        let alloc_reg = |free: &mut Vec<u32>, next: &mut u32| -> u32 {
            if let Some(r) = free.pop() {
                r
            } else {
                let r = *next;
                *next += 1;
                r
            }
        };

        let mut wide_gates = Vec::with_capacity(num_gates);
        let mut reg_sources: Vec<u32> = Vec::with_capacity(raw_sources.len());
        let mut max_expr_len = 0usize;

        let mut t = 0u32;
        let mut e = 0usize;
        for (i, &step) in steps.iter().enumerate() {
            match step {
                Step::Input => {
                    t += 1;
                    let r = ssa_reg[i];
                    debug_assert!(r != NO_REG_WIDE);
                    if last_use[i] == t {
                        ssa_reg[i] = NO_REG_WIDE;
                        free_regs.push(r);
                    }
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_INPUT << 30) | r,
                        expr0_dst: NO_REG_WIDE,
                        expr1_dst: NO_REG_WIDE,
                        len0: 0,
                        len1: 0,
                    });
                }
                Step::Linear => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    let len0 = end - start;
                    max_expr_len = max_expr_len.max(len0);
                    for &s in &raw_sources[start..end] {
                        let r = ssa_reg[s as usize];
                        debug_assert!(r != NO_REG_WIDE);
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(r);
                        }
                    }
                    let expr0_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;

                    t += 1;
                    let gate_dst = if last_use[i] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[i] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_LINEAR << 30) | gate_dst,
                        expr0_dst,
                        expr1_dst: NO_REG_WIDE,
                        len0: u16::try_from(len0).expect("expr len fits in u16"),
                        len1: 0,
                    });
                }
                Step::Product => {
                    t += 1;
                    let start0 = expr_ends[e] as usize;
                    let end0 = expr_ends[e + 1] as usize;
                    let len0 = end0 - start0;
                    max_expr_len = max_expr_len.max(len0);
                    for &s in &raw_sources[start0..end0] {
                        let r = ssa_reg[s as usize];
                        debug_assert!(r != NO_REG_WIDE);
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(r);
                        }
                    }
                    let expr0_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;

                    t += 1;
                    let start1 = expr_ends[e] as usize;
                    let end1 = expr_ends[e + 1] as usize;
                    let len1 = end1 - start1;
                    max_expr_len = max_expr_len.max(len1);
                    for &s in &raw_sources[start1..end1] {
                        let r = ssa_reg[s as usize];
                        debug_assert!(r != NO_REG_WIDE);
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(r);
                        }
                    }
                    let expr1_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;

                    t += 1;
                    let gate_dst = if last_use[i] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[i] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_PRODUCT << 30) | gate_dst,
                        expr0_dst,
                        expr1_dst,
                        len0: u16::try_from(len0).expect("expr len fits in u16"),
                        len1: u16::try_from(len1).expect("expr len fits in u16"),
                    });
                }
                Step::Zero => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    let len0 = end - start;
                    max_expr_len = max_expr_len.max(len0);
                    for &s in &raw_sources[start..end] {
                        let r = ssa_reg[s as usize];
                        debug_assert!(r != NO_REG_WIDE);
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(r);
                        }
                    }
                    let expr0_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_ZERO << 30) | NO_REG_WIDE,
                        expr0_dst,
                        expr1_dst: NO_REG_WIDE,
                        len0: u16::try_from(len0).expect("expr len fits in u16"),
                        len1: 0,
                    });
                }
            }
        }
        debug_assert_eq!(e, num_exprs);
        // Reserve one extra L1D-hot sink register at `sink_reg = next_reg` so unused gate/expr
        // outputs can store unconditionally with zero unpredictable branches.
        let sink_reg = next_reg;
        let num_regs = (next_reg + 1) as usize;
        #[cfg(test)]
        let total_reads = reg_sources.len();

        // Replace `NO_REG_WIDE` destinations with `sink_reg` and validate every index once.
        let mut total_src_len = 0usize;
        for g in &mut wide_gates {
            let tag = g.tag_and_dst >> 30;
            let dst = g.tag_and_dst & NO_REG_WIDE;
            let resolved_dst = if dst == NO_REG_WIDE { sink_reg } else { dst };
            assert!((resolved_dst as usize) < num_regs);
            g.tag_and_dst = (tag << 30) | resolved_dst;
            if g.expr0_dst == NO_REG_WIDE {
                g.expr0_dst = sink_reg;
            }
            if g.expr1_dst == NO_REG_WIDE {
                g.expr1_dst = sink_reg;
            }
            assert!((g.expr0_dst as usize) < num_regs);
            assert!((g.expr1_dst as usize) < num_regs);
            total_src_len += g.len0 as usize + g.len1 as usize;
        }
        assert_eq!(total_src_len, reg_sources.len());
        for &s in &reg_sources {
            assert!((s as usize) < (sink_reg as usize));
        }

        let tape = if num_regs <= (u16::MAX as usize) && max_expr_len <= (u8::MAX as usize) {
            let compact_gates = wide_gates
                .into_iter()
                .map(|g| {
                    let tag = (g.tag_and_dst >> 30) as u8;
                    let dst = (g.tag_and_dst & NO_REG_WIDE) as u16;
                    CompactGate {
                        gate_dst: dst,
                        expr0_dst: g.expr0_dst as u16,
                        expr1_dst: g.expr1_dst as u16,
                        tag,
                        len0: g.len0 as u8,
                        len1: g.len1 as u8,
                        _pad: 0,
                    }
                })
                .collect();
            let compact_sources = reg_sources.into_iter().map(|s| s as u16).collect();
            ProgramTape::Compact {
                gates: compact_gates,
                sources: compact_sources,
            }
        } else {
            ProgramTape::Wide {
                gates: wide_gates,
                sources: reg_sources,
            }
        };

        Self {
            tape,
            input_regs,
            num_input_regs,
            num_regs,
            #[cfg(test)]
            total_reads,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_raw(
        expr: &[usize],
        gate: usize,
        num_gates: usize,
        expr_ends: &mut Vec<u32>,
        raw_sources: &mut Vec<u32>,
        window: &mut [Vec<u32>],
        recent: &mut [[u32; RECENT]],
        terms: &mut Vec<u32>,
    ) {
        let e = expr_ends.len() - 1;
        // Equal terms cancel under XOR.
        terms.clear();
        terms.extend(expr.iter().map(|&t| {
            assert!(t < gate, "gate operands must read earlier gates");
            t as u32
        }));
        terms.sort_unstable();
        let mut kept = 0;
        for j in 0..terms.len() {
            if kept > 0 && terms[kept - 1] == terms[j] {
                kept -= 1;
            } else {
                terms[kept] = terms[j];
                kept += 1;
            }
        }
        terms.truncate(kept);
        let mut base = None;
        let mut cost = terms.len();
        if terms.len() > 1 {
            for anchor in [terms[terms.len() - 1], terms[terms.len() - 2], terms[0]] {
                for &c in &recent[anchor as usize] {
                    if c == u32::MAX || e - c as usize >= RING || cost < 2 {
                        continue;
                    }
                    if let Some(d) = difference_len(terms, &window[c as usize % RING], cost - 2) {
                        cost = d + 1;
                        base = Some(c as usize);
                    }
                }
            }
        }
        match base {
            Some(c) => {
                raw_sources.push((num_gates + c) as u32);
                push_difference(terms, &window[c % RING], raw_sources);
            }
            None => raw_sources.extend_from_slice(terms),
        }
        expr_ends.push(raw_sources.len() as u32);
        for &t in terms.iter() {
            let r = &mut recent[t as usize];
            r.rotate_right(1);
            r[0] = e as u32;
        }
        let slot = &mut window[e % RING];
        slot.clear();
        slot.extend_from_slice(terms);
    }

    #[inline(always)]
    fn input_reg(&self, gate: usize) -> usize {
        let r = self.input_regs[gate];
        debug_assert_ne!(r, NO_REG_WIDE, "gate {gate} must be an Input gate");
        r as usize
    }

    #[inline(always)]
    fn input_word_reg(&self, gate: usize) -> usize {
        let r = self.input_regs[gate];
        debug_assert_ne!(r, NO_REG_WIDE, "gate {gate} must be an Input gate");
        debug_assert_eq!(
            self.input_regs[gate + 63],
            r + 63,
            "64-bit input word at gate {gate} must map to 64 consecutive input registers"
        );
        r as usize
    }

    /// Evaluates `gates` over `ROWS`-row bit planes using the register file `regs`,
    /// writing Z/A/B planes for this word into `z_word[0..len]`, `a[0..len]`, `b[0..len]`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gates: std::ops::Range<usize>,
        src_cursor: &mut usize,
        mask: Plane,
        full_mask: bool,
        regs: &mut [Plane],
        z_word: &mut [Plane],
        a: &mut [Plane],
        b: &mut [Plane],
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above; `run_avx2` asserts all outer slice lengths and
            // `GateProgram::new` validated every compiled register and source index.
            unsafe {
                if full_mask {
                    self.run_avx2::<true>(gates, src_cursor, mask, regs, z_word, a, b);
                } else {
                    self.run_avx2::<false>(gates, src_cursor, mask, regs, z_word, a, b);
                }
            }
            return;
        }
        self.run_scalar(gates, src_cursor, mask, regs, z_word, a, b);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_scalar(
        &self,
        gates: std::ops::Range<usize>,
        src_cursor: &mut usize,
        mask: Plane,
        regs: &mut [Plane],
        z_word: &mut [Plane],
        a: &mut [Plane],
        b: &mut [Plane],
    ) {
        let first = gates.start;
        match &self.tape {
            ProgramTape::Compact {
                gates: prog,
                sources,
            } => {
                let mut cur = *src_cursor;
                for i in gates {
                    let j = i - first;
                    let g = prog[i];
                    let tag = g.tag as u32;
                    let dst = g.gate_dst;
                    match tag {
                        TAG_INPUT => {
                            let v = regs[dst as usize];
                            z_word[j] = v;
                            a[j] = v;
                            b[j] = v;
                        }
                        TAG_LINEAR => {
                            let len0 = g.len0 as usize;
                            let x = sources[cur..cur + len0]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len0;
                            regs[g.expr0_dst as usize] = x;
                            let val = and(x, mask);
                            a[j] = x;
                            b[j] = mask;
                            z_word[j] = val;
                            regs[dst as usize] = val;
                        }
                        TAG_PRODUCT => {
                            let len0 = g.len0 as usize;
                            let x = sources[cur..cur + len0]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len0;
                            regs[g.expr0_dst as usize] = x;
                            let len1 = g.len1 as usize;
                            let y = sources[cur..cur + len1]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len1;
                            regs[g.expr1_dst as usize] = y;
                            let val = and(x, y);
                            a[j] = x;
                            b[j] = y;
                            z_word[j] = val;
                            regs[dst as usize] = val;
                        }
                        _ => {
                            let len0 = g.len0 as usize;
                            let x = sources[cur..cur + len0]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len0;
                            regs[g.expr0_dst as usize] = x;
                            a[j] = mask;
                            b[j] = x;
                            z_word[j] = Plane::ZERO;
                        }
                    }
                }
                *src_cursor = cur;
            }
            ProgramTape::Wide {
                gates: prog,
                sources,
            } => {
                let mut cur = *src_cursor;
                for i in gates {
                    let j = i - first;
                    let g = prog[i];
                    let tag = g.tag_and_dst >> 30;
                    let dst = g.tag_and_dst & NO_REG_WIDE;
                    match tag {
                        TAG_INPUT => {
                            let v = regs[dst as usize];
                            z_word[j] = v;
                            a[j] = v;
                            b[j] = v;
                        }
                        TAG_LINEAR => {
                            let len0 = g.len0 as usize;
                            let x = sources[cur..cur + len0]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len0;
                            regs[g.expr0_dst as usize] = x;
                            let val = and(x, mask);
                            a[j] = x;
                            b[j] = mask;
                            z_word[j] = val;
                            regs[dst as usize] = val;
                        }
                        TAG_PRODUCT => {
                            let len0 = g.len0 as usize;
                            let x = sources[cur..cur + len0]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len0;
                            regs[g.expr0_dst as usize] = x;
                            let len1 = g.len1 as usize;
                            let y = sources[cur..cur + len1]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len1;
                            regs[g.expr1_dst as usize] = y;
                            let val = and(x, y);
                            a[j] = x;
                            b[j] = y;
                            z_word[j] = val;
                            regs[dst as usize] = val;
                        }
                        _ => {
                            let len0 = g.len0 as usize;
                            let x = sources[cur..cur + len0]
                                .iter()
                                .fold(Plane::ZERO, |acc, &s| xor(acc, regs[s as usize]));
                            cur += len0;
                            regs[g.expr0_dst as usize] = x;
                            a[j] = mask;
                            b[j] = x;
                            z_word[j] = Plane::ZERO;
                        }
                    }
                }
                *src_cursor = cur;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_avx2<const FULL_MASK: bool>(
        &self,
        gates: std::ops::Range<usize>,
        src_cursor: &mut usize,
        mask: Plane,
        regs: &mut [Plane],
        z_word: &mut [Plane],
        a: &mut [Plane],
        b: &mut [Plane],
    ) {
        use std::arch::x86_64::*;

        const VEC_CHUNKS: usize = LANES / 4;
        assert!(regs.len() >= self.num_regs);
        let count = gates.len();
        assert!(z_word.len() >= count && a.len() >= count && b.len() >= count);

        #[inline(always)]
        unsafe fn load_p(ptr: *const __m256i, idx: usize) -> [__m256i; VEC_CHUNKS] {
            unsafe {
                std::array::from_fn(|c| _mm256_load_si256(ptr.add(idx * VEC_CHUNKS + c)))
            }
        }
        #[inline(always)]
        unsafe fn store_p(ptr: *mut __m256i, idx: usize, v: [__m256i; VEC_CHUNKS]) {
            unsafe {
                for c in 0..VEC_CHUNKS {
                    _mm256_store_si256(ptr.add(idx * VEC_CHUNKS + c), v[c]);
                }
            }
        }
        #[inline(always)]
        unsafe fn xor_p(x: [__m256i; VEC_CHUNKS], y: [__m256i; VEC_CHUNKS]) -> [__m256i; VEC_CHUNKS] {
            unsafe { std::array::from_fn(|c| _mm256_xor_si256(x[c], y[c])) }
        }
        #[inline(always)]
        unsafe fn and_p(x: [__m256i; VEC_CHUNKS], y: [__m256i; VEC_CHUNKS]) -> [__m256i; VEC_CHUNKS] {
            unsafe { std::array::from_fn(|c| _mm256_and_si256(x[c], y[c])) }
        }
        #[inline(always)]
        unsafe fn zero_p() -> [__m256i; VEC_CHUNKS] {
            unsafe { std::array::from_fn(|_| _mm256_setzero_si256()) }
        }

        macro_rules! eval_expr_avx2 {
            ($regs_ptr:expr, $src_ptr:expr, $len:expr) => {{
                let len = $len;
                let src = $src_ptr;
                match len {
                    0 => zero_p(),
                    1 => load_p($regs_ptr, *src as usize),
                    2 => xor_p(
                        load_p($regs_ptr, *src as usize),
                        load_p($regs_ptr, *src.add(1) as usize),
                    ),
                    3 => xor_p(
                        xor_p(
                            load_p($regs_ptr, *src as usize),
                            load_p($regs_ptr, *src.add(1) as usize),
                        ),
                        load_p($regs_ptr, *src.add(2) as usize),
                    ),
                    4 => xor_p(
                        xor_p(
                            load_p($regs_ptr, *src as usize),
                            load_p($regs_ptr, *src.add(1) as usize),
                        ),
                        xor_p(
                            load_p($regs_ptr, *src.add(2) as usize),
                            load_p($regs_ptr, *src.add(3) as usize),
                        ),
                    ),
                    _ => {
                        let mut acc0 = load_p($regs_ptr, *src as usize);
                        let mut acc1 = load_p($regs_ptr, *src.add(1) as usize);
                        let mut k = 2usize;
                        while k + 1 < len {
                            acc0 = xor_p(acc0, load_p($regs_ptr, *src.add(k) as usize));
                            acc1 = xor_p(acc1, load_p($regs_ptr, *src.add(k + 1) as usize));
                            k += 2;
                        }
                        if k < len {
                            acc0 = xor_p(acc0, load_p($regs_ptr, *src.add(k) as usize));
                        }
                        xor_p(acc0, acc1)
                    }
                }
            }};
        }

        let regs_ptr = regs.as_mut_ptr() as *mut __m256i;
        let z_ptr = z_word.as_mut_ptr() as *mut __m256i;
        let a_ptr = a.as_mut_ptr() as *mut __m256i;
        let b_ptr = b.as_mut_ptr() as *mut __m256i;

        // SAFETY: slice lengths asserted above and every gate/source index validated in `new`.
        unsafe {
            let mask_v: [__m256i; VEC_CHUNKS] = if FULL_MASK {
                std::array::from_fn(|_| _mm256_set1_epi64x(-1))
            } else {
                load_p((&mask as *const Plane) as *const __m256i, 0)
            };
            let zero_v = zero_p();

            match &self.tape {
                ProgramTape::Compact {
                    gates: prog,
                    sources,
                } => {
                    assert!(gates.end <= prog.len());
                    let g_slice = &prog[gates.clone()];
                    let src_base = sources.as_ptr();
                    let mut cur = *src_cursor;
                    for (j, &g) in g_slice.iter().enumerate() {
                        let tag = g.tag as u32;
                        let dst = g.gate_dst;
                        match tag {
                            TAG_INPUT => {
                                let v = load_p(regs_ptr, dst as usize);
                                store_p(z_ptr, j, v);
                                store_p(a_ptr, j, v);
                                store_p(b_ptr, j, v);
                            }
                            TAG_LINEAR => {
                                let len0 = g.len0 as usize;
                                let x = eval_expr_avx2!(regs_ptr, src_base.add(cur), len0);
                                cur += len0;
                                store_p(regs_ptr, g.expr0_dst as usize, x);
                                store_p(a_ptr, j, x);
                                store_p(b_ptr, j, mask_v);
                                let val = if FULL_MASK { x } else { and_p(x, mask_v) };
                                store_p(z_ptr, j, val);
                                store_p(regs_ptr, dst as usize, val);
                            }
                            TAG_PRODUCT => {
                                let len0 = g.len0 as usize;
                                let x = eval_expr_avx2!(regs_ptr, src_base.add(cur), len0);
                                cur += len0;
                                store_p(regs_ptr, g.expr0_dst as usize, x);
                                let len1 = g.len1 as usize;
                                let y = eval_expr_avx2!(regs_ptr, src_base.add(cur), len1);
                                cur += len1;
                                store_p(regs_ptr, g.expr1_dst as usize, y);
                                store_p(a_ptr, j, x);
                                store_p(b_ptr, j, y);
                                let val = and_p(x, y);
                                store_p(z_ptr, j, val);
                                store_p(regs_ptr, dst as usize, val);
                            }
                            _ => {
                                let len0 = g.len0 as usize;
                                let x = eval_expr_avx2!(regs_ptr, src_base.add(cur), len0);
                                cur += len0;
                                store_p(regs_ptr, g.expr0_dst as usize, x);
                                store_p(a_ptr, j, mask_v);
                                store_p(b_ptr, j, x);
                                store_p(z_ptr, j, zero_v);
                            }
                        }
                    }
                    *src_cursor = cur;
                }
                ProgramTape::Wide {
                    gates: prog,
                    sources,
                } => {
                    assert!(gates.end <= prog.len());
                    let g_slice = &prog[gates.clone()];
                    let src_base = sources.as_ptr();
                    let mut cur = *src_cursor;
                    for (j, &g) in g_slice.iter().enumerate() {
                        let tag = g.tag_and_dst >> 30;
                        let dst = g.tag_and_dst & NO_REG_WIDE;
                        match tag {
                            TAG_INPUT => {
                                let v = load_p(regs_ptr, dst as usize);
                                store_p(z_ptr, j, v);
                                store_p(a_ptr, j, v);
                                store_p(b_ptr, j, v);
                            }
                            TAG_LINEAR => {
                                let len0 = g.len0 as usize;
                                let x = eval_expr_avx2!(regs_ptr, src_base.add(cur), len0);
                                cur += len0;
                                store_p(regs_ptr, g.expr0_dst as usize, x);
                                store_p(a_ptr, j, x);
                                store_p(b_ptr, j, mask_v);
                                let val = if FULL_MASK { x } else { and_p(x, mask_v) };
                                store_p(z_ptr, j, val);
                                store_p(regs_ptr, dst as usize, val);
                            }
                            TAG_PRODUCT => {
                                let len0 = g.len0 as usize;
                                let x = eval_expr_avx2!(regs_ptr, src_base.add(cur), len0);
                                cur += len0;
                                store_p(regs_ptr, g.expr0_dst as usize, x);
                                let len1 = g.len1 as usize;
                                let y = eval_expr_avx2!(regs_ptr, src_base.add(cur), len1);
                                cur += len1;
                                store_p(regs_ptr, g.expr1_dst as usize, y);
                                store_p(a_ptr, j, x);
                                store_p(b_ptr, j, y);
                                let val = and_p(x, y);
                                store_p(z_ptr, j, val);
                                store_p(regs_ptr, dst as usize, val);
                            }
                            _ => {
                                let len0 = g.len0 as usize;
                                let x = eval_expr_avx2!(regs_ptr, src_base.add(cur), len0);
                                cur += len0;
                                store_p(regs_ptr, g.expr0_dst as usize, x);
                                store_p(a_ptr, j, mask_v);
                                store_p(b_ptr, j, x);
                                store_p(z_ptr, j, zero_v);
                            }
                        }
                    }
                    *src_cursor = cur;
                }
            }
        }
    }
}

/// Size of the symmetric difference of two sorted sets, if at most `max`.
fn difference_len(a: &[u32], b: &[u32], max: usize) -> Option<usize> {
    let (mut i, mut j, mut d) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
                continue;
            }
        }
        d += 1;
        if d > max {
            return None;
        }
    }
    d += a.len() - i + b.len() - j;
    (d <= max).then_some(d)
}

fn push_difference(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

#[inline(always)]
fn stage_word(planes: &mut [Plane], offset: usize, row: usize, word: u64) {
    planes[offset + (row & 63)].0[row >> 6] = word;
}

#[inline]
fn transpose_word(planes: &mut [Plane], offset: usize) {
    let tile: &mut [Plane; 64] = (&mut planes[offset..offset + 64]).try_into().unwrap();
    transpose(tile);
}

fn eval_planes(expr: &[usize], z: &[Plane]) -> Plane {
    expr.iter().fold(Plane::ZERO, |v, &i| xor(v, z[i]))
}

fn partition_columns_ranges<'a>(
    buffer: &'a mut [F128],
    rows: usize,
    used_words: usize,
    ranges: &[(usize, usize, usize)],
) -> Vec<Vec<&'a mut [F128]>> {
    let mut tasks = (0..ranges.len())
        .map(|_| Vec::with_capacity(used_words))
        .collect::<Vec<_>>();
    for column in buffer[..used_words * rows].chunks_exact_mut(rows) {
        let mut rest = column;
        let mut cursor = 0usize;
        for (task, &(first, _, end)) in tasks.iter_mut().zip(ranges) {
            let (_, tail) = rest.split_at_mut(first - cursor);
            let (part, tail) = tail.split_at_mut(end - first);
            task.push(part);
            rest = tail;
            cursor = end;
        }
    }
    tasks
}

impl Template {
    fn new(kind: OpKind, operations: Vec<usize>, capacity: usize) -> Self {
        if kind == OpKind::Blake3 {
            assert!(operations.len() <= capacity, "hash capacity");
            let table = transcript::hash_table();
            let gates_len = table.gates.len();
            let num_ops = operations.len();
            return Self {
                kind,
                source: Source::Hash,
                table,
                gates_len,
                pack: 1,
                base_k: hash::K,
                ports: hash::io_schema().iter().map(|p| p.word_col).collect(),
                operations,
                compacted: false,
                num_ops,
                op_stride: 0,
                compact_wires: Vec::new(),
                compact_is_inverse: Vec::new(),
                program: GateProgram::new(&[], 0),
                #[cfg(test)]
                task_rows: Mutex::new(Vec::new()),
                #[cfg(test)]
                scalar_rows: std::sync::atomic::AtomicUsize::new(0),
                #[cfg(test)]
                stored_words: std::sync::atomic::AtomicUsize::new(0),
            };
        }
        let pack = operations.len().div_ceil(capacity).next_power_of_two();
        let (source, base, ports) = match kind {
            OpKind::Fp2Mul => (Source::Fp2Mul, Fp2MulTable::builder(), (0..24).collect()),
            OpKind::Fp2Nonresidue => (
                Source::Fp2Nonresidue,
                Fp2NonresidueTable::builder(),
                (0..16).collect(),
            ),
            OpKind::FpMulConst(id) => (
                Source::FpMulConst { id },
                FpMulConstTable::builder(id),
                (0..8).collect(),
            ),
            OpKind::Fp2Frobenius(id) => (
                Source::Fp2Frobenius { id },
                Fp2FrobeniusTable::builder(id),
                (0..16).collect(),
            ),
            kind if kind.linear().is_some() => {
                let (inputs, outputs) = kind.linear().unwrap();
                let ports = (0..4 * (inputs + outputs.len())).collect();
                (
                    Source::Linear { inputs, outputs },
                    LinearTable::builder(inputs, outputs),
                    ports,
                )
            }
            OpKind::Select16 => (
                Source::Select16,
                Select16Table::builder(),
                (0..Select16Table::PORTS).collect(),
            ),
            OpKind::Field(modulus, k) => {
                let old = ArithmeticTable::builder(k, modulus.limbs());
                let mut b = BooleanBuilder::new(2048);
                b.gates = vec![Gate::Linear(vec![]); old.gates.len() + 1024];
                b.one = expanded(old.one);
                for (i, g) in old.gates.iter().enumerate() {
                    b.gates[expanded(i)] = mapped(g, expanded);
                }
                (
                    Source::Arithmetic {
                        kind: k,
                        modulus: modulus.limbs(),
                    },
                    b,
                    (0..8).chain(12..16).collect::<Vec<_>>(),
                )
            }
            OpKind::Word(k) => {
                let (b, inputs, outputs) = WordTable::builder(k);
                let ports = (0..inputs + outputs).collect();
                (Source::Word { inputs, outputs }, b, ports)
            }
            OpKind::WeightedMac => (
                Source::Scalar,
                ScalarTable::builder(),
                (0..12).chain(16..20).collect(),
            ),
            OpKind::Bridge => (Source::Bridge, transcript::bridge_builder(), vec![0, 1, 2]),
            _ => unreachable!(),
        };
        let base_k = base.gates.len().next_power_of_two();
        let table = if pack == 1 {
            base.finish()
        } else {
            let mut b = BooleanBuilder::new(base.one);
            b.gates.clear();
            for lane in 0..pack {
                let offset = lane * base_k;
                for (i, g) in base.gates.iter().enumerate() {
                    b.gates.push(if lane > 0 && i == base.one {
                        Gate::Linear(vec![base.one])
                    } else {
                        mapped(g, |i| i + offset)
                    });
                }
                if lane + 1 < pack {
                    b.gates.resize((lane + 1) * base_k, Gate::Linear(vec![]));
                }
            }
            b.finish()
        };
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        let gates_len = table.gates.len();
        let num_ops = operations.len();
        let template = Self {
            kind,
            source,
            table,
            gates_len,
            pack,
            base_k,
            ports,
            operations,
            compacted: false,
            num_ops,
            op_stride: 0,
            compact_wires: Vec::new(),
            compact_is_inverse: Vec::new(),
            program,
            #[cfg(test)]
            task_rows: Mutex::new(Vec::new()),
            #[cfg(test)]
            scalar_rows: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            stored_words: std::sync::atomic::AtomicUsize::new(0),
        };
        if template.restores_outputs() {
            let bits = template.output_bits();
            for lane in 0..pack {
                for bit in 0..bits {
                    assert!(
                        matches!(template.table.gates[template.output_index(lane, bit)], Gate::Input),
                        "supplied outputs must be input gates"
                    );
                }
            }
        }
        template
    }

    fn op_in_len(&self) -> usize {
        match self.source {
            Source::Hash => self.op_stride,
            Source::Fp2Mul => 16,
            Source::Fp2Nonresidue => 8,
            Source::FpMulConst { .. } => 4,
            Source::Fp2Frobenius { .. } => 8,
            Source::Linear { inputs, .. } => 4 * inputs,
            Source::Select16 => Select16Table::PORTS,
            Source::Scalar => 12,
            Source::Bridge => 2,
            Source::Arithmetic { .. } => 8,
            Source::Word { inputs, .. } => inputs,
        }
    }

    fn compact_for_prove(&mut self, ops: &[crate::trace::Operation]) {
        self.compacted = true;
        self.num_ops = self.operations.len();
        if self.num_ops == 0 {
            return;
        }
        let encode_wire = |w: usize| -> u32 { u32::try_from(w).expect("wire index exceeds u32") };
        match self.source {
            Source::Hash => {
                let stride = ops[self.operations[0]].inputs.len();
                self.op_stride = stride;
                self.compact_wires = Vec::with_capacity(self.num_ops * stride);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!(op.inputs.len(), stride);
                    self.compact_wires
                        .extend(op.inputs.iter().map(|&w| encode_wire(w)));
                }
            }
            Source::Fp2Mul => {
                self.op_stride = 24;
                self.compact_wires = Vec::with_capacity(self.num_ops * 24);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!((op.inputs.len(), op.outputs.len()), (16, 8));
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
            Source::Fp2Nonresidue => {
                self.op_stride = 16;
                self.compact_wires = Vec::with_capacity(self.num_ops * 16);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!((op.inputs.len(), op.outputs.len()), (8, 8));
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
            Source::FpMulConst { .. } => {
                self.op_stride = 8;
                self.compact_wires = Vec::with_capacity(self.num_ops * 8);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!((op.inputs.len(), op.outputs.len()), (4, 4));
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
            Source::Fp2Frobenius { .. } => {
                self.op_stride = 16;
                self.compact_wires = Vec::with_capacity(self.num_ops * 16);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!((op.inputs.len(), op.outputs.len()), (8, 8));
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
            Source::Linear { inputs, outputs } => {
                let n_in = 4 * inputs;
                let n_out = 4 * outputs.len();
                self.op_stride = n_in + n_out;
                self.compact_wires = vec![u32::MAX; self.num_ops * self.op_stride];
                for (k, &idx) in self.operations.iter().enumerate() {
                    let op = &ops[idx];
                    let base = k * self.op_stride;
                    for (j, &w) in op.inputs.iter().enumerate() {
                        self.compact_wires[base + j] = encode_wire(w);
                    }
                    for (j, &w) in op.outputs.iter().enumerate() {
                        self.compact_wires[base + n_in + j] = encode_wire(w);
                    }
                }
            }
            Source::Select16 => {
                self.op_stride = Select16Table::PORTS;
                self.compact_wires = Vec::with_capacity(self.num_ops * Select16Table::PORTS);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!(op.inputs.len() + op.outputs.len(), Select16Table::PORTS);
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
            Source::Scalar => {
                self.op_stride = 16;
                self.compact_wires = Vec::with_capacity(self.num_ops * 16);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!((op.inputs.len(), op.outputs.len()), (12, 4));
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
            Source::Bridge => {
                self.op_stride = 2;
                self.compact_wires = Vec::with_capacity(self.num_ops * 2);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!(op.inputs.len(), 2);
                    self.compact_wires
                        .extend(op.inputs.iter().map(|&w| encode_wire(w)));
                }
            }
            Source::Arithmetic { .. } => {
                self.op_stride = 12;
                self.compact_wires = Vec::with_capacity(self.num_ops * 12);
                self.compact_is_inverse = Vec::with_capacity(self.num_ops);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    if op.kind == OpKind::InverseFq {
                        assert_eq!((op.inputs.len(), op.outputs.len()), (4, 4));
                        self.compact_is_inverse.push(true);
                        self.compact_wires
                            .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                        self.compact_wires.extend([u32::MAX; 4]);
                    } else {
                        assert_eq!((op.inputs.len(), op.outputs.len()), (8, 4));
                        self.compact_is_inverse.push(false);
                        self.compact_wires
                            .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                    }
                }
            }
            Source::Word { inputs, outputs } => {
                self.op_stride = inputs + outputs;
                self.compact_wires = Vec::with_capacity(self.num_ops * self.op_stride);
                for &idx in &self.operations {
                    let op = &ops[idx];
                    assert_eq!((op.inputs.len(), op.outputs.len()), (inputs, outputs));
                    self.compact_wires
                        .extend(op.inputs.iter().chain(&op.outputs).map(|&w| encode_wire(w)));
                }
            }
        }
    }

    fn drop_compile_bloat(&mut self) {
        self.operations = Vec::new();
        self.table.gates = Vec::new();
    }

    #[inline(always)]
    fn num_ops(&self) -> usize {
        if self.compacted {
            self.num_ops
        } else {
            self.operations.len()
        }
    }

    #[inline(always)]
    fn op_at<'a>(&'a self, trace: Option<&'a Trace>, idx: usize) -> Option<OpRef<'a>> {
        if idx >= self.num_ops() {
            return None;
        }
        if self.compacted {
            let start = idx * self.op_stride;
            return Some(OpRef::Compact {
                wires: &self.compact_wires[start..start + self.op_stride],
                is_inverse: self.compact_is_inverse.get(idx).copied().unwrap_or(false),
                in_len: self.op_in_len(),
            });
        }
        let trace = trace.expect("trace required for uncompacted Template");
        Some(OpRef::Trace(&trace.ops[self.operations[idx]]))
    }

    fn io(&self) -> Vec<IoWord> {
        if matches!(self.source, Source::Hash) {
            return hash::io_schema();
        }
        (0..self.pack)
            .flat_map(|j| {
                self.ports
                    .iter()
                    .map(move |&p| IoWord::output(j * self.base_k / 128 + p))
            })
            .collect()
    }
    fn row(&self, trace: &Trace, w: &WitnessFiller, row: usize) -> Vec<bool> {
        #[cfg(test)]
        self.scalar_rows
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if matches!(self.source, Source::Hash) {
            let op = &trace.ops[self.operations[row]];
            let inputs = op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
            let outputs = op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
            return transcript::compression_row(&inputs, Some(&outputs));
        }
        let mut z = vec![false; self.table.r1cs.k()];
        let mut restore = Vec::new();
        let write_word = |z: &mut [bool], base_bit: usize, word: u64| {
            for bit in 0..64 {
                z[base_bit + bit] = (word >> bit) & 1 != 0;
            }
        };
        for lane in 0..self.pack {
            let offset = lane * self.base_k;
            let op = self
                .operations
                .get(row * self.pack + lane)
                .map(|&i| &trace.ops[i]);
            let inputs = op
                .map(|op| op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>())
                .unwrap_or_default();
            let outputs = op
                .map(|op| op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>())
                .unwrap_or_default();
            match self.source {
                Source::Fp2Mul => {
                    let ins: [u64; 16] = if op.is_some() {
                        inputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 16]
                    };
                    let outs: [u64; 8] = if op.is_some() {
                        outputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 8]
                    };
                    let (q, r) = Fp2MulTable::advice(&ins);
                    for (j, &word) in ins.iter().chain(&r).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                    for (j, &word) in q.iter().enumerate() {
                        write_word(&mut z, offset + Fp2MulTable::QUOTIENT_BIT + j * 64, word);
                    }
                    restore.push((offset + Fp2MulTable::OUTPUT_WORD * 128, outs.to_vec()));
                }
                Source::Fp2Nonresidue => {
                    let ins: [u64; 8] = if op.is_some() {
                        inputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 8]
                    };
                    let outs: [u64; 8] = if op.is_some() {
                        outputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 8]
                    };
                    let (q, r) = Fp2NonresidueTable::advice(&ins);
                    for (j, &word) in ins.iter().chain(&r).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                    for (j, &value) in q.iter().enumerate() {
                        for bit in 0..4 {
                            z[offset + Fp2NonresidueTable::QUOTIENT_BIT + j * 4 + bit] =
                                (value >> bit) & 1 != 0;
                        }
                    }
                    restore.push((offset + Fp2NonresidueTable::OUTPUT_WORD * 128, outs.to_vec()));
                }
                Source::FpMulConst { id } => {
                    let ins: [u64; 4] = if op.is_some() {
                        inputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 4]
                    };
                    let outs: [u64; 4] = if op.is_some() {
                        outputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 4]
                    };
                    let (q, r) = FpMulConstTable::advice(id, &ins);
                    for (j, &word) in ins.iter().chain(&r).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                    for (j, &word) in q.iter().enumerate() {
                        write_word(&mut z, offset + FpMulConstTable::QUOTIENT_BIT + j * 64, word);
                    }
                    restore.push((offset + FpMulConstTable::OUTPUT_WORD * 128, outs.to_vec()));
                }
                Source::Fp2Frobenius { id } => {
                    let ins: [u64; 8] = if op.is_some() {
                        inputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 8]
                    };
                    let outs: [u64; 8] = if op.is_some() {
                        outputs.as_slice().try_into().unwrap()
                    } else {
                        [0; 8]
                    };
                    let (q, r) = Fp2FrobeniusTable::advice(id, &ins);
                    for (j, &word) in ins.iter().chain(&r).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                    for (j, &word) in q.iter().enumerate() {
                        write_word(
                            &mut z,
                            offset + Fp2FrobeniusTable::QUOTIENT_BIT + j * 64,
                            word,
                        );
                    }
                    restore.push((offset + Fp2FrobeniusTable::OUTPUT_WORD * 128, outs.to_vec()));
                }
                Source::Linear {
                    inputs: n_el,
                    outputs: combs,
                } => {
                    let ins = if op.is_some() {
                        inputs
                    } else {
                        vec![0; 4 * n_el]
                    };
                    let outs = if op.is_some() {
                        outputs
                    } else {
                        vec![0; 4 * combs.len()]
                    };
                    let (q, r) = LinearTable::advice(n_el, combs, &ins);
                    for (j, &word) in ins.iter().chain(&r).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                    let mut at = offset + 512 * (n_el + combs.len());
                    for (comb, &value) in combs.iter().zip(&q) {
                        for bit in 0..comb.quotient_bits() {
                            z[at + bit] = (value >> bit) & 1 != 0;
                        }
                        at += comb.quotient_bits();
                    }
                    restore.push((offset + 4 * n_el * 128, outs));
                }
                Source::Select16 => {
                    if op.is_some() {
                        for (j, &word) in inputs.iter().chain(&outputs).enumerate() {
                            write_word(&mut z, offset + j * 128, word);
                        }
                    }
                }
                Source::Hash => unreachable!(),
                Source::Scalar => {
                    let (ins, outs) = if op.is_some() {
                        (inputs, outputs)
                    } else {
                        let mut ins = vec![0; 12];
                        ins[0] = 1;
                        (ins, vec![0; 4])
                    };
                    let (q, r) = ScalarTable::advice(&ins);
                    let mut q = q.to_u64_digits();
                    q.resize(4, 0);
                    let mut r = r.to_u64_digits();
                    r.resize(4, 0);
                    for (j, &word) in ins.iter().chain(&q).chain(&r).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                    restore.push((offset + 16 * 128, outs));
                }
                Source::Bridge => {
                    for (j, &word) in inputs.iter().enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                }
                Source::Arithmetic { kind, modulus } => {
                    let (left, right, result): ([u64; 4], [u64; 4], [u64; 4]) =
                        if let Some(op) = op {
                            let a: [u64; 4] = inputs[..4].try_into().unwrap();
                            if op.kind == OpKind::InverseFq {
                                (a, outputs.as_slice().try_into().unwrap(), [1, 0, 0, 0])
                            } else {
                                (
                                    a,
                                    inputs[4..8].try_into().unwrap(),
                                    outputs.as_slice().try_into().unwrap(),
                                )
                            }
                        } else {
                            ([0; 4], [0; 4], [0; 4])
                        };
                    let (q, r) = ArithmeticTable::advice_limbs_for(kind, modulus, left, right);
                    for (j, value) in [left, right, q, r].iter().enumerate() {
                        for (limb, &word) in value.iter().enumerate() {
                            write_word(&mut z, offset + (j * 4 + limb) * 128, word);
                        }
                    }
                    restore.push((offset + 12 * 128, result.to_vec()));
                }
                Source::Word {
                    inputs: n_in,
                    outputs: n_out,
                } => {
                    let (ins, outs) = if op.is_some() {
                        (inputs, outputs)
                    } else {
                        let out = vec![
                            if matches!(self.kind, OpKind::Word(WordKind::Not | WordKind::Eq)) {
                                u64::MAX
                            } else {
                                0
                            };
                            n_out
                        ];
                        (vec![0; n_in], out)
                    };
                    for (j, &word) in ins.iter().chain(&outs).enumerate() {
                        write_word(&mut z, offset + j * 128, word);
                    }
                }
            }
        }
        self.table.fill(&mut z);
        for (base_bit, words) in restore {
            for (j, &word) in words.iter().enumerate() {
                write_word(&mut z, base_bit + j * 128, word);
            }
        }
        z
    }
    #[cfg(test)]
    fn fill(
        &self,
        trace: &Trace,
        w: &WitnessFiller,
        nu: usize,
        dst: SlotWitnessDest<'_>,
    ) -> Vec<u8> {
        self.fill_inner(Some(trace), w, nu, dst, true)
    }

    fn fill_without_stripe(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        nu: usize,
        dst: SlotWitnessDest<'_>,
    ) {
        let stripe = self.fill_inner(trace, w, nu, dst, false);
        if !stripe.is_empty() {
            flock_core::scratch::give_u8(stripe);
        }
    }

    fn fill_inner(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        nu: usize,
        dst: SlotWitnessDest<'_>,
        emit_stripe: bool,
    ) -> Vec<u8> {
        if matches!(self.source, Source::Hash) {
            let blocks = (0..self.num_ops())
                .map(|idx| {
                    let op = self.op_at(trace, idx).expect("hash op in bounds");
                    let inputs = (0..op.inputs_len())
                        .map(|j| op.input(w, j))
                        .collect::<Vec<_>>();
                    transcript::compression(&inputs)
                })
                .collect::<Vec<_>>();
            return hash::generate_witness_batch_major_partial_into(&blocks, nu, dst);
        }
        let k = self.table.r1cs.k();
        let rows = 1 << nu;
        let live_rows = self.num_ops().div_ceil(self.pack);
        // elide_padding_writes guarantees zeroed or unread dropped words.
        // Skip kernels read 512-bit windows: four packed rows. Below 64
        // rows, an 8192-bit window spans columns and can read their gaps.
        let elide = dst.elide_padding_writes && rows >= 64;
        let real_used_words = self.table.r1cs.useful_bits.div_ceil(128);
        // The union fold reads ceil(count / 8) stripe groups when stripes are
        // emitted. Direct dense-q lincheck skips stripe allocation entirely.
        let mut stripe = if emit_stripe {
            flock_core::scratch::take_u8(k * rows / 8)
        } else {
            Vec::new()
        };
        if !elide && live_rows < rows {
            for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                buf.par_chunks_exact_mut(rows).for_each(|col| {
                    col[live_rows..].fill(F128::ZERO);
                });
            }
            #[cfg(test)]
            self.stored_words.fetch_add(
                3 * (k / 128) * (rows - live_rows),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if live_rows == 0 {
            return stripe;
        }
        if !elide && real_used_words < k / 128 {
            for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                buf[real_used_words * rows..]
                    .par_chunks_exact_mut(rows)
                    .for_each(|col| {
                        col[..live_rows].fill(F128::ZERO);
                    });
            }
            #[cfg(test)]
            self.stored_words.fetch_add(
                3 * (k / 128 - real_used_words) * live_rows,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let clear_end = if elide {
            live_rows.next_multiple_of(4)
        } else {
            live_rows
        };
        let threads = rayon::current_num_threads().max(1);
        let chunk = if threads == 1 {
            live_rows
        } else if live_rows >= threads * ROWS {
            (live_rows / (threads * 4) / ROWS * ROWS).max(ROWS)
        } else {
            live_rows.div_ceil(threads).next_multiple_of(8).min(ROWS)
        };
        let mut ranges = Vec::with_capacity(live_rows.div_ceil(chunk));
        let mut first = 0;
        while first < live_rows {
            let task_live = (live_rows - first).min(chunk);
            let end = if first + chunk >= live_rows {
                clear_end
            } else {
                first + task_live
            };
            ranges.push((first, task_live, end));
            first += task_live;
        }
        let mut stripe_slices: Vec<&mut [u8]> = Vec::with_capacity(ranges.len());
        if emit_stripe {
            let mut stripe_rest = &mut stripe[..live_rows.div_ceil(8) * k];
            for &(_, task_live, _) in &ranges {
                let bytes = task_live.div_ceil(8) * k;
                let (part, tail) = stripe_rest.split_at_mut(bytes);
                stripe_slices.push(part);
                stripe_rest = tail;
            }
            debug_assert!(stripe_rest.is_empty());
        } else {
            stripe_slices.resize_with(ranges.len(), || &mut []);
        }
        let zero_stripe_dead =
            emit_stripe && (!elide || !dst.dead_padding_unread) && real_used_words < k / 128;
        partition_columns_ranges(dst.z, rows, real_used_words, &ranges)
            .into_par_iter()
            .zip(partition_columns_ranges(dst.a, rows, real_used_words, &ranges))
            .zip(partition_columns_ranges(dst.b, rows, real_used_words, &ranges))
            .zip(stripe_slices.into_par_iter())
            .zip(ranges.into_par_iter())
            .for_each_init(
                || vec![Plane::ZERO; self.program.num_regs],
                |regs, ((((z, a), b), stripe), (first, task_live, end))| {
                    self.fill_rows(
                        trace,
                        w,
                        first,
                        task_live,
                        end - first,
                        real_used_words,
                        zero_stripe_dead,
                        [z, a, b],
                        stripe,
                        regs,
                    );
                },
            );
        stripe
    }

    #[inline(never)]
    fn stage_and_transpose_regs(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        row_base: usize,
        live: usize,
        regs: &mut [Plane],
    ) -> bool {
        let one_reg = self.program.input_reg(self.table.one);
        regs[..self.program.num_input_regs].fill(Plane::ZERO);
        let mask = Plane(std::array::from_fn(|t| match live.saturating_sub(64 * t).min(64) {
            0 => 0,
            rows => u64::MAX >> (64 - rows),
        }));
        regs[one_reg] = mask;
        let mut changed = false;
        for row in 0..live {
            for lane in 0..self.pack {
                let offset = lane * self.base_k;
                let op = self.op_at(trace, (row_base + row) * self.pack + lane);
                match self.source {
                    Source::Fp2Mul => {
                        let (inputs, out): ([u64; 16], [u64; 8]) = if let Some(op) = op {
                            assert_eq!((op.inputs_len(), op.outputs_len()), (16, 8));
                            (
                                std::array::from_fn(|j| op.input(w, j)),
                                std::array::from_fn(|j| op.output(w, j)),
                            )
                        } else {
                            ([0; 16], [0; 8])
                        };
                        let (q, r) = Fp2MulTable::advice(&inputs);
                        changed |= out != r;
                        for (j, &word) in inputs.iter().chain(&r).enumerate() {
                            let reg = self.program.input_word_reg(offset + j * 128);
                            stage_word(regs, reg, row, word);
                        }
                        for (j, &word) in q.iter().enumerate() {
                            let reg = self
                                .program
                                .input_word_reg(offset + Fp2MulTable::QUOTIENT_BIT + j * 64);
                            stage_word(regs, reg, row, word);
                        }
                    }
                    Source::Fp2Nonresidue => {
                        let (inputs, out): ([u64; 8], [u64; 8]) = if let Some(op) = op {
                            assert_eq!((op.inputs_len(), op.outputs_len()), (8, 8));
                            (
                                std::array::from_fn(|j| op.input(w, j)),
                                std::array::from_fn(|j| op.output(w, j)),
                            )
                        } else {
                            ([0; 8], [0; 8])
                        };
                        let (q, r) = Fp2NonresidueTable::advice(&inputs);
                        changed |= out != r;
                        for (j, &word) in inputs.iter().chain(&r).enumerate() {
                            let reg = self.program.input_word_reg(offset + j * 128);
                            stage_word(regs, reg, row, word);
                        }
                        for (j, &value) in q.iter().enumerate() {
                            for bit in 0..4 {
                                let reg = self.program.input_reg(
                                    offset + Fp2NonresidueTable::QUOTIENT_BIT + j * 4 + bit,
                                );
                                regs[reg][row / 64] |= ((value >> bit) & 1) << (row % 64);
                            }
                        }
                    }
                    Source::FpMulConst { id } => {
                        let (inputs, out): ([u64; 4], [u64; 4]) = if let Some(op) = op {
                            assert_eq!((op.inputs_len(), op.outputs_len()), (4, 4));
                            (
                                std::array::from_fn(|j| op.input(w, j)),
                                std::array::from_fn(|j| op.output(w, j)),
                            )
                        } else {
                            ([0; 4], [0; 4])
                        };
                        let (q, r) = FpMulConstTable::advice(id, &inputs);
                        changed |= out != r;
                        for (j, &word) in inputs.iter().chain(&r).enumerate() {
                            let reg = self.program.input_word_reg(offset + j * 128);
                            stage_word(regs, reg, row, word);
                        }
                        for (j, &word) in q.iter().enumerate() {
                            let reg = self
                                .program
                                .input_word_reg(offset + FpMulConstTable::QUOTIENT_BIT + j * 64);
                            stage_word(regs, reg, row, word);
                        }
                    }
                    Source::Fp2Frobenius { id } => {
                        let (inputs, out): ([u64; 8], [u64; 8]) = if let Some(op) = op {
                            assert_eq!((op.inputs_len(), op.outputs_len()), (8, 8));
                            (
                                std::array::from_fn(|j| op.input(w, j)),
                                std::array::from_fn(|j| op.output(w, j)),
                            )
                        } else {
                            ([0; 8], [0; 8])
                        };
                        let (q, r) = Fp2FrobeniusTable::advice(id, &inputs);
                        changed |= out != r;
                        for (j, &word) in inputs.iter().chain(&r).enumerate() {
                            let reg = self.program.input_word_reg(offset + j * 128);
                            stage_word(regs, reg, row, word);
                        }
                        for (j, &word) in q.iter().enumerate() {
                            let reg = self
                                .program
                                .input_word_reg(offset + Fp2FrobeniusTable::QUOTIENT_BIT + j * 64);
                            stage_word(regs, reg, row, word);
                        }
                    }
                    Source::Linear {
                        inputs: n_el,
                        outputs: combs,
                    } => {
                        let n_in = 4 * n_el;
                        let n_out = 4 * combs.len();
                        let mut inputs = [0u64; 64];
                        let mut out = [0u64; 64];
                        if let Some(op) = op {
                            for j in 0..op.inputs_len() {
                                inputs[j] = op.input(w, j);
                            }
                            for j in 0..op.outputs_len() {
                                out[j] = op.output(w, j);
                            }
                        }
                        let mut q = [0u64; 16];
                        let mut r = [0u64; 64];
                        LinearTable::advice_into(
                            n_el,
                            combs,
                            &inputs[..n_in],
                            &mut q[..combs.len()],
                            &mut r[..n_out],
                        );
                        changed |= out[..n_out] != r[..n_out];
                        for (j, &word) in inputs[..n_in].iter().chain(&r[..n_out]).enumerate() {
                            let reg = self.program.input_word_reg(offset + j * 128);
                            stage_word(regs, reg, row, word);
                        }
                        let mut at = offset + 512 * (n_el + combs.len());
                        for (combination, &value) in combs.iter().zip(&q) {
                            for bit in 0..combination.quotient_bits() {
                                let reg = self.program.input_reg(at + bit);
                                regs[reg][row / 64] |= ((value >> bit) & 1) << (row % 64);
                            }
                            at += combination.quotient_bits();
                        }
                    }
                    Source::Select16 => {
                        if let Some(op) = op {
                            match op {
                                OpRef::Compact { wires, .. } => {
                                    for (j, &wire) in wires.iter().enumerate() {
                                        let reg = self.program.input_word_reg(offset + j * 128);
                                        stage_word(regs, reg, row, OpRef::read_wire(w, wire));
                                    }
                                }
                                OpRef::Trace(t_op) => {
                                    for (j, &wire) in
                                        t_op.inputs.iter().chain(&t_op.outputs).enumerate()
                                    {
                                        let reg = self.program.input_word_reg(offset + j * 128);
                                        stage_word(regs, reg, row, w[wire]);
                                    }
                                }
                            }
                        }
                    }
                    Source::Hash => unreachable!(),
                    Source::Scalar => {
                        let (inputs, out) = if let Some(op) = op {
                            (
                                (0..op.inputs_len())
                                    .map(|j| op.input(w, j))
                                    .collect::<Vec<_>>(),
                                (0..op.outputs_len())
                                    .map(|j| op.output(w, j))
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            let mut inputs = vec![0; 12];
                            inputs[0] = 1;
                            (inputs, vec![0; 4])
                        };
                        let (q, r) = ScalarTable::advice(&inputs);
                        let mut q = q.to_u64_digits();
                        q.resize(4, 0);
                        let mut r = r.to_u64_digits();
                        r.resize(4, 0);
                        changed |= out != r;
                        for (j, &word) in inputs.iter().chain(&q).chain(&r).enumerate() {
                            let reg = self.program.input_word_reg(offset + j * 128);
                            stage_word(regs, reg, row, word);
                        }
                    }
                    Source::Bridge => {
                        if let Some(op) = op {
                            for j in 0..op.inputs_len() {
                                let reg = self.program.input_word_reg(offset + j * 128);
                                stage_word(regs, reg, row, op.input(w, j));
                            }
                        }
                    }
                    Source::Arithmetic { kind, modulus } => {
                        let (left, right, result): ([u64; 4], [u64; 4], [u64; 4]) =
                            if let Some(op) = op {
                                if op.is_inverse() {
                                    let right = match op {
                                        OpRef::Compact { .. } => {
                                            std::array::from_fn(|j| op.input(w, 4 + j))
                                        }
                                        OpRef::Trace(_) => std::array::from_fn(|j| op.output(w, j)),
                                    };
                                    (
                                        std::array::from_fn(|j| op.input(w, j)),
                                        right,
                                        [1, 0, 0, 0],
                                    )
                                } else {
                                    (
                                        std::array::from_fn(|j| op.input(w, j)),
                                        std::array::from_fn(|j| op.input(w, 4 + j)),
                                        std::array::from_fn(|j| op.output(w, j)),
                                    )
                                }
                            } else {
                                ([0; 4], [0; 4], [0; 4])
                            };
                        let (q, r) = ArithmeticTable::advice_limbs_for(kind, modulus, left, right);
                        changed |= result != r;
                        for (j, value) in [left, right, q, r].iter().enumerate() {
                            for (limb, &word) in value.iter().enumerate() {
                                let reg = self
                                    .program
                                    .input_word_reg(offset + (j * 4 + limb) * 128);
                                stage_word(regs, reg, row, word);
                            }
                        }
                    }
                    Source::Word { inputs: n_in, .. } => {
                        if let Some(op) = op {
                            match op {
                                OpRef::Compact { wires, .. } => {
                                    for (j, &wire) in wires.iter().enumerate() {
                                        let reg = self.program.input_word_reg(offset + j * 128);
                                        stage_word(regs, reg, row, OpRef::read_wire(w, wire));
                                    }
                                }
                                OpRef::Trace(t_op) => {
                                    for (j, &wire) in
                                        t_op.inputs.iter().chain(&t_op.outputs).enumerate()
                                    {
                                        let reg = self.program.input_word_reg(offset + j * 128);
                                        stage_word(regs, reg, row, w[wire]);
                                    }
                                }
                            }
                        } else if matches!(
                            self.kind,
                            OpKind::Word(WordKind::Not | WordKind::Eq)
                        ) {
                            let reg = self.program.input_word_reg(offset + n_in * 128);
                            stage_word(regs, reg, row, u64::MAX);
                        }
                    }
                }
            }
        }
        // Transpose staged 64-bit input words into bit planes in place inside `regs`.
        for lane in 0..self.pack {
            let offset = lane * self.base_k;
            match self.source {
                Source::Fp2Mul => {
                    for j in 0..24 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                    for j in 0..8 {
                        transpose_word(
                            regs,
                            self.program
                                .input_word_reg(offset + Fp2MulTable::QUOTIENT_BIT + j * 64),
                        );
                    }
                }
                Source::Fp2Nonresidue => {
                    for j in 0..16 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
                Source::FpMulConst { .. } => {
                    for j in 0..8 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                    for j in 0..4 {
                        transpose_word(
                            regs,
                            self.program
                                .input_word_reg(offset + FpMulConstTable::QUOTIENT_BIT + j * 64),
                        );
                    }
                }
                Source::Fp2Frobenius { .. } => {
                    for j in 0..16 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                    for j in 0..8 {
                        transpose_word(
                            regs,
                            self.program
                                .input_word_reg(offset + Fp2FrobeniusTable::QUOTIENT_BIT + j * 64),
                        );
                    }
                }
                Source::Linear { inputs, outputs } => {
                    let total = 4 * (inputs + outputs.len());
                    for j in 0..total {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
                Source::Select16 => {
                    for j in 0..Select16Table::PORTS {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
                Source::Hash => unreachable!(),
                Source::Scalar => {
                    for j in 0..20 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
                Source::Bridge => {
                    for j in 0..2 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
                Source::Arithmetic { .. } => {
                    for j in 0..16 {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
                Source::Word { inputs, outputs } => {
                    for j in 0..inputs + outputs {
                        transpose_word(regs, self.program.input_word_reg(offset + j * 128));
                    }
                }
            }
        }
        changed
    }

    #[inline(never)]
    fn eval_changed_full_planes(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        row_base: usize,
        live: usize,
        used_words: usize,
        mask: Plane,
        full_mask: bool,
        regs: &mut [Plane],
        compute_ab: bool,
    ) -> (Vec<Plane>, Vec<Plane>, Vec<Plane>) {
        let gates = self.gates_len;
        let clear_planes = used_words * 128;
        let mut full_z = vec![Plane::ZERO; clear_planes];
        let mut src_cursor = 0usize;
        let mut z_word = [Plane::ZERO; 128];
        let mut a = [Plane::ZERO; 128];
        let mut b = [Plane::ZERO; 128];
        for word in 0..used_words {
            let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
            if range.len() < 128 {
                z_word.fill(Plane::ZERO);
            }
            self.program.run(
                range,
                &mut src_cursor,
                mask,
                full_mask,
                regs,
                &mut z_word,
                &mut a,
                &mut b,
            );
            full_z[word * 128..(word + 1) * 128].copy_from_slice(&z_word);
        }
        let out_words = self.output_bits() / 64;
        for lane in 0..self.pack {
            for limb in 0..out_words {
                let base_idx = self.output_index(lane, limb * 64);
                full_z[base_idx..base_idx + 64].fill(Plane::ZERO);
            }
        }
        for row in 0..live {
            for lane in 0..self.pack {
                let op = self.op_at(trace, (row_base + row) * self.pack + lane);
                for limb in 0..out_words {
                    let val = if let Some(op) = op {
                        if op.is_inverse() {
                            if limb == 0 { 1 } else { 0 }
                        } else {
                            op.output(w, limb)
                        }
                    } else {
                        0
                    };
                    stage_word(&mut full_z, self.output_index(lane, limb * 64), row, val);
                }
            }
        }
        for lane in 0..self.pack {
            for limb in 0..out_words {
                transpose_word(&mut full_z, self.output_index(lane, limb * 64));
            }
        }
        if !compute_ab {
            return (full_z, Vec::new(), Vec::new());
        }
        let mut full_a = vec![Plane::ZERO; clear_planes];
        let mut full_b = vec![Plane::ZERO; clear_planes];
        for i in 0..gates {
            full_a[i] = eval_planes(&self.table.r1cs.a_0.rows[i], &full_z);
            full_b[i] = eval_planes(&self.table.r1cs.b_0.rows[i], &full_z);
        }
        (full_z, full_a, full_b)
    }

    /// Generate ONLY `z` directly into compacted dense `q_slot` (length
    /// `real_used_words * n_t`, column stride `n_t`).
    fn fill_z_dense_into(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        n_t: usize,
        q_slot: &mut [F128],
    ) {
        if n_t == 0 {
            return;
        }
        if matches!(self.source, Source::Hash) {
            hash::generate_z_dense_into_indexed(n_t, q_slot, |idx| {
                let op = self.op_at(trace, idx).expect("hash op in bounds");
                let inputs = (0..op.inputs_len())
                    .map(|j| op.input(w, j))
                    .collect::<Vec<_>>();
                transcript::compression(&inputs)
            });
            return;
        }
        let real_used_words = self.table.r1cs.useful_bits.div_ceil(128);
        assert_eq!(q_slot.len(), real_used_words * n_t, "dense q_slot length");
        let threads = rayon::current_num_threads().max(1);
        let chunk = if threads == 1 {
            n_t
        } else if n_t >= threads * ROWS {
            (n_t / (threads * 4) / ROWS * ROWS).max(ROWS)
        } else {
            n_t.div_ceil(threads).next_multiple_of(8).min(ROWS)
        };
        let mut ranges = Vec::with_capacity(n_t.div_ceil(chunk));
        let mut first = 0;
        while first < n_t {
            let task_live = (n_t - first).min(chunk);
            ranges.push((first, task_live, first + task_live));
            first += task_live;
        }
        let gates = self.gates_len;
        let use_stream = real_used_words * n_t >= 65_536;
        partition_columns_ranges(q_slot, n_t, real_used_words, &ranges)
            .into_par_iter()
            .zip(ranges.into_par_iter())
            .for_each_init(
                || vec![Plane::ZERO; self.program.num_regs],
                |regs, (mut z_cols, (first, count, _))| {
                    for start in (0..count).step_by(ROWS) {
                        let live = (count - start).min(ROWS);
                        let full_mask = live == ROWS;
                        let mask = Plane(std::array::from_fn(|t| {
                            match live.saturating_sub(64 * t).min(64) {
                                0 => 0,
                                rows => u64::MAX >> (64 - rows),
                            }
                        }));
                        let changed =
                            self.stage_and_transpose_regs(trace, w, first + start, live, regs);
                        if !changed {
                            let mut src_cursor = 0usize;
                            let mut z_word = [Plane::ZERO; 128];
                            let mut a = [Plane::ZERO; 128];
                            let mut b = [Plane::ZERO; 128];
                            for word in 0..real_used_words {
                                let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
                                if range.len() < 128 {
                                    z_word.fill(Plane::ZERO);
                                }
                                self.program.run(
                                    range,
                                    &mut src_cursor,
                                    mask,
                                    full_mask,
                                    regs,
                                    &mut z_word,
                                    &mut a,
                                    &mut b,
                                );
                                let (low_s, high_s) = z_word.split_at_mut(64);
                                let low: &mut [Plane; 64] = low_s.try_into().unwrap();
                                let high: &mut [Plane; 64] = high_s.try_into().unwrap();
                                transpose(low);
                                transpose(high);
                                let dst = &mut z_cols[word][start..start + live];
                                #[cfg(target_arch = "x86_64")]
                                if live == ROWS && std::is_x86_feature_detected!("avx2") {
                                    unsafe {
                                        if use_stream {
                                            store_f128_full_avx2::<true>(low, high, dst);
                                        } else {
                                            store_f128_full_avx2::<false>(low, high, dst);
                                        }
                                    }
                                    continue;
                                }
                                for (row, value) in dst.iter_mut().enumerate() {
                                    *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
                                }
                            }
                        } else {
                            let (full_z, _, _) = self.eval_changed_full_planes(
                                trace,
                                w,
                                first + start,
                                live,
                                real_used_words,
                                mask,
                                full_mask,
                                regs,
                                false,
                            );
                            for word in 0..real_used_words {
                                let mut low: [Plane; 64] =
                                    full_z[word * 128..word * 128 + 64].try_into().unwrap();
                                let mut high: [Plane; 64] =
                                    full_z[word * 128 + 64..(word + 1) * 128].try_into().unwrap();
                                transpose(&mut low);
                                transpose(&mut high);
                                let dst = &mut z_cols[word][start..start + live];
                                #[cfg(target_arch = "x86_64")]
                                if live == ROWS && std::is_x86_feature_detected!("avx2") {
                                    unsafe {
                                        if use_stream {
                                            store_f128_full_avx2::<true>(&low, &high, dst);
                                        } else {
                                            store_f128_full_avx2::<false>(&low, &high, dst);
                                        }
                                    }
                                    continue;
                                }
                                for (row, value) in dst.iter_mut().enumerate() {
                                    *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
                                }
                            }
                        }
                    }
                },
            );
        #[cfg(target_arch = "x86_64")]
        if use_stream && std::is_x86_feature_detected!("avx2") {
            unsafe { std::arch::x86_64::_mm_sfence() };
        }
    }

    /// Generate `(z, a, b)` directly into compacted dense slots (each length
    /// `real_used_words * n_t`, column stride `n_t`) in a single pass.
    #[cfg(feature = "gpu")]
    fn fill_zab_dense_into(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        n_t: usize,
        q_slot: &mut [F128],
        a_slot: &mut [F128],
        b_slot: &mut [F128],
    ) {
        if n_t == 0 {
            return;
        }
        if matches!(self.source, Source::Hash) {
            hash::generate_zab_dense_into_indexed(n_t, q_slot, a_slot, b_slot, |idx| {
                let op = self.op_at(trace, idx).expect("hash op in bounds");
                let inputs = (0..op.inputs_len())
                    .map(|j| op.input(w, j))
                    .collect::<Vec<_>>();
                transcript::compression(&inputs)
            });
            return;
        }
        let real_used_words = self.table.r1cs.useful_bits.div_ceil(128);
        let expect_len = real_used_words * n_t;
        assert_eq!(q_slot.len(), expect_len, "dense q_slot length");
        assert_eq!(a_slot.len(), expect_len, "dense a_slot length");
        assert_eq!(b_slot.len(), expect_len, "dense b_slot length");
        let threads = rayon::current_num_threads().max(1);
        let chunk = if threads == 1 {
            n_t
        } else if n_t >= threads * ROWS {
            (n_t / (threads * 4) / ROWS * ROWS).max(ROWS)
        } else {
            n_t.div_ceil(threads).next_multiple_of(8).min(ROWS)
        };
        let mut ranges = Vec::with_capacity(n_t.div_ceil(chunk));
        let mut first = 0;
        while first < n_t {
            let task_live = (n_t - first).min(chunk);
            ranges.push((first, task_live, first + task_live));
            first += task_live;
        }
        let gates = self.gates_len;
        let use_stream = real_used_words * n_t >= 65_536;
        let store_word = |planes: &mut [Plane; 128], dst: &mut [F128], live: usize| {
            let (low_s, high_s) = planes.split_at_mut(64);
            let low: &mut [Plane; 64] = low_s.try_into().unwrap();
            let high: &mut [Plane; 64] = high_s.try_into().unwrap();
            transpose(low);
            transpose(high);
            #[cfg(target_arch = "x86_64")]
            if live == ROWS && std::is_x86_feature_detected!("avx2") {
                unsafe {
                    if use_stream {
                        store_f128_full_avx2::<true>(low, high, dst);
                    } else {
                        store_f128_full_avx2::<false>(low, high, dst);
                    }
                }
                return;
            }
            for (row, value) in dst.iter_mut().enumerate() {
                *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
            }
        };
        let z_parts = partition_columns_ranges(q_slot, n_t, real_used_words, &ranges);
        let a_parts = partition_columns_ranges(a_slot, n_t, real_used_words, &ranges);
        let b_parts = partition_columns_ranges(b_slot, n_t, real_used_words, &ranges);
        z_parts
            .into_par_iter()
            .zip(a_parts.into_par_iter())
            .zip(b_parts.into_par_iter())
            .zip(ranges.into_par_iter())
            .for_each_init(
                || vec![Plane::ZERO; self.program.num_regs],
                |regs, (((mut z_cols, mut a_cols), mut b_cols), (first, count, _))| {
                    for start in (0..count).step_by(ROWS) {
                        let live = (count - start).min(ROWS);
                        let full_mask = live == ROWS;
                        let mask = Plane(std::array::from_fn(|t| {
                            match live.saturating_sub(64 * t).min(64) {
                                0 => 0,
                                rows => u64::MAX >> (64 - rows),
                            }
                        }));
                        let changed =
                            self.stage_and_transpose_regs(trace, w, first + start, live, regs);
                        if !changed {
                            let mut src_cursor = 0usize;
                            let mut z_word = [Plane::ZERO; 128];
                            let mut a = [Plane::ZERO; 128];
                            let mut b = [Plane::ZERO; 128];
                            for word in 0..real_used_words {
                                let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
                                if range.len() < 128 {
                                    z_word.fill(Plane::ZERO);
                                    a.fill(Plane::ZERO);
                                    b.fill(Plane::ZERO);
                                }
                                self.program.run(
                                    range,
                                    &mut src_cursor,
                                    mask,
                                    full_mask,
                                    regs,
                                    &mut z_word,
                                    &mut a,
                                    &mut b,
                                );
                                store_word(&mut z_word, &mut z_cols[word][start..start + live], live);
                                store_word(&mut a, &mut a_cols[word][start..start + live], live);
                                store_word(&mut b, &mut b_cols[word][start..start + live], live);
                            }
                        } else {
                            let (full_z, full_a, full_b) = self.eval_changed_full_planes(
                                trace,
                                w,
                                first + start,
                                live,
                                real_used_words,
                                mask,
                                full_mask,
                                regs,
                                true,
                            );
                            for word in 0..real_used_words {
                                let mut z_word: [Plane; 128] =
                                    full_z[word * 128..(word + 1) * 128].try_into().unwrap();
                                let mut a_word: [Plane; 128] =
                                    full_a[word * 128..(word + 1) * 128].try_into().unwrap();
                                let mut b_word: [Plane; 128] =
                                    full_b[word * 128..(word + 1) * 128].try_into().unwrap();
                                store_word(&mut z_word, &mut z_cols[word][start..start + live], live);
                                store_word(&mut a_word, &mut a_cols[word][start..start + live], live);
                                store_word(&mut b_word, &mut b_cols[word][start..start + live], live);
                            }
                        }
                    }
                },
            );
        #[cfg(target_arch = "x86_64")]
        if use_stream && std::is_x86_feature_detected!("avx2") {
            unsafe { std::arch::x86_64::_mm_sfence() };
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn fill_rows(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        first: usize,
        count: usize,
        clear_end: usize,
        used_words: usize,
        zero_stripe_dead: bool,
        mut columns: [Vec<&mut [F128]>; 3],
        stripe: &mut [u8],
        regs: &mut [Plane],
    ) {
        let k = self.table.r1cs.k();
        #[cfg(test)]
        self.task_rows.lock().unwrap().push(count);
        if clear_end > count {
            for column in columns.iter_mut().flatten() {
                column[count..clear_end].fill(F128::ZERO);
                #[cfg(test)]
                self.stored_words
                    .fetch_add(clear_end - count, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if zero_stripe_dead {
            for group in 0..count.div_ceil(8) {
                stripe[group * k + used_words * 128..(group + 1) * k].fill(0);
            }
        }
        if count == 0 {
            return;
        }
        let clear_planes = used_words * 128;
        let gates = self.gates_len;
        let use_stream = used_words * count >= 65_536;
        for start in (0..count).step_by(ROWS) {
            let live = (count - start).min(ROWS);
            let full_mask = live == ROWS;
            let mask = Plane(std::array::from_fn(|t| match live.saturating_sub(64 * t).min(64) {
                0 => 0,
                rows => u64::MAX >> (64 - rows),
            }));
            let changed = self.stage_and_transpose_regs(trace, w, first + start, live, regs);
            let mut src_cursor = 0usize;
            let mut z_word = [Plane::ZERO; 128];
            let mut a = [Plane::ZERO; 128];
            let mut b = [Plane::ZERO; 128];
            if !changed {
                for word in 0..used_words {
                    let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
                    if range.len() < 128 {
                        z_word.fill(Plane::ZERO);
                        a.fill(Plane::ZERO);
                        b.fill(Plane::ZERO);
                    }
                    self.program.run(
                        range,
                        &mut src_cursor,
                        mask,
                        full_mask,
                        regs,
                        &mut z_word,
                        &mut a,
                        &mut b,
                    );
                    // Gates only read earlier gates: this word is final.
                    self.store_word_in_place(
                        word,
                        start,
                        live,
                        use_stream,
                        [&mut z_word, &mut a, &mut b],
                        &mut columns,
                        stripe,
                    );
                }
            } else {
                // Cold path for forged/invalid witness outputs: materialize full Z,
                // restore supplied outputs, and recompute exact A/B from R1CS rows.
                let mut full_z = vec![Plane::ZERO; clear_planes];
                for word in 0..used_words {
                    let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
                    if range.len() < 128 {
                        z_word.fill(Plane::ZERO);
                        a.fill(Plane::ZERO);
                        b.fill(Plane::ZERO);
                    }
                    self.program.run(
                        range,
                        &mut src_cursor,
                        mask,
                        full_mask,
                        regs,
                        &mut z_word,
                        &mut a,
                        &mut b,
                    );
                    full_z[word * 128..(word + 1) * 128].copy_from_slice(&z_word);
                }
                let out_words = self.output_bits() / 64;
                for lane in 0..self.pack {
                    for limb in 0..out_words {
                        let base_idx = self.output_index(lane, limb * 64);
                        full_z[base_idx..base_idx + 64].fill(Plane::ZERO);
                    }
                }
                for row in 0..live {
                    for lane in 0..self.pack {
                        let op = self.op_at(trace, (first + start + row) * self.pack + lane);
                        for limb in 0..out_words {
                            let val = if let Some(op) = op {
                                if op.is_inverse() {
                                    if limb == 0 { 1 } else { 0 }
                                } else {
                                    op.output(w, limb)
                                }
                            } else {
                                0
                            };
                            stage_word(&mut full_z, self.output_index(lane, limb * 64), row, val);
                        }
                    }
                }
                for lane in 0..self.pack {
                    for limb in 0..out_words {
                        transpose_word(&mut full_z, self.output_index(lane, limb * 64));
                    }
                }
                let mut full_a = vec![Plane::ZERO; clear_planes];
                let mut full_b = vec![Plane::ZERO; clear_planes];
                for i in 0..gates {
                    full_a[i] = eval_planes(&self.table.r1cs.a_0.rows[i], &full_z);
                    full_b[i] = eval_planes(&self.table.r1cs.b_0.rows[i], &full_z);
                }
                for word in 0..used_words {
                    let words = word * 128..(word + 1) * 128;
                    let planes = [&full_z[words.clone()], &full_a[words.clone()], &full_b[words]];
                    self.store_word(word, start, live, false, planes, &mut columns, stripe);
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if used_words * count >= 65_536 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: Ensure non-temporal streaming stores are globally visible before returning.
            unsafe { std::arch::x86_64::_mm_sfence() };
        }
    }

    /// Plane words XORed per 64-row block to evaluate the gate operands.
    #[cfg(test)]
    fn plane_reads(&self) -> usize {
        self.program.total_reads
    }

    fn restores_outputs(&self) -> bool {
        matches!(
            self.source,
            Source::Arithmetic { .. }
                | Source::Scalar
                | Source::Fp2Mul
                | Source::Fp2Nonresidue
                | Source::FpMulConst { .. }
                | Source::Fp2Frobenius { .. }
                | Source::Linear { .. }
        )
    }

    /// Supplied output bits per lane.
    fn output_bits(&self) -> usize {
        match self.source {
            Source::Fp2Mul | Source::Fp2Nonresidue | Source::Fp2Frobenius { .. } => 512,
            Source::Linear { outputs, .. } => 256 * outputs.len(),
            _ => 256,
        }
    }

    /// Plane of supplied output `bit` in `lane`; always an input gate.
    fn output_index(&self, lane: usize, bit: usize) -> usize {
        lane * self.base_k
            + match self.source {
                Source::Fp2Mul => Fp2MulTable::OUTPUT_WORD * 128 + (bit / 64) * 128 + bit % 64,
                Source::Fp2Nonresidue => {
                    Fp2NonresidueTable::OUTPUT_WORD * 128 + (bit / 64) * 128 + bit % 64
                }
                Source::FpMulConst { .. } => {
                    FpMulConstTable::OUTPUT_WORD * 128 + (bit / 64) * 128 + bit % 64
                }
                Source::Fp2Frobenius { .. } => {
                    Fp2FrobeniusTable::OUTPUT_WORD * 128 + (bit / 64) * 128 + bit % 64
                }
                Source::Linear { inputs, .. } => 4 * inputs * 128 + (bit / 64) * 128 + bit % 64,
                Source::Scalar => 2048 + (bit / 64) * 128 + bit % 64,
                _ => expanded(768 + bit),
            }
    }

    /// Writes 128-bit word `word` of the Z/A/B rows and of the lincheck
    /// stripe for the block at `start`, transposing `planes` in place when `stripe` is empty.
    #[allow(clippy::too_many_arguments)]
    fn store_word_in_place(
        &self,
        word: usize,
        start: usize,
        live: usize,
        use_stream: bool,
        planes: [&mut [Plane; 128]; 3],
        columns: &mut [Vec<&mut [F128]>; 3],
        stripe: &mut [u8],
    ) {
        if !stripe.is_empty() {
            let [z, a, b] = planes;
            self.store_word(word, start, live, use_stream, [z, a, b], columns, stripe);
            return;
        }
        for (planes, dest) in planes.into_iter().zip(columns.iter_mut()) {
            let (low_s, high_s) = planes.split_at_mut(64);
            let low: &mut [Plane; 64] = low_s.try_into().unwrap();
            let high: &mut [Plane; 64] = high_s.try_into().unwrap();
            transpose(low);
            transpose(high);
            #[cfg(test)]
            self.stored_words
                .fetch_add(live, std::sync::atomic::Ordering::Relaxed);
            let dst = &mut dest[word][start..start + live];
            #[cfg(target_arch = "x86_64")]
            if live == ROWS && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified, `dst.len() == ROWS`, `Plane` is 32-byte aligned,
                // and `F128` is `#[repr(C, align(16))]` with `(lo, hi)`.
                unsafe {
                    if use_stream {
                        store_f128_full_avx2::<true>(low, high, dst);
                    } else {
                        store_f128_full_avx2::<false>(low, high, dst);
                    }
                }
                continue;
            }
            for (row, value) in dst.iter_mut().enumerate() {
                *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
            }
        }
    }

    /// Writes 128-bit word `word` of the Z/A/B rows and of the lincheck
    /// stripe for the block at `start`, from the word's 128 planes each.
    #[allow(clippy::too_many_arguments)]
    fn store_word(
        &self,
        word: usize,
        start: usize,
        live: usize,
        use_stream: bool,
        planes: [&[Plane]; 3],
        columns: &mut [Vec<&mut [F128]>; 3],
        stripe: &mut [u8],
    ) {
        let k = self.table.r1cs.k();
        for (planes, dest) in planes.into_iter().zip(columns.iter_mut()) {
            let mut low: [Plane; 64] = planes[..64].try_into().unwrap();
            let mut high: [Plane; 64] = planes[64..].try_into().unwrap();
            transpose(&mut low);
            transpose(&mut high);
            #[cfg(test)]
            self.stored_words
                .fetch_add(live, std::sync::atomic::Ordering::Relaxed);
            let dst = &mut dest[word][start..start + live];
            #[cfg(target_arch = "x86_64")]
            if live == ROWS && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified, `dst.len() == ROWS`, `Plane` is 32-byte aligned,
                // and `F128` is `#[repr(C, align(16))]` with `(lo, hi)`.
                unsafe {
                    if use_stream {
                        store_f128_full_avx2::<true>(&low, &high, dst);
                    } else {
                        store_f128_full_avx2::<false>(&low, &high, dst);
                    }
                }
                continue;
            }
            for (row, value) in dst.iter_mut().enumerate() {
                *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
            }
        }
        if stripe.is_empty() {
            return;
        }
        // Stripe group g holds byte g % 8 of lane g / 8 of every Z plane: one
        // 8 by 8 byte transpose per eight planes, gathered into one 128-byte
        // run per group before it is written.
        let mut runs = [[0u8; 128]; ROWS / 8];
        for (chunk, planes) in planes[0].chunks_exact(8).enumerate() {
            let mut tiles: [Plane; 8] = planes.try_into().unwrap();
            transpose_bytes(&mut tiles);
            for (group, run) in runs.iter_mut().enumerate() {
                run[chunk * 8..chunk * 8 + 8].copy_from_slice(&tiles[group % 8][group / 8].to_le_bytes());
            }
        }
        for (group, run) in runs[..live.div_ceil(8)].iter().enumerate() {
            let offset = (start / 8 + group) * k + word * 128;
            stripe[offset..offset + 128].copy_from_slice(run);
        }
    }
}
/// Geometry derived from operation counts and real gate builders, before CSR/CSC allocation.
#[derive(Debug)]
pub struct TableGeometry {
    pub kind: OpKind,
    pub operations: usize,
    pub pack: usize,
    pub rows: usize,
    pub useful_bits: usize,
    pub width: usize,
    pub ports: usize,
}
#[derive(Debug)]
pub struct Geometry {
    pub tables: Vec<TableGeometry>,
    pub width_sum: usize,
    pub capacity: usize,
    pub padded_bits: usize,
    pub dense_words: usize,
    pub committed_words: usize,
    pub copy_cells: usize,
    pub copy_classes: usize,
    pub wired_cells: usize,
}
fn op_base_useful_and_ports(kind: OpKind) -> (usize, usize) {
    match kind {
        OpKind::Fp2Mul => (Fp2MulTable::geometry(), 24),
        OpKind::Fp2Nonresidue => (Fp2NonresidueTable::geometry(), 16),
        OpKind::FpMulConst(id) => (FpMulConstTable::geometry(id), 8),
        OpKind::Fp2Frobenius(id) => (Fp2FrobeniusTable::geometry(id), 16),
        kind if kind.linear().is_some() => {
            let (inputs, outputs) = kind.linear().unwrap();
            (LinearTable::geometry(inputs, outputs), 4 * (inputs + outputs.len()))
        }
        OpKind::Select16 => (Select16Table::geometry(), Select16Table::PORTS),
        OpKind::Field(modulus, k) => {
            (ArithmeticTable::geometry(k, modulus.limbs()) + 1024, 12)
        }
        OpKind::Word(k) => {
            let (b, inputs, outputs) = WordTable::builder(k);
            (b.gates.len(), inputs + outputs)
        }
        OpKind::Blake3 => (hash::USEFUL_BITS, 11),
        OpKind::Bridge => (385, 3),
        OpKind::WeightedMac => (ScalarTable::geometry(), 16),
        _ => unreachable!(),
    }
}

fn min_registered_capacity(counts: &[(OpKind, usize)], initial_capacity: usize) -> usize {
    let min_words = 1usize << (flock_core::union::MIN_DENSE_M - 7);
    let base_ks: Vec<(usize, usize)> = counts
        .iter()
        .map(|&(kind, count)| (count, op_base_useful_and_ports(kind).0.next_power_of_two()))
        .collect();
    if base_ks.is_empty() {
        return initial_capacity;
    }
    let mut capacity = initial_capacity;
    loop {
        let padded: usize = base_ks
            .iter()
            .map(|&(count, base_k)| {
                base_k
                    .checked_mul(count.div_ceil(capacity).next_power_of_two())
                    .unwrap()
            })
            .sum();
        let packed_words = padded
            .checked_next_power_of_two()
            .unwrap()
            .checked_mul(capacity)
            .unwrap()
            / 128;
        if packed_words >= min_words {
            return capacity;
        }
        capacity = capacity.checked_mul(2).unwrap();
    }
}

impl Geometry {
    pub fn for_trace(trace: &Trace) -> Self {
        let mut counts = HashMap::new();
        for op in &trace.ops {
            let kind = if op.kind == OpKind::InverseFq {
                OpKind::Field(FieldModulus::Base, Kind::Mul)
            } else {
                op.kind
            };
            *counts.entry(kind).or_insert(0usize) += 1;
            if kind == OpKind::Blake3 {
                *counts.entry(OpKind::Bridge).or_insert(0) += 11;
            }
        }
        let initial_capacity = counts
            .get(&OpKind::Field(FieldModulus::Base, Kind::Mul))
            .copied()
            .unwrap_or(16)
            .max(16)
            .max(counts.get(&OpKind::Fp2Mul).copied().unwrap_or(0))
            .max(counts.get(&OpKind::Blake3).copied().unwrap_or(0))
            .checked_next_power_of_two()
            .expect("capacity overflow");
        let count_list: Vec<(OpKind, usize)> = counts.iter().map(|(&k, &c)| (k, c)).collect();
        let capacity = min_registered_capacity(&count_list, initial_capacity);
        let mut tables = Vec::new();
        let mut padded = 0usize;
        let mut dense_words = 0usize;
        let mut slots = 0usize;
        for (kind, count) in counts {
            let pack = count.div_ceil(capacity).next_power_of_two();
            let (base_useful, ports) = op_base_useful_and_ports(kind);
            let base_k = base_useful.next_power_of_two();
            let useful = (pack - 1)
                .checked_mul(base_k)
                .unwrap()
                .checked_add(base_useful)
                .unwrap();
            let k = base_k.checked_mul(pack).unwrap();
            let rows = count.div_ceil(pack);
            tables.push(TableGeometry { kind, operations: count, pack, rows,
                useful_bits: useful, width: k, ports });
            padded = padded.checked_add(k).unwrap();
            dense_words = dense_words
                .checked_add(rows.checked_mul(useful.div_ceil(128)).unwrap())
                .unwrap();
            slots = slots.checked_add(pack.checked_mul(ports).unwrap()).unwrap();
        }
        let padded_bits = padded
            .checked_next_power_of_two()
            .unwrap()
            .checked_mul(capacity)
            .unwrap();
        let publics = trace.public.len() + trace.values.iter().filter(|v| v.is_some()).count() + 2;
        slots = slots.checked_add(publics.div_ceil(capacity)).unwrap();
        let copy_cells = slots
            .checked_next_power_of_two()
            .unwrap()
            .checked_mul(capacity)
            .unwrap();
        let committed_words = dense_words
            .next_power_of_two()
            .max(1 << 15)
            .min(padded_bits / 128);
        let mut used = vec![false; trace.values.len()];
        for &i in &trace.public { used[i] = true; }
        for (i, value) in trace.values.iter().enumerate() {
            if value.is_some() { used[i] = true; }
        }
        for op in &trace.ops {
            for &i in op.inputs.iter().chain(&op.outputs) { used[i] = true; }
        }
        let bridge_classes = tables.iter().filter(|t| t.kind == OpKind::Bridge)
            .map(|t| t.operations).sum::<usize>();
        let isolated_lanes = tables.iter().map(|t| (t.rows * t.pack - t.operations) * t.ports).sum::<usize>();
        let copy_classes = used.into_iter().filter(|&v| v).count() + 2 + bridge_classes + isolated_lanes;
        let wired_cells = tables.iter().map(|t| t.rows * t.pack * t.ports).sum::<usize>() + publics;
        Self {
            tables,
            width_sum: padded,
            capacity,
            padded_bits,
            dense_words,
            committed_words,
            copy_cells,
            copy_classes,
            wired_cells,
        }
    }
}

/// Shared PCS parameter selection for both preflight and compilation.
pub(crate) fn pcs_params(m: usize, num_lanes: Option<usize>) -> PcsParams {
    PcsParams {
        m,
        log_inv_rate: 1,
        log_batch_size: 6,
        // NOTE: `FastAffine` is certified at 128-bit security for `m = 24..=44` (including
        // `m = 37`) via upstream `scripts/affine_fold_params.py` Lemma 3.1; per
        // `docs/affine-fold-f128.tex`, Lemma 2 (subfield challenges) and combined
        // agreement-loss + OOD list-reduction accounting remain draft/open formalization items.
        profile: if m >= 24 {
            LigeritoProfile::FastAffine
        } else {
            LigeritoProfile::Fast
        },
        num_lanes,
        merkle_hash: Default::default(),
    }
}

pub struct ProductionTiming {
    pub prepare_ns: u128,
    pub pack_ns: u128,
    pub prove_ns: u128,
}

struct CheckData {
    trace: Trace,
}

pub struct CompiledTrace {
    public_wires: Vec<usize>,
    trace_values_len: usize,
    check_data: Option<Box<CheckData>>,
    flat_pop: FlatPopulate,
    templates: Vec<Template>,
    pub registry: Registry,
    pub circuit: Circuit,
    pub counts: Vec<usize>,
    pub params: PcsParams,
    fixed: Vec<u64>,
    #[cfg(feature = "gpu")]
    gpu_ctx: std::sync::OnceLock<Mutex<(flock_cuda_ffi::union_ffi::UnionGpuContext, gpu::GpuPackHostScratch)>>,
}
enum TileTask {
    Gate {
        t_idx: usize,
        first: usize,
        count: usize,
    },
    Hash {
        t_idx: usize,
        first: usize,
        count: usize,
    },
}

struct CompiledTraceAbStream<'a> {
    templates: &'a [Template],
    w: &'a WitnessFiller,
    dense_slots: &'a [flock_core::union::BooleanDenseSlot],
    nu: usize,
}

impl AbTileStream for CompiledTraceAbStream<'_> {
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
        let mut tasks: Vec<TileTask> = Vec::new();
        let mut max_regs = 0usize;
        for (idx, (t, slot)) in self.templates.iter().zip(self.dense_slots).enumerate() {
            if slot.n_t == 0 {
                continue;
            }
            let live_rows = slot.n_t;
            if matches!(t.source, Source::Hash) {
                // Every task's `first` MUST be a multiple of 64 so `word_start % 64 == 0`.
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
                let mut first = 0usize;
                while first < live_rows {
                    let task_live = (live_rows - first).min(chunk);
                    tasks.push(TileTask::Hash {
                        t_idx: idx,
                        first,
                        count: task_live,
                    });
                    first += task_live;
                }
                continue;
            }
            max_regs = max_regs.max(t.program.num_regs);
            // Every task's `first` MUST be a multiple of 64 (hence `word_start % 64 == 0`),
            // and when `live_rows >= threads * ROWS`, chunks are multiples of `ROWS = 256`.
            let chunk = if threads == 1 {
                live_rows
            } else if live_rows >= threads * ROWS {
                (live_rows / (threads * 4) / ROWS * ROWS).max(ROWS)
            } else {
                live_rows.div_ceil(threads).next_multiple_of(64).min(ROWS)
            };
            let mut first = 0usize;
            while first < live_rows {
                let task_live = (live_rows - first).min(chunk);
                tasks.push(TileTask::Gate {
                    t_idx: idx,
                    first,
                    count: task_live,
                });
                first += task_live;
            }
        }

        const MAX_BATCH_BLOCKS: usize = 4;
        let has_avx2 = cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx2");
        let max_batch_regs = max_regs * MAX_BATCH_BLOCKS;
        if tasks.is_empty() {
            return init_state();
        }
        tasks
            .into_par_iter()
            .fold(
                || {
                    (
                        init_state(),
                        vec![Plane::ZERO; max_batch_regs],
                        vec![F128::ZERO; MAX_BATCH_BLOCKS * ROWS],
                        vec![F128::ZERO; MAX_BATCH_BLOCKS * ROWS],
                    )
                },
                |(mut state, mut regs_batch, mut a_tile, mut b_tile), task| match task {
                    TileTask::Hash {
                        t_idx,
                        first,
                        count,
                    } => {
                        let t = &self.templates[t_idx];
                        let slot = &self.dense_slots[t_idx];
                        let s_hash = hash::stream_ab_tiles_indexed(
                            count,
                            self.nu,
                            slot.padded_word_start + first,
                            |local_idx| {
                                let op = t
                                    .op_at(None, first + local_idx)
                                    .expect("hash op in bounds");
                                let n_in = op.inputs_len();
                                if n_in <= 32 {
                                    let mut stack_in = [0u64; 32];
                                    for (j, slot) in stack_in[..n_in].iter_mut().enumerate() {
                                        *slot = op.input(self.w, j);
                                    }
                                    transcript::compression(&stack_in[..n_in])
                                } else {
                                    let inputs =
                                        (0..n_in).map(|j| op.input(self.w, j)).collect::<Vec<_>>();
                                    transcript::compression(&inputs)
                                }
                            },
                            &init_state,
                            &on_tile,
                            &merge,
                        );
                        state = merge(state, s_hash);
                        (state, regs_batch, a_tile, b_tile)
                    }
                    TileTask::Gate {
                        t_idx,
                        first,
                        count,
                    } => {
                        let t = &self.templates[t_idx];
                        let slot = &self.dense_slots[t_idx];
                        let real_used_words = slot.used_cols;
                        let gates = t.gates_len;
                        let num_regs = t.program.num_regs;
                        let batch_blocks = (8192 / num_regs.max(1)).clamp(1, MAX_BATCH_BLOCKS);
                        let batch_stride = batch_blocks * ROWS;
                        for batch_start in (0..count).step_by(batch_stride) {
                            let batch_live = (count - batch_start).min(batch_stride);
                            let n_blocks = batch_live.div_ceil(ROWS);
                            let batch_tile_words = batch_live.next_multiple_of(64);
                            let batch_row_global = first + batch_start;
                            debug_assert!(batch_row_global.is_multiple_of(64));

                            let mut lives = [0usize; MAX_BATCH_BLOCKS];
                            let mut masks = [Plane::ZERO; MAX_BATCH_BLOCKS];
                            let mut changed_any = false;
                            for blk in 0..n_blocks {
                                let live = (batch_live - blk * ROWS).min(ROWS);
                                lives[blk] = live;
                                masks[blk] = Plane(std::array::from_fn(|k| {
                                    match live.saturating_sub(64 * k).min(64) {
                                        0 => 0,
                                        rows => u64::MAX >> (64 - rows),
                                    }
                                }));
                                let regs = &mut regs_batch[blk * num_regs..(blk + 1) * num_regs];
                                changed_any |= t.stage_and_transpose_regs(
                                    None,
                                    self.w,
                                    batch_row_global + blk * ROWS,
                                    live,
                                    regs,
                                );
                            }

                            if !changed_any {
                                let mut src_cursors = [0usize; MAX_BATCH_BLOCKS];
                                let mut z_word = [Plane::ZERO; 128];
                                let mut a = [Plane::ZERO; 128];
                                let mut b = [Plane::ZERO; 128];
                                for word in 0..real_used_words {
                                    let range =
                                        (word * 128).min(gates)..((word + 1) * 128).min(gates);
                                    let partial_word = range.len() < 128;
                                    for blk in 0..n_blocks {
                                        if partial_word {
                                            a.fill(Plane::ZERO);
                                            b.fill(Plane::ZERO);
                                        }
                                        let live = lives[blk];
                                        let regs =
                                            &mut regs_batch[blk * num_regs..(blk + 1) * num_regs];
                                        t.program.run(
                                            range.clone(),
                                            &mut src_cursors[blk],
                                            masks[blk],
                                            live == ROWS,
                                            regs,
                                            &mut z_word,
                                            &mut a,
                                            &mut b,
                                        );
                                        let dst_off = blk * ROWS;
                                        for (planes, tile) in
                                            [(&mut a, &mut a_tile), (&mut b, &mut b_tile)]
                                        {
                                            let (low_s, high_s) = planes.split_at_mut(64);
                                            let low: &mut [Plane; 64] = low_s.try_into().unwrap();
                                            let high: &mut [Plane; 64] = high_s.try_into().unwrap();
                                            transpose(low);
                                            transpose(high);
                                            #[cfg(target_arch = "x86_64")]
                                            if live == ROWS && has_avx2 {
                                                // SAFETY: `has_avx2` verified, `tile[dst_off..dst_off + ROWS]` in bounds.
                                                unsafe {
                                                    store_f128_full_avx2::<false>(
                                                        low,
                                                        high,
                                                        &mut tile[dst_off..dst_off + ROWS],
                                                    );
                                                }
                                                continue;
                                            }
                                            for (row, dst) in tile[dst_off..dst_off + live]
                                                .iter_mut()
                                                .enumerate()
                                            {
                                                *dst = F128::new(
                                                    low[row % 64][row / 64],
                                                    high[row % 64][row / 64],
                                                );
                                            }
                                        }
                                    }
                                    if batch_live < batch_tile_words {
                                        a_tile[batch_live..batch_tile_words].fill(F128::ZERO);
                                        b_tile[batch_live..batch_tile_words].fill(F128::ZERO);
                                    }
                                    let (a_bytes, b_bytes) = unsafe {
                                        (
                                            std::slice::from_raw_parts(
                                                a_tile.as_ptr().cast::<u8>(),
                                                batch_tile_words * 16,
                                            ),
                                            std::slice::from_raw_parts(
                                                b_tile.as_ptr().cast::<u8>(),
                                                batch_tile_words * 16,
                                            ),
                                        )
                                    };
                                    on_tile(
                                        &mut state,
                                        slot.padded_word_start
                                            + (word << self.nu)
                                            + batch_row_global,
                                        batch_live,
                                        batch_tile_words,
                                        a_bytes,
                                        b_bytes,
                                    );
                                }
                            } else {
                                let mut a_blk = [F128::ZERO; ROWS];
                                let mut b_blk = [F128::ZERO; ROWS];
                                for blk in 0..n_blocks {
                                    let live = lives[blk];
                                    let tile_words = live.next_multiple_of(64);
                                    let row_global = batch_row_global + blk * ROWS;
                                    let regs =
                                        &mut regs_batch[blk * num_regs..(blk + 1) * num_regs];
                                    let (_, full_a, full_b) = t.eval_changed_full_planes(
                                        None,
                                        self.w,
                                        row_global,
                                        live,
                                        real_used_words,
                                        masks[blk],
                                        live == ROWS,
                                        regs,
                                        true,
                                    );
                                    for word in 0..real_used_words {
                                        for (src_planes, tile) in
                                            [(&full_a, &mut a_blk), (&full_b, &mut b_blk)]
                                        {
                                            let mut low: [Plane; 64] = src_planes
                                                [word * 128..word * 128 + 64]
                                                .try_into()
                                                .unwrap();
                                            let mut high: [Plane; 64] = src_planes
                                                [word * 128 + 64..(word + 1) * 128]
                                                .try_into()
                                                .unwrap();
                                            transpose(&mut low);
                                            transpose(&mut high);
                                            for (row, dst) in tile[..live].iter_mut().enumerate() {
                                                *dst = F128::new(
                                                    low[row % 64][row / 64],
                                                    high[row % 64][row / 64],
                                                );
                                            }
                                            if live < tile_words {
                                                tile[live..tile_words].fill(F128::ZERO);
                                            }
                                        }
                                        let (a_bytes, b_bytes) = unsafe {
                                            (
                                                std::slice::from_raw_parts(
                                                    a_blk.as_ptr().cast::<u8>(),
                                                    tile_words * 16,
                                                ),
                                                std::slice::from_raw_parts(
                                                    b_blk.as_ptr().cast::<u8>(),
                                                    tile_words * 16,
                                                ),
                                            )
                                        };
                                        on_tile(
                                            &mut state,
                                            slot.padded_word_start + (word << self.nu) + row_global,
                                            live,
                                            tile_words,
                                            a_bytes,
                                            b_bytes,
                                        );
                                    }
                                }
                            }
                        }
                        (state, regs_batch, a_tile, b_tile)
                    }
                },
            )
            .map(|(s, _, _, _)| s)
            .reduce(&init_state, &merge)
    }
}

impl CompiledTrace {
    #[cfg(test)]
    fn trace(&self) -> &Trace {
        &self
            .check_data
            .as_ref()
            .expect("CompiledTrace check_data unavailable (constructed via new_with_geometry)")
            .trace
    }
    pub fn new(trace: Trace) -> Self {
        let geometry = Geometry::for_trace(&trace);
        Self::new_inner(trace, &geometry, true)
    }
    pub(crate) fn new_with_geometry(trace: Trace, geometry: &Geometry) -> Self {
        Self::new_inner(trace, geometry, false)
    }
    fn new_inner(mut trace: Trace, geometry: &Geometry, keep_check_data: bool) -> Self {
        let mut bridges = HashMap::new();
        let original_ops = trace.ops.len();
        for i in 0..original_ops {
            if trace.ops[i].kind != OpKind::Blake3 {
                continue;
            }
            let words = trace.ops[i]
                .inputs
                .iter()
                .chain(&trace.ops[i].outputs)
                .copied()
                .collect::<Vec<_>>();
            for (port, pair) in words.chunks_exact(2).enumerate() {
                let index = trace.ops.len();
                bridges.insert(index, (i, port));
                trace.ops.push(crate::trace::Operation {
                    kind: OpKind::Bridge,
                    inputs: pair.to_vec(),
                    outputs: vec![],
                });
            }
        }
        let one = trace.values.len();
        trace.values.push(Some(1));
        let zero = trace.values.len();
        trace.values.push(Some(0));
        let mut groups: Vec<(OpKind, Vec<usize>)> = Vec::new();
        let mut positions = HashMap::new();
        for (i, op) in trace.ops.iter().enumerate() {
            let kind = if op.kind == OpKind::InverseFq {
                OpKind::Field(FieldModulus::Base, Kind::Mul)
            } else {
                op.kind
            };
            let index = *positions.entry(kind).or_insert_with(|| {
                groups.push((kind, Vec::new()));
                groups.len() - 1
            });
            groups[index].1.push(i);
        }
        let capacity = groups
            .iter()
            .find(|(k, _)| *k == OpKind::Field(FieldModulus::Base, Kind::Mul))
            .map(|(_, v)| v.len())
            .unwrap_or(16)
            .max(16)
            .next_power_of_two();
        let capacity = capacity.max(
            groups
                .iter()
                .find(|(k, _)| *k == OpKind::Blake3)
                .map_or(0, |(_, v)| v.len().next_power_of_two()),
        );
        let initial_capacity = capacity.max(groups.iter().find(|(k,_)| *k == OpKind::Fp2Mul)
            .map_or(0, |(_,v)| v.len().next_power_of_two()));
        let group_counts: Vec<(OpKind, usize)> = groups.iter().map(|(k, v)| (*k, v.len())).collect();
        let capacity = min_registered_capacity(&group_counts, initial_capacity);
        let nu = capacity.ilog2() as usize;
        let mut templates = groups
            .into_par_iter()
            .map(|(k, v)| Template::new(k, v, capacity))
            .collect::<Vec<_>>();
        templates.sort_by_key(|t| std::cmp::Reverse(t.table.r1cs.k_log));
        let registry = Registry::new(
            templates
                .iter()
                .map(|t| TableType::from_block_r1cs(&t.table.r1cs).with_io_schema(t.io()))
                .collect(),
            nu,
        );
        let counts = templates
            .iter()
            .map(|t| t.operations.len().div_ceil(t.pack))
            .collect::<Vec<_>>();
        let mut publics = trace
            .public
            .iter()
            .map(|&wire| (wire, None))
            .collect::<Vec<_>>();
        publics.extend(
            trace
                .values
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| v.map(|v| (i, Some(F128::new(v, 0))))),
        );
        let cells = CellSpace::new(&registry, publics.len());
        let mut wires = vec![Vec::new(); trace.values.len()];
        let mut slot = 0;
        let mut locations = HashMap::new();
        for (ty, t) in templates.iter().enumerate() {
            for (j, &i) in t.operations.iter().enumerate() {
                locations.insert(i, (slot + (j % t.pack) * t.ports.len(), j / t.pack));
                let op = &trace.ops[i];
                if op.kind == OpKind::Blake3 {
                    continue;
                }
                let ids = if op.kind == OpKind::InverseFq {
                    op.inputs
                        .iter()
                        .chain(&op.outputs)
                        .copied()
                        .chain([one, zero, zero, zero])
                        .collect::<Vec<_>>()
                } else {
                    op.inputs
                        .iter()
                        .chain(&op.outputs)
                        .copied()
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    ids.len(),
                    t.ports.len() - usize::from(op.kind == OpKind::Bridge)
                );
                for (p, id) in ids.into_iter().enumerate() {
                    wires[id].push(Cell {
                        slot: slot + (j % t.pack) * t.ports.len() + p,
                        row: j / t.pack,
                    });
                }
            }
            // Unused lanes in the last live row still have constrained, isolated IO cells.
            for j in t.operations.len()..counts[ty] * t.pack {
                for p in 0..t.ports.len() {
                    wires.push(vec![Cell {
                        slot: slot + (j % t.pack) * t.ports.len() + p,
                        row: j / t.pack,
                    }]);
                }
            }
            slot += t.pack * t.ports.len();
        }
        for (bridge, (compression, port)) in bridges {
            let (bridge_slot, bridge_row) = locations[&bridge];
            let (hash_slot, hash_row) = locations[&compression];
            wires.push(vec![
                Cell {
                    slot: bridge_slot + 2,
                    row: bridge_row,
                },
                Cell {
                    slot: hash_slot + port,
                    row: hash_row,
                },
            ]);
        }
        assert_eq!(slot, cells.num_gate_slots());
        for (i, &(wire, _)) in publics.iter().enumerate() {
            wires[wire].push(Cell {
                slot: slot + (i >> nu),
                row: i % capacity,
            });
        }
        let fixed = publics[trace.public.len()..]
            .iter()
            .map(|(_, v)| v.unwrap().lo)
            .collect();
        let circuit = Circuit::new_with_fixed_public(
            &registry,
            counts.clone(),
            publics.into_iter().map(|(_, v)| v).collect(),
            wires.into_iter().filter(|v| !v.is_empty()).collect(),
        )
        .unwrap()
        .with_unwired_pruned()
        .with_public_columns_opened()
        .with_live_slots_packed();
        let union = UnionInstance::new(&registry, counts.clone());
        assert_eq!(union.dense_words(), geometry.dense_words);
        assert_eq!(union.committed_words(), geometry.committed_words);
        assert_eq!(1usize << circuit.cells().mu(), geometry.copy_cells);
        assert_eq!(circuit.wires().len(), geometry.copy_classes);
        assert_eq!(circuit.wires().iter().map(Vec::len).sum::<usize>(), geometry.wired_cells);
        let params = pcs_params(union.dense_m(), union.commit_lanes(6));
        for t in &templates {
            t.table.r1cs.csc_lincheck_circuit();
        }
        let flat_pop = FlatPopulate::new(&trace);
        for t in &mut templates {
            t.compact_for_prove(&trace.ops);
            if !keep_check_data {
                t.drop_compile_bloat();
            }
        }
        let public_wires = trace.public.clone();
        let trace_values_len = trace.values.len();
        let check_data = if keep_check_data {
            Some(Box::new(CheckData { trace }))
        } else {
            drop(trace);
            None
        };
        purge_mimalloc();
        Self {
            public_wires,
            trace_values_len,
            check_data,
            flat_pop,
            templates,
            registry,
            circuit,
            counts,
            params,
            fixed,
            #[cfg(feature = "gpu")]
            gpu_ctx: std::sync::OnceLock::new(),
        }
    }
    fn expanded_witness(&self, w: &WitnessFiller) -> WitnessFiller {
        let mut w = w.clone();
        w.extend([1, 0]);
        w
    }
    pub fn populate_witness(&self, populate: impl FnOnce(&mut WitnessFiller)) -> WitnessFiller {
        let mut w = self.flat_pop.new_witness_filler();
        populate(&mut w);
        self.flat_pop.populate_wire_witness(&mut w);
        w.truncate(w.len() - 2);
        w
    }
    pub fn check(&self, w: &WitnessFiller) -> bool {
        let trace = &self
            .check_data
            .as_ref()
            .expect("CompiledTrace::check requires CompiledTrace::new")
            .trace;
        // The caller's witness excludes the appended fixed one/zero words.
        if w.len() + 2 != trace.values.len() {
            return false;
        }
        let w = self.expanded_witness(w);
        if trace
            .values
            .iter()
            .zip(&w)
            .any(|(c, &v)| c.is_some_and(|c| c != v))
        {
            return false;
        }
        self.templates.iter().all(|t| {
            (0..t.operations.len().div_ceil(t.pack))
                .all(|row| t.table.satisfies(&t.row(trace, &w, row)))
        })
    }
    fn public(&self, variable: &[u64]) -> Vec<F128> {
        variable
            .iter()
            .chain(&self.fixed)
            .map(|&v| F128::new(v, 0))
            .collect()
    }
    pub fn prove(&self, w: &WitnessFiller) -> Vec<u8> {
        self.prove_with_timings(w).0
    }
    pub fn prove_with_timings(&self, w: &WitnessFiller) -> (Vec<u8>, ProductionTiming) {
        assert!(
            std::env::var_os("FLOCK_NO_GRIND").is_none(),
            "strict production grinding required"
        );
        self.params
            .ligerito_prover_config()
            .expect("strict registered Fast geometry");
        let prepare = Instant::now();
        let _ = self.trace_values_len;
        let variable = self.public_wires.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let public = self.public(&variable);
        let w = self.expanded_witness(w);
        let union = UnionInstance::new(&self.registry, self.counts.clone());
        let nu = self.registry.nu();
        let m_bool = union.m_bool();
        let use_streaming = nu >= 8
            && union.num_boolean() > 0
            && !union.has_element()
            && m_bool >= 13
            && m_bool - nu >= flock_core::pcs::LOG_PACKING
            && self.circuit.dense_gate_bases(&union).is_some();
        #[cfg(feature = "gpu")]
        if use_streaming
            && self.params.m >= 24
            && self.params.profile == LigeritoProfile::FastAffine
            && flock_core::pcs::jagged::rectangular_prefix_columns(
                &union.jagged_heights(),
                union.n_log(),
            )
            .is_none()
        {
            return self.prove_with_timings_gpu(&union, &public, &w, prepare);
        }
        if use_streaming {
            let _slab_scope = flock_core::scratch::enter_slab_scope();
            let prepare = prepare.elapsed();
            let start = Instant::now();
            let pack_start = Instant::now();
            let dense_words = union.dense_words();
            let q_len = match self.params.num_lanes {
                Some(num_lanes) => {
                    let c0 = self.params.log_dim();
                    dense_words.max(num_lanes * (1usize << c0))
                }
                None => union.committed_words(),
            };
            let mut q = flock_core::scratch::take_f128_persistent(q_len);
            q[dense_words..]
                .par_chunks_mut(1 << 16)
                .for_each(|c| c.fill(F128::ZERO));
            {
                let q_slots = union.boolean_dense_slot_slices(&mut q);
                self.templates
                    .par_iter()
                    .zip(q_slots)
                    .zip(&self.counts)
                    .for_each(|((t, q_slot), &n_t)| {
                        t.fill_z_dense_into(None, &w, n_t, q_slot);
                    });
            }
            let pack = pack_start.elapsed();
            let bool_circuits = self
                .templates
                .iter()
                .map(|t| t.table.r1cs.csc_lincheck_circuit() as &dyn flock_core::lincheck::LincheckCircuit)
                .collect::<Vec<_>>();
            let dense_slots = union.boolean_dense_slots();
            let ab_stream = CompiledTraceAbStream {
                templates: &self.templates,
                w: &w,
                dense_slots: &dense_slots,
                nu,
            };
            let (proof, commitment, _) = prove_fast_ligerito_union_circuit_streaming(
                &union,
                &self.circuit,
                &public,
                &self.params,
                q,
                &bool_circuits,
                &ab_stream,
                &mut FsChallenger::new(DOMAIN),
            );
            let bytes = bincode::serialize(&(proof, commitment)).unwrap();
            let total = start.elapsed();
            return (
                bytes,
                ProductionTiming {
                    prepare_ns: prepare.as_nanos(),
                    pack_ns: pack.as_nanos(),
                    prove_ns: total.saturating_sub(pack).as_nanos(),
                },
            );
        }
        let witness_span: Mutex<(Option<Instant>, Option<Instant>)> = Mutex::new((None, None));
        let inputs = self
            .templates
            .iter()
            .map(|t| {
                let w = &w;
                let witness_span = &witness_span;
                UnionSlotProverInput::in_place(
                    move |dst| {
                        let start = Instant::now();
                        t.fill_without_stripe(None, w, nu, dst);
                        let end = Instant::now();
                        let mut span = witness_span.lock().unwrap();
                        span.0 = Some(span.0.map_or(start, |v| v.min(start)));
                        span.1 = Some(span.1.map_or(end, |v| v.max(end)));
                        Vec::new()
                    },
                    t.table.r1cs.csc_lincheck_circuit(),
                )
            })
            .collect();
        let prepare = prepare.elapsed();
        let start = Instant::now();
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
            &union,
            &self.circuit,
            &public,
            &self.params,
            inputs,
            vec![],
            &mut FsChallenger::new(DOMAIN),
        );
        let bytes = bincode::serialize(&(proof, commitment)).unwrap();
        let total = start.elapsed();
        let span = witness_span.into_inner().unwrap();
        let pack = match (span.0, span.1) {
            (Some(s), Some(e)) => e.saturating_duration_since(s),
            _ => std::time::Duration::ZERO,
        };
        (
            bytes,
            ProductionTiming {
                prepare_ns: prepare.as_nanos(),
                pack_ns: pack.as_nanos(),
                prove_ns: total.saturating_sub(pack).as_nanos(),
            },
        )
    }
    pub fn verify(&self, bytes: &[u8], public: &[u64]) -> bool {
        use bincode::Options;
        if public.len() != self.public_wires.len() {
            return false;
        }
        let options = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_little_endian()
            .with_limit(bytes.len() as u64)
            .reject_trailing_bytes();
        let Ok((proof, commitment)) =
            options.deserialize::<(R1csProofCircuitMerged, Commitment)>(bytes)
        else {
            return false;
        };
        let union = UnionInstance::new(&self.registry, self.counts.clone());
        let circuits = self
            .templates
            .iter()
            .map(|t| {
                t.table.r1cs.csc_lincheck_circuit() as &dyn flock_core::lincheck::LincheckCircuit
            })
            .collect::<Vec<_>>();
        verify_ligerito_union_circuit(
            &union,
            &self.circuit,
            &self.public(public),
            &circuits,
            &commitment,
            &proof,
            &self.params,
            &mut FsChallenger::new(DOMAIN),
        )
        .is_ok()
    }
}

#[cfg(feature = "gpu")]
impl CompiledTrace {
    fn prove_with_timings_gpu(
        &self,
        union: &UnionInstance<'_>,
        public: &[F128],
        w: &WitnessFiller,
        prepare: Instant,
    ) -> (Vec<u8>, ProductionTiming) {
        let prepare = prepare.elapsed();
        let start = Instant::now();

        let ctx_mutex = self.gpu_ctx.get_or_init(|| {
            let ctx = gpu::build_union_gpu_context(self, union)
                .expect("failed to initialize CUDA union prover context");
            Mutex::new((ctx, gpu::GpuPackHostScratch::default()))
        });
        let mut guard = ctx_mutex.lock().unwrap();
        let (ctx, scratch) = &mut *guard;

        let dense_words = union.dense_words();
        let public_ffi: Vec<flock_cuda_ffi::union_ffi::FlockF128> = public
            .iter()
            .map(|v| flock_cuda_ffi::union_ffi::FlockF128 { lo: v.lo, hi: v.hi })
            .collect();

        let (out, pack_ns) = if dense_words == 0 {
            let dummy = flock_cuda_ffi::union_ffi::FlockF128::default();
            let q_in = flock_cuda_ffi::union_ffi::FlockQInput {
                q_host: &dummy as *const _,
                q_len: 0,
                q_chunk_cb: None,
                q_cb_user_data: core::ptr::null_mut(),
            };
            let out = unsafe { ctx.prove(&q_in, &public_ffi) }
                .expect("CUDA union prover execution failed");
            (out, 0u128)
        } else {
            let pack_t0 = Instant::now();
            let dense_slots = union.boolean_dense_slots();
            let num_tables = self.templates.len();
            scratch.ensure_len(num_tables);
            let mut table_inputs = Vec::with_capacity(num_tables);

            let trace_ref = self.check_data.as_ref().map(|d| &d.trace);
            for (t_idx, (tmpl, slot)) in self.templates.iter().zip(dense_slots.iter()).enumerate() {
                let n_t = self.counts[t_idx];
                let word_len = slot.used_cols * n_t;
                if word_len == 0 {
                    table_inputs.push(flock_cuda_ffi::union_ffi::FlockGpuPackTableInput {
                        mode: flock_cuda_ffi::union_ffi::FlockGpuPackMode::Skip as u32,
                        _pad0: 0,
                        dense_word_start: slot.dense_word_start as u64,
                        len: 0,
                        data: core::ptr::null(),
                        a_data: core::ptr::null(),
                        b_data: core::ptr::null(),
                    });
                    continue;
                }
                let can_gpu = !matches!(tmpl.source, Source::Hash)
                    && matches!(tmpl.program.tape, ProgramTape::Compact { .. })
                    && n_t >= 4096
                    && word_len >= 65_536
                    && tmpl.gates_len > 0
                    && tmpl.program.num_regs > 0
                    && tmpl.program.num_input_regs > 0;
                if can_gpu {
                    let input_u32s = tmpl.program.num_input_regs.div_ceil(32);
                    let total_u32s = n_t * input_u32s;
                    let buf = &mut scratch.table_u32s[t_idx];
                    if buf.len() != total_u32s {
                        buf.resize(total_u32s, 0);
                    }
                    let changed = tmpl.stage_gpu_input_bits(trace_ref, w, n_t, buf);
                    if !changed {
                        table_inputs.push(flock_cuda_ffi::union_ffi::FlockGpuPackTableInput {
                            mode: flock_cuda_ffi::union_ffi::FlockGpuPackMode::Gpu as u32,
                            _pad0: 0,
                            dense_word_start: slot.dense_word_start as u64,
                            len: total_u32s as u64,
                            data: buf.as_ptr().cast(),
                            a_data: core::ptr::null(),
                            b_data: core::ptr::null(),
                        });
                        continue;
                    }
                }
                let words = &mut scratch.host_words[t_idx];
                if words.len() != word_len {
                    words.resize(word_len, F128::ZERO);
                }
                let a_words = &mut scratch.host_a_words[t_idx];
                if a_words.len() != word_len {
                    a_words.resize(word_len, F128::ZERO);
                }
                let b_words = &mut scratch.host_b_words[t_idx];
                if b_words.len() != word_len {
                    b_words.resize(word_len, F128::ZERO);
                }
                tmpl.fill_zab_dense_into(trace_ref, w, n_t, words, a_words, b_words);
                table_inputs.push(flock_cuda_ffi::union_ffi::FlockGpuPackTableInput {
                    mode: flock_cuda_ffi::union_ffi::FlockGpuPackMode::HostWords as u32,
                    _pad0: 0,
                    dense_word_start: slot.dense_word_start as u64,
                    len: word_len as u64,
                    data: words.as_ptr().cast(),
                    a_data: a_words.as_ptr().cast(),
                    b_data: b_words.as_ptr().cast(),
                });
            }
            let pack_ns = pack_t0.elapsed().as_nanos();
            let out = unsafe { ctx.prove_gpu_pack(&table_inputs, dense_words as u64, &public_ffi) }
                .expect("CUDA union GPU-pack prover execution failed");
            (out, pack_ns)
        };

        let bytes = out.as_bytes().to_vec();
        drop(out);
        {
            use bincode::Options;
            let options = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_little_endian()
                .with_limit(bytes.len() as u64)
                .reject_trailing_bytes();
            let _: (R1csProofCircuitMerged, Commitment) = options
                .deserialize(&bytes)
                .expect("GPU union prover emitted non-canonical proof encoding");
        }

        let total = start.elapsed().as_nanos();
        (
            bytes,
            ProductionTiming {
                prepare_ns: prepare.as_nanos(),
                pack_ns,
                prove_ns: total.saturating_sub(pack_ns),
            },
        )
    }
}

#[cfg(feature = "gpu")]
impl Template {
    /// Stage per-row bit-packed input registers (`n_t * num_input_regs.div_ceil(32)` `u32`s)
    /// in parallel for direct GPU `GateProgram` execution. Returns `true` if any row's witness
    /// output disagreed with the table's computed advice (caller falls back to CPU path).
    pub(super) fn stage_gpu_input_bits(
        &self,
        trace: Option<&Trace>,
        w: &WitnessFiller,
        n_t: usize,
        out_bits: &mut [u32],
    ) -> bool {
        use core::sync::atomic::{AtomicBool, Ordering};
        let input_u32s = self.program.num_input_regs.div_ceil(32);
        assert_eq!(out_bits.len(), n_t * input_u32s);
        if n_t == 0 || input_u32s == 0 {
            return false;
        }
        let one_reg = self.program.input_reg(self.table.one);

        #[inline(always)]
        fn set_word_bits(row_bits: &mut [u32], bit_off: usize, word: u64) {
            let w_idx = bit_off >> 5;
            let shift = bit_off & 31;
            if shift == 0 {
                row_bits[w_idx] |= word as u32;
                row_bits[w_idx + 1] |= (word >> 32) as u32;
            } else {
                row_bits[w_idx] |= (word as u32) << shift;
                let mid = word >> (32 - shift);
                row_bits[w_idx + 1] |= mid as u32;
                row_bits[w_idx + 2] |= (mid >> 32) as u32;
            }
        }
        #[inline(always)]
        fn set_bit(row_bits: &mut [u32], bit_off: usize, bit: u64) {
            row_bits[bit_off >> 5] |= ((bit & 1) as u32) << (bit_off & 31);
        }

        let changed = AtomicBool::new(false);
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
                let mut local_changed = false;

                for local_row in 0..rows_in_chunk {
                    let global_row = row_base + local_row;
                    let row_bits =
                        &mut chunk[local_row * input_u32s..(local_row + 1) * input_u32s];
                    set_bit(row_bits, one_reg, 1);
                    for lane in 0..self.pack {
                        let offset = lane * self.base_k;
                        let op = self.op_at(trace, global_row * self.pack + lane);
                        match self.source {
                            Source::Fp2Mul => {
                                let (inputs, out): ([u64; 16], [u64; 8]) = if let Some(op) = op {
                                    (
                                        std::array::from_fn(|j| op.input(w, j)),
                                        std::array::from_fn(|j| op.output(w, j)),
                                    )
                                } else {
                                    ([0; 16], [0; 8])
                                };
                                let (q, r) = Fp2MulTable::advice(&inputs);
                                local_changed |= out != r;
                                for (j, &word) in inputs.iter().chain(&r).enumerate() {
                                    let reg = self.program.input_word_reg(offset + j * 128);
                                    set_word_bits(row_bits, reg, word);
                                }
                                for (j, &word) in q.iter().enumerate() {
                                    let reg = self.program.input_word_reg(
                                        offset + Fp2MulTable::QUOTIENT_BIT + j * 64,
                                    );
                                    set_word_bits(row_bits, reg, word);
                                }
                            }
                            Source::Fp2Nonresidue => {
                                let (inputs, out): ([u64; 8], [u64; 8]) = if let Some(op) = op {
                                    (
                                        std::array::from_fn(|j| op.input(w, j)),
                                        std::array::from_fn(|j| op.output(w, j)),
                                    )
                                } else {
                                    ([0; 8], [0; 8])
                                };
                                let (q, r) = Fp2NonresidueTable::advice(&inputs);
                                local_changed |= out != r;
                                for (j, &word) in inputs.iter().chain(&r).enumerate() {
                                    let reg = self.program.input_word_reg(offset + j * 128);
                                    set_word_bits(row_bits, reg, word);
                                }
                                for (j, &value) in q.iter().enumerate() {
                                    for bit in 0..4 {
                                        let reg = self.program.input_reg(
                                            offset + Fp2NonresidueTable::QUOTIENT_BIT + j * 4 + bit,
                                        );
                                        set_bit(row_bits, reg, value >> bit);
                                    }
                                }
                            }
                            Source::FpMulConst { id } => {
                                let (inputs, out): ([u64; 4], [u64; 4]) = if let Some(op) = op {
                                    (
                                        std::array::from_fn(|j| op.input(w, j)),
                                        std::array::from_fn(|j| op.output(w, j)),
                                    )
                                } else {
                                    ([0; 4], [0; 4])
                                };
                                let (q, r) = FpMulConstTable::advice(id, &inputs);
                                local_changed |= out != r;
                                for (j, &word) in inputs.iter().chain(&r).enumerate() {
                                    let reg = self.program.input_word_reg(offset + j * 128);
                                    set_word_bits(row_bits, reg, word);
                                }
                                for (j, &word) in q.iter().enumerate() {
                                    let reg = self.program.input_word_reg(
                                        offset + FpMulConstTable::QUOTIENT_BIT + j * 64,
                                    );
                                    set_word_bits(row_bits, reg, word);
                                }
                            }
                            Source::Fp2Frobenius { id } => {
                                let (inputs, out): ([u64; 8], [u64; 8]) = if let Some(op) = op {
                                    (
                                        std::array::from_fn(|j| op.input(w, j)),
                                        std::array::from_fn(|j| op.output(w, j)),
                                    )
                                } else {
                                    ([0; 8], [0; 8])
                                };
                                let (q, r) = Fp2FrobeniusTable::advice(id, &inputs);
                                local_changed |= out != r;
                                for (j, &word) in inputs.iter().chain(&r).enumerate() {
                                    let reg = self.program.input_word_reg(offset + j * 128);
                                    set_word_bits(row_bits, reg, word);
                                }
                                for (j, &word) in q.iter().enumerate() {
                                    let reg = self.program.input_word_reg(
                                        offset + Fp2FrobeniusTable::QUOTIENT_BIT + j * 64,
                                    );
                                    set_word_bits(row_bits, reg, word);
                                }
                            }
                            Source::Linear {
                                inputs: n_el,
                                outputs: combs,
                            } => {
                                let n_in = 4 * n_el;
                                let n_out = 4 * combs.len();
                                let mut inputs = [0u64; 64];
                                let mut out = [0u64; 64];
                                if let Some(op) = op {
                                    for j in 0..op.inputs_len() {
                                        inputs[j] = op.input(w, j);
                                    }
                                    for j in 0..op.outputs_len() {
                                        out[j] = op.output(w, j);
                                    }
                                }
                                let mut q = [0u64; 16];
                                let mut r = [0u64; 64];
                                LinearTable::advice_into(
                                    n_el,
                                    combs,
                                    &inputs[..n_in],
                                    &mut q[..combs.len()],
                                    &mut r[..n_out],
                                );
                                local_changed |= out[..n_out] != r[..n_out];
                                for (j, &word) in
                                    inputs[..n_in].iter().chain(&r[..n_out]).enumerate()
                                {
                                    let reg = self.program.input_word_reg(offset + j * 128);
                                    set_word_bits(row_bits, reg, word);
                                }
                                let mut at = offset + 512 * (n_el + combs.len());
                                for (combination, &value) in combs.iter().zip(&q) {
                                    for bit in 0..combination.quotient_bits() {
                                        let reg = self.program.input_reg(at + bit);
                                        set_bit(row_bits, reg, value >> bit);
                                    }
                                    at += combination.quotient_bits();
                                }
                            }
                            Source::Select16 => {
                                if let Some(op) = op {
                                    match op {
                                        OpRef::Compact { wires, .. } => {
                                            for (j, &wire) in wires.iter().enumerate() {
                                                let reg =
                                                    self.program.input_word_reg(offset + j * 128);
                                                set_word_bits(
                                                    row_bits,
                                                    reg,
                                                    OpRef::read_wire(w, wire),
                                                );
                                            }
                                        }
                                        OpRef::Trace(t_op) => {
                                            for (j, &wire) in
                                                t_op.inputs.iter().chain(&t_op.outputs).enumerate()
                                            {
                                                let reg =
                                                    self.program.input_word_reg(offset + j * 128);
                                                set_word_bits(row_bits, reg, w[wire]);
                                            }
                                        }
                                    }
                                }
                            }
                            Source::Hash => unreachable!(),
                            Source::Scalar => {
                                let (inputs, out) = if let Some(op) = op {
                                    (
                                        (0..op.inputs_len())
                                            .map(|j| op.input(w, j))
                                            .collect::<Vec<_>>(),
                                        (0..op.outputs_len())
                                            .map(|j| op.output(w, j))
                                            .collect::<Vec<_>>(),
                                    )
                                } else {
                                    let mut inputs = vec![0; 12];
                                    inputs[0] = 1;
                                    (inputs, vec![0; 4])
                                };
                                let (q, r) = ScalarTable::advice(&inputs);
                                let mut q = q.to_u64_digits();
                                q.resize(4, 0);
                                let mut r = r.to_u64_digits();
                                r.resize(4, 0);
                                local_changed |= out != r;
                                for (j, &word) in inputs.iter().chain(&q).chain(&r).enumerate() {
                                    let reg = self.program.input_word_reg(offset + j * 128);
                                    set_word_bits(row_bits, reg, word);
                                }
                            }
                            Source::Bridge => {
                                if let Some(op) = op {
                                    for j in 0..op.inputs_len() {
                                        let reg = self.program.input_word_reg(offset + j * 128);
                                        set_word_bits(row_bits, reg, op.input(w, j));
                                    }
                                }
                            }
                            Source::Arithmetic { kind, modulus } => {
                                let (left, right, result): ([u64; 4], [u64; 4], [u64; 4]) =
                                    if let Some(op) = op {
                                        if op.is_inverse() {
                                            let right = match op {
                                                OpRef::Compact { .. } => {
                                                    std::array::from_fn(|j| op.input(w, 4 + j))
                                                }
                                                OpRef::Trace(_) => {
                                                    std::array::from_fn(|j| op.output(w, j))
                                                }
                                            };
                                            (
                                                std::array::from_fn(|j| op.input(w, j)),
                                                right,
                                                [1, 0, 0, 0],
                                            )
                                        } else {
                                            (
                                                std::array::from_fn(|j| op.input(w, j)),
                                                std::array::from_fn(|j| op.input(w, 4 + j)),
                                                std::array::from_fn(|j| op.output(w, j)),
                                            )
                                        }
                                    } else {
                                        ([0; 4], [0; 4], [0; 4])
                                    };
                                let (q, r) =
                                    ArithmeticTable::advice_limbs_for(kind, modulus, left, right);
                                local_changed |= result != r;
                                for (j, value) in [left, right, q, r].iter().enumerate() {
                                    for (limb, &word) in value.iter().enumerate() {
                                        let reg = self
                                            .program
                                            .input_word_reg(offset + (j * 4 + limb) * 128);
                                        set_word_bits(row_bits, reg, word);
                                    }
                                }
                            }
                            Source::Word { inputs: n_in, .. } => {
                                if let Some(op) = op {
                                    match op {
                                        OpRef::Compact { wires, .. } => {
                                            for (j, &wire) in wires.iter().enumerate() {
                                                let reg =
                                                    self.program.input_word_reg(offset + j * 128);
                                                set_word_bits(
                                                    row_bits,
                                                    reg,
                                                    OpRef::read_wire(w, wire),
                                                );
                                            }
                                        }
                                        OpRef::Trace(t_op) => {
                                            for (j, &wire) in
                                                t_op.inputs.iter().chain(&t_op.outputs).enumerate()
                                            {
                                                let reg =
                                                    self.program.input_word_reg(offset + j * 128);
                                                set_word_bits(row_bits, reg, w[wire]);
                                            }
                                        }
                                    }
                                } else if matches!(
                                    self.kind,
                                    OpKind::Word(WordKind::Not | WordKind::Eq)
                                ) {
                                    let reg = self.program.input_word_reg(offset + n_in * 128);
                                    set_word_bits(row_bits, reg, u64::MAX);
                                }
                            }
                        }
                    }
                }
                if local_changed {
                    changed.store(true, Ordering::Relaxed);
                }
            });
        changed.load(Ordering::Relaxed)
    }
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use flock_core::{
        circuit::CellSlot, merkle::HashKind, r1cs::SparseBinaryMatrix, zerocheck::K_SKIP,
    };
    use flock_cuda_ffi::union_ffi::{
        FLOCK_MAX_LADDERS, FLOCK_MAX_STRATA, FLOCK_UNION_ABI_VERSION, FlockCellSlotDesc,
        FlockCellSlotKind, FlockGrindingConfig, FlockHashKind, FlockLiveInterval,
        FlockPackGate, FlockPackProgramDesc, FlockPaddingRun, FlockPcsConfig, FlockPcsProfileKind,
        FlockTableDesc, FlockUnionCtxConfig, FlockWiringDesc, UnionGpuContext,
    };

    #[derive(Default)]
    pub(super) struct GpuPackHostScratch {
        pub(super) table_u32s: Vec<Vec<u32>>,
        pub(super) host_words: Vec<Vec<F128>>,
        pub(super) host_a_words: Vec<Vec<F128>>,
        pub(super) host_b_words: Vec<Vec<F128>>,
    }

    impl GpuPackHostScratch {
        pub(super) fn ensure_len(&mut self, n: usize) {
            if self.table_u32s.len() < n {
                self.table_u32s.resize_with(n, Vec::new);
            }
            if self.host_words.len() < n {
                self.host_words.resize_with(n, Vec::new);
            }
            if self.host_a_words.len() < n {
                self.host_a_words.resize_with(n, Vec::new);
            }
            if self.host_b_words.len() < n {
                self.host_b_words.resize_with(n, Vec::new);
            }
        }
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

    pub(super) fn build_union_gpu_context(
        trace: &CompiledTrace,
        union: &UnionInstance<'_>,
    ) -> Result<UnionGpuContext, String> {
        let nu = trace.registry.nu();
        let m_total = union.m_total();
        let m_bool = union.m_bool();
        let nb = union.num_boolean();
        if nb == 0 || union.has_element() {
            return Err("GPU union context supports boolean-only union circuits".into());
        }

        let dense_slots = union.boolean_dense_slots();
        let mut csr_storage = Vec::with_capacity(nb);
        let mut table_descs = Vec::with_capacity(nb);
        for t in 0..nb {
            let ty = &trace.registry.types()[t];
            let slot = &trace.registry.slots()[t];
            let dense_slot = &dense_slots[t];
            let (a_row_ptr, a_col_idx) = csr_from_sparse(&ty.a_0);
            let (b_row_ptr, b_col_idx) = csr_from_sparse(&ty.b_0);
            let a_nnz = a_col_idx.len() as u64;
            let b_nnz = b_col_idx.len() as u64;
            csr_storage.push((a_row_ptr, a_col_idx, b_row_ptr, b_col_idx));
            let (a_rp, a_ci, b_rp, b_ci) = csr_storage.last().unwrap();
            table_descs.push(FlockTableDesc {
                k_log: ty.k_log as u32,
                useful_bits: ty.useful_bits as u32,
                slot_offset_bits: slot.offset as u64,
                n_t: trace.counts[t] as u64,
                dense_word_start: dense_slot.dense_word_start as u64,
                used_cols: dense_slot.used_cols as u32,
                const_pin_col: ty.const_pin.map(|c| c as i32).unwrap_or(-1),
                slot_prefix: slot.prefix as u64,
                slot_prefix_bits: slot.prefix_bits as u32,
                _pad0: 0,
                a_num_rows: ty.a_0.num_rows as u32,
                a_num_cols: ty.a_0.num_cols as u32,
                a_nnz,
                a_row_ptr: a_rp.as_ptr(),
                a_col_idx: a_ci.as_ptr(),
                a_csc_col_ptr: core::ptr::null(),
                a_csc_row_idx: core::ptr::null(),
                b_num_rows: ty.b_0.num_rows as u32,
                b_num_cols: ty.b_0.num_cols as u32,
                b_nnz,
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
        let cells = trace.circuit.cells();
        let mu = cells.mu();
        let c_bits = cells.c_bits();
        let num_cell_slots = 1usize << c_bits;
        let num_gate_slots = cells.num_gate_slots();
        let num_public_slots = cells.num_public_slots();
        let num_public = trace.circuit.num_public();

        let gathered_slots: Vec<u32> = trace
            .circuit
            .gathered_slots()
            .into_iter()
            .map(|i| i as u32)
            .collect();
        let public_col_slots: Vec<u32> = trace
            .circuit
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
            let gkr_slot = trace.circuit.gkr_slot(iota);
            gkr_owner_slots[gkr_slot] = iota as u32;
            let desc = match *slot_kind {
                CellSlot::Gate { ty, word } => {
                    let live_count = trace.counts[ty].min(1usize << nu) as u64;
                    let dense_q_base = union
                        .dense_col_base(ty, word.word_col)
                        .expect("gate word_col within used_cols") as u64;
                    let padded_word_base = cells.gate_word_addr(iota, 0) as u64;
                    let reg_slot = trace.registry.slots()[ty];
                    let reg_ty = &trace.registry.types()[ty];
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

        let gkr_live_counts: Vec<u64> = trace
            .circuit
            .live_mask()
            .counts
            .into_iter()
            .map(|c| c as u64)
            .collect();

        // Exclude opened public-column cells from wire classes (mirrors Circuit::with_public_columns_opened)
        // and omit singleton classes since GPU sigma starts as identity.
        let mut copy_class_ptr = Vec::with_capacity(trace.circuit.wires().len() + 1);
        let mut copy_class_cells = Vec::new();
        copy_class_ptr.push(0u32);
        for class in trace.circuit.wires() {
            let start = copy_class_cells.len();
            for &cell in class {
                let iota = cell >> nu;
                if !is_public_col.get(iota).copied().unwrap_or(false) {
                    copy_class_cells.push(cell as u32);
                }
            }
            if copy_class_cells.len() - start <= 1 {
                copy_class_cells.truncate(start);
            } else {
                copy_class_ptr.push(copy_class_cells.len() as u32);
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
        let lig_cfg = trace.params.ligerito_prover_config()?;
        let num_levels = lig_cfg.queries.len();
        if num_levels > FLOCK_MAX_LADDERS {
            return Err(format!(
                "Ligerito level count {} exceeds FLOCK_MAX_LADDERS={}",
                num_levels, FLOCK_MAX_LADDERS
            ));
        }
        let mut pcs = FlockPcsConfig {
            m: trace.params.m as u32,
            log_inv_rate: trace.params.log_inv_rate as u32,
            log_batch_size: trace.params.log_batch_size as u32,
            num_lanes: trace.params.num_lanes.unwrap_or(0) as u32,
            profile: match trace.params.profile {
                LigeritoProfile::Fast => FlockPcsProfileKind::Fast as u32,
                LigeritoProfile::FastAffine => FlockPcsProfileKind::FastAffine as u32,
                LigeritoProfile::Fast100 => FlockPcsProfileKind::Fast100 as u32,
                LigeritoProfile::Slim => FlockPcsProfileKind::Slim as u32,
                LigeritoProfile::SlimAffine => FlockPcsProfileKind::SlimAffine as u32,
                LigeritoProfile::Slim100 => FlockPcsProfileKind::Slim100 as u32,
                LigeritoProfile::Secure => FlockPcsProfileKind::Secure as u32,
            },
            merkle_hash: match trace.params.merkle_hash {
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
            pcs.consistency_batch_grinding_bits[i] =
                lig_cfg.consistency_batch_grinding_bits[i] as u32;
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
        let zc = trace.params.zerocheck_grinding();
        let lc = trace.params.lincheck_grinding();
        let og = trace.params.opening_grinding();
        let gkr = trace.params.product_gkr_grinding();
        let fold = trace.params.matrix_fold_grinding();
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
            dense_m: trace.params.m as u32,
            dense_words: union.dense_words() as u64,
            committed_words: union.committed_words() as u64,
            registry_digest: trace.registry.digest(),
            circuit_digest: trace.circuit.digest(),
            domain: DOMAIN.as_ptr(),
            domain_len: DOMAIN.len() as u32,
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
                core::mem::offset_of!(CompactGate, tag)
                    == core::mem::offset_of!(FlockPackGate, tag)
            );
            assert!(
                core::mem::offset_of!(CompactGate, len0)
                    == core::mem::offset_of!(FlockPackGate, len0)
            );
            assert!(
                core::mem::offset_of!(CompactGate, len1)
                    == core::mem::offset_of!(FlockPackGate, len1)
            );
        };

        let pack_descs: Vec<FlockPackProgramDesc> = trace
            .templates
            .iter()
            .zip(dense_slots.iter())
            .map(|(tmpl, slot)| {
                if !matches!(tmpl.source, Source::Hash)
                    && slot.n_t > 0
                    && slot.used_cols > 0
                    && tmpl.gates_len > 0
                    && tmpl.program.num_regs > 0
                {
                    if let ProgramTape::Compact { gates, sources } = &tmpl.program.tape {
                        return FlockPackProgramDesc {
                            dense_word_start: slot.dense_word_start as u64,
                            n_t: slot.n_t as u32,
                            real_used_words: slot.used_cols as u32,
                            gates_len: tmpl.gates_len as u32,
                            sources_len: sources.len() as u32,
                            num_regs: tmpl.program.num_regs as u32,
                            input_u32s: tmpl.program.num_input_regs.div_ceil(32) as u32,
                            gates: gates.as_ptr().cast::<FlockPackGate>(),
                            sources: sources.as_ptr(),
                        };
                    }
                }
                FlockPackProgramDesc {
                    dense_word_start: slot.dense_word_start as u64,
                    n_t: slot.n_t as u32,
                    real_used_words: slot.used_cols as u32,
                    gates_len: 0,
                    sources_len: 0,
                    num_regs: 0,
                    input_u32s: 0,
                    gates: core::ptr::null(),
                    sources: core::ptr::null(),
                }
            })
            .collect();

        // SAFETY: All pointers in `pack_descs` point into `trace.templates` and stay alive.
        unsafe { ctx.register_pack_programs(&pack_descs) }.map_err(|e| e.to_string())?;
        Ok(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BASE_MODULUS;
    use crate::trace::{BigUint, CircuitBuilder, PrimeField, integer};
    // Read the original admission's premise RHS; never emit arithmetic to find it.
    fn gt_checked_frobenius2_wire(trace: &Trace, raw: &crate::extension::Fp12) -> usize {
        use crate::extension::Element;
        let raw = raw.wires();
        assert_eq!(raw.len(), 48);
        assert_eq!(raw.iter().collect::<std::collections::HashSet<_>>().len(), 48);
        assert!(trace.ops.iter().all(|op| op.outputs.iter().all(|w| !raw.contains(w))));
        let equalities = trace.ops.iter().enumerate()
            .filter(|(_, op)| op.kind == OpKind::Word(WordKind::AssertEq))
            .take(97).map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(equalities.len(), 97, "nonzero + premise48 + terminal48");
        for block in [&equalities[1..49], &equalities[49..97]] {
            assert!(block.windows(2).all(|pair| pair[1] == pair[0] + 1));
        }
        // Fp12 wire order: c0.c0 (8), c0.c1 (8), ... . Gt::checked
        // asserts frobenius(4)*raw == frobenius(2), with RHS in input[1].
        let outputs = equalities[9..17].iter()
            .map(|&i| trace.ops[i].inputs[1]).collect::<Vec<_>>();
        let producers = trace.ops.iter().enumerate()
            .filter(|(_, op)| op.outputs.contains(&outputs[0])).collect::<Vec<_>>();
        assert_eq!(producers.len(), 1, "original Frobenius producer unique");
        let (producer, op) = producers[0];
        assert!(producer < equalities[1]);
        assert_eq!(op.kind, OpKind::FpMulConst(FrobFpId::Fp6C1_2));
        assert_eq!(op.outputs, outputs[..4], "even Frobenius c0 premise RHS wires");
        assert_eq!(&op.inputs[..], &raw[8..12], "even Frobenius keeps raw Fp inputs");
        outputs[0]
    }

    // This prefix is emitted by production admission, before any scalar pow.
    fn gt_checked_attack_trace() -> (Trace, crate::extension::Fp12, usize) {
        use crate::extension::{Context, Element, Fp12};
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let raw = Fp12::input(&ctx);
        crate::snarkpack::target::Gt::checked(&ctx, &raw);
        let trace = b.build();
        let frobenius2_wire = gt_checked_frobenius2_wire(&trace, &raw);
        assert!(trace.ops[trace.ops.len() - 48..].iter()
            .all(|op| op.kind == OpKind::Word(WordKind::AssertEq)),
            "original checked boundary ends with terminal48");
        (trace, raw, frobenius2_wire)
    }

    fn gt_retained_producer_attacks(trace: &Trace, valid: &WitnessFiller) {
        use crate::extension::Element;
        let (checked, raw, frobenius2_wire) = gt_checked_attack_trace();
        let boundary = checked.ops.len();
        for (a, b) in checked.ops.iter().zip(&trace.ops) {
            assert_eq!((a.kind, &a.inputs, &a.outputs), (b.kind, &b.inputs, &b.outputs));
        }
        assert!(trace.ops.len() >= boundary);
        let equalities = checked.ops.iter().enumerate()
            .filter(|(_, op)| op.kind == OpKind::Word(WordKind::AssertEq))
            .map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(equalities.len(), 97, "nonzero + premise48 + terminal48");
        for &equality in &equalities {
            let local = Template::new(checked.ops[equality].kind, vec![equality], 1);
            assert!(local.table.satisfies(&local.row(trace, valid, 0)), "honest checked equality");
        }
        let premise_end = equalities[48] + 1;
        let short = (premise_end..boundary - 48)
            .find(|&i| checked.ops[i].kind == OpKind::Fp2Mul).unwrap();
        // First Granger-Scott pair multiplies raw c0.c0 by raw c1.c1.
        let raw_wires = raw.wires();
        assert_eq!(&checked.ops[short].inputs[..8], &raw_wires[..8]);
        assert_eq!(&checked.ops[short].inputs[8..], &raw_wires[32..40]);
        let final_wire = checked.ops[boundary - 48].inputs[0];
        for (label, wire) in [
            ("frobenius2", frobenius2_wire),
            ("short_chain_square", checked.ops[short].outputs[0]),
            ("final_product", final_wire),
        ] {
            let producer = checked.ops.iter().position(|op| op.outputs.contains(&wire)).unwrap();
            assert!(producer < boundary - 48);
            if label == "short_chain_square" { assert!(producer >= premise_end); }
            let local = Template::new(trace.ops[producer].kind, vec![producer], 1);
            assert!(local.table.satisfies(&local.row(trace, valid, 0)), "honest producer {label}");
            let mut forged = valid.clone();
            forged[wire] ^= 1;
            let retained = forged[wire];
            let suffix = Trace { values: vec![], public: vec![], ops: trace.ops[producer + 1..].to_vec() };
            suffix.populate_wire_witness(&mut forged);
            assert_eq!(forged[wire], retained, "forgery retained {label}");
            assert!(!local.table.satisfies(&local.row(trace, &forged, 0)), "producer rejects {label}");
            let consumer = checked.ops.iter().enumerate().skip(producer + 1)
                .find(|(_, op)| (matches!(op.kind, OpKind::Field(_, _) | OpKind::Fp2Mul | OpKind::Fp2Nonresidue | OpKind::FpMulConst(_) | OpKind::Fp2Frobenius(_))
                    || op.kind.linear().is_some()) && op.inputs.contains(&wire))
                .map(|(i, _)| i);
            if let Some(consumer) = consumer {
                let local = Template::new(trace.ops[consumer].kind, vec![consumer], 1);
                assert!(local.table.satisfies(&local.row(trace, &forged, 0)), "rehinted consumer {label}");
            } else {
                assert_eq!(label, "final_product");
                let equality = boundary - 48;
                let local = Template::new(trace.ops[equality].kind, vec![equality], 1);
                assert!(!local.table.satisfies(&local.row(trace, &forged, 0)), "terminal rejects forged product");
            }
            println!("GT_RETAINED_ATTACK label={label} checked_boundary={boundary} producer={producer} wire={wire} producer_kind={:?} consumer={consumer:?} consumer_kind={:?} terminal_equality={} retained=true producer_reject=true rehinted_logic=true", checked.ops[producer].kind, consumer.map(|i| checked.ops[i].kind), boundary - 48);
        }
    }

    #[test]
    fn gt_checked_retained_producer_attacks() {
        use crate::extension::Element;
        use ark_bn254::{Bn254, G1Affine, G2Affine};
        use ark_ec::{AffineRepr, pairing::Pairing};
        let (trace, raw, _) = gt_checked_attack_trace();
        let mut w = trace.new_witness_filler();
        raw.populate(&mut w, Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0);
        trace.populate_wire_witness(&mut w);
        gt_retained_producer_attacks(&trace, &w);
    }

    fn gt_wrong_context_rejections(c: &CompiledTrace, proof: &[u8], public: &[u64]) {
        let j = (1..public.len()).find(|&j| public[j] != public[0]).unwrap();
        let mut reordered = public.to_vec();
        reordered.swap(0, j);
        assert_ne!(reordered, public);
        assert!(!c.verify(proof, &reordered), "reordered distinct public words");
        // Duplicate an existing equality: preserve every original constraint.
        // Recompile the real registered backend with a different circuit shape.
        let mut trace = Trace {
            values: c.trace().values[..c.trace().values.len() - 2].to_vec(),
            public: c.trace().public.clone(),
            ops: c.trace().ops.clone(),
        };
        let equality = trace.ops.iter().find(|op| op.kind == OpKind::Word(WordKind::AssertEq)).unwrap().clone();
        trace.ops.push(equality);
        let wrong = CompiledTrace::new(trace);
        assert_eq!(wrong.trace().public, c.trace().public);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(proof, public), "proof bound to circuit root");
        println!("GT_CONTEXT reordered_distinct_reject=true strengthened_shape_root_reject=true");
    }

    #[test]
    fn gt_frobenius_same_raw_registered_attacks() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::{Field, AdditiveGroup};
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let x = Fp12::input(&ctx);
        let y = Fp12::input(&ctx);
        let fx = x.frobenius(&ctx, 2);
        let fy = y.frobenius(&ctx, 2);
        assert_ne!(fx.wires(), fy.wires(), "equal-valued distinct inputs retain distinct wires");
        fx.assert_equal(&ctx, &fy);
        let square = crate::pairing::cyclotomic_square(&ctx, &x);
        let c = CompiledTrace::new(b.build());
        let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
        let a = Fq12::new(Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
            Fq6::new(q(17, 19), q(23, 29), q(31, 37)));
        let unitary = a.frobenius_map(6) * a.inverse().unwrap();
        let value = unitary.frobenius_map(2) * unitary;
        let w = c.populate_witness(|w| { x.populate(w, value); y.populate(w, value); });
        assert_eq!(square.read(&w), value.square());
        assert_eq!(fx.read(&w), fy.read(&w));
        let public = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| {
            (0..t.operations.len().div_ceil(t.pack)).map(|r| t.row(c.trace(), &expanded, r)).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        let wire = fx.c0.c1.c0.wires()[0];
        let producer = c.trace().ops.iter().position(|op| op.outputs.contains(&wire)).unwrap();
        let ty = c.templates.iter().position(|t| t.operations.contains(&producer)).unwrap();
        let t = &c.templates[ty];
        let row = t.operations.iter().position(|&i| i == producer).unwrap() / t.pack;
        let original = rows[ty][row].clone();
        let changed = c.populate_witness(|w| { x.populate(w, value.square()); y.populate(w, value); });
        rows[ty][row] = t.row(c.trace(), &c.expanded_witness(&changed), row);
        assert!(t.table.satisfies(&rows[ty][row]), "transplanted Frobenius row locally valid");
        assert!(!wiring_ok(&c, &rows, &public), "same-raw registered copy rejects transplant");
        rows[ty][row] = original.clone();
        rows[ty][row][t.ports[0] * 128 + 64] = true;
        assert!(!t.table.satisfies(&rows[ty][row]), "high half bound");
        rows[ty][row] = original;
        rows[ty][row][t.table.one] = false;
        assert!(!t.table.satisfies(&rows[ty][row]), "constant one bound");
        assert_ne!(value, Fq12::ZERO);
        println!("GT_SAME_RAW equal_distinct=true transplant_reject=true high_half_reject=true constant_reject=true cyclotomic_square_native=true");
    }

    #[test]
    fn fp2_square_registered_copy_and_primitive_proof() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let x = Fp2::input(&ctx);
        let square = x.square(&ctx);
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| x.populate(w, Fq2::new(Fq::from(3u64), Fq::from(5u64))));
        assert_eq!(
            square.read(&w),
            Fq2::new(Fq::from(3u64), Fq::from(5u64)) * Fq2::new(Fq::from(3u64), Fq::from(5u64))
        );
        let public = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c
            .templates
            .iter()
            .map(|t| {
                (0..t.operations.len().div_ceil(t.pack))
                    .map(|r| t.row(c.trace(), &expanded, r))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        let changed =
            c.populate_witness(|w| x.populate(w, Fq2::new(Fq::from(7u64), Fq::from(5u64))));
        let changed = c.expanded_witness(&changed);
        let i = c
            .templates
            .iter()
            .position(|t| t.kind == OpKind::Field(FieldModulus::Base, Kind::Mul))
            .unwrap();
        rows[i][0] = c.templates[i].row(c.trace(), &changed, 0);
        assert!(c.templates[i].table.satisfies(&rows[i][0]));
        assert!(!wiring_ok(&c, &rows, &public));
        for t in &c.templates {
            compare_fill(t, c.trace(), &expanded, c.registry.nu());
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&proof, &bad));
        }
        assert!(!c.verify(&proof, &public[..public.len() - 1]));
        let mut extra = public.clone();
        extra.push(0);
        assert!(!c.verify(&proof, &extra));
        let mut corrupt = proof.clone();
        let i = corrupt.len() / 2;
        corrupt[i] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        println!(
            "PRIMITIVE_FP2_PROOF bytes={} public_mutations={}",
            proof.len(),
            public.len()
        );
    }
    #[test]
    fn packed_fill_matches_matrices_without_scalar_rows() {
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let mut inputs = Vec::new();
        for _ in 0..65 {
            let a = BigUint::new_witness(&builder, 4);
            let b = BigUint::new_witness(&builder, 4);
            field.add(&builder, &a, &b);
            inputs.push((a, b));
        }
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        for (i, (a, b)) in inputs.iter().enumerate() {
            a.populate_limbs(&mut w, &[u64::MAX - i as u64, i as u64, 0, 0]);
            b.populate_limbs(&mut w, &[i as u64, u64::MAX, 1, 0]);
        }
        trace.populate_wire_witness(&mut w);
        let operations = trace
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| {
                (op.kind == OpKind::Field(FieldModulus::Base, Kind::Add)).then_some(i)
            })
            .collect();
        let t = Template::new(
            OpKind::Field(FieldModulus::Base, Kind::Add),
            operations,
            256,
        );
        for (nu, workers) in [(7, 2usize), (8, 1), (8, 2), (8, 3)] {
            t.task_rows.lock().unwrap().clear();
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| compare_fill(&t, &trace, &w, nu));
            let tasks = t.task_rows.lock().unwrap();
            assert_eq!(
                tasks.len(),
                workers,
                "production fill must partition live rows across available workers"
            );
            assert_eq!(tasks.iter().sum::<usize>(), 65);
            assert!(tasks.iter().all(|&rows| rows != 0));
        }
    }

    #[test]
    fn live_row_partition_uses_all_workers_on_sparse_capacity() {
        use crate::trace::Operation;
        let count = 2_048usize;
        let nu = 14usize; // 16,384 padded rows -> 12.5% live utilization
        let mut trace = Trace {
            values: vec![None; 2 * count],
            public: vec![],
            ops: vec![],
        };
        for i in 0..count {
            trace.ops.push(Operation {
                kind: OpKind::Word(WordKind::Not),
                inputs: vec![2 * i],
                outputs: vec![2 * i + 1],
            });
        }
        let mut w = (0..2 * count)
            .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        trace.populate_wire_witness(&mut w);
        let t = Template::new(OpKind::Word(WordKind::Not), (0..count).collect(), 1 << nu);
        let k = t.table.r1cs.k();
        let mut z = vec![F128::new(u64::MAX, u64::MAX); (k / 128) << nu];
        let mut a = z.clone();
        let mut b = z.clone();
        t.task_rows.lock().unwrap().clear();
        let stripe = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| {
                t.fill(
                    &trace,
                    &w,
                    nu,
                    SlotWitnessDest {
                        z: &mut z,
                        a: &mut a,
                        b: &mut b,
                        elide_padding_writes: true,
                        dead_padding_unread: true,
                    },
                )
            });
        flock_core::scratch::give_u8(stripe);
        let tasks = t.task_rows.lock().unwrap();
        assert!(tasks.len() >= 8, "expected >= 8 live tasks on 8 threads, got {}", tasks.len());
        assert_eq!(tasks.iter().sum::<usize>(), count);
        assert!(tasks.iter().all(|&rows| rows > 0));
    }

    #[test]
    fn generic_padding_circuit_poison_identity_and_binding() {
        use flock_core::scratch::give_f128;
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let input = BigUint::new_inout(&builder, 4);
        let seven = builder.add_constant_64(7);
        let factor = BigUint {
            limbs: vec![
                seven,
                builder.add_constant_64(0),
                builder.add_constant_64(0),
                builder.add_constant_64(0),
            ],
        };
        let mut value = input.clone();
        for _ in 0..49 {
            value = field.mul(&builder, &value, &factor);
        }
        field.add(&builder, &value, &input);
        let c = CompiledTrace::new(builder.build());
        let w = c.populate_witness(|w| input.populate_limbs(w, &[3, 0, 0, 0]));
        let expanded = c.expanded_witness(&w);
        let union = UnionInstance::new(&c.registry, c.counts.clone());
        let nu = c.registry.nu();
        assert_eq!(nu, 6);
        assert!(c.counts.contains(&49));
        assert!(!union.compaction_is_identity());
        let poison = F128::new(0xdeadbeefdeadbeef, 0x0123456789abcdef);
        let compact = |elide| {
            let mut z = vec![poison; union.packed_len()];
            let mut a = z.clone();
            let mut b = z.clone();
            for (t, dst) in c
                .templates
                .iter()
                .zip(union.slot_dests(&mut z, &mut a, &mut b, elide, true))
            {
                t.fill(c.trace(), &expanded, nu, dst);
            }
            union.compact_witness_unchecked(&z)
        };
        assert_eq!(compact(false), compact(true), "compacted Q identity");
        let public = c.public(&[3, 0, 0, 0]);
        let prove = |strict: bool, attack: usize| {
            let mut changed = expanded.clone();
            if attack == 1 {
                changed[input.limbs[0]] = 5;
            }
            if attack == 2 {
                changed[seven] = 8;
            }
            c.trace().populate_wire_witness(&mut changed);
            let slots = c
                .templates
                .iter()
                .map(|t| {
                    let changed = &changed;
                    let expanded = &expanded;
                    let trace = c.trace();
                    UnionSlotProverInput::in_place(
                        move |dst| {
                            assert!(
                                dst.elide_padding_writes && dst.dead_padding_unread,
                                "fixture must exercise actual PooledDirty production mode"
                            );
                            for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                                buf.fill(poison);
                            }
                            let mut stripe = t.fill(
                                trace,
                                if attack == 2 { changed } else { expanded },
                                nu,
                                SlotWitnessDest {
                                    z: &mut *dst.z,
                                    a: &mut *dst.a,
                                    b: &mut *dst.b,
                                    elide_padding_writes: !strict,
                                    dead_padding_unread: true,
                                },
                            );
                            if t.kind == OpKind::Field(FieldModulus::Base, Kind::Mul) {
                                if attack == 1 {
                                    let row = t.row(trace, changed, 0);
                                    assert!(
                                        t.table.satisfies(&row),
                                        "copy attack stays locally valid"
                                    );
                                    let ar = t.table.r1cs.apply_a(&row);
                                    let br = t.table.r1cs.apply_b(&row);
                                    for (bits, dst) in [
                                        (&row, &mut *dst.z),
                                        (&ar, &mut *dst.a),
                                        (&br, &mut *dst.b),
                                    ] {
                                        for (col, chunk) in bits.chunks_exact(128).enumerate() {
                                            let lo = chunk[..64]
                                                .iter()
                                                .enumerate()
                                                .fold(0u64, |v, (i, b)| v | ((*b as u64) << i));
                                            let hi = chunk[64..]
                                                .iter()
                                                .enumerate()
                                                .fold(0u64, |v, (i, b)| v | ((*b as u64) << i));
                                            dst[col << nu] = F128::new(lo, hi);
                                        }
                                    }
                                    for (i, bit) in row.iter().enumerate() {
                                        stripe[i] = (stripe[i] & !1) | *bit as u8;
                                    }
                                }
                                if attack == 3 {
                                    dst.z[0].hi ^= 1;
                                    stripe[64] ^= 1;
                                }
                                if attack == 4 {
                                    let count = t.operations.len().div_ceil(t.pack);
                                    assert_eq!(count, 49);
                                    for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                                        buf[count] = poison;
                                    }
                                }
                                if attack == 5 {
                                    let bit = t.table.r1cs.useful_bits;
                                    assert_ne!(bit % 128, 0);
                                    let word = &mut dst.z[(bit / 128) << nu];
                                    if bit % 128 < 64 {
                                        word.lo ^= 1 << (bit % 64);
                                    } else {
                                        word.hi ^= 1 << (bit % 64);
                                    }
                                    stripe[bit] ^= 1;
                                }
                            }
                            stripe
                        },
                        t.table.r1cs.csc_lincheck_circuit(),
                    )
                })
                .collect();
            let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
                &union,
                &c.circuit,
                &public,
                &c.params,
                slots,
                vec![],
                &mut FsChallenger::new(DOMAIN),
            );
            bincode::serialize(&(proof, commitment)).unwrap()
        };
        let strict = prove(true, 0);
        for _ in 0..6 {
            give_f128(vec![poison; union.packed_len()]);
        }
        let dirty = prove(false, 0);
        assert_eq!(strict, dirty, "proof AND commitment bytes must match");
        assert!(c.verify(&dirty, &[3, 0, 0, 0]));
        let production = c.prove(&w);
        assert_eq!(strict, production, "default backend proof identity");
        assert!(!c.verify(&dirty, &[4, 0, 0, 0]));
        let mut corrupt = dirty.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        assert!(!c.verify(&corrupt, &[3, 0, 0, 0]));
        for attack in 1..=5 {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prove(false, attack)));
            assert!(
                result.is_err() || !c.verify(&result.unwrap(), &[3, 0, 0, 0]),
                "copy/fixed/high-half/fringe/final-bit attack {attack} accepted"
            );
        }
        println!(
            "BN_PADDING_IDENTITY count=49 compact_Q=equal commitment=equal proof=equal bytes={} global_copy=reject fixed=reject high_half=reject fringe=reject final_bit=reject public=reject corrupt=reject",
            dirty.len()
        );
    }

    #[test]
    fn generic_padding_counts_and_packed_lanes() {
        use crate::trace::Operation;
        for count in [0usize, 1, 3, 4, 7, 8, 49, 63, 64, 65] {
            for pack in [1usize, 2, 4] {
                if count == 0 && pack != 1 {
                    continue;
                }
                let n = count * pack;
                let mut trace = Trace {
                    values: vec![None; 2 * n],
                    public: vec![],
                    ops: vec![],
                };
                for i in 0..n {
                    trace.ops.push(Operation {
                        kind: OpKind::Word(WordKind::Not),
                        inputs: vec![2 * i],
                        outputs: vec![2 * i + 1],
                    });
                }
                let mut w = (0..2 * n)
                    .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                    .collect();
                trace.populate_wire_witness(&mut w);
                let mut t = Template::new(
                    OpKind::Word(WordKind::Not),
                    (0..n).collect(),
                    if pack == 1 {
                        128
                    } else {
                        count.next_power_of_two()
                    },
                );
                assert_eq!(t.pack, pack);
                if pack > 1 {
                    t.operations.pop();
                }
                compare_fill(&t, &trace, &w, 7);
                println!(
                    "padding count={count} pack={pack} modes=4 destinations=zero/ones/random old_words={} bounded_words={}",
                    3 * (t.table.r1cs.k() / 128) * (128 + count),
                    3 * (t.table.r1cs.k() / 128) * count.next_multiple_of(4)
                );
            }
        }
    }

    #[test]
    fn generic_padding_floor_tracks_actual_producer() {
        use crate::{snarkpack::circuit::allocation_floor, trace::Operation};
        let mut observed = Vec::new();
        for count in [0usize, 49] {
            for pack in [1usize, 2, 4] {
                if count == 0 && pack != 1 {
                    continue;
                }
                let n = count * pack - usize::from(pack > 1);
                let mut trace = Trace {
                    values: vec![None; 2 * n],
                    public: vec![],
                    ops: vec![],
                };
                for i in 0..n {
                    trace.ops.push(Operation {
                        kind: OpKind::Word(WordKind::Not),
                        inputs: vec![2 * i],
                        outputs: vec![2 * i + 1],
                    });
                }
                let mut w = (0..2 * n).map(|i| i as u64).collect();
                trace.populate_wire_witness(&mut w);
                let t = Template::new(
                    OpKind::Word(WordKind::Not),
                    (0..n).collect(),
                    if pack == 1 {
                        128
                    } else {
                        count.next_power_of_two()
                    },
                );
                assert_eq!(t.pack, pack);
                let k = t.table.r1cs.k();
                let mut z = vec![F128::new(u64::MAX, u64::MAX); k];
                let mut a = z.clone();
                let mut b = z.clone();
                t.fill(
                    &trace,
                    &w,
                    7,
                    SlotWitnessDest {
                        z: &mut z,
                        a: &mut a,
                        b: &mut b,
                        elide_padding_writes: true,
                        dead_padding_unread: true,
                    },
                );
                let touched = t.stored_words.load(std::sync::atomic::Ordering::Relaxed) * 16;
                let registry = Registry::new(vec![TableType::from_block_r1cs(&t.table.r1cs)], 7);
                let union = UnionInstance::new(&registry, vec![count]);
                let g = Geometry {
                    tables: vec![TableGeometry {
                        kind: t.kind,
                        operations: n,
                        pack,
                        rows: n.div_ceil(pack),
                        useful_bits: t.table.r1cs.useful_bits,
                        width: k,
                        ports: t.io().len(),
                    }],
                    width_sum: k,
                    capacity: 128,
                    padded_bits: union.packed_len() * 128,
                    dense_words: union.dense_words(),
                    committed_words: union.committed_words(),
                    copy_cells: 0,
                    copy_classes: 0,
                    wired_cells: 0,
                };
                let floor = allocation_floor(&g).unwrap() as usize;
                let q = g.committed_words * 16;
                let combine = |generic: usize| {
                    if g.committed_words == union.packed_len() {
                        generic.max(q)
                    } else {
                        generic + q
                    }
                };
                let used_words = t.table.r1cs.useful_bits.div_ceil(128);
                println!(
                    "FLOOR count={count} pack={pack} rows={} width={k} used_words={used_words} floor={floor} producer_bytes={touched} q_bytes={q}",
                    g.tables[0].rows
                );
                observed.push((floor, combine(k * count * 3 / 8), combine(touched)));
                assert_eq!(touched, used_words * 128 * count.next_multiple_of(4) * 3 / 8);
            }
        }
        for (floor, expected, observed_upper) in observed {
            assert_eq!(floor, expected);
            assert!(
                observed_upper <= floor + 3 * (512 * 4 * 4 / 8),
                "producer stores must stay within dead-column-reduced bound"
            );
        }
    }

    fn compare_fill(t: &Template, trace: &Trace, w: &WitnessFiller, nu: usize) {
        if matches!(t.source, Source::Hash) {
            compare_fill_mode(t, trace, w, nu, false, false, 1);
            return;
        }
        for (elide, unread, poison) in [
            (false, false, 1),
            (false, true, 2),
            (true, false, 0),
            (true, true, 0),
            (true, true, 1),
            (true, true, 2),
        ] {
            compare_fill_mode(t, trace, w, nu, elide, unread, poison);
        }
    }

    fn compare_fill_mode(
        t: &Template,
        trace: &Trace,
        w: &WitnessFiller,
        nu: usize,
        elide: bool,
        unread: bool,
        poison: usize,
    ) -> Vec<u8> {
        let k = t.table.r1cs.k();
        let initial = (0..(k / 128) << nu)
            .map(|i| match poison {
                0 => F128::ZERO,
                1 => F128::new(u64::MAX, u64::MAX),
                _ => F128::new(
                    (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15),
                    (i as u64 + 7).wrapping_mul(0xd1b54a32d192ed03),
                ),
            })
            .collect::<Vec<_>>();
        let mut z = initial.clone();
        let mut a = z.clone();
        let mut b = z.clone();
        t.scalar_rows.store(0, std::sync::atomic::Ordering::Relaxed);
        t.stored_words
            .store(0, std::sync::atomic::Ordering::Relaxed);
        t.task_rows.lock().unwrap().clear();
        let stripe = t.fill(
            trace,
            w,
            nu,
            SlotWitnessDest {
                z: &mut z,
                a: &mut a,
                b: &mut b,
                elide_padding_writes: elide,
                dead_padding_unread: unread,
            },
        );
        let scalar_rows = t.scalar_rows.load(std::sync::atomic::Ordering::Relaxed);
        let count = t.operations.len().div_ceil(t.pack);
        let elide_active = elide && nu >= 6;
        let used_words = if elide_active {
            t.table.r1cs.useful_bits.div_ceil(128)
        } else {
            k / 128
        };
        let end = if elide_active {
            count.next_multiple_of(4)
        } else {
            1 << nu
        };
        if !matches!(t.source, Source::Hash) {
            assert_eq!(
                t.stored_words.load(std::sync::atomic::Ordering::Relaxed),
                3 * used_words * end,
                "exact production Z/A/B stores"
            );
        }
        for row in 0..1 << nu {
            let reference = if row < t.operations.len().div_ceil(t.pack) {
                t.row(trace, w, row)
            } else {
                vec![false; k]
            };
            let ar = t.table.r1cs.apply_a(&reference);
            let br = t.table.r1cs.apply_b(&reference);
            assert_eq!(t.table.r1cs.apply_c(&reference), reference);
            for (actual, expected) in [(&z, &reference), (&a, &ar), (&b, &br)] {
                for (i, &bit) in expected.iter().enumerate() {
                    let address = (i / 128 << nu) + row;
                    let word = actual[address];
                    if row >= end || i / 128 >= used_words {
                        assert_eq!(word, initial[address], "unread tail or dead column must stay untouched");
                        continue;
                    }
                    let value = if i % 128 < 64 {
                        word.lo >> (i % 64)
                    } else {
                        word.hi >> (i % 64)
                    };
                    assert_eq!(value & 1, bit as u64, "row={row} bit={i}");
                }
            }
            // The count-aware consumer reads ceil(count / 8) full bytes per
            // plane up to useful_bits. When dead_padding_unread is certified
            // under active elision, dead columns stay untouched; otherwise all
            // k plane bytes are written.
            if row < count.next_multiple_of(8) {
                let stripe_bits = if elide_active && unread {
                    used_words * 128
                } else {
                    k
                };
                for (i, &bit) in reference.iter().enumerate().take(stripe_bits) {
                    assert_eq!((stripe[row / 8 * k + i] >> (row % 8)) & 1, bit as u8);
                }
            }
        }
        assert_eq!(
            scalar_rows, 0,
            "production fill must avoid scalar Boolean rows"
        );
        stripe
    }

    #[test]
    fn generic_stripe_pool_reuses_and_rewrites_consumed_bytes() {
        use crate::trace::Operation;
        use flock_core::scratch::give_u8;
        const CHILD: &str = "FLOCK_BN254_STRIPE_POOL_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // The existing unit executable gets its own global scratch pool.
            // No parallel parent test can take the seed or return a competitor.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "backend::tests::generic_stripe_pool_reuses_and_rewrites_consumed_bytes",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            println!("{stdout}");
            assert!(output.status.success(), "isolated pool check failed:\n{stdout}\n{stderr}");
            assert!(stdout.contains("POOL_ORACLE cases="), "child must execute the oracle");
            return;
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut cases = 0;
        let mut check = |t: &Template, trace: &Trace, w: &WitnessFiller, nu: usize, elide: bool, unread: bool, poison: usize| {
            let len = t.table.r1cs.k() * (1usize << nu) / 8;
            let seed = (0..len)
                .map(|i| match poison {
                    0 => 0,
                    1 => u8::MAX,
                    _ => (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(19) as u8,
                })
                .collect::<Vec<_>>();
            let pointer = seed.as_ptr();
            give_u8(seed);
            // With only this test in the child, the seed remains allocated in
            // the pool until real fill takes it. A fresh vec cannot alias it.
            let stripe = pool.install(|| compare_fill_mode(t, trace, w, nu, elide, unread, poison));
            assert_eq!(stripe.as_ptr(), pointer, "real Template::fill must reuse seeded U8 allocation");
            let k = t.table.r1cs.k();
            let count = t.operations.len().div_ceil(t.pack);
            let weights = (0..1usize << nu)
                .map(|i| F128::new(i as u64 + 1, (i as u64 + 3).wrapping_mul(0xd1b54a32d192ed03)))
                .collect::<Vec<_>>();
            let folded = flock_core::lincheck::partial_fold_packed_z_rows_padded(
                &stripe, nu + t.table.r1cs.k_log, t.table.r1cs.k_log,
                t.table.r1cs.useful_bits, &weights, count,
            );
            let mut expected = vec![F128::ZERO; k];
            for (row, &weight) in weights[..count].iter().enumerate() {
                for (i, bit) in t.row(trace, w, row).into_iter().enumerate().take(t.table.r1cs.useful_bits) {
                    if bit { expected[i] += weight; }
                }
            }
            assert_eq!(folded, expected, "shipping count-aware stripe fold must match scalar rows");
            cases += 1;
            stripe
        };
        for (count, pack, nu) in [
            (49usize, 1usize, 7), (0, 1, 7), (1, 1, 4), (3, 2, 4),
            (7, 1, 4), (8, 1, 4), (9, 2, 4), (49, 2, 7),
            (49, 4, 7), (63, 1, 7), (64, 1, 7), (65, 1, 8), (128, 1, 7),
        ] {
            let n = count * pack;
            let mut trace = Trace { values: vec![None; 2 * n], public: vec![], ops: vec![] };
            for i in 0..n {
                trace.ops.push(Operation {
                    kind: OpKind::Word(WordKind::Not),
                    inputs: vec![2 * i], outputs: vec![2 * i + 1],
                });
            }
            let mut w = (0..2 * n).map(|i| (i as u64).wrapping_mul(0xd1b54a32d192ed03)).collect();
            trace.populate_wire_witness(&mut w);
            let mut t = Template::new(
                OpKind::Word(WordKind::Not), (0..n).collect(),
                if pack == 1 { 1 << nu } else { count.next_power_of_two() },
            );
            assert_eq!(t.pack, pack);
            if pack > 1 { t.operations.pop(); }
            for poison in 0..3 {
                for (elide, unread) in [(false, false), (false, true), (true, false), (true, true)] {
                    drop(check(&t, &trace, &w, nu, elide, unread, poison));
                }
            }
        }
        // Decode the real stripe into the existing scalar/global-copy oracle,
        // including public input, fixed constants and a linked arithmetic row.
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let input = BigUint::new_inout(&builder, 4);
        let factor = BigUint { limbs: vec![builder.add_constant_64(7), builder.add_constant_64(0),
            builder.add_constant_64(0), builder.add_constant_64(0)] };
        let product = field.mul(&builder, &input, &factor);
        field.mul(&builder, &product, &factor);
        let c = CompiledTrace::new(builder.build());
        let w = c.populate_witness(|w| input.populate_limbs(w, &[3, 0, 0, 0]));
        let w = c.expanded_witness(&w);
        for poison in 0..3 {
            let rows = c.templates.iter().map(|t| {
                let stripe = check(t, c.trace(), &w, c.registry.nu(), true, true, poison);
                let k = t.table.r1cs.k();
                let used_bits = t.table.r1cs.useful_bits.div_ceil(128) * 128;
                (0..t.operations.len().div_ceil(t.pack)).map(|row| {
                    (0..k)
                        .map(|i| i < used_bits && ((stripe[row / 8 * k + i] >> (row % 8)) & 1 != 0))
                        .collect()
                }).collect()
            }).collect::<Vec<_>>();
            assert!(wiring_ok(&c, &rows, &[3, 0, 0, 0]));
            assert!(!wiring_ok(&c, &rows, &[4, 0, 0, 0]));
        }
        println!("POOL_ORACLE cases={cases} poison=zero/ones/random scalar=equal global_copy=equal public=reject");
    }

    #[test]
    fn packed_arithmetic_boundaries_partial_lanes_and_invalid_outputs() {
        for modulus in [FieldModulus::Base, FieldModulus::Scalar] {
            for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
                let builder = CircuitBuilder::new();
                let field = PrimeField::new(&builder, modulus.limbs());
                let mut inputs = Vec::new();
                for _ in 0..17 {
                    let a = BigUint::new_witness(&builder, 4);
                    let b = BigUint::new_witness(&builder, 4);
                    match kind {
                        Kind::Mul => field.mul(&builder, &a, &b),
                        Kind::Add => field.add(&builder, &a, &b),
                        Kind::Sub => field.sub(&builder, &a, &b),
                    };
                    inputs.push((a, b));
                }
                let trace = builder.build();
                let mut w = trace.new_witness_filler();
                let mut seed = 0x91e1_0da5_c79e_7b1du64;
                for (i, (a, b)) in inputs.iter().enumerate() {
                    let mut next = || {
                        let mut words = [0; 4];
                        for word in &mut words {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            *word = seed;
                        }
                        words[3] >>= 3;
                        words
                    };
                    let mut x = next();
                    let mut y = next();
                    if i == 0 {
                        x = [0; 4];
                        y = [0; 4];
                    }
                    if i == 1 {
                        x = modulus.limbs();
                        x[0] -= 1;
                        y = x;
                    }
                    a.populate_limbs(&mut w, &x);
                    b.populate_limbs(&mut w, &y);
                }
                trace.populate_wire_witness(&mut w);
                let t = Template::new(OpKind::Field(modulus, kind), (0..17).collect(), 16);
                compare_fill(&t, &trace, &w, 4);
                w[trace.ops[0].outputs[0]] ^= 1;
                compare_fill(&t, &trace, &w, 4);
                assert!(!t.table.satisfies(&t.row(&trace, &w, 0)));
                // Congruent, noncanonical supplied result must stay supplied and fail.
                for (&wire, word) in trace.ops[0].outputs.iter().zip(modulus.limbs()) {
                    w[wire] = word;
                }
                compare_fill(&t, &trace, &w, 4);
                assert!(!t.table.satisfies(&t.row(&trace, &w, 0)));
                let mut above = modulus.limbs();
                above[0] += 1;
                for raw in [modulus.limbs(), above, [u64::MAX; 4]] {
                    inputs[0].0.populate_limbs(&mut w, &raw);
                    trace.populate_wire_witness(&mut w);
                    compare_fill(&t, &trace, &w, 4);
                    assert!(!t.table.satisfies(&t.row(&trace, &w, 0)));
                }
            }
        }
    }

    #[test]
    fn packed_word_tables_and_inverse_match_scalar() {
        use crate::trace::Operation;
        for kind in [
            WordKind::Not,
            WordKind::And,
            WordKind::Or,
            WordKind::Xor,
            WordKind::Select,
            WordKind::Eq,
            WordKind::Shl,
            WordKind::AssertEq,
            WordKind::AssertEqCond,
            WordKind::RangeQ,
            WordKind::RangeR,
        ] {
            let table = WordTable::new(kind);
            let width = table.inputs + table.outputs;
            let mut trace = Trace {
                values: vec![None; 17 * width],
                public: vec![],
                ops: vec![],
            };
            for row in 0..17 {
                trace.ops.push(Operation {
                    kind: OpKind::Word(kind),
                    inputs: (row * width..row * width + table.inputs).collect(),
                    outputs: (row * width + table.inputs..(row + 1) * width).collect(),
                });
            }
            let mut w = (0..trace.values.len())
                .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect::<Vec<_>>();
            if kind == WordKind::Shl {
                for op in &trace.ops {
                    w[op.inputs[1]] &= 63;
                }
            }
            trace.populate_wire_witness(&mut w);
            let t = Template::new(OpKind::Word(kind), (0..17).collect(), 16);
            compare_fill(&t, &trace, &w, 4);
            if table.outputs > 0 {
                w[trace.ops[0].outputs[0]] ^= 1;
            }
            compare_fill(&t, &trace, &w, 4);
        }
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let a = BigUint::new_witness(&builder, 4);
        let inverse = field.inverse(&builder, &a);
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        a.populate_limbs(&mut w, &[3, 0, 0, 0]);
        trace.populate_wire_witness(&mut w);
        let t = Template::new(OpKind::Field(FieldModulus::Base, Kind::Mul), vec![0], 16);
        compare_fill(&t, &trace, &w, 4);
        w[inverse.limbs[0]] ^= 1;
        compare_fill(&t, &trace, &w, 4);
    }
    fn wiring_ok(c: &CompiledTrace, rows: &[Vec<Vec<bool>>], public: &[u64]) -> bool {
        let mut values = HashMap::new();
        let mut slot = 0;
        let nu = c.registry.nu();
        for (t, rows) in c.templates.iter().zip(rows) {
            let io = t.io();
            for (row, z) in rows.iter().enumerate() {
                if !t.table.satisfies(z) {
                    return false;
                }
                for (p, port) in io.iter().enumerate() {
                    let bits = &z[port.word_col * 128..port.word_col * 128 + 128];
                    let mut lo = 0;
                    let mut hi = 0;
                    for (i, &bit) in bits.iter().enumerate() {
                        if i < 64 {
                            lo |= (bit as u64) << i;
                        } else {
                            hi |= (bit as u64) << (i - 64);
                        }
                    }
                    values.insert(((slot + p) << nu) + row, F128::new(lo, hi));
                }
            }
            slot += io.len();
        }
        for (i, v) in c.public(public).into_iter().enumerate() {
            values.insert((slot << nu) + i, v);
        }
        c.circuit
            .wires()
            .iter()
            .all(|class| class.iter().all(|i| values.get(i) == values.get(&class[0])))
    }
    #[test]
    fn weighted_scalar_packed_and_global_binding() {
        let b = CircuitBuilder::new();
        let rho = BigUint::new_witness(&b, 4);
        let x = BigUint::new_inout(&b, 4);
        let zero = BigUint {
            limbs: vec![b.add_constant_64(0); 4],
        };
        let first = b.weighted_mac(&rho, &x, &zero);
        let second = b.weighted_mac(&rho, &x, &first);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        rho.populate_limbs(&mut w, &[0, 0, 1, 0]);
        let mut xvalue = crate::SCALAR_MODULUS;
        xvalue[0] -= 1;
        x.populate_limbs(&mut w, &xvalue);
        trace.populate_wire_witness(&mut w);
        let t = Template::new(OpKind::WeightedMac, vec![0, 1], 16);
        compare_fill(&t, &trace, &w, 4);
        w[second.limbs[0]] ^= 1;
        compare_fill(&t, &trace, &w, 4);
        assert!(!t.table.satisfies(&t.row(&trace, &w, 1)));
        let c = CompiledTrace::new(trace);
        let mut w = c.populate_witness(|w| {
            rho.populate_limbs(w, &[7, 0, 0, 0]);
            x.populate_limbs(w, &[9, 0, 0, 0]);
        });
        w = c.expanded_witness(&w);
        let mut rows = vec![vec![
            c.templates[0].row(c.trace(), &w, 0),
            c.templates[0].row(c.trace(), &w, 1),
        ]];
        assert!(wiring_ok(&c, &rows, &[9, 0, 0, 0]));
        w[rho.limbs[0]] = 11;
        c.trace().populate_wire_witness(&mut w);
        rows[0][1] = c.templates[0].row(c.trace(), &w, 1);
        assert!(c.templates[0].table.satisfies(&rows[0][1]));
        assert!(!wiring_ok(&c, &rows, &[9, 0, 0, 0]));
    }

    #[test]
    fn weighted_hash_bridge_packed_and_copy_binding() {
        let b = CircuitBuilder::new();
        let input = BigUint::new_inout(&b, 2);
        let output = transcript::xof(&b, &input.limbs, 2);
        let rho = transcript::coefficient(&b, output[0], output[1]);
        let trace = b.build();
        let c = CompiledTrace::new(trace);
        let w = c.populate_witness(|w| input.populate_limbs(w, &[19, 23]));
        let w = c.expanded_witness(&w);
        let rows_for = |w: &WitnessFiller| {
            c.templates
                .iter()
                .map(|t| {
                    (0..t.operations.len().div_ceil(t.pack))
                        .map(|row| t.row(c.trace(), w, row))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let rows = rows_for(&w);
        assert!(wiring_ok(&c, &rows, &[19, 23]));
        for t in &c.templates {
            compare_fill(t, c.trace(), &w, c.registry.nu());
        }
        // All rows locally valid after a public-input alteration and full advice regeneration.
        let mut changed = w.clone();
        changed[input.limbs[0]] ^= 1;
        c.trace().populate_wire_witness(&mut changed);
        let changed_rows = rows_for(&changed);
        for (t, rows) in c.templates.iter().zip(&changed_rows) {
            assert!(rows.iter().all(|z| t.table.satisfies(z)));
        }
        assert!(!wiring_ok(&c, &changed_rows, &[19, 23]));
        assert!(wiring_ok(&c, &changed_rows, &[18, 23]));
        // Alternate bridges and Fr arithmetic are individually valid; original hash is retained.
        let mut mixed = changed_rows;
        let hash_index = c
            .templates
            .iter()
            .position(|t| matches!(t.source, Source::Hash))
            .unwrap();
        mixed[hash_index] = rows[hash_index].clone();
        assert!(!wiring_ok(&c, &mixed, &[18, 23]));
        // A different IV plus every recomputed descendant still fails fixed binding.
        let mut seed = w.clone();
        let hash_op = c
            .trace()
            .ops
            .iter()
            .find(|o| o.kind == OpKind::Blake3)
            .unwrap();
        seed[hash_op.inputs[0]] ^= 1;
        c.trace().populate_wire_witness(&mut seed);
        let seed_rows = rows_for(&seed);
        for (t, rows) in c.templates.iter().zip(&seed_rows) {
            assert!(rows.iter().all(|z| t.table.satisfies(z)));
        }
        assert!(!wiring_ok(&c, &seed_rows, &[19, 23]));
        // Checker must preserve supplied tampered hash output, not replace it with native output.
        let mut supplied = w.clone();
        supplied[output[0]] ^= 1;
        let t = &c.templates[hash_index];
        assert!(!t.table.satisfies(&t.row(c.trace(), &supplied, 0)));
        let arithmetic = c
            .trace()
            .ops
            .iter()
            .position(|o| o.outputs == rho.limbs)
            .unwrap();
        let mut forged = w.clone();
        forged[output[0]] ^= 1;
        let op = &c.trace().ops[arithmetic];
        let a = integer(
            &op.inputs[..4]
                .iter()
                .map(|&i| forged[i])
                .collect::<Vec<_>>(),
        );
        let value = a + 1u32;
        let mut digits = value.to_u64_digits();
        digits.resize(4, 0);
        rho.populate_limbs(&mut forged, &digits);
        let mut forged_rows = rows_for(&forged);
        forged_rows[hash_index] = rows[hash_index].clone();
        for (t, rows) in c.templates.iter().zip(&forged_rows) {
            assert!(rows.iter().all(|z| t.table.satisfies(z)));
        }
        assert!(!wiring_ok(&c, &forged_rows, &[19, 23]));
    }

    #[test]
    fn coordinated_rows_cannot_break_copy_or_zero_high_halves() {
        let b = CircuitBuilder::new();
        let f = PrimeField::new(&b, BASE_MODULUS);
        let a = BigUint::new_inout(&b, 4);
        let d = BigUint::new_witness(&b, 4);
        let first = f.mul(&b, &a, &d);
        f.mul(&b, &first, &d);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        a.populate_limbs(&mut w, &[3, 0, 0, 0]);
        d.populate_limbs(&mut w, &[3, 0, 0, 0]);
        trace.populate_wire_witness(&mut w);
        let c = CompiledTrace::new(trace);
        let regenerated = c.populate_witness(|w| {
            a.populate_limbs(w, &[3, 0, 0, 0]);
            d.populate_limbs(w, &[3, 0, 0, 0]);
        });
        assert_eq!(regenerated, w);
        let w = c.expanded_witness(&w);
        let mut rows = c
            .templates
            .iter()
            .map(|t| {
                (0..t.operations.len().div_ceil(t.pack))
                    .map(|r| t.row(c.trace(), &w, r))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &[3, 0, 0, 0]));
        let t = &c.templates[0];
        let original = rows[0][0].clone();
        rows[0][0][64] = true;
        assert!(!t.table.satisfies(&rows[0][0]));
        rows[0][0] = original.clone();
        rows[0][0][t.table.one] = false;
        assert!(!t.table.satisfies(&rows[0][0]));
        let mut changed = w.clone();
        changed[d.limbs[0]] = 4;
        changed[first.limbs[0]] = 12;
        rows[0][0] = t.row(c.trace(), &changed, 0);
        assert!(t.table.satisfies(&rows[0][0]));
        assert!(!wiring_ok(&c, &rows, &[3, 0, 0, 0]));
        rows[0][0] = original;
        assert!(!wiring_ok(&c, &rows, &[4, 0, 0, 0]));
    }
    #[test]
    fn fused_fp2_packed_matrix_oracle() {
        use crate::extension::{Context,Element,Fp2};
        use ark_bn254::{Fq,Fq2};
        for (count,capacity) in [(1usize,16usize),(63,128),(64,128),(65,128),(65,16)] {
            let builder=CircuitBuilder::new(); let ctx=Context::new(&builder);
            let inputs=(0..count).map(|_| {
                let x=Fp2::input(&ctx); let y=Fp2::input(&ctx); let out=x.mul(&ctx,&y);
                (x,y,out)
            }).collect::<Vec<_>>();
            let trace=builder.build(); let mut w=trace.new_witness_filler();
            for (i,(x,y,_)) in inputs.iter().enumerate() {
                x.populate(&mut w,Fq2::new(-Fq::from(i as u64+1),Fq::from(17u64)));
                y.populate(&mut w,Fq2::new(Fq::from(29u64),-Fq::from(i as u64+2)));
            }
            trace.populate_wire_witness(&mut w);
            let ids=trace.ops.iter().enumerate().filter_map(|(i,o)|(o.kind==OpKind::Fp2Mul).then_some(i)).collect();
            let t=Template::new(OpKind::Fp2Mul,ids,capacity);
            for row in 0..count.div_ceil(t.pack) { assert!(t.table.satisfies(&t.row(&trace,&w,row))); }
            let nu=capacity.ilog2() as usize;
            compare_fill_mode(&t,&trace,&w,nu,false,false,1);
            compare_fill_mode(&t,&trace,&w,nu,true,true,2);
            for wire in [inputs[count-1].2.wires()[0],inputs[count-1].2.wires()[7]] {
                let mut bad=w.clone(); bad[wire]^=1;
                compare_fill_mode(&t,&trace,&bad,nu,false,false,2);
                assert!(!t.table.satisfies(&t.row(&trace,&bad,(count-1)/t.pack)));
            }
            println!("FUSED_PACKED count={count} pack={} capacity={capacity} scalar_ZAB=true supplied_bad_output_ZAB=true poisoned_destinations=true",t.pack);
        }
    }

    #[test]
    fn fp2_gate_evaluation_reuses_recent_expressions() {
        let t = Template::new(OpKind::Fp2Mul, vec![0], 16);
        let terms = t.table.gates.iter().map(|g| match g {
            Gate::Input => 0,
            Gate::Linear(x) | Gate::Zero(x) => x.len(),
            Gate::Product(x, y) => x.len() + y.len(),
        }).sum::<usize>();
        let reads = t.plane_reads();
        println!("FP2_PLANE_READS per_block={reads} expression_terms={terms}");
        assert!(2 * reads < terms, "operands must start from recent expressions instead of rereading every term");
    }

    #[test]
    fn fp2_gate_evaluation_amortizes_reads_over_rows() {
        let t = Template::new(OpKind::Fp2Mul, vec![0], 16);
        let per_row = t.plane_reads() / ROWS;
        println!("FP2_PLANE_READS_PER_ROW {per_row} rows_per_pass={ROWS}");
        assert!(per_row < 16_000, "each program read must serve more rows");
    }

    #[test]
    fn tile_transposes_exchange_axes() {
        let mut seed = 0x853c_49e6_748f_ea9bu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut bits = [Plane::ZERO; 64];
        bits.iter_mut().for_each(|p| p.0.iter_mut().for_each(|v| *v = next()));
        let original = bits;
        transpose(&mut bits);
        for (i, j, t) in (0..64).flat_map(|i| (0..64).flat_map(move |j| (0..LANES).map(move |t| (i, j, t)))) {
            assert_eq!((bits[i][t] >> j) & 1, (original[j][t] >> i) & 1, "bit tile {t} ({i},{j})");
        }
        let mut scalar_bits = original;
        transpose_scalar(&mut scalar_bits);
        assert_eq!(bits, scalar_bits, "AVX2 transpose must match scalar bit-for-bit");

        let mut bytes = [Plane::ZERO; 8];
        bytes.iter_mut().for_each(|p| p.0.iter_mut().for_each(|v| *v = next()));
        let original = bytes;
        transpose_bytes(&mut bytes);
        for (i, j, t) in (0..8).flat_map(|i| (0..8).flat_map(move |j| (0..LANES).map(move |t| (i, j, t)))) {
            assert_eq!((bytes[i][t] >> (8 * j)) & 0xff, (original[j][t] >> (8 * i)) & 0xff, "byte tile {t} ({i},{j})");
        }
        let mut scalar_bytes = original;
        transpose_bytes_scalar(&mut scalar_bytes);
        assert_eq!(bytes, scalar_bytes, "AVX2 transpose_bytes must match scalar bit-for-bit");
    }

    #[test]
    fn avx2_gate_program_matches_scalar_bit_exact() {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for kind in [
            OpKind::Fp2Mul,
            OpKind::Fp2Nonresidue,
            OpKind::Field(FieldModulus::Base, Kind::Mul),
            OpKind::Select16,
        ] {
            let t = Template::new(kind, vec![0], 16);
            let gates = t.table.gates.len();
            let used_words = t.table.r1cs.useful_bits.div_ceil(128);
            for full_mask in [true, false] {
                let mask = if full_mask {
                    Plane([u64::MAX; LANES])
                } else {
                    Plane(std::array::from_fn(|i| if i == 0 { (1u64 << 37) - 1 } else { 0 }))
                };
                let mut regs_avx = vec![Plane::ZERO; t.program.num_regs];
                for r in 0..t.program.num_input_regs {
                    regs_avx[r] = Plane(std::array::from_fn(|_| next()));
                }
                regs_avx[t.program.input_reg(t.table.one)] = mask;
                let mut regs_scalar = regs_avx.clone();
                let mut cur_avx = 0usize;
                let mut cur_scalar = 0usize;
                let mut z_avx = [Plane::ZERO; 128];
                let mut a_avx = [Plane::ZERO; 128];
                let mut b_avx = [Plane::ZERO; 128];
                let mut z_sc = [Plane::ZERO; 128];
                let mut a_sc = [Plane::ZERO; 128];
                let mut b_sc = [Plane::ZERO; 128];
                for word in 0..used_words {
                    let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
                    if range.len() < 128 {
                        z_avx.fill(Plane::ZERO);
                        a_avx.fill(Plane::ZERO);
                        b_avx.fill(Plane::ZERO);
                        z_sc.fill(Plane::ZERO);
                        a_sc.fill(Plane::ZERO);
                        b_sc.fill(Plane::ZERO);
                    }
                    t.program.run(
                        range.clone(),
                        &mut cur_avx,
                        mask,
                        full_mask,
                        &mut regs_avx,
                        &mut z_avx,
                        &mut a_avx,
                        &mut b_avx,
                    );
                    t.program.run_scalar(
                        range,
                        &mut cur_scalar,
                        mask,
                        &mut regs_scalar,
                        &mut z_sc,
                        &mut a_sc,
                        &mut b_sc,
                    );
                    assert_eq!(z_avx, z_sc, "{kind:?} full_mask={full_mask} word={word} Z mismatch");
                    assert_eq!(a_avx, a_sc, "{kind:?} full_mask={full_mask} word={word} A mismatch");
                    assert_eq!(b_avx, b_sc, "{kind:?} full_mask={full_mask} word={word} B mismatch");
                }
                assert_eq!(cur_avx, cur_scalar);
            }
        }
    }

    #[test]
    fn avx2_wide_program_tape_matches_scalar() {
        let inputs = 260usize;
        let mut gates = vec![Gate::Input; inputs];
        let all: Vec<usize> = (0..inputs).collect();
        let half: Vec<usize> = (0..inputs).step_by(2).collect();
        gates.push(Gate::Linear(all.clone()));
        gates.push(Gate::Product(all, half.clone()));
        gates.push(Gate::Zero(half));
        let prog = GateProgram::new(&gates, gates.len());
        assert!(matches!(prog.tape, ProgramTape::Wide { .. }));
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for full_mask in [true, false] {
            let mask = if full_mask {
                Plane([u64::MAX; LANES])
            } else {
                Plane(std::array::from_fn(|i| if i == 0 { (1u64 << 29) - 1 } else { 0 }))
            };
            let mut regs_avx = vec![Plane::ZERO; prog.num_regs];
            for r in 0..prog.num_input_regs {
                regs_avx[r] = Plane(std::array::from_fn(|_| next()));
            }
            let mut regs_sc = regs_avx.clone();
            let mut cur_avx = 0;
            let mut cur_sc = 0;
            let mut z_avx = [Plane::ZERO; 128];
            let mut a_avx = [Plane::ZERO; 128];
            let mut b_avx = [Plane::ZERO; 128];
            let mut z_sc = [Plane::ZERO; 128];
            let mut a_sc = [Plane::ZERO; 128];
            let mut b_sc = [Plane::ZERO; 128];
            for word in 0..gates.len().div_ceil(128) {
                let range = (word * 128).min(gates.len())..((word + 1) * 128).min(gates.len());
                z_avx.fill(Plane::ZERO);
                a_avx.fill(Plane::ZERO);
                b_avx.fill(Plane::ZERO);
                z_sc.fill(Plane::ZERO);
                a_sc.fill(Plane::ZERO);
                b_sc.fill(Plane::ZERO);
                prog.run(
                    range.clone(),
                    &mut cur_avx,
                    mask,
                    full_mask,
                    &mut regs_avx,
                    &mut z_avx,
                    &mut a_avx,
                    &mut b_avx,
                );
                prog.run_scalar(
                    range,
                    &mut cur_sc,
                    mask,
                    &mut regs_sc,
                    &mut z_sc,
                    &mut a_sc,
                    &mut b_sc,
                );
                assert_eq!(z_avx, z_sc, "wide full_mask={full_mask} word={word} Z");
                assert_eq!(a_avx, a_sc, "wide full_mask={full_mask} word={word} A");
                assert_eq!(b_avx, b_sc, "wide full_mask={full_mask} word={word} B");
            }
            assert_eq!(cur_avx, cur_sc);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn store_f128_full_avx2_handles_16b_not_32b_aligned_dst() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1319_8a2e_0370_7344u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let low: [Plane; 64] = std::array::from_fn(|_| Plane(std::array::from_fn(|_| next())));
        let high: [Plane; 64] = std::array::from_fn(|_| Plane(std::array::from_fn(|_| next())));
        let expected: Vec<F128> = (0..ROWS)
            .map(|row| F128::new(low[row % 64][row / 64], high[row % 64][row / 64]))
            .collect();
        for stream in [false, true] {
            let mut buf = vec![F128::ZERO; ROWS + 2];
            let offset = usize::from((buf.as_ptr() as usize) % 32 == 0);
            let dst = &mut buf[offset..offset + ROWS];
            assert_eq!((dst.as_ptr() as usize) % 32, 16);
            // SAFETY: AVX2 checked above, dst has length ROWS and 16-byte alignment.
            unsafe {
                if stream {
                    store_f128_full_avx2::<true>(&low, &high, dst);
                    std::arch::x86_64::_mm_sfence();
                } else {
                    store_f128_full_avx2::<false>(&low, &high, dst);
                }
            }
            assert_eq!(dst, expected.as_slice(), "stream={stream}");
        }
    }

    #[test]
    fn verify_rejects_trailing_garbage_bytes() {
        let b = CircuitBuilder::new();
        let f = PrimeField::new(&b, BASE_MODULUS);
        let a = BigUint::new_inout(&b, 4);
        let d = BigUint::new_witness(&b, 4);
        let p = f.mul(&b, &a, &d);
        let expected = BigUint::new_inout(&b, 4);
        for i in 0..4 {
            b.assert_eq("prod", p.limbs[i], expected.limbs[i]);
        }
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| {
            a.populate_limbs(w, &[3, 0, 0, 0]);
            d.populate_limbs(w, &[5, 0, 0, 0]);
            expected.populate_limbs(w, &[15, 0, 0, 0]);
        });
        let public = [3, 0, 0, 0, 15, 0, 0, 0];
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        for tail in [&[0u8][..], &[0xde, 0xad, 0xbe, 0xef]] {
            let mut trailing = proof.clone();
            trailing.extend_from_slice(tail);
            assert!(!c.verify(&trailing, &public));
        }
    }

    #[test]
    fn fused_fp2_registered_proof_reload() {
        use crate::extension::{Context,Element,Fp2};
        use ark_bn254::{Fq,Fq2};
        let build=|coefficient: u64| {
            let b=CircuitBuilder::new(); let ctx=Context::new(&b);
            let x=Fp2::input(&ctx); let y=Fp2::input(&ctx);
            let fixed=Fp2::constant(&ctx,Fq2::new(Fq::from(coefficient),Fq::from(11u64)));
            let result=x.mul(&ctx,&y).mul(&ctx,&fixed);
            let expected=Fp2::input(&ctx); result.assert_equal(&ctx,&expected);
            (CompiledTrace::new(b.build()),x,y,expected,fixed)
        };
        let (c,x,y,expected,fixed)=build(7);
        let xv=Fq2::new(-Fq::from(1u64),Fq::from(5u64));
        let yv=Fq2::new(Fq::from(13u64),-Fq::from(1u64));
        let fv=Fq2::new(Fq::from(7u64),Fq::from(11u64));
        let w=c.populate_witness(|w| { x.populate(w,xv); y.populate(w,yv); expected.populate(w,xv*yv*fv); });
        assert!(c.check(&w));
        let public=c.trace().public.iter().map(|&i|w[i]).collect::<Vec<_>>();
        let expanded=c.expanded_witness(&w);
        let mut rows=c.templates.iter().map(|t|(0..t.operations.len().div_ceil(t.pack))
            .map(|r|t.row(c.trace(),&expanded,r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c,&rows,&public));
        let changed=c.populate_witness(|w| { x.populate(w,xv+xv); y.populate(w,yv); expected.populate(w,(xv+xv)*yv*fv); });
        let ty=c.templates.iter().position(|t|t.kind==OpKind::Fp2Mul).unwrap();
        rows[ty][0]=c.templates[ty].row(c.trace(),&c.expanded_witness(&changed),0);
        assert!(c.templates[ty].table.satisfies(&rows[ty][0]));
        assert!(!wiring_ok(&c,&rows,&public));
        let mut bad=w.clone(); bad[fixed.wires()[0]]^=1;
        assert!(!c.check(&bad));
        let proof=c.prove(&w); assert!(c.verify(&proof,&public));
        let artifacts=SplitArtifacts::new("fused-fp2");
        std::fs::write(artifacts.path.join("fused-fp2-proof.bin"),&proof).unwrap();
        std::fs::write(artifacts.path.join("fused-fp2-root.bin"),c.circuit.digest()).unwrap();
        std::fs::write(artifacts.path.join("fused-fp2-public.json"),serde_json::to_vec(&public).unwrap()).unwrap();
        drop(c);
        let (c,_,_,_,_)=build(7);
        let root=std::fs::read(artifacts.path.join("fused-fp2-root.bin")).unwrap();
        assert_eq!(root.as_slice(),c.circuit.digest().as_slice());
        let saved=std::fs::read(artifacts.path.join("fused-fp2-proof.bin")).unwrap();
        let public: Vec<u64>=serde_json::from_slice(&std::fs::read(artifacts.path.join("fused-fp2-public.json")).unwrap()).unwrap();
        assert!(c.verify(&saved,&public));
        for i in 0..public.len() { let mut bad=public.clone(); bad[i]^=1; assert!(!c.verify(&saved,&bad)); }
        assert!(!c.verify(&saved,&public[..public.len()-1]));
        let mut extra=public.clone(); extra.push(0); assert!(!c.verify(&saved,&extra));
        let mut corrupt=saved.clone(); let mid=corrupt.len()/2; corrupt[mid]^=1;
        assert!(!c.verify(&corrupt,&public));
        gt_wrong_context_rejections(&c,&saved,&public);
        let (wrong,_,_,_,_)=build(13);
        assert_ne!(wrong.circuit.digest(),c.circuit.digest());
        assert!(!wrong.verify(&saved,&public));
        println!("FUSED_REGISTERED proof_bytes={} public_mutations={} root_rebuild=true coefficient_root_reject=true save_read=true",saved.len(),public.len());
    }

    #[test]
    fn fused_nonresidue_packed_matrix_oracle() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};
        use ark_ff::{AdditiveGroup, Field};
        // A one-thread pool fills every row in one task: 256-row passes,
        // partial final passes and unused lanes in a later pass.
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [
            (1usize, 16usize),
            (63, 128),
            (64, 128),
            (65, 128),
            (65, 16),
            (255, 256),
            (256, 256),
            (257, 512),
            (513, 512),
        ] {
            let builder = CircuitBuilder::new();
            let ctx = Context::new(&builder);
            let maps = (0..count).map(|_| {
                let x = Fp2::input(&ctx);
                let out = x.nonresidue(&ctx);
                (x, out)
            }).collect::<Vec<_>>();
            let trace = builder.build();
            let mut w = trace.new_witness_filler();
            for (i, (x, _)) in maps.iter().enumerate() {
                // Covers both quotient extremes, (p-1, 0) and (0, p-1).
                let i = i as u64;
                x.populate(&mut w, match i % 3 {
                    0 => Fq2::new(-Fq::from(i + 1), Fq::ZERO),
                    1 => Fq2::new(Fq::ZERO, -Fq::from(i)),
                    _ => Fq2::new(-Fq::ONE, -Fq::from(i)),
                });
            }
            trace.populate_wire_witness(&mut w);
            let ids = trace.ops.iter().enumerate()
                .filter_map(|(i, o)| (o.kind == OpKind::Fp2Nonresidue).then_some(i)).collect::<Vec<_>>();
            assert_eq!(ids.len(), count);
            let t = Template::new(OpKind::Fp2Nonresidue, ids, capacity);
            for row in 0..count.div_ceil(t.pack) {
                assert!(t.table.satisfies(&t.row(&trace, &w, row)));
            }
            let nu = capacity.ilog2() as usize;
            let rows = count.div_ceil(t.pack);
            let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows], "one task covers every row");
            };
            compare(&w, false, 1);
            compare(&w, true, 2);
            // Supplied malformed outputs reach Z/A/B unrepaired in both witness paths.
            let out = &maps[count - 1].1;
            let r0 = integer(&out.c0.0.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>());
            let mut alias = w.clone();
            for (&wire, limb) in out.c0.0.limbs.iter().zip(crate::trace::limbs(r0 + integer(&BASE_MODULUS))) {
                alias[wire] = limb;
            }
            let mut flipped = vec![];
            for wire in [out.wires()[0], out.wires()[7]] {
                let mut bad = w.clone();
                bad[wire] ^= 1;
                flipped.push(bad);
            }
            for bad in flipped.iter().chain([&alias]) {
                compare(bad, false, 2);
                assert!(!t.table.satisfies(&t.row(&trace, bad, (count - 1) / t.pack)));
            }
            println!("NONRESIDUE_PACKED count={count} pack={} rows={rows} capacity={capacity} scalar_ZAB=true \
                single_task_ZAB=true supplied_bad_output_ZAB=true noncanonical_alias_ZAB=true \
                poisoned_destinations=true", t.pack);
        }
    }

    #[test]
    fn fused_nonresidue_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp2};
        use crate::tables::Fp2NonresidueTable;
        use ark_bn254::{Fq, Fq2};
        use ark_ff::Field;
        // Seventeen chained maps at the minimum capacity 16 pack two lanes per row
        // and leave one unused lane. The fixed product keeps the registered m=22 profile.
        let build = |coefficient: u64| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let x = Fp2::input(&ctx);
            let fixed = Fp2::constant(&ctx, Fq2::new(Fq::from(coefficient), Fq::from(3u64)));
            let mut y = x.mul(&ctx, &fixed);
            let mut maps = vec![];
            for _ in 0..17 {
                y = y.nonresidue(&ctx);
                maps.push(y.clone());
            }
            let expected = Fp2::input(&ctx);
            y.assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), x, expected, maps)
        };
        let (c, x, expected, maps) = build(7);
        let ty = c.templates.iter().position(|t| t.kind == OpKind::Fp2Nonresidue).unwrap();
        assert_eq!((c.templates[ty].pack, c.counts[ty]), (2, 9));
        let xi = Fq2::new(Fq::from(9u64), Fq::ONE);
        let fv = Fq2::new(Fq::from(7u64), Fq::from(3u64));
        let image = |v: Fq2| (0..17).fold(v * fv, |y, _| y * xi);
        let xv = Fq2::new(-Fq::from(1u64), Fq::from(5u64));
        let w = c.populate_witness(|w| { x.populate(w, xv); expected.populate(w, image(xv)); });
        assert!(c.check(&w));
        let public = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(c.trace(), &expanded, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: a locally valid row from another witness.
        let changed = c.populate_witness(|w| { x.populate(w, xv + xv); expected.populate(w, image(xv + xv)); });
        let original = rows[ty][0].clone();
        rows[ty][0] = c.templates[ty].row(c.trace(), &c.expanded_witness(&changed), 0);
        assert!(c.templates[ty].table.satisfies(&rows[ty][0]));
        assert!(!wiring_ok(&c, &rows, &public));
        // Packed lanes: exchanging two valid lanes keeps the row valid but breaks copy binding.
        let k = c.templates[ty].base_k;
        let mut swapped = original.clone();
        let (left, right) = swapped.split_at_mut(k);
        left.swap_with_slice(&mut right[..k]);
        assert!(c.templates[ty].table.satisfies(&swapped));
        rows[ty][0] = swapped;
        assert!(!wiring_ok(&c, &rows, &public));
        rows[ty][0] = original;
        assert!(wiring_ok(&c, &rows, &public));
        // Forged producer outputs are retained; only descendants are rehinted.
        let producer = c.trace().ops.iter().position(|o| o.outputs == maps[0].wires()).unwrap();
        let p = integer(&BASE_MODULUS);
        let r0 = integer(&maps[0].c0.0.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>());
        for (name, forged) in [("wrong", (&r0 + 1u32) % &p), ("alias", &r0 + &p)] {
            let mut bad = w.clone();
            for (&wire, limb) in maps[0].c0.0.limbs.iter().zip(crate::trace::limbs(forged)) {
                bad[wire] = limb;
            }
            for op in &c.trace().ops[producer + 1..] {
                if op.kind == OpKind::Fp2Nonresidue {
                    let v = op.inputs.iter().map(|&i| bad[i]).collect::<Vec<_>>();
                    for (&wire, value) in op.outputs.iter().zip(Fp2NonresidueTable::evaluate(&v)) {
                        bad[wire] = value;
                    }
                } else {
                    assert!(op.outputs.is_empty(), "every descendant is rehinted");
                }
            }
            for (&wire, &value) in expected.wires().iter().zip(&maps[16].wires()) { bad[wire] = bad[value]; }
            assert!(!c.check(&bad), "{name}");
            let bad = c.expanded_witness(&bad);
            let t = &c.templates[ty];
            assert!(!t.table.satisfies(&t.row(c.trace(), &bad, 0)), "{name} producer row");
            let valid_rows = (1..c.counts[ty]).filter(|&r| t.table.satisfies(&t.row(c.trace(), &bad, r))).count();
            assert_eq!(valid_rows, c.counts[ty] - 1, "{name}: only the producer row fails");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("fused-nonresidue");
        std::fs::write(artifacts.path.join("fused-nonresidue-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("fused-nonresidue-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _) = build(7);
        let root = std::fs::read(artifacts.path.join("fused-nonresidue-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("fused-nonresidue-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _) = build(13);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!("NONRESIDUE_REGISTERED proof_bytes={} public_mutations={} pack=2 lane_swap_reject=true \
            forged_producer_retained=true root_rebuild=true coefficient_root_reject=true", saved.len(), public.len());
    }

    #[test]
    fn toom_linear_packed_matrix_oracle() {
        use crate::extension::{Context, Element, Fp6};
        use ark_bn254::{Fq, Fq2, Fq6};
        use ark_ff::Field;
        // A one-thread pool fills every row in one task: 256-row passes,
        // partial final passes and unused lanes in a later pass.
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [
            (1usize, 16usize),
            (63, 128),
            (64, 128),
            (65, 128),
            (65, 16),
            (255, 256),
            (256, 256),
            (257, 512),
            (513, 512),
        ] {
            let builder = CircuitBuilder::new();
            let ctx = Context::new(&builder);
            let fixed = Fp6::input(&ctx);
            let products = (0..count).map(|_| {
                let x = Fp6::input(&ctx);
                let out = x.mul(&ctx, &fixed);
                (x, out)
            }).collect::<Vec<_>>();
            let trace = builder.build();
            let mut w = trace.new_witness_filler();
            let m = -Fq::ONE;
            fixed.populate(&mut w, Fq6::new(Fq2::new(m, m), Fq2::new(m, m), Fq2::new(m, m)));
            for (i, (x, _)) in products.iter().enumerate() {
                let i = i as u64;
                x.populate(&mut w, Fq6::new(Fq2::new(-Fq::from(i + 1), Fq::from(i)),
                    Fq2::new(m, Fq::from(3 * i)), Fq2::new(Fq::from(i * i), m)));
            }
            trace.populate_wire_witness(&mut w);
            for kind in [OpKind::Fp6Evaluate, OpKind::Fp6Interpolate] {
                let ids = trace.ops.iter().enumerate()
                    .filter_map(|(i, o)| (o.kind == kind).then_some(i)).collect::<Vec<_>>();
                assert_eq!(ids.len(), count + usize::from(kind == OpKind::Fp6Evaluate));
                let t = Template::new(kind, ids.clone(), capacity);
                let rows = ids.len().div_ceil(t.pack);
                for row in 0..rows {
                    assert!(t.table.satisfies(&t.row(&trace, &w, row)));
                }
                let nu = capacity.ilog2() as usize;
                let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                    compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                    single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                    assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows], "one task covers every row");
                };
                compare(&w, false, 1);
                compare(&w, true, 2);
                // Supplied malformed outputs of the last operation reach Z/A/B unrepaired.
                let last = &trace.ops[*ids.last().unwrap()];
                let r0 = integer(&last.outputs[..4].iter().map(|&i| w[i]).collect::<Vec<_>>());
                let mut alias = w.clone();
                for (&wire, limb) in last.outputs[..4].iter().zip(crate::trace::limbs(r0 + integer(&BASE_MODULUS))) {
                    alias[wire] = limb;
                }
                let mut forged = vec![alias];
                for wire in [last.outputs[0], last.outputs[23]] {
                    let mut bad = w.clone();
                    bad[wire] ^= 1;
                    forged.push(bad);
                }
                for bad in &forged {
                    compare(bad, false, 2);
                    assert!(!t.table.satisfies(&t.row(&trace, bad, (ids.len() - 1) / t.pack)));
                }
                println!("TOOM_PACKED kind={kind:?} count={} pack={} rows={rows} capacity={capacity} scalar_ZAB=true \
                    single_task_ZAB=true supplied_bad_output_ZAB=true noncanonical_alias_ZAB=true \
                    poisoned_destinations=true", ids.len(), t.pack);
            }
        }
    }

    #[test]
    fn toom_product_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp6};
        use ark_bn254::{Fq, Fq2, Fq6};
        use ark_ff::Field;
        let factor = |coefficient: u64| Fq6::new(Fq2::new(Fq::from(coefficient), Fq::from(3u64)),
            Fq2::ONE, Fq2::new(Fq::from(5u64), -Fq::ONE));
        // Two chained Fp6 products; the fixed factor keeps the registered m=22 profile.
        let build = |coefficient: u64| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let x = Fp6::input(&ctx);
            let y = Fp6::input(&ctx);
            let first = x.mul(&ctx, &y);
            let out = first.mul(&ctx, &Fp6::constant(&ctx, factor(coefficient)));
            let expected = Fp6::input(&ctx);
            out.assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), x, y, expected, first, out)
        };
        let (c, x, y, expected, first, out) = build(7);
        let ty = c.templates.iter().position(|t| t.kind == OpKind::Fp6Interpolate).unwrap();
        let te = c.templates.iter().position(|t| t.kind == OpKind::Fp6Evaluate).unwrap();
        assert_eq!((c.counts[ty], c.counts[te]), (2, 3));
        let q = |a: u64, b: u64| Fq2::new(-Fq::from(a), Fq::from(b));
        let (xv, yv) = (Fq6::new(q(1, 2), q(3, 4), q(5, 6)), Fq6::new(q(7, 8), q(9, 10), q(11, 12)));
        let w = c.populate_witness(|w| { x.populate(w, xv); y.populate(w, yv); expected.populate(w, xv * yv * factor(7)); });
        assert!(c.check(&w));
        let public = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(c.trace(), &expanded, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: a locally valid row from another witness.
        let changed = c.populate_witness(|w| { x.populate(w, xv + xv); y.populate(w, yv); expected.populate(w, (xv + xv) * yv * factor(7)); });
        for t in [ty, te] {
            let original = rows[t][0].clone();
            rows[t][0] = c.templates[t].row(c.trace(), &c.expanded_witness(&changed), 0);
            assert!(c.templates[t].table.satisfies(&rows[t][0]));
            assert!(!wiring_ok(&c, &rows, &public));
            rows[t][0] = original;
            assert!(wiring_ok(&c, &rows, &public));
        }
        // Forged producer outputs are retained; only descendants are rehinted.
        let producer = c.trace().ops.iter().position(|o| o.outputs == first.wires()).unwrap();
        assert_eq!(c.trace().ops[producer].kind, OpKind::Fp6Interpolate);
        let p = integer(&BASE_MODULUS);
        let r0 = integer(&first.c0.c0.0.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>());
        for (name, forged) in [("wrong", (&r0 + 1u32) % &p), ("alias", &r0 + &p)] {
            let mut bad = w.clone();
            for (&wire, limb) in first.c0.c0.0.limbs.iter().zip(crate::trace::limbs(forged)) {
                bad[wire] = limb;
            }
            let retained = bad[first.c0.c0.0.limbs[0]];
            let suffix = Trace { values: vec![], public: vec![], ops: c.trace().ops[producer + 1..].to_vec() };
            suffix.populate_wire_witness(&mut bad);
            assert_eq!(bad[first.c0.c0.0.limbs[0]], retained, "{name}: forgery retained");
            for (&wire, &value) in expected.wires().iter().zip(&out.wires()) { bad[wire] = bad[value]; }
            assert!(!c.check(&bad), "{name}");
            let bad = c.expanded_witness(&bad);
            let t = &c.templates[ty];
            assert!(!t.table.satisfies(&t.row(c.trace(), &bad, 0)), "{name} producer row");
            assert!(t.table.satisfies(&t.row(c.trace(), &bad, 1)), "{name} rehinted product row");
            // The evaluation consuming the forgery accepts a canonical value and rejects the alias.
            let e = &c.templates[te];
            let consumer = e.operations.iter().position(|&i| c.trace().ops[i].inputs[..4] == first.c0.c0.0.limbs[..]).unwrap();
            let valid = (0..c.counts[te]).filter(|&r| e.table.satisfies(&e.row(c.trace(), &bad, r))).count();
            assert_eq!(valid, c.counts[te] - usize::from(name == "alias"), "{name} evaluation rows");
            assert_eq!(e.table.satisfies(&e.row(c.trace(), &bad, consumer / e.pack)), name == "wrong");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("toom-fp6");
        std::fs::write(artifacts.path.join("toom-fp6-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("toom-fp6-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _, _, _) = build(7);
        let root = std::fs::read(artifacts.path.join("toom-fp6-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("toom-fp6-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _, _, _) = build(13);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!("TOOM_REGISTERED proof_bytes={} public_mutations={} m={} forged_producer_retained=true \
            root_rebuild=true coefficient_root_reject=true", saved.len(), public.len(), c.params.m);
    }

    #[test]
    fn cyclotomic_linear_packed_matrix_oracle() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::Field;
        // Squares per kind: three sum rows, two output rows, one ξ output row.
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [(1usize, 16usize), (85, 128), (86, 64), (255, 256), (256, 256), (257, 512), (257, 128)] {
            let builder = CircuitBuilder::new();
            let ctx = Context::new(&builder);
            let inputs = (0..count).map(|_| {
                let x = Fp12::input(&ctx);
                crate::pairing::cyclotomic_square(&ctx, &x);
                x
            }).collect::<Vec<_>>();
            let trace = builder.build();
            let mut w = trace.new_witness_filler();
            let m = -Fq::ONE;
            for (i, x) in inputs.iter().enumerate() {
                let i = i as u64;
                let (a, b, d) = (Fq2::new(-Fq::from(i + 1), Fq::from(i)), Fq2::new(m, Fq::from(3 * i)), Fq2::new(Fq::from(i * i), m));
                x.populate(&mut w, Fq12::new(Fq6::new(a, b, d), Fq6::new(d, a, b)));
            }
            trace.populate_wire_witness(&mut w);
            for (kind, per) in [(OpKind::CyclotomicSums, 3), (OpKind::CyclotomicOutputs, 2), (OpKind::CyclotomicOutputsXi, 1)] {
                let ids = trace.ops.iter().enumerate()
                    .filter_map(|(i, o)| (o.kind == kind).then_some(i)).collect::<Vec<_>>();
                assert_eq!(ids.len(), per * count);
                let t = Template::new(kind, ids.clone(), capacity);
                let rows = ids.len().div_ceil(t.pack);
                for row in 0..rows {
                    assert!(t.table.satisfies(&t.row(&trace, &w, row)));
                }
                let nu = capacity.ilog2() as usize;
                let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                    compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                    single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                    assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows], "one task covers every row");
                };
                compare(&w, false, 1);
                compare(&w, true, 2);
                // Supplied malformed outputs of the last operation reach Z/A/B unrepaired.
                let last = &trace.ops[*ids.last().unwrap()];
                let r0 = integer(&last.outputs[..4].iter().map(|&i| w[i]).collect::<Vec<_>>());
                let mut alias = w.clone();
                for (&wire, limb) in last.outputs[..4].iter().zip(crate::trace::limbs(r0 + integer(&BASE_MODULUS))) {
                    alias[wire] = limb;
                }
                let mut forged = vec![alias];
                for wire in [last.outputs[0], last.outputs[15]] {
                    let mut bad = w.clone();
                    bad[wire] ^= 1;
                    forged.push(bad);
                }
                for bad in &forged {
                    compare(bad, false, 2);
                    assert!(!t.table.satisfies(&t.row(&trace, bad, (ids.len() - 1) / t.pack)));
                }
                println!("CYCLOTOMIC_PACKED kind={kind:?} count={} pack={} rows={rows} capacity={capacity} scalar_ZAB=true \
                    single_task_ZAB=true supplied_bad_output_ZAB=true noncanonical_alias_ZAB=true \
                    poisoned_destinations=true", ids.len(), t.pack);
            }
        }
    }

    #[test]
    fn cyclotomic_square_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::Field;
        // Chained Granger–Scott squares of an unconstrained input; the relations
        // are exact for any canonical input, so no membership check is needed here.
        let build = |squares: usize| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let x = Fp12::input(&ctx);
            let mut values = vec![x.clone()];
            for _ in 0..squares {
                values.push(crate::pairing::cyclotomic_square(&ctx, values.last().unwrap()));
            }
            let expected = Fp12::input(&ctx);
            values.last().unwrap().assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), x, expected, values)
        };
        let (c, x, expected, values) = build(2);
        let kinds = [OpKind::CyclotomicSums, OpKind::CyclotomicOutputs, OpKind::CyclotomicOutputsXi];
        let at = |kind| c.templates.iter().position(|t| t.kind == kind).unwrap();
        assert_eq!(kinds.map(|k| c.counts[at(k)]), [6, 4, 2]);
        // A unitary element g^(q^6 - 1) times its q^2 Frobenius lies in the cyclotomic subgroup.
        let q = |a: u64, b: u64| Fq2::new(-Fq::from(a), Fq::from(b));
        let g = Fq12::new(Fq6::new(q(1, 2), q(3, 4), q(5, 6)), Fq6::new(q(7, 8), q(9, 10), q(11, 12)));
        let unitary = { let mut h = g; h.conjugate_in_place(); h * g.inverse().unwrap() };
        let xv = unitary.frobenius_map(2) * unitary;
        let w = c.populate_witness(|w| { x.populate(w, xv); expected.populate(w, xv.square().square()); });
        assert!(c.check(&w));
        assert_eq!(values[1].read(&w), xv.square());
        let public = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(c.trace(), &expanded, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: a locally valid row from another witness.
        let changed = c.populate_witness(|w| { x.populate(w, xv.square()); expected.populate(w, xv.square().square().square()); });
        for t in kinds.map(at) {
            let original = rows[t][0].clone();
            rows[t][0] = c.templates[t].row(c.trace(), &c.expanded_witness(&changed), 0);
            assert!(c.templates[t].table.satisfies(&rows[t][0]));
            assert!(!wiring_ok(&c, &rows, &public));
            rows[t][0] = original;
            assert!(wiring_ok(&c, &rows, &public));
        }
        // Forged producer outputs are retained; only descendants are rehinted.
        let first = &values[1].c0.c0.c0.0.limbs;
        let producer = c.trace().ops.iter().position(|o| o.outputs.starts_with(first)).unwrap();
        assert_eq!(c.trace().ops[producer].kind, OpKind::CyclotomicOutputs);
        let p = integer(&BASE_MODULUS);
        let r0 = integer(&first.iter().map(|&i| w[i]).collect::<Vec<_>>());
        let (to, ts) = (at(OpKind::CyclotomicOutputs), at(OpKind::CyclotomicSums));
        for (name, forged) in [("wrong", (&r0 + 1u32) % &p), ("alias", &r0 + &p)] {
            let mut bad = w.clone();
            for (&wire, limb) in first.iter().zip(crate::trace::limbs(forged)) {
                bad[wire] = limb;
            }
            let retained = bad[first[0]];
            let suffix = Trace { values: vec![], public: vec![], ops: c.trace().ops[producer + 1..].to_vec() };
            suffix.populate_wire_witness(&mut bad);
            assert_eq!(bad[first[0]], retained, "{name}: forgery retained");
            for (&wire, &value) in expected.wires().iter().zip(&values[2].wires()) { bad[wire] = bad[value]; }
            assert!(!c.check(&bad), "{name}");
            let bad = c.expanded_witness(&bad);
            let t = &c.templates[to];
            assert!(!t.table.satisfies(&t.row(c.trace(), &bad, 0)), "{name} producer row");
            for r in 1..c.counts[to] {
                // Rehinted rows hold; a direct consumer still rejects the non-canonical alias.
                let consumes = c.trace().ops[t.operations[r]].inputs.contains(&first[0]);
                assert_eq!(t.table.satisfies(&t.row(c.trace(), &bad, r)), !(consumes && name == "alias"), "{name} output row {r}");
            }
            // The sum row consuming the forgery accepts a canonical value and rejects the alias.
            let s = &c.templates[ts];
            let consumer = s.operations.iter().position(|&i| c.trace().ops[i].inputs[..4] == first[..]).unwrap();
            let valid = (0..c.counts[ts]).filter(|&r| s.table.satisfies(&s.row(c.trace(), &bad, r))).count();
            assert_eq!(valid, c.counts[ts] - usize::from(name == "alias"), "{name} sum rows");
            assert_eq!(s.table.satisfies(&s.row(c.trace(), &bad, consumer / s.pack)), name == "wrong");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("cyclotomic-square");
        std::fs::write(artifacts.path.join("cyclotomic-square-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("cyclotomic-square-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _) = build(2);
        let root = std::fs::read(artifacts.path.join("cyclotomic-square-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("cyclotomic-square-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _) = build(3);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!("CYCLOTOMIC_REGISTERED proof_bytes={} public_mutations={} m={} forged_producer_retained=true \
            root_rebuild=true shape_root_reject=true", saved.len(), public.len(), c.params.m);
    }

    struct SplitArtifacts { path: std::path::PathBuf }
    impl SplitArtifacts {
        fn new(name: &str) -> Self {
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("flock-{name}-{}-{stamp}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }
    impl Drop for SplitArtifacts {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.path); }
    }

    #[test]
    fn scalar_split_integer_and_registered_attacks() {
        use crate::trace::SCALAR_SPLIT_D;
        use num_bigint::BigUint as N;
        let d = N::from(SCALAR_SPLIT_D);
        let modulus = integer(&crate::SCALAR_MODULUS);
        assert!(d > (N::from(1u32) << 126usize));
        assert!(d < (N::from(1u32) << 127usize));
        assert!(modulus < (&d << 128usize));
        let limbs = |n: &N| { let mut v = n.to_u64_digits(); v.resize(4, 0); v };
        let table = WordTable::new(WordKind::ScalarSplit);
        assert_eq!((table.inputs, table.outputs), (4, 8));
        let check = |a: &N, q: &N, rem: &N| {
            let mut output = limbs(q); output.extend(limbs(rem));
            table.table.satisfies(&table.witness(&limbs(a), &output))
        };
        let mut values = vec![N::from(0u32), N::from(1u32), &d-1u32, d.clone(), &d+1u32,
            &modulus-1u32, N::from(1u32)<<253];
        for bit in 0usize..128 {
            let n: N = N::from(1u32) << bit;
            values.push(n.clone());
            assert_eq!(check(&n, &N::from(0u32), &n), n < d);
            let product = &n * &d;
            assert_eq!(check(&product, &n, &N::from(0u32)), product < modulus);
        }
        for a in values {
            let q = &a / &d; let rem = &a % &d;
            assert!(check(&a, &q, &rem));
            assert!(!check(&a, &(&q+1u32), &rem));
            assert!(!check(&a, &q, &(&rem+1u32)));
            if q != N::from(0u32) {
                assert!(!check(&a, &(&q-1u32), &(&rem+&d)), "same integer, nonunique remainder alias");
            }
        }
        assert!(!check(&modulus, &(&modulus / &d), &(&modulus % &d)), "Fr alias");
        assert!(!check(&d, &N::from(0u32), &d), "remainder d");
        assert!(!check(&N::from(0u32), &(N::from(1u32)<<128), &N::from(0u32)), "quotient high half");
        assert!(!check(&N::from(0u32), &N::from(0u32), &(N::from(1u32)<<128)), "remainder high half");
        let wrapped = &modulus + 7u32;
        assert!(!check(&N::from(7u32), &(&wrapped / &d), &(&wrapped % &d)), "Fr modular wrap");
        let max = (N::from(1u32)<<256)-1u32;
        assert!(!check(&N::from(0u32), &max, &max), "integer overflow");

        let b = CircuitBuilder::new();
        let input = BigUint::new_inout(&b, 4);
        let (q, rem) = input.scalar_split(&b);
        let expected = BigUint::new_inout(&b, 8);
        for (&a, &e) in q.limbs.iter().chain(&rem.limbs).zip(&expected.limbs) { b.assert_eq("split output", a, e); }
        let fixed = BigUint { limbs: vec![b.add_constant_64(7), b.add_constant_64(0), b.add_constant_64(0), b.add_constant_64(0)] };
        fixed.scalar_split(&b);
        // Linked arithmetic consumer gives an existing registered Fast proof geometry.
        PrimeField::new(&b, BASE_MODULUS).mul(&b, &input, &fixed);
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| {
            input.populate_limbs(w, &[7, 0, 0, 0]);
            expected.populate_limbs(w, &[0, 0, 0, 0, 7, 0, 0, 0]);
        });
        let public = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let index = c.templates.iter().position(|t| t.kind == OpKind::Word(WordKind::ScalarSplit)).unwrap();
        let t = &c.templates[index];
        assert_eq!(t.ports.len(), 12);
        compare_fill(t, c.trace(), &expanded, c.registry.nu());
        let rows_for = |w: &WitnessFiller| c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(c.trace(), w, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        let rows = rows_for(&expanded);
        assert!(wiring_ok(&c, &rows, &public));
        for &wire in q.limbs.iter().chain(&rem.limbs) {
            let mut bad = expanded.clone(); bad[wire] ^= 1;
            assert!(!t.table.satisfies(&t.row(c.trace(), &bad, 0)));
            compare_fill(t, c.trace(), &bad, c.registry.nu());
        }
        for bit in [64, 4*128+64, 8*128+64, t.table.one, t.table.r1cs.useful_bits] {
            let mut bad = rows[index][0].clone(); bad[bit] ^= true;
            assert!(!t.table.satisfies(&bad));
        }
        let mut changed = expanded.clone(); changed[input.limbs[0]] = 8;
        c.trace().populate_wire_witness(&mut changed);
        let mut transplanted = rows.clone(); transplanted[index][0] = t.row(c.trace(), &changed, 0);
        assert!(t.table.satisfies(&transplanted[index][0]));
        assert!(!wiring_ok(&c, &transplanted, &public));
        changed = expanded.clone(); changed[fixed.limbs[0]] = 8;
        c.trace().populate_wire_witness(&mut changed);
        assert!(!wiring_ok(&c, &rows_for(&changed), &public));
        let mut wrong_public = public.clone(); wrong_public[0] ^= 1;
        assert!(!wiring_ok(&c, &rows, &wrong_public));
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        assert!(!c.verify(&proof, &wrong_public));
        gt_wrong_context_rejections(&c, &proof, &public);
        let artifacts = SplitArtifacts::new("scalar-split");
        let path = artifacts.path.join("scalar-split-proof.bin");
        std::fs::write(&path, &proof).unwrap();
        assert!(c.verify(&std::fs::read(path).unwrap(), &public));
        // Force packed lanes and an incomplete final pack through actual Z/A/B generation.
        let packed_builder = CircuitBuilder::new();
        let mut packed_inputs = Vec::new();
        for _ in 0..65 {
            let a = BigUint::new_witness(&packed_builder, 4);
            a.scalar_split(&packed_builder);
            packed_inputs.push(a);
        }
        let packed_trace = packed_builder.build();
        let mut packed_w = packed_trace.new_witness_filler();
        for (i, a) in packed_inputs.iter().enumerate() { a.populate_limbs(&mut packed_w, &[i as u64, 0, 0, 0]); }
        packed_trace.populate_wire_witness(&mut packed_w);
        let packed = Template::new(OpKind::Word(WordKind::ScalarSplit), (0..65).collect(), 16);
        assert_eq!(packed.pack, 8);
        compare_fill(&packed, &packed_trace, &packed_w, 4);
        println!("SCALAR_SPLIT integer_boundaries=true all128=true alias_wrap_highhalf=reject actual_AB_poison=true packed8_incomplete=true copy_fixed_public_root=reject proof_reload=true");
    }

    #[test]
    fn fill_without_stripe_and_direct_q_lincheck_match_stripe() {
        use crate::extension::{Context, Element, Fp6};
        use ark_bn254::{Fq, Fq2, Fq6};
        use flock_core::{
            challenger::Challenger,
            lincheck::{
                LincheckCircuit, LincheckGrinding, QuirkyPoint, SkipPoint, UnionLincheckSlot,
                prove_union_capture_z_vec_with_grinding, union_bitbank_fold,
            },
            zerocheck::K_SKIP,
        };

        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let fq = PrimeField::new(&b, BASE_MODULUS);
        let x_fp6 = Fp6::input(&ctx);
        let y_fp6 = Fp6::input(&ctx);
        let prod = x_fp6.mul(&ctx, &y_fp6);
        let nr = prod.c0.nonresidue(&ctx);
        let _ = fq.mul(&b, &nr.c0.0, &nr.c1.0);
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| {
            x_fp6.populate(
                w,
                Fq6::new(
                    Fq2::new(Fq::from(3u64), Fq::from(5u64)),
                    Fq2::new(Fq::from(7u64), Fq::from(11u64)),
                    Fq2::new(Fq::from(13u64), Fq::from(17u64)),
                ),
            );
            y_fp6.populate(
                w,
                Fq6::new(
                    Fq2::new(Fq::from(19u64), Fq::from(23u64)),
                    Fq2::new(Fq::from(29u64), Fq::from(31u64)),
                    Fq2::new(Fq::from(37u64), Fq::from(41u64)),
                ),
            );
        });
        let expanded = c.expanded_witness(&w);
        let union = UnionInstance::new(&c.registry, c.counts.clone());
        let nu = c.registry.nu();
        let poison = F128::new(0xdeadbeefcafebabe, 0x0123456789abcdef);

        let mut z_with = vec![poison; union.packed_len()];
        let mut a_with = z_with.clone();
        let mut b_with = z_with.clone();
        let mut stripes = Vec::new();
        for (t, dst) in c
            .templates
            .iter()
            .zip(union.slot_dests(&mut z_with, &mut a_with, &mut b_with, true, true))
        {
            stripes.push(t.fill(c.trace(), &expanded, nu, dst));
        }

        let mut z_no = vec![poison; union.packed_len()];
        let mut a_no = z_no.clone();
        let mut b_no = z_no.clone();
        for (t, dst) in c
            .templates
            .iter()
            .zip(union.slot_dests(&mut z_no, &mut a_no, &mut b_no, true, true))
        {
            t.fill_without_stripe(Some(c.trace()), &expanded, nu, dst);
        }
        assert_eq!(z_no, z_with, "z buffer must be bit-identical without stripe");
        assert_eq!(a_no, a_with, "a buffer must be bit-identical without stripe");
        assert_eq!(b_no, b_with, "b buffer must be bit-identical without stripe");

        let q = union.compact_witness_unchecked(&z_no);
        let circuits: Vec<&dyn LincheckCircuit> = c
            .templates
            .iter()
            .map(|t| t.table.r1cs.csc_lincheck_circuit() as &dyn LincheckCircuit)
            .collect();
        let lc_slots: Vec<UnionLincheckSlot<'_>> = stripes
            .iter()
            .zip(&circuits)
            .map(|(s, &circuit)| UnionLincheckSlot {
                z_lincheck: s,
                circuit,
            })
            .collect();

        let mut ch_pt = FsChallenger::new(b"witgen-opt-direct-q-point");
        let col_vars = union.m_bool() - nu;
        let x_ab = QuirkyPoint {
            z_skip: SkipPoint::Phi8(ch_pt.sample_f128()),
            x_inner_rest: (0..col_vars - K_SKIP).map(|_| ch_pt.sample_f128()).collect(),
            x_outer: (0..nu).map(|_| ch_pt.sample_f128()).collect(),
        };
        let z_vec_stripe = union_bitbank_fold(&union, &lc_slots, &x_ab.x_outer);
        let z_vec_q = UnionLincheckSlot::bitbank_fold_from_dense_q(&union, &q, &x_ab.x_outer);
        let z_vec_z = UnionLincheckSlot::bitbank_fold_from_padded_z(&union, &z_no, &x_ab.x_outer);
        assert_eq!(z_vec_q, z_vec_stripe, "dense q bitbank fold must match stripe bit-for-bit");
        assert_eq!(z_vec_z, z_vec_stripe, "padded z bitbank fold must match stripe bit-for-bit");

        let mut ch1 = FsChallenger::new(DOMAIN);
        let (p1, cl1, g1) = prove_union_capture_z_vec_with_grinding(
            &union,
            &lc_slots,
            &x_ab,
            LincheckGrinding::per_challenge_128(),
            &mut ch1,
        );
        let mut ch2 = FsChallenger::new(DOMAIN);
        let (p2, cl2, g2) = UnionLincheckSlot::prove_union_from_dense_q_with_grinding(
            &union,
            &circuits,
            &q,
            &x_ab,
            LincheckGrinding::per_challenge_128(),
            &mut ch2,
        );
        assert_eq!(p1, p2);
        assert_eq!(cl1, cl2);
        assert_eq!(g1, g2);
        assert_eq!(ch1.sample_f128(), ch2.sample_f128());
    }

    #[test]
    fn select16_packed_matrix_oracle() {
        use crate::trace::BigUint;
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [(1usize, 16usize), (255, 256), (256, 256), (257, 512), (257, 128)] {
            let builder = CircuitBuilder::new();
            let mut sels = Vec::with_capacity(count);
            let mut tables = Vec::with_capacity(count);
            for _ in 0..count {
                let s = BigUint::new_witness(&builder, 4);
                let entries: [BigUint; 16] = std::array::from_fn(|_| BigUint::new_witness(&builder, 4));
                let refs: [&BigUint; 16] = std::array::from_fn(|i| &entries[i]);
                builder.select16(s.limbs.clone().try_into().unwrap(), &refs);
                sels.push(s);
                tables.push(entries);
            }
            let trace = builder.build();
            let mut seed = 0xa076_1d64_78bd_642fu64 ^ (count as u64);
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut w = trace.new_witness_filler();
            for i in 0..count {
                let idx = i % 16;
                let s_vals: [u64; 4] = std::array::from_fn(|k| {
                    (next() & ((1u64 << 63) - 1)) | (((idx as u64 >> k) & 1) << 63)
                });
                sels[i].populate_limbs(&mut w, &s_vals);
                for entry in &tables[i] {
                    let limbs: [u64; 4] = std::array::from_fn(|_| next());
                    entry.populate_limbs(&mut w, &limbs);
                }
            }
            trace.populate_wire_witness(&mut w);
            let ids: Vec<usize> = trace
                .ops
                .iter()
                .enumerate()
                .filter_map(|(i, o)| (o.kind == OpKind::Select16).then_some(i))
                .collect();
            assert_eq!(ids.len(), count);
            let t = Template::new(OpKind::Select16, ids.clone(), capacity);
            let rows = ids.len().div_ceil(t.pack);
            for row in 0..rows {
                assert!(t.table.satisfies(&t.row(&trace, &w, row)));
            }
            let nu = capacity.ilog2() as usize;
            let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows]);
            };
            compare(&w, false, 1);
            compare(&w, true, 2);
            // Forged output of the last operation reaches Z/A/B unrepaired and fails the row.
            let last = &trace.ops[*ids.last().unwrap()];
            for &wire in &[last.outputs[0], last.outputs[3]] {
                let mut bad = w.clone();
                bad[wire] ^= 1u64 << 63;
                compare(&bad, false, 2);
                assert!(!t.table.satisfies(&t.row(&trace, &bad, (ids.len() - 1) / t.pack)));
            }
            println!(
                "SELECT16_PACKED count={count} pack={} rows={rows} capacity={capacity} scalar_ZAB=true single_task_ZAB=true forged_output_ZAB=true",
                t.pack
            );
        }
    }

    #[test]
    fn select16_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp2};
        use crate::trace::BigUint;
        use ark_bn254::{Fq, Fq2};
        // Chained 16-way Fp2 selects followed by an Fp2 product (giving registered m=22 Fast geometry).
        let build = |stages: usize| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let mut stage_sels = Vec::with_capacity(stages);
            let mut stage_entries = Vec::with_capacity(stages);
            let mut outputs: Vec<Fp2> = Vec::with_capacity(stages);
            for s_idx in 0..stages {
                let sel = BigUint::new_inout(&b, 4);
                let mut entries: [Fp2; 16] = std::array::from_fn(|_| Fp2::witness(&ctx));
                if s_idx > 0 {
                    entries[11] = outputs[s_idx - 1].clone();
                }
                let out = Fp2::select16(&ctx, sel.limbs.clone().try_into().unwrap(), &entries);
                stage_sels.push(sel);
                stage_entries.push(entries);
                outputs.push(out);
            }
            let prod = outputs.last().unwrap().mul(&ctx, &Fp2::constant(&ctx, Fq2::new(Fq::from(3u64), Fq::from(5u64))));
            let expected = Fp2::input(&ctx);
            prod.assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), stage_sels, stage_entries, outputs, prod, expected)
        };
        let (c, sels, entries, outputs, prod, expected) = build(2);
        let ts = c.templates.iter().position(|t| t.kind == OpKind::Select16).unwrap();
        assert_eq!(c.counts[ts], 4);
        let factor = Fq2::new(Fq::from(3u64), Fq::from(5u64));
        let entry_val = |stage: usize, m: usize, salt: u64| {
            let base = salt * 1000 + (stage as u64) * 100 + (m as u64) + 1;
            Fq2::new(Fq::from(base), Fq::from(base * 7 + 3))
        };
        let fill_case = |idx0: usize, idx1: usize, salt: u64| {
            c.populate_witness(|w| {
                for (stage, idx) in [(0usize, idx0), (1usize, idx1)] {
                    let sv: [u64; 4] = std::array::from_fn(|k| {
                        (salt.wrapping_add((stage * 17 + k) as u64)) & ((1u64 << 63) - 1)
                            | (((idx as u64 >> k) & 1) << 63)
                    });
                    sels[stage].populate_limbs(w, &sv);
                    for (m, e) in entries[stage].iter().enumerate() {
                        if stage == 1 && m == 11 {
                            continue;
                        }
                        e.populate(w, entry_val(stage, m, salt));
                    }
                }
                let final_sel = if idx1 == 11 {
                    entry_val(0, idx0, salt)
                } else {
                    entry_val(1, idx1, salt)
                };
                expected.populate(w, final_sel * factor);
            })
        };
        let w = fill_case(6, 11, 1);
        assert!(c.check(&w));
        let public: Vec<u64> = c.trace().public.iter().map(|&i| w[i]).collect();
        let expanded = c.expanded_witness(&w);
        let mut rows: Vec<Vec<Vec<bool>>> = c
            .templates
            .iter()
            .map(|t| {
                (0..t.operations.len().div_ceil(t.pack))
                    .map(|r| t.row(c.trace(), &expanded, r))
                    .collect()
            })
            .collect();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: locally valid Select16 row from another witness fails wiring.
        let other = fill_case(3, 11, 2);
        let orig = rows[ts][0].clone();
        rows[ts][0] = c.templates[ts].row(c.trace(), &c.expanded_witness(&other), 0);
        assert!(c.templates[ts].table.satisfies(&rows[ts][0]));
        assert!(!wiring_ok(&c, &rows, &public));
        rows[ts][0] = orig;
        assert!(wiring_ok(&c, &rows, &public));
        // Forged stage-1 output retained while stage-2 descendant and Fp2Mul are rehinted.
        let stage0_c0 = &outputs[0].c0.0.limbs;
        let producer = c
            .trace()
            .ops
            .iter()
            .position(|o| o.outputs == *stage0_c0)
            .unwrap();
        assert_eq!(c.trace().ops[producer].kind, OpKind::Select16);
        let mut bad = w.clone();
        bad[stage0_c0[0]] ^= 1;
        let retained = bad[stage0_c0[0]];
        let suffix = Trace {
            values: vec![],
            public: vec![],
            ops: c.trace().ops[producer + 1..].to_vec(),
        };
        suffix.populate_wire_witness(&mut bad);
        assert_eq!(bad[stage0_c0[0]], retained, "forged stage-1 output must stay retained");
        for (&ew, &pw) in expected.wires().iter().zip(&prod.wires()) {
            bad[ew] = bad[pw];
        }
        assert!(!c.check(&bad));
        let bad_exp = c.expanded_witness(&bad);
        assert!(!c.templates[ts].table.satisfies(&c.templates[ts].row(c.trace(), &bad_exp, 0)));
        for r in 1..c.counts[ts] {
            assert!(c.templates[ts].table.satisfies(&c.templates[ts].row(c.trace(), &bad_exp, r)));
        }
        // Registered proof save, reload on rebuilt root, public/proof/shape mutations.
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("select16");
        std::fs::write(artifacts.path.join("select16-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("select16-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _, _, _) = build(2);
        let root = std::fs::read(artifacts.path.join("select16-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("select16-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad_pub = public.clone();
            bad_pub[i] ^= 1u64 << 63;
            assert!(!c.verify(&saved, &bad_pub), "selector/output mutation {i}");
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _, _, _) = build(3);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!(
            "SELECT16_REGISTERED proof_bytes={} public_mutations={} m={} forged_retained=true root_rebuild=true shape_reject=true",
            saved.len(),
            public.len(),
            c.params.m
        );
    }

    #[test]
    fn streaming_prove_matches_non_streaming_byte_identical() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};

        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let fq = PrimeField::new(&b, BASE_MODULUS);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        // > 256 Fp2Muls so nu >= 8 (and exercises both full & partial tiles + Blake3 hash!).
        let x0 = Fp2::input(&ctx);
        let y0 = Fp2::input(&ctx);
        let mut acc = x0.mul(&ctx, &y0);
        xs.push(x0);
        ys.push(y0);
        for _ in 0..260 {
            let xi = Fp2::input(&ctx);
            acc = acc.mul(&ctx, &xi);
            xs.push(xi);
        }
        let inv = fq.inverse(&b, &acc.c0.0);
        let _ = transcript::xof(&b, &inv.limbs[..2], 2);
        let trace_compact = b.build();
        let geometry = Geometry::for_trace(&trace_compact);

        let b2 = CircuitBuilder::new();
        let ctx2 = Context::new(&b2);
        let fq2 = PrimeField::new(&b2, BASE_MODULUS);
        let mut xs2 = Vec::new();
        let x0_2 = Fp2::input(&ctx2);
        let y0_2 = Fp2::input(&ctx2);
        let mut acc2 = x0_2.mul(&ctx2, &y0_2);
        xs2.push(x0_2);
        for _ in 0..260 {
            let xi = Fp2::input(&ctx2);
            acc2 = acc2.mul(&ctx2, &xi);
            xs2.push(xi);
        }
        let inv2 = fq2.inverse(&b2, &acc2.c0.0);
        let _ = transcript::xof(&b2, &inv2.limbs[..2], 2);
        let c = CompiledTrace::new(b2.build());
        assert!(c.registry.nu() >= 8, "expected nu >= 8, got {}", c.registry.nu());

        let w = c.populate_witness(|w| {
            xs[0].populate(w, Fq2::new(Fq::from(3u64), Fq::from(5u64)));
            ys[0].populate(w, Fq2::new(Fq::from(7u64), Fq::from(11u64)));
            for (i, xi) in xs.iter().enumerate().skip(1) {
                xi.populate(w, Fq2::new(Fq::from((i * 2 + 1) as u64), Fq::from((i * 3 + 2) as u64)));
            }
        });

        let variable = c.trace().public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let public = c.public(&variable);
        let expanded = c.expanded_witness(&w);
        let union = UnionInstance::new(&c.registry, c.counts.clone());
        let nu = c.registry.nu();

        // Non-streaming oracle
        let trace_ref = c.trace();
        let inputs = c
            .templates
            .iter()
            .map(|t| {
                let expanded = &expanded;
                UnionSlotProverInput::in_place(
                    move |dst| {
                        t.fill_without_stripe(Some(trace_ref), expanded, nu, dst);
                        Vec::new()
                    },
                    t.table.r1cs.csc_lincheck_circuit(),
                )
            })
            .collect();
        let (proof_ref, commit_ref, _) = prove_fast_ligerito_union_circuit(
            &union,
            &c.circuit,
            &public,
            &c.params,
            inputs,
            vec![],
            &mut FsChallenger::new(DOMAIN),
        );
        let bytes_ref = bincode::serialize(&(proof_ref, commit_ref)).unwrap();

        // Streaming (production prove path) via both CompiledTrace::new and new_with_geometry.
        let bytes_got = c.prove(&w);
        assert_eq!(bytes_got, bytes_ref, "streaming prove must be byte-identical to non-streaming");
        assert!(c.verify(&bytes_got, &variable));

        let c_compact = CompiledTrace::new_with_geometry(trace_compact, &geometry);
        let bytes_compact = c_compact.prove(&w);
        assert_eq!(
            bytes_compact, bytes_ref,
            "new_with_geometry streaming prove at nu >= 8 must be byte-identical to non-streaming"
        );
        assert!(c_compact.verify(&bytes_compact, &variable));
    }

    #[test]
    fn compiled_trace_new_with_geometry_drops_bloat_and_proves_byte_identical() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};

        let make = || {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let fq = PrimeField::new(&b, BASE_MODULUS);
            let mut xs = Vec::new();
            for _ in 0..10 {
                xs.push(Fp2::input(&ctx));
            }
            let y0 = Fp2::input(&ctx);
            let mut acc = xs[0].mul(&ctx, &y0);
            for x in &xs[1..] {
                acc = acc.mul(&ctx, x);
            }
            let inv = fq.inverse(&b, &acc.c0.0);
            let _ = transcript::xof(&b, &inv.limbs[..2], 2);
            (b.build(), xs, y0)
        };

        let (trace_full, xs, y0) = make();
        let c_full = CompiledTrace::new(trace_full);
        let w = c_full.populate_witness(|w| {
            xs[0].populate(w, Fq2::new(Fq::from(3u64), Fq::from(5u64)));
            y0.populate(w, Fq2::new(Fq::from(7u64), Fq::from(11u64)));
            for (i, xi) in xs.iter().enumerate().skip(1) {
                xi.populate(
                    w,
                    Fq2::new(Fq::from((i * 2 + 1) as u64), Fq::from((i * 3 + 2) as u64)),
                );
            }
        });
        let variable = c_full
            .trace()
            .public
            .iter()
            .map(|&i| w[i])
            .collect::<Vec<_>>();
        let bytes_full = c_full.prove(&w);

        let (trace_compact, _, _) = make();
        let geometry = Geometry::for_trace(&trace_compact);
        let c_compact = CompiledTrace::new_with_geometry(trace_compact, &geometry);
        assert!(c_compact.check_data.is_none());
        assert!(
            c_compact
                .templates
                .iter()
                .all(|t| t.operations.is_empty() && t.table.gates.is_empty())
        );
        let bytes_compact = c_compact.prove(&w);
        assert_eq!(bytes_compact, bytes_full);
        assert!(c_compact.verify(&bytes_compact, &variable));
    }

    #[test]
    fn frobenius_packed_and_registered_proof() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::Field;

        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let x = Fp12::input(&ctx);
        let mut outs = Vec::new();
        let mut cur = x.clone();
        for p in [1usize, 2, 3, 4] {
            cur = cur.frobenius(&ctx, p);
            outs.push(cur.clone());
        }
        // Emit extra Frobenius ops (> 16) to exercise pack > 1 and valid Fast geometry.
        let mut extra = x.clone();
        for _ in 0..20 {
            extra = extra.frobenius(&ctx, 1).frobenius(&ctx, 2);
        }
        let expected = Fp12::input(&ctx);
        extra.assert_equal(&ctx, &expected);

        let trace = b.build();
        let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
        let val = Fq12::new(
            Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
            Fq6::new(q(17, 19), q(23, 29), q(31, 37)),
        );
        let mut exp_val = val;
        for _ in 0..20 {
            exp_val = exp_val.frobenius_map(1).frobenius_map(2);
        }

        // Packed Template oracle (pack > 1) for both FpMulConst and Fp2Frobenius, including forged outputs.
        let mut w_raw = trace.new_witness_filler();
        x.populate(&mut w_raw, val);
        expected.populate(&mut w_raw, exp_val);
        trace.populate_wire_witness(&mut w_raw);
        for kind in [
            OpKind::FpMulConst(FrobFpId::Fp6C1_2),
            OpKind::Fp2Frobenius(FrobFp2Id::Fp6C1_1),
            OpKind::Fp2Frobenius(FrobFp2Id::Fp12C1_1),
        ] {
            let ids: Vec<usize> = trace
                .ops
                .iter()
                .enumerate()
                .filter_map(|(i, o)| (o.kind == kind).then_some(i))
                .collect();
            assert!(ids.len() > 16, "{kind:?} count={}", ids.len());
            let t = Template::new(kind, ids.clone(), 16);
            assert!(t.pack >= 2);
            compare_fill(&t, &trace, &w_raw, 4);
            let mut bad = w_raw.clone();
            bad[trace.ops[ids[0]].outputs[0]] ^= 1;
            compare_fill(&t, &trace, &bad, 4);
            assert!(!t.table.satisfies(&t.row(&trace, &bad, 0)));
        }

        // Full CompiledTrace check / prove / verify.
        let c = CompiledTrace::new(trace);
        let w = c.populate_witness(|w| {
            x.populate(w, val);
            expected.populate(w, exp_val);
        });
        assert!(c.check(&w));
        let expanded = c.expanded_witness(&w);
        for t in &c.templates {
            compare_fill(t, c.trace(), &expanded, c.registry.nu());
        }
        let public: Vec<u64> = c.trace().public.iter().map(|&i| w[i]).collect();
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let mut bad_pub = public.clone();
        bad_pub[0] ^= 1;
        assert!(!c.verify(&proof, &bad_pub));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_pack_with_precomputed_ab_matches_cpu_bit_exact() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};

        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let a = Fp2::input(&ctx);
        let mut cur = a.clone();
        // 5,000 Fp2Mul ops => n_t = 5,000 >= 4,096 and word_len >= 65,536, exercising FLOCK_PACK_GPU
        // with WRITE_AB=true alongside FLOCK_PACK_HOST_WORDS (small tables + Blake3 if present).
        for _ in 0..5_000 {
            cur = cur.mul(&ctx, &a);
        }
        let expected = Fp2::input(&ctx);
        cur.assert_equal(&ctx, &expected);

        let trace = b.build();
        let a_val = Fq2::new(Fq::from(7u64), Fq::from(13u64));
        let mut exp_val = a_val;
        for _ in 0..5_000 {
            exp_val *= a_val;
        }
        let c = CompiledTrace::new(trace);
        let has_gpu_pack_table = c
            .templates
            .iter()
            .zip(c.counts.iter())
            .any(|(tmpl, &n_t)| {
                let used = tmpl.table.r1cs.useful_bits.div_ceil(128);
                !matches!(tmpl.source, Source::Hash)
                    && matches!(tmpl.program.tape, ProgramTape::Compact { .. })
                    && n_t >= 4096
                    && used * n_t >= 65_536
            });
        assert!(has_gpu_pack_table, "test circuit must trigger FLOCK_PACK_GPU");

        let w = c.populate_witness(|w| {
            a.populate(w, a_val);
            expected.populate(w, exp_val);
        });
        assert!(c.check(&w));
        let public: Vec<u64> = c.trace().public.iter().map(|&i| w[i]).collect();
        let pub_words = c.public(&public);
        let expanded = c.expanded_witness(&w);
        let union = UnionInstance::new(&c.registry, c.counts.clone());
        let nu = c.registry.nu();
        let trace_ref = c.trace();
        let inputs = c
            .templates
            .iter()
            .map(|t| {
                let expanded = &expanded;
                UnionSlotProverInput::in_place(
                    move |dst| {
                        t.fill_without_stripe(Some(trace_ref), expanded, nu, dst);
                        Vec::new()
                    },
                    t.table.r1cs.csc_lincheck_circuit(),
                )
            })
            .collect();
        let (proof_ref, commit_ref, _) = prove_fast_ligerito_union_circuit(
            &union,
            &c.circuit,
            &pub_words,
            &c.params,
            inputs,
            vec![],
            &mut FsChallenger::new(DOMAIN),
        );
        let proof_cpu = bincode::serialize(&(proof_ref, commit_ref)).unwrap();

        let proof_gpu = c.prove(&w);
        assert_eq!(
            proof_gpu, proof_cpu,
            "GPU pack + precomputed AB proof must match CPU proof bit-for-bit"
        );
        assert!(c.verify(&proof_gpu, &public));
    }
}
