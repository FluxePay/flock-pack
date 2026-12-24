#![allow(dead_code)]
//! Fast parallel word-level per-row bit-packed GPU input staging (`stage_gpu_input_bits`).
//!
//! Kept outside `#[cfg(feature = "gpu")]` so CPU unit tests and benchmarks continuously verify
//! 100% bit-exact parity against the scalar reference bit-packer without requiring a GPU.

use rayon::prelude::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSliceMut};

use crate::{
    circuit::{PqTrace, TableKind},
    tables::{
        F128LiftEvalTable, FastBoolTernary64Table, Fp64CrtReduceTable, Fp64Ext2FoldTable,
        Fp64Ext2MulTable, Fp64Ext2SlotDotTable, Fp64ModAddSub2Table, Fp64ModAddSubTable,
        Fp64Mul2Table, Fp64PseudoMersenneMulTable, Fp64SlotDotTable, Fp64SmallCrtChunkTable,
        Fp64TailDotTable, GateProgram, GolombStepTable, LiftCoeffCheck32Table, NO_REG_WIDE,
        SMALL_CRT_M, SMALL_CRT_NUM_ODD, SMALL_CRT_ODD_BITS, SMALL_CRT_POW2_BITS, SMALL_CRT_Q_BITS,
        SMALL_CRT_TOTAL_ODD_BITS, SparseToDense64Table, TernaryFsDeriveTable, Word64CheckTable,
    },
};

#[inline(always)]
fn write_bits_u64_contig(r0: usize, nbits: usize, val: u64, row_bits: &mut [u32]) {
    let v = if nbits >= 64 {
        val
    } else {
        val & ((1u64 << nbits) - 1)
    };
    if v == 0 {
        return;
    }
    let word = r0 >> 5;
    let shift = r0 & 31;
    if shift == 0 {
        row_bits[word] |= v as u32;
        if nbits > 32 {
            row_bits[word + 1] |= (v >> 32) as u32;
        }
    } else {
        row_bits[word] |= (v as u32) << shift;
        if nbits + shift > 32 {
            let hi = v >> (32 - shift);
            row_bits[word + 1] |= hi as u32;
            if nbits + shift > 64 {
                row_bits[word + 2] |= (hi >> 32) as u32;
            }
        }
    }
}

/// Fast O(1)-checked word-level bit staging for a `u64` field.
///
/// Since `GateProgram::new` assigns `input_regs` strictly monotonically by `+1` across `Gate::Input`
/// gates, `input_regs[gate_base] != NO_REG_WIDE && input_regs[gate_base + nbits - 1] == r0 + nbits - 1`
/// holds if and only if every gate in `[gate_base .. gate_base + nbits)` is a contiguous input reg.
#[inline(always)]
fn stage_u64_bits(
    program: &GateProgram,
    gate_base: usize,
    nbits: usize,
    val: u64,
    row_bits: &mut [u32],
) {
    if nbits == 0 || val == 0 {
        return;
    }
    let r0 = program.input_regs[gate_base];
    let r_last = program.input_regs[gate_base + nbits - 1];
    if r0 != NO_REG_WIDE && r_last == r0.wrapping_add((nbits - 1) as u32) {
        write_bits_u64_contig(r0 as usize, nbits, val, row_bits);
        return;
    }
    let mut v = if nbits >= 64 {
        val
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
    if nbits == 0 || val == 0 {
        return;
    }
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
fn stage_bytes_bits(program: &GateProgram, gate_base: usize, bytes: &[u8], row_bits: &mut [u32]) {
    let mut off = 0usize;
    let len = bytes.len();
    while off + 8 <= len {
        let word = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        stage_u64_bits(program, gate_base + off * 8, 64, word, row_bits);
        off += 8;
    }
    if off < len {
        let rem = len - off;
        let mut buf = [0u8; 8];
        buf[..rem].copy_from_slice(&bytes[off..]);
        let word = u64::from_le_bytes(buf);
        stage_u64_bits(program, gate_base + off * 8, rem * 8, word, row_bits);
    }
}

#[inline(always)]
fn is_contig_range(prog: &GateProgram, gate_base: usize, nbits: usize, expected_reg0: u32) -> bool {
    prog.input_regs[gate_base] == expected_reg0
        && prog.input_regs[gate_base + nbits - 1] == expected_reg0 + (nbits as u32) - 1
}

/// Zero-fill-free sequential bit-stream writer for contiguous `GateProgram` input layouts.
struct BitStreamWriter<'a> {
    dst: &'a mut [u32],
    pos: usize,
    buf: u64,
    filled: u32, // invariant: filled < 32 and buf < (1u64 << filled)
}

impl<'a> BitStreamWriter<'a> {
    #[inline(always)]
    fn new(dst: &'a mut [u32]) -> Self {
        Self {
            dst,
            pos: 0,
            buf: 0,
            filled: 0,
        }
    }

    #[inline(always)]
    fn from_prefix(dst: &'a mut [u32], pos: usize, buf: u64, filled: u32) -> Self {
        Self {
            dst,
            pos,
            buf,
            filled,
        }
    }

    #[inline(always)]
    fn push_bits(&mut self, v: u64, k: u32) {
        let masked = if k >= 32 {
            v & 0xFFFF_FFFF
        } else {
            v & ((1u64 << k) - 1)
        };
        self.buf |= masked << self.filled;
        self.filled += k;
        if self.filled >= 32 {
            self.dst[self.pos] = self.buf as u32;
            self.pos += 1;
            self.buf >>= 32;
            self.filled -= 32;
        }
    }

    #[inline(always)]
    fn push_u64(&mut self, v: u64) {
        if self.filled == 0 {
            self.dst[self.pos] = v as u32;
            self.dst[self.pos + 1] = (v >> 32) as u32;
            self.pos += 2;
        } else {
            let lo = self.buf | (v << self.filled);
            self.dst[self.pos] = lo as u32;
            self.dst[self.pos + 1] = (lo >> 32) as u32;
            self.pos += 2;
            self.buf = v >> (64 - self.filled);
        }
    }

    #[inline(always)]
    fn push_u128(&mut self, v: u128) {
        self.push_u64(v as u64);
        self.push_u64((v >> 64) as u64);
    }

    #[inline(always)]
    fn push_u127(&mut self, v: u128) {
        self.push_u64(v as u64);
        let hi63 = ((v >> 64) as u64) & 0x7FFF_FFFF_FFFF_FFFF;
        let lo = self.buf | (hi63 << self.filled);
        self.dst[self.pos] = lo as u32;
        self.pos += 1;
        if self.filled == 0 {
            self.buf = hi63 >> 32;
            self.filled = 31;
        } else {
            self.dst[self.pos] = (lo >> 32) as u32;
            self.pos += 1;
            self.buf = hi63 >> (64 - self.filled);
            self.filled -= 1;
        }
    }

    #[inline(always)]
    fn finish(self) {
        if self.filled > 0 {
            self.dst[self.pos] = self.buf as u32;
            debug_assert_eq!(self.pos + 1, self.dst.len());
        } else {
            debug_assert_eq!(self.pos, self.dst.len());
        }
    }
}

fn is_ext2_slot_dot_stream_layout(prog: &GateProgram, one_gate: usize) -> bool {
    if prog.num_input_regs != 32_675 {
        return false;
    }
    let mut reg = 0u32;
    let mut check = |gate_base: usize, nbits: usize| -> bool {
        let ok = is_contig_range(prog, gate_base, nbits, reg);
        reg += nbits as u32;
        ok
    };
    for j in 0..SMALL_CRT_M {
        if !check((Fp64Ext2SlotDotTable::X0_CRT_ODD_START + j) * 128, SMALL_CRT_TOTAL_ODD_BITS) {
            return false;
        }
    }
    for j in 0..SMALL_CRT_M {
        if !check((Fp64Ext2SlotDotTable::X1_CRT_ODD_START + j) * 128, SMALL_CRT_TOTAL_ODD_BITS) {
            return false;
        }
    }
    for g in 0..4 {
        if !check((Fp64Ext2SlotDotTable::X0_MOD16_START + g) * 128, 128) {
            return false;
        }
    }
    for g in 0..4 {
        if !check((Fp64Ext2SlotDotTable::X1_MOD16_START + g) * 128, 128) {
            return false;
        }
    }
    for c in 0..2 {
        if !check((Fp64Ext2SlotDotTable::BX_ODD_START + c) * 128, SMALL_CRT_TOTAL_ODD_BITS) {
            return false;
        }
    }
    for c in 0..2 {
        if !check((Fp64Ext2SlotDotTable::BX_POW2_START + c) * 128, 16) {
            return false;
        }
    }
    for r in 0..4 {
        for j in 0..SMALL_CRT_M {
            if !check(
                (Fp64Ext2SlotDotTable::W_CRT_ODD_START + r * SMALL_CRT_M + j) * 128,
                SMALL_CRT_TOTAL_ODD_BITS,
            ) {
                return false;
            }
        }
    }
    for r in 0..4 {
        for g in 0..4 {
            if !check((Fp64Ext2SlotDotTable::W_MOD16_START + r * 4 + g) * 128, 128) {
                return false;
            }
        }
    }
    for r in 0..4 {
        if !check((Fp64Ext2SlotDotTable::BW_ODD_START + r) * 128, SMALL_CRT_TOTAL_ODD_BITS) {
            return false;
        }
    }
    if !check(Fp64Ext2SlotDotTable::BW_POW2_WORD * 128, 64) {
        return false;
    }
    for l in 0..8 {
        if !check((Fp64Ext2SlotDotTable::ACC_IN_ODD_START + l) * 128, SMALL_CRT_TOTAL_ODD_BITS) {
            return false;
        }
    }
    if !check(Fp64Ext2SlotDotTable::ACC_IN_POW2_WORD * 128, 128) {
        return false;
    }
    for l in 0..8 {
        if !check((Fp64Ext2SlotDotTable::ACC_OUT_ODD_START + l) * 128, SMALL_CRT_TOTAL_ODD_BITS) {
            return false;
        }
    }
    if !check(Fp64Ext2SlotDotTable::ACC_OUT_POW2_WORD * 128, 128) {
        return false;
    }
    if !check(Fp64Ext2SlotDotTable::ADVICE_BIT, 8 * Fp64Ext2SlotDotTable::Q_BITS_PER_LANE) {
        return false;
    }
    prog.input_regs[one_gate] == reg && reg + 1 == 32_675
}

/// Stage per-row bit-packed input registers (`n_t * prog.num_input_regs.div_ceil(32)` `u32`s)
/// in parallel for direct GPU `GateProgram` execution (`gpu_pack.cuh`).
///
/// Sets `one_reg = prog.input_regs[one_gate]` and every input register bit for all non-Blake3
/// tables identically to `stage_const_one` + `stage_rows_for_kind` in `backend.rs`.
pub(crate) fn stage_gpu_input_bits(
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
    // Scale parallelism by total staged words (`n_t * input_u32s`) rather than row count alone
    // so wide-row tables (`Fp64SlotDot`, `Fp64SmallCrtChunk`, `Fp64CrtReduce`, `F128LiftEval`,
    // `SparseToDense64`) saturate all cores instead of running single-threaded or in few chunks.
    let total_work = n_t.saturating_mul(input_u32s);
    let chunk_rows = if total_work >= 32_768 && n_t >= 16 {
        let min_rows = (16_384 / input_u32s.max(1)).clamp(8, 256);
        let target = n_t.div_ceil(rayon::current_num_threads().max(1) * 4);
        target.clamp(min_rows, 4096)
    } else {
        n_t
    };

    // Ultra-fast zero-fill-free specialized path for `FastBoolTernary64`:
    // All 5,153 input gates (0..=5152) are contiguous and 32-bit word-aligned (`input_u32s == 162`).
    if kind == TableKind::FastBoolTernary64
        && input_u32s == 162
        && prog.input_regs[0] == 0
        && prog.input_regs[FastBoolTernary64Table::INITIAL_BITS]
            == FastBoolTernary64Table::INITIAL_BITS as u32
        && one_reg == FastBoolTernary64Table::INITIAL_BITS as u32
    {
        out_bits
            .par_chunks_mut(chunk_rows * 162)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 162;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.fast_bool_ternary64_rows[row_base + local_row];
                    let weights = &trace.fast_bool_ternary64_weights[row.weights_idx as usize];
                    let (q_u, acc_out) =
                        FastBoolTernary64Table::advice(&row.sel, weights, &row.acc_in);
                    let dst = &mut chunk[local_row * 162..(local_row + 1) * 162];
                    for i in 0..4 {
                        let w = row.sel[i];
                        dst[i * 4] = w.lo as u32;
                        dst[i * 4 + 1] = (w.lo >> 32) as u32;
                        dst[i * 4 + 2] = w.hi as u32;
                        dst[i * 4 + 3] = (w.hi >> 32) as u32;
                    }
                    for j in 0..64 {
                        let w = weights[j];
                        dst[16 + j * 2] = w as u32;
                        dst[16 + j * 2 + 1] = (w >> 32) as u32;
                    }
                    for c in 0..4 {
                        let ai = row.acc_in[c];
                        dst[144 + c * 2] = ai as u32;
                        dst[144 + c * 2 + 1] = (ai >> 32) as u32;
                        let ao = acc_out[c];
                        dst[152 + c * 2] = ao as u32;
                        dst[152 + c * 2 + 1] = (ao >> 32) as u32;
                    }
                    dst[160] = u32::from(q_u[0])
                        | (u32::from(q_u[1]) << 8)
                        | (u32::from(q_u[2]) << 16)
                        | (u32::from(q_u[3]) << 24);
                    dst[161] = 1u32;
                }
            });
        return;
    }

    // Ultra-fast zero-fill-free specialized path for `Fp64Ext2SlotDot` (~52% of all staged bytes!):
    // Pre-packs each unique `x_pre` prefix (`9,438` bits = `294` full u32s + `30` residual bits)
    // once and streams the rest sequentially via `BitStreamWriter` (zero `fill(0)`, zero RMW).
    if kind == TableKind::Fp64Ext2SlotDot
        && input_u32s == 1022
        && is_ext2_slot_dot_stream_layout(prog, one_gate)
    {
        let x_packed: Vec<[u32; 295]> = trace
            .ext2_slot_dot_x_chunks
            .par_iter()
            .map(|x_pre| {
                let mut buf = [0u32; 295];
                let mut w = BitStreamWriter::new(&mut buf);
                for j in 0..SMALL_CRT_M {
                    w.push_u127(x_pre.x_crt_odd[0][j]);
                }
                for j in 0..SMALL_CRT_M {
                    w.push_u127(x_pre.x_crt_odd[1][j]);
                }
                for g in 0..4 {
                    w.push_u128(x_pre.x_mod16[0][g]);
                }
                for g in 0..4 {
                    w.push_u128(x_pre.x_mod16[1][g]);
                }
                for c in 0..2 {
                    w.push_u127(x_pre.bx_odd[c]);
                }
                for c in 0..2 {
                    w.push_bits(u64::from(x_pre.bx_pow2[c]), 16);
                }
                debug_assert_eq!(w.pos, 294);
                debug_assert_eq!(w.filled, 30);
                w.finish();
                buf
            })
            .collect();

        out_bits
            .par_chunks_mut(chunk_rows * 1022)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 1022;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.ext2_slot_dot_rows[row_base + local_row];
                    let mat = &trace.ext2_slot_dot_mats[row.mat_idx as usize];
                    let w_pre = &mat.chunks[row.chunk_idx as usize];
                    let x_idx = row.x_chunk_idx as usize;
                    let x_pre = &trace.ext2_slot_dot_x_chunks[x_idx];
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
                    let dst = &mut chunk[local_row * 1022..(local_row + 1) * 1022];
                    let xp = &x_packed[x_idx];
                    dst[..294].copy_from_slice(&xp[..294]);
                    let mut w = BitStreamWriter::from_prefix(dst, 294, u64::from(xp[294]), 30);
                    for r in 0..4 {
                        for j in 0..SMALL_CRT_M {
                            w.push_u127(w_pre.w_crt_odd[r][j]);
                        }
                    }
                    for r in 0..4 {
                        for g in 0..4 {
                            w.push_u128(w_pre.w_mod16[r][g]);
                        }
                    }
                    for r in 0..4 {
                        w.push_u127(w_pre.bw_odd[r]);
                    }
                    w.push_u64(w_pre.bw_pow2);
                    for l in 0..8 {
                        w.push_u127(row.acc_in_odd[l]);
                    }
                    w.push_u128(row.acc_in_pow2);
                    for l in 0..8 {
                        w.push_u127(acc_out_odd[l]);
                    }
                    w.push_u128(acc_out_pow2);
                    for l in 0..8 {
                        for i in 0..SMALL_CRT_NUM_ODD {
                            w.push_bits(u64::from(q_dot[l][i]), (SMALL_CRT_ODD_BITS[i] + 6) as u32);
                        }
                    }
                    w.push_bits(1, 1);
                    w.finish();
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `PairPack64` (~817K rows at N=65536).
    if kind == TableKind::PairPack64
        && input_u32s == 5
        && prog.num_input_regs == 129
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 128, 64, 64)
        && one_reg == 128
    {
        out_bits
            .par_chunks_mut(chunk_rows * 5)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 5;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.pair_pack_rows[row_base + local_row];
                    let dst = &mut chunk[local_row * 5..(local_row + 1) * 5];
                    dst[0] = row.a as u32;
                    dst[1] = (row.a >> 32) as u32;
                    dst[2] = row.b as u32;
                    dst[3] = (row.b >> 32) as u32;
                    dst[4] = 1u32;
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `Fp64ModAddSub` (~514K rows at N=65536).
    if kind == TableKind::Fp64ModAddSub
        && input_u32s == 7
        && prog.num_input_regs == 195
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 128, 64, 64)
        && prog.input_regs[256] == 128
        && is_contig_range(prog, 384, 64, 129)
        && prog.input_regs[Fp64ModAddSubTable::QUOTIENT_BIT] == 193
        && one_reg == 194
    {
        out_bits
            .par_chunks_mut(chunk_rows * 7)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 7;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.add_sub_rows[row_base + local_row];
                    let (q, c) = Fp64ModAddSubTable::advice(row.a, row.b, row.is_sub);
                    let dst = &mut chunk[local_row * 7..(local_row + 1) * 7];
                    dst[0] = row.a as u32;
                    dst[1] = (row.a >> 32) as u32;
                    dst[2] = row.b as u32;
                    dst[3] = (row.b >> 32) as u32;
                    dst[4] = u32::from(row.is_sub) | ((c as u32) << 1);
                    dst[5] = (c >> 31) as u32;
                    dst[6] = ((c >> 63) as u32) | (((q as u32) & 1) << 1) | (1u32 << 2);
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `Fp64ModAddSub2` (~514K rows at N=65536).
    if kind == TableKind::Fp64ModAddSub2
        && input_u32s == 13
        && prog.num_input_regs == 389
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 128, 64, 64)
        && is_contig_range(prog, 256, 64, 128)
        && is_contig_range(prog, 384, 64, 192)
        && is_contig_range(prog, 512, 2, 256)
        && is_contig_range(prog, 640, 64, 258)
        && is_contig_range(prog, 768, 64, 322)
        && prog.input_regs[Fp64ModAddSub2Table::QUOTIENT0_BIT] == 386
        && prog.input_regs[Fp64ModAddSub2Table::QUOTIENT1_BIT] == 387
        && one_reg == 388
    {
        out_bits
            .par_chunks_mut(chunk_rows * 13)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 13;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.add_sub2_rows[row_base + local_row];
                    let (q0, c0) = Fp64ModAddSubTable::advice(row.a0, row.b0, row.is_sub0);
                    let (q1, c1) = Fp64ModAddSubTable::advice(row.a1, row.b1, row.is_sub1);
                    let flags = u32::from(row.is_sub0) | (u32::from(row.is_sub1) << 1);
                    let dst = &mut chunk[local_row * 13..(local_row + 1) * 13];
                    dst[0] = row.a0 as u32;
                    dst[1] = (row.a0 >> 32) as u32;
                    dst[2] = row.b0 as u32;
                    dst[3] = (row.b0 >> 32) as u32;
                    dst[4] = row.a1 as u32;
                    dst[5] = (row.a1 >> 32) as u32;
                    dst[6] = row.b1 as u32;
                    dst[7] = (row.b1 >> 32) as u32;
                    dst[8] = flags | ((c0 as u32) << 2);
                    dst[9] = (c0 >> 30) as u32;
                    dst[10] = ((c0 >> 62) as u32) | ((c1 as u32) << 2);
                    dst[11] = (c1 >> 30) as u32;
                    dst[12] = ((c1 >> 62) as u32)
                        | (((q0 as u32) & 1) << 2)
                        | (((q1 as u32) & 1) << 3)
                        | (1u32 << 4);
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `Fp64Ext2Mul` (~353K rows at N=65536).
    if kind == TableKind::Fp64Ext2Mul
        && input_u32s == 17
        && prog.num_input_regs == 516
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 128, 64, 64)
        && is_contig_range(prog, 256, 64, 128)
        && is_contig_range(prog, 384, 64, 192)
        && is_contig_range(prog, 512, 64, 256)
        && is_contig_range(prog, 640, 64, 320)
        && is_contig_range(prog, Fp64Ext2MulTable::Q0_BIT, 66, 384)
        && is_contig_range(prog, Fp64Ext2MulTable::Q1_BIT, 65, 450)
        && one_reg == 515
    {
        out_bits
            .par_chunks_mut(chunk_rows * 17)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 17;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.ext2_mul_rows[row_base + local_row];
                    let (q0, q1, c0, c1) =
                        Fp64Ext2MulTable::advice(row.a0, row.a1, row.b0, row.b1);
                    let dst = &mut chunk[local_row * 17..(local_row + 1) * 17];
                    dst[0] = row.a0 as u32;
                    dst[1] = (row.a0 >> 32) as u32;
                    dst[2] = row.a1 as u32;
                    dst[3] = (row.a1 >> 32) as u32;
                    dst[4] = row.b0 as u32;
                    dst[5] = (row.b0 >> 32) as u32;
                    dst[6] = row.b1 as u32;
                    dst[7] = (row.b1 >> 32) as u32;
                    dst[8] = c0 as u32;
                    dst[9] = (c0 >> 32) as u32;
                    dst[10] = c1 as u32;
                    dst[11] = (c1 >> 32) as u32;
                    let q0_lo = q0 as u64;
                    let q0_hi = ((q0 >> 64) as u32) & 0x3;
                    let q1_lo = q1 as u64;
                    let q1_hi = ((q1 >> 64) as u32) & 0x1;
                    dst[12] = q0_lo as u32;
                    dst[13] = (q0_lo >> 32) as u32;
                    dst[14] = q0_hi | ((q1_lo as u32) << 2);
                    dst[15] = (q1_lo >> 30) as u32;
                    dst[16] = ((q1_lo >> 62) as u32) | (q1_hi << 2) | (1u32 << 3);
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `Word64Check` (~317K rows at N=65536).
    if kind == TableKind::Word64Check
        && input_u32s == 9
        && prog.num_input_regs == 258
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 64, 64, 64)
        && is_contig_range(prog, 128, 64, 128)
        && is_contig_range(prog, 256, 64, 192)
        && prog.input_regs[320] == 256
        && one_reg == 257
    {
        out_bits
            .par_chunks_mut(chunk_rows * 9)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 9;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.word_check_rows[row_base + local_row];
                    let (canon, is_canon) = Word64CheckTable::advice(row.val);
                    let dst = &mut chunk[local_row * 9..(local_row + 1) * 9];
                    dst[0] = row.val as u32;
                    dst[1] = (row.val >> 32) as u32;
                    dst[2] = row.mask as u32;
                    dst[3] = (row.mask >> 32) as u32;
                    dst[4] = row.flags as u32;
                    dst[5] = (row.flags >> 32) as u32;
                    dst[6] = canon as u32;
                    dst[7] = (canon >> 32) as u32;
                    dst[8] = ((is_canon as u32) & 1) | (1u32 << 1);
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `Fp64PseudoMersenneMul` (~292K rows at N=65536).
    if kind == TableKind::Fp64PseudoMersenneMul
        && input_u32s == 9
        && prog.num_input_regs == 257
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 128, 64, 64)
        && is_contig_range(prog, 256, 64, 128)
        && is_contig_range(prog, Fp64PseudoMersenneMulTable::QUOTIENT_BIT, 64, 192)
        && one_reg == 256
    {
        out_bits
            .par_chunks_mut(chunk_rows * 9)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 9;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.mul_rows[row_base + local_row];
                    let (q, c) = Fp64PseudoMersenneMulTable::advice(row.a, row.b);
                    let dst = &mut chunk[local_row * 9..(local_row + 1) * 9];
                    dst[0] = row.a as u32;
                    dst[1] = (row.a >> 32) as u32;
                    dst[2] = row.b as u32;
                    dst[3] = (row.b >> 32) as u32;
                    dst[4] = c as u32;
                    dst[5] = (c >> 32) as u32;
                    dst[6] = q as u32;
                    dst[7] = (q >> 32) as u32;
                    dst[8] = 1u32;
                }
            });
        return;
    }

    // Zero-fill-free specialized path for `Fp64Mul2` (~135K rows at N=65536).
    if kind == TableKind::Fp64Mul2
        && input_u32s == 17
        && prog.num_input_regs == 513
        && is_contig_range(prog, 0, 64, 0)
        && is_contig_range(prog, 128, 64, 64)
        && is_contig_range(prog, 256, 64, 128)
        && is_contig_range(prog, 384, 64, 192)
        && is_contig_range(prog, 512, 64, 256)
        && is_contig_range(prog, 640, 64, 320)
        && is_contig_range(prog, Fp64Mul2Table::QUOTIENT0_BIT, 64, 384)
        && is_contig_range(prog, Fp64Mul2Table::QUOTIENT1_BIT, 64, 448)
        && one_reg == 512
    {
        out_bits
            .par_chunks_mut(chunk_rows * 17)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_base = chunk_idx * chunk_rows;
                let rows_in_chunk = chunk.len() / 17;
                for local_row in 0..rows_in_chunk {
                    let row = &trace.mul2_rows[row_base + local_row];
                    let (q0, c0) = Fp64PseudoMersenneMulTable::advice(row.a0, row.b0);
                    let (q1, c1) = Fp64PseudoMersenneMulTable::advice(row.a1, row.b1);
                    let dst = &mut chunk[local_row * 17..(local_row + 1) * 17];
                    dst[0] = row.a0 as u32;
                    dst[1] = (row.a0 >> 32) as u32;
                    dst[2] = row.b0 as u32;
                    dst[3] = (row.b0 >> 32) as u32;
                    dst[4] = row.a1 as u32;
                    dst[5] = (row.a1 >> 32) as u32;
                    dst[6] = row.b1 as u32;
                    dst[7] = (row.b1 >> 32) as u32;
                    dst[8] = c0 as u32;
                    dst[9] = (c0 >> 32) as u32;
                    dst[10] = c1 as u32;
                    dst[11] = (c1 >> 32) as u32;
                    dst[12] = q0 as u32;
                    dst[13] = (q0 >> 32) as u32;
                    dst[14] = q1 as u32;
                    dst[15] = (q1 >> 32) as u32;
                    dst[16] = 1u32;
                }
            });
        return;
    }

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
                        let (q_lo, q_hi, acc_out) = Fp64SlotDotTable::advice_with_bias(
                            &row.w,
                            &pre.w1,
                            &pre.w2,
                            &pre.bias,
                            &row.acc_in,
                        );
                        for k in 0..Fp64SlotDotTable::M_WORDS {
                            let wi = k / 2;
                            let off = (k % 2) * 64;
                            stage_u64_bits(prog, wi * 128 + off, 64, row.w[k], row_bits);
                            for r in 0..4 {
                                let w_idx = Fp64SlotDotTable::WGT_CRT_START
                                    + r * Fp64SlotDotTable::M_WORDS
                                    + k;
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
                        let (d, qd, q0, q1, c) = Fp64Ext2FoldTable::advice(row.a, row.b, row.r);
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
                        let (dense, sel) = SparseToDense64Table::advice_with_sel(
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
                            let base = (SparseToDense64Table::OUT_WORD_START + j) * 128;
                            stage_u64_bits(prog, base, 64, dense[j], row_bits);
                        }
                        for w in 0..4usize {
                            let base = (SparseToDense64Table::SEL_WORD_START + w) * 128;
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
                        let row = &trace.lift_coeff_check32_rows[global_row];
                        for j in 0..LiftCoeffCheck32Table::NUM_COEFFS {
                            stage_u64_bits(prog, j * 128, 64, row.coeffs[j], row_bits);
                        }
                    }
                    TableKind::FastBoolTernary64 => {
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
                    TableKind::Fp64SmallCrtChunk => {
                        let row = &trace.small_crt_chunk_rows[global_row];
                        let (x_crt_odd, _x_mod16, bx_odd, bx_pow2, qx, qbx) =
                            Fp64SmallCrtChunkTable::advice(&row.x);
                        for j in 0..SMALL_CRT_M {
                            stage_u64_bits(
                                prog,
                                (Fp64SmallCrtChunkTable::X_START + j) * 128,
                                64,
                                row.x[j],
                                row_bits,
                            );
                            stage_u128_bits(
                                prog,
                                (Fp64SmallCrtChunkTable::X_CRT_ODD_START + j) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                x_crt_odd[j],
                                row_bits,
                            );
                            for i in 0..SMALL_CRT_NUM_ODD {
                                let q_base = Fp64SmallCrtChunkTable::QX_BIT_START
                                    + (j * SMALL_CRT_NUM_ODD + i) * Fp64SmallCrtChunkTable::QX_BITS;
                                stage_u64_bits(
                                    prog,
                                    q_base,
                                    Fp64SmallCrtChunkTable::QX_BITS,
                                    u64::from(qx[j][i]),
                                    row_bits,
                                );
                            }
                        }
                        stage_u128_bits(
                            prog,
                            Fp64SmallCrtChunkTable::BX_ODD_WORD * 128,
                            SMALL_CRT_TOTAL_ODD_BITS,
                            bx_odd,
                            row_bits,
                        );
                        stage_u64_bits(
                            prog,
                            Fp64SmallCrtChunkTable::BX_POW2_WORD * 128,
                            SMALL_CRT_POW2_BITS,
                            u64::from(bx_pow2),
                            row_bits,
                        );
                        for i in 0..SMALL_CRT_NUM_ODD {
                            stage_u64_bits(
                                prog,
                                Fp64SmallCrtChunkTable::qbx_bit_offset(i),
                                SMALL_CRT_ODD_BITS[i] + 4,
                                u64::from(qbx[i]),
                                row_bits,
                            );
                        }
                    }
                    TableKind::Fp64Ext2SlotDot => {
                        let row = &trace.ext2_slot_dot_rows[global_row];
                        let mat = &trace.ext2_slot_dot_mats[row.mat_idx as usize];
                        let w_pre = &mat.chunks[row.chunk_idx as usize];
                        let x_pre = &trace.ext2_slot_dot_x_chunks[row.x_chunk_idx as usize];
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
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::X0_CRT_ODD_START + j) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                x_pre.x_crt_odd[0][j],
                                row_bits,
                            );
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::X1_CRT_ODD_START + j) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                x_pre.x_crt_odd[1][j],
                                row_bits,
                            );
                        }
                        for g in 0..4 {
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::X0_MOD16_START + g) * 128,
                                128,
                                x_pre.x_mod16[0][g],
                                row_bits,
                            );
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::X1_MOD16_START + g) * 128,
                                128,
                                x_pre.x_mod16[1][g],
                                row_bits,
                            );
                        }
                        for c in 0..2 {
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::BX_ODD_START + c) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                x_pre.bx_odd[c],
                                row_bits,
                            );
                            stage_u64_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::BX_POW2_START + c) * 128,
                                16,
                                u64::from(x_pre.bx_pow2[c]),
                                row_bits,
                            );
                        }
                        for r in 0..4 {
                            for j in 0..SMALL_CRT_M {
                                stage_u128_bits(
                                    prog,
                                    (Fp64Ext2SlotDotTable::W_CRT_ODD_START + r * SMALL_CRT_M + j)
                                        * 128,
                                    SMALL_CRT_TOTAL_ODD_BITS,
                                    w_pre.w_crt_odd[r][j],
                                    row_bits,
                                );
                            }
                            for g in 0..4 {
                                stage_u128_bits(
                                    prog,
                                    (Fp64Ext2SlotDotTable::W_MOD16_START + r * 4 + g) * 128,
                                    128,
                                    w_pre.w_mod16[r][g],
                                    row_bits,
                                );
                            }
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::BW_ODD_START + r) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                w_pre.bw_odd[r],
                                row_bits,
                            );
                        }
                        stage_u64_bits(
                            prog,
                            Fp64Ext2SlotDotTable::BW_POW2_WORD * 128,
                            64,
                            w_pre.bw_pow2,
                            row_bits,
                        );
                        for l in 0..8 {
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::ACC_IN_ODD_START + l) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                row.acc_in_odd[l],
                                row_bits,
                            );
                            stage_u128_bits(
                                prog,
                                (Fp64Ext2SlotDotTable::ACC_OUT_ODD_START + l) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                acc_out_odd[l],
                                row_bits,
                            );
                            for i in 0..SMALL_CRT_NUM_ODD {
                                stage_u64_bits(
                                    prog,
                                    Fp64Ext2SlotDotTable::q_bit_offset(l, i),
                                    SMALL_CRT_ODD_BITS[i] + 6,
                                    u64::from(q_dot[l][i]),
                                    row_bits,
                                );
                            }
                        }
                        stage_u128_bits(
                            prog,
                            Fp64Ext2SlotDotTable::ACC_IN_POW2_WORD * 128,
                            128,
                            row.acc_in_pow2,
                            row_bits,
                        );
                        stage_u128_bits(
                            prog,
                            Fp64Ext2SlotDotTable::ACC_OUT_POW2_WORD * 128,
                            128,
                            acc_out_pow2,
                            row_bits,
                        );
                    }
                    TableKind::Fp64CrtReduce => {
                        let row = &trace.crt_reduce_rows[global_row];
                        let (acc_next, q_arr, q_red) = Fp64CrtReduceTable::advice(
                            &row.acc_prev,
                            &row.dot_u192,
                            &row.dot_crt_odd,
                        );
                        for l in 0..8 {
                            let prev_base =
                                (Fp64CrtReduceTable::ACC_PREV_START + l / 2) * 128 + (l % 2) * 64;
                            let next_base =
                                (Fp64CrtReduceTable::ACC_NEXT_START + l / 2) * 128 + (l % 2) * 64;
                            stage_u64_bits(prog, prev_base, 64, row.acc_prev[l], row_bits);
                            stage_u64_bits(prog, next_base, 64, acc_next[l], row_bits);
                            stage_u128_bits(
                                prog,
                                (Fp64CrtReduceTable::DOT_CRT_ODD_START + l) * 128,
                                SMALL_CRT_TOTAL_ODD_BITS,
                                row.dot_crt_odd[l],
                                row_bits,
                            );
                            stage_u128_bits(
                                prog,
                                Fp64CrtReduceTable::q_bit_offset(l),
                                SMALL_CRT_Q_BITS,
                                q_arr[l],
                                row_bits,
                            );
                            for i in 0..SMALL_CRT_NUM_ODD {
                                stage_u64_bits(
                                    prog,
                                    Fp64CrtReduceTable::q_red_bit_offset(l, i),
                                    Fp64CrtReduceTable::Q_RED_BITS,
                                    u64::from(q_red[l][i]),
                                    row_bits,
                                );
                            }
                        }
                        stage_u128_bits(
                            prog,
                            Fp64CrtReduceTable::DOT_CRT_POW2_WORD * 128,
                            128,
                            row.dot_crt_pow2,
                            row_bits,
                        );
                    }
                    TableKind::Blake3 => {
                        unreachable!("Blake3 uses FlockGpuPackMode::Blake3Gpu")
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::program_for_kind;
    use crate::circuit::PqTables;

    fn scalar_stage_u64(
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

    #[test]
    fn test_stage_u64_contig_matches_scalar_all_shifts_and_widths() {
        // Test every shift (0..32) and every width (1..=64) against scalar bit-by-bit!
        let mut prog = GateProgram {
            tape: crate::tables::ProgramTape::Compact {
                gates: Vec::new(),
                sources: Vec::new(),
            },
            input_regs: (0..256u32).collect(),
            num_input_regs: 256,
            num_regs: 257,
        };
        let vals = [
            0u64,
            1,
            u64::MAX,
            0xDEAD_BEEF_CAFE_BABE,
            0x8000_0000_0000_0001,
            0x5555_AAAA_3333_CCCC,
        ];
        for r0 in 0..64usize {
            for nbits in 1..=64usize {
                for &val in &vals {
                    let mut fast = vec![0u32; 8];
                    let mut slow = vec![0u32; 8];
                    stage_u64_bits(&prog, r0, nbits, val, &mut fast);
                    scalar_stage_u64(&prog, r0, nbits, val, &mut slow);
                    assert_eq!(fast, slow, "mismatch at r0={r0} nbits={nbits} val={val:#x}");
                }
            }
        }
        // Also test a hole inside the range (forces scalar fallback)
        prog.input_regs[20] = NO_REG_WIDE;
        for i in 21..256 {
            prog.input_regs[i] -= 1;
        }
        let mut fast = vec![0u32; 8];
        let mut slow = vec![0u32; 8];
        stage_u64_bits(&prog, 10, 40, u64::MAX, &mut fast);
        scalar_stage_u64(&prog, 10, 40, u64::MAX, &mut slow);
        assert_eq!(fast, slow, "hole fallback mismatch");
    }

    #[test]
    fn test_fast_bool_and_slot_dot_stage_gpu_input_bits_bit_exact() {
        use crate::circuit::{
            FastBoolTernary64RowData, SlotDotChunkPrecomp, SlotDotRowData, TraceBuilder,
        };
        use crate::tables::FP64_MODULUS;
        use flock_field::F128;

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new_witness_only(&tables.weight_crt, crate::circuit::BuildMode::Honest);

        // Build synthetic FastBoolTernary64 rows with non-trivial sel/weights/acc_in
        let weights: [u64; 64] = std::array::from_fn(|j| {
            ((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0) % FP64_MODULUS
        });
        tb.fast_bool_ternary64_weights.push(weights);
        for r in 0..8usize {
            let sel = std::array::from_fn(|i| {
                F128::new(
                    (r as u64 * 17 + i as u64 + 1).wrapping_mul(0xA5A5_5A5A_F0F0_0F0F),
                    (r as u64 * 31 + i as u64 + 3).wrapping_mul(0x1357_9BDF_2468_ACE0),
                )
            });
            let acc_in = std::array::from_fn(|c| {
                ((r as u64 * 13 + c as u64 + 7).wrapping_mul(0x5555_5555_5555_5555)) % FP64_MODULUS
            });
            tb.fast_bool_ternary64_rows.push(FastBoolTernary64RowData {
                sel,
                weights_idx: 0,
                acc_in,
            });
        }

        // Build synthetic Fp64SlotDot rows
        let w1: [[u64; 2]; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|k| {
            [
                ((k as u64 + 1).wrapping_mul(0x1111_2222_3333_4445)) % FP64_MODULUS,
                ((k as u64 + 3).wrapping_mul(0x5555_6666_7777_8889)) % FP64_MODULUS,
            ]
        });
        let w2: [[u64; 2]; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|k| {
            [
                ((k as u64 + 5).wrapping_mul(0x9999_AAAA_BBBB_CCCD)) % FP64_MODULUS,
                ((k as u64 + 7).wrapping_mul(0xDDDD_EEEE_FFFF_0001)) % FP64_MODULUS,
            ]
        });
        let bias = Fp64SlotDotTable::compute_bias(&w1, &w2);
        let mut wgt_crt = [[[0u128; 2]; Fp64SlotDotTable::M_WORDS]; 2];
        let mut wgt_mod29 = [0u128; Fp64SlotDotTable::M_WORDS];
        for k in 0..Fp64SlotDotTable::M_WORDS {
            let vals = [w1[k][0], w1[k][1], w2[k][0], w2[k][1]];
            wgt_crt[0][k] = [
                tables.weight_crt.eval_crt_109(vals[0]),
                tables.weight_crt.eval_crt_109(vals[1]),
            ];
            wgt_crt[1][k] = [
                tables.weight_crt.eval_crt_109(vals[2]),
                tables.weight_crt.eval_crt_109(vals[3]),
            ];
            wgt_mod29[k] = Fp64SlotDotTable::pack_4x29(vals);
        }
        let bias_crt = std::array::from_fn(|r| tables.weight_crt.eval_crt_109(bias[r]));
        let bias_mod29 = Fp64SlotDotTable::pack_4x29(bias);
        tb.slot_dot_chunks.push(SlotDotChunkPrecomp {
            w1,
            w2,
            bias,
            wgt_crt,
            bias_crt,
            wgt_mod29,
            bias_mod29,
        });
        for r in 0..4usize {
            tb.slot_dot_rows.push(SlotDotRowData {
                chunk: 0,
                w: std::array::from_fn(|k| {
                    ((r as u64 * 37 + k as u64 + 1).wrapping_mul(0x2468_ACE0_1357_9BDF))
                        % FP64_MODULUS
                }),
                acc_in: [
                    [
                        (r as u64 * 19 + 11) % FP64_MODULUS,
                        (r as u64 * 23 + 17) % FP64_MODULUS,
                    ],
                    [
                        (r as u64 * 29 + 31) % FP64_MODULUS,
                        (r as u64 * 41 + 43) % FP64_MODULUS,
                    ],
                ],
            });
        }

        let trace = tb.finish(1, Vec::new());

        // Compare FastBoolTernary64 fast staging against scalar reference
        {
            let (prog, one_gate, _) = program_for_kind(&tables, TableKind::FastBoolTernary64);
            let n_t = trace.fast_bool_ternary64_rows.len();
            let in_u32s = prog.num_input_regs.div_ceil(32);
            let mut fast_buf = vec![0xDEAD_BEEFu32; n_t * in_u32s];
            stage_gpu_input_bits(&trace, TableKind::FastBoolTernary64, prog, one_gate, n_t, &mut fast_buf);

            let mut ref_buf = vec![0u32; n_t * in_u32s];
            let one_reg = prog.input_regs[one_gate] as usize;
            for r in 0..n_t {
                let row_bits = &mut ref_buf[r * in_u32s..(r + 1) * in_u32s];
                row_bits[one_reg >> 5] |= 1u32 << (one_reg & 31);
                let row = &trace.fast_bool_ternary64_rows[r];
                let w = &trace.fast_bool_ternary64_weights[row.weights_idx as usize];
                let (q_u, acc_out) = FastBoolTernary64Table::advice(&row.sel, w, &row.acc_in);
                for i in 0..4 {
                    let base = (FastBoolTernary64Table::SEL_START + i) * 128;
                    scalar_stage_u64(prog, base, 64, row.sel[i].lo, row_bits);
                    scalar_stage_u64(prog, base + 64, 64, row.sel[i].hi, row_bits);
                }
                for j in 0..64 {
                    let base = (FastBoolTernary64Table::WEIGHTS_START + j / 2) * 128 + (j % 2) * 64;
                    scalar_stage_u64(prog, base, 64, w[j], row_bits);
                }
                for c in 0..4 {
                    let ib = (FastBoolTernary64Table::ACC_IN_START + c / 2) * 128 + (c % 2) * 64;
                    let ob = (FastBoolTernary64Table::ACC_OUT_START + c / 2) * 128 + (c % 2) * 64;
                    let qb = FastBoolTernary64Table::QUOTIENT_BIT
                        + c * FastBoolTernary64Table::Q_BITS_PER_CHAN;
                    scalar_stage_u64(prog, ib, 64, row.acc_in[c], row_bits);
                    scalar_stage_u64(prog, ob, 64, acc_out[c], row_bits);
                    scalar_stage_u64(
                        prog,
                        qb,
                        FastBoolTernary64Table::Q_BITS_PER_CHAN,
                        u64::from(q_u[c]),
                        row_bits,
                    );
                }
            }
            assert_eq!(fast_buf, ref_buf, "FastBoolTernary64 fast staging != scalar ref");
        }

        // Compare Fp64SlotDot fast staging against scalar reference
        {
            let (prog, one_gate, _) = program_for_kind(&tables, TableKind::Fp64SlotDot);
            let n_t = trace.slot_dot_rows.len();
            let in_u32s = prog.num_input_regs.div_ceil(32);
            let mut fast_buf = vec![0u32; n_t * in_u32s];
            stage_gpu_input_bits(&trace, TableKind::Fp64SlotDot, prog, one_gate, n_t, &mut fast_buf);

            let mut ref_buf = vec![0u32; n_t * in_u32s];
            let one_reg = prog.input_regs[one_gate] as usize;
            for r in 0..n_t {
                let row_bits = &mut ref_buf[r * in_u32s..(r + 1) * in_u32s];
                row_bits[one_reg >> 5] |= 1u32 << (one_reg & 31);
                let row = &trace.slot_dot_rows[r];
                let pre = &trace.slot_dot_chunks[row.chunk as usize];
                let (q_lo, q_hi, acc_out) =
                    Fp64SlotDotTable::advice(&row.w, &pre.w1, &pre.w2, &row.acc_in);
                for k in 0..Fp64SlotDotTable::M_WORDS {
                    let wi = k / 2;
                    let off = (k % 2) * 64;
                    scalar_stage_u64(prog, wi * 128 + off, 64, row.w[k], row_bits);
                    for rc in 0..4 {
                        let w_idx =
                            Fp64SlotDotTable::WGT_CRT_START + rc * Fp64SlotDotTable::M_WORDS + k;
                        let v = pre.wgt_crt[rc / 2][k][rc % 2];
                        scalar_stage_u64(prog, w_idx * 128, 64, v as u64, row_bits);
                        scalar_stage_u64(
                            prog,
                            w_idx * 128 + 64,
                            Fp64SlotDotTable::CRT_TOTAL_BITS - 64,
                            (v >> 64) as u64,
                            row_bits,
                        );
                    }
                    let m29 = pre.wgt_mod29[k];
                    scalar_stage_u64(
                        prog,
                        (Fp64SlotDotTable::WGT_MOD29_START + k) * 128,
                        64,
                        m29 as u64,
                        row_bits,
                    );
                    scalar_stage_u64(
                        prog,
                        (Fp64SlotDotTable::WGT_MOD29_START + k) * 128 + 64,
                        Fp64SlotDotTable::CRT_POW2_PACK_BITS - 64,
                        (m29 >> 64) as u64,
                        row_bits,
                    );
                }
                for idx in 0..2 {
                    let bi = (Fp64SlotDotTable::ACC_IN_START + idx) * 128;
                    let bo = (Fp64SlotDotTable::ACC_OUT_START + idx) * 128;
                    scalar_stage_u64(prog, bi, 64, row.acc_in[idx][0], row_bits);
                    scalar_stage_u64(prog, bi + 64, 64, row.acc_in[idx][1], row_bits);
                    scalar_stage_u64(prog, bo, 64, acc_out[idx][0], row_bits);
                    scalar_stage_u64(prog, bo + 64, 64, acc_out[idx][1], row_bits);
                }
                for rc in 0..4 {
                    let v = pre.bias_crt[rc];
                    scalar_stage_u64(
                        prog,
                        (Fp64SlotDotTable::BIAS_CRT_START + rc) * 128,
                        64,
                        v as u64,
                        row_bits,
                    );
                    scalar_stage_u64(
                        prog,
                        (Fp64SlotDotTable::BIAS_CRT_START + rc) * 128 + 64,
                        Fp64SlotDotTable::CRT_TOTAL_BITS - 64,
                        (v >> 64) as u64,
                        row_bits,
                    );
                }
                let bm = pre.bias_mod29;
                scalar_stage_u64(
                    prog,
                    Fp64SlotDotTable::BIAS_MOD29_WORD * 128,
                    64,
                    bm as u64,
                    row_bits,
                );
                scalar_stage_u64(
                    prog,
                    Fp64SlotDotTable::BIAS_MOD29_WORD * 128 + 64,
                    Fp64SlotDotTable::CRT_POW2_PACK_BITS - 64,
                    (bm >> 64) as u64,
                    row_bits,
                );
                for rc in 0..4 {
                    let qb = Fp64SlotDotTable::QUOTIENT_BIT
                        + rc * Fp64SlotDotTable::Q_BITS_PER_COORD;
                    scalar_stage_u64(prog, qb, 64, q_lo[rc], row_bits);
                    scalar_stage_u64(
                        prog,
                        qb + 64,
                        Fp64SlotDotTable::Q_BITS_PER_COORD - 64,
                        q_hi[rc],
                        row_bits,
                    );
                }
            }
            assert_eq!(fast_buf, ref_buf, "Fp64SlotDot fast staging != scalar ref");
        }
    }

    #[test]
    fn test_fused_ext2_slot_dot_gpu_staging_matches_cpu_backend_bit_exact() {
        use crate::backend::stage_rows_for_kind;
        use crate::circuit::{BuildMode, TraceBuilder};
        use crate::sponge_circuit::{CircuitExt2, dot_public_matrix_with_ext2_slot_dot};
        use crate::tables::{FP64_MODULUS, Plane, set_reg_bit};
        use flock_field::F128;

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new_with_mode(&tables.weight_crt, BuildMode::Honest);

        // Build a 10-column x 300-element dot product exercising multi-chunk + block flush + tail!
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_fp64 = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (z ^ (z >> 31)) % FP64_MODULUS
        };
        let len = 300usize; // 9 full chunks (8 + 1 flush!) + 12 tail
        let num_cols = 10usize; // 3 quads (last padded)
        let weights: Vec<CircuitExt2> = (0..len)
            .map(|_| CircuitExt2 {
                c0: tb.new_wire(F128::new(next_fp64(), 0)),
                c1: tb.new_wire(F128::new(next_fp64(), 0)),
            })
            .collect();
        let pub_cols: Vec<Vec<u64>> = (0..num_cols)
            .map(|_| (0..len).map(|_| next_fp64()).collect())
            .collect();
        let dots = dot_public_matrix_with_ext2_slot_dot(&mut tb, &tables.weight_crt, &weights, &pub_cols);
        assert_eq!(dots.len(), num_cols);
        // Verify algebraic output values match native Fp64Ext2 dot!
        for col in 0..num_cols {
            let mut exp0 = 0u64;
            let mut exp1 = 0u64;
            for i in 0..len {
                let w0 = tb.wires[weights[i].c0.0 as usize].val.lo;
                let w1 = tb.wires[weights[i].c1.0 as usize].val.lo;
                exp0 = crate::tables::fp64_add(exp0, crate::tables::fp64_mul(w0, pub_cols[col][i]));
                exp1 = crate::tables::fp64_add(exp1, crate::tables::fp64_mul(w1, pub_cols[col][i]));
            }
            assert_eq!(tb.wires[dots[col].c0.0 as usize].val.lo, exp0, "col {col} c0 mismatch");
            assert_eq!(tb.wires[dots[col].c1.0 as usize].val.lo, exp1, "col {col} c1 mismatch");
        }

        let trace = tb.finish(1, Vec::new());
        let raw_counts = trace.raw_counts();
        for kind in [
            TableKind::Fp64SmallCrtChunk,
            TableKind::Fp64Ext2SlotDot,
            TableKind::Fp64CrtReduce,
        ] {
            let n_t = raw_counts[kind as usize];
            assert!(n_t > 0, "{kind:?} should have live rows");
            let (prog, one_gate, _) = program_for_kind(&tables, kind);
            if kind == TableKind::Fp64Ext2SlotDot {
                assert!(
                    is_ext2_slot_dot_stream_layout(prog, one_gate),
                    "Fp64Ext2SlotDot specialized stream layout guard must match!"
                );
            }
            let in_u32s = prog.num_input_regs.div_ceil(32);
            let mut gpu_bits = vec![0xDEAD_BEEFu32; n_t * in_u32s];
            stage_gpu_input_bits(&trace, kind, prog, one_gate, n_t, &mut gpu_bits);

            // Compare bit-for-bit against CPU `backend::stage_rows_for_kind`!
            let mut regs = vec![Plane::ZERO; prog.num_regs];
            let one_reg = prog.input_regs[one_gate] as usize;
            for r in 0..n_t {
                set_reg_bit(&mut regs, one_reg, r, true);
            }
            stage_rows_for_kind(&tables, &trace, kind, 0, n_t, &mut regs);

            let mut cpu_bits = vec![0u32; n_t * in_u32s];
            for row in 0..n_t {
                let lane = row / 64;
                let bp = row % 64;
                let dst = &mut cpu_bits[row * in_u32s..(row + 1) * in_u32s];
                for reg in 0..prog.num_input_regs {
                    if (regs[reg][lane] >> bp) & 1 != 0 {
                        dst[reg >> 5] |= 1u32 << (reg & 31);
                    }
                }
            }
            assert_eq!(gpu_bits, cpu_bits, "{kind:?} stage_gpu_input_bits != CPU stage_rows_for_kind");
        }
    }

    #[test]
    fn test_specialized_zero_fill_free_stagers_match_cpu_backend_bit_exact() {
        use crate::backend::stage_rows_for_kind;
        use crate::circuit::{
            AddSub2RowData, AddSubRowData, BuildMode, Ext2MulRowData, Mul2RowData, MulRowData,
            PairPackRowData, TraceBuilder, Word64CheckRowData,
        };
        use crate::tables::{FP64_MODULUS, Plane, set_reg_bit};

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new_witness_only(&tables.weight_crt, BuildMode::Honest);

        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        let mut next_u64 = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };

        for r in 0..16usize {
            let a = if r == 0 { FP64_MODULUS - 1 } else if r == 1 { 0 } else { next_u64() % FP64_MODULUS };
            let b = if r == 0 { FP64_MODULUS - 1 } else if r == 1 { 1 } else { next_u64() % FP64_MODULUS };
            let a1 = next_u64() % FP64_MODULUS;
            let b1 = next_u64() % FP64_MODULUS;
            tb.pair_pack_rows.push(PairPackRowData { a: next_u64(), b: next_u64() });
            tb.add_sub_rows.push(AddSubRowData { a, b, is_sub: (r & 1) != 0 });
            tb.add_sub2_rows.push(AddSub2RowData {
                a0: a,
                b0: b,
                a1,
                b1,
                is_sub0: (r & 1) != 0,
                is_sub1: (r & 2) != 0,
            });
            tb.ext2_mul_rows.push(Ext2MulRowData { a0: a, a1, b0: b, b1 });
            tb.word_check_rows.push(Word64CheckRowData {
                val: if r == 0 { u64::MAX } else if r == 1 { FP64_MODULUS } else { next_u64() },
                mask: next_u64(),
                flags: (r as u64) & 7,
            });
            tb.mul_rows.push(MulRowData { a, b });
            tb.mul2_rows.push(Mul2RowData { a0: a, b0: b, a1, b1 });
        }

        let trace = tb.finish(1, Vec::new());
        let raw_counts = trace.raw_counts();
        for kind in [
            TableKind::PairPack64,
            TableKind::Fp64ModAddSub,
            TableKind::Fp64ModAddSub2,
            TableKind::Fp64Ext2Mul,
            TableKind::Word64Check,
            TableKind::Fp64PseudoMersenneMul,
            TableKind::Fp64Mul2,
        ] {
            let n_t = raw_counts[kind as usize];
            assert!(n_t > 0);
            let (prog, one_gate, _) = program_for_kind(&tables, kind);
            let in_u32s = prog.num_input_regs.div_ceil(32);
            // Poison buffer with 0xDEAD_BEEF to prove zero-fill-free stagers overwrite every word!
            let mut gpu_bits = vec![0xDEAD_BEEFu32; n_t * in_u32s];
            stage_gpu_input_bits(&trace, kind, prog, one_gate, n_t, &mut gpu_bits);

            let mut regs = vec![Plane::ZERO; prog.num_regs];
            let one_reg = prog.input_regs[one_gate] as usize;
            for r in 0..n_t {
                set_reg_bit(&mut regs, one_reg, r, true);
            }
            stage_rows_for_kind(&tables, &trace, kind, 0, n_t, &mut regs);

            let mut cpu_bits = vec![0u32; n_t * in_u32s];
            for row in 0..n_t {
                let lane = row / 64;
                let bp = row % 64;
                let dst = &mut cpu_bits[row * in_u32s..(row + 1) * in_u32s];
                for reg in 0..prog.num_input_regs {
                    if (regs[reg][lane] >> bp) & 1 != 0 {
                        dst[reg >> 5] |= 1u32 << (reg & 31);
                    }
                }
            }
            assert_eq!(
                gpu_bits, cpu_bits,
                "{kind:?} specialized stage_gpu_input_bits != CPU stage_rows_for_kind"
            );
        }
    }
}
