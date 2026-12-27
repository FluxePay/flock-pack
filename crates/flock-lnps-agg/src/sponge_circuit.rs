//! In-circuit Spongefish `Keccak-f[1600]` overwrite duplex sponge, `SHA3-256`,
//! `SHAKE256` setup-matrix expansion, `ChallengeCodec`, `Ext2` arithmetic,
//! and batched `Fp64SlotDotTable` dot products.

use crate::circuit::{
    AddSub2RowData, BuildMode, CachedPublicExt2SlotDotMatrix, CrtReduceRowData, Ext2MulRowData,
    Ext2SlotDotChunkPrecomp, Ext2SlotDotRowData, Ext2SlotDotXChunkPrecomp, SlotDotChunkPrecomp,
    SlotDotRowData, SmallCrtChunkRowData, TableKind, TraceBuilder, WireId,
};
use crate::tables::{
    FP64_MODULUS, Fp64CrtReduceTable, Fp64Ext2, Fp64Ext2MulTable, Fp64Ext2SlotDotTable,
    Fp64SlotDotTable, Fp64SmallCrtChunkTable, SMALL_CRT_CHUNKS_PER_FLUSH, SMALL_CRT_M,
    WeightCrtTable, add_u192, div_rem_fp64_u192, fp64_add, fp64_mul, fp64_sub,
    small_crt_chunk_bias_from_packed, small_crt_pack_8x16, small_crt_pack_odd_u64,
};
use akita_transcript::{COMMITMENT_DIGEST_TAG, PROTOCOL_TAG, STANDALONE_SESSION_TAG};
use flock_field::F128;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSliceMut,
};
use std::collections::BTreeMap;

/// `|Fp64| = 2^64 - 59` `ChallengeCodec::challenge_bytes(len) / 8` (number of `u64` candidates squeezed).
pub fn fp64_challenge_candidate_count(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    const R: u32 = 58; // 64 - ceil_log2(59) = 64 - 6
    let ceil_log2 = |n: u128| -> u32 { n.saturating_sub(1).bit_width() };
    let mut k = 0usize;
    loop {
        let candidates = len + k;
        let l = ceil_log2(candidates as u128);
        let margin = R.checked_sub(l).filter(|&m| m > 0).expect("challenge pool margin");
        if (k + 1) * (margin as usize) >= 161 {
            return candidates;
        }
        k += 1;
    }
}

#[inline]
pub fn ext2_add_nat(a: Fp64Ext2, b: Fp64Ext2) -> Fp64Ext2 {
    Fp64Ext2::new(fp64_add(a.c0, b.c0), fp64_add(a.c1, b.c1))
}

#[inline]
pub fn ext2_sub_nat(a: Fp64Ext2, b: Fp64Ext2) -> Fp64Ext2 {
    Fp64Ext2::new(fp64_sub(a.c0, b.c0), fp64_sub(a.c1, b.c1))
}

#[inline]
pub fn ext2_mul_nat(a: Fp64Ext2, b: Fp64Ext2) -> Fp64Ext2 {
    let p0 = fp64_mul(a.c0, b.c0);
    let p1 = fp64_mul(a.c1, b.c1);
    let p2 = fp64_mul(fp64_add(a.c0, a.c1), fp64_add(b.c0, b.c1));
    Fp64Ext2::new(
        fp64_add(p0, fp64_add(p1, p1)),
        fp64_sub(p2, fp64_add(p0, p1)),
    )
}

pub fn fp64_pow_nat(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = fp64_mul(acc, base);
        }
        base = fp64_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub fn ext2_inv_nat(a: Fp64Ext2) -> Fp64Ext2 {
    let n = fp64_sub(fp64_mul(a.c0, a.c0), fp64_mul(2, fp64_mul(a.c1, a.c1)));
    assert_ne!(n, 0, "division by zero in Fp64Ext2");
    let inv_n = fp64_pow_nat(n, FP64_MODULUS - 2);
    Fp64Ext2::new(fp64_mul(a.c0, inv_n), fp64_sub(0, fp64_mul(a.c1, inv_n)))
}

#[inline]
pub fn pq_to_ext2(v: lnps_ring::Fp64Ext2) -> Fp64Ext2 {
    Fp64Ext2::new(v.c0.to_u64(), v.c1.to_u64())
}

#[inline]
pub fn ext2_to_pq(v: Fp64Ext2) -> lnps_ring::Fp64Ext2 {
    lnps_ring::Fp64Ext2::new(
        lnps_ring::Fp64::from_canonical_u64(v.c0),
        lnps_ring::Fp64::from_canonical_u64(v.c1),
    )
}

/// Wire representation of `Fp64Ext2` (each coordinate is a canonical `u64` wire in `lo`, `hi = 0`).
#[derive(Clone, Copy, Debug)]
pub struct CircuitExt2 {
    pub c0: WireId,
    pub c1: WireId,
}

impl CircuitExt2 {
    #[inline]
    pub(crate) fn val(&self, tb: &TraceBuilder<'_>) -> Fp64Ext2 {
        Fp64Ext2::new(
            tb.wires[self.c0.0 as usize].val.lo,
            tb.wires[self.c1.0 as usize].val.lo,
        )
    }

    #[inline]
    pub(crate) fn zero(tb: &mut TraceBuilder<'_>) -> Self {
        let z = tb.pub_const(F128::ZERO);
        Self { c0: z, c1: z }
    }

    #[inline]
    pub(crate) fn one(tb: &mut TraceBuilder<'_>) -> Self {
        let o = tb.pub_const(F128::ONE);
        let z = tb.pub_const(F128::ZERO);
        Self { c0: o, c1: z }
    }

    #[inline]
    pub(crate) fn from_const(tb: &mut TraceBuilder<'_>, v: Fp64Ext2) -> Self {
        debug_assert!(v.c0 < FP64_MODULUS && v.c1 < FP64_MODULUS);
        Self {
            c0: tb.pub_const(F128::new(v.c0, 0)),
            c1: tb.pub_const(F128::new(v.c1, 0)),
        }
    }

    #[inline]
    pub(crate) fn from_witness(tb: &mut TraceBuilder<'_>, v: Fp64Ext2) -> Self {
        debug_assert!(v.c0 < FP64_MODULUS && v.c1 < FP64_MODULUS);
        Self {
            c0: tb.new_wire(F128::new(v.c0, 0)),
            c1: tb.new_wire(F128::new(v.c1, 0)),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn from_public(tb: &mut TraceBuilder<'_>, v: Fp64Ext2) -> Self {
        debug_assert!(v.c0 < FP64_MODULUS && v.c1 < FP64_MODULUS);
        Self {
            c0: tb.pub_input(F128::new(v.c0, 0)),
            c1: tb.pub_input(F128::new(v.c1, 0)),
        }
    }

    #[inline]
    pub(crate) fn from_canonical_witness(tb: &mut TraceBuilder<'_>, v: Fp64Ext2) -> Self {
        let w = Self::from_witness(tb, v);
        let zero = tb.pub_const(F128::ZERO);
        tb.emit_word_check(w.c0, zero, 2);
        tb.emit_word_check(w.c1, zero, 2);
        w
    }

    #[inline]
    pub(crate) fn assert_eq(tb: &mut TraceBuilder<'_>, a: Self, b: Self) {
        tb.assert_eq_wires(a.c0, b.c0);
        tb.assert_eq_wires(a.c1, b.c1);
    }

    #[inline]
    pub(crate) fn add(tb: &mut TraceBuilder<'_>, a: Self, b: Self) -> Self {
        let (c0, c1) = tb.emit_add_sub_pair(a.c0, b.c0, false, a.c1, b.c1, false);
        Self { c0, c1 }
    }

    #[inline]
    pub(crate) fn sub(tb: &mut TraceBuilder<'_>, a: Self, b: Self) -> Self {
        let (c0, c1) = tb.emit_add_sub_pair(a.c0, b.c0, true, a.c1, b.c1, true);
        Self { c0, c1 }
    }

    #[inline]
    pub(crate) fn neg(tb: &mut TraceBuilder<'_>, a: Self) -> Self {
        let z = tb.pub_const(F128::ZERO);
        let (c0, c1) = tb.emit_add_sub_pair(z, a.c0, true, z, a.c1, true);
        Self { c0, c1 }
    }

    /// `Fp64Ext2` multiplication via a single `Fp64Ext2Mul` typed table row (`u^2 = 2`),
    /// with structural constant folding for `pub_const` operands (`0`, `1`, `2`, base-field constants).
    #[inline]
    pub(crate) fn mul(tb: &mut TraceBuilder<'_>, a: Self, b: Self) -> Self {
        let ac = (tb.const_u64(a.c0), tb.const_u64(a.c1));
        let bc = (tb.const_u64(b.c0), tb.const_u64(b.c1));
        if let ((Some(a0), Some(a1)), (Some(b0), Some(b1))) = (ac, bc) {
            let p = crate::tables::fp64_ext2_mul([a0, a1], [b0, b1]);
            return Self::from_const(tb, Fp64Ext2::new(p[0], p[1]));
        }
        if matches!(ac, (Some(0), Some(0))) || matches!(bc, (Some(0), Some(0))) {
            return Self::zero(tb);
        }
        if matches!(ac, (Some(1), Some(0))) {
            return b;
        }
        if matches!(bc, (Some(1), Some(0))) {
            return a;
        }
        if matches!(ac, (Some(2), Some(0))) {
            return Self::add(tb, b, b);
        }
        if matches!(bc, (Some(2), Some(0))) {
            return Self::add(tb, a, a);
        }
        if matches!(ac.1, Some(0)) {
            return Self::mul_scalar(tb, b, a.c0);
        }
        if matches!(bc.1, Some(0)) {
            return Self::mul_scalar(tb, a, b.c0);
        }
        let (c0, c1) = tb.emit_ext2_mul_u64(a.c0, a.c1, b.c0, b.c1);
        Self { c0, c1 }
    }

    #[inline]
    pub(crate) fn mul_scalar(tb: &mut TraceBuilder<'_>, a: Self, s: WireId) -> Self {
        let (c0, c1) = tb.emit_mul_pair(a.c0, s, a.c1, s);
        Self { c0, c1 }
    }

    #[inline]
    pub(crate) fn inv_checked(tb: &mut TraceBuilder<'_>, a: Self) -> Self {
        let inv_val = ext2_inv_nat(a.val(tb));
        let inv = Self::from_canonical_witness(tb, inv_val);
        let prod = Self::mul(tb, a, inv);
        let one = Self::one(tb);
        Self::assert_eq(tb, prod, one);
        inv
    }
}

/// Computes `eq(r, c) = prod_i (r_i * c_i + (1 - r_i) * (1 - c_i))` for `c` in boolean hypercube order `0..2^k`.
/// Uses 1 `Ext2Mul` per entry (`lo = v - hi`, `hi = v * r_i`).
pub(crate) fn build_eq_table_circuit(tb: &mut TraceBuilder<'_>, r: &[CircuitExt2]) -> Vec<CircuitExt2> {
    let one = CircuitExt2::one(tb);
    let mut table = vec![one];
    for &ri in r {
        let half = table.len();
        let mut next = vec![one; half * 2];
        for (j, &v) in table.iter().enumerate() {
            let hi = CircuitExt2::mul(tb, v, ri);
            let lo = CircuitExt2::sub(tb, v, hi);
            next[j] = lo;
            next[j + half] = hi;
        }
        table = next;
    }
    table
}

/// Evaluates `eq(a, b)` for two vectors of `CircuitExt2` points.
pub(crate) fn eval_eq_circuit(
    tb: &mut TraceBuilder<'_>,
    a: &[CircuitExt2],
    b: &[CircuitExt2],
) -> CircuitExt2 {
    assert_eq!(a.len(), b.len());
    let one = CircuitExt2::one(tb);
    let two_const = CircuitExt2::from_const(tb, Fp64Ext2::new(2, 0));
    let mut acc = one;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let ab = CircuitExt2::mul(tb, ai, bi);
        let two_ab = CircuitExt2::mul(tb, two_const, ab);
        let sum = CircuitExt2::add(tb, ai, bi);
        let lhs = CircuitExt2::add(tb, one, two_ab);
        let term = CircuitExt2::sub(tb, lhs, sum);
        acc = CircuitExt2::mul(tb, acc, term);
    }
    acc
}

/// Batched inner product over `x_wires: &[WireId]` (base-field `u64` wires) against
/// TWO `CircuitExt2` weight vectors `(w1, w2)` of equal length, using `Fp64SlotDotTable`
/// on chunks of `30` elements plus `Fp64PseudoMersenneMul` on any `< 30` tail.
pub(crate) fn dot_dual_with_slot_dot(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    x_wires: &[WireId],
    w1: &[CircuitExt2],
    w2: &[CircuitExt2],
) -> (CircuitExt2, CircuitExt2) {
    dot_many_x_shared_weights_with_slot_dot(tb, wcrt, &[x_wires], w1, w2)
        .into_iter()
        .next()
        .unwrap()
}

/// Computes `(<x_cols[k], w1>, <x_cols[k], w2>)` for multiple `x` vectors sharing the
/// exact same `(w1, w2)` weights, sharing all `WeightCrt`, `Pack4x29`, bias gates, and
/// `SlotDotChunkPrecomp` across all columns!
pub(crate) fn dot_many_x_shared_weights_with_slot_dot(
    tb: &mut TraceBuilder<'_>,
    wcrt: &WeightCrtTable,
    x_cols: &[&[WireId]],
    w1: &[CircuitExt2],
    w2: &[CircuitExt2],
) -> Vec<(CircuitExt2, CircuitExt2)> {
    assert_eq!(w1.len(), w2.len());
    if x_cols.is_empty() {
        return Vec::new();
    }
    let len = w1.len();
    for x in x_cols {
        assert_eq!(x.len(), len);
    }
    let zero_w = tb.pub_const(F128::ZERO);
    let full_chunks = len / Fp64SlotDotTable::M_WORDS;

    let mut acc_wires = vec![[zero_w, zero_w]; x_cols.len()];
    let mut acc_nat = vec![[[0u64; 2]; 2]; x_cols.len()];

    for c in 0..full_chunks {
        let base = c * Fp64SlotDotTable::M_WORDS;
        let w1_chunk = &w1[base..base + Fp64SlotDotTable::M_WORDS];
        let w2_chunk = &w2[base..base + Fp64SlotDotTable::M_WORDS];

        let w1_nat: [[u64; 2]; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|m| {
            let v = w1_chunk[m].val(tb);
            [v.c0, v.c1]
        });
        let w2_nat: [[u64; 2]; Fp64SlotDotTable::M_WORDS] = std::array::from_fn(|m| {
            let v = w2_chunk[m].val(tb);
            [v.c0, v.c1]
        });

        let mut wgt_crt_wires = [[zero_w; Fp64SlotDotTable::M_WORDS]; 4];
        let mut wgt_crt_nat = [[[0u128; 2]; Fp64SlotDotTable::M_WORDS]; 2];
        let mut wgt_mod29_wires = [zero_w; Fp64SlotDotTable::M_WORDS];
        let mut wgt_mod29_nat = [0u128; Fp64SlotDotTable::M_WORDS];

        for m in 0..Fp64SlotDotTable::M_WORDS {
            let arr = [
                w1_chunk[m].c0,
                w1_chunk[m].c1,
                w2_chunk[m].c0,
                w2_chunk[m].c1,
            ];
            for r in 0..4 {
                wgt_crt_wires[r][m] = tb.emit_weight_crt(arr[r]);
            }
            wgt_mod29_wires[m] = tb.emit_pack_4x29(arr);
            wgt_crt_nat[0][m] = [wcrt.eval_crt_109(w1_nat[m][0]), wcrt.eval_crt_109(w1_nat[m][1])];
            wgt_crt_nat[1][m] = [wcrt.eval_crt_109(w2_nat[m][0]), wcrt.eval_crt_109(w2_nat[m][1])];
            wgt_mod29_nat[m] = Fp64SlotDotTable::pack_4x29([
                w1_nat[m][0],
                w1_nat[m][1],
                w2_nat[m][0],
                w2_nat[m][1],
            ]);
        }

        let mut bias_nat = [0u64; 4];
        let mut bias_wires = [zero_w; 4];
        for r in 0..4 {
            let src = if r < 2 { w1_chunk } else { w2_chunk };
            let coord = r % 2;
            let mut acc_b = zero_w;
            for j in 0..15 {
                let u = if coord == 0 { src[2 * j].c0 } else { src[2 * j].c1 };
                let v = if coord == 0 { src[2 * j + 1].c0 } else { src[2 * j + 1].c1 };
                let prod = tb.emit_mul(u, v);
                acc_b = tb.emit_add_sub(acc_b, prod, false);
                let u_n = tb.wires[u.0 as usize].val.lo;
                let v_n = tb.wires[v.0 as usize].val.lo;
                bias_nat[r] = fp64_add(bias_nat[r], fp64_mul(u_n, v_n));
            }
            bias_wires[r] = acc_b;
        }
        let bias_crt_wires: [WireId; 4] = std::array::from_fn(|r| tb.emit_weight_crt(bias_wires[r]));
        let bias_mod29_wire = tb.emit_pack_4x29(bias_wires);
        let bias_crt = std::array::from_fn(|r| wcrt.eval_crt_109(bias_nat[r]));
        let bias_mod29 = Fp64SlotDotTable::pack_4x29(bias_nat);

        let chunk_idx = tb.slot_dot_chunks.len() as u32;
        tb.slot_dot_chunks.push(SlotDotChunkPrecomp {
            w1: w1_nat,
            w2: w2_nat,
            bias: bias_nat,
            wgt_crt: wgt_crt_nat,
            bias_crt,
            wgt_mod29: wgt_mod29_nat,
            bias_mod29,
        });

        for (col_idx, x_wires) in x_cols.iter().enumerate() {
            let x_chunk = &x_wires[base..base + Fp64SlotDotTable::M_WORDS];
            let packed_x_wires: [WireId; Fp64SlotDotTable::PACKED_W_WORDS] =
                std::array::from_fn(|j| tb.emit_pair_pack(x_chunk[2 * j], x_chunk[2 * j + 1]));
            let w_nat: [u64; Fp64SlotDotTable::M_WORDS] =
                std::array::from_fn(|m| tb.wires[x_chunk[m].0 as usize].val.lo);
            let (_, _, next_acc) =
                Fp64SlotDotTable::advice(&w_nat, &w1_nat, &w2_nat, &acc_nat[col_idx]);
            let dot_row = tb.slot_dot_rows.len();
            tb.slot_dot_rows.push(SlotDotRowData {
                chunk: chunk_idx,
                w: w_nat,
                acc_in: acc_nat[col_idx],
            });
            for j in 0..Fp64SlotDotTable::PACKED_W_WORDS {
                tb.bind_gate(
                    packed_x_wires[j],
                    TableKind::Fp64SlotDot,
                    dot_row,
                    j,
                );
            }
            for r in 0..4 {
                for m in 0..Fp64SlotDotTable::M_WORDS {
                    tb.bind_gate(
                        wgt_crt_wires[r][m],
                        TableKind::Fp64SlotDot,
                        dot_row,
                        Fp64SlotDotTable::WGT_CRT_START + r * Fp64SlotDotTable::M_WORDS + m,
                    );
                }
            }
            for m in 0..Fp64SlotDotTable::M_WORDS {
                tb.bind_gate(
                    wgt_mod29_wires[m],
                    TableKind::Fp64SlotDot,
                    dot_row,
                    Fp64SlotDotTable::WGT_MOD29_START + m,
                );
            }
            tb.bind_gate(
                acc_wires[col_idx][0],
                TableKind::Fp64SlotDot,
                dot_row,
                Fp64SlotDotTable::ACC_IN_START,
            );
            tb.bind_gate(
                acc_wires[col_idx][1],
                TableKind::Fp64SlotDot,
                dot_row,
                Fp64SlotDotTable::ACC_IN_START + 1,
            );
            for r in 0..4 {
                tb.bind_gate(
                    bias_crt_wires[r],
                    TableKind::Fp64SlotDot,
                    dot_row,
                    Fp64SlotDotTable::BIAS_CRT_START + r,
                );
            }
            tb.bind_gate(
                bias_mod29_wire,
                TableKind::Fp64SlotDot,
                dot_row,
                Fp64SlotDotTable::BIAS_MOD29_WORD,
            );
            acc_wires[col_idx] = [
                tb.new_wire(F128::new(next_acc[0][0], next_acc[0][1])),
                tb.new_wire(F128::new(next_acc[1][0], next_acc[1][1])),
            ];
            tb.bind_gate(
                acc_wires[col_idx][0],
                TableKind::Fp64SlotDot,
                dot_row,
                Fp64SlotDotTable::ACC_OUT_START,
            );
            tb.bind_gate(
                acc_wires[col_idx][1],
                TableKind::Fp64SlotDot,
                dot_row,
                Fp64SlotDotTable::ACC_OUT_START + 1,
            );
            acc_nat[col_idx] = next_acc;
        }
    }

    (0..x_cols.len())
        .map(|col_idx| {
            let (mut y1, mut y2) = if full_chunks > 0 {
                let y1_c0 = tb.new_wire(F128::new(acc_nat[col_idx][0][0], 0));
                let y1_c1 = tb.new_wire(F128::new(acc_nat[col_idx][0][1], 0));
                let y2_c0 = tb.new_wire(F128::new(acc_nat[col_idx][1][0], 0));
                let y2_c1 = tb.new_wire(F128::new(acc_nat[col_idx][1][1], 0));
                let p1 = tb.emit_pair_pack(y1_c0, y1_c1);
                let p2 = tb.emit_pair_pack(y2_c0, y2_c1);
                tb.assert_eq_wires(p1, acc_wires[col_idx][0]);
                tb.assert_eq_wires(p2, acc_wires[col_idx][1]);
                (
                    CircuitExt2 { c0: y1_c0, c1: y1_c1 },
                    CircuitExt2 { c0: y2_c0, c1: y2_c1 },
                )
            } else {
                (CircuitExt2::zero(tb), CircuitExt2::zero(tb))
            };

            let x_wires = x_cols[col_idx];
            for idx in (full_chunks * Fp64SlotDotTable::M_WORDS)..len {
                let x = x_wires[idx];
                let t1 = CircuitExt2::mul_scalar(tb, w1[idx], x);
                let t2 = CircuitExt2::mul_scalar(tb, w2[idx], x);
                y1 = CircuitExt2::add(tb, y1, t1);
                y2 = CircuitExt2::add(tb, y2, t2);
            }
            (y1, y2)
        })
        .collect()
}

/// Computes `out[col] = sum_{i=0..len-1} weights[i] * pub_cols[col][i]` in `CircuitExt2`
/// where `pub_cols` are **public compile-time constants** (`< FP64_MODULUS`).
///
/// Uses the fused `(c0, c1)` CRT-accumulating `Fp64Ext2SlotDotTable` (`R=4, K=2, M=32`, 256 MACs/row):
/// - Shares ONE set of public CRT weights & Winograd biases across BOTH `weights.c0` and `weights.c1`!
/// - Accumulates directly in small prime-power CRT across up to `8` chunks (`256` elements) before
///   flushing once via `Fp64CrtReduceTable` (eliminating per-chunk `q*p` & `acc` folding).
/// - Zero-clone: stores `Arc<CachedPublicExt2SlotDotMatrix>` directly on `TraceBuilder` (0 bytes copied!).
fn build_cached_public_ext2_slot_dot_matrix(pub_cols: &[Vec<u64>]) -> CachedPublicExt2SlotDotMatrix {
    let num_cols = pub_cols.len();
    let len = pub_cols.first().map_or(0, Vec::len);
    for col in pub_cols {
        assert_eq!(col.len(), len);
    }
    let m_words = SMALL_CRT_M;
    let rem = len % m_words;
    let pad_tail = rem >= 16;
    let num_chunks = if pad_tail {
        len / m_words + 1
    } else {
        len / m_words
    };
    let tail_start = if pad_tail { len } else { num_chunks * m_words };
    let num_quads = num_cols.div_ceil(4);

    let build_quad = |q: usize| -> Vec<Ext2SlotDotChunkPrecomp> {
        let col_ids = [4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 3];
        let mut res = Vec::with_capacity(num_chunks);
        for c in 0..num_chunks {
            let base = c * m_words;
            let mut w = [[0u64; SMALL_CRT_M]; 4];
            let mut w_crt_odd = [[0u128; SMALL_CRT_M]; 4];
            let mut w_mod16 = [[0u128; 4]; 4];
            let mut bw_odd = [0u128; 4];
            let mut bw_pow2 = 0u64;
            for r in 0..4usize {
                let ci = col_ids[r];
                for m in 0..m_words {
                    let idx = base + m;
                    let val = if ci < num_cols && idx < len {
                        pub_cols[ci][idx]
                    } else {
                        0
                    };
                    w[r][m] = val;
                    w_crt_odd[r][m] = small_crt_pack_odd_u64(val);
                }
                for g in 0..4usize {
                    let vals: [u16; 8] = std::array::from_fn(|k| w[r][g * 8 + k] as u16);
                    w_mod16[r][g] = small_crt_pack_8x16(vals);
                }
                let (bo, bp2) = small_crt_chunk_bias_from_packed(&w_crt_odd[r], &w[r]);
                bw_odd[r] = bo;
                bw_pow2 |= (bp2 as u64) << (r * 16);
            }
            res.push(Ext2SlotDotChunkPrecomp {
                w,
                w_crt_odd,
                w_mod16,
                bw_odd,
                bw_pow2,
            });
        }
        res
    };

    let quad_vecs: Vec<Vec<Ext2SlotDotChunkPrecomp>> = if num_quads >= 2 && num_chunks >= 2 {
        (0..num_quads).into_par_iter().map(build_quad).collect()
    } else {
        (0..num_quads).map(build_quad).collect()
    };
    let mut chunks = Vec::with_capacity(num_quads * num_chunks);
    for qv in quad_vecs {
        chunks.extend(qv);
    }

    let tail_cols: Vec<Vec<u64>> = if tail_start < len {
        pub_cols.iter().map(|col| col[tail_start..len].to_vec()).collect()
    } else {
        Vec::new()
    };

    let u128_to_f128 = |v: u128| F128::new(v as u64, (v >> 64) as u64);
    let consts_per_chunk = 4 * (m_words + 4 + 1) + 1; // 149
    let tail_len = len - tail_start;
    let mut batch_consts =
        Vec::with_capacity(num_quads * (num_chunks * consts_per_chunk + 4 * tail_len));
    for q in 0..num_quads {
        let q_base = q * num_chunks;
        for c in 0..num_chunks {
            let pre = &chunks[q_base + c];
            for r in 0..4 {
                for m in 0..m_words {
                    batch_consts.push(u128_to_f128(pre.w_crt_odd[r][m]));
                }
                for g in 0..4 {
                    batch_consts.push(u128_to_f128(pre.w_mod16[r][g]));
                }
                batch_consts.push(u128_to_f128(pre.bw_odd[r]));
            }
            batch_consts.push(F128::new(pre.bw_pow2, 0));
        }
        if tail_start < len {
            let col_ids = [4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 3];
            for slot in 0..4 {
                let ci = col_ids[slot];
                if ci >= num_cols {
                    continue;
                }
                for &cv in &tail_cols[ci] {
                    if cv != 0 {
                        batch_consts.push(F128::new(cv, 0));
                    }
                }
            }
        }
    }
    let (unique_consts, shard_buckets) = crate::circuit::prebucket_unique_consts(&batch_consts);

    CachedPublicExt2SlotDotMatrix {
        num_cols,
        len,
        num_quads,
        num_chunks,
        tail_start,
        chunks,
        tail_cols,
        unique_consts,
        shard_buckets,
    }
}

#[inline(always)]
fn u192_pack_odd_crt(hi: u64, lo: u128) -> u128 {
    crate::tables::small_crt_pack_odd_u192(hi, lo)
}

fn dot_public_matrix_with_ext2_slot_dot_cached(
    tb: &mut TraceBuilder<'_>,
    weights: &[CircuitExt2],
    cached: &std::sync::Arc<CachedPublicExt2SlotDotMatrix>,
) -> Vec<CircuitExt2> {
    let num_cols = cached.num_cols;
    if num_cols == 0 {
        return Vec::new();
    }
    let len = cached.len;
    assert_eq!(weights.len(), len);
    let zero_w = tb.pub_const(F128::ZERO);
    let m_words = SMALL_CRT_M;
    let num_chunks = cached.num_chunks;
    let num_quads = cached.num_quads;
    let tail_start = cached.tail_start;
    let u128_to_f128 = |v: u128| F128::new(v as u64, (v >> 64) as u64);

    // 1. Convert `weights.c0` and `weights.c1` into small prime-power CRT + Winograd self-biases
    //    ONCE per chunk (shared across all `num_quads` column quads!).
    struct XChunkWires {
        crt_odd: [[WireId; SMALL_CRT_M]; 2],
        mod16: [[WireId; 4]; 2],
        bx_odd: [WireId; 2],
        bx_pow2: [WireId; 2],
    }

    let x_chunk_base = tb.ext2_slot_dot_x_chunks.len() as u32;
    let mut x_nat: Vec<[[u64; SMALL_CRT_M]; 2]> = Vec::with_capacity(num_chunks);
    let mut x_wires: Vec<XChunkWires> = if tb.record_wiring {
        Vec::with_capacity(num_chunks)
    } else {
        Vec::new()
    };

    if num_chunks > 0 {
        tb.small_crt_chunk_rows.reserve(num_chunks * 2);
        tb.ext2_slot_dot_x_chunks.reserve(num_chunks);
        for c in 0..num_chunks {
            let base = c * m_words;
            let c0_w: [WireId; SMALL_CRT_M] = std::array::from_fn(|m| {
                let idx = base + m;
                if idx < len { weights[idx].c0 } else { zero_w }
            });
            let c1_w: [WireId; SMALL_CRT_M] = std::array::from_fn(|m| {
                let idx = base + m;
                if idx < len { weights[idx].c1 } else { zero_w }
            });
            let n0: [u64; SMALL_CRT_M] =
                std::array::from_fn(|m| tb.wires[c0_w[m].0 as usize].val.lo);
            let n1: [u64; SMALL_CRT_M] =
                std::array::from_fn(|m| tb.wires[c1_w[m].0 as usize].val.lo);
            let (x0_odd, x0_m16, bx0_odd, bx0_p2) = Fp64SmallCrtChunkTable::eval_outputs(&n0);
            let (x1_odd, x1_m16, bx1_odd, bx1_p2) = Fp64SmallCrtChunkTable::eval_outputs(&n1);

            tb.ext2_slot_dot_x_chunks.push(Ext2SlotDotXChunkPrecomp {
                x_crt_odd: [x0_odd, x1_odd],
                x_mod16: [x0_m16, x1_m16],
                bx_odd: [bx0_odd, bx1_odd],
                bx_pow2: [bx0_p2, bx1_p2],
            });
            x_nat.push([n0, n1]);

            let row0 = tb.small_crt_chunk_rows.len();
            tb.small_crt_chunk_rows.push(SmallCrtChunkRowData { x: n0 });
            let row1 = tb.small_crt_chunk_rows.len();
            tb.small_crt_chunk_rows.push(SmallCrtChunkRowData { x: n1 });

            if tb.record_wiring {
                let mut bind_half = |row: usize,
                                     in_w: &[WireId; SMALL_CRT_M],
                                     odd_vals: &[u128; SMALL_CRT_M],
                                     m16_vals: &[u128; 4],
                                     bx_o: u128,
                                     bx_p2: u16|
                 -> ([WireId; SMALL_CRT_M], [WireId; 4], WireId, WireId) {
                    let mut odd_w = [zero_w; SMALL_CRT_M];
                    for j in 0..SMALL_CRT_M {
                        tb.bind_gate(
                            in_w[j],
                            TableKind::Fp64SmallCrtChunk,
                            row,
                            Fp64SmallCrtChunkTable::X_START + j,
                        );
                        odd_w[j] = tb.new_wire(u128_to_f128(odd_vals[j]));
                        tb.bind_gate(
                            odd_w[j],
                            TableKind::Fp64SmallCrtChunk,
                            row,
                            Fp64SmallCrtChunkTable::X_CRT_ODD_START + j,
                        );
                    }
                    let mut m16_w = [zero_w; 4];
                    for g in 0..4 {
                        m16_w[g] = tb.new_wire(u128_to_f128(m16_vals[g]));
                        tb.bind_gate(
                            m16_w[g],
                            TableKind::Fp64SmallCrtChunk,
                            row,
                            Fp64SmallCrtChunkTable::X_MOD16_START + g,
                        );
                    }
                    let bx_ow = tb.new_wire(u128_to_f128(bx_o));
                    tb.bind_gate(
                        bx_ow,
                        TableKind::Fp64SmallCrtChunk,
                        row,
                        Fp64SmallCrtChunkTable::BX_ODD_WORD,
                    );
                    let bx_p2w = tb.new_wire(F128::new(u64::from(bx_p2), 0));
                    tb.bind_gate(
                        bx_p2w,
                        TableKind::Fp64SmallCrtChunk,
                        row,
                        Fp64SmallCrtChunkTable::BX_POW2_WORD,
                    );
                    (odd_w, m16_w, bx_ow, bx_p2w)
                };
                let (o0, m0, bo0, bp0) =
                    bind_half(row0, &c0_w, &x0_odd, &x0_m16, bx0_odd, bx0_p2);
                let (o1, m1, bo1, bp1) =
                    bind_half(row1, &c1_w, &x1_odd, &x1_m16, bx1_odd, bx1_p2);
                x_wires.push(XChunkWires {
                    crt_odd: [o0, o1],
                    mod16: [m0, m1],
                    bx_odd: [bo0, bo1],
                    bx_pow2: [bp0, bp1],
                });
            }
        }
    }

    let mut out = vec![CircuitExt2::zero(tb); num_cols];
    if num_chunks == 0 {
        for ci in 0..num_cols {
            for (off, &cv) in cached.tail_cols[ci].iter().enumerate() {
                if cv != 0 {
                    let cw = tb.pub_const(F128::new(cv, 0));
                    let t = CircuitExt2::mul_scalar(tb, weights[tail_start + off], cw);
                    out[ci] = CircuitExt2::add(tb, out[ci], t);
                }
            }
        }
        return out;
    }

    // 2. Compute per-quad CRT chunk accumulators & 256-MAC block reductions in parallel.
    struct QuadChunkTrace {
        acc_in_odd: [u128; 8],
        acc_in_pow2: u128,
        acc_out_odd: [u128; 8],
        acc_out_pow2: u128,
        flush: Option<QuadFlushTrace>,
    }
    struct QuadFlushTrace {
        acc_prev: [u64; 8],
        dot_u192: [(u64, u128); 8],
        dot_crt_odd: [u128; 8],
        dot_crt_pow2: u128,
        acc_next: [u64; 8],
    }

    let compute_quad = |q: usize| -> (Vec<QuadChunkTrace>, [u64; 8]) {
        let q_base = q * num_chunks;
        let mut acc_fp64 = [0u64; 8];
        let mut acc_crt_odd = [0u128; 8];
        let mut acc_crt_pow2 = 0u128;
        let mut dot_u192 = [(0u64, 0u128); 8];
        let mut res = Vec::with_capacity(num_chunks);

        for c in 0..num_chunks {
            let w_pre = &cached.chunks[q_base + c];
            let acc_in_odd = acc_crt_odd;
            let acc_in_pow2 = acc_crt_pow2;
            let mut next_odd = [0u128; 8];
            let mut next_p2 = [0u16; 8];
            for r in 0..4usize {
                for half in 0..2usize {
                    let lane = r * 2 + half;
                    let mut acc = dot_u192[lane];
                    for j in 0..m_words {
                        add_u192(&mut acc, (w_pre.w[r][j] as u128) * (x_nat[c][half][j] as u128));
                    }
                    dot_u192[lane] = acc;
                    next_odd[lane] = u192_pack_odd_crt(acc.0, acc.1);
                    next_p2[lane] = acc.1 as u16;
                }
            }
            let next_pow2 = small_crt_pack_8x16(next_p2);
            let is_flush = (c + 1) % SMALL_CRT_CHUNKS_PER_FLUSH == 0 || c + 1 == num_chunks;
            let flush = if is_flush {
                let mut acc_next = [0u64; 8];
                for lane in 0..8usize {
                    let mut total = dot_u192[lane];
                    add_u192(&mut total, acc_fp64[lane] as u128);
                    let (_q, rem) = div_rem_fp64_u192(total.0, total.1);
                    acc_next[lane] = rem;
                }
                let f = QuadFlushTrace {
                    acc_prev: acc_fp64,
                    dot_u192,
                    dot_crt_odd: next_odd,
                    dot_crt_pow2: next_pow2,
                    acc_next,
                };
                acc_fp64 = acc_next;
                acc_crt_odd = [0u128; 8];
                acc_crt_pow2 = 0u128;
                dot_u192 = [(0u64, 0u128); 8];
                Some(f)
            } else {
                acc_crt_odd = next_odd;
                acc_crt_pow2 = next_pow2;
                None
            };
            res.push(QuadChunkTrace {
                acc_in_odd,
                acc_in_pow2,
                acc_out_odd: next_odd,
                acc_out_pow2: next_pow2,
                flush,
            });
        }
        (res, acc_fp64)
    };

    let all_quads: Vec<(Vec<QuadChunkTrace>, [u64; 8])> = if num_quads >= 2 && num_chunks >= 2 {
        (0..num_quads).into_par_iter().map(compute_quad).collect()
    } else {
        (0..num_quads).map(compute_quad).collect()
    };

    // 3. Zero-clone registration of `Arc<CachedPublicExt2SlotDotMatrix>`!
    let mat_idx = tb.ext2_slot_dot_mats.len() as u32;
    tb.ext2_slot_dot_mats.push(std::sync::Arc::clone(cached));

    let num_flushes_per_quad = num_chunks.div_ceil(SMALL_CRT_CHUNKS_PER_FLUSH);
    tb.ext2_slot_dot_rows.reserve(num_quads * num_chunks);
    tb.crt_reduce_rows.reserve(num_quads * num_flushes_per_quad);

    if !tb.record_wiring {
        let tail_weights_non_const = (tail_start..len).all(|idx| {
            tb.const_u64(weights[idx].c0).is_none() && tb.const_u64(weights[idx].c1).is_none()
        });
        if tail_start == len || tail_weights_non_const {
            tb.pub_const_batch_prebucketed(&cached.unique_consts, &cached.shard_buckets);
            if num_quads * num_chunks >= 1024 {
                use rayon::prelude::ParallelExtend;
                let total_rows = num_quads * num_chunks;
                tb.ext2_slot_dot_rows.par_extend((0..total_rows).into_par_iter().map(|idx| {
                    let q = idx / num_chunks;
                    let c = idx - q * num_chunks;
                    let qc = &all_quads[q].0[c];
                    Ext2SlotDotRowData {
                        mat_idx,
                        chunk_idx: idx as u32,
                        x_chunk_idx: x_chunk_base + c as u32,
                        acc_in_odd: qc.acc_in_odd,
                        acc_in_pow2: qc.acc_in_pow2,
                    }
                }));
                for (quad_chunks, final_fp64) in &all_quads {
                    for qc in quad_chunks {
                        if let Some(ref f) = qc.flush {
                            tb.crt_reduce_rows.push(CrtReduceRowData {
                                acc_prev: f.acc_prev,
                                dot_u192: f.dot_u192,
                                dot_crt_odd: f.dot_crt_odd,
                                dot_crt_pow2: f.dot_crt_pow2,
                            });
                        }
                    }
                    let _ = final_fp64;
                }
            } else {
                for (q, (quad_chunks, _)) in all_quads.iter().enumerate() {
                    let q_base = (q * num_chunks) as u32;
                    for (c, qc) in quad_chunks.iter().enumerate() {
                        tb.ext2_slot_dot_rows.push(Ext2SlotDotRowData {
                            mat_idx,
                            chunk_idx: q_base + c as u32,
                            x_chunk_idx: x_chunk_base + c as u32,
                            acc_in_odd: qc.acc_in_odd,
                            acc_in_pow2: qc.acc_in_pow2,
                        });
                        if let Some(ref f) = qc.flush {
                            tb.crt_reduce_rows.push(CrtReduceRowData {
                                acc_prev: f.acc_prev,
                                dot_u192: f.dot_u192,
                                dot_crt_odd: f.dot_crt_odd,
                                dot_crt_pow2: f.dot_crt_pow2,
                            });
                        }
                    }
                }
            }
            for (q, (_, final_fp64)) in all_quads.iter().enumerate() {
                for slot in 0..4usize {
                    let ci = 4 * q + slot;
                    if ci < num_cols {
                        let packed_w = tb.new_wire(F128::new(
                            final_fp64[slot * 2],
                            final_fp64[slot * 2 + 1],
                        ));
                        let (c0, c1) = unpack_pair64(tb, packed_w);
                        out[ci] = CircuitExt2 { c0, c1 };
                        if tail_start < len {
                            for (off, &cv) in cached.tail_cols[ci].iter().enumerate() {
                                if cv != 0 {
                                    let cw = tb.pub_const(F128::new(cv, 0));
                                    let t = CircuitExt2::mul_scalar(tb, weights[tail_start + off], cw);
                                    out[ci] = CircuitExt2::add(tb, out[ci], t);
                                }
                            }
                        }
                    }
                }
            }
            return out;
        }

        // Fallback witness-only path (when some tail weight is a compile-time constant):
        for (q, (quad_chunks, final_fp64)) in all_quads.into_iter().enumerate() {
            let q_base = q * num_chunks;
            for (c, qc) in quad_chunks.into_iter().enumerate() {
                let pre = &cached.chunks[q_base + c];
                for r in 0..4 {
                    for m in 0..m_words {
                        let _ = tb.pub_const(u128_to_f128(pre.w_crt_odd[r][m]));
                    }
                    for g in 0..4 {
                        let _ = tb.pub_const(u128_to_f128(pre.w_mod16[r][g]));
                    }
                    let _ = tb.pub_const(u128_to_f128(pre.bw_odd[r]));
                }
                let _ = tb.pub_const(F128::new(pre.bw_pow2, 0));
                tb.ext2_slot_dot_rows.push(Ext2SlotDotRowData {
                    mat_idx,
                    chunk_idx: (q_base + c) as u32,
                    x_chunk_idx: x_chunk_base + c as u32,
                    acc_in_odd: qc.acc_in_odd,
                    acc_in_pow2: qc.acc_in_pow2,
                });
                if let Some(f) = qc.flush {
                    tb.crt_reduce_rows.push(CrtReduceRowData {
                        acc_prev: f.acc_prev,
                        dot_u192: f.dot_u192,
                        dot_crt_odd: f.dot_crt_odd,
                        dot_crt_pow2: f.dot_crt_pow2,
                    });
                }
            }
            for slot in 0..4usize {
                let ci = 4 * q + slot;
                if ci < num_cols {
                    let packed_w =
                        tb.new_wire(F128::new(final_fp64[slot * 2], final_fp64[slot * 2 + 1]));
                    let (c0, c1) = unpack_pair64(tb, packed_w);
                    out[ci] = CircuitExt2 { c0, c1 };
                    if tail_start < len {
                        for (off, &cv) in cached.tail_cols[ci].iter().enumerate() {
                            if cv != 0 {
                                let cw = tb.pub_const(F128::new(cv, 0));
                                let t = CircuitExt2::mul_scalar(tb, weights[tail_start + off], cw);
                                out[ci] = CircuitExt2::add(tb, out[ci], t);
                            }
                        }
                    }
                }
            }
        }
        return out;
    }

    // 4. Full wiring path (`record_wiring == true`):
    for (q, (quad_chunks, _)) in all_quads.into_iter().enumerate() {
        let q_base = q * num_chunks;
        let mut acc_fp64_wires = [zero_w; 4];
        let mut acc_crt_odd_wires = [zero_w; 8];
        let mut acc_crt_pow2_wire = zero_w;

        for (c, qc) in quad_chunks.into_iter().enumerate() {
            let pre = &cached.chunks[q_base + c];
            let mut w_crt_w = [[zero_w; SMALL_CRT_M]; 4];
            let mut w_mod16_w = [[zero_w; 4]; 4];
            let mut bw_odd_w = [zero_w; 4];
            for r in 0..4 {
                for m in 0..m_words {
                    w_crt_w[r][m] = tb.pub_const(u128_to_f128(pre.w_crt_odd[r][m]));
                }
                for g in 0..4 {
                    w_mod16_w[r][g] = tb.pub_const(u128_to_f128(pre.w_mod16[r][g]));
                }
                bw_odd_w[r] = tb.pub_const(u128_to_f128(pre.bw_odd[r]));
            }
            let bw_pow2_w = tb.pub_const(F128::new(pre.bw_pow2, 0));

            let dot_row = tb.ext2_slot_dot_rows.len();
            tb.ext2_slot_dot_rows.push(Ext2SlotDotRowData {
                mat_idx,
                chunk_idx: (q_base + c) as u32,
                x_chunk_idx: x_chunk_base + c as u32,
                acc_in_odd: qc.acc_in_odd,
                acc_in_pow2: qc.acc_in_pow2,
            });

            let xw = &x_wires[c];
            for j in 0..m_words {
                tb.bind_gate(
                    xw.crt_odd[0][j],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::X0_CRT_ODD_START + j,
                );
                tb.bind_gate(
                    xw.crt_odd[1][j],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::X1_CRT_ODD_START + j,
                );
            }
            for g in 0..4 {
                tb.bind_gate(
                    xw.mod16[0][g],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::X0_MOD16_START + g,
                );
                tb.bind_gate(
                    xw.mod16[1][g],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::X1_MOD16_START + g,
                );
            }
            for half in 0..2 {
                tb.bind_gate(
                    xw.bx_odd[half],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::BX_ODD_START + half,
                );
                tb.bind_gate(
                    xw.bx_pow2[half],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::BX_POW2_START + half,
                );
            }
            for r in 0..4 {
                for j in 0..m_words {
                    tb.bind_gate(
                        w_crt_w[r][j],
                        TableKind::Fp64Ext2SlotDot,
                        dot_row,
                        Fp64Ext2SlotDotTable::W_CRT_ODD_START + r * m_words + j,
                    );
                }
                for g in 0..4 {
                    tb.bind_gate(
                        w_mod16_w[r][g],
                        TableKind::Fp64Ext2SlotDot,
                        dot_row,
                        Fp64Ext2SlotDotTable::W_MOD16_START + r * 4 + g,
                    );
                }
                tb.bind_gate(
                    bw_odd_w[r],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::BW_ODD_START + r,
                );
            }
            tb.bind_gate(
                bw_pow2_w,
                TableKind::Fp64Ext2SlotDot,
                dot_row,
                Fp64Ext2SlotDotTable::BW_POW2_WORD,
            );
            for lane in 0..8 {
                tb.bind_gate(
                    acc_crt_odd_wires[lane],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::ACC_IN_ODD_START + lane,
                );
            }
            tb.bind_gate(
                acc_crt_pow2_wire,
                TableKind::Fp64Ext2SlotDot,
                dot_row,
                Fp64Ext2SlotDotTable::ACC_IN_POW2_WORD,
            );

            let mut next_odd_wires = [zero_w; 8];
            for lane in 0..8 {
                next_odd_wires[lane] = tb.new_wire(u128_to_f128(qc.acc_out_odd[lane]));
                tb.bind_gate(
                    next_odd_wires[lane],
                    TableKind::Fp64Ext2SlotDot,
                    dot_row,
                    Fp64Ext2SlotDotTable::ACC_OUT_ODD_START + lane,
                );
            }
            let next_pow2_wire = tb.new_wire(u128_to_f128(qc.acc_out_pow2));
            tb.bind_gate(
                next_pow2_wire,
                TableKind::Fp64Ext2SlotDot,
                dot_row,
                Fp64Ext2SlotDotTable::ACC_OUT_POW2_WORD,
            );

            if let Some(f) = qc.flush {
                let red_row = tb.crt_reduce_rows.len();
                tb.crt_reduce_rows.push(CrtReduceRowData {
                    acc_prev: f.acc_prev,
                    dot_u192: f.dot_u192,
                    dot_crt_odd: f.dot_crt_odd,
                    dot_crt_pow2: f.dot_crt_pow2,
                });
                for w in 0..4 {
                    tb.bind_gate(
                        acc_fp64_wires[w],
                        TableKind::Fp64CrtReduce,
                        red_row,
                        Fp64CrtReduceTable::ACC_PREV_START + w,
                    );
                }
                for lane in 0..8 {
                    tb.bind_gate(
                        next_odd_wires[lane],
                        TableKind::Fp64CrtReduce,
                        red_row,
                        Fp64CrtReduceTable::DOT_CRT_ODD_START + lane,
                    );
                }
                tb.bind_gate(
                    next_pow2_wire,
                    TableKind::Fp64CrtReduce,
                    red_row,
                    Fp64CrtReduceTable::DOT_CRT_POW2_WORD,
                );
                for w in 0..4 {
                    acc_fp64_wires[w] =
                        tb.new_wire(F128::new(f.acc_next[w * 2], f.acc_next[w * 2 + 1]));
                    tb.bind_gate(
                        acc_fp64_wires[w],
                        TableKind::Fp64CrtReduce,
                        red_row,
                        Fp64CrtReduceTable::ACC_NEXT_START + w,
                    );
                }
                acc_crt_odd_wires = [zero_w; 8];
                acc_crt_pow2_wire = zero_w;
            } else {
                acc_crt_odd_wires = next_odd_wires;
                acc_crt_pow2_wire = next_pow2_wire;
            }
        }

        for slot in 0..4usize {
            let ci = 4 * q + slot;
            if ci < num_cols {
                let (c0, c1) = unpack_pair64(tb, acc_fp64_wires[slot]);
                out[ci] = CircuitExt2 { c0, c1 };
                if tail_start < len {
                    for (off, &cv) in cached.tail_cols[ci].iter().enumerate() {
                        if cv != 0 {
                            let cw = tb.pub_const(F128::new(cv, 0));
                            let t = CircuitExt2::mul_scalar(tb, weights[tail_start + off], cw);
                            out[ci] = CircuitExt2::add(tb, out[ci], t);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Native Stage-B public binding for the batched `setup_exp.shared_matrix` MLE opening
/// at the Fiat-Shamir sumcheck challenge point `point` (LSB-first, `point.len() == log_len`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupMleBinding {
    pub log_len: usize,
    pub point: Vec<Fp64Ext2>,
    pub eval: Fp64Ext2,
}

pub(crate) fn build_eq_table_ext2_nat(r_lsb: &[Fp64Ext2]) -> Vec<Fp64Ext2> {
    let mut table = vec![Fp64Ext2::ONE];
    for &ri in r_lsb {
        let half = table.len();
        let mut next = vec![Fp64Ext2::ZERO; half * 2];
        for (j, &v) in table.iter().enumerate() {
            let hi = ext2_mul_nat(v, ri);
            let lo = ext2_sub_nat(v, hi);
            next[j] = lo;
            next[j + half] = hi;
        }
        table = next;
    }
    table
}

impl SetupMleBinding {
    /// Evaluates the multilinear extension of `setup_u64` (zero-padded to `2^log_len`) at
    /// `point` (LSB-first) natively on CPU (`< 0.5 ms` at `log_len = 21`).
    pub fn eval_setup_mle(
        setup_u64: &[u64],
        log_len: usize,
        point: &[Fp64Ext2],
    ) -> Option<Fp64Ext2> {
        if log_len == 0 || point.len() != log_len {
            return None;
        }
        let dom_len = 1usize.checked_shl(log_len as u32)?;
        if dom_len > setup_u64.len().next_power_of_two() {
            return None;
        }
        for p in point {
            if p.c0 >= FP64_MODULUS || p.c1 >= FP64_MODULUS {
                return None;
            }
        }
        let lo_bits = log_len / 2;
        let lo_len = 1usize << lo_bits;
        let eq_lo = build_eq_table_ext2_nat(&point[..lo_bits]);
        let eq_hi = build_eq_table_ext2_nat(&point[lo_bits..]);
        let active = setup_u64.len().min(dom_len);
        let active_hi = active.div_ceil(lo_len);

        let reduce_row = |hi: usize| -> Fp64Ext2 {
            let base = hi * lo_len;
            let end = (base + lo_len).min(active);
            let mut c0_hi = 0u64;
            let mut c0_lo = 0u128;
            let mut c1_hi = 0u64;
            let mut c1_lo = 0u128;
            for (j, &s) in setup_u64[base..end].iter().enumerate() {
                let e = eq_lo[j];
                let (n0, ov0) = c0_lo.overflowing_add((s as u128) * (e.c0 as u128));
                c0_lo = n0;
                c0_hi += ov0 as u64;
                let (n1, ov1) = c1_lo.overflowing_add((s as u128) * (e.c1 as u128));
                c1_lo = n1;
                c1_hi += ov1 as u64;
            }
            let row_dot = Fp64Ext2::new(
                div_rem_fp64_u192(c0_hi, c0_lo).1,
                div_rem_fp64_u192(c1_hi, c1_lo).1,
            );
            ext2_mul_nat(eq_hi[hi], row_dot)
        };

        let total = if active_hi >= 64 {
            (0..active_hi)
                .into_par_iter()
                .map(reduce_row)
                .reduce(|| Fp64Ext2::ZERO, ext2_add_nat)
        } else {
            let mut acc = Fp64Ext2::ZERO;
            for hi in 0..active_hi {
                acc = ext2_add_nat(acc, reduce_row(hi));
            }
            acc
        };
        Some(total)
    }

    pub fn verify_against_setup(&self, setup_u64: &[u64]) -> bool {
        if self.eval.c0 >= FP64_MODULUS || self.eval.c1 >= FP64_MODULUS {
            return false;
        }
        Self::eval_setup_mle(setup_u64, self.log_len, &self.point)
            .is_some_and(|exp| exp == self.eval)
    }
}

/// Deferred public `setup_exp.shared_matrix` projection batched and proven via in-circuit
/// Freivalds + degree-2 sumcheck at the end of `verify_akita_groups_proof_circuit`.
pub(crate) struct DeferredSetupDot {
    pub view_kind: u8,
    pub p0: usize,
    pub p1: usize,
    pub p2: usize,
    pub weights: Vec<CircuitExt2>,
    pub outputs: Vec<CircuitExt2>,
}

/// Evaluates `sum_{i=0..vals.len()} vals[i] * eq(r_lsb, i)` (zero-padded to `2^r_lsb.len()`)
/// in-circuit using `O(vals.len() + r_lsb.len())` `Ext2Mul` gates with no `eq` table allocation.
fn mle_eval_prefix_circuit(
    tb: &mut TraceBuilder<'_>,
    vals: &[CircuitExt2],
    r_lsb: &[CircuitExt2],
) -> CircuitExt2 {
    if vals.is_empty() {
        return CircuitExt2::zero(tb);
    }
    assert!(vals.len() <= (1usize << r_lsb.len()));
    let one_c = CircuitExt2::one(tb);
    let mut cur: Vec<CircuitExt2> = vals.to_vec();
    for &rb in r_lsb {
        let one_m_rb = CircuitExt2::sub(tb, one_c, rb);
        let len = cur.len();
        let next_len = len.div_ceil(2);
        let num_pairs = len / 2;
        if !tb.record_wiring
            && num_pairs >= 1024
            && !tb.is_shared_const_wire(rb.c0)
            && !tb.is_shared_const_wire(rb.c1)
            && cur
                .iter()
                .all(|c| !tb.is_shared_const_wire(c.c0) && !tb.is_shared_const_wire(c.c1))
        {
            let mut next = Vec::with_capacity(next_len);
            // Emit pair 0 through the canonical helpers so `pub_const(3)` / `pub_const(0)` are
            // registered in exact sequential order.
            {
                let lo = cur[0];
                let hi = cur[1];
                let diff = CircuitExt2::sub(tb, hi, lo);
                let scaled = CircuitExt2::mul(tb, rb, diff);
                next.push(CircuitExt2::add(tb, lo, scaled));
            }
            let rb0 = tb.wires[rb.c0.0 as usize].val.lo;
            let rb1 = tb.wires[rb.c1.0 as usize].val.lo;
            let rem_pairs = num_pairs - 1;
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_pairs = (rem_pairs / (n_threads * 2)).clamp(256, 4096);
            let n_chunks = rem_pairs.div_ceil(chunk_pairs);
            let wires_ref = &tb.wires;
            let cur_ref = &cur;
            let chunk_outs: Vec<(Vec<AddSub2RowData>, Vec<Ext2MulRowData>, Vec<F128>)> =
                (0..n_chunks)
                    .into_par_iter()
                    .map(|ci| {
                        let p_lo = 1 + ci * chunk_pairs;
                        let p_hi = (p_lo + chunk_pairs).min(num_pairs);
                        let cnt = p_hi - p_lo;
                        let mut add_sub2 = Vec::with_capacity(cnt * 2);
                        let mut ext2_mul = Vec::with_capacity(cnt);
                        let mut out_vals = Vec::with_capacity(cnt * 2);
                        for p in p_lo..p_hi {
                            let lo = cur_ref[2 * p];
                            let hi = cur_ref[2 * p + 1];
                            let lo0 = wires_ref[lo.c0.0 as usize].val.lo;
                            let lo1 = wires_ref[lo.c1.0 as usize].val.lo;
                            let hi0 = wires_ref[hi.c0.0 as usize].val.lo;
                            let hi1 = wires_ref[hi.c1.0 as usize].val.lo;
                            let d0 = fp64_sub(hi0, lo0);
                            let d1 = fp64_sub(hi1, lo1);
                            let (_, _, s0, s1) = Fp64Ext2MulTable::advice(rb0, rb1, d0, d1);
                            let o0 = fp64_add(lo0, s0);
                            let o1 = fp64_add(lo1, s1);
                            add_sub2.push(AddSub2RowData {
                                a0: hi0,
                                b0: lo0,
                                is_sub0: true,
                                a1: hi1,
                                b1: lo1,
                                is_sub1: true,
                            });
                            add_sub2.push(AddSub2RowData {
                                a0: lo0,
                                b0: s0,
                                is_sub0: false,
                                a1: lo1,
                                b1: s1,
                                is_sub1: false,
                            });
                            ext2_mul.push(Ext2MulRowData {
                                a0: rb0,
                                a1: rb1,
                                b0: d0,
                                b1: d1,
                            });
                            out_vals.push(F128::new(o0, 0));
                            out_vals.push(F128::new(o1, 0));
                        }
                        (add_sub2, ext2_mul, out_vals)
                    })
                    .collect();
            tb.add_sub2_rows.reserve(rem_pairs * 2);
            tb.ext2_mul_rows.reserve(rem_pairs);
            tb.wires.reserve(rem_pairs * 2);
            tb.is_shared_const.reserve(rem_pairs * 2);
            for (mut as2, mut em, ov) in chunk_outs {
                tb.add_sub2_rows.append(&mut as2);
                tb.ext2_mul_rows.append(&mut em);
                let base = tb.push_new_wires_bulk(&ov);
                for k in 0..(ov.len() / 2) {
                    let id = base + (2 * k) as u32;
                    next.push(CircuitExt2 {
                        c0: WireId(id),
                        c1: WireId(id + 1),
                    });
                }
            }
            if (len & 1) == 1 {
                next.push(CircuitExt2::mul(tb, cur[len - 1], one_m_rb));
            }
            cur = next;
            continue;
        }
        let mut next = Vec::with_capacity(next_len);
        let mut j = 0usize;
        while j + 1 < len {
            let lo = cur[j];
            let hi = cur[j + 1];
            let diff = CircuitExt2::sub(tb, hi, lo);
            let scaled = CircuitExt2::mul(tb, rb, diff);
            next.push(CircuitExt2::add(tb, lo, scaled));
            j += 2;
        }
        if j < len {
            next.push(CircuitExt2::mul(tb, cur[j], one_m_rb));
        }
        cur = next;
    }
    debug_assert_eq!(cur.len(), 1);
    cur[0]
}

/// Evaluates `eq(r_lsb, idx)` for a fixed compile-time integer index `idx`.
fn eval_eq_const_bits_circuit(
    tb: &mut TraceBuilder<'_>,
    r_lsb: &[CircuitExt2],
    idx: usize,
) -> CircuitExt2 {
    let one_c = CircuitExt2::one(tb);
    let mut acc = one_c;
    for (b, &rb) in r_lsb.iter().enumerate() {
        let factor = if (idx >> b) & 1 == 1 {
            rb
        } else {
            CircuitExt2::sub(tb, one_c, rb)
        };
        acc = CircuitExt2::mul(tb, acc, factor);
    }
    acc
}

/// Evaluates the degree-2 univariate polynomial defined by `(g(0), g(1), g(2))` at `r`.
fn eval_deg2_012_circuit(
    tb: &mut TraceBuilder<'_>,
    g0: CircuitExt2,
    g1: CircuitExt2,
    g2: CircuitExt2,
    r: CircuitExt2,
) -> CircuitExt2 {
    static INV2: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let inv2 = *INV2.get_or_init(|| fp64_pow_nat(2, FP64_MODULUS - 2));
    let inv2_w = tb.pub_const(F128::new(inv2, 0));
    let two_g1 = CircuitExt2::add(tb, g1, g1);
    let g2_m_2g1 = CircuitExt2::sub(tb, g2, two_g1);
    let num = CircuitExt2::add(tb, g2_m_2g1, g0);
    let c2 = CircuitExt2::mul_scalar(tb, num, inv2_w);
    let g1_m_g0 = CircuitExt2::sub(tb, g1, g0);
    let c1 = CircuitExt2::sub(tb, g1_m_g0, c2);
    let c2_r = CircuitExt2::mul(tb, c2, r);
    let t = CircuitExt2::add(tb, c2_r, c1);
    let t_r = CircuitExt2::mul(tb, t, r);
    CircuitExt2::add(tb, t_r, g0)
}

/// Batches all deferred `setup_exp.shared_matrix` projections with in-circuit Fiat-Shamir
/// Freivalds challenges and verifies the combined inner product via an in-circuit `m`-round
/// degree-2 sumcheck, binding the final evaluation point `r` and `S_tilde(r)` as Stage-B public
/// inputs verified natively against `setup_exp.shared_matrix`.
pub(crate) fn flush_deferred_setup_dots_sumcheck(
    tb: &mut TraceBuilder<'_>,
    setup_seed_wires: &[WireId; 4],
    tx_seed: CircuitExt2,
    terminal_sz_alpha: CircuitExt2,
) -> SetupMleBinding {
    let dots = std::mem::take(&mut tb.deferred_setup_dots);
    let (_, setup_arc) = tb
        .deferred_setup_native
        .take()
        .expect("deferred setup native slice must be active");
    assert!(!dots.is_empty(), "expected at least one deferred setup projection");

    let mut max_end = 0usize;
    let mut max_col_dim = 0usize;
    let mut num_betas = 0usize;
    for d in &dots {
        match d.view_kind {
            1 => {
                assert!(d.p1.is_power_of_two(), "vk=1 col dim must be power of 2");
                assert_eq!(d.weights.len(), d.p0);
                assert_eq!(d.outputs.len(), d.p1);
                max_end = max_end.max(d.p0 * d.p1);
                max_col_dim = max_col_dim.max(d.p1);
                num_betas += 1;
            }
            3 => {
                assert!(d.p2.is_power_of_two(), "vk=3 d_a must be power of 2");
                assert_eq!(d.weights.len(), d.p1);
                assert_eq!(d.outputs.len(), d.p0 * d.p2);
                max_end = max_end.max(d.p0 * d.p1 * d.p2);
                max_col_dim = max_col_dim.max(d.p2);
                num_betas += d.p0;
            }
            4 => {
                assert!(d.p1.is_power_of_two(), "vk=4 base_d must be power of 2");
                assert_eq!(d.outputs.len(), d.p1);
                max_end = max_end.max(d.p0 * d.p1);
                max_col_dim = max_col_dim.max(d.p1);
                num_betas += 1;
            }
            other => panic!("unsupported deferred setup view_kind {other}"),
        }
    }
    assert!(
        max_end <= setup_arc.len(),
        "deferred setup view end {max_end} exceeds setup len {}",
        setup_arc.len()
    );
    let m = max_end.next_power_of_two().ilog2().max(1) as usize;
    let dom_len = 1usize << m;

    // 1. Absorb setup seed, Akita transcript seed, terminal SZ alpha, and ALL claimed outputs
    //    into the in-circuit Fiat-Shamir sponge before squeezing any batching challenges.
    let mut fs = KeccakSpongeCircuit::new_standalone_verifier(tb, b"FLOCK-LNPS-SETUP-SUMCHECK");
    let total_out_elems: usize = dots.iter().map(|d| d.outputs.len()).sum();
    let mut absorb_words = Vec::with_capacity(8 + total_out_elems * 2);
    absorb_words.extend_from_slice(setup_seed_wires);
    absorb_words.push(tx_seed.c0);
    absorb_words.push(tx_seed.c1);
    absorb_words.push(terminal_sz_alpha.c0);
    absorb_words.push(terminal_sz_alpha.c1);
    for d in &dots {
        for y in &d.outputs {
            absorb_words.push(y.c0);
            absorb_words.push(y.c1);
        }
    }
    fs.absorb_u64_wires(tb, &absorb_words);

    let betas = fs.challenge_ext2(tb, num_betas);
    let u_vec = fs.challenge_ext2(tb, max_col_dim);

    // 2. Compute batched target `c_total = sum_t beta_t * <u, y^{(t)}>` in-circuit.
    let mut c_total = CircuitExt2::zero(tb);
    let mut beta_idx = 0usize;
    for d in &dots {
        match d.view_kind {
            1 | 4 => {
                let mut col_dot = CircuitExt2::zero(tb);
                for c in 0..d.p1 {
                    let term = CircuitExt2::mul(tb, u_vec[c], d.outputs[c]);
                    col_dot = CircuitExt2::add(tb, col_dot, term);
                }
                let scaled = CircuitExt2::mul(tb, betas[beta_idx], col_dot);
                c_total = CircuitExt2::add(tb, c_total, scaled);
                beta_idx += 1;
            }
            3 => {
                for row in 0..d.p0 {
                    let mut col_dot = CircuitExt2::zero(tb);
                    for k in 0..d.p2 {
                        let term = CircuitExt2::mul(tb, u_vec[k], d.outputs[row * d.p2 + k]);
                        col_dot = CircuitExt2::add(tb, col_dot, term);
                    }
                    let scaled = CircuitExt2::mul(tb, betas[beta_idx], col_dot);
                    c_total = CircuitExt2::add(tb, c_total, scaled);
                    beta_idx += 1;
                }
            }
            _ => unreachable!(),
        }
    }
    debug_assert_eq!(beta_idx, num_betas);

    // 3. Build native combined weight vector `W[0..2^m]` and run `m`-round degree-2 sumcheck.
    let is_shape = tb.mode == BuildMode::VerifierShape;
    let mut w_cur: Vec<Fp64Ext2> = if is_shape {
        Vec::new()
    } else {
        let betas_nat: Vec<Fp64Ext2> = betas.iter().map(|b| b.val(tb)).collect();
        let u_nat: Vec<Fp64Ext2> = u_vec.iter().map(|u| u.val(tb)).collect();
        let mut w_buf: Vec<Fp64Ext2> = Vec::with_capacity(dom_len);
        if dom_len >= 65_536 {
            w_buf
                .spare_capacity_mut()
                .par_chunks_mut(16_384)
                .for_each(|ch| {
                    for slot in ch {
                        slot.write(Fp64Ext2::ZERO);
                    }
                });
            // SAFETY: every element in `0..dom_len` was initialized above.
            unsafe {
                w_buf.set_len(dom_len);
            }
        } else {
            w_buf.resize(dom_len, Fp64Ext2::ZERO);
        }
        let mut bi = 0usize;
        for d in &dots {
            let w_nat: Vec<Fp64Ext2> = d.weights.iter().map(|w| w.val(tb)).collect();
            match d.view_kind {
                1 => {
                    let p0 = d.p0;
                    let p1 = d.p1;
                    let bu: Vec<Fp64Ext2> = (0..p1)
                        .map(|c| ext2_mul_nat(betas_nat[bi], u_nat[c]))
                        .collect();
                    bi += 1;
                    if p0 * p1 >= 32_768 {
                        w_buf[..p0 * p1]
                            .par_chunks_mut(p1)
                            .enumerate()
                            .for_each(|(j, dst)| {
                                let wj = w_nat[j];
                                if wj != Fp64Ext2::ZERO {
                                    for c in 0..p1 {
                                        dst[c] = ext2_add_nat(dst[c], ext2_mul_nat(wj, bu[c]));
                                    }
                                }
                            });
                    } else {
                        for j in 0..p0 {
                            let wj = w_nat[j];
                            if wj != Fp64Ext2::ZERO {
                                let base = j * p1;
                                for c in 0..p1 {
                                    w_buf[base + c] =
                                        ext2_add_nat(w_buf[base + c], ext2_mul_nat(wj, bu[c]));
                                }
                            }
                        }
                    }
                }
                3 => {
                    let n_a = d.p0;
                    let n_a_cols = d.p1;
                    let d_a = d.p2;
                    let bi_base = bi;
                    bi += n_a;
                    let row_stride = n_a_cols * d_a;
                    if n_a > 1 && n_a * row_stride >= 16_384 {
                        w_buf[..n_a * row_stride]
                            .par_chunks_mut(row_stride)
                            .enumerate()
                            .for_each(|(row, row_dst)| {
                                let bu: Vec<Fp64Ext2> = (0..d_a)
                                    .map(|k| ext2_mul_nat(betas_nat[bi_base + row], u_nat[k]))
                                    .collect();
                                for col in 0..n_a_cols {
                                    let wc = w_nat[col];
                                    if wc != Fp64Ext2::ZERO {
                                        let dst = &mut row_dst[col * d_a..(col + 1) * d_a];
                                        for k in 0..d_a {
                                            dst[k] = ext2_add_nat(dst[k], ext2_mul_nat(wc, bu[k]));
                                        }
                                    }
                                }
                            });
                    } else {
                        for row in 0..n_a {
                            let bu: Vec<Fp64Ext2> = (0..d_a)
                                .map(|k| ext2_mul_nat(betas_nat[bi_base + row], u_nat[k]))
                                .collect();
                            for col in 0..n_a_cols {
                                let wc = w_nat[col];
                                if wc != Fp64Ext2::ZERO {
                                    let base = (row * n_a_cols + col) * d_a;
                                    for k in 0..d_a {
                                        w_buf[base + k] =
                                            ext2_add_nat(w_buf[base + k], ext2_mul_nat(wc, bu[k]));
                                    }
                                }
                            }
                        }
                    }
                }
                4 => {
                    let p1 = d.p1;
                    let ratio = d.p2 >> 16;
                    let chunk = d.p2 & 0xFFFF;
                    let bu: Vec<Fp64Ext2> = (0..p1)
                        .map(|c| ext2_mul_nat(betas_nat[bi], u_nat[c]))
                        .collect();
                    bi += 1;
                    let group_stride = ratio * p1;
                    if w_nat.len() * p1 >= 16_384 && group_stride > 0 {
                        let span = w_buf.len().min(w_nat.len() * group_stride);
                        w_buf[..span]
                            .par_chunks_mut(group_stride)
                            .enumerate()
                            .for_each(|(t, grp)| {
                                let wt = w_nat[t];
                                if wt != Fp64Ext2::ZERO {
                                    let dst = &mut grp[chunk * p1..(chunk + 1) * p1];
                                    for c in 0..p1 {
                                        dst[c] = ext2_add_nat(dst[c], ext2_mul_nat(wt, bu[c]));
                                    }
                                }
                            });
                    } else {
                        for (t, &wt) in w_nat.iter().enumerate() {
                            if wt != Fp64Ext2::ZERO {
                                let base = (t * ratio + chunk) * p1;
                                for c in 0..p1 {
                                    w_buf[base + c] =
                                        ext2_add_nat(w_buf[base + c], ext2_mul_nat(wt, bu[c]));
                                }
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        w_buf
    };
    let mut w_next: Vec<Fp64Ext2> = Vec::new();
    let mut s_cur: Vec<Fp64Ext2> = Vec::new();
    let mut s_next: Vec<Fp64Ext2> = Vec::new();

    let mut claim = c_total;
    let mut r_wires = Vec::with_capacity(m);
    let mut r_nat = Vec::with_capacity(m);
    let setup_slice = setup_arc.as_slice();
    let setup_len = setup_slice.len();

    // Deferred 3-channel `u192` accumulator for `sum_k a_k * b_k` in `Fp64Ext2` (`u^2 = 2`).
    #[derive(Clone, Copy, Default)]
    struct Ext2Acc {
        c00: (u64, u128),
        c11: (u64, u128),
        c01: (u64, u128),
    }
    impl Ext2Acc {
        #[inline(always)]
        fn add_prod(&mut self, a: Fp64Ext2, b: Fp64Ext2) {
            let a0 = a.c0 as u128;
            let a1 = a.c1 as u128;
            let b0 = b.c0 as u128;
            let b1 = b.c1 as u128;
            add_u192(&mut self.c00, a0 * b0);
            add_u192(&mut self.c11, a1 * b1);
            add_u192(&mut self.c01, a0 * b1);
            add_u192(&mut self.c01, a1 * b0);
        }
        #[inline(always)]
        fn finish(self) -> Fp64Ext2 {
            let r00 = div_rem_fp64_u192(self.c00.0, self.c00.1).1;
            let r11 = div_rem_fp64_u192(self.c11.0, self.c11.1).1;
            let r01 = div_rem_fp64_u192(self.c01.0, self.c01.1).1;
            Fp64Ext2::new(fp64_add(r00, fp64_add(r11, r11)), r01)
        }
    }

    #[inline(always)]
    fn fold_ext2(a0: Fp64Ext2, a1: Fp64Ext2, r: Fp64Ext2) -> Fp64Ext2 {
        ext2_add_nat(a0, ext2_mul_nat(r, ext2_sub_nat(a1, a0)))
    }

    #[inline(always)]
    fn fold_base(s0: u64, s1: u64, r: Fp64Ext2) -> Fp64Ext2 {
        let diff = fp64_sub(s1, s0);
        Fp64Ext2::new(
            fp64_add(s0, fp64_mul(r.c0, diff)),
            fp64_mul(r.c1, diff),
        )
    }

    #[inline(always)]
    fn accum_eval_pair(
        g0_acc: &mut Ext2Acc,
        g2_acc: &mut Ext2Acc,
        w0: Fp64Ext2,
        w1: Fp64Ext2,
        s0: Fp64Ext2,
        s1: Fp64Ext2,
    ) {
        g0_acc.add_prod(w0, s0);
        let w2 = Fp64Ext2::new(
            fp64_sub(fp64_add(w1.c0, w1.c0), w0.c0),
            fp64_sub(fp64_add(w1.c1, w1.c1), w0.c1),
        );
        let s2 = Fp64Ext2::new(
            fp64_sub(fp64_add(s1.c0, s1.c0), s0.c0),
            fp64_sub(fp64_add(s1.c1, s1.c1), s0.c1),
        );
        g2_acc.add_prod(w2, s2);
    }

    // Round 0 evaluation (base-field `setup_slice`); subsequent rounds' `(g0, g2)` are fused
    // directly into the previous round's folding pass with two-buffer ping-pong reuse.
    let (mut next_g0, mut next_g2) = if is_shape {
        (Fp64Ext2::ZERO, Fp64Ext2::ZERO)
    } else {
        let half = dom_len / 2;
        let eval_r0 = |range: std::ops::Range<usize>| -> (Fp64Ext2, Fp64Ext2) {
            let mut a0_c0 = (0u64, 0u128);
            let mut a0_c1 = (0u64, 0u128);
            let mut a2_c0 = (0u64, 0u128);
            let mut a2_c1 = (0u64, 0u128);
            for j in range {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let w0 = w_cur[i0];
                let w1 = w_cur[i1];
                let s0 = if i0 < setup_len { setup_slice[i0] } else { 0 };
                let s1 = if i1 < setup_len { setup_slice[i1] } else { 0 };
                if s0 != 0 {
                    add_u192(&mut a0_c0, (w0.c0 as u128) * (s0 as u128));
                    add_u192(&mut a0_c1, (w0.c1 as u128) * (s0 as u128));
                }
                let s2 = fp64_sub(fp64_add(s1, s1), s0);
                if s2 != 0 {
                    let w2_c0 = fp64_sub(fp64_add(w1.c0, w1.c0), w0.c0);
                    let w2_c1 = fp64_sub(fp64_add(w1.c1, w1.c1), w0.c1);
                    add_u192(&mut a2_c0, (w2_c0 as u128) * (s2 as u128));
                    add_u192(&mut a2_c1, (w2_c1 as u128) * (s2 as u128));
                }
            }
            (
                Fp64Ext2::new(
                    div_rem_fp64_u192(a0_c0.0, a0_c0.1).1,
                    div_rem_fp64_u192(a0_c1.0, a0_c1.1).1,
                ),
                Fp64Ext2::new(
                    div_rem_fp64_u192(a2_c0.0, a2_c0.1).1,
                    div_rem_fp64_u192(a2_c1.0, a2_c1.1).1,
                ),
            )
        };
        if half >= 8_192 {
            let n_chunks = (rayon::current_num_threads() * 2).max(1);
            let chunk = half.div_ceil(n_chunks);
            (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let lo = ci * chunk;
                    let hi = (lo + chunk).min(half);
                    if lo >= hi {
                        (Fp64Ext2::ZERO, Fp64Ext2::ZERO)
                    } else {
                        eval_r0(lo..hi)
                    }
                })
                .reduce(
                    || (Fp64Ext2::ZERO, Fp64Ext2::ZERO),
                    |(x0, x2), (y0, y2)| (ext2_add_nat(x0, y0), ext2_add_nat(x2, y2)),
                )
        } else {
            eval_r0(0..half)
        }
    };

    for round in 0..m {
        let (g0_nat, g2_nat) = if is_shape {
            (Fp64Ext2::ZERO, Fp64Ext2::ZERO)
        } else {
            (next_g0, next_g2)
        };

        let g0 = CircuitExt2::from_canonical_witness(tb, g0_nat);
        let g2 = CircuitExt2::from_canonical_witness(tb, g2_nat);
        let g1 = CircuitExt2::sub(tb, claim, g0);
        let msg_words = [g0.c0, g0.c1, g2.c0, g2.c1];
        fs.absorb_u64_wires(tb, &msg_words);
        let ri = fs.challenge_ext2(tb, 1)[0];
        claim = eval_deg2_012_circuit(tb, g0, g1, g2, ri);

        let ri_nat = ri.val(tb);
        r_wires.push(ri);
        r_nat.push(ri_nat);

        if !is_shape {
            let cur_len = dom_len >> round;
            let half = cur_len / 2;
            if round + 1 == m {
                debug_assert_eq!(half, 1);
                w_cur[0] = fold_ext2(w_cur[0], w_cur[1], ri_nat);
                if round == 0 {
                    let s0 = if 0 < setup_len { setup_slice[0] } else { 0 };
                    let s1 = if 1 < setup_len { setup_slice[1] } else { 0 };
                    s_cur = vec![fold_base(s0, s1, ri_nat)];
                } else {
                    s_cur[0] = fold_ext2(s_cur[0], s_cur[1], ri_nat);
                }
            } else if round == 0 {
                let pairs = half / 2;
                w_next = Vec::with_capacity(half);
                s_cur = Vec::with_capacity(half);
                let w_src = &w_cur[..cur_len];
                if half >= 4_096 {
                    let n_chunks = (rayon::current_num_threads() * 2).max(1);
                    let chunk_pairs = pairs.div_ceil(n_chunks).max(1);
                    let chunk_elems = chunk_pairs * 2;
                    let (g0_sum, g2_sum) = w_next
                        .spare_capacity_mut()
                        .par_chunks_mut(chunk_elems)
                        .zip(s_cur.spare_capacity_mut().par_chunks_mut(chunk_elems))
                        .enumerate()
                        .map(|(ci, (wd, sd))| {
                            let base_j = ci * chunk_elems;
                            let mut g0_acc = Ext2Acc::default();
                            let mut g2_acc = Ext2Acc::default();
                            let local_pairs = wd.len() / 2;
                            for p in 0..local_pairs {
                                let i0 = 2 * (base_j + 2 * p);
                                let fw0 = fold_ext2(w_src[i0], w_src[i0 + 1], ri_nat);
                                let fw1 = fold_ext2(w_src[i0 + 2], w_src[i0 + 3], ri_nat);
                                let s0 = if i0 < setup_len { setup_slice[i0] } else { 0 };
                                let s1 = if i0 + 1 < setup_len { setup_slice[i0 + 1] } else { 0 };
                                let s2 = if i0 + 2 < setup_len { setup_slice[i0 + 2] } else { 0 };
                                let s3 = if i0 + 3 < setup_len { setup_slice[i0 + 3] } else { 0 };
                                let fs0 = fold_base(s0, s1, ri_nat);
                                let fs1 = fold_base(s2, s3, ri_nat);
                                wd[2 * p].write(fw0);
                                wd[2 * p + 1].write(fw1);
                                sd[2 * p].write(fs0);
                                sd[2 * p + 1].write(fs1);
                                accum_eval_pair(&mut g0_acc, &mut g2_acc, fw0, fw1, fs0, fs1);
                            }
                            (g0_acc.finish(), g2_acc.finish())
                        })
                        .reduce(
                            || (Fp64Ext2::ZERO, Fp64Ext2::ZERO),
                            |(x0, x2), (y0, y2)| (ext2_add_nat(x0, y0), ext2_add_nat(x2, y2)),
                        );
                    next_g0 = g0_sum;
                    next_g2 = g2_sum;
                } else {
                    let wd = w_next.spare_capacity_mut();
                    let sd = s_cur.spare_capacity_mut();
                    let mut g0_acc = Ext2Acc::default();
                    let mut g2_acc = Ext2Acc::default();
                    for p in 0..pairs {
                        let i0 = 4 * p;
                        let fw0 = fold_ext2(w_src[i0], w_src[i0 + 1], ri_nat);
                        let fw1 = fold_ext2(w_src[i0 + 2], w_src[i0 + 3], ri_nat);
                        let s0 = if i0 < setup_len { setup_slice[i0] } else { 0 };
                        let s1 = if i0 + 1 < setup_len { setup_slice[i0 + 1] } else { 0 };
                        let s2 = if i0 + 2 < setup_len { setup_slice[i0 + 2] } else { 0 };
                        let s3 = if i0 + 3 < setup_len { setup_slice[i0 + 3] } else { 0 };
                        let fs0 = fold_base(s0, s1, ri_nat);
                        let fs1 = fold_base(s2, s3, ri_nat);
                        wd[2 * p].write(fw0);
                        wd[2 * p + 1].write(fw1);
                        sd[2 * p].write(fs0);
                        sd[2 * p + 1].write(fs1);
                        accum_eval_pair(&mut g0_acc, &mut g2_acc, fw0, fw1, fs0, fs1);
                    }
                    next_g0 = g0_acc.finish();
                    next_g2 = g2_acc.finish();
                }
                // SAFETY: every element in `0..half` of `w_next` and `s_cur` was initialized above.
                unsafe {
                    w_next.set_len(half);
                    s_cur.set_len(half);
                }
                std::mem::swap(&mut w_cur, &mut w_next);
            } else {
                let pairs = half / 2;
                let init_s_next = s_next.len() < half;
                if init_s_next {
                    s_next = Vec::with_capacity(half);
                }
                let w_src = &w_cur[..cur_len];
                let s_src = &s_cur[..cur_len];
                if half >= 4_096 {
                    let n_chunks = (rayon::current_num_threads() * 2).max(1);
                    let chunk_pairs = pairs.div_ceil(n_chunks).max(1);
                    let chunk_elems = chunk_pairs * 2;
                    let (g0_sum, g2_sum) = if init_s_next {
                        w_next[..half]
                            .par_chunks_mut(chunk_elems)
                            .zip(s_next.spare_capacity_mut().par_chunks_mut(chunk_elems))
                            .enumerate()
                            .map(|(ci, (wd, sd))| {
                                let base_j = ci * chunk_elems;
                                let mut g0_acc = Ext2Acc::default();
                                let mut g2_acc = Ext2Acc::default();
                                let local_pairs = wd.len() / 2;
                                for p in 0..local_pairs {
                                    let i0 = 2 * (base_j + 2 * p);
                                    let fw0 = fold_ext2(w_src[i0], w_src[i0 + 1], ri_nat);
                                    let fw1 = fold_ext2(w_src[i0 + 2], w_src[i0 + 3], ri_nat);
                                    let fs0 = fold_ext2(s_src[i0], s_src[i0 + 1], ri_nat);
                                    let fs1 = fold_ext2(s_src[i0 + 2], s_src[i0 + 3], ri_nat);
                                    wd[2 * p] = fw0;
                                    wd[2 * p + 1] = fw1;
                                    sd[2 * p].write(fs0);
                                    sd[2 * p + 1].write(fs1);
                                    accum_eval_pair(&mut g0_acc, &mut g2_acc, fw0, fw1, fs0, fs1);
                                }
                                (g0_acc.finish(), g2_acc.finish())
                            })
                            .reduce(
                                || (Fp64Ext2::ZERO, Fp64Ext2::ZERO),
                                |(x0, x2), (y0, y2)| (ext2_add_nat(x0, y0), ext2_add_nat(x2, y2)),
                            )
                    } else {
                        w_next[..half]
                            .par_chunks_mut(chunk_elems)
                            .zip(s_next[..half].par_chunks_mut(chunk_elems))
                            .enumerate()
                            .map(|(ci, (wd, sd))| {
                                let base_j = ci * chunk_elems;
                                let mut g0_acc = Ext2Acc::default();
                                let mut g2_acc = Ext2Acc::default();
                                let local_pairs = wd.len() / 2;
                                for p in 0..local_pairs {
                                    let i0 = 2 * (base_j + 2 * p);
                                    let fw0 = fold_ext2(w_src[i0], w_src[i0 + 1], ri_nat);
                                    let fw1 = fold_ext2(w_src[i0 + 2], w_src[i0 + 3], ri_nat);
                                    let fs0 = fold_ext2(s_src[i0], s_src[i0 + 1], ri_nat);
                                    let fs1 = fold_ext2(s_src[i0 + 2], s_src[i0 + 3], ri_nat);
                                    wd[2 * p] = fw0;
                                    wd[2 * p + 1] = fw1;
                                    sd[2 * p] = fs0;
                                    sd[2 * p + 1] = fs1;
                                    accum_eval_pair(&mut g0_acc, &mut g2_acc, fw0, fw1, fs0, fs1);
                                }
                                (g0_acc.finish(), g2_acc.finish())
                            })
                            .reduce(
                                || (Fp64Ext2::ZERO, Fp64Ext2::ZERO),
                                |(x0, x2), (y0, y2)| (ext2_add_nat(x0, y0), ext2_add_nat(x2, y2)),
                            )
                    };
                    next_g0 = g0_sum;
                    next_g2 = g2_sum;
                } else {
                    let mut g0_acc = Ext2Acc::default();
                    let mut g2_acc = Ext2Acc::default();
                    if init_s_next {
                        let sd = s_next.spare_capacity_mut();
                        for p in 0..pairs {
                            let i0 = 4 * p;
                            let fw0 = fold_ext2(w_src[i0], w_src[i0 + 1], ri_nat);
                            let fw1 = fold_ext2(w_src[i0 + 2], w_src[i0 + 3], ri_nat);
                            let fs0 = fold_ext2(s_src[i0], s_src[i0 + 1], ri_nat);
                            let fs1 = fold_ext2(s_src[i0 + 2], s_src[i0 + 3], ri_nat);
                            w_next[2 * p] = fw0;
                            w_next[2 * p + 1] = fw1;
                            sd[2 * p].write(fs0);
                            sd[2 * p + 1].write(fs1);
                            accum_eval_pair(&mut g0_acc, &mut g2_acc, fw0, fw1, fs0, fs1);
                        }
                    } else {
                        for p in 0..pairs {
                            let i0 = 4 * p;
                            let fw0 = fold_ext2(w_src[i0], w_src[i0 + 1], ri_nat);
                            let fw1 = fold_ext2(w_src[i0 + 2], w_src[i0 + 3], ri_nat);
                            let fs0 = fold_ext2(s_src[i0], s_src[i0 + 1], ri_nat);
                            let fs1 = fold_ext2(s_src[i0 + 2], s_src[i0 + 3], ri_nat);
                            w_next[2 * p] = fw0;
                            w_next[2 * p + 1] = fw1;
                            s_next[2 * p] = fs0;
                            s_next[2 * p + 1] = fs1;
                            accum_eval_pair(&mut g0_acc, &mut g2_acc, fw0, fw1, fs0, fs1);
                        }
                    }
                    next_g0 = g0_acc.finish();
                    next_g2 = g2_acc.finish();
                }
                if init_s_next {
                    // SAFETY: every element in `0..half` of `s_next` was initialized above.
                    unsafe {
                        s_next.set_len(half);
                    }
                }
                std::mem::swap(&mut w_cur, &mut w_next);
                std::mem::swap(&mut s_cur, &mut s_next);
            }
        }
    }

    // 4. Evaluate `W_tilde(r)` completely in-circuit from the Akita weight wires, `betas`, `u_vec`, `r_wires`.
    let mut u_mle_cache: BTreeMap<usize, CircuitExt2> = BTreeMap::new();
    let get_u_mle = |tb: &mut TraceBuilder<'_>,
                     cache: &mut BTreeMap<usize, CircuitExt2>,
                     k: usize|
     -> CircuitExt2 {
        if let Some(&v) = cache.get(&k) {
            return v;
        }
        let v = mle_eval_prefix_circuit(tb, &u_vec[..(1usize << k)], &r_wires[..k]);
        cache.insert(k, v);
        v
    };

    let mut w_eval = CircuitExt2::zero(tb);
    let mut beta_idx = 0usize;
    for d in &dots {
        match d.view_kind {
            1 => {
                let k1 = d.p1.ilog2() as usize;
                let u_ev = get_u_mle(tb, &mut u_mle_cache, k1);
                let w_row_ev = mle_eval_prefix_circuit(tb, &d.weights, &r_wires[k1..m]);
                let bu = CircuitExt2::mul(tb, betas[beta_idx], u_ev);
                let term = CircuitExt2::mul(tb, bu, w_row_ev);
                w_eval = CircuitExt2::add(tb, w_eval, term);
                beta_idx += 1;
            }
            3 => {
                let n_a = d.p0;
                let n_a_cols = d.p1;
                let k2 = d.p2.ilog2() as usize;
                let u_ev = get_u_mle(tb, &mut u_mle_cache, k2);
                let beta_slice = &betas[beta_idx..beta_idx + n_a];
                beta_idx += n_a;
                let row_col_ev = if n_a_cols.is_power_of_two() {
                    let k1 = n_a_cols.ilog2() as usize;
                    let col_ev = mle_eval_prefix_circuit(tb, &d.weights, &r_wires[k2..k2 + k1]);
                    let row_ev = mle_eval_prefix_circuit(tb, beta_slice, &r_wires[k2 + k1..m]);
                    CircuitExt2::mul(tb, row_ev, col_ev)
                } else {
                    let mut flat = Vec::with_capacity(n_a * n_a_cols);
                    for &br in beta_slice {
                        for &wc in &d.weights {
                            flat.push(CircuitExt2::mul(tb, br, wc));
                        }
                    }
                    mle_eval_prefix_circuit(tb, &flat, &r_wires[k2..m])
                };
                let term = CircuitExt2::mul(tb, row_col_ev, u_ev);
                w_eval = CircuitExt2::add(tb, w_eval, term);
            }
            4 => {
                let required = d.p0;
                let k1 = d.p1.ilog2() as usize;
                let ratio = d.p2 >> 16;
                let chunk = d.p2 & 0xFFFF;
                let u_ev = get_u_mle(tb, &mut u_mle_cache, k1);
                let w_row_ev = if ratio.is_power_of_two() {
                    let kr = ratio.ilog2() as usize;
                    let eq_chunk = eval_eq_const_bits_circuit(tb, &r_wires[k1..k1 + kr], chunk);
                    let sub_ev = mle_eval_prefix_circuit(tb, &d.weights, &r_wires[k1 + kr..m]);
                    CircuitExt2::mul(tb, eq_chunk, sub_ev)
                } else {
                    let mut expanded = vec![CircuitExt2::zero(tb); required];
                    for (t, &wt) in d.weights.iter().enumerate() {
                        expanded[t * ratio + chunk] = wt;
                    }
                    mle_eval_prefix_circuit(tb, &expanded, &r_wires[k1..m])
                };
                let bu = CircuitExt2::mul(tb, betas[beta_idx], u_ev);
                let term = CircuitExt2::mul(tb, bu, w_row_ev);
                w_eval = CircuitExt2::add(tb, w_eval, term);
                beta_idx += 1;
            }
            _ => unreachable!(),
        }
    }

    if tb.mode == BuildMode::Honest {
        debug_assert_eq!(w_eval.val(tb), w_cur[0], "in-circuit W_tilde(r) mismatch");
    }

    // 5. Bind `r_wires` and `S_tilde(r)` as Stage-B public inputs and check `claim == W_tilde(r) * S_tilde(r)`.
    for &ri in &r_wires {
        crate::fold_sponge_circuit::bind_ext2_as_public(tb, ri);
    }
    let s_eval_nat = if is_shape { Fp64Ext2::ZERO } else { s_cur[0] };
    if tb.mode == BuildMode::Honest {
        debug_assert_eq!(
            SetupMleBinding::eval_setup_mle(setup_slice, m, &r_nat),
            Some(s_eval_nat),
            "SetupMleBinding::eval_setup_mle parity mismatch"
        );
    }
    let s_eval_w = crate::fold_sponge_circuit::alloc_public_ext2(tb, s_eval_nat);
    let rhs = CircuitExt2::mul(tb, w_eval, s_eval_w);
    CircuitExt2::assert_eq(tb, claim, rhs);

    SetupMleBinding {
        log_len: m,
        point: r_nat,
        eval: s_eval_nat,
    }
}

/// Evaluates `num_cols` public-setup-matrix views against `weights`.
///
/// When deferred setup sumcheck mode is active on `tb`, witnesses the projection outputs directly
/// from the native `setup_exp.shared_matrix` slice and records the claim for batched Freivalds +
/// in-circuit sumcheck verification at the end of `verify_akita_groups_proof_circuit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_public_setup_view_with_ext2_slot_dot(
    tb: &mut TraceBuilder<'_>,
    _wcrt: &WeightCrtTable,
    weights: &[CircuitExt2],
    setup_seed: [u8; 32],
    setup_len: usize,
    view_kind: u8,
    p0: usize,
    p1: usize,
    p2: usize,
    build_cols: impl FnOnce() -> Vec<Vec<u64>>,
) -> Vec<CircuitExt2> {
    if matches!(view_kind, 1 | 3 | 4) {
        if let Some((active_seed, setup_arc)) = tb.deferred_setup_native.as_ref() {
            if *active_seed == setup_seed && setup_arc.len() == setup_len {
                let setup_arc = std::sync::Arc::clone(setup_arc);
                let num_cols = match view_kind {
                    1 | 4 => p1,
                    3 => p0 * p2,
                    _ => unreachable!(),
                };
                let y_nat: Vec<Fp64Ext2> = if tb.mode == BuildMode::VerifierShape {
                    vec![Fp64Ext2::ZERO; num_cols]
                } else {
                    let w_nat: Vec<Fp64Ext2> = weights.iter().map(|w| w.val(tb)).collect();
                    let s = setup_arc.as_slice();
                    match view_kind {
                        1 => {
                            let reduce_rows = |range: std::ops::Range<usize>| -> Vec<((u64, u128), (u64, u128))> {
                                let mut acc = vec![((0u64, 0u128), (0u64, 0u128)); p1];
                                for j in range {
                                    let wj = w_nat[j];
                                    if wj == Fp64Ext2::ZERO {
                                        continue;
                                    }
                                    let row = &s[j * p1..(j + 1) * p1];
                                    let wc0 = wj.c0 as u128;
                                    let wc1 = wj.c1 as u128;
                                    for c in 0..p1 {
                                        let sv = row[c] as u128;
                                        add_u192(&mut acc[c].0, wc0 * sv);
                                        add_u192(&mut acc[c].1, wc1 * sv);
                                    }
                                }
                                acc
                            };
                            let acc = if p0 * p1 >= 65_536 {
                                let n_chunks = (rayon::current_num_threads() * 2).max(1);
                                let chunk = p0.div_ceil(n_chunks);
                                (0..n_chunks)
                                    .into_par_iter()
                                    .map(|ci| {
                                        let lo = ci * chunk;
                                        let hi = (lo + chunk).min(p0);
                                        if lo >= hi {
                                            vec![((0u64, 0u128), (0u64, 0u128)); p1]
                                        } else {
                                            reduce_rows(lo..hi)
                                        }
                                    })
                                    .reduce(
                                        || vec![((0u64, 0u128), (0u64, 0u128)); p1],
                                        |mut a, b| {
                                            for c in 0..p1 {
                                                let (l0, ov0) = a[c].0.1.overflowing_add(b[c].0.1);
                                                a[c].0.1 = l0;
                                                a[c].0.0 += b[c].0.0 + ov0 as u64;
                                                let (l1, ov1) = a[c].1.1.overflowing_add(b[c].1.1);
                                                a[c].1.1 = l1;
                                                a[c].1.0 += b[c].1.0 + ov1 as u64;
                                            }
                                            a
                                        },
                                    )
                            } else {
                                reduce_rows(0..p0)
                            };
                            acc.into_iter()
                                .map(|(a0, a1)| {
                                    Fp64Ext2::new(
                                        div_rem_fp64_u192(a0.0, a0.1).1,
                                        div_rem_fp64_u192(a1.0, a1.1).1,
                                    )
                                })
                                .collect()
                        }
                        3 => {
                            let eval_row = |row: usize| -> Vec<Fp64Ext2> {
                                let mut acc = vec![((0u64, 0u128), (0u64, 0u128)); p2];
                                for col in 0..p1 {
                                    let wc = w_nat[col];
                                    if wc == Fp64Ext2::ZERO {
                                        continue;
                                    }
                                    let base = (row * p1 + col) * p2;
                                    let wc0 = wc.c0 as u128;
                                    let wc1 = wc.c1 as u128;
                                    for k in 0..p2 {
                                        let sv = s[base + k] as u128;
                                        add_u192(&mut acc[k].0, wc0 * sv);
                                        add_u192(&mut acc[k].1, wc1 * sv);
                                    }
                                }
                                acc.into_iter()
                                    .map(|(a0, a1)| {
                                        Fp64Ext2::new(
                                            div_rem_fp64_u192(a0.0, a0.1).1,
                                            div_rem_fp64_u192(a1.0, a1.1).1,
                                        )
                                    })
                                    .collect()
                            };
                            if p0 > 1 && p0 * p1 * p2 >= 16_384 {
                                let rows: Vec<Vec<Fp64Ext2>> =
                                    (0..p0).into_par_iter().map(eval_row).collect();
                                let mut out = Vec::with_capacity(p0 * p2);
                                for r in rows {
                                    out.extend_from_slice(&r);
                                }
                                out
                            } else {
                                let mut out = Vec::with_capacity(p0 * p2);
                                for row in 0..p0 {
                                    out.extend_from_slice(&eval_row(row));
                                }
                                out
                            }
                        }
                        4 => {
                            let ratio = p2 >> 16;
                            let chunk = p2 & 0xFFFF;
                            let reduce_t = |range: std::ops::Range<usize>| -> Vec<((u64, u128), (u64, u128))> {
                                let mut acc = vec![((0u64, 0u128), (0u64, 0u128)); p1];
                                for t in range {
                                    let wt = w_nat[t];
                                    if wt == Fp64Ext2::ZERO {
                                        continue;
                                    }
                                    let b_idx = t * ratio + chunk;
                                    let row = &s[b_idx * p1..(b_idx + 1) * p1];
                                    let wc0 = wt.c0 as u128;
                                    let wc1 = wt.c1 as u128;
                                    for c in 0..p1 {
                                        let sv = row[c] as u128;
                                        add_u192(&mut acc[c].0, wc0 * sv);
                                        add_u192(&mut acc[c].1, wc1 * sv);
                                    }
                                }
                                acc
                            };
                            let acc = if w_nat.len() * p1 >= 65_536 {
                                let n_chunks = (rayon::current_num_threads() * 2).max(1);
                                let step = w_nat.len().div_ceil(n_chunks);
                                (0..n_chunks)
                                    .into_par_iter()
                                    .map(|ci| {
                                        let lo = ci * step;
                                        let hi = (lo + step).min(w_nat.len());
                                        if lo >= hi {
                                            vec![((0u64, 0u128), (0u64, 0u128)); p1]
                                        } else {
                                            reduce_t(lo..hi)
                                        }
                                    })
                                    .reduce(
                                        || vec![((0u64, 0u128), (0u64, 0u128)); p1],
                                        |mut a, b| {
                                            for c in 0..p1 {
                                                let (l0, ov0) = a[c].0.1.overflowing_add(b[c].0.1);
                                                a[c].0.1 = l0;
                                                a[c].0.0 += b[c].0.0 + ov0 as u64;
                                                let (l1, ov1) = a[c].1.1.overflowing_add(b[c].1.1);
                                                a[c].1.1 = l1;
                                                a[c].1.0 += b[c].1.0 + ov1 as u64;
                                            }
                                            a
                                        },
                                    )
                            } else {
                                reduce_t(0..w_nat.len())
                            };
                            acc.into_iter()
                                .map(|(a0, a1)| {
                                    Fp64Ext2::new(
                                        div_rem_fp64_u192(a0.0, a0.1).1,
                                        div_rem_fp64_u192(a1.0, a1.1).1,
                                    )
                                })
                                .collect()
                        }
                        _ => unreachable!(),
                    }
                };
                let outputs: Vec<CircuitExt2> = y_nat
                    .into_iter()
                    .map(|v| CircuitExt2::from_canonical_witness(tb, v))
                    .collect();
                tb.deferred_setup_dots.push(DeferredSetupDot {
                    view_kind,
                    p0,
                    p1,
                    p2,
                    weights: weights.to_vec(),
                    outputs: outputs.clone(),
                });
                return outputs;
            }
        }
    }

    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    type ViewKey = ([u8; 32], usize, u8, usize, usize, usize);
    static CACHE: OnceLock<Mutex<HashMap<ViewKey, Arc<CachedPublicExt2SlotDotMatrix>>>> =
        OnceLock::new();
    let key: ViewKey = (setup_seed, setup_len, view_kind, p0, p1, p2);
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cached = {
        let guard = map.lock().unwrap();
        guard.get(&key).cloned()
    };
    let cached = match cached {
        Some(c) => c,
        None => {
            let cols = build_cols();
            let built = Arc::new(build_cached_public_ext2_slot_dot_matrix(&cols));
            let mut guard = map.lock().unwrap();
            Arc::clone(guard.entry(key).or_insert(built))
        }
    };
    dot_public_matrix_with_ext2_slot_dot_cached(tb, weights, &cached)
}

pub(crate) fn dot_public_matrix_with_ext2_slot_dot(
    tb: &mut TraceBuilder<'_>,
    _wcrt: &WeightCrtTable,
    weights: &[CircuitExt2],
    pub_cols: &[Vec<u64>],
) -> Vec<CircuitExt2> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    let num_cols = pub_cols.len();
    if num_cols == 0 {
        return Vec::new();
    }
    let len = weights.len();
    for col in pub_cols {
        assert_eq!(col.len(), len);
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(&(num_cols as u64).to_le_bytes());
    hasher.update(&(len as u64).to_le_bytes());
    for col in pub_cols {
        // SAFETY: `[u64]` is plain little-endian bytes on x86_64/aarch64 Linux.
        let bytes = unsafe {
            std::slice::from_raw_parts(col.as_ptr() as *const u8, col.len() * std::mem::size_of::<u64>())
        };
        hasher.update(bytes);
    }
    let key: [u8; 32] = *hasher.finalize().as_bytes();

    static CACHE: OnceLock<Mutex<HashMap<[u8; 32], Arc<CachedPublicExt2SlotDotMatrix>>>> =
        OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cached = {
        let guard = map.lock().unwrap();
        guard.get(&key).cloned()
    };
    let cached = match cached {
        Some(c) => c,
        None => {
            let built = Arc::new(build_cached_public_ext2_slot_dot_matrix(pub_cols));
            let mut guard = map.lock().unwrap();
            Arc::clone(guard.entry(key).or_insert(built))
        }
    };
    dot_public_matrix_with_ext2_slot_dot_cached(tb, weights, &cached)
}

/// Unpacks a packed `PairPack64` wire `p = F128(lo, hi)` into `(lo_w, hi_w)` constrained via `PairPack64`.
#[inline]
pub(crate) fn unpack_pair64(tb: &mut TraceBuilder<'_>, pair_wire: WireId) -> (WireId, WireId) {
    let val = tb.wires[pair_wire.0 as usize].val;
    let lo_w = tb.new_wire(F128::new(val.lo, 0));
    let hi_w = tb.new_wire(F128::new(val.hi, 0));
    let packed = tb.emit_pair_pack(lo_w, hi_w);
    tb.assert_eq_wires(packed, pair_wire);
    (lo_w, hi_w)
}

/// Splits a `u64` wire `x` into `(lo, hi)` masked by `low_mask` / `!low_mask`.
pub(crate) fn split_u64_masked(tb: &mut TraceBuilder<'_>, x: WireId, low_mask: u64) -> (WireId, WireId) {
    let x_val = tb.wires[x.0 as usize].val.lo;
    let hi_mask = !low_mask;
    let lo_val = x_val & low_mask;
    let hi_val = x_val & hi_mask;
    let lo_w = tb.new_wire(F128::new(lo_val, 0));
    let hi_w = tb.new_wire(F128::new(hi_val, 0));
    let lo_m_w = tb.pub_const(F128::new(low_mask, 0));
    let hi_m_w = tb.pub_const(F128::new(hi_mask, 0));
    tb.emit_word_check(lo_w, hi_m_w, 1);
    tb.emit_word_check(hi_w, lo_m_w, 1);
    let recomb = tb.emit_xor(lo_w, hi_w);
    tb.assert_eq_wires(recomb, x);
    (lo_w, hi_w)
}

/// Splits `x` into true `(lo32, hi32)` each in `[0, 2^32)`, where `x == lo32 | (hi32 << 32)`.
pub(crate) fn split_u64_halves32(tb: &mut TraceBuilder<'_>, x: WireId) -> (WireId, WireId) {
    let x_val = tb.wires[x.0 as usize].val.lo;
    let lo32_val = x_val & 0xFFFF_FFFF;
    let hi32_val = x_val >> 32;
    let lo32_w = tb.new_wire(F128::new(lo32_val, 0));
    let hi32_w = tb.new_wire(F128::new(hi32_val, 0));
    let upper_zero_mask = tb.pub_const(F128::new(0xFFFF_FFFF_0000_0000, 0));
    tb.emit_word_check(lo32_w, upper_zero_mask, 1);
    tb.emit_word_check(hi32_w, upper_zero_mask, 1);
    let pow32 = tb.pub_const(F128::new(1u64 << 32, 0));
    let hi_shifted = tb.emit_mul(hi32_w, pow32);
    let recomb = tb.emit_xor(lo32_w, hi_shifted);
    tb.assert_eq_wires(recomb, x);
    (lo32_w, hi32_w)
}

/// Combines `(lo32, hi32)` (`0 <= lo32, hi32 < 2^32`) into `lo32 | (hi32 << 32)`.
pub(crate) fn pack_u64_halves32(tb: &mut TraceBuilder<'_>, lo32: WireId, hi32: WireId) -> WireId {
    let pow32 = tb.pub_const(F128::new(1u64 << 32, 0));
    let hi_shifted = tb.emit_mul(hi32, pow32);
    tb.emit_xor(lo32, hi_shifted)
}

// ---------------------------------------------------------------------------
// Keccak-f[1600] Overwrite Duplex Sponge (`spongefish::instantiations::Keccak`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum KeccakLaneSlot {
    Packed,
    Wire(WireId),
}

/// In-circuit verifier transcript implementing `spongefish::DuplexSponge<KeccakF1600, 200, 136>`
/// (overwrite mode, rate = 136 bytes = 17 `u64` lanes, capacity = 64 bytes = 8 `u64` lanes).
pub(crate) struct KeccakSpongeCircuit {
    pairs: [WireId; 13],
    lanes: [KeccakLaneSlot; 25],
    pair_dirty: [bool; 13],
    absorb_pos: usize,
    squeeze_pos: usize,
    pub proof_cursor: usize,
}

impl KeccakSpongeCircuit {
    pub const RATE_BYTES: usize = 136;

    /// Batch-invariant canonical session initializer:
    /// `session = b"LNPS-AKITA-AGG-DOM" (18 B) || N (8 B LE) || D_pub (32 B)` (`58 B`).
    /// Binds `d_pub` (`[F128; 2]` public input wires) directly into the sponge without
    /// batch-specific `pub_const`s, handling the exact 2-byte shift (`66 = 64 + 2`).
    pub(crate) fn new_standalone_verifier_with_session(
        tb: &mut TraceBuilder<'_>,
        n: usize,
        d_pub: [WireId; 2],
    ) -> Self {
        const DOMAIN_STAGEA: &[u8; 18] = b"LNPS-AKITA-AGG-DOM";
        Self::new_standalone_verifier_with_domain_session(tb, DOMAIN_STAGEA, n, d_pub)
    }

    fn new_standalone_verifier_with_domain_session(
        tb: &mut TraceBuilder<'_>,
        domain: &[u8; 18],
        n: usize,
        d_pub: [WireId; 2],
    ) -> Self {
        let zero_w = tb.pub_const(F128::ZERO);
        let mut s = Self {
            pairs: [zero_w; 13],
            lanes: [KeccakLaneSlot::Wire(zero_w); 25],
            pair_dirty: [false; 13],
            absorb_pos: 0,
            squeeze_pos: Self::RATE_BYTES,
            proof_cursor: 0,
        };
        let session_id =
            spongefish::derive_session_id::<jolt_transcript::Shake128>(&STANDALONE_SESSION_TAG);
        let n_bytes = (n as u64).to_le_bytes();
        let session_len = domain.len() + 8 + 32; // 58 bytes

        // Bytes 0..64 (8 u64 words): session_id (32) || session_len (8) || dom (18) || n[0..6] (6)
        let mut prefix64 = [0u8; 64];
        prefix64[0..32].copy_from_slice(session_id.as_bytes());
        prefix64[32..40].copy_from_slice(&(session_len as u64).to_le_bytes());
        prefix64[40..58].copy_from_slice(domain);
        prefix64[58..64].copy_from_slice(&n_bytes[0..6]);
        s.absorb_public_bytes(tb, &prefix64);

        // Bytes 64..104 (5 u64 words): n[6..8] (2) || d[0..32] (32) || 0u8 * 6 (6)
        // Split each 64-bit limb of d_pub into `(lo48, hi16)` with `d_k == lo48_k ^ (hi16_k << 48)`.
        // Both `hi16 * 2^48 <= (2^16 - 1) * 2^48 < p` and `lo48 * 2^16 <= (2^48 - 1) * 2^16 < p`
        // NEVER wrap mod `p`, so XOR on disjoint bit ranges is exact for ALL `u64` values!
        let (d0, d1) = unpack_pair64(tb, d_pub[0]);
        let (d2, d3) = unpack_pair64(tb, d_pub[1]);
        let d_limbs = [d0, d1, d2, d3];
        let mask_hi16 = tb.pub_const(F128::new(!0xFFFFu64, 0));
        let mask_lo48 = tb.pub_const(F128::new(!((1u64 << 48) - 1), 0));
        let pow48 = tb.pub_const(F128::new(1u64 << 48, 0));
        let pow16 = tb.pub_const(F128::new(1u64 << 16, 0));

        let mut lo48s = [zero_w; 4];
        let mut hi16s = [zero_w; 4];
        for (i, &dw) in d_limbs.iter().enumerate() {
            let dv = tb.wires[dw.0 as usize].val.lo;
            let lo48_v = dv & ((1u64 << 48) - 1);
            let hi16_v = dv >> 48;
            let lo48_w = tb.new_wire(F128::new(lo48_v, 0));
            let hi16_w = tb.new_wire(F128::new(hi16_v, 0));
            tb.emit_word_check(lo48_w, mask_lo48, 1);
            tb.emit_word_check(hi16_w, mask_hi16, 1);
            let hi_shifted = tb.emit_mul(hi16_w, pow48);
            let recon = tb.emit_xor(lo48_w, hi_shifted);
            tb.assert_eq_wires(recon, dw);
            lo48s[i] = lo48_w;
            hi16s[i] = hi16_w;
        }
        let n67 = u64::from(u16::from_le_bytes([n_bytes[6], n_bytes[7]]));
        let n67_w = tb.pub_const(F128::new(n67, 0));
        let w8 = {
            let sh = tb.emit_mul(lo48s[0], pow16);
            tb.emit_xor(n67_w, sh)
        };
        let w9 = {
            let sh = tb.emit_mul(lo48s[1], pow16);
            tb.emit_xor(hi16s[0], sh)
        };
        let w10 = {
            let sh = tb.emit_mul(lo48s[2], pow16);
            tb.emit_xor(hi16s[1], sh)
        };
        let w11 = {
            let sh = tb.emit_mul(lo48s[3], pow16);
            tb.emit_xor(hi16s[2], sh)
        };
        let w12 = hi16s[3];
        s.absorb_u64_wires(tb, &[w8, w9, w10, w11, w12]);
        s
    }

    /// Initializes the standalone Akita/Stage-A verifier channel matching
    /// `akita_transcript::new_verifier_channel(session, proof)`.
    pub(crate) fn new_standalone_verifier(tb: &mut TraceBuilder<'_>, session: &[u8]) -> Self {
        let zero_w = tb.pub_const(F128::ZERO);
        let mut s = Self {
            pairs: [zero_w; 13],
            lanes: [KeccakLaneSlot::Wire(zero_w); 25],
            pair_dirty: [false; 13],
            absorb_pos: 0,
            squeeze_pos: Self::RATE_BYTES,
            proof_cursor: 0,
        };
        let session_id =
            spongefish::derive_session_id::<jolt_transcript::Shake128>(&STANDALONE_SESSION_TAG);
        let mut init_bytes = Vec::with_capacity(32 + 8 + session.len().next_multiple_of(8));
        init_bytes.extend_from_slice(session_id.as_bytes());
        init_bytes.extend_from_slice(&(session.len() as u64).to_le_bytes());
        init_bytes.extend_from_slice(session);
        init_bytes.resize(32 + 8 + session.len().next_multiple_of(8), 0);
        s.absorb_public_bytes(tb, &init_bytes);
        s
    }

    fn ensure_lane_wire(&mut self, tb: &mut TraceBuilder<'_>, idx: usize) -> WireId {
        match self.lanes[idx] {
            KeccakLaneSlot::Wire(w) => w,
            KeccakLaneSlot::Packed => {
                let p = idx / 2;
                let (lo_w, hi_w) = unpack_pair64(tb, self.pairs[p]);
                self.lanes[2 * p] = KeccakLaneSlot::Wire(lo_w);
                if 2 * p + 1 < 25 {
                    self.lanes[2 * p + 1] = KeccakLaneSlot::Wire(hi_w);
                }
                if idx % 2 == 0 { lo_w } else { hi_w }
            }
        }
    }

    fn write_lane_wire(&mut self, tb: &mut TraceBuilder<'_>, idx: usize, w: WireId) {
        let sibling = idx ^ 1;
        if sibling < 25 && matches!(self.lanes[sibling], KeccakLaneSlot::Packed) {
            let _ = self.ensure_lane_wire(tb, sibling);
        }
        self.lanes[idx] = KeccakLaneSlot::Wire(w);
        self.pair_dirty[idx / 2] = true;
    }

    fn flush_pairs(&mut self, tb: &mut TraceBuilder<'_>) {
        let zero_w = tb.pub_const(F128::ZERO);
        for p in 0..13 {
            if self.pair_dirty[p] {
                let lo = self.ensure_lane_wire(tb, 2 * p);
                let hi = if 2 * p + 1 < 25 {
                    self.ensure_lane_wire(tb, 2 * p + 1)
                } else {
                    zero_w
                };
                self.pairs[p] = tb.emit_pair_pack(lo, hi);
                self.pair_dirty[p] = false;
            }
        }
    }

    fn permute(&mut self, tb: &mut TraceBuilder<'_>) {
        self.flush_pairs(tb);
        self.pairs = tb.emit_keccak(&self.pairs);
        self.lanes = [KeccakLaneSlot::Packed; 25];
        self.pair_dirty = [false; 13];
    }

    pub(crate) fn absorb_public_bytes(&mut self, tb: &mut TraceBuilder<'_>, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let words: Vec<(WireId, usize)> = bytes
            .chunks(8)
            .map(|c| {
                let mut buf = [0u8; 8];
                buf[..c.len()].copy_from_slice(c);
                let w = tb.pub_const(F128::new(u64::from_le_bytes(buf), 0));
                (w, 8)
            })
            .collect();
        self.absorb_wire_chunks(tb, &words);
    }

    pub(crate) fn absorb_u64_wires(&mut self, tb: &mut TraceBuilder<'_>, words: &[WireId]) {
        if words.is_empty() {
            return;
        }
        let chunks: Vec<(WireId, usize)> = words.iter().map(|&w| (w, 8)).collect();
        self.absorb_wire_chunks(tb, &chunks);
    }

    pub(crate) fn absorb_padded_u64_wires(
        &mut self,
        tb: &mut TraceBuilder<'_>,
        words: &[WireId],
        bytes_total: usize,
    ) {
        if bytes_total == 0 {
            return;
        }
        let expected_words = bytes_total.div_ceil(8);
        assert_eq!(words.len(), expected_words);
        let chunks: Vec<(WireId, usize)> = words.iter().map(|&w| (w, 8)).collect();
        self.absorb_wire_chunks(tb, &chunks);
    }

    fn absorb_wire_chunks(&mut self, tb: &mut TraceBuilder<'_>, chunks: &[(WireId, usize)]) {
        self.squeeze_pos = Self::RATE_BYTES;
        for &(mut word_wire, mut rem_bytes) in chunks {
            while rem_bytes > 0 {
                if self.absorb_pos == Self::RATE_BYTES {
                    self.permute(tb);
                    self.absorb_pos = 0;
                }
                let lane_idx = self.absorb_pos / 8;
                let off = self.absorb_pos % 8;
                let take = rem_bytes.min(8 - off);
                if off == 0 && take == 8 {
                    self.write_lane_wire(tb, lane_idx, word_wire);
                } else if off == 0 && take == rem_bytes {
                    let low_mask = (1u64 << (8 * take)) - 1;
                    let hi_mask = !low_mask;
                    let old_lane = self.ensure_lane_wire(tb, lane_idx);
                    let (_, old_hi) = split_u64_masked(tb, old_lane, low_mask);
                    let hi_m_w = tb.pub_const(F128::new(hi_mask, 0));
                    tb.emit_word_check(word_wire, hi_m_w, 1);
                    let new_lane = tb.emit_xor(word_wire, old_hi);
                    self.write_lane_wire(tb, lane_idx, new_lane);
                } else {
                    assert!(
                        off == 4 && take == 4,
                        "unexpected byte misalignment off={off} take={take}"
                    );
                    let (in_lo32, in_hi32) = split_u64_halves32(tb, word_wire);
                    let old_lane = self.ensure_lane_wire(tb, lane_idx);
                    let (old_lo32, _) = split_u64_halves32(tb, old_lane);
                    let new_lane = pack_u64_halves32(tb, old_lo32, in_lo32);
                    self.write_lane_wire(tb, lane_idx, new_lane);
                    word_wire = in_hi32;
                }
                self.absorb_pos += take;
                rem_bytes -= take;
            }
        }
    }

    pub(crate) fn squeeze_u64_wires(&mut self, tb: &mut TraceBuilder<'_>, count: usize) -> Vec<WireId> {
        if count == 0 {
            return Vec::new();
        }
        assert_eq!(self.squeeze_pos % 8, 0);
        self.absorb_pos = 0;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            if self.squeeze_pos == Self::RATE_BYTES {
                self.squeeze_pos = 0;
                self.permute(tb);
            }
            let lane_idx = self.squeeze_pos / 8;
            let w = self.ensure_lane_wire(tb, lane_idx);
            out.push(w);
            self.squeeze_pos += 8;
        }
        out
    }

    pub(crate) fn bind_akita_instance(&mut self, tb: &mut TraceBuilder<'_>, descriptor: &[u8]) {
        let mut bytes = Vec::with_capacity(32 + 8 + descriptor.len().next_multiple_of(8));
        bytes.extend_from_slice(&PROTOCOL_TAG);
        bytes.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
        bytes.extend_from_slice(descriptor);
        bytes.resize(32 + 8 + descriptor.len().next_multiple_of(8), 0);
        self.absorb_public_bytes(tb, &bytes);
    }

    pub(crate) fn receive_field_group(
        &mut self,
        tb: &mut TraceBuilder<'_>,
        proof: &[u8],
        count: usize,
    ) -> Vec<WireId> {
        let mut words = Vec::with_capacity(count);
        let zero = tb.pub_const(F128::ZERO);
        for _ in 0..count {
            let v = u64::from_le_bytes(
                proof[self.proof_cursor..self.proof_cursor + 8]
                    .try_into()
                    .unwrap(),
            );
            self.proof_cursor += 8;
            assert!(v < FP64_MODULUS, "non-canonical Fp64 atom in proof");
            let w = tb.new_wire(F128::new(v, 0));
            tb.emit_word_check(w, zero, 2);
            words.push(w);
        }
        self.absorb_u64_wires(tb, &words);
        words
    }

    pub(crate) fn receive_ext2_group(
        &mut self,
        tb: &mut TraceBuilder<'_>,
        proof: &[u8],
        count: usize,
    ) -> Vec<CircuitExt2> {
        let words = self.receive_field_group(tb, proof, count * 2);
        words
            .chunks_exact(2)
            .map(|c| CircuitExt2 { c0: c[0], c1: c[1] })
            .collect()
    }

    pub(crate) fn public_extensions(&mut self, tb: &mut TraceBuilder<'_>, exts: &[CircuitExt2]) {
        let mut words = Vec::with_capacity(exts.len() * 2);
        for &e in exts {
            words.push(e.c0);
            words.push(e.c1);
        }
        self.absorb_u64_wires(tb, &words);
    }

    pub(crate) fn receive_byte_group(
        &mut self,
        tb: &mut TraceBuilder<'_>,
        proof: &[u8],
        byte_len: usize,
    ) -> (Vec<u8>, Vec<WireId>) {
        if byte_len == 0 {
            return (Vec::new(), Vec::new());
        }
        let raw = proof[self.proof_cursor..self.proof_cursor + byte_len].to_vec();
        self.proof_cursor += byte_len;
        let n_words = byte_len.div_ceil(8);
        let mut words = Vec::with_capacity(n_words);
        for w_idx in 0..n_words {
            let start = w_idx * 8;
            let end = (start + 8).min(byte_len);
            let mut buf = [0u8; 8];
            buf[..end - start].copy_from_slice(&raw[start..end]);
            let w = tb.new_wire(F128::new(u64::from_le_bytes(buf), 0));
            let rem = end - start;
            if rem < 8 {
                let hi_mask = !((1u64 << (8 * rem)) - 1);
                let mask_w = tb.pub_const(F128::new(hi_mask, 0));
                tb.emit_word_check(w, mask_w, 1);
            }
            words.push(w);
        }
        self.absorb_u64_wires(tb, &words);
        (raw, words)
    }

    pub(crate) fn receive_u128_bounded_u64_circuit(
        &mut self,
        tb: &mut TraceBuilder<'_>,
        proof: &[u8],
        cap: u64,
    ) -> WireId {
        let lo = u64::from_le_bytes(
            proof[self.proof_cursor..self.proof_cursor + 8]
                .try_into()
                .unwrap(),
        );
        let hi = u64::from_le_bytes(
            proof[self.proof_cursor + 8..self.proof_cursor + 16]
                .try_into()
                .unwrap(),
        );
        self.proof_cursor += 16;
        assert_eq!(hi, 0, "u128 physical L2 norm exceeds u64");
        assert!(lo <= cap, "physical L2 norm exceeds cap");
        let lo_w = tb.new_wire(F128::new(lo, 0));
        let cap_w = tb.pub_const(F128::new(cap, 0));
        tb.emit_word_check(lo_w, cap_w, 4);
        let zero_w = tb.pub_const(F128::ZERO);
        self.absorb_u64_wires(tb, &[lo_w, zero_w]);
        lo_w
    }

    pub(crate) fn receive_nonce_u32(&mut self, tb: &mut TraceBuilder<'_>, proof: &[u8]) -> (u32, WireId) {
        let mut val = 0u64;
        for i in 0..5usize {
            let byte = proof[self.proof_cursor];
            self.proof_cursor += 1;
            val |= u64::from(byte & 0x7f) << (7 * i);
            if byte & 0x80 == 0 {
                assert!(i == 0 || byte != 0, "non-canonical LEB128 nonce");
                let nonce = u32::try_from(val).expect("nonce u32 overflow");
                let w = tb.new_wire(F128::new(u64::from(nonce), 0));
                let mask_w = tb.pub_const(F128::new(!u64::from(u32::MAX), 0));
                tb.emit_word_check(w, mask_w, 1);
                self.absorb_u64_wires(tb, &[w]);
                return (nonce, w);
            }
        }
        panic!("truncated LEB128 u32 nonce");
    }

    pub(crate) fn check_grind(&mut self, tb: &mut TraceBuilder<'_>, proof: &[u8], bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        assert!(bits <= 57);
        let max_len = (bits as usize + 13) / 7;
        let last_nonce = u64::MAX >> (57 - bits);
        let mut val = 0u128;
        let mut nonce = None;
        for i in 0..max_len {
            let byte = proof[self.proof_cursor];
            self.proof_cursor += 1;
            val |= u128::from(byte & 0x7f) << (7 * i);
            if byte & 0x80 == 0 {
                assert!(i == 0 || byte != 0, "non-canonical PoW nonce");
                let n = u64::try_from(val).expect("PoW nonce u64");
                assert!(n <= last_nonce, "PoW nonce exceeds last_nonce");
                nonce = Some(n);
                break;
            }
        }
        let nonce = nonce.expect("PoW LEB128 exhausted");
        let nonce_w = tb.new_wire(F128::new(nonce, 0));
        let last_w = tb.pub_const(F128::new(last_nonce, 0));
        tb.emit_word_check(nonce_w, last_w, 4);
        self.absorb_u64_wires(tb, &[nonce_w]);
        let chk = self.squeeze_u64_wires(tb, 1)[0];
        let low_mask = (1u64 << bits) - 1;
        let mask_w = tb.pub_const(F128::new(low_mask, 0));
        tb.emit_word_check(chk, mask_w, 1);
        nonce
    }

    pub(crate) fn challenge_fp64(&mut self, tb: &mut TraceBuilder<'_>, count: usize) -> Vec<WireId> {
        if count == 0 {
            return Vec::new();
        }
        let n_cand = fp64_challenge_candidate_count(count);
        let cands = self.squeeze_u64_wires(tb, n_cand);
        let zero = tb.pub_const(F128::ZERO);

        let mut is_canons = Vec::with_capacity(n_cand);
        for &c in &cands {
            let (_, ic) = tb.emit_word_check(c, zero, 0);
            is_canons.push(ic);
        }

        let one = tb.pub_const(F128::ONE);
        let mut out = vec![zero; count];
        let max_rej = n_cand - count;
        if max_rej == 0 {
            for t in 0..count {
                tb.assert_eq_wires(is_canons[t], one);
                out[t] = cands[t];
            }
            return out;
        }
        let mut dp = vec![zero; count + 1];
        dp[0] = one;
        for j in 0..n_cand {
            let ic = is_canons[j];
            let lo_t = j.saturating_sub(max_rej);
            let hi_t = j.min(count);
            let next_hi = (j + 1).min(count);
            let mut dp_next = vec![zero; count + 1];

            // Compute `pick[t] = ic ? dp[t] : 0` for `t in lo_t..=hi_t.min(count - 1)` (2 per `Select256`),
            // then update `out[t] = pick[t] ? cands[j] : out[t]`.
            let pick_hi = hi_t.min(count - 1);
            if lo_t <= pick_hi {
                let mut t = lo_t;
                while t + 1 <= pick_hi {
                    let [p0, p1] = tb.emit_select256(ic, [dp[t], dp[t + 1]], [zero, zero]);
                    let [o0, _] = tb.emit_select256(p0, [cands[j], zero], [out[t], zero]);
                    let [o1, _] = tb.emit_select256(p1, [cands[j], zero], [out[t + 1], zero]);
                    out[t] = o0;
                    out[t + 1] = o1;
                    t += 2;
                }
                if t <= pick_hi {
                    let [p0, _] = tb.emit_select256(ic, [dp[t], zero], [zero, zero]);
                    let [o0, _] = tb.emit_select256(p0, [cands[j], zero], [out[t], zero]);
                    out[t] = o0;
                }
            }

            // Transition `dp_next[t] = ic ? prev[t] : dp[t]` for `t in lo_t..=next_hi` (2 per `Select256`).
            // For `t == count`, `prev[count] = dp[count - 1] + dp[count]` (mutually exclusive booleans).
            let mut t = lo_t;
            let prev_for = |tb: &mut TraceBuilder<'_>, dp: &[WireId], idx: usize| -> WireId {
                if idx == 0 {
                    zero
                } else if idx == count {
                    tb.emit_add_sub(dp[count - 1], dp[count], false)
                } else {
                    dp[idx - 1]
                }
            };
            while t + 1 <= next_hi {
                let a0 = prev_for(tb, &dp, t);
                let a1 = prev_for(tb, &dp, t + 1);
                let [d0, d1] = tb.emit_select256(ic, [a0, a1], [dp[t], dp[t + 1]]);
                dp_next[t] = d0;
                dp_next[t + 1] = d1;
                t += 2;
            }
            if t <= next_hi {
                let a0 = prev_for(tb, &dp, t);
                let [d0, _] = tb.emit_select256(ic, [a0, zero], [dp[t], zero]);
                dp_next[t] = d0;
            }

            dp = dp_next;
        }
        tb.assert_eq_wires(dp[count], one);
        out
    }

    pub(crate) fn challenge_ext2(&mut self, tb: &mut TraceBuilder<'_>, count: usize) -> Vec<CircuitExt2> {
        let base = self.challenge_fp64(tb, count * 2);
        base.chunks_exact(2)
            .map(|c| CircuitExt2 { c0: c[0], c1: c[1] })
            .collect()
    }

    pub(crate) fn check_eof(&self, proof: &[u8]) {
        assert_eq!(
            self.proof_cursor,
            proof.len(),
            "Akita Spongefish transcript has {} trailing unread bytes",
            proof.len().saturating_sub(self.proof_cursor)
        );
    }
}

// ---------------------------------------------------------------------------
// SHA3-256 & SHAKE256 in-circuit (`KeccakF1600` XOR absorb)
// ---------------------------------------------------------------------------

pub(crate) fn sha3_256_words_circuit(
    tb: &mut TraceBuilder<'_>,
    words: &[WireId],
    total_bytes: usize,
) -> [WireId; 4] {
    keccak_xof_core(tb, words, total_bytes, 0x06, 4)[..4]
        .try_into()
        .unwrap()
}

pub(crate) fn field_digest_circuit(tb: &mut TraceBuilder<'_>, values: &[WireId]) -> [WireId; 4] {
    let tag: [u8; 32] = jolt_transcript::protocol_tag(b"akita-pcs/field-digest/v8");
    let mut all = Vec::with_capacity(4 + values.len());
    for chunk in tag.chunks_exact(8) {
        all.push(tb.pub_const(F128::new(u64::from_le_bytes(chunk.try_into().unwrap()), 0)));
    }
    all.extend_from_slice(values);
    sha3_256_words_circuit(tb, &all, all.len() * 8)
}

pub(crate) fn commitment_digest_circuit(
    tb: &mut TraceBuilder<'_>,
    commitment_bytes: &[u8],
) -> ([WireId; 4], Vec<WireId>) {
    let mut msg = Vec::with_capacity(32 + commitment_bytes.len());
    msg.extend_from_slice(&COMMITMENT_DIGEST_TAG);
    msg.extend_from_slice(commitment_bytes);
    let n_words = msg.len().div_ceil(8);
    let mut words = Vec::with_capacity(n_words);
    for (idx, chunk) in msg.chunks(8).enumerate() {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let v = u64::from_le_bytes(buf);
        let w = if idx < 4 {
            tb.pub_const(F128::new(v, 0))
        } else {
            let w = tb.new_wire(F128::new(v, 0));
            if chunk.len() < 8 {
                let hi_mask = !((1u64 << (8 * chunk.len())) - 1);
                let mask_w = tb.pub_const(F128::new(hi_mask, 0));
                tb.emit_word_check(w, mask_w, 1);
            }
            w
        };
        words.push(w);
    }
    let digest = sha3_256_words_circuit(tb, &words, msg.len());
    (digest, words)
}

fn keccak_xof_core(
    tb: &mut TraceBuilder<'_>,
    words: &[WireId],
    total_bytes: usize,
    domain_sep: u8,
    squeeze_words: usize,
) -> Vec<WireId> {
    const RATE_BYTES: usize = 136;
    const RATE_WORDS: usize = 17;
    let zero_w = tb.pub_const(F128::ZERO);

    let full_bytes_words = total_bytes / 8;
    let rem_bytes = total_bytes % 8;

    let mut pairs = [zero_w; 13];
    let mut lanes = [zero_w; 25];

    let flush_permute = |tb: &mut TraceBuilder<'_>, lanes: &mut [WireId; 25], pairs: &mut [WireId; 13]| {
        for p in 0..12 {
            pairs[p] = tb.emit_pair_pack(lanes[2 * p], lanes[2 * p + 1]);
        }
        pairs[12] = tb.emit_pair_pack(lanes[24], zero_w);
        *pairs = tb.emit_keccak(pairs);
        for p in 0..12 {
            let (lo, hi) = unpack_pair64(tb, pairs[p]);
            lanes[2 * p] = lo;
            lanes[2 * p + 1] = hi;
        }
        let (l24, _) = unpack_pair64(tb, pairs[12]);
        lanes[24] = l24;
    };

    let mut byte_pos = 0usize;
    let mut word_idx = 0usize;
    while word_idx < full_bytes_words {
        let lane_idx = byte_pos / 8;
        lanes[lane_idx] = tb.emit_xor(lanes[lane_idx], words[word_idx]);
        word_idx += 1;
        byte_pos += 8;
        if byte_pos == RATE_BYTES {
            flush_permute(tb, &mut lanes, &mut pairs);
            byte_pos = 0;
        }
    }

    let pad_lane = byte_pos / 8;
    let mut ds_word = (domain_sep as u64) << (8 * rem_bytes);
    if rem_bytes > 0 {
        let tail_w = words[word_idx];
        lanes[pad_lane] = tb.emit_xor(lanes[pad_lane], tail_w);
    }
    if pad_lane == RATE_WORDS - 1 {
        ds_word ^= 0x8000_0000_0000_0000;
        let c = tb.pub_const(F128::new(ds_word, 0));
        lanes[pad_lane] = tb.emit_xor(lanes[pad_lane], c);
    } else {
        let c = tb.pub_const(F128::new(ds_word, 0));
        lanes[pad_lane] = tb.emit_xor(lanes[pad_lane], c);
        let c_end = tb.pub_const(F128::new(0x8000_0000_0000_0000, 0));
        lanes[RATE_WORDS - 1] = tb.emit_xor(lanes[RATE_WORDS - 1], c_end);
    }

    let mut out = Vec::with_capacity(squeeze_words);
    while out.len() < squeeze_words {
        for p in 0..12 {
            pairs[p] = tb.emit_pair_pack(lanes[2 * p], lanes[2 * p + 1]);
        }
        pairs[12] = tb.emit_pair_pack(lanes[24], zero_w);
        pairs = tb.emit_keccak(&pairs);

        let want = (squeeze_words - out.len()).min(RATE_WORDS);
        let need_more = out.len() + want < squeeze_words;
        let unpack_pairs = if need_more { 13 } else { want.div_ceil(2) };
        for p in 0..unpack_pairs {
            let (lo, hi) = unpack_pair64(tb, pairs[p]);
            lanes[2 * p] = lo;
            if 2 * p + 1 < 25 {
                lanes[2 * p + 1] = hi;
            }
        }
        for k in 0..want {
            out.push(lanes[k]);
        }
    }
    out
}

pub(crate) fn derive_setup_page_circuit(
    tb: &mut TraceBuilder<'_>,
    seed_lo32: &[WireId; 4],
    seed_hi32: &[WireId; 4],
    page_idx: usize,
    needed_elems: usize,
) -> Vec<WireId> {
    assert!(needed_elems <= 4096);
    let mut prefix = Vec::with_capacity(280);
    let mut push_lp = |label: &[u8], data: &[u8]| {
        prefix.extend_from_slice(&(label.len() as u64).to_le_bytes());
        prefix.extend_from_slice(label);
        prefix.extend_from_slice(&(data.len() as u64).to_le_bytes());
        prefix.extend_from_slice(data);
    };
    push_lp(b"domain", b"akita/commitment/public-field-stream");
    push_lp(b"derivation", b"shake256-paged-v1");
    push_lp(b"page_field_elements", &(4096u64).to_le_bytes());
    drop(push_lp);
    let seed_start = prefix.len() + 8 + 4 + 8;
    let mut push_lp = |label: &[u8], data: &[u8]| {
        prefix.extend_from_slice(&(label.len() as u64).to_le_bytes());
        prefix.extend_from_slice(label);
        prefix.extend_from_slice(&(data.len() as u64).to_le_bytes());
        prefix.extend_from_slice(data);
    };
    push_lp(b"seed", &[0u8; 32]);
    let mut mod_be = [0u8; 32];
    mod_be[24..32].copy_from_slice(&FP64_MODULUS.to_be_bytes());
    push_lp(b"field", &mod_be);
    push_lp(b"page", &(page_idx as u64).to_le_bytes());

    assert_eq!(seed_start, 164);
    assert_eq!(prefix.len(), 277);

    let n_words = prefix.len().div_ceil(8);
    let mut words: Vec<WireId> = Vec::with_capacity(n_words);
    for w_idx in 0..n_words {
        let start = w_idx * 8;
        let end = (start + 8).min(prefix.len());
        let mut buf = [0u8; 8];
        buf[..end - start].copy_from_slice(&prefix[start..end]);
        let const_val = u64::from_le_bytes(buf);
        let const_w = tb.pub_const(F128::new(const_val, 0));
        let w = match w_idx {
            20 => {
                let pow32 = tb.pub_const(F128::new(1u64 << 32, 0));
                let sh = tb.emit_mul(seed_lo32[0], pow32);
                tb.emit_xor(const_w, sh)
            }
            21 => pack_u64_halves32(tb, seed_hi32[0], seed_lo32[1]),
            22 => pack_u64_halves32(tb, seed_hi32[1], seed_lo32[2]),
            23 => pack_u64_halves32(tb, seed_hi32[2], seed_lo32[3]),
            24 => tb.emit_xor(const_w, seed_hi32[3]),
            _ => const_w,
        };
        words.push(w);
    }

    let squeezed = keccak_xof_core(tb, &words, prefix.len(), 0x1F, needed_elems);
    let zero = tb.pub_const(F128::ZERO);
    for &s in &squeezed {
        tb.emit_word_check(s, zero, 2);
    }
    squeezed
}

/// Cached setup stream wrapper.
///
/// In `PublicSetup` mode (used by the real Stage-B Akita verifier), the setup matrix entries are
/// fixed public protocol constants (`AkitaVerifierSetup::shared_matrix`), bound directly as
/// `pub_const` wires (identical on both prover and outer verifier) with ZERO in-circuit Keccak.
/// In `ShakeDerived` mode (retained for `test_sponge_circuit_matches_akita_native`), pages are
/// derived in-circuit via SHAKE256.
pub struct CachedSetupPages {
    public_vals: Option<std::sync::Arc<Vec<u64>>>,
    setup_seed: [u8; 32],
    seed_lo32: [WireId; 4],
    seed_hi32: [WireId; 4],
    pages: BTreeMap<usize, Vec<WireId>>,
}

impl CachedSetupPages {
    #[cfg(test)]
    pub(crate) fn new(tb: &mut TraceBuilder<'_>, seed_wires: &[WireId; 4]) -> Self {
        let mut seed_lo32 = [tb.pub_const(F128::ZERO); 4];
        let mut seed_hi32 = [tb.pub_const(F128::ZERO); 4];
        for i in 0..4 {
            let (lo, hi) = split_u64_halves32(tb, seed_wires[i]);
            seed_lo32[i] = lo;
            seed_hi32[i] = hi;
        }
        Self {
            public_vals: None,
            setup_seed: [0u8; 32],
            seed_lo32,
            seed_hi32,
            pages: BTreeMap::new(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn from_public_setup(vals: std::sync::Arc<Vec<u64>>) -> Self {
        Self::from_public_setup_with_seed([0u8; 32], vals)
    }

    pub(crate) fn from_public_setup_with_seed(
        setup_seed: [u8; 32],
        vals: std::sync::Arc<Vec<u64>>,
    ) -> Self {
        Self {
            public_vals: Some(vals),
            setup_seed,
            seed_lo32: [WireId(0); 4],
            seed_hi32: [WireId(0); 4],
            pages: BTreeMap::new(),
        }
    }

    pub(crate) fn setup_seed(&self) -> [u8; 32] {
        self.setup_seed
    }

    pub(crate) fn get_native_arc(&self) -> Option<&std::sync::Arc<Vec<u64>>> {
        self.public_vals.as_ref()
    }

    #[allow(dead_code)]
    pub(crate) fn get_native_slice(&self, begin: usize, len: usize) -> Option<&[u64]> {
        self.public_vals.as_ref().map(|v| &v[begin..begin + len])
    }

    pub(crate) fn get_slice(&mut self, tb: &mut TraceBuilder<'_>, begin: usize, len: usize) -> Vec<WireId> {
        if len == 0 {
            return Vec::new();
        }
        if let Some(ref vals) = self.public_vals {
            return vals[begin..begin + len]
                .iter()
                .map(|&v| tb.pub_const(F128::new(v, 0)))
                .collect();
        }
        let start_page = begin / 4096;
        let end_page = (begin + len - 1) / 4096;
        let mut out = Vec::with_capacity(len);
        for page in start_page..=end_page {
            let page_base = page * 4096;
            let lo_off = begin.saturating_sub(page_base);
            let hi_off = (begin + len - page_base).min(4096);
            if !self.pages.contains_key(&page) {
                let derived =
                    derive_setup_page_circuit(tb, &self.seed_lo32, &self.seed_hi32, page, 4096);
                self.pages.insert(page, derived);
            }
            let pvec = &self.pages[&page];
            out.extend_from_slice(&pvec[lo_off..hi_off]);
        }
        out
    }
}

/// Evaluates a univariate polynomial given on grid `[0, 1, ..., d-1]` at `x` in `CircuitExt2`
/// using the exact $O(d)$ barycentric formula from `lnps_batch_statement::field::eval_univariate_on_grid`.
#[cfg(test)]
pub(crate) fn eval_univariate_on_grid_circuit(
    tb: &mut TraceBuilder<'_>,
    evals: &[CircuitExt2],
    x: CircuitExt2,
) -> CircuitExt2 {
    let d = evals.len();
    assert!(d >= 2);
    static BARY_WEIGHTS: std::sync::OnceLock<[Vec<u64>; 33]> = std::sync::OnceLock::new();
    let compute_bary_u64s = |d: usize| -> Vec<u64> {
        let mut fact = vec![1u64; d];
        for i in 1..d {
            fact[i] = fp64_mul(fact[i - 1], i as u64);
        }
        let mut inv_fact = vec![1u64; d];
        inv_fact[d - 1] = fp64_pow_nat(fact[d - 1], FP64_MODULUS - 2);
        for i in (0..d - 1).rev() {
            inv_fact[i] = fp64_mul(inv_fact[i + 1], (i + 1) as u64);
        }
        (0..d)
            .map(|j| {
                let mag = fp64_mul(inv_fact[j], inv_fact[d - 1 - j]);
                if (d - 1 - j) & 1 == 1 {
                    fp64_sub(0, mag)
                } else {
                    mag
                }
            })
            .collect()
    };
    let w_u64s_owned;
    let w_u64s: &[u64] = if d <= 32 {
        let tbl = BARY_WEIGHTS.get_or_init(|| {
            std::array::from_fn(|k| if k >= 2 { compute_bary_u64s(k) } else { Vec::new() })
        });
        &tbl[d]
    } else {
        w_u64s_owned = compute_bary_u64s(d);
        &w_u64s_owned
    };
    let w_consts: Vec<CircuitExt2> = w_u64s
        .iter()
        .map(|&val| CircuitExt2::from_const(tb, Fp64Ext2::new(val, 0)))
        .collect();

    // P(x) = sum_{j=0..d} evals[j] * w_j * prod_{k != j} (x - k)
    // = sum_j evals[j] * w_j * prefix[j] * suffix[j]
    // Zero inversions needed and works for all x including grid nodes 0..d!
    let mut denom_terms = Vec::with_capacity(d);
    for j in 0..d {
        let jc = CircuitExt2::from_const(tb, Fp64Ext2::new(j as u64, 0));
        let xm_j = CircuitExt2::sub(tb, x, jc);
        denom_terms.push(xm_j);
    }

    let mut prefix = vec![CircuitExt2::one(tb); d];
    for j in 1..d {
        prefix[j] = CircuitExt2::mul(tb, prefix[j - 1], denom_terms[j - 1]);
    }
    let mut suffix = vec![CircuitExt2::one(tb); d];
    for j in (0..d - 1).rev() {
        suffix[j] = CircuitExt2::mul(tb, suffix[j + 1], denom_terms[j + 1]);
    }

    let mut sum = CircuitExt2::zero(tb);
    for j in 0..d {
        let other = CircuitExt2::mul(tb, prefix[j], suffix[j]);
        let w_other = CircuitExt2::mul(tb, w_consts[j], other);
        let term = CircuitExt2::mul(tb, evals[j], w_other);
        sum = CircuitExt2::add(tb, sum, term);
    }
    sum
}

/// Evaluates an Akita compressed sumcheck round polynomial and advances the claim:
/// `coeffs = [c_0, c_2, ..., c_d]`, `c_1 = claim - 2*c_0 - sum_{k>=2} c_k`.
pub(crate) fn verify_akita_compressed_sumcheck_circuit<F: FnMut(usize) -> u32>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof: &[u8],
    mut claim: CircuitExt2,
    rounds: usize,
    degree_bound: usize,
    mut round_grind_bits: F,
) -> (Vec<CircuitExt2>, CircuitExt2) {
    ks.public_extensions(tb, &[claim]);
    let mut challenges = Vec::with_capacity(rounds);
    for round in 0..rounds {
        let coeffs = ks.receive_ext2_group(tb, proof, degree_bound);
        let bits = round_grind_bits(round);
        let _ = ks.check_grind(tb, proof, bits);
        let r = ks.challenge_ext2(tb, 1)[0];
        challenges.push(r);

        // c_1 = claim - 2 * c_0 - sum_{k>=2} c_k
        let c0 = coeffs[0];
        let two_c0 = CircuitExt2::add(tb, c0, c0);
        let mut c1 = CircuitExt2::sub(tb, claim, two_c0);
        for &ck in &coeffs[1..] {
            c1 = CircuitExt2::sub(tb, c1, ck);
        }
        // Eval: c_0 + r * c_1 + sum_{k>=2} c_k * r^k
        let rc1 = CircuitExt2::mul(tb, r, c1);
        let mut next_claim = CircuitExt2::add(tb, c0, rc1);
        let mut r_pow = r;
        for &ck in &coeffs[1..] {
            r_pow = CircuitExt2::mul(tb, r_pow, r);
            let term = CircuitExt2::mul(tb, ck, r_pow);
            next_claim = CircuitExt2::add(tb, next_claim, term);
        }
        claim = next_claim;
    }
    (challenges, claim)
}

/// Evaluates an Akita eq-factored sumcheck (`OmittedConstantPoly` `[c_1, ..., c_d]`):
/// `c_0 = claim - tau * sum_{k=1..d} c_k`, `new_claim = c_0 + sum_{k=1..d} c_k * r^k`.
pub(crate) fn verify_akita_eq_factored_sumcheck_circuit<F: FnMut(usize) -> u32>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof: &[u8],
    equality_point: &[CircuitExt2],
    mut claim: CircuitExt2,
    degree_bound: usize,
    mut round_grind_bits: F,
) -> (Vec<CircuitExt2>, CircuitExt2) {
    ks.public_extensions(tb, &[claim]);
    let mut challenges = Vec::with_capacity(equality_point.len());
    for (round, &tau) in equality_point.iter().enumerate() {
        let nonconst = ks.receive_ext2_group(tb, proof, degree_bound);
        let bits = round_grind_bits(round);
        let _ = ks.check_grind(tb, proof, bits);
        let r = ks.challenge_ext2(tb, 1)[0];
        challenges.push(r);

        let mut sum_at_one = CircuitExt2::zero(tb);
        for &ck in &nonconst {
            sum_at_one = CircuitExt2::add(tb, sum_at_one, ck);
        }
        let tau_sum = CircuitExt2::mul(tb, tau, sum_at_one);
        let c0 = CircuitExt2::sub(tb, claim, tau_sum);
        let mut next_claim = c0;
        let mut r_pow = CircuitExt2::one(tb);
        for &ck in &nonconst {
            r_pow = CircuitExt2::mul(tb, r_pow, r);
            let term = CircuitExt2::mul(tb, ck, r_pow);
            next_claim = CircuitExt2::add(tb, next_claim, term);
        }
        claim = next_claim;
    }
    (challenges, claim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{prove_cpu, verify_cpu, PreparedFlockLnps};
    use crate::circuit::PqTables;

    #[test]
    fn test_sponge_circuit_matches_akita_native() {
        use akita_transcript::{
            bind_instance, ext_challenge, ext_challenges, field_digest, new_prover_channel,
            new_verifier_channel, public_bytes, CommitmentDigest, ProtocolSiteId,
        };
        use akita_types::{derive_public_matrix_range, AkitaSetupSeed};
        use lnps_batch_statement::config::{AggBaseField as JF, AggExtField as JE};
        use jolt_field::{ExtField, Ring, Zero};
        use jolt_transcript::{ProverTranscript, VerifierTranscript};

        let session = b"fluxe-stage-b-sponge-test";
        let descriptor = b"test-descriptor-41-bytes-not-mult-8-pad!";
        let commit_bytes = b"sample-commitment-45-bytes-non-aligned-check!";
        let mut pch = new_prover_channel(session);
        public_bytes(&mut pch, ProtocolSiteId::default(), &[1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        public_bytes(&mut pch, ProtocolSiteId::default(), commit_bytes).unwrap();
        let c0_exts: Vec<JE> = ext_challenges(&mut pch, ProtocolSiteId::default(), 2).unwrap();
        bind_instance(&mut pch, descriptor).unwrap();
        let msg_fields = vec![JF::from_u64(12345), JF::from_u64(FP64_MODULUS - 7)];
        akita_transcript::send_field_group(&mut pch, ProtocolSiteId::default(), &msg_fields)
            .unwrap();
        let msg_ext = [JE::from_base_fn(|i| JF::from_u64(100 + i as u64)); 19];
        akita_transcript::exchange_extension_group::<JF, JE, _>(
            &mut pch,
            ProtocolSiteId::default(),
            &mut msg_ext.clone(),
        )
        .unwrap();
        pch.grind(6).unwrap();
        let nonce_val: u32 = 17;
        akita_transcript::send_nonce(&mut pch, nonce_val);
        let c1_ext: JE = ext_challenge(&mut pch, ProtocolSiteId::default()).unwrap();
        let proof_bytes = pch.narg_string().to_vec();

        // Native verifier cross-check
        {
            let mut vch = new_verifier_channel(session, &proof_bytes);
            public_bytes(&mut vch, ProtocolSiteId::default(), &[1u8, 2, 3, 4, 5, 6, 7, 8])
                .unwrap();
            public_bytes(&mut vch, ProtocolSiteId::default(), commit_bytes).unwrap();
            let v0: Vec<JE> = ext_challenges(&mut vch, ProtocolSiteId::default(), 2).unwrap();
            assert_eq!(v0, c0_exts);
            bind_instance(&mut vch, descriptor).unwrap();
            let vf: Vec<JF> =
                akita_transcript::receive_field_group(&mut vch, ProtocolSiteId::default(), 2)
                    .unwrap();
            assert_eq!(vf, msg_fields);
            let mut ve = [JE::zero(); 19];
            akita_transcript::exchange_extension_group::<JF, JE, _>(
                &mut vch,
                ProtocolSiteId::default(),
                &mut ve,
            )
            .unwrap();
            assert_eq!(ve, msg_ext);
            vch.check_grind(6).unwrap();
            let vn = akita_transcript::receive_nonce(&mut vch).unwrap();
            assert_eq!(vn, nonce_val);
            let v1: JE = ext_challenge(&mut vch, ProtocolSiteId::default()).unwrap();
            assert_eq!(v1, c1_ext);
            vch.check_eof().unwrap();
        }

        // In-circuit replay + prove_cpu + verify_cpu
        let tables = PqTables::new();
        let mut tb = TraceBuilder::new(&tables.weight_crt);
        let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
        ks.absorb_public_bytes(&mut tb, &[1u8, 2, 3, 4, 5, 6, 7, 8]);
        ks.absorb_public_bytes(&mut tb, commit_bytes);
        let cc0 = ks.challenge_ext2(&mut tb, 2);
        for (idx, &ce) in c0_exts.iter().enumerate() {
            let p = tb.pub_input(F128::new(ce.c0().to_canonical_u64(), 0));
            let q = tb.pub_input(F128::new(ce.c1().to_canonical_u64(), 0));
            tb.assert_eq_wires(cc0[idx].c0, p);
            tb.assert_eq_wires(cc0[idx].c1, q);
        }
        ks.bind_akita_instance(&mut tb, descriptor);
        let cf = ks.receive_field_group(&mut tb, &proof_bytes, 2);
        let ce19 = ks.receive_ext2_group(&mut tb, &proof_bytes, 19);
        ks.check_grind(&mut tb, &proof_bytes, 6);
        let (rn, _) = ks.receive_nonce_u32(&mut tb, &proof_bytes);
        assert_eq!(rn, nonce_val);
        let cc1 = ks.challenge_ext2(&mut tb, 1)[0];
        assert_eq!(ks.proof_cursor, proof_bytes.len());
        let pc1_0 = tb.pub_input(F128::new(c1_ext.c0().to_canonical_u64(), 0));
        let pc1_1 = tb.pub_input(F128::new(c1_ext.c1().to_canonical_u64(), 0));
        tb.assert_eq_wires(cc1.c0, pc1_0);
        tb.assert_eq_wires(cc1.c1, pc1_1);

        let fd = field_digest_circuit(&mut tb, &cf);
        let fd_nat = field_digest(&msg_fields);
        for i in 0..4 {
            let w = tb.pub_input(F128::new(
                u64::from_le_bytes(fd_nat[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ));
            tb.assert_eq_wires(fd[i], w);
        }
        let (cd, _) = commitment_digest_circuit(&mut tb, commit_bytes);
        let cd_nat = *CommitmentDigest::of_canonical_bytes(commit_bytes).as_bytes();
        for i in 0..4 {
            let w = tb.pub_input(F128::new(
                u64::from_le_bytes(cd_nat[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ));
            tb.assert_eq_wires(cd[i], w);
        }

        let eval_c = eval_univariate_on_grid_circuit(&mut tb, &ce19, cc1);
        let exp_const = CircuitExt2::from_const(&mut tb, Fp64Ext2::new(100, 101));
        CircuitExt2::assert_eq(&mut tb, eval_c, exp_const);

        let seed_bytes = [0xABu8; 32];
        let seed_wires: [_; 4] = std::array::from_fn(|i| {
            tb.pub_input(F128::new(
                u64::from_le_bytes(seed_bytes[i * 8..(i + 1) * 8].try_into().unwrap()),
                0,
            ))
        });
        let mut setup_cache = CachedSetupPages::new(&mut tb, &seed_wires);
        let m_slice = setup_cache.get_slice(&mut tb, 4090, 64);
        let mut nat_m = vec![JF::zero(); 64];
        derive_public_matrix_range(4090, &mut nat_m, &AkitaSetupSeed::shake256_paged_v1(seed_bytes))
            .unwrap();
        for (idx, (&mw, &nm)) in m_slice.iter().zip(nat_m.iter()).enumerate() {
            assert_eq!(tb.wires[mw.0 as usize].val.lo, nm.to_canonical_u64(), "setup {idx}");
        }

        let w1: Vec<CircuitExt2> = (0..64)
            .map(|i| CircuitExt2::from_const(&mut tb, Fp64Ext2::new(i as u64 + 1, i as u64 * 3 + 2)))
            .collect();
        let w2: Vec<CircuitExt2> = (0..64)
            .map(|i| CircuitExt2::from_const(&mut tb, Fp64Ext2::new(i as u64 * 5 + 7, 11)))
            .collect();
        let (d1, d2) = dot_dual_with_slot_dot(&mut tb, &tables.weight_crt, &m_slice, &w1, &w2);
        let mut nat_d1 = JE::zero();
        let mut nat_d2 = JE::zero();
        for i in 0..64 {
            let m_j = nat_m[i];
            nat_d1 += JE::from_base_fn(|k| {
                if k == 0 {
                    m_j * JF::from_u64(i as u64 + 1)
                } else {
                    m_j * JF::from_u64(i as u64 * 3 + 2)
                }
            });
            nat_d2 += JE::from_base_fn(|k| {
                if k == 0 {
                    m_j * JF::from_u64(i as u64 * 5 + 7)
                } else {
                    m_j * JF::from_u64(11)
                }
            });
        }
        let pd1 = CircuitExt2::from_public(
            &mut tb,
            Fp64Ext2::new(nat_d1.c0().to_canonical_u64(), nat_d1.c1().to_canonical_u64()),
        );
        let pd2 = CircuitExt2::from_public(
            &mut tb,
            Fp64Ext2::new(nat_d2.c0().to_canonical_u64(), nat_d2.c1().to_canonical_u64()),
        );
        CircuitExt2::assert_eq(&mut tb, d1, pd1);
        CircuitExt2::assert_eq(&mut tb, d2, pd2);

        let trace = tb.finish(1, vec![]);
        let prepared = PreparedFlockLnps::compile(&tables, trace);
        crate::backend::debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle).expect("sponge circuit proof must verify!");
    }

    #[test]
    fn test_session_initializer_matches_standalone() {
        use akita_transcript::{ext_challenge, new_prover_channel, ProtocolSiteId};
        use lnps_batch_statement::config::AggExtField as JE;

        let tables = PqTables::new();
        let mut tb = TraceBuilder::new(&tables.weight_crt);
        let n = 65536usize;
        let d_pub_bytes: [u8; 32] = std::array::from_fn(|i| 0xF0u8 ^ (i as u8).wrapping_mul(19));
        let d_pub_wires = [
            tb.pub_input(F128::new(
                u64::from_le_bytes(d_pub_bytes[0..8].try_into().unwrap()),
                u64::from_le_bytes(d_pub_bytes[8..16].try_into().unwrap()),
            )),
            tb.pub_input(F128::new(
                u64::from_le_bytes(d_pub_bytes[16..24].try_into().unwrap()),
                u64::from_le_bytes(d_pub_bytes[24..32].try_into().unwrap()),
            )),
        ];

        let session = lnps_batch_statement::layout::build_session(n, &d_pub_bytes);

        let mut pch = new_prover_channel(&session);
        let exp_c: JE = ext_challenge(&mut pch, ProtocolSiteId::default()).unwrap();

        let mut ks_ref = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, &session);
        let c_ref = ks_ref.challenge_ext2(&mut tb, 1)[0];
        let mut ks_dyn =
            KeccakSpongeCircuit::new_standalone_verifier_with_session(&mut tb, n, d_pub_wires);
        let c_dyn = ks_dyn.challenge_ext2(&mut tb, 1)[0];
        CircuitExt2::assert_eq(&mut tb, c_ref, c_dyn);
        let exp_w = CircuitExt2::from_public(
            &mut tb,
            Fp64Ext2::new(exp_c.c0().to_canonical_u64(), exp_c.c1().to_canonical_u64()),
        );
        CircuitExt2::assert_eq(&mut tb, c_dyn, exp_w);

        let trace = tb.finish(1, vec![]);
        let prepared = PreparedFlockLnps::compile(&tables, trace);
        crate::backend::debug_check_wiring_values(&tables, &prepared);
    }

    #[test]
    fn test_deferred_setup_sumcheck_completeness_and_tamper() {
        let tables = PqTables::new();
        let setup_seed = [0xA5u8; 32];
        // Non-power-of-2 length (100 < 128 = 2^7) to test zero-padding and non-power-of-2 dims.
        let setup_u64: Vec<u64> = (0..100u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(17)) % FP64_MODULUS)
            .collect();
        let setup_arc = std::sync::Arc::new(setup_u64.clone());

        let run_case = |tamper_y: bool| -> (usize, SetupMleBinding, crate::circuit::PqTrace) {
            let mode = if tamper_y {
                BuildMode::Lenient
            } else {
                BuildMode::Honest
            };
            let mut tb = TraceBuilder::new_with_mode(&tables.weight_crt, mode);
            tb.deferred_setup_native = Some((setup_seed, std::sync::Arc::clone(&setup_arc)));
            let seed_w: [WireId; 4] = std::array::from_fn(|i| {
                tb.pub_const(F128::new(
                    u64::from_le_bytes(setup_seed[i * 8..(i + 1) * 8].try_into().unwrap()),
                    0,
                ))
            });
            let mk_w = |tb: &mut TraceBuilder<'_>, n: usize, off: u64| -> Vec<CircuitExt2> {
                (0..n)
                    .map(|i| {
                        let c0 = (off + (i as u64) * 37 + 1) % FP64_MODULUS;
                        let c1 = (off + (i as u64) * 91 + 3) % FP64_MODULUS;
                        CircuitExt2::from_canonical_witness(tb, Fp64Ext2::new(c0, c1))
                    })
                    .collect()
            };

            // vk=1 with non-power-of-2 p0=12, p1=8 (96 <= 100)
            let w1 = mk_w(&mut tb, 12, 10);
            let _y1 = dot_public_setup_view_with_ext2_slot_dot(
                &mut tb,
                &tables.weight_crt,
                &w1,
                setup_seed,
                setup_u64.len(),
                1,
                12,
                8,
                0,
                || unreachable!("deferred mode skips build_cols"),
            );
            // vk=3 with n_a=2, non-power-of-2 n_a_cols=6, d_a=4 (48 <= 100)
            let w3 = mk_w(&mut tb, 6, 200);
            let _y3 = dot_public_setup_view_with_ext2_slot_dot(
                &mut tb,
                &tables.weight_crt,
                &w3,
                setup_seed,
                setup_u64.len(),
                3,
                2,
                6,
                4,
                || unreachable!("deferred mode skips build_cols"),
            );
            // vk=4 with required=12, base_d=8, ratio=2, chunk=1 (sub_len=6)
            let w4 = mk_w(&mut tb, 6, 500);
            let _y4 = dot_public_setup_view_with_ext2_slot_dot(
                &mut tb,
                &tables.weight_crt,
                &w4,
                setup_seed,
                setup_u64.len(),
                4,
                12,
                8,
                (2 << 16) | 1,
                || unreachable!("deferred mode skips build_cols"),
            );

            if tamper_y {
                let bad_val = Fp64Ext2::new(
                    fp64_add(tb.deferred_setup_dots[0].outputs[0].val(&tb).c0, 1),
                    tb.deferred_setup_dots[0].outputs[0].val(&tb).c1,
                );
                let bad_w = CircuitExt2::from_canonical_witness(&mut tb, bad_val);
                tb.deferred_setup_dots[0].outputs[0] = bad_w;
            }

            let tx_seed = CircuitExt2::from_canonical_witness(&mut tb, Fp64Ext2::new(11, 22));
            let sz_alpha = CircuitExt2::from_canonical_witness(&mut tb, Fp64Ext2::new(33, 44));
            let binding = flush_deferred_setup_dots_sumcheck(&mut tb, &seed_w, tx_seed, sz_alpha);
            let violations = tb.violations;
            let trace = tb.finish(1, vec![]);
            (violations, binding, trace)
        };

        let (v_honest, binding, trace) = run_case(false);
        assert_eq!(v_honest, 0, "honest deferred setup sumcheck had violations");
        assert!(binding.verify_against_setup(&setup_u64), "valid SetupMleBinding rejected");

        let mut bad_eval = binding.clone();
        bad_eval.eval.c0 = fp64_add(bad_eval.eval.c0, 1);
        assert!(!bad_eval.verify_against_setup(&setup_u64), "forged eval accepted");

        let mut bad_pt = binding.clone();
        bad_pt.point[0].c0 = fp64_add(bad_pt.point[0].c0, 1);
        assert!(!bad_pt.verify_against_setup(&setup_u64), "forged point accepted");

        let prepared = PreparedFlockLnps::compile(&tables, trace);
        crate::backend::debug_check_wiring_values(&tables, &prepared);

        let (v_tamper, _, _) = run_case(true);
        assert!(v_tamper > 0, "tampered deferred setup projection MUST fail sumcheck assertion");
    }
}
