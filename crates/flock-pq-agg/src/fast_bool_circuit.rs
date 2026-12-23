//! In-circuit `FastBool` degree-2 Booleanity + linear batch verifier (`Sampler::Blake3`, `160` outputs)
//! matching `fluxe_batch_statement::fast_bool::verify_fast_bool` and `fluxe-bit-test` bit-for-bit.
//!
//! Uses:
//! - [`TableKind::Blake3`] (native `Blake3Gpu` on CUDA!) for the `Sampler::Blake3` projection XOF stream
//! - [`TableKind::FastBoolTernary64`] (`ProgramTape::Compact` on CPU + CUDA!) for 64-address x 4-channel
//!   signed ternary contractions over `Fp64`
//! - Exact wraparound-free running squared-norm cap enforcement (`sum_{k=0}^{39} w_{40*g+k}^2 <= cap`).

use fluxe_bit_test::engine::{GROUPS, OUTPUTS, Parameters, SAMPLER};
use flock_field::F128;
use flock_hash::blake3_compress;
use flock_prover::r1cs_hashes::blake3 as hash;
use rayon::prelude::{IntoParallelIterator, ParallelIterator};

use crate::circuit::{Blake3RowData, FastBoolTernary64RowData, TraceBuilder, WireId};
use crate::tables::FastBoolTernary64Table;
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit, split_u64_halves32, unpack_pair64,
};

const PACKED_OUTPUT_EXTS: usize = OUTPUTS / 4; // 40 Ext2 = 80 Fp64 = 160 x 31-bit biased i32s
const OUTPUT_BIAS_31: u64 = 1u64 << 30;
const MASK_31: u64 = (1u64 << 31) - 1;
const BLAKE3_FLAG_CHUNK_START: u32 = 1;
const BLAKE3_FLAG_CHUNK_END: u32 = 2;
const BLAKE3_FLAG_ROOT: u32 = 8;

/// In-circuit opening claims emitted by [`verify_fast_bool_circuit`].
#[allow(dead_code)]
pub(crate) struct FastBoolCircuitOutput {
    /// MSB-first sumcheck binding point (`len == log_n`).
    pub binding_point_msb: Vec<CircuitExt2>,
    /// LSB-first Akita opening point for `G` (`len == g_nv`).
    pub g_point_lsb: Vec<CircuitExt2>,
    /// Logical `{0, 1}` evaluation `tilde_G(g_point_lsb)`.
    pub g_logical: CircuitExt2,
    /// Negated-bit `{-1, 0}` Akita opening claim `-tilde_G(g_point_lsb)`.
    pub g_negated: CircuitExt2,
    /// Optional late group `V` opening `(v_point_lsb, v_logical, v_negated)`.
    pub v_opening: Option<(Vec<CircuitExt2>, CircuitExt2, CircuitExt2)>,
}

#[inline]
fn bytes16_to_f128(b: &[u8]) -> F128 {
    let mut buf = [0u8; 16];
    buf[..b.len()].copy_from_slice(b);
    F128::new(
        u64::from_le_bytes(buf[0..8].try_into().unwrap()),
        u64::from_le_bytes(buf[8..16].try_into().unwrap()),
    )
}

#[inline]
fn blake3_iv_wires(tb: &mut TraceBuilder<'_>) -> [WireId; 2] {
    let iv_0 = tb.pub_const(F128::new(
        (hash::BLAKE3_IV[0] as u64) | ((hash::BLAKE3_IV[1] as u64) << 32),
        (hash::BLAKE3_IV[2] as u64) | ((hash::BLAKE3_IV[3] as u64) << 32),
    ));
    let iv_1 = tb.pub_const(F128::new(
        (hash::BLAKE3_IV[4] as u64) | ((hash::BLAKE3_IV[5] as u64) << 32),
        (hash::BLAKE3_IV[6] as u64) | ((hash::BLAKE3_IV[7] as u64) << 32),
    ));
    [iv_0, iv_1]
}

/// Prepares the BLAKE3 root chaining value and final 22-byte message block for one `fluxe-bit-test`
/// `Sampler::Blake3` core domain (`150` bytes total = 2 full blocks + 22-byte root block).
///
/// Matches `fluxe_bit_test::packed_projection::core_domain` + `ExpansionKey::Blake3` bit-for-bit.
fn prepare_blake3_core_xof(
    tb: &mut TraceBuilder<'_>,
    params: &Parameters,
    seed_f128: [WireId; 2],
    level: usize,
    input: usize,
) -> ([WireId; 2], [WireId; 4], u32) {
    let iv = blake3_iv_wires(tb);
    let prefix = b"fluxe-pq/bit-test/packed/core/v1";
    debug_assert_eq!(prefix.len(), 32);

    // Block 0 (bytes 0..64): prefix (32 B) || seed (32 B)
    let m0 = [
        tb.pub_const(bytes16_to_f128(&prefix[0..16])),
        tb.pub_const(bytes16_to_f128(&prefix[16..32])),
        seed_f128[0],
        seed_f128[1],
    ];
    let (cv1, _) = tb.emit_blake3_block(iv, m0, 0, 64, BLAKE3_FLAG_CHUNK_START);

    // Remaining public suffix bytes (64..len):
    // 5 u64s (40 B) + sampler.version() (46 B) = 86 bytes total (64 B in Block 1, 22 B in Block 2)
    let mut tail = Vec::with_capacity(96);
    for x in [
        level,
        params.config.groups,
        params.config.widths[level],
        input,
        params.config.radices[level],
    ] {
        tail.extend_from_slice(&(x as u64).to_le_bytes());
    }
    tail.extend_from_slice(SAMPLER.version().as_bytes());
    assert!(
        tail.len() > 64 && tail.len() <= 128,
        "expected 2-block suffix for Sampler::Blake3 core domain, got {} bytes",
        tail.len()
    );

    // Block 1 (bytes 64..128)
    let m1: [WireId; 4] = std::array::from_fn(|j| {
        tb.pub_const(bytes16_to_f128(&tail[j * 16..(j + 1) * 16]))
    });
    let (cv2, _) = tb.emit_blake3_block(cv1, m1, 0, 64, 0);

    // Block 2 (bytes 128..len): root XOF block (`flags = CHUNK_END | ROOT`), reused for every counter!
    let rem = &tail[64..];
    let rem_len = rem.len() as u32;
    let mut blk2 = [0u8; 64];
    blk2[..rem.len()].copy_from_slice(rem);
    let m2: [WireId; 4] = std::array::from_fn(|j| {
        tb.pub_const(bytes16_to_f128(&blk2[j * 16..(j + 1) * 16]))
    });
    (cv2, m2, rem_len)
}

/// Splits a `u64` wire into four `u16` wires `(w0, w1, w2, w3)` via `split_u64_halves32` + masked split.
fn split_u64_quarters16(tb: &mut TraceBuilder<'_>, x: WireId) -> [WireId; 4] {
    let (lo32, hi32) = split_u64_halves32(tb, x);
    let split16 = |tb: &mut TraceBuilder<'_>, v32: WireId| -> (WireId, WireId) {
        let val = tb.wires[v32.0 as usize].val.lo;
        let lo16 = tb.new_wire(F128::new(val & 0xFFFF, 0));
        let hi16 = tb.new_wire(F128::new((val >> 16) & 0xFFFF, 0));
        let mask_hi = tb.pub_const(F128::new(!0xFFFFu64, 0));
        tb.emit_word_check(lo16, mask_hi, 1);
        tb.emit_word_check(hi16, mask_hi, 1);
        let pow16 = tb.pub_const(F128::new(1u64 << 16, 0));
        let shifted = tb.emit_mul(hi16, pow16);
        let recon = tb.emit_xor(lo16, shifted);
        tb.assert_eq_wires(recon, v32);
        (lo16, hi16)
    };
    let (q0, q1) = split16(tb, lo32);
    let (q2, q3) = split16(tb, hi32);
    [q0, q1, q2, q3]
}

/// Packs 64 `CircuitExt2` weights (padded with zeros if `weights.len() < 64`) into two
/// `[WireId; 32]` pair-packed arrays (one for `c0`, one for `c1`) and registers both with `TraceBuilder`.
pub(crate) fn pack_64_ext2_weights(
    tb: &mut TraceBuilder<'_>,
    weights: &[CircuitExt2],
) -> (([WireId; 32], u32), ([WireId; 32], u32)) {
    debug_assert!(weights.len() <= 64);
    let zero_w = tb.pub_const(F128::ZERO);
    let c0_pairs: [WireId; 32] = std::array::from_fn(|k| {
        let a = weights.get(2 * k).map_or(zero_w, |e| e.c0);
        let b = weights.get(2 * k + 1).map_or(zero_w, |e| e.c0);
        tb.emit_pair_pack(a, b)
    });
    let c1_pairs: [WireId; 32] = std::array::from_fn(|k| {
        let a = weights.get(2 * k).map_or(zero_w, |e| e.c1);
        let b = weights.get(2 * k + 1).map_or(zero_w, |e| e.c1);
        tb.emit_pair_pack(a, b)
    });
    let c0_idx = tb.register_fast_bool_ternary64_weights(&c0_pairs);
    let c1_idx = tb.register_fast_bool_ternary64_weights(&c1_pairs);
    ((c0_pairs, c0_idx), (c1_pairs, c1_idx))
}

/// Extracts 4 `CircuitExt2` channel sums from pair-packed `acc_c0: [WireId; 2]` and `acc_c1: [WireId; 2]`.
pub(crate) fn unpack_4_channel_ext2s(
    tb: &mut TraceBuilder<'_>,
    acc_c0: [WireId; 2],
    acc_c1: [WireId; 2],
) -> [CircuitExt2; 4] {
    let (a0, a1) = unpack_pair64(tb, acc_c0[0]);
    let (a2, a3) = unpack_pair64(tb, acc_c0[1]);
    let (b0, b1) = unpack_pair64(tb, acc_c1[0]);
    let (b2, b3) = unpack_pair64(tb, acc_c1[1]);
    [
        CircuitExt2 { c0: a0, c1: b0 },
        CircuitExt2 { c0: a1, c1: b1 },
        CircuitExt2 { c0: a2, c1: b2 },
        CircuitExt2 { c0: a3, c1: b3 },
    ]
}

/// Evaluates `w(point_msb) = (T^T lambda)~(point_msb)` in-circuit directly from `(params, seed_f128)`
/// matching `fluxe_bit_test::engine::projection_weight_seeded` (`Sampler::Blake3`) bit-for-bit!
pub(crate) fn projection_weight_blake3_circuit(
    tb: &mut TraceBuilder<'_>,
    params: &Parameters,
    seed_f128: [WireId; 2],
    point_msb: &[CircuitExt2],
    lambda: &[CircuitExt2],
) -> CircuitExt2 {
    assert_eq!(point_msb.len(), params.log_n);
    assert_eq!(lambda.len(), OUTPUTS);

    let zero_w = tb.pub_const(F128::ZERO);
    let zero_acc = [zero_w; 2];
    let zero_c = CircuitExt2::zero(tb);

    let mut boundary = lambda.to_vec();
    let mut offset = 0usize;

    for level in (0..params.config.widths.len()).rev() {
        let input = if level == 0 {
            1
        } else {
            params.config.widths[level - 1]
        };
        let output = params.config.widths[level];
        let radix = params.config.radices[level];
        let radix_bits = radix.ilog2() as usize;
        let blocks = output.div_ceil(4);
        let width = input * radix;

        let block_point_msb = &point_msb[offset..offset + radix_bits];
        offset += radix_bits;
        // `fold_slice` folds MSB-first (`block_point_msb[0]` is bit `radix_bits - 1`),
        // so reverse into LSB-first order for `build_eq_table_circuit`!
        let block_point_lsb: Vec<CircuitExt2> = block_point_msb.iter().rev().copied().collect();
        let (cv2, m2, rem_len) = prepare_blake3_core_xof(tb, params, seed_f128, level, input);
        let total_bytes = params.config.groups * blocks * width;
        let total_xof_blocks = total_bytes.div_ceil(64);

        if radix >= 64 {
            // Fast path (Level 0 at all `log_n >= 14`, Level 1 at `log_n >= 32`):
            // Every `(g, blk, i)` is an exact multiple of 64 bytes -> ZERO byte unpacking!
            // When `radix >= 1024` (e.g. `radix = 2^17` at N=65,536), tensor-factor `eq_radix = eq_lo ⊗ eq_hi`
            // so we build `2^12 + 2^5` eq weights instead of `2^17` (`-19M` dense words at N=65,536!).
            let lo_bits = if radix_bits >= 10 {
                ((radix_bits + 7) / 2).clamp(6, radix_bits)
            } else {
                radix_bits
            };
            let hi_bits = radix_bits - lo_bits;
            let hi_len = 1usize << hi_bits;
            let chunks_per_lo = 1usize << (lo_bits - 6);
            let eq_lo = build_eq_table_circuit(tb, &block_point_lsb[..lo_bits]);
            let eq_hi = if hi_bits > 0 {
                build_eq_table_circuit(tb, &block_point_lsb[lo_bits..])
            } else {
                Vec::new()
            };
            let eq_lo_packed: Vec<(([WireId; 32], u32), ([WireId; 32], u32))> = (0..chunks_per_lo)
                .map(|c| pack_64_ext2_weights(tb, &eq_lo[c * 64..(c + 1) * 64]))
                .collect();

            let mut next_boundary = if level == 0 {
                vec![zero_c; 1]
            } else {
                vec![zero_c; params.config.groups * input]
            };

            let mut xof_ctr = 0u64;
            if !tb.record_wiring {
                let flags = BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT;
                let f128_to_u32s = |v: F128| -> [u32; 4] {
                    [
                        v.lo as u32,
                        (v.lo >> 32) as u32,
                        v.hi as u32,
                        (v.hi >> 32) as u32,
                    ]
                };
                let c0 = f128_to_u32s(tb.wires[cv2[0].0 as usize].val);
                let c1 = f128_to_u32s(tb.wires[cv2[1].0 as usize].val);
                let cv_u32: [u32; 8] = [c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]];
                let mut m_u32 = [0u32; 16];
                for j in 0..4 {
                    let parts = f128_to_u32s(tb.wires[m2[j].0 as usize].val);
                    m_u32[j * 4..(j + 1) * 4].copy_from_slice(&parts);
                }
                let u32s_to_f128 = |s: &[u32]| -> F128 {
                    let lo = (s[0] as u64) | ((s[1] as u64) << 32);
                    let hi = (s[2] as u64) | ((s[3] as u64) << 32);
                    F128::new(lo, hi)
                };
                let w_indices: Vec<(u32, u32)> = eq_lo_packed
                    .iter()
                    .map(|((_, idx0), (_, idx1))| (*idx0, *idx1))
                    .collect();
                let weights_pool = &tb.fast_bool_ternary64_weights;
                let chains_per_item = if hi_bits == 0 { 1usize } else { hi_len };
                let total_chains = params.config.groups * blocks * input * chains_per_item;

                let chain_results: Vec<(
                    Vec<Blake3RowData>,
                    Vec<FastBoolTernary64RowData>,
                    [u64; 4],
                    [u64; 4],
                )> = (0..total_chains)
                    .into_par_iter()
                    .map(|chain_idx| {
                        let base_ctr = (chain_idx * chunks_per_lo) as u64;
                        let mut b3 = Vec::with_capacity(chunks_per_lo);
                        let mut fb = Vec::with_capacity(chunks_per_lo * 2);
                        let mut acc0 = [0u64; 4];
                        let mut acc1 = [0u64; 4];
                        for (c_off, &(idx0, idx1)) in w_indices.iter().enumerate() {
                            let ctr = base_ctr + c_off as u64;
                            let out_state =
                                blake3_compress(&cv_u32, &m_u32, ctr, rem_len, flags);
                            let sel = [
                                u32s_to_f128(&out_state[0..4]),
                                u32s_to_f128(&out_state[4..8]),
                                u32s_to_f128(&out_state[8..12]),
                                u32s_to_f128(&out_state[12..16]),
                            ];
                            b3.push(Blake3RowData {
                                cv: cv_u32,
                                m: m_u32,
                                counter: ctr,
                                block_len: rem_len,
                                flags,
                            });
                            let (_, next0) = FastBoolTernary64Table::advice(
                                &sel,
                                &weights_pool[idx0 as usize],
                                &acc0,
                            );
                            fb.push(FastBoolTernary64RowData {
                                sel,
                                weights_idx: idx0,
                                acc_in: acc0,
                            });
                            acc0 = next0;
                            let (_, next1) = FastBoolTernary64Table::advice(
                                &sel,
                                &weights_pool[idx1 as usize],
                                &acc1,
                            );
                            fb.push(FastBoolTernary64RowData {
                                sel,
                                weights_idx: idx1,
                                acc_in: acc1,
                            });
                            acc1 = next1;
                        }
                        (b3, fb, acc0, acc1)
                    })
                    .collect();

                tb.blake3_rows.reserve(total_xof_blocks);
                tb.fast_bool_ternary64_rows.reserve(total_xof_blocks * 2);
                let mut chain_iter = chain_results.into_iter();
                let flags_hi = (rem_len as u64) | ((flags as u64) << 32);

                for g in 0..params.config.groups {
                    for blk in 0..blocks {
                        let start_o = blk * 4;
                        let active_chans = (output - start_o).min(4);
                        for i in 0..input {
                            let chan_tot: [CircuitExt2; 4] = if hi_bits == 0 {
                                let (b3, fb, acc0, acc1) = chain_iter.next().unwrap();
                                for _ in 0..chunks_per_lo {
                                    let _ = tb.pub_const(F128::new(xof_ctr, flags_hi));
                                    xof_ctr += 1;
                                }
                                tb.blake3_rows.extend(b3);
                                tb.fast_bool_ternary64_rows.extend(fb);
                                let acc_c0 = [
                                    tb.new_wire(F128::new(acc0[0], acc0[1])),
                                    tb.new_wire(F128::new(acc0[2], acc0[3])),
                                ];
                                let acc_c1 = [
                                    tb.new_wire(F128::new(acc1[0], acc1[1])),
                                    tb.new_wire(F128::new(acc1[2], acc1[3])),
                                ];
                                unpack_4_channel_ext2s(tb, acc_c0, acc_c1)
                            } else {
                                let mut tot = [zero_c; 4];
                                for hi in 0..hi_len {
                                    let (b3, fb, acc0, acc1) = chain_iter.next().unwrap();
                                    for _ in 0..chunks_per_lo {
                                        let _ = tb.pub_const(F128::new(xof_ctr, flags_hi));
                                        xof_ctr += 1;
                                    }
                                    tb.blake3_rows.extend(b3);
                                    tb.fast_bool_ternary64_rows.extend(fb);
                                    let acc_c0 = [
                                        tb.new_wire(F128::new(acc0[0], acc0[1])),
                                        tb.new_wire(F128::new(acc0[2], acc0[3])),
                                    ];
                                    let acc_c1 = [
                                        tb.new_wire(F128::new(acc1[0], acc1[1])),
                                        tb.new_wire(F128::new(acc1[2], acc1[3])),
                                    ];
                                    let chan_sums = unpack_4_channel_ext2s(tb, acc_c0, acc_c1);
                                    let hi_w = eq_hi[hi];
                                    for k in 0..active_chans {
                                        let scaled = CircuitExt2::mul(tb, hi_w, chan_sums[k]);
                                        tot[k] = if hi == 0 {
                                            scaled
                                        } else {
                                            CircuitExt2::add(tb, tot[k], scaled)
                                        };
                                    }
                                }
                                tot
                            };
                            let dst_idx = if level == 0 { 0 } else { g * input + i };
                            for k in 0..active_chans {
                                let b_w = boundary[g * output + start_o + k];
                                let prod = CircuitExt2::mul(tb, b_w, chan_tot[k]);
                                next_boundary[dst_idx] =
                                    CircuitExt2::add(tb, next_boundary[dst_idx], prod);
                            }
                        }
                    }
                }
            } else {
                for g in 0..params.config.groups {
                    for blk in 0..blocks {
                        let start_o = blk * 4;
                        let active_chans = (output - start_o).min(4);
                        for i in 0..input {
                            let chan_tot: [CircuitExt2; 4] = if hi_bits == 0 {
                                let mut acc_c0 = zero_acc;
                                let mut acc_c1 = zero_acc;
                                for chunk in 0..chunks_per_lo {
                                    let (out_lo, out_hi) = tb.emit_blake3_block(
                                        cv2,
                                        m2,
                                        xof_ctr,
                                        rem_len,
                                        BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT,
                                    );
                                    xof_ctr += 1;
                                    let sel = [out_lo[0], out_lo[1], out_hi[0], out_hi[1]];
                                    let ((ref w0, idx0), (ref w1, idx1)) = eq_lo_packed[chunk];
                                    acc_c0 = tb.emit_fast_bool_ternary64(&sel, w0, idx0, &acc_c0);
                                    acc_c1 = tb.emit_fast_bool_ternary64(&sel, w1, idx1, &acc_c1);
                                }
                                unpack_4_channel_ext2s(tb, acc_c0, acc_c1)
                            } else {
                                let mut tot = [zero_c; 4];
                                for hi in 0..hi_len {
                                    let mut acc_c0 = zero_acc;
                                    let mut acc_c1 = zero_acc;
                                    for lo_chunk in 0..chunks_per_lo {
                                        let (out_lo, out_hi) = tb.emit_blake3_block(
                                            cv2,
                                            m2,
                                            xof_ctr,
                                            rem_len,
                                            BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT,
                                        );
                                        xof_ctr += 1;
                                        let sel = [out_lo[0], out_lo[1], out_hi[0], out_hi[1]];
                                        let ((ref w0, idx0), (ref w1, idx1)) =
                                            eq_lo_packed[lo_chunk];
                                        acc_c0 =
                                            tb.emit_fast_bool_ternary64(&sel, w0, idx0, &acc_c0);
                                        acc_c1 =
                                            tb.emit_fast_bool_ternary64(&sel, w1, idx1, &acc_c1);
                                    }
                                    let chan_sums = unpack_4_channel_ext2s(tb, acc_c0, acc_c1);
                                    let hi_w = eq_hi[hi];
                                    for k in 0..active_chans {
                                        let scaled = CircuitExt2::mul(tb, hi_w, chan_sums[k]);
                                        tot[k] = if hi == 0 {
                                            scaled
                                        } else {
                                            CircuitExt2::add(tb, tot[k], scaled)
                                        };
                                    }
                                }
                                tot
                            };
                            let dst_idx = if level == 0 { 0 } else { g * input + i };
                            for k in 0..active_chans {
                                let b_w = boundary[g * output + start_o + k];
                                let prod = CircuitExt2::mul(tb, b_w, chan_tot[k]);
                                next_boundary[dst_idx] =
                                    CircuitExt2::add(tb, next_boundary[dst_idx], prod);
                            }
                        }
                    }
                }
            }
            debug_assert_eq!(xof_ctr as usize, total_xof_blocks);
            if level == 0 {
                return next_boundary[0];
            }
            boundary = next_boundary;
        } else {
            let eq_radix = build_eq_table_circuit(tb, &block_point_lsb);
            // Compact path (`radix in {2, 4, 8, 16, 32}`, Levels 1..4):
            // Generate all XOF blocks for this level once, slice into exact `radix`-byte units,
            // and evaluate via `FastBoolTernary64Table` with zero-padded tail!
            let ((w0, idx0), (w1, idx1)) = pack_64_ext2_weights(tb, &eq_radix);
            let mut xof_f128s: Vec<WireId> = Vec::with_capacity(total_xof_blocks * 4);
            for ctr in 0..total_xof_blocks as u64 {
                let (out_lo, out_hi) = tb.emit_blake3_block(
                    cv2,
                    m2,
                    ctr,
                    rem_len,
                    BLAKE3_FLAG_CHUNK_END | BLAKE3_FLAG_ROOT,
                );
                xof_f128s.push(out_lo[0]);
                xof_f128s.push(out_lo[1]);
                xof_f128s.push(out_hi[0]);
                xof_f128s.push(out_hi[1]);
            }

            // Build slice-selector helper matching `radix in {2, 4, 8, 16, 32}`.
            let sel_slices: Vec<[WireId; 4]> = match radix {
                32 => {
                    let count = total_bytes / 32;
                    (0..count)
                        .map(|s| [xof_f128s[2 * s], xof_f128s[2 * s + 1], zero_w, zero_w])
                        .collect()
                }
                16 => {
                    let count = total_bytes / 16;
                    (0..count)
                        .map(|s| [xof_f128s[s], zero_w, zero_w, zero_w])
                        .collect()
                }
                8 => {
                    let mut u64s = Vec::with_capacity(xof_f128s.len() * 2);
                    for &f in &xof_f128s {
                        let (lo, hi) = unpack_pair64(tb, f);
                        u64s.push(lo);
                        u64s.push(hi);
                    }
                    let count = total_bytes / 8;
                    (0..count)
                        .map(|s| [u64s[s], zero_w, zero_w, zero_w])
                        .collect()
                }
                4 => {
                    let mut u32s = Vec::with_capacity(xof_f128s.len() * 4);
                    for &f in &xof_f128s {
                        let (lo, hi) = unpack_pair64(tb, f);
                        let (a0, a1) = split_u64_halves32(tb, lo);
                        let (a2, a3) = split_u64_halves32(tb, hi);
                        u32s.extend_from_slice(&[a0, a1, a2, a3]);
                    }
                    let count = total_bytes / 4;
                    (0..count)
                        .map(|s| [u32s[s], zero_w, zero_w, zero_w])
                        .collect()
                }
                2 => {
                    let mut u16s = Vec::with_capacity(xof_f128s.len() * 8);
                    for &f in &xof_f128s {
                        let (lo, hi) = unpack_pair64(tb, f);
                        u16s.extend_from_slice(&split_u64_quarters16(tb, lo));
                        u16s.extend_from_slice(&split_u64_quarters16(tb, hi));
                    }
                    let count = total_bytes / 2;
                    (0..count)
                        .map(|s| [u16s[s], zero_w, zero_w, zero_w])
                        .collect()
                }
                _ => panic!("unsupported FastBool radix {radix}"),
            };

            let mut next_boundary = if level == 0 {
                vec![zero_c; 1]
            } else {
                vec![zero_c; params.config.groups * input]
            };
            let mut slice_idx = 0usize;
            for g in 0..params.config.groups {
                for blk in 0..blocks {
                    let start_o = blk * 4;
                    let active_chans = (output - start_o).min(4);
                    for i in 0..input {
                        let sel = &sel_slices[slice_idx];
                        slice_idx += 1;
                        let acc_c0 = tb.emit_fast_bool_ternary64(sel, &w0, idx0, &zero_acc);
                        let acc_c1 = tb.emit_fast_bool_ternary64(sel, &w1, idx1, &zero_acc);
                        let chan_sums = unpack_4_channel_ext2s(tb, acc_c0, acc_c1);
                        let dst_idx = if level == 0 { 0 } else { g * input + i };
                        for k in 0..active_chans {
                            let b_w = boundary[g * output + start_o + k];
                            let prod = CircuitExt2::mul(tb, b_w, chan_sums[k]);
                            next_boundary[dst_idx] =
                                CircuitExt2::add(tb, next_boundary[dst_idx], prod);
                        }
                    }
                }
            }
            debug_assert_eq!(slice_idx, sel_slices.len());
            if level == 0 {
                return next_boundary[0];
            }
            boundary = next_boundary;
        }
    }
    unreachable!("FastBool levels are non-empty")
}

/// Complete in-circuit verifier matching `fluxe_batch_statement::fast_bool::verify_fast_bool`
/// (`Sampler::Blake3`, `160` outputs, `balanced160`, exact word/group norm caps).
pub(crate) fn verify_fast_bool_circuit<F>(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    g_nv: usize,
    v_nv: Option<usize>,
    lin_target: CircuitExt2,
    eval_lin_weight: F,
) -> FastBoolCircuitOutput
where
    F: FnOnce(&mut TraceBuilder<'_>, &[CircuitExt2]) -> CircuitExt2,
{
    let log_n = match v_nv {
        Some(vn) => {
            assert!(vn <= g_nv, "v_nv > g_nv in FastBool circuit");
            g_nv + 1
        }
        None => g_nv,
    };
    let params = Parameters::new(log_n).expect("valid FastBool Parameters");
    assert!(
        params.cap < (1u128 << 61),
        "FastBool cap must fit in < 2^61 so running sum checks stay < 2^62 < p"
    );
    let cap_u64 = params.cap as u64;

    // 1. Absorb header and draw 32-byte projection seed (`absorb_and_draw_seed`).
    let mut header = params.encode();
    header.extend_from_slice(&(g_nv as u64).to_le_bytes());
    header.extend_from_slice(&(v_nv.unwrap_or(0) as u64).to_le_bytes());
    header.push(u8::from(v_nv.is_some()));
    ks.absorb_public_bytes(tb, &header);

    let seed_exts = ks.challenge_ext2(tb, 2);
    let seed_f128 = [
        tb.emit_pair_pack(seed_exts[0].c0, seed_exts[0].c1),
        tb.emit_pair_pack(seed_exts[1].c0, seed_exts[1].c1),
    ];

    // 2. Receive 40 packed Ext2 outputs (= 80 Fp64 = 160 biased 31-bit signed integers),
    //    enforce `|w| <= 2^30 - 1`, per-word `w^2 <= cap`, and per-group `sum_{k=0}^{39} w^2 <= cap`!
    let packed_out = ks.receive_ext2_group(tb, proof_bytes, PACKED_OUTPUT_EXTS);
    let mask_top2 = tb.pub_const(F128::new(!((1u64 << 62) - 1), 0));
    let mask_hi33 = tb.pub_const(F128::new(!MASK_31, 0));
    let pow31 = tb.pub_const(F128::new(1u64 << 31, 0));
    let one_w = tb.pub_const(F128::ONE);
    let zero_w = tb.pub_const(F128::ZERO);
    let bias_w = tb.pub_const(F128::new(OUTPUT_BIAS_31, 0));
    let cap_w = tb.pub_const(F128::new(cap_u64, 0));

    let mut outputs_fp: Vec<WireId> = Vec::with_capacity(OUTPUTS);
    let mut outputs_sq: Vec<WireId> = Vec::with_capacity(OUTPUTS);

    let mut unpack_pair = |tb: &mut TraceBuilder<'_>, packed_w: WireId| {
        // Check packed_w < 2^62
        tb.emit_word_check(packed_w, mask_top2, 1);
        let pv = tb.wires[packed_w.0 as usize].val.lo;
        let ua_v = pv & MASK_31;
        let ub_v = (pv >> 31) & MASK_31;
        let ua_w = tb.new_wire(F128::new(ua_v, 0));
        let ub_w = tb.new_wire(F128::new(ub_v, 0));
        tb.emit_word_check(ua_w, mask_hi33, 1);
        tb.emit_word_check(ub_w, mask_hi33, 1);
        let ub_sh = tb.emit_mul(ub_w, pow31);
        let recon = tb.emit_xor(ua_w, ub_sh);
        tb.assert_eq_wires(recon, packed_w);

        for (u_w, u_v) in [(ua_w, ua_v), (ub_w, ub_v)] {
            // Enforce `1 <= u <= 2^31 - 1` (i.e. `|w| <= 2^30 - 1`): `u_m1 = u - 1 < 2^31`.
            let u_m1_v = u_v.wrapping_sub(1) & MASK_31;
            let u_m1_w = tb.new_wire(F128::new(u_m1_v, 0));
            tb.emit_word_check(u_m1_w, mask_hi33, 1);
            let check_u = tb.emit_add_sub(u_m1_w, one_w, false);
            tb.assert_eq_wires(check_u, u_w);

            // Centered field value `y_fp = u - 2^30 (mod p)` and exact integer square `w^2 < 2^60 < p`.
            let y_fp = tb.emit_add_sub(u_w, bias_w, true);
            let w_sq = tb.emit_mul(y_fp, y_fp);
            // Per-word cap check `w^2 <= cap`.
            tb.emit_word_check(w_sq, cap_w, 4);
            outputs_fp.push(y_fp);
            outputs_sq.push(w_sq);
        }
    };

    for ext in &packed_out {
        unpack_pair(tb, ext.c0);
        unpack_pair(tb, ext.c1);
    }
    debug_assert_eq!(outputs_fp.len(), OUTPUTS);

    // Per-group exact squared-norm cap check: because every `w_sq <= cap < 2^61`, checking
    // `running_sum <= cap` at every addition step guarantees `g_sum + w_sq < 2^62 < p` (zero wraparound)!
    let group_width = OUTPUTS / GROUPS; // 40
    for g in 0..GROUPS {
        let mut g_sum = zero_w;
        for k in 0..group_width {
            g_sum = tb.emit_add_sub(g_sum, outputs_sq[g * group_width + k], false);
            tb.emit_word_check(g_sum, cap_w, 4);
        }
    }

    // 3. Draw 160 `lambda` challenges and compute initial `running_claim = <y, lambda> + lin_target`.
    let lambda = ks.challenge_ext2(tb, OUTPUTS);
    let mut running_claim = lin_target;
    for (&y_fp, &lam) in outputs_fp.iter().zip(&lambda) {
        let term = CircuitExt2::mul_scalar(tb, lam, y_fp);
        running_claim = CircuitExt2::add(tb, running_claim, term);
    }

    // 4. Degree-2 sumcheck (`log_n` rounds, MSB-first).
    let mut binding_point_msb = Vec::with_capacity(log_n);
    for _round in 0..log_n {
        let msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        let c0 = msg[0];
        let c2 = msg[1];
        // c1 = running_claim - 2*c0 - c2
        let two_c0 = CircuitExt2::add(tb, c0, c0);
        let c0_plus_c2 = CircuitExt2::add(tb, two_c0, c2);
        let c1 = CircuitExt2::sub(tb, running_claim, c0_plus_c2);
        let r = ks.challenge_ext2(tb, 1)[0];
        let r_c2 = CircuitExt2::mul(tb, r, c2);
        let inner = CircuitExt2::add(tb, c1, r_c2);
        let r_inner = CircuitExt2::mul(tb, r, inner);
        running_claim = CircuitExt2::add(tb, c0, r_inner);
        binding_point_msb.push(r);
    }

    let r_lsb: Vec<CircuitExt2> = binding_point_msb.iter().rev().copied().collect();
    let one_c = CircuitExt2::one(tb);

    // 5. Terminal claim(s) & optional `(G, V)` split.
    let (g_logical, v_opening, u_star) = match v_nv {
        None => {
            let term = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
            (term, None, term)
        }
        Some(vn) => {
            let term = ks.receive_ext2_group(tb, proof_bytes, 2);
            let g_log = term[0];
            let v_log = term[1];
            let r_msb = binding_point_msb[0];
            let one_m_r_msb = CircuitExt2::sub(tb, one_c, r_msb);
            // pad = prod_{k = vn..g_nv} (1 - r_lsb[k])
            let mut pad = one_c;
            for &rk in &r_lsb[vn..g_nv] {
                let one_m_rk = CircuitExt2::sub(tb, one_c, rk);
                pad = CircuitExt2::mul(tb, pad, one_m_rk);
            }
            let lhs = CircuitExt2::mul(tb, one_m_r_msb, g_log);
            let pv = CircuitExt2::mul(tb, pad, v_log);
            let rhs = CircuitExt2::mul(tb, r_msb, pv);
            let u = CircuitExt2::add(tb, lhs, rhs);
            let v_neg = CircuitExt2::neg(tb, v_log);
            (g_log, Some((r_lsb[..vn].to_vec(), v_log, v_neg)), u)
        }
    };

    // 6. Seeded `Sampler::Blake3` projection weight + linear weight + terminal check!
    let proj_weight = projection_weight_blake3_circuit(tb, &params, seed_f128, &binding_point_msb, &lambda);
    let lin_weight = eval_lin_weight(tb, &r_lsb);
    let u_m1 = CircuitExt2::sub(tb, u_star, one_c);
    let u_m1_p = CircuitExt2::add(tb, u_m1, proj_weight);
    let factor = CircuitExt2::add(tb, u_m1_p, lin_weight);
    let expected = CircuitExt2::mul(tb, u_star, factor);
    CircuitExt2::assert_eq(tb, expected, running_claim);

    let g_negated = CircuitExt2::neg(tb, g_logical);
    FastBoolCircuitOutput {
        binding_point_msb,
        g_point_lsb: r_lsb[..g_nv].to_vec(),
        g_logical,
        g_negated,
        v_opening,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedStageB, debug_check_wiring_values, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables};
    use crate::coupling::Fp64Ext2;
    use crate::sponge_circuit::eval_eq_circuit;
    use crate::tables::WeightCrtTable;
    use fluxe_batch_statement::config::{FluxeBaseField, FluxeExtField};
    use fluxe_batch_statement::fast_bool::{DenseLinearBatch, prove_fast_bool, verify_fast_bool};
    use fluxe_batch_statement::field::{eq_eval, eq_eval_table};
    use fluxe_batch_statement::negbit::PackedBitTable;
    use jolt_field::{Ring, Zero};

    fn jolt_to_ext2(v: FluxeExtField) -> Fp64Ext2 {
        Fp64Ext2::new(v.c0().to_canonical_u64(), v.c1().to_canonical_u64())
    }

    #[test]
    fn test_fast_bool_blake3_circuit_flock_prove_verify_and_fault_injection() {
        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        // g_nv = 12 (`log_n = 12` exercises `radices = [16, 4, 4, 4, 4]` and non-trivial linear batch!)
        let g_nv = 12usize;
        let mut g = PackedBitTable::zeros(g_nv, 1 << g_nv).unwrap();
        for i in 0usize..(1 << g_nv) {
            if (i.wrapping_mul(17) + 3) % 5 == 0 {
                g.set_bit(i, true);
            }
        }
        let q: Vec<FluxeExtField> = (0..g_nv)
            .map(|k| {
                FluxeExtField::new(
                    FluxeBaseField::from_u64(k as u64 + 7),
                    FluxeBaseField::from_u64(k as u64 + 19),
                )
            })
            .collect();
        let weights = eq_eval_table(&q);
        let mut target = FluxeExtField::zero();
        for i in 0..(1 << g_nv) {
            if g.get_bit(i) {
                target += weights[i];
            }
        }

        let session = b"FLUXE-FASTBOOL-CIRCUIT-TEST-V2";
        let mut p_chan = akita_transcript::new_prover_channel(session);
        let p_open = prove_fast_bool(
            &g,
            None,
            Some(DenseLinearBatch { weights, target }),
            &mut p_chan,
        )
        .expect("prove fast_bool");
        let proof_bytes = p_chan.narg_string().to_vec();

        // Native verifier sanity check
        let mut v_chan = akita_transcript::new_verifier_channel(session, &proof_bytes);
        let v_open = verify_fast_bool(g_nv, None, target, |r| eq_eval(&q, r), &mut v_chan)
            .expect("native verify fast_bool");
        assert_eq!(p_open, v_open);

        let build = |bytes: &[u8], mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let mut ks = KeccakSpongeCircuit::new_standalone_verifier(&mut tb, session);
            let q_c: Vec<CircuitExt2> = q
                .iter()
                .map(|&v| CircuitExt2::from_public(&mut tb, jolt_to_ext2(v)))
                .collect();
            let target_c = CircuitExt2::from_public(&mut tb, jolt_to_ext2(target));

            let out = verify_fast_bool_circuit(
                &mut tb,
                &mut ks,
                bytes,
                g_nv,
                None,
                target_c,
                |tb, r_lsb| eval_eq_circuit(tb, &q_c, r_lsb),
            );
            ks.check_eof(bytes);

            let exp_g_neg = CircuitExt2::from_public(&mut tb, jolt_to_ext2(v_open.g_negated));
            CircuitExt2::assert_eq(&mut tb, out.g_negated, exp_g_neg);
            for (got, &exp) in out.g_point_lsb.iter().zip(&v_open.g_point_lsb) {
                let ec = CircuitExt2::from_public(&mut tb, jolt_to_ext2(exp));
                CircuitExt2::assert_eq(&mut tb, *got, ec);
            }
            tb.finish(64, Vec::new())
        };

        // 1. Honest proof: wiring check + full Flock CPU prove + verify!
        let honest = build(&proof_bytes, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        eprintln!(
            "[FastBool Sampler::Blake3 g_nv={g_nv}] dense_words={} ({:.2}M) dense_m={} blake3={} ternary64={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.blake3_rows.len(),
            prepared.trace.fast_bool_ternary64_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest FastBool Sampler::Blake3 Flock proof must verify");

        // 2. Fault injection: tamper with a sumcheck round message -> Flock MUST reject!
        let mut bad_bytes = proof_bytes.clone();
        bad_bytes[640] ^= 1;
        let bad_trace = build(&bad_bytes, BuildMode::Lenient);
        assert!(bad_trace.violations > 0, "forged FastBool round must violate circuit");
        let bad_prep = PreparedStageB::compile(&tables, bad_trace);
        let (bad_bundle, _) = prove_cpu(&tables, &bad_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle).is_err(),
            "forged FastBool proof was accepted!"
        );
    }
}
