// Native compiled 2D-grid CUDA witness packer with on-GPU advice generation for
// Fp64Ext2SlotDot (401,113 gates, k_log = 19, 3,134 F128 columns).
//
// Splits each row into 185 completely independent subblocks:
//   - sb = 0:          Header (243 IO words + 2072 quotient advice bits + const one)
//   - sb = 1..176:     22 odd prime-power moduli x 8 (r, c) lanes
//   - sb = 177..184:   mod-2^16 Winograd check x 8 (r, c) lanes
//
// 2D launch grid `(ceil(n_t / TPB), 185)` saturates GPU SMs even for small `n_t`,
// uses zero shared memory, computes per-subblock advice inline with zero temporary
// advice buffers, pre-zeroes only the 184 shared boundary columns (using atomicOr
// on partial first/last words), and writes all interior columns via coalesced
// 16-byte F128 stores. Host-compilable for C++ oracle validation.
#pragma once
#include <cstdint>
#include "union_ffi.h"

#ifndef __CUDACC__
#define FP64E2SD_DEV inline
#define FP64E2SD_NOINLINE inline
#define FP64E2SD_RODATA static const
#else
#define FP64E2SD_DEV __device__ __forceinline__
#define FP64E2SD_NOINLINE __device__ __noinline__
#define FP64E2SD_RODATA static const __device__
#endif

#include "fp64_ext2_slot_dot_sched.cuh"

FP64E2SD_DEV uint32_t fp64e2sd_ldg_u32(const uint32_t* p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}

FP64E2SD_DEV uint32_t fp64e2sd_extract_bits(FlockF128 v, uint32_t off, uint32_t nb) {
    uint64_t mask = (1ull << nb) - 1ull;
    if (off + nb <= 64u) {
        return (uint32_t)((v.lo >> off) & mask);
    } else if (off >= 64u) {
        return (uint32_t)((v.hi >> (off - 64u)) & mask);
    } else {
        uint64_t combined = (v.lo >> off) | (v.hi << (64u - off));
        return (uint32_t)(combined & mask);
    }
}

FP64E2SD_DEV void fp64e2sd_insert_bits(uint64_t& lo, uint64_t& hi, uint32_t val, uint32_t off) {
    uint64_t v = (uint64_t)val;
    if (off < 64u) {
        lo |= (v << off);
        if (off + 8u > 64u) {
            hi |= (v >> (64u - off));
        }
    } else {
        hi |= (v << (off - 64u));
    }
}

FP64E2SD_DEV uint16_t fp64e2sd_extract_u16(FlockF128 v, uint32_t idx) {
    if (idx < 4u) {
        return (uint16_t)((v.lo >> (idx * 16u)) & 0xFFFFull);
    } else {
        return (uint16_t)((v.hi >> ((idx - 4u) * 16u)) & 0xFFFFull);
    }
}

// Coalesced column-major subblock bit-packer: plain 16-byte F128 stores on
// exclusively-owned interior columns, atomicOr only on shared partial boundary columns.
template <typename WordT, bool WRITE_AB>
struct Fp64E2sdSubblockPacker {
    WordT* __restrict__ q_slot;
    WordT* __restrict__ a_slot;
    WordT* __restrict__ b_slot;
    uint64_t n_t;
    uint64_t row;
    uint32_t col;
    uint32_t bit_pos;
    bool first_partial;
    uint64_t z_lo, z_hi;
    uint64_t a_lo, a_hi;
    uint64_t b_lo, b_hi;

    FP64E2SD_DEV void init(
        WordT* q, WordT* a, WordT* b, uint64_t nt, uint64_t r, uint32_t gate_start)
    {
        q_slot = q; a_slot = a; b_slot = b;
        n_t = nt; row = r;
        col = gate_start >> 7;
        bit_pos = gate_start & 127u;
        first_partial = (bit_pos != 0u);
        z_lo = 0ull; z_hi = 0ull;
        a_lo = 0ull; a_hi = 0ull;
        b_lo = 0ull; b_hi = 0ull;
    }

    FP64E2SD_DEV void store_col(
        uint32_t c,
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi) const
    {
        const uint64_t idx = (uint64_t)c * n_t + row;
        WordT wz; wz.lo = zlo; wz.hi = zhi;
        q_slot[idx] = wz;
        if constexpr (WRITE_AB) {
            WordT wa; wa.lo = alo; wa.hi = ahi;
            WordT wb; wb.lo = blo; wb.hi = bhi;
            a_slot[idx] = wa;
            b_slot[idx] = wb;
        }
    }

    FP64E2SD_DEV void atomic_or_word(WordT* slot, uint64_t idx, uint64_t lo, uint64_t hi) const {
#ifdef __CUDA_ARCH__
        if (lo != 0ull) atomicOr(reinterpret_cast<unsigned long long*>(&slot[idx].lo), (unsigned long long)lo);
        if (hi != 0ull) atomicOr(reinterpret_cast<unsigned long long*>(&slot[idx].hi), (unsigned long long)hi);
#else
        slot[idx].lo |= lo;
        slot[idx].hi |= hi;
#endif
    }

    FP64E2SD_DEV void atomic_or_col(
        uint32_t c,
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi) const
    {
        const uint64_t idx = (uint64_t)c * n_t + row;
        atomic_or_word(q_slot, idx, zlo, zhi);
        if constexpr (WRITE_AB) {
            atomic_or_word(a_slot, idx, alo, ahi);
            atomic_or_word(b_slot, idx, blo, bhi);
        }
    }

    FP64E2SD_DEV void push1(uint32_t vz, uint32_t va, uint32_t vb) {
        if (bit_pos < 64u) {
            z_lo |= (uint64_t)(vz & 1u) << bit_pos;
            if constexpr (WRITE_AB) {
                a_lo |= (uint64_t)(va & 1u) << bit_pos;
                b_lo |= (uint64_t)(vb & 1u) << bit_pos;
            }
            bit_pos += 1u;
        } else {
            const uint32_t s = bit_pos - 64u;
            z_hi |= (uint64_t)(vz & 1u) << s;
            if constexpr (WRITE_AB) {
                a_hi |= (uint64_t)(va & 1u) << s;
                b_hi |= (uint64_t)(vb & 1u) << s;
            }
            bit_pos += 1u;
            if (bit_pos == 128u) {
                if (first_partial) {
                    atomic_or_col(col, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
                    first_partial = false;
                } else {
                    store_col(col, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
                }
                col += 1u;
                bit_pos = 0u;
                z_lo = 0ull; z_hi = 0ull;
                if constexpr (WRITE_AB) {
                    a_lo = 0ull; a_hi = 0ull;
                    b_lo = 0ull; b_hi = 0ull;
                }
            }
        }
    }

    FP64E2SD_DEV void push_input_bits(uint32_t val, uint32_t nbits) {
        for (uint32_t i = 0u; i < nbits; ++i) {
            uint32_t bit = (val >> i) & 1u;
            push1(bit, bit, bit);
        }
    }

    FP64E2SD_DEV void finish() {
        if (bit_pos > 0u) {
            atomic_or_col(col, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
            bit_pos = 0u;
            z_lo = 0ull; z_hi = 0ull;
            a_lo = 0ull; a_hi = 0ull;
            b_lo = 0ull; b_hi = 0ull;
        }
    }
};

// Schedule-driven Boolean gate engine for Fp64Ext2SlotDot (xor_gt127 == 0, and_skip == 0).
template <typename WordT, bool WRITE_AB>
struct Fp64E2sdEngine {
    Fp64E2sdSubblockPacker<WordT, WRITE_AB>& pk;
    const uint32_t* maj_ops;
    const uint32_t* lin_emit;
    const uint32_t* zero_skip;
    uint32_t maj_idx;
    uint32_t lin_idx;
    uint32_t zero_idx;

    FP64E2SD_DEV uint32_t band(uint32_t x, uint32_t y) {
        uint32_t va = x & 1u;
        uint32_t vb = y & 1u;
        uint32_t vz = va & vb;
        pk.push1(vz, va, vb);
        return vz;
    }

    FP64E2SD_DEV void maybe_lin(uint32_t s) {
        uint32_t idx = lin_idx++;
        if ((fp64e2sd_ldg_u32(lin_emit + (idx >> 5)) >> (idx & 31u)) & 1u) {
            uint32_t v = s & 1u;
            pk.push1(v, v, 1u);
        }
    }

    FP64E2SD_DEV void zero(uint32_t e) {
        if (zero_skip != nullptr) {
            uint32_t idx = zero_idx++;
            if ((fp64e2sd_ldg_u32(zero_skip + (idx >> 5)) >> (idx & 31u)) & 1u) {
                return;
            }
        }
        pk.push1(0u, 1u, e & 1u);
    }

    FP64E2SD_DEV uint32_t majority(uint32_t a, uint32_t b, uint32_t c) {
        a &= 1u; b &= 1u; c &= 1u;
        uint32_t idx = maj_idx++;
        uint32_t op = (fp64e2sd_ldg_u32(maj_ops + (idx >> 3)) >> ((idx & 7u) * 4u)) & 0xfu;
        if (op == 6u) return (a & b) | (a & c) | (b & c);
        if (op == 7u) return band(b, c);
        if (op == 8u) return band(a, c);
        if (op == 9u) return band(a, b);
        const bool emit_prod = (op < 6u);
        const uint32_t pc = emit_prod ? op : (op - 10u);
        uint32_t x, y, z;
        switch (pc) {
            case 0u: x = a; y = b; z = c; break;
            case 1u: x = a; y = c; z = b; break;
            case 2u: x = b; y = a; z = c; break;
            case 3u: x = b; y = c; z = a; break;
            case 4u: x = c; y = a; z = b; break;
            default: x = c; y = b; z = a; break;
        }
        uint32_t xz = x ^ z;
        uint32_t yz = y ^ z;
        uint32_t prod = emit_prod ? band(xz, yz) : (xz & yz);
        return prod ^ z;
    }

    FP64E2SD_DEV uint32_t add_with_carry_u32(uint32_t a, uint32_t b, uint32_t n, uint32_t& carry_out) {
        uint32_t carry = 0u;
        uint32_t out = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (a >> i) & 1u;
            uint32_t bi = (b >> i) & 1u;
            out |= ((ai ^ bi ^ carry) << i);
            carry = majority(ai, bi, carry);
        }
        carry_out = carry;
        return out;
    }

    FP64E2SD_DEV uint32_t add_trunc_u32(uint32_t a, uint32_t b, uint32_t n) {
        uint32_t carry = 0u;
        uint32_t out = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (a >> i) & 1u;
            uint32_t bi = (b >> i) & 1u;
            out |= ((ai ^ bi ^ carry) << i);
            if (i + 1u < n) carry = majority(ai, bi, carry);
        }
        return out;
    }

    // FIFO CSA reduction on 64-bit columns (odd moduli: max live depth = 34 <= 64).
    FP64E2SD_NOINLINE void csa_reduce_fifo64(uint64_t* bits, uint8_t* len, uint32_t width) {
        for (uint32_t i = 0u; i < width; ++i) {
            uint64_t cb = bits[i];
            uint32_t cl = len[i];
            while (cl > 2u) {
                uint32_t x = (uint32_t)(cb & 1ull);
                uint32_t y = (uint32_t)((cb >> 1) & 1ull);
                uint32_t z = (uint32_t)((cb >> 2) & 1ull);
                cb >>= 3;
                cl -= 3u;
                uint32_t s = x ^ y ^ z;
                maybe_lin(s);
                cb |= ((uint64_t)s << cl);
                cl += 1u;
                uint32_t carry = majority(x, y, z);
                if (i + 1u < width) {
                    uint32_t nl = len[i + 1u];
                    bits[i + 1u] |= ((uint64_t)carry << nl);
                    len[i + 1u] = (uint8_t)(nl + 1u);
                } else {
                    zero(carry);
                }
            }
            bits[i] = cb;
            len[i] = (uint8_t)cl;
        }
    }

    // Truncated FIFO CSA reduction on 128-bit columns (mod 2^16: max live depth = 127 <= 128).
    FP64E2SD_NOINLINE void csa_reduce_trunc_fifo128(uint64_t* lo, uint64_t* hi, uint8_t* len, uint32_t width) {
        for (uint32_t i = 0u; i < width; ++i) {
            uint64_t clo = lo[i];
            uint64_t chi = hi[i];
            uint32_t cl = len[i];
            while (cl > 2u) {
                uint32_t x = (uint32_t)(clo & 1ull);
                uint32_t y = (uint32_t)((clo >> 1) & 1ull);
                uint32_t z = (uint32_t)((clo >> 2) & 1ull);
                clo = (clo >> 3) | (chi << 61);
                chi >>= 3;
                cl -= 3u;
                uint32_t s = x ^ y ^ z;
                maybe_lin(s);
                if (cl < 64u) clo |= ((uint64_t)s << cl);
                else chi |= ((uint64_t)s << (cl - 64u));
                cl += 1u;
                if (i + 1u < width) {
                    uint32_t carry = majority(x, y, z);
                    uint32_t nl = len[i + 1u];
                    if (nl < 64u) lo[i + 1u] |= ((uint64_t)carry << nl);
                    else hi[i + 1u] |= ((uint64_t)carry << (nl - 64u));
                    len[i + 1u] = (uint8_t)(nl + 1u);
                }
            }
            lo[i] = clo;
            hi[i] = chi;
            len[i] = (uint8_t)cl;
        }
    }
};

// Exact per-(modulus, lane) advice for odd prime-power modulus `i` (`16` integer MADs).
FP64E2SD_DEV void fp64_e2sd_odd_advice_single(
    uint32_t i, uint32_t r, uint32_t c, uint32_t lane,
    const FlockFp64Ext2SlotDotRow& row,
    const FlockFp64Ext2SlotDotWChunk& wc,
    const FlockFp64Ext2SlotDotXChunk& xc,
    uint32_t& out_i, uint32_t& q_i)
{
    const uint32_t m = fp64e2sd_ldg_u32(FP64_E2SD_ODD_MODS + i);
    const uint32_t nb = fp64e2sd_ldg_u32(FP64_E2SD_ODD_BITS + i);
    const uint32_t off = fp64e2sd_ldg_u32(FP64_E2SD_ODD_OFFS + i);
    const uint32_t bw_i = fp64e2sd_extract_bits(wc.bw_odd[r], off, nb);
    const uint32_t bx_i = fp64e2sd_extract_bits(xc.bx_odd[c], off, nb);
    const uint32_t acc_in_i = fp64e2sd_extract_bits(row.acc_in_odd[lane], off, nb);
    uint32_t sum_pairs = 0u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint32_t w0 = fp64e2sd_extract_bits(wc.w_crt_odd[r][2u * k], off, nb);
        uint32_t w1 = fp64e2sd_extract_bits(wc.w_crt_odd[r][2u * k + 1u], off, nb);
        uint32_t x0 = fp64e2sd_extract_bits(xc.x_crt_odd[c][2u * k], off, nb);
        uint32_t x1 = fp64e2sd_extract_bits(xc.x_crt_odd[c][2u * k + 1u], off, nb);
        sum_pairs += (w0 + x1) * (w1 + x0);
    }
    const uint32_t lhs = 2u * m + acc_in_i + sum_pairs;
    const uint32_t num = lhs + 2u * m - bw_i - bx_i;
    const uint32_t q_num = num / m;
    out_i = num - q_num * m;
    q_i = q_num - 2u;
}

// Exact per-lane advice for mod 2^16 (`16` uint16 MADs).
FP64E2SD_DEV uint16_t fp64_e2sd_pow2_advice_single(
    uint32_t r, uint32_t c, uint32_t lane,
    const FlockFp64Ext2SlotDotRow& row,
    const FlockFp64Ext2SlotDotWChunk& wc,
    const FlockFp64Ext2SlotDotXChunk& xc)
{
    uint16_t bw_p2 = (uint16_t)((wc.bw_pow2 >> (r * 16u)) & 0xFFFFull);
    uint16_t bx_p2 = xc.bx_pow2[c];
    uint16_t sum16 = fp64e2sd_extract_u16(row.acc_in_pow2, lane);
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint32_t g = k >> 2;
        uint32_t j0 = (k & 3u) * 2u;
        uint16_t w0 = fp64e2sd_extract_u16(wc.w_mod16[r][g], j0);
        uint16_t w1 = fp64e2sd_extract_u16(wc.w_mod16[r][g], j0 + 1u);
        uint16_t x0 = fp64e2sd_extract_u16(xc.x_mod16[c][g], j0);
        uint16_t x1 = fp64e2sd_extract_u16(xc.x_mod16[c][g], j0 + 1u);
        uint16_t a = (uint16_t)(w0 + x1);
        uint16_t b = (uint16_t)(w1 + x0);
        sum16 = (uint16_t)(sum16 + (uint16_t)(a * b));
    }
    return (uint16_t)(sum16 - bw_p2 - bx_p2);
}

// Execute one subblock (`sb in [0, 185)`) for row `row_idx`.
template <typename WordT, bool WRITE_AB>
FP64E2SD_DEV void fp64_e2sd_pack_subblock_dense(
    uint32_t sb,
    const FlockFp64Ext2SlotDotRow* __restrict__ rows,
    const FlockFp64Ext2SlotDotWChunk* __restrict__ w_chunks,
    const FlockFp64Ext2SlotDotXChunk* __restrict__ x_chunks,
    uint64_t n_t,
    uint64_t row_idx,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    const FlockFp64Ext2SlotDotRow& row = rows[row_idx];
    const FlockFp64Ext2SlotDotWChunk& wc = w_chunks[row.w_chunk_idx];
    const FlockFp64Ext2SlotDotXChunk& xc = x_chunks[row.x_chunk_idx];

    if (sb == 0u) {
        // Subblock 0: Header (words 0..242 IO + 2072 q_dot advice bits + const one = 33,177 bits).
        Fp64E2sdSubblockPacker<WordT, WRITE_AB> pk;
        pk.init(q_slot, a_slot, b_slot, n_t, row_idx, 243u * 128u);

        const uint64_t BIT63 = 1ull << 63;
        auto store_odd127 = [&](uint32_t col, FlockF128 v) {
            uint64_t zlo = v.lo;
            uint64_t zhi = v.hi & ~BIT63;
            pk.store_col(col, zlo, zhi, zlo, zhi, zlo, zhi | BIT63);
        };
        auto store_full128 = [&](uint32_t col, FlockF128 v) {
            pk.store_col(col, v.lo, v.hi, v.lo, v.hi, v.lo, v.hi);
        };

        // Words 0..63: X0/X1 odd CRT
        for (uint32_t k = 0u; k < 32u; ++k) store_odd127(k, xc.x_crt_odd[0][k]);
        for (uint32_t k = 0u; k < 32u; ++k) store_odd127(32u + k, xc.x_crt_odd[1][k]);
        // Words 64..71: X0/X1 mod 2^16
        for (uint32_t g = 0u; g < 4u; ++g) store_full128(64u + g, xc.x_mod16[0][g]);
        for (uint32_t g = 0u; g < 4u; ++g) store_full128(68u + g, xc.x_mod16[1][g]);
        // Words 72..73: BX_ODD
        store_odd127(72u, xc.bx_odd[0]);
        store_odd127(73u, xc.bx_odd[1]);
        // Words 74..75: BX_POW2 (bits 0..15 Input, bits 16..127 Linear([]))
        for (uint32_t c = 0u; c < 2u; ++c) {
            uint64_t v = (uint64_t)xc.bx_pow2[c];
            pk.store_col(74u + c, v, 0ull, v, 0ull, v | 0xFFFFFFFFFFFF0000ull, ~0ull);
        }
        // Words 76..203: W_CRT_ODD
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t k = 0u; k < 32u; ++k) {
                store_odd127(76u + r * 32u + k, wc.w_crt_odd[r][k]);
            }
        }
        // Words 204..219: W_MOD16
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t g = 0u; g < 4u; ++g) {
                store_full128(204u + r * 4u + g, wc.w_mod16[r][g]);
            }
        }
        // Words 220..223: BW_ODD
        for (uint32_t r = 0u; r < 4u; ++r) store_odd127(220u + r, wc.bw_odd[r]);
        // Word 224: BW_POW2 (bits 0..63 Input, bits 64..127 Linear([]))
        pk.store_col(224u, wc.bw_pow2, 0ull, wc.bw_pow2, 0ull, wc.bw_pow2, ~0ull);
        // Words 225..232: ACC_IN_ODD
        for (uint32_t lane = 0u; lane < 8u; ++lane) store_odd127(225u + lane, row.acc_in_odd[lane]);
        // Word 233: ACC_IN_POW2
        store_full128(233u, row.acc_in_pow2);

        // Compute & store ACC_OUT_ODD (words 234..241), ACC_OUT_POW2 (word 242),
        // and stream q_dot (words 243..259 bits 0..23) + one (word 259 bit 24).
        uint64_t p2_lo = 0ull, p2_hi = 0ull;
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            uint32_t r = lane >> 1;
            uint32_t c = lane & 1u;
            uint64_t out_lo = 0ull, out_hi = 0ull;
            for (uint32_t i = 0u; i < 22u; ++i) {
                uint32_t out_i = 0u, q_i = 0u;
                fp64_e2sd_odd_advice_single(i, r, c, lane, row, wc, xc, out_i, q_i);
                uint32_t off = fp64e2sd_ldg_u32(FP64_E2SD_ODD_OFFS + i);
                uint32_t nb = fp64e2sd_ldg_u32(FP64_E2SD_ODD_BITS + i);
                fp64e2sd_insert_bits(out_lo, out_hi, out_i, off);
                pk.push_input_bits(q_i, nb + 6u);
            }
            FlockF128 acc_out_v{out_lo, out_hi};
            store_odd127(234u + lane, acc_out_v);

            uint16_t p2_lane = fp64_e2sd_pow2_advice_single(r, c, lane, row, wc, xc);
            if (lane < 4u) p2_lo |= ((uint64_t)p2_lane << (lane * 16u));
            else p2_hi |= ((uint64_t)p2_lane << ((lane - 4u) * 16u));
        }
        FlockF128 acc_out_p2{p2_lo, p2_hi};
        store_full128(242u, acc_out_p2);
        // Bit 33176: const one (Gate::Input = 1).
        pk.push1(1u, 1u, 1u);
        pk.finish();
        return;
    }

    if (sb <= 176u) {
        // Subblocks 1..176: odd modulus `i = (sb - 1) >> 3`, `lane = (sb - 1) & 7`.
        const uint32_t idx = sb - 1u;
        const uint32_t i = idx >> 3;
        const uint32_t lane = idx & 7u;
        const uint32_t r = lane >> 1;
        const uint32_t c = lane & 1u;

        const uint32_t m = fp64e2sd_ldg_u32(FP64_E2SD_ODD_MODS + i);
        const uint32_t nb = fp64e2sd_ldg_u32(FP64_E2SD_ODD_BITS + i);
        const uint32_t off = fp64e2sd_ldg_u32(FP64_E2SD_ODD_OFFS + i);
        const uint32_t w_bits = 2u * nb + 8u;
        const uint32_t g_start = fp64e2sd_ldg_u32(FP64_E2SD_ODD_BASE + i)
                               + lane * fp64e2sd_ldg_u32(FP64_E2SD_ODD_STRIDE + i);

        // Extract 32 residues once into tiny byte arrays and compute inline (out_i, q_i).
        uint8_t w_m[32];
        uint8_t x_m[32];
        uint32_t sum_pairs = 0u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint32_t w0 = fp64e2sd_extract_bits(wc.w_crt_odd[r][2u * k], off, nb);
            uint32_t w1 = fp64e2sd_extract_bits(wc.w_crt_odd[r][2u * k + 1u], off, nb);
            uint32_t x0 = fp64e2sd_extract_bits(xc.x_crt_odd[c][2u * k], off, nb);
            uint32_t x1 = fp64e2sd_extract_bits(xc.x_crt_odd[c][2u * k + 1u], off, nb);
            w_m[2u * k] = (uint8_t)w0;
            w_m[2u * k + 1u] = (uint8_t)w1;
            x_m[2u * k] = (uint8_t)x0;
            x_m[2u * k + 1u] = (uint8_t)x1;
            sum_pairs += (w0 + x1) * (w1 + x0);
        }
        const uint32_t bw_i = fp64e2sd_extract_bits(wc.bw_odd[r], off, nb);
        const uint32_t bx_i = fp64e2sd_extract_bits(xc.bx_odd[c], off, nb);
        const uint32_t acc_in_i = fp64e2sd_extract_bits(row.acc_in_odd[lane], off, nb);
        const uint32_t lhs = 2u * m + acc_in_i + sum_pairs;
        const uint32_t num = lhs + 2u * m - bw_i - bx_i;
        const uint32_t q_num = num / m;
        const uint32_t out_i = num - q_num * m;
        const uint32_t q_i = q_num - 2u;

        Fp64E2sdSubblockPacker<WordT, WRITE_AB> pk;
        pk.init(q_slot, a_slot, b_slot, n_t, row_idx, g_start);
        Fp64E2sdEngine<WordT, WRITE_AB> eng{
            pk,
            FP64_E2SD_MAJ_OPS + fp64e2sd_ldg_u32(FP64_E2SD_ODD_MAJ_OFF + i),
            FP64_E2SD_LIN_EMIT + fp64e2sd_ldg_u32(FP64_E2SD_ODD_LIN_OFF + i),
            FP64_E2SD_ZERO_SKIP + fp64e2sd_ldg_u32(FP64_E2SD_ODD_ZSKIP_OFF + i),
            0u, 0u, 0u};

        uint64_t col_bits[24];
        uint8_t col_len[24];
        for (uint32_t b = 0u; b < w_bits; ++b) {
            col_bits[b] = 0ull;
            col_len[b] = 0u;
        }
        auto push_col = [&](uint32_t b, uint32_t bit) {
            uint32_t cl = col_len[b];
            col_bits[b] |= ((uint64_t)(bit & 1u) << cl);
            col_len[b] = (uint8_t)(cl + 1u);
        };

        // Add constant 2*m + acc_in[lane]
        const uint32_t two_m = 2u * m;
        for (uint32_t b = 0u; b < w_bits; ++b) {
            if ((two_m >> b) & 1u) push_col(b, 1u);
        }
        for (uint32_t b = 0u; b < nb; ++b) {
            push_col(b, (acc_in_i >> b) & 1u);
        }

        // 16 Winograd pairs: (w[2k] + x[2k+1]) * (w[2k+1] + x[2k])
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint32_t c1 = 0u, c2 = 0u;
            uint32_t s1 = eng.add_with_carry_u32((uint32_t)w_m[2u * k], (uint32_t)x_m[2u * k + 1u], nb, c1);
            s1 |= (c1 << nb);
            uint32_t s2 = eng.add_with_carry_u32((uint32_t)w_m[2u * k + 1u], (uint32_t)x_m[2u * k], nb, c2);
            s2 |= (c2 << nb);
            for (uint32_t ab = 0u; ab <= nb; ++ab) {
                uint32_t sa = (s1 >> ab) & 1u;
                for (uint32_t bb = 0u; bb <= nb; ++bb) {
                    push_col(ab + bb, eng.band(sa, (s2 >> bb) & 1u));
                }
            }
            if (((k + 1u) & 1u) == 0u) {
                eng.csa_reduce_fifo64(col_bits, col_len, w_bits);
            }
        }

        // Complement RHS: acc_out + bw + bx + q * m
        uint64_t c_rhs = 0ull;
        for (uint32_t j = 0u; j < nb; ++j) push_col(j, ((out_i >> j) & 1u) ^ 1u);
        c_rhs += (1ull << nb) - 1ull;
        for (uint32_t j = 0u; j < nb; ++j) push_col(j, ((bw_i >> j) & 1u) ^ 1u);
        c_rhs += (1ull << nb) - 1ull;
        for (uint32_t j = 0u; j < nb; ++j) push_col(j, ((bx_i >> j) & 1u) ^ 1u);
        c_rhs += (1ull << nb) - 1ull;
        for (uint32_t s = 0u; s < 16u; ++s) {
            if ((m >> s) & 1u) {
                for (uint32_t j = 0u; j < nb + 6u; ++j) {
                    push_col(s + j, ((q_i >> j) & 1u) ^ 1u);
                    c_rhs += (1ull << (s + j));
                }
            }
        }

        eng.csa_reduce_fifo64(col_bits, col_len, w_bits);
        uint32_t s0 = 0u, s1 = 0u;
        for (uint32_t b = 0u; b < w_bits; ++b) {
            if (col_len[b] > 0u) s0 |= ((uint32_t)(col_bits[b] & 1ull) << b);
            if (col_len[b] > 1u) s1 |= ((uint32_t)((col_bits[b] >> 1) & 1ull) << b);
        }
        uint32_t sum_carry = 0u;
        uint32_t sum = eng.add_with_carry_u32(s0, s1, w_bits, sum_carry);
        eng.zero(sum_carry);
        for (uint32_t b = 0u; b < w_bits; ++b) {
            uint32_t sb_bit = (sum >> b) & 1u;
            if ((c_rhs >> b) & 1ull) eng.zero(sb_bit ^ 1u);
            else eng.zero(sb_bit);
        }
        pk.finish();
        return;
    }

    // Subblocks 177..184: mod 2^16 Winograd dot check for `lane = sb - 177`.
    {
        const uint32_t lane = sb - 177u;
        const uint32_t r = lane >> 1;
        const uint32_t c = lane & 1u;
        const uint32_t g_start = FP64_E2SD_POW2_BASE + lane * FP64_E2SD_POW2_STRIDE;

        uint16_t w16[32];
        uint16_t x16[32];
        for (uint32_t g = 0u; g < 4u; ++g) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                w16[g * 8u + j] = fp64e2sd_extract_u16(wc.w_mod16[r][g], j);
                x16[g * 8u + j] = fp64e2sd_extract_u16(xc.x_mod16[c][g], j);
            }
        }
        const uint16_t bw_p2 = (uint16_t)((wc.bw_pow2 >> (r * 16u)) & 0xFFFFull);
        const uint16_t bx_p2 = xc.bx_pow2[c];
        const uint16_t acc_in_p2 = fp64e2sd_extract_u16(row.acc_in_pow2, lane);
        uint16_t sum16 = acc_in_p2;
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint16_t a = (uint16_t)(w16[2u * k] + x16[2u * k + 1u]);
            uint16_t b = (uint16_t)(w16[2u * k + 1u] + x16[2u * k]);
            sum16 = (uint16_t)(sum16 + (uint16_t)(a * b));
        }
        const uint16_t acc_out_p2 = (uint16_t)(sum16 - bw_p2 - bx_p2);

        Fp64E2sdSubblockPacker<WordT, WRITE_AB> pk;
        pk.init(q_slot, a_slot, b_slot, n_t, row_idx, g_start);
        Fp64E2sdEngine<WordT, WRITE_AB> eng{
            pk,
            FP64_E2SD_MAJ_OPS + FP64_E2SD_POW2_MAJ_OFF,
            FP64_E2SD_LIN_EMIT + FP64_E2SD_POW2_LIN_OFF,
            nullptr,
            0u, 0u, 0u};

        uint64_t col_lo[16];
        uint64_t col_hi[16];
        uint8_t col_len[16];
        for (uint32_t b = 0u; b < 16u; ++b) {
            col_lo[b] = 0ull;
            col_hi[b] = 0ull;
            col_len[b] = 0u;
        }
        auto push_col128 = [&](uint32_t b, uint32_t bit) {
            uint32_t cl = col_len[b];
            if (cl < 64u) col_lo[b] |= ((uint64_t)(bit & 1u) << cl);
            else col_hi[b] |= ((uint64_t)(bit & 1u) << (cl - 64u));
            col_len[b] = (uint8_t)(cl + 1u);
        };

        for (uint32_t b = 0u; b < 16u; ++b) {
            push_col128(b, (acc_in_p2 >> b) & 1u);
            push_col128(b, ((acc_out_p2 >> b) & 1u) ^ 1u);
            push_col128(b, ((bw_p2 >> b) & 1u) ^ 1u);
            push_col128(b, ((bx_p2 >> b) & 1u) ^ 1u);
        }
        push_col128(0u, 1u);
        push_col128(1u, 1u);

        for (uint32_t k = 0u; k < 16u; ++k) {
            uint32_t s1 = eng.add_trunc_u32((uint32_t)w16[2u * k], (uint32_t)x16[2u * k + 1u], 16u);
            uint32_t s2 = eng.add_trunc_u32((uint32_t)w16[2u * k + 1u], (uint32_t)x16[2u * k], 16u);
            for (uint32_t ab = 0u; ab < 16u; ++ab) {
                uint32_t sa = (s1 >> ab) & 1u;
                for (uint32_t bb = 0u; bb < 16u - ab; ++bb) {
                    push_col128(ab + bb, eng.band(sa, (s2 >> bb) & 1u));
                }
            }
            if (((k + 1u) & 3u) == 0u) {
                eng.csa_reduce_trunc_fifo128(col_lo, col_hi, col_len, 16u);
            }
        }
        eng.csa_reduce_trunc_fifo128(col_lo, col_hi, col_len, 16u);
        uint32_t s0 = 0u, s1 = 0u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            if (col_len[b] > 0u) s0 |= ((uint32_t)(col_lo[b] & 1ull) << b);
            if (col_len[b] > 1u) s1 |= ((uint32_t)((col_lo[b] >> 1) & 1ull) << b);
        }
        uint32_t sum = eng.add_trunc_u32(s0, s1, 16u);
        for (uint32_t b = 0u; b < 16u; ++b) eng.zero((sum >> b) & 1u);
        pk.finish();
    }
}

#ifdef __CUDACC__
template <typename WordT, bool WRITE_AB>
__global__ void fp64_e2sd_zero_boundary_cols_kernel(
    uint64_t n_t,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    uint32_t col = fp64e2sd_ldg_u32(FP64_E2SD_BOUNDARY_COLS + blockIdx.y);
    uint64_t idx = (uint64_t)col * n_t + row;
    WordT z; z.lo = 0ull; z.hi = 0ull;
    q_slot[idx] = z;
    if constexpr (WRITE_AB) {
        a_slot[idx] = z;
        b_slot[idx] = z;
    }
}

template <typename WordT, bool WRITE_AB>
__global__ void fp64_e2sd_pack_dense_kernel(
    const FlockFp64Ext2SlotDotRow* __restrict__ rows,
    const FlockFp64Ext2SlotDotWChunk* __restrict__ w_chunks,
    const FlockFp64Ext2SlotDotXChunk* __restrict__ x_chunks,
    uint64_t n_t,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    uint32_t sb = blockIdx.y;
    fp64_e2sd_pack_subblock_dense<WordT, WRITE_AB>(
        sb, rows, w_chunks, x_chunks, n_t, row, q_slot, a_slot, b_slot);
}

template <typename WordT>
inline cudaError_t launch_fp64_ext2_slot_dot_gpu_pack_dense(
    const FlockFp64Ext2SlotDotRow* d_rows,
    const FlockFp64Ext2SlotDotWChunk* d_w_chunks,
    const FlockFp64Ext2SlotDotXChunk* d_x_chunks,
    uint64_t n_t,
    WordT* d_q_slot,
    WordT* d_a_slot,
    WordT* d_b_slot,
    cudaStream_t stream)
{
    if (n_t == 0ull) return cudaSuccess;
    const uint32_t tpb = (n_t < 256ull) ? 64u : 128u;
    const uint32_t gx = (uint32_t)((n_t + tpb - 1ull) / tpb);
    dim3 zgrid(gx, FP64_E2SD_NUM_BOUNDARY_COLS, 1u);
    dim3 pgrid(gx, FP64_E2SD_NUM_SUBBLOCKS, 1u);
    if (d_a_slot && d_b_slot) {
        fp64_e2sd_zero_boundary_cols_kernel<WordT, true><<<zgrid, tpb, 0, stream>>>(
            n_t, d_q_slot, d_a_slot, d_b_slot);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        fp64_e2sd_pack_dense_kernel<WordT, true><<<pgrid, tpb, 0, stream>>>(
            d_rows, d_w_chunks, d_x_chunks, n_t, d_q_slot, d_a_slot, d_b_slot);
    } else {
        fp64_e2sd_zero_boundary_cols_kernel<WordT, false><<<zgrid, tpb, 0, stream>>>(
            n_t, d_q_slot, nullptr, nullptr);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        fp64_e2sd_pack_dense_kernel<WordT, false><<<pgrid, tpb, 0, stream>>>(
            d_rows, d_w_chunks, d_x_chunks, n_t, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}
#endif
