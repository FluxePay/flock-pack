// Native compiled 2D-grid CUDA witness packer with on-GPU advice generation for
// Fp64SlotDot (356,320 gates, k_log = 19, 2,784 F128 columns).
//
// Splits each row into 15 completely independent subblocks:
//   - sb = 0:      Header (174 IO words + 4x70b quotients + one + 4x canonical_fp64)
//   - sb = 1:      mod 2^19 channel
//   - sb = 2..7:   6 Mersenne channels d  = [5, 7, 9, 11, 13, 17]
//   - sb = 8..14:  7 Fermat channels  df = [5, 6, 7, 8, 9, 11, 12]
//
// 2D launch grid `(ceil(n_t / TPB), 15)`, zero shared memory, inline 192-bit
// advice computation with zero temporary advice buffers, pre-zeroing only the
// 15 shared boundary columns (atomicOr on partial first/last words), and
// coalesced 16-byte F128 stores on all interior columns. Host-compilable for
// C++ oracle validation.
#pragma once
#include <cstdint>
#include "union_ffi.h"

#ifndef __CUDACC__
#define FP64SD_DEV inline
#define FP64SD_NOINLINE inline
#define FP64SD_RODATA static const
#else
#define FP64SD_DEV __device__ __forceinline__
#define FP64SD_NOINLINE __device__ __noinline__
#define FP64SD_RODATA static const __device__
#endif

#include "fp64_slot_dot_sched.cuh"

#define FP64_SD_MODULUS_U64 0xFFFFFFFFFFFFFFC5ull
#define FP64_SD_OFFSET_U64 59ull

FP64SD_DEV uint32_t fp64sd_ldg_u32(const uint32_t* p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}

FP64SD_DEV uint32_t fp64sd_bit_len64(uint64_t x) {
    if (x == 0ull) return 0u;
#ifdef __CUDA_ARCH__
    return 64u - (uint32_t)__clzll((long long)x);
#else
    return 64u - (uint32_t)__builtin_clzll(x);
#endif
}

FP64SD_DEV void fp64sd_umul128(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#ifdef __CUDA_ARCH__
    lo = a * b;
    hi = __umul64hi(a, b);
#else
    __uint128_t p = (static_cast<__uint128_t>(a)) * (static_cast<__uint128_t>(b));
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#endif
}

FP64SD_DEV void fp64sd_div_rem_u128(
    uint64_t hi, uint64_t lo,
    uint64_t& q_hi, uint64_t& q_lo, uint64_t& rem)
{
    uint64_t h59_lo, h59_hi;
    fp64sd_umul128(hi, FP64_SD_OFFSET_U64, h59_lo, h59_hi);
    uint64_t s_lo = lo + h59_lo;
    uint64_t s_hi = h59_hi + (s_lo < lo ? 1ull : 0ull);
    uint64_t t = s_hi * FP64_SD_OFFSET_U64;
    uint64_t r2_lo = s_lo + t;
    uint64_t r2_hi = (r2_lo < s_lo) ? 1ull : 0ull;
    uint64_t qt_lo = hi + s_hi;
    uint64_t qt_hi = (qt_lo < hi) ? 1ull : 0ull;
    if (r2_hi != 0ull || r2_lo >= FP64_SD_MODULUS_U64) {
        qt_lo += 1ull;
        if (qt_lo == 0ull) qt_hi += 1ull;
        rem = r2_lo - FP64_SD_MODULUS_U64;
    } else {
        rem = r2_lo;
    }
    q_lo = qt_lo;
    q_hi = qt_hi;
}

// Exact inline 192-bit advice_with_bias matching Fp64SlotDotTable::advice_with_bias.
FP64SD_NOINLINE void fp64_sd_compute_advice(
    const FlockFp64SlotDotRow& row,
    const FlockFp64SlotDotChunk& ch,
    uint64_t q_lo[4],
    uint64_t q_hi[4],
    uint64_t acc_out[4])
{
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint64_t bot = row.acc_in[r];
        uint64_t mid = 0ull;
        uint64_t hi = 0ull;
        auto add_prod = [&](uint64_t u, uint64_t v) {
            uint64_t plo, phi;
            fp64sd_umul128(u, v, plo, phi);
            uint64_t nbot = bot + plo;
            uint64_t c0 = (nbot < bot) ? 1ull : 0ull;
            uint64_t m1 = mid + phi;
            uint64_t c1 = (m1 < mid) ? 1ull : 0ull;
            uint64_t nmid = m1 + c0;
            uint64_t c2 = (nmid < m1) ? 1ull : 0ull;
            bot = nbot;
            mid = nmid;
            hi += c1 + c2;
        };
        for (uint32_t m = 0u; m < 15u; ++m) {
            uint32_t k0 = 2u * m;
            uint32_t k1 = 2u * m + 1u;
            uint64_t ws0 = (r < 2u) ? ch.w1[k0][r] : ch.w2[k0][r - 2u];
            uint64_t ws1 = (r < 2u) ? ch.w1[k1][r] : ch.w2[k1][r - 2u];
            add_prod(row.w[k0], ws0);
            add_prod(row.w[k1], ws1);
            add_prod(ws0, ws1);
        }
        uint64_t bval = ch.bias[r];
        uint64_t bor0 = (bot < bval) ? 1ull : 0ull;
        bot -= bval;
        uint64_t bor1 = (mid < bor0) ? 1ull : 0ull;
        mid -= bor0;
        hi -= bor1;

        uint64_t q_top = hi;
        uint64_t add_mid = hi * FP64_SD_OFFSET_U64;
        uint64_t nmid = mid + add_mid;
        if (nmid < mid) {
            q_top += 1ull;
            nmid += FP64_SD_OFFSET_U64;
        }
        uint64_t qr_hi, qr_lo, rem;
        fp64sd_div_rem_u128(nmid, bot, qr_hi, qr_lo, rem);
        q_lo[r] = qr_lo;
        q_hi[r] = q_top + qr_hi;
        acc_out[r] = rem;
    }
}

FP64SD_DEV uint32_t fp64sd_extract_bits(FlockF128 v, uint32_t off, uint32_t nb) {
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

// Coalesced column-major subblock bit-packer: plain 16-byte F128 stores on
// exclusively-owned interior columns, atomicOr only on shared partial boundary columns.
template <typename WordT, bool WRITE_AB>
struct Fp64SdSubblockPacker {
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

    FP64SD_DEV void init(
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

    FP64SD_DEV void store_col(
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

    FP64SD_DEV void atomic_or_word(WordT* slot, uint64_t idx, uint64_t lo, uint64_t hi) const {
#ifdef __CUDA_ARCH__
        if (lo != 0ull) atomicOr(reinterpret_cast<unsigned long long*>(&slot[idx].lo), (unsigned long long)lo);
        if (hi != 0ull) atomicOr(reinterpret_cast<unsigned long long*>(&slot[idx].hi), (unsigned long long)hi);
#else
        slot[idx].lo |= lo;
        slot[idx].hi |= hi;
#endif
    }

    FP64SD_DEV void atomic_or_col(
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

    FP64SD_DEV void push1(uint32_t vz, uint32_t va, uint32_t vb) {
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

    FP64SD_DEV void push_input_bits64(uint64_t val, uint32_t nbits) {
        for (uint32_t i = 0u; i < nbits; ++i) {
            uint32_t bit = (uint32_t)((val >> i) & 1ull);
            push1(bit, bit, bit);
        }
    }

    FP64SD_DEV void finish() {
        if (bit_pos > 0u) {
            atomic_or_col(col, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
            bit_pos = 0u;
            z_lo = 0ull; z_hi = 0ull;
            a_lo = 0ull; a_hi = 0ull;
            b_lo = 0ull; b_hi = 0ull;
        }
    }
};

// Schedule-driven Boolean gate engine for Fp64SlotDot (xor_gt127 == 0, zero_skip == 0,
// and_skip == 0 outside canonical_fp64 bit 0). Every column has max depth <= 42 <= 64.
template <typename WordT, bool WRITE_AB>
struct Fp64SdEngine {
    Fp64SdSubblockPacker<WordT, WRITE_AB>& pk;
    const uint32_t* maj_ops;
    const uint32_t* lin_emit;
    uint32_t maj_idx;
    uint32_t lin_idx;

    FP64SD_DEV uint32_t band(uint32_t x, uint32_t y) {
        uint32_t va = x & 1u;
        uint32_t vb = y & 1u;
        uint32_t vz = va & vb;
        pk.push1(vz, va, vb);
        return vz;
    }

    FP64SD_DEV void maybe_lin(uint32_t s) {
        uint32_t idx = lin_idx++;
        if ((fp64sd_ldg_u32(lin_emit + (idx >> 5)) >> (idx & 31u)) & 1u) {
            uint32_t v = s & 1u;
            pk.push1(v, v, 1u);
        }
    }

    FP64SD_DEV void zero(uint32_t e) {
        pk.push1(0u, 1u, e & 1u);
    }

    FP64SD_NOINLINE uint32_t majority(uint32_t a, uint32_t b, uint32_t c) {
        a &= 1u; b &= 1u; c &= 1u;
        uint32_t idx = maj_idx++;
        uint32_t op = (fp64sd_ldg_u32(maj_ops + (idx >> 3)) >> ((idx & 7u) * 4u)) & 0xfu;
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

    FP64SD_DEV void canonical_fp64(uint64_t val) {
        uint32_t carry = (uint32_t)(val & 1ull);
        for (uint32_t i = 1u; i < 64u; ++i) {
            uint32_t bit = (uint32_t)((val >> i) & 1ull);
            uint32_t t = band(bit, carry);
            if ((FP64_SD_MODULUS_U64 >> i) & 1ull) carry = t;
            else carry = (bit ^ carry) ^ t;
        }
        zero(carry);
    }

    FP64SD_DEV uint32_t add_with_carry_u32(uint32_t a, uint32_t b, uint32_t n, uint32_t& carry_out) {
        uint32_t carry = 0u, out = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (a >> i) & 1u;
            uint32_t bi = (b >> i) & 1u;
            out |= ((ai ^ bi ^ carry) << i);
            carry = majority(ai, bi, carry);
        }
        carry_out = carry;
        return out;
    }

    FP64SD_DEV uint32_t add_trunc_u32(uint32_t a, uint32_t b, uint32_t n) {
        uint32_t carry = 0u, out = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (a >> i) & 1u;
            uint32_t bi = (b >> i) & 1u;
            out |= ((ai ^ bi ^ carry) << i);
            if (i + 1u < n) carry = majority(ai, bi, carry);
        }
        return out;
    }

    // LIFO CSA reduction (exact non-truncating, calls zero on overflow carry).
    FP64SD_NOINLINE void csa_reduce_lifo(uint64_t* bits, uint8_t* len, uint32_t width) {
        for (uint32_t i = 0u; i < width; ++i) {
            uint64_t cb = bits[i];
            uint32_t cl = len[i];
            while (cl > 2u) {
                cl -= 1u; uint32_t x = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                cl -= 1u; uint32_t y = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                cl -= 1u; uint32_t z = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                uint32_t s = x ^ y ^ z;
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

    // FIFO CSA reduction (exact non-truncating).
    FP64SD_NOINLINE void csa_reduce_fifo(uint64_t* bits, uint8_t* len, uint32_t width) {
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

    // Truncated FIFO CSA reduction (for mod 2^19).
    FP64SD_NOINLINE void csa_reduce_trunc_fifo(uint64_t* bits, uint8_t* len, uint32_t width) {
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
                if (i + 1u < width) {
                    uint32_t carry = majority(x, y, z);
                    uint32_t nl = len[i + 1u];
                    bits[i + 1u] |= ((uint64_t)carry << nl);
                    len[i + 1u] = (uint8_t)(nl + 1u);
                }
            }
            bits[i] = cb;
            len[i] = (uint8_t)cl;
        }
    }

    // Cyclic Mersenne FIFO CSA reduction.
    FP64SD_NOINLINE void csa_reduce_mersenne_fifo(uint64_t* bits, uint8_t* len, uint32_t d) {
        for (;;) {
            bool changed = false;
            for (uint32_t i = 0u; i < d; ++i) {
                uint64_t cb = bits[i];
                uint32_t cl = len[i];
                while (cl > 2u) {
                    uint32_t u = (uint32_t)(cb & 1ull);
                    uint32_t v = (uint32_t)((cb >> 1) & 1ull);
                    uint32_t w = (uint32_t)((cb >> 2) & 1ull);
                    cb >>= 3;
                    cl -= 3u;
                    uint32_t s = u ^ v ^ w;
                    maybe_lin(s);
                    cb |= ((uint64_t)s << cl);
                    cl += 1u;
                    uint32_t carry = majority(u, v, w);
                    uint32_t nxt = (i + 1u < d) ? (i + 1u) : 0u;
                    if (nxt == i) {
                        cb |= ((uint64_t)carry << cl);
                        cl += 1u;
                    } else {
                        uint32_t nl = len[nxt];
                        bits[nxt] |= ((uint64_t)carry << nl);
                        len[nxt] = (uint8_t)(nl + 1u);
                    }
                    changed = true;
                }
                bits[i] = cb;
                len[i] = (uint8_t)cl;
            }
            if (!changed) break;
        }
    }

    // Cyclic negated-carry Fermat FIFO CSA reduction.
    FP64SD_NOINLINE void csa_reduce_fermat_fifo(
        uint64_t* bits, uint8_t* len, uint64_t& fixed, uint32_t df)
    {
        const uint64_t m_val = (1ull << df) + 1ull;
        for (;;) {
            bool changed = false;
            for (uint32_t i = 0u; i < df; ++i) {
                uint64_t cb = bits[i];
                uint32_t cl = len[i];
                while (cl > 2u) {
                    uint32_t u = (uint32_t)(cb & 1ull);
                    uint32_t v = (uint32_t)((cb >> 1) & 1ull);
                    uint32_t w = (uint32_t)((cb >> 2) & 1ull);
                    cb >>= 3;
                    cl -= 3u;
                    uint32_t s = u ^ v ^ w;
                    maybe_lin(s);
                    cb |= ((uint64_t)s << cl);
                    cl += 1u;
                    uint32_t carry = majority(u, v, w);
                    if (i + 1u < df) {
                        uint32_t nl = len[i + 1u];
                        bits[i + 1u] |= ((uint64_t)carry << nl);
                        len[i + 1u] = (uint8_t)(nl + 1u);
                    } else {
                        uint32_t nc = carry ^ 1u;
                        uint32_t nl = len[0];
                        bits[0] |= ((uint64_t)nc << nl);
                        len[0] = (uint8_t)(nl + 1u);
                        fixed = (fixed + m_val - 1ull) % m_val;
                    }
                    changed = true;
                }
                bits[i] = cb;
                len[i] = (uint8_t)cl;
            }
            if (!changed) break;
        }
    }

    // Truncated n-bit schoolbook multiply (`n = 19`) with LIFO CSA reduction.
    FP64SD_NOINLINE uint32_t mul_trunc_19(uint32_t x, uint32_t y) {
        uint64_t bits[19];
        uint8_t len[19];
        for (uint32_t i = 0u; i < 19u; ++i) { bits[i] = 0ull; len[i] = 0u; }
        for (uint32_t i = 0u; i < 19u; ++i) {
            uint32_t xi = (x >> i) & 1u;
            for (uint32_t j = 0u; j < 19u - i; ++j) {
                uint32_t p = band(xi, (y >> j) & 1u);
                uint32_t cl = len[i + j];
                bits[i + j] |= ((uint64_t)p << cl);
                len[i + j] = (uint8_t)(cl + 1u);
            }
        }
        for (uint32_t i = 0u; i < 19u; ++i) {
            uint64_t cb = bits[i];
            uint32_t cl = len[i];
            while (cl > 2u) {
                cl -= 1u; uint32_t u = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                cl -= 1u; uint32_t v = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                cl -= 1u; uint32_t w = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                cb |= ((uint64_t)(u ^ v ^ w) << cl);
                cl += 1u;
                if (i + 1u < 19u) {
                    uint32_t carry = majority(u, v, w);
                    uint32_t nl = len[i + 1u];
                    bits[i + 1u] |= ((uint64_t)carry << nl);
                    len[i + 1u] = (uint8_t)(nl + 1u);
                }
            }
            bits[i] = cb;
            len[i] = (uint8_t)cl;
        }
        uint32_t aa = 0u, bb = 0u;
        for (uint32_t i = 0u; i < 19u; ++i) {
            if (len[i] > 0u) aa |= ((uint32_t)(bits[i] & 1ull) << i);
            if (len[i] > 1u) bb |= ((uint32_t)((bits[i] >> 1) & 1ull) << i);
        }
        return add_trunc_u32(aa, bb, 19u);
    }

    // Fold x (x_bits <= 70) modulo Mersenne 2^d - 1 (`d <= 17`).
    FP64SD_NOINLINE uint32_t fold_mod_mersenne(uint64_t x_lo, uint64_t x_hi, uint32_t x_bits, uint32_t d) {
        uint64_t bits[17];
        uint8_t len[17];
        for (uint32_t i = 0u; i < d; ++i) { bits[i] = 0ull; len[i] = 0u; }
        for (uint32_t i = 0u; i < x_bits; ++i) {
            uint32_t bval = (i < 64u) ? (uint32_t)((x_lo >> i) & 1ull) : (uint32_t)((x_hi >> (i - 64u)) & 1ull);
            uint32_t col = i % d;
            uint32_t cl = len[col];
            bits[col] |= ((uint64_t)bval << cl);
            len[col] = (uint8_t)(cl + 1u);
        }
        for (;;) {
            bool changed = false;
            for (uint32_t i = 0u; i < d; ++i) {
                uint64_t cb = bits[i];
                uint32_t cl = len[i];
                while (cl > 2u) {
                    cl -= 1u; uint32_t u = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                    cl -= 1u; uint32_t v = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                    cl -= 1u; uint32_t w = (uint32_t)((cb >> cl) & 1ull); cb &= ~(1ull << cl);
                    cb |= ((uint64_t)(u ^ v ^ w) << cl);
                    cl += 1u;
                    uint32_t carry = majority(u, v, w);
                    uint32_t nxt = (i + 1u < d) ? (i + 1u) : 0u;
                    uint32_t nl = len[nxt];
                    bits[nxt] |= ((uint64_t)carry << nl);
                    len[nxt] = (uint8_t)(nl + 1u);
                    changed = true;
                }
                bits[i] = cb;
                len[i] = (uint8_t)cl;
            }
            if (!changed) break;
        }
        uint32_t aa = 0u, bb = 0u;
        for (uint32_t i = 0u; i < d; ++i) {
            if (len[i] > 0u) aa |= ((uint32_t)(bits[i] & 1ull) << i);
            if (len[i] > 1u) bb |= ((uint32_t)((bits[i] >> 1) & 1ull) << i);
        }
        uint32_t carry = 0u;
        uint32_t s = add_with_carry_u32(aa, bb, d, carry);
        uint32_t out = 0u;
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t si = (s >> i) & 1u;
            uint32_t ob = si ^ carry;
            out |= (ob << i);
            if (i + 1u < d) carry = band(si, carry);
        }
        for (uint32_t i = 0u; i < d; ++i) maybe_lin((out >> i) & 1u);
        return out;
    }

    FP64SD_DEV uint32_t add_mod_mersenne(uint32_t x, uint32_t y, uint32_t d) {
        uint32_t carry = 0u;
        uint32_t s = add_with_carry_u32(x, y, d, carry);
        uint32_t out = 0u;
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t si = (s >> i) & 1u;
            out |= ((si ^ carry) << i);
            if (i + 1u < d) carry = band(si, carry);
        }
        return out;
    }

    // Fold x (x_bits <= 70) modulo Fermat 2^df + 1 (`df <= 12`). Returns `df + 1` bits.
    FP64SD_NOINLINE uint32_t fold_mod_fermat(uint64_t x_lo, uint64_t x_hi, uint32_t x_bits, uint32_t df) {
        const uint64_t m = (1ull << df) + 1ull;
        uint64_t cur_lo = x_lo;
        uint64_t cur_hi = x_hi;
        uint32_t cur_bits = x_bits;
        while (cur_bits > 2u * df) {
            uint64_t blocks = (cur_bits + df - 1u) / df;
            uint64_t max_val = blocks * ((1ull << df) - 1ull) + m;
            uint32_t w = fp64sd_bit_len64(max_val);
            if (w < df + 2u) w = df + 2u;
            uint64_t bits[16];
            uint8_t len[16];
            for (uint32_t i = 0u; i < w; ++i) { bits[i] = 0ull; len[i] = 0u; }
            uint64_t fixed = 0ull;
            for (uint32_t i = 0u; i < cur_bits; ++i) {
                uint32_t bval = (i < 64u) ? (uint32_t)((cur_lo >> i) & 1ull)
                                          : (uint32_t)((cur_hi >> (i - 64u)) & 1ull);
                uint32_t blk = i / df;
                uint32_t r = i % df;
                if ((blk & 1u) == 0u) {
                    uint32_t cl = len[r];
                    bits[r] |= ((uint64_t)bval << cl);
                    len[r] = (uint8_t)(cl + 1u);
                } else {
                    uint32_t cl = len[r];
                    bits[r] |= ((uint64_t)(bval ^ 1u) << cl);
                    len[r] = (uint8_t)(cl + 1u);
                    fixed = (fixed + m - ((1ull << r) % m)) % m;
                }
            }
            for (uint32_t i = 0u; i < w; ++i) {
                if ((fixed >> i) & 1ull) {
                    uint32_t cl = len[i];
                    bits[i] |= (1ull << cl);
                    len[i] = (uint8_t)(cl + 1u);
                }
            }
            csa_reduce_lifo(bits, len, w);
            uint32_t aa = 0u, bb = 0u;
            for (uint32_t i = 0u; i < w; ++i) {
                if (len[i] > 0u) aa |= ((uint32_t)(bits[i] & 1ull) << i);
                if (len[i] > 1u) bb |= ((uint32_t)((bits[i] >> 1) & 1ull) << i);
            }
            cur_lo = (uint64_t)add_trunc_u32(aa, bb, w);
            cur_hi = 0ull;
            cur_bits = w;
        }
        uint32_t not_borrow = 1u;
        uint32_t diff = 0u;
        for (uint32_t i = 0u; i < df; ++i) {
            uint32_t a_i = (i < cur_bits) ? (uint32_t)((cur_lo >> i) & 1ull) : 0u;
            uint32_t c_i = (df + i < cur_bits) ? (uint32_t)((cur_lo >> (df + i)) & 1ull) : 0u;
            uint32_t nb = c_i ^ 1u;
            diff |= ((a_i ^ nb ^ not_borrow) << i);
            not_borrow = majority(a_i, nb, not_borrow);
        }
        uint32_t c = not_borrow ^ 1u;
        uint32_t out = 0u;
        for (uint32_t i = 0u; i < df; ++i) {
            uint32_t di = (diff >> i) & 1u;
            out |= ((di ^ c) << i);
            c = band(di, c);
        }
        out |= (c << df);
        for (uint32_t i = 0u; i <= df; ++i) maybe_lin((out >> i) & 1u);
        return out;
    }
};

// ---- Subblock 0: Header + 4x canonical_fp64 --------------------------------
template <typename WordT, bool WRITE_AB>
FP64SD_NOINLINE void fp64_sd_run_header(
    const FlockFp64SlotDotRow& row,
    const FlockFp64SlotDotChunk& ch,
    uint64_t n_t, uint64_t row_idx,
    WordT* __restrict__ q_slot, WordT* __restrict__ a_slot, WordT* __restrict__ b_slot)
{
    uint64_t q_lo[4], q_hi[4], acc_out[4];
    fp64_sd_compute_advice(row, ch, q_lo, q_hi, acc_out);

    Fp64SdSubblockPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row_idx, 174u * 128u);

    const uint64_t BIT63 = 1ull << 63;
    const uint64_t MASK76_HI = 0xFFFull; // bits 64..75 (12 bits) live, bits 76..127 Linear([])

    // Words 0..14: w[0..29] (2x64 packed, all Input)
    for (uint32_t wi = 0u; wi < 15u; ++wi) {
        uint64_t lo = row.w[2u * wi], hi = row.w[2u * wi + 1u];
        pk.store_col(wi, lo, hi, lo, hi, lo, hi);
    }
    // Words 15..134: wgt_crt[r][k] (bit 127 Linear([]))
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t k = 0u; k < 30u; ++k) {
            FlockF128 v = ch.wgt_crt[r][k];
            uint64_t zhi = v.hi & ~BIT63;
            pk.store_col(15u + r * 30u + k, v.lo, zhi, v.lo, zhi, v.lo, zhi | BIT63);
        }
    }
    // Words 135..164: wgt_mod29[k] (bits 0..75 Input, bits 76..127 Linear([]))
    for (uint32_t k = 0u; k < 30u; ++k) {
        FlockF128 v = ch.wgt_mod29[k];
        uint64_t zhi = v.hi & MASK76_HI;
        pk.store_col(135u + k, v.lo, zhi, v.lo, zhi, v.lo, zhi | ~MASK76_HI);
    }
    // Words 165..166: acc_in
    pk.store_col(165u, row.acc_in[0], row.acc_in[1], row.acc_in[0], row.acc_in[1], row.acc_in[0], row.acc_in[1]);
    pk.store_col(166u, row.acc_in[2], row.acc_in[3], row.acc_in[2], row.acc_in[3], row.acc_in[2], row.acc_in[3]);
    // Words 167..170: bias_crt[0..3] (bit 127 Linear([]))
    for (uint32_t r = 0u; r < 4u; ++r) {
        FlockF128 v = ch.bias_crt[r];
        uint64_t zhi = v.hi & ~BIT63;
        pk.store_col(167u + r, v.lo, zhi, v.lo, zhi, v.lo, zhi | BIT63);
    }
    // Word 171: bias_mod29 (bits 0..75 Input, bits 76..127 Linear([]))
    {
        FlockF128 v = ch.bias_mod29;
        uint64_t zhi = v.hi & MASK76_HI;
        pk.store_col(171u, v.lo, zhi, v.lo, zhi, v.lo, zhi | ~MASK76_HI);
    }
    // Words 172..173: acc_out
    pk.store_col(172u, acc_out[0], acc_out[1], acc_out[0], acc_out[1], acc_out[0], acc_out[1]);
    pk.store_col(173u, acc_out[2], acc_out[3], acc_out[2], acc_out[3], acc_out[2], acc_out[3]);

    // Bits 22,272..22,551: 4 x 70-bit quotients (Input)
    for (uint32_t r = 0u; r < 4u; ++r) {
        pk.push_input_bits64(q_lo[r], 64u);
        pk.push_input_bits64(q_hi[r], 6u);
    }
    // Bit 22,552: const one (Input = 1)
    pk.push1(1u, 1u, 1u);

    // Bits 22,553..22,808: 4 x canonical_fp64(acc_out[r])
    Fp64SdEngine<WordT, WRITE_AB> eng{pk, nullptr, nullptr, 0u, 0u};
    for (uint32_t r = 0u; r < 4u; ++r) eng.canonical_fp64(acc_out[r]);
    pk.finish();
}

// ---- Subblock 1: mod 2^19 channel ------------------------------------------
template <typename WordT, bool WRITE_AB>
FP64SD_NOINLINE void fp64_sd_run_pow2(
    const FlockFp64SlotDotRow& row,
    const FlockFp64SlotDotChunk& ch,
    uint64_t n_t, uint64_t row_idx,
    WordT* __restrict__ q_slot, WordT* __restrict__ a_slot, WordT* __restrict__ b_slot)
{
    uint64_t q_lo[4], q_hi[4], acc_out[4];
    fp64_sd_compute_advice(row, ch, q_lo, q_hi, acc_out);

    Fp64SdSubblockPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row_idx, fp64sd_ldg_u32(FP64_SD_SB_START + 1u));
    Fp64SdEngine<WordT, WRITE_AB> eng{
        pk,
        FP64_SD_MAJ_OPS + fp64sd_ldg_u32(FP64_SD_CH_MAJ_OFF + 0u),
        FP64_SD_LIN_EMIT + fp64sd_ldg_u32(FP64_SD_CH_LIN_OFF + 0u),
        0u, 0u};

    constexpr uint32_t D0 = 19u;
    constexpr uint32_t MASK0 = (1u << D0) - 1u;
    constexpr uint32_t P_MOD0 = (uint32_t)(FP64_SD_MODULUS_U64 & MASK0);

    uint64_t col_bits[4][D0];
    uint8_t col_len[4][D0];
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint32_t ai = (uint32_t)(row.acc_in[r] & MASK0);
        for (uint32_t b = 0u; b < D0; ++b) {
            col_bits[r][b] = (uint64_t)((ai >> b) & 1u);
            col_len[r][b] = 1u;
        }
    }
    auto push_col = [&](uint32_t r, uint32_t b, uint32_t bit) {
        uint32_t cl = col_len[r][b];
        col_bits[r][b] |= ((uint64_t)(bit & 1u) << cl);
        col_len[r][b] = (uint8_t)(cl + 1u);
    };

    for (uint32_t m = 0u; m < 15u; ++m) {
        uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
        uint32_t wk0 = (uint32_t)(row.w[k0] & MASK0);
        uint32_t wk1 = (uint32_t)(row.w[k1] & MASK0);
        uint32_t w_prod = eng.mul_trunc_19(wk0, wk1);
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t wgt_k1 = fp64sd_extract_bits(ch.wgt_mod29[k1], r * D0, D0);
            uint32_t wgt_k0 = fp64sd_extract_bits(ch.wgt_mod29[k0], r * D0, D0);
            uint32_t s0 = eng.add_trunc_u32(wk0, wgt_k1, D0);
            uint32_t s1 = eng.add_trunc_u32(wk1, wgt_k0, D0);
            for (uint32_t i = 0u; i < D0; ++i) {
                uint32_t si = (s0 >> i) & 1u;
                for (uint32_t j = 0u; j < D0 - i; ++j) {
                    push_col(r, i + j, eng.band(si, (s1 >> j) & 1u));
                }
            }
            for (uint32_t b = 0u; b < D0; ++b) push_col(r, b, ((w_prod >> b) & 1u) ^ 1u);
            push_col(r, 0u, 1u);
            eng.csa_reduce_trunc_fifo(col_bits[r], col_len[r], D0);
        }
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        uint32_t fixed = 0u;
        uint32_t bias_r = fp64sd_extract_bits(ch.bias_mod29, r * D0, D0);
        uint32_t ao_r = (uint32_t)(acc_out[r] & MASK0);
        uint32_t qr = (uint32_t)(q_lo[r] & MASK0);
        for (uint32_t b = 0u; b < D0; ++b) {
            push_col(r, b, ((ao_r >> b) & 1u) ^ 1u);
            fixed = (fixed + (1u << D0) - (1u << b)) & MASK0;
            push_col(r, b, ((bias_r >> b) & 1u) ^ 1u);
            fixed = (fixed + (1u << D0) - (1u << b)) & MASK0;
        }
        for (uint32_t s = 0u; s < D0; ++s) {
            if ((P_MOD0 >> s) & 1u) {
                for (uint32_t k = 0u; k < D0 - s; ++k) {
                    push_col(r, s + k, ((qr >> k) & 1u) ^ 1u);
                    fixed = (fixed + (1u << D0) - (1u << (s + k))) & MASK0;
                }
            }
        }
        for (uint32_t b = 0u; b < D0; ++b) {
            if ((fixed >> b) & 1u) push_col(r, b, 1u);
        }
        eng.csa_reduce_trunc_fifo(col_bits[r], col_len[r], D0);
        uint32_t aa = 0u, bb = 0u;
        for (uint32_t i = 0u; i < D0; ++i) {
            if (col_len[r][i] > 0u) aa |= ((uint32_t)(col_bits[r][i] & 1ull) << i);
            if (col_len[r][i] > 1u) bb |= ((uint32_t)((col_bits[r][i] >> 1) & 1ull) << i);
        }
        uint32_t s = eng.add_trunc_u32(aa, bb, D0);
        for (uint32_t i = 0u; i < D0; ++i) eng.zero((s >> i) & 1u);
    }
    pk.finish();
}

// ---- Subblocks 2..7: Mersenne channels d = [5, 7, 9, 11, 13, 17] -----------
template <typename WordT, bool WRITE_AB>
FP64SD_NOINLINE void fp64_sd_run_mersenne(
    uint32_t mi,
    const FlockFp64SlotDotRow& row,
    const FlockFp64SlotDotChunk& ch,
    uint64_t n_t, uint64_t row_idx,
    WordT* __restrict__ q_slot, WordT* __restrict__ a_slot, WordT* __restrict__ b_slot)
{
    uint64_t q_lo[4], q_hi[4], acc_out[4];
    fp64_sd_compute_advice(row, ch, q_lo, q_hi, acc_out);

    const uint32_t d = fp64sd_ldg_u32(FP64_SD_MERS_D + mi);
    const uint32_t bit_off = fp64sd_ldg_u32(FP64_SD_MERS_OFF + mi);
    const uint64_t m_val = (1ull << d) - 1ull;
    const uint64_t p_m = FP64_SD_MODULUS_U64 % m_val;

    Fp64SdSubblockPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row_idx, fp64sd_ldg_u32(FP64_SD_SB_START + 2u + mi));
    Fp64SdEngine<WordT, WRITE_AB> eng{
        pk,
        FP64_SD_MAJ_OPS + fp64sd_ldg_u32(FP64_SD_CH_MAJ_OFF + 1u + mi),
        FP64_SD_LIN_EMIT + fp64sd_ldg_u32(FP64_SD_CH_LIN_OFF + 1u + mi),
        0u, 0u};

    uint32_t wm[30];
    for (uint32_t k = 0u; k < 30u; ++k) wm[k] = eng.fold_mod_mersenne(row.w[k], 0ull, 64u, d);

    uint32_t acc_in_m[4], bias_m[4], acc_out_m[4], q_m[4];
    for (uint32_t r = 0u; r < 4u; ++r) acc_in_m[r] = eng.fold_mod_mersenne(row.acc_in[r], 0ull, 64u, d);
    for (uint32_t r = 0u; r < 4u; ++r) bias_m[r] = fp64sd_extract_bits(ch.bias_crt[r], bit_off, d);
    for (uint32_t r = 0u; r < 4u; ++r) acc_out_m[r] = eng.fold_mod_mersenne(acc_out[r], 0ull, 64u, d);
    for (uint32_t r = 0u; r < 4u; ++r) q_m[r] = eng.fold_mod_mersenne(q_lo[r], q_hi[r], 70u, d);

    uint64_t col_bits[4][17] = {};
    uint8_t col_len[4][17] = {};
    uint64_t fixed[4] = {0ull, 0ull, 0ull, 0ull};
    auto push_col = [&](uint32_t r, uint32_t b, uint32_t bit) {
        uint32_t cl = col_len[r][b];
        col_bits[r][b] |= ((uint64_t)(bit & 1u) << cl);
        col_len[r][b] = (uint8_t)(cl + 1u);
    };

    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t b = 0u; b < d; ++b) {
            col_bits[r][b] = 0ull;
            col_len[r][b] = 0u;
            push_col(r, b, (acc_in_m[r] >> b) & 1u);
            push_col(r, b, ((bias_m[r] >> b) & 1u) ^ 1u);
            fixed[r] = (fixed[r] + m_val - (1ull << b)) % m_val;
            push_col(r, b, ((acc_out_m[r] >> b) & 1u) ^ 1u);
            fixed[r] = (fixed[r] + m_val - (1ull << b)) % m_val;
        }
    }

    for (uint32_t m = 0u; m < 15u; ++m) {
        uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
        uint64_t mbits[17];
        uint8_t mlen[17];
        for (uint32_t i = 0u; i < d; ++i) { mbits[i] = 0ull; mlen[i] = 0u; }
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t wi = (wm[k0] >> i) & 1u;
            for (uint32_t j = 0u; j < d; ++j) {
                uint32_t p = eng.band(wi, (wm[k1] >> j) & 1u);
                uint32_t pos = (i + j < d) ? (i + j) : (i + j - d);
                uint32_t cl = mlen[pos];
                mbits[pos] |= ((uint64_t)p << cl);
                mlen[pos] = (uint8_t)(cl + 1u);
            }
        }
        eng.csa_reduce_mersenne_fifo(mbits, mlen, d);
        uint32_t wp0 = 0u, wp1 = 0u, wp0_has = 0u, wp1_has = 0u;
        for (uint32_t i = 0u; i < d; ++i) {
            if (mlen[i] > 0u) { wp0_has |= (1u << i); wp0 |= ((uint32_t)(mbits[i] & 1ull) << i); }
            if (mlen[i] > 1u) { wp1_has |= (1u << i); wp1 |= ((uint32_t)((mbits[i] >> 1) & 1ull) << i); }
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t wgt_k1 = fp64sd_extract_bits(ch.wgt_crt[r][k1], bit_off, d);
            uint32_t wgt_k0 = fp64sd_extract_bits(ch.wgt_crt[r][k0], bit_off, d);
            uint32_t s0 = eng.add_mod_mersenne(wm[k0], wgt_k1, d);
            uint32_t s1 = eng.add_mod_mersenne(wm[k1], wgt_k0, d);
            for (uint32_t i = 0u; i < d; ++i) {
                uint32_t si = (s0 >> i) & 1u;
                for (uint32_t j = 0u; j < d; ++j) {
                    uint32_t pos = (i + j < d) ? (i + j) : (i + j - d);
                    push_col(r, pos, eng.band(si, (s1 >> j) & 1u));
                }
            }
            for (uint32_t b = 0u; b < d; ++b) {
                if ((wp0_has >> b) & 1u) {
                    push_col(r, b, ((wp0 >> b) & 1u) ^ 1u);
                    fixed[r] = (fixed[r] + m_val - (1ull << b)) % m_val;
                }
                if ((wp1_has >> b) & 1u) {
                    push_col(r, b, ((wp1 >> b) & 1u) ^ 1u);
                    fixed[r] = (fixed[r] + m_val - (1ull << b)) % m_val;
                }
            }
            eng.csa_reduce_mersenne_fifo(col_bits[r], col_len[r], d);
        }
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t s = 0u; s < d; ++s) {
            if ((p_m >> s) & 1ull) {
                for (uint32_t k = 0u; k < d; ++k) {
                    uint32_t pos = (s + k < d) ? (s + k) : (s + k - d);
                    push_col(r, pos, ((q_m[r] >> k) & 1u) ^ 1u);
                    fixed[r] = (fixed[r] + m_val - (1ull << pos)) % m_val;
                }
            }
        }
        for (uint32_t b = 0u; b < d; ++b) {
            if ((fixed[r] >> b) & 1ull) push_col(r, b, 1u);
        }
        eng.csa_reduce_mersenne_fifo(col_bits[r], col_len[r], d);
        uint32_t aa = 0u, bb = 0u;
        for (uint32_t i = 0u; i < d; ++i) {
            if (col_len[r][i] > 0u) aa |= ((uint32_t)(col_bits[r][i] & 1ull) << i);
            if (col_len[r][i] > 1u) bb |= ((uint32_t)((col_bits[r][i] >> 1) & 1ull) << i);
        }
        uint32_t carry = 0u;
        uint32_t s = eng.add_with_carry_u32(aa, bb, d, carry);
        uint32_t v = 0u;
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t si = (s >> i) & 1u;
            v |= ((si ^ carry) << i);
            if (i + 1u < d) carry = eng.band(si, carry);
        }
        uint32_t v0 = v & 1u;
        for (uint32_t i = 1u; i < d; ++i) eng.zero(((v >> i) & 1u) ^ v0);
    }
    pk.finish();
}

// ---- Subblocks 8..14: Fermat channels df = [5, 6, 7, 8, 9, 11, 12] ---------
template <typename WordT, bool WRITE_AB>
FP64SD_NOINLINE void fp64_sd_run_fermat(
    uint32_t fi,
    const FlockFp64SlotDotRow& row,
    const FlockFp64SlotDotChunk& ch,
    uint64_t n_t, uint64_t row_idx,
    WordT* __restrict__ q_slot, WordT* __restrict__ a_slot, WordT* __restrict__ b_slot)
{
    uint64_t q_lo[4], q_hi[4], acc_out[4];
    fp64_sd_compute_advice(row, ch, q_lo, q_hi, acc_out);

    const uint32_t df = fp64sd_ldg_u32(FP64_SD_FERM_D + fi);
    const uint32_t bit_off = fp64sd_ldg_u32(FP64_SD_FERM_OFF + fi);
    const uint64_t m_val = (1ull << df) + 1ull;
    const uint64_t p_m = FP64_SD_MODULUS_U64 % m_val;

    Fp64SdSubblockPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row_idx, fp64sd_ldg_u32(FP64_SD_SB_START + 8u + fi));
    Fp64SdEngine<WordT, WRITE_AB> eng{
        pk,
        FP64_SD_MAJ_OPS + fp64sd_ldg_u32(FP64_SD_CH_MAJ_OFF + 7u + fi),
        FP64_SD_LIN_EMIT + fp64sd_ldg_u32(FP64_SD_CH_LIN_OFF + 7u + fi),
        0u, 0u};

    uint32_t wf[30];
    for (uint32_t k = 0u; k < 30u; ++k) wf[k] = eng.fold_mod_fermat(row.w[k], 0ull, 64u, df);

    uint32_t acc_in_f[4], bias_f[4], acc_out_f[4], q_f[4];
    for (uint32_t r = 0u; r < 4u; ++r) acc_in_f[r] = eng.fold_mod_fermat(row.acc_in[r], 0ull, 64u, df);
    for (uint32_t r = 0u; r < 4u; ++r) bias_f[r] = fp64sd_extract_bits(ch.bias_crt[r], bit_off, df + 1u);
    for (uint32_t r = 0u; r < 4u; ++r) acc_out_f[r] = eng.fold_mod_fermat(acc_out[r], 0ull, 64u, df);
    for (uint32_t r = 0u; r < 4u; ++r) q_f[r] = eng.fold_mod_fermat(q_lo[r], q_hi[r], 70u, df);

    uint64_t col_bits[4][15] = {};
    uint8_t col_len[4][15] = {};
    uint64_t fixed[4] = {0ull, 0ull, 0ull, 0ull};
    auto push_bit = [&](uint64_t* cb, uint8_t* cl, uint32_t pos, uint32_t bit) {
        uint32_t l = cl[pos];
        cb[pos] |= ((uint64_t)(bit & 1u) << l);
        cl[pos] = (uint8_t)(l + 1u);
    };
    auto push_pos_f = [&](uint64_t* cb, uint8_t* cl, uint64_t& fx, uint32_t x, uint32_t nb) {
        for (uint32_t bit = 0u; bit < nb; ++bit) {
            uint32_t bval = (x >> bit) & 1u;
            if (bit < df) push_bit(cb, cl, bit, bval);
            else { push_bit(cb, cl, 0u, bval ^ 1u); fx = (fx + m_val - 1ull) % m_val; }
        }
    };
    auto push_neg_f_masked = [&](uint64_t* cb, uint8_t* cl, uint64_t& fx, uint32_t x, uint32_t mask, uint32_t nb) {
        for (uint32_t bit = 0u; bit < nb; ++bit) {
            if (((mask >> bit) & 1u) == 0u) continue;
            uint32_t bval = (x >> bit) & 1u;
            if (bit < df) {
                push_bit(cb, cl, bit, bval ^ 1u);
                fx = (fx + m_val - ((1ull << bit) % m_val)) % m_val;
            } else {
                push_bit(cb, cl, 0u, bval);
            }
        }
    };
    auto push_mul_f = [&](uint64_t* cb, uint8_t* cl, uint64_t& fx, uint32_t x, uint32_t y) {
        for (uint32_t i = 0u; i <= df; ++i) {
            uint32_t xi = (x >> i) & 1u;
            for (uint32_t j = 0u; j <= df; ++j) {
                uint32_t p = eng.band(xi, (y >> j) & 1u);
                uint32_t idx = i + j;
                uint32_t blk = idx / df;
                uint32_t pos = idx % df;
                if ((blk & 1u) == 0u) {
                    push_bit(cb, cl, pos, p);
                } else {
                    push_bit(cb, cl, pos, p ^ 1u);
                    fx = (fx + m_val - ((1ull << pos) % m_val)) % m_val;
                }
            }
        }
    };

    const uint32_t full_mask_df1 = (1u << (df + 1u)) - 1u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t b = 0u; b < df + 3u; ++b) { col_bits[r][b] = 0ull; col_len[r][b] = 0u; }
        push_pos_f(col_bits[r], col_len[r], fixed[r], acc_in_f[r], df + 1u);
        push_neg_f_masked(col_bits[r], col_len[r], fixed[r], bias_f[r], full_mask_df1, df + 1u);
        push_neg_f_masked(col_bits[r], col_len[r], fixed[r], acc_out_f[r], full_mask_df1, df + 1u);
    }

    for (uint32_t m = 0u; m < 15u; ++m) {
        uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
        uint64_t mbits[12];
        uint8_t mlen[12];
        for (uint32_t i = 0u; i < df; ++i) { mbits[i] = 0ull; mlen[i] = 0u; }
        uint64_t wp_fix = 0ull;
        push_mul_f(mbits, mlen, wp_fix, wf[k0], wf[k1]);
        eng.csa_reduce_fermat_fifo(mbits, mlen, wp_fix, df);
        uint32_t wp0 = 0u, wp1 = 0u, wp0_has = 0u, wp1_has = 0u;
        for (uint32_t i = 0u; i < df; ++i) {
            if (mlen[i] > 0u) { wp0_has |= (1u << i); wp0 |= ((uint32_t)(mbits[i] & 1ull) << i); }
            if (mlen[i] > 1u) { wp1_has |= (1u << i); wp1 |= ((uint32_t)((mbits[i] >> 1) & 1ull) << i); }
        }
        uint64_t neg_wp_fix = (m_val - (wp_fix % m_val)) % m_val;
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t wgt_k1 = fp64sd_extract_bits(ch.wgt_crt[r][k1], bit_off, df + 1u);
            uint32_t wgt_k0 = fp64sd_extract_bits(ch.wgt_crt[r][k0], bit_off, df + 1u);
            uint32_t c0 = 0u, c1 = 0u;
            uint32_t s0_raw = eng.add_with_carry_u32(wf[k0], wgt_k1, df + 1u, c0);
            uint32_t s0 = (s0_raw & ((1u << df) - 1u)) ^ (c0 ? ((1u << df) - 1u) : 0u);
            s0 |= (((s0_raw >> df) & 1u) << df);
            uint32_t s1_raw = eng.add_with_carry_u32(wf[k1], wgt_k0, df + 1u, c1);
            uint32_t s1 = (s1_raw & ((1u << df) - 1u)) ^ (c1 ? ((1u << df) - 1u) : 0u);
            s1 |= (((s1_raw >> df) & 1u) << df);

            push_mul_f(col_bits[r], col_len[r], fixed[r], s0, s1);
            push_neg_f_masked(col_bits[r], col_len[r], fixed[r], wp0, wp0_has, df);
            push_neg_f_masked(col_bits[r], col_len[r], fixed[r], wp1, wp1_has, df);
            fixed[r] = (fixed[r] + neg_wp_fix) % m_val;
            eng.csa_reduce_fermat_fifo(col_bits[r], col_len[r], fixed[r], df);
        }
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t s = 0u; s <= df; ++s) {
            if ((p_m >> s) & 1ull) {
                for (uint32_t k = 0u; k <= df; ++k) {
                    uint32_t idx = s + k;
                    uint32_t blk = idx / df;
                    uint32_t pos = idx % df;
                    uint32_t qbit = (q_f[r] >> k) & 1u;
                    if (blk & 1u) {
                        push_bit(col_bits[r], col_len[r], pos, qbit);
                    } else {
                        push_bit(col_bits[r], col_len[r], pos, qbit ^ 1u);
                        fixed[r] = (fixed[r] + m_val - ((1ull << pos) % m_val)) % m_val;
                    }
                }
            }
        }
        eng.csa_reduce_fermat_fifo(col_bits[r], col_len[r], fixed[r], df);
        for (uint32_t b = 0u; b <= df; ++b) {
            if ((fixed[r] >> b) & 1ull) push_bit(col_bits[r], col_len[r], b, 1u);
        }
        const uint32_t wide_w = df + 3u;
        eng.csa_reduce_fifo(col_bits[r], col_len[r], wide_w);
        uint32_t aa = 0u, bb = 0u;
        for (uint32_t i = 0u; i < wide_w; ++i) {
            if (col_len[r][i] > 0u) aa |= ((uint32_t)(col_bits[r][i] & 1ull) << i);
            if (col_len[r][i] > 1u) bb |= ((uint32_t)((col_bits[r][i] >> 1) & 1ull) << i);
        }
        uint32_t s = eng.add_trunc_u32(aa, bb, wide_w);
        uint32_t rem = eng.fold_mod_fermat((uint64_t)s, 0ull, wide_w, df);
        for (uint32_t i = 0u; i <= df; ++i) eng.zero((rem >> i) & 1u);
    }
    pk.finish();
}

template <typename WordT, bool WRITE_AB>
FP64SD_DEV void fp64_sd_pack_subblock_dense(
    uint32_t sb,
    const FlockFp64SlotDotRow* __restrict__ rows,
    const FlockFp64SlotDotChunk* __restrict__ chunks,
    uint64_t n_t,
    uint64_t row_idx,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    const FlockFp64SlotDotRow& row = rows[row_idx];
    const FlockFp64SlotDotChunk& ch = chunks[row.chunk];
    if (sb == 0u) {
        fp64_sd_run_header<WordT, WRITE_AB>(row, ch, n_t, row_idx, q_slot, a_slot, b_slot);
    } else if (sb == 1u) {
        fp64_sd_run_pow2<WordT, WRITE_AB>(row, ch, n_t, row_idx, q_slot, a_slot, b_slot);
    } else if (sb <= 7u) {
        fp64_sd_run_mersenne<WordT, WRITE_AB>(sb - 2u, row, ch, n_t, row_idx, q_slot, a_slot, b_slot);
    } else {
        fp64_sd_run_fermat<WordT, WRITE_AB>(sb - 8u, row, ch, n_t, row_idx, q_slot, a_slot, b_slot);
    }
}

#ifdef __CUDACC__
template <typename WordT, bool WRITE_AB>
__global__ void fp64_sd_zero_boundary_cols_kernel(
    uint64_t n_t,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    uint32_t col = fp64sd_ldg_u32(FP64_SD_BOUNDARY_COLS + blockIdx.y);
    uint64_t idx = (uint64_t)col * n_t + row;
    WordT z; z.lo = 0ull; z.hi = 0ull;
    q_slot[idx] = z;
    if constexpr (WRITE_AB) {
        a_slot[idx] = z;
        b_slot[idx] = z;
    }
}

template <typename WordT, bool WRITE_AB>
__global__ void fp64_sd_pack_dense_kernel(
    const FlockFp64SlotDotRow* __restrict__ rows,
    const FlockFp64SlotDotChunk* __restrict__ chunks,
    uint64_t n_t,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    fp64_sd_pack_subblock_dense<WordT, WRITE_AB>(
        blockIdx.y, rows, chunks, n_t, row, q_slot, a_slot, b_slot);
}

template <typename WordT>
inline cudaError_t launch_fp64_slot_dot_gpu_pack_dense(
    const FlockFp64SlotDotRow* d_rows,
    const FlockFp64SlotDotChunk* d_chunks,
    uint64_t n_t,
    WordT* d_q_slot,
    WordT* d_a_slot,
    WordT* d_b_slot,
    cudaStream_t stream)
{
    if (n_t == 0ull) return cudaSuccess;
    const uint32_t tpb = (n_t < 4096ull) ? 64u : 128u;
    const uint32_t gx = (uint32_t)((n_t + tpb - 1ull) / tpb);
    dim3 zgrid(gx, FP64_SD_NUM_BOUNDARY_COLS, 1u);
    dim3 pgrid(gx, FP64_SD_NUM_SUBBLOCKS, 1u);
    if (d_a_slot && d_b_slot) {
        fp64_sd_zero_boundary_cols_kernel<WordT, true><<<zgrid, tpb, 0, stream>>>(
            n_t, d_q_slot, d_a_slot, d_b_slot);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        fp64_sd_pack_dense_kernel<WordT, true><<<pgrid, tpb, 0, stream>>>(
            d_rows, d_chunks, n_t, d_q_slot, d_a_slot, d_b_slot);
    } else {
        fp64_sd_zero_boundary_cols_kernel<WordT, false><<<zgrid, tpb, 0, stream>>>(
            n_t, d_q_slot, nullptr, nullptr);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        fp64_sd_pack_dense_kernel<WordT, false><<<pgrid, tpb, 0, stream>>>(
            d_rows, d_chunks, n_t, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}
#endif
