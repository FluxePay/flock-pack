// Native compiled CUDA witness packers with on-GPU advice generation for
// Fp64PseudoMersenneMul, Fp64Mul2, and Fp64Ext2Mul (mod p = 2^64 - 59, V^2 = 2).
//
// 100% bit-exact match on (z, a, b) to the pure-CSA Karatsuba boolean R1CS tables
// in crates/flock-lnps-agg/src/tables.rs:
//   - Fp64PseudoMersenneMul: k_log = 13, useful_bits =  6,469, used_cols =  51
//   - Fp64Mul2:              k_log = 14, useful_bits = 12,937, used_cols = 102
//   - Fp64Ext2Mul:           k_log = 15, useful_bits = 19,332, used_cols = 152
//
// 1 thread per row, zero shared memory, zero SSA register file, coalesced 16-byte
// F128 writes across consecutive rows (`col * n_t + row`), and L1-cached uniform
// read-only schedule bitmaps. Host-compilable for C++ oracle validation.
#pragma once
#include <cstdint>
#include "union_ffi.h"

#ifndef __CUDACC__
#define FP64MUL_DEV inline
#define FP64MUL_NOINLINE inline
#define FP64MUL_RODATA static const
#define FP64MUL_UNROLL
#else
#define FP64MUL_DEV __device__ __forceinline__
#define FP64MUL_NOINLINE __device__ __noinline__
#define FP64MUL_RODATA static const __device__
#define FP64MUL_UNROLL _Pragma("unroll")
#endif

#include "fp64_mul_sched.cuh"

#define FP64_MUL_MODULUS_U64 0xFFFFFFFFFFFFFFC5ull
#define FP64_MUL_OFFSET_U64 59ull

#define FP64_MUL_K_LOG 13u
#define FP64_MUL_USEFUL_BITS 6469u
#define FP64_MUL_USEFUL_F128 51u
#define FP64_MUL_F128_PER_BLOCK 64u

#define FP64_MUL2_K_LOG 14u
#define FP64_MUL2_USEFUL_BITS 12937u
#define FP64_MUL2_USEFUL_F128 102u
#define FP64_MUL2_F128_PER_BLOCK 128u

#define FP64_EXT2_MUL_K_LOG 15u
#define FP64_EXT2_MUL_USEFUL_BITS 19332u
#define FP64_EXT2_MUL_USEFUL_F128 152u
#define FP64_EXT2_MUL_F128_PER_BLOCK 256u

FP64MUL_DEV uint32_t fp64mul_ldg_u32(const uint32_t* p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}

FP64MUL_DEV void fp64mul_umul128(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#ifdef __CUDA_ARCH__
    lo = a * b;
    hi = __umul64hi(a, b);
#else
    __uint128_t p = (static_cast<__uint128_t>(a)) * (static_cast<__uint128_t>(b));
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#endif
}

FP64MUL_DEV uint64_t fp64mul_canonical(uint64_t x) {
    return (x >= FP64_MUL_MODULUS_U64) ? (x - FP64_MUL_MODULUS_U64) : x;
}

// Exact div_rem of 128-bit `(hi << 64) | lo` by p = 2^64 - 59.
FP64MUL_DEV void fp64mul_div_rem_u128(
    uint64_t hi, uint64_t lo,
    uint64_t& q_hi, uint64_t& q_lo, uint64_t& rem)
{
    uint64_t h59_lo, h59_hi;
    fp64mul_umul128(hi, FP64_MUL_OFFSET_U64, h59_lo, h59_hi);
    uint64_t s_lo = lo + h59_lo;
    uint64_t s_hi = h59_hi + (s_lo < lo ? 1ull : 0ull);
    uint64_t t = s_hi * FP64_MUL_OFFSET_U64;
    uint64_t r2_lo = s_lo + t;
    uint64_t r2_hi = (r2_lo < s_lo) ? 1ull : 0ull;
    uint64_t qt_lo = hi + s_hi;
    uint64_t qt_hi = (qt_lo < hi) ? 1ull : 0ull;
    if (r2_hi != 0ull || r2_lo >= FP64_MUL_MODULUS_U64) {
        qt_lo += 1ull;
        if (qt_lo == 0ull) qt_hi += 1ull;
        rem = r2_lo - FP64_MUL_MODULUS_U64;
    } else {
        rem = r2_lo;
    }
    q_lo = qt_lo;
    q_hi = qt_hi;
}

FP64MUL_DEV void fp64mul_advice(uint64_t a, uint64_t b, uint64_t& q_out, uint64_t& c_out) {
    uint64_t ac = fp64mul_canonical(a);
    uint64_t bc = fp64mul_canonical(b);
    uint64_t plo, phi, q_hi;
    fp64mul_umul128(ac, bc, plo, phi);
    fp64mul_div_rem_u128(phi, plo, q_hi, q_out, c_out);
    (void)q_hi;
}

FP64MUL_DEV void fp64mul_div_rem_sum3(
    uint64_t t0_hi, uint64_t t0_lo,
    uint64_t t1_hi, uint64_t t1_lo,
    uint64_t t2_hi, uint64_t t2_lo,
    uint64_t& q_hi, uint64_t& q_lo, uint64_t& rem)
{
    uint64_t lo = t0_lo, mid = t0_hi, hi = 0ull;
    auto add128 = [&](uint64_t ah, uint64_t al) {
        uint64_t nlo = lo + al;
        uint64_t c0 = (nlo < lo) ? 1ull : 0ull;
        uint64_t m1 = mid + ah;
        uint64_t c1 = (m1 < mid) ? 1ull : 0ull;
        uint64_t nmid = m1 + c0;
        uint64_t c2 = (nmid < m1) ? 1ull : 0ull;
        lo = nlo;
        mid = nmid;
        hi += c1 + c2;
    };
    add128(t1_hi, t1_lo);
    add128(t2_hi, t2_lo);

    // Fold hi * 2^128 = hi * 2^64 * (p + 59)
    uint64_t q_top = hi;
    uint64_t add_mid = hi * FP64_MUL_OFFSET_U64;
    uint64_t r1_mid = mid + add_mid;
    if (r1_mid < mid) {
        q_top += 1ull;
        r1_mid += FP64_MUL_OFFSET_U64;
    }
    uint64_t qr_hi, qr_lo;
    fp64mul_div_rem_u128(r1_mid, lo, qr_hi, qr_lo, rem);
    q_lo = qr_lo;
    q_hi = q_top + qr_hi;
}

FP64MUL_DEV void fp64_ext2_mul_advice(
    uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1,
    uint64_t& q0_hi, uint64_t& q0_lo,
    uint64_t& q1_hi, uint64_t& q1_lo,
    uint64_t& c0, uint64_t& c1)
{
    uint64_t a0c = fp64mul_canonical(a0);
    uint64_t a1c = fp64mul_canonical(a1);
    uint64_t b0c = fp64mul_canonical(b0);
    uint64_t b1c = fp64mul_canonical(b1);

    uint64_t p00_lo, p00_hi, p11_lo, p11_hi, p01_lo, p01_hi, p10_lo, p10_hi;
    fp64mul_umul128(a0c, b0c, p00_lo, p00_hi);
    fp64mul_umul128(a1c, b1c, p11_lo, p11_hi);
    fp64mul_umul128(a0c, b1c, p01_lo, p01_hi);
    fp64mul_umul128(a1c, b0c, p10_lo, p10_hi);

    fp64mul_div_rem_sum3(p00_hi, p00_lo, p11_hi, p11_lo, p11_hi, p11_lo, q0_hi, q0_lo, c0);
    fp64mul_div_rem_sum3(p01_hi, p01_lo, p10_hi, p10_lo, 0ull, 0ull, q1_hi, q1_lo, c1);
}

// Coalesced column-major 128-bit bit-stream packer (`col * n_t + row`).
template <typename WordT, bool WRITE_AB>
struct Fp64MulBitPacker {
    WordT* __restrict__ q_slot;
    WordT* __restrict__ a_slot;
    WordT* __restrict__ b_slot;
    uint64_t n_t;
    uint64_t row;
    uint32_t col;
    uint32_t bit_pos;
    uint64_t z_lo, z_hi;
    uint64_t a_lo, a_hi;
    uint64_t b_lo, b_hi;

    FP64MUL_DEV void init(WordT* q, WordT* a, WordT* b, uint64_t nt, uint64_t r) {
        q_slot = q; a_slot = a; b_slot = b;
        n_t = nt; row = r;
        col = 0u; bit_pos = 0u;
        z_lo = 0ull; z_hi = 0ull;
        a_lo = 0ull; a_hi = 0ull;
        b_lo = 0ull; b_hi = 0ull;
    }

    FP64MUL_DEV void store_col(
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

    // Fast path for a full 128-bit aligned IO column (`bit_pos == 0`).
    FP64MUL_DEV void push_word_aligned(
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi)
    {
        store_col(col++, zlo, zhi, alo, ahi, blo, bhi);
    }

    FP64MUL_DEV void push1(uint32_t vz, uint32_t va, uint32_t vb) {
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
                store_col(col++, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
                bit_pos = 0u;
                z_lo = 0ull; z_hi = 0ull;
                if constexpr (WRITE_AB) {
                    a_lo = 0ull; a_hi = 0ull;
                    b_lo = 0ull; b_hi = 0ull;
                }
            }
        }
    }

    // Push `nbits` bits (`1 <= nbits <= 64`) of Input gates (`z = a = b = val`).
    FP64MUL_DEV void push_input_bits(uint64_t val, uint32_t nbits) {
        for (uint32_t i = 0u; i < nbits; ++i) {
            uint32_t bit = (uint32_t)((val >> i) & 1ull);
            push1(bit, bit, bit);
        }
    }

    FP64MUL_DEV void flush_final(uint32_t used_cols) {
        if (bit_pos > 0u) {
            store_col(col++, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
            bit_pos = 0u;
            z_lo = 0ull; z_hi = 0ull;
            a_lo = 0ull; a_hi = 0ull;
            b_lo = 0ull; b_hi = 0ull;
        }
        while (col < used_cols) {
            store_col(col++, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull);
        }
    }
};

// Compact LIFO bit-column stacks (64-bit for n <= 64, 128-bit for Ext2 top-level).
struct Fp64Col32 {
    uint32_t bits;
    uint8_t len;
    FP64MUL_DEV void clear() { bits = 0u; len = 0u; }
    FP64MUL_DEV void push(uint32_t b) { bits |= (b & 1u) << len; len += 1u; }
    FP64MUL_DEV uint32_t pop() { len -= 1u; uint32_t v = (bits >> len) & 1u; bits &= ~(1u << len); return v; }
    FP64MUL_DEV uint32_t at(uint32_t i) const { return (i < len) ? ((bits >> i) & 1u) : 0u; }
};

struct Fp64Col64 {
    uint64_t bits;
    uint8_t len;
    FP64MUL_DEV void clear() { bits = 0ull; len = 0u; }
    FP64MUL_DEV void push(uint32_t b) { bits |= (uint64_t)(b & 1u) << len; len += 1u; }
    FP64MUL_DEV uint32_t pop() { len -= 1u; uint32_t v = (uint32_t)((bits >> len) & 1ull); bits &= ~(1ull << len); return v; }
    FP64MUL_DEV uint32_t at(uint32_t i) const { return (i < len) ? (uint32_t)((bits >> i) & 1ull) : 0u; }
};

struct Fp64Col128 {
    uint64_t lo, hi;
    uint8_t len;
    FP64MUL_DEV void clear() { lo = 0ull; hi = 0ull; len = 0u; }
    FP64MUL_DEV void push(uint32_t b) {
        if (len < 64u) lo |= (uint64_t)(b & 1u) << len;
        else hi |= (uint64_t)(b & 1u) << (len - 64u);
        len += 1u;
    }
    FP64MUL_DEV uint32_t pop() {
        len -= 1u;
        if (len < 64u) {
            uint32_t v = (uint32_t)((lo >> len) & 1ull);
            lo &= ~(1ull << len);
            return v;
        } else {
            uint32_t s = len - 64u;
            uint32_t v = (uint32_t)((hi >> s) & 1ull);
            hi &= ~(1ull << s);
            return v;
        }
    }
    FP64MUL_DEV uint32_t at(uint32_t i) const {
        if (i >= len) return 0u;
        return (i < 64u) ? (uint32_t)((lo >> i) & 1ull) : (uint32_t)((hi >> (i - 64u)) & 1ull);
    }
};

// Schedule-driven Boolean gate emitter sharing the exact gate order of tables.rs.
template <typename WordT, bool WRITE_AB>
struct Fp64GateEngine {
    Fp64MulBitPacker<WordT, WRITE_AB>& pk;
    const uint32_t* maj_ops;
    const uint32_t* xor_mats;
    const uint32_t* zero_skips;
    uint32_t maj_idx;
    uint32_t xor_idx;
    uint32_t zero_idx;

    FP64MUL_DEV uint32_t bxor(uint32_t x, uint32_t y) {
        uint32_t r = (x ^ y) & 1u;
        uint32_t idx = xor_idx++;
        if ((fp64mul_ldg_u32(xor_mats + (idx >> 5)) >> (idx & 31u)) & 1u) {
            pk.push1(r, r, 1u);
        }
        return r;
    }

    FP64MUL_DEV uint32_t band(uint32_t x, uint32_t y) {
        uint32_t va = x & 1u;
        uint32_t vb = y & 1u;
        uint32_t vz = va & vb;
        pk.push1(vz, va, vb);
        return vz;
    }

    FP64MUL_DEV void zero(uint32_t e) {
        if (zero_skips != nullptr) {
            uint32_t idx = zero_idx++;
            if ((fp64mul_ldg_u32(zero_skips + (idx >> 5)) >> (idx & 31u)) & 1u) {
                return;
            }
        }
        pk.push1(0u, 1u, e & 1u);
    }

    FP64MUL_NOINLINE uint32_t majority(uint32_t a, uint32_t b, uint32_t c) {
        a &= 1u; b &= 1u; c &= 1u;
        uint32_t idx = maj_idx++;
        uint32_t op = (fp64mul_ldg_u32(maj_ops + (idx >> 3)) >> ((idx & 7u) * 4u)) & 0xfu;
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
        uint32_t xz = bxor(x, z);
        uint32_t yz = bxor(y, z);
        uint32_t prod = emit_prod ? band(xz, yz) : (xz & yz);
        return bxor(prod, z);
    }

    FP64MUL_NOINLINE void canonical_fp64(uint64_t val) {
        // Bit 0: carry = 1, FP64_MODULUS bit 0 = 1 -> band(a[0], one) simplifies to a[0] (0 gates).
        uint32_t carry = (uint32_t)(val & 1ull);
        for (uint32_t i = 1u; i < 64u; ++i) {
            uint32_t bit = (uint32_t)((val >> i) & 1ull);
            uint32_t t = band(bit, carry);
            if ((FP64_MUL_MODULUS_U64 >> i) & 1ull) {
                carry = t;
            } else {
                uint32_t t2 = bxor(bit, carry);
                carry = bxor(t2, t);
            }
        }
        zero(carry);
    }

    // Ripple-carry add of two n-bit (n <= 64) integers returning (sum_lo, carry_out).
    FP64MUL_NOINLINE uint64_t add_with_carry_u64(uint64_t a, uint64_t b, uint32_t n, uint32_t& carry_out) {
        uint32_t carry = 0u;
        uint64_t out = 0ull;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (uint32_t)((a >> i) & 1ull);
            uint32_t bi = (uint32_t)((b >> i) & 1ull);
            uint32_t ab = bxor(ai, bi);
            uint32_t s = bxor(ab, carry);
            out |= (uint64_t)s << i;
            carry = majority(ai, bi, carry);
        }
        carry_out = carry;
        return out;
    }

    template <typename ColT>
    FP64MUL_NOINLINE void csa_reduce(ColT* cols, uint32_t width) {
        for (uint32_t i = 0u; i < width; ++i) {
            while (cols[i].len > 2u) {
                uint32_t x = cols[i].pop();
                uint32_t y = cols[i].pop();
                uint32_t z = cols[i].pop();
                uint32_t xy = bxor(x, y);
                cols[i].push(bxor(xy, z));
                uint32_t carry = majority(x, y, z);
                if (i + 1u < width) cols[i + 1u].push(carry);
                else zero(carry);
            }
        }
    }

    // Pure-CSA Karatsuba base n=8: emits 64 products into cols[0..16).
    template <typename ColT>
    FP64MUL_NOINLINE void kcsa_8(uint32_t a, uint32_t b, ColT* cols) {
        for (uint32_t i = 0u; i < 16u; ++i) cols[i].clear();
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t ai = (a >> i) & 1u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t bj = (b >> j) & 1u;
                cols[i + j].push(band(ai, bj));
            }
        }
    }

    // Pure-CSA Karatsuba n=16 into cols[0..33).
    template <typename ColT>
    FP64MUL_NOINLINE void kcsa_16(uint32_t a, uint32_t b, ColT* cols) {
        uint32_t a_lo = a & 0xffu, a_hi = (a >> 8) & 0xffu;
        uint32_t b_lo = b & 0xffu, b_hi = (b >> 8) & 0xffu;
        Fp64Col32 tmp[16];
        kcsa_8(a_lo, b_lo, tmp);
        csa_reduce(tmp, 16u);
        uint16_t c0_b0 = 0u, c0_b1 = 0u, c0_h0 = 0u, c0_h1 = 0u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            if (tmp[k].len > 0u) { c0_h0 |= (uint16_t)(1u << k); c0_b0 |= (uint16_t)(tmp[k].at(0u) << k); }
            if (tmp[k].len > 1u) { c0_h1 |= (uint16_t)(1u << k); c0_b1 |= (uint16_t)(tmp[k].at(1u) << k); }
        }
        kcsa_8(a_hi, b_hi, tmp);
        csa_reduce(tmp, 16u);
        uint16_t c2_b0 = 0u, c2_b1 = 0u, c2_h0 = 0u, c2_h1 = 0u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            if (tmp[k].len > 0u) { c2_h0 |= (uint16_t)(1u << k); c2_b0 |= (uint16_t)(tmp[k].at(0u) << k); }
            if (tmp[k].len > 1u) { c2_h1 |= (uint16_t)(1u << k); c2_b1 |= (uint16_t)(tmp[k].at(1u) << k); }
        }
        uint32_t aah = 0u, bbh = 0u;
        uint32_t aa = (uint32_t)add_with_carry_u64(a_lo, a_hi, 8u, aah);
        uint32_t bb = (uint32_t)add_with_carry_u64(b_lo, b_hi, 8u, bbh);
        kcsa_8(aa, bb, tmp);

        for (uint32_t k = 0u; k < 33u; ++k) cols[k].clear();
        for (uint32_t k = 0u; k < 16u; ++k) {
            if ((c0_h0 >> k) & 1u) { uint32_t bit = (c0_b0 >> k) & 1u; cols[k].push(bit); cols[8u + k].push(bxor(bit, 1u)); }
            if ((c0_h1 >> k) & 1u) { uint32_t bit = (c0_b1 >> k) & 1u; cols[k].push(bit); cols[8u + k].push(bxor(bit, 1u)); }
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            if ((c2_h0 >> k) & 1u) { uint32_t bit = (c2_b0 >> k) & 1u; cols[16u + k].push(bit); cols[8u + k].push(bxor(bit, 1u)); }
            if ((c2_h1 >> k) & 1u) { uint32_t bit = (c2_b1 >> k) & 1u; cols[16u + k].push(bit); cols[8u + k].push(bxor(bit, 1u)); }
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            for (uint32_t i = 0u; i < tmp[k].len; ++i) cols[8u + k].push(tmp[k].at(i));
        }
        for (uint32_t k = 0u; k < 8u; ++k) {
            cols[16u + k].push(band(aah, (bb >> k) & 1u));
            cols[16u + k].push(band(bbh, (aa >> k) & 1u));
        }
        cols[24u].push(band(aah, bbh));
    }

    // Pure-CSA Karatsuba n=32 into cols[0..65).
    template <typename ColT>
    FP64MUL_NOINLINE void kcsa_32(uint32_t a, uint32_t b, ColT* cols) {
        uint32_t a_lo = a & 0xffffu, a_hi = a >> 16;
        uint32_t b_lo = b & 0xffffu, b_hi = b >> 16;
        Fp64Col32 tmp[33];
        kcsa_16(a_lo, b_lo, tmp);
        csa_reduce(tmp, 33u);
        uint64_t c0_b0 = 0ull, c0_b1 = 0ull, c0_h0 = 0ull, c0_h1 = 0ull;
        for (uint32_t k = 0u; k < 33u; ++k) {
            if (tmp[k].len > 0u) { c0_h0 |= 1ull << k; c0_b0 |= (uint64_t)tmp[k].at(0u) << k; }
            if (tmp[k].len > 1u) { c0_h1 |= 1ull << k; c0_b1 |= (uint64_t)tmp[k].at(1u) << k; }
        }
        kcsa_16(a_hi, b_hi, tmp);
        csa_reduce(tmp, 33u);
        uint64_t c2_b0 = 0ull, c2_b1 = 0ull, c2_h0 = 0ull, c2_h1 = 0ull;
        for (uint32_t k = 0u; k < 33u; ++k) {
            if (tmp[k].len > 0u) { c2_h0 |= 1ull << k; c2_b0 |= (uint64_t)tmp[k].at(0u) << k; }
            if (tmp[k].len > 1u) { c2_h1 |= 1ull << k; c2_b1 |= (uint64_t)tmp[k].at(1u) << k; }
        }
        uint32_t aah = 0u, bbh = 0u;
        uint32_t aa = (uint32_t)add_with_carry_u64(a_lo, a_hi, 16u, aah);
        uint32_t bb = (uint32_t)add_with_carry_u64(b_lo, b_hi, 16u, bbh);
        kcsa_16(aa, bb, tmp);

        for (uint32_t k = 0u; k < 65u; ++k) cols[k].clear();
        for (uint32_t k = 0u; k < 33u; ++k) {
            if ((c0_h0 >> k) & 1ull) { uint32_t bit = (uint32_t)((c0_b0 >> k) & 1ull); cols[k].push(bit); cols[16u + k].push(bxor(bit, 1u)); }
            if ((c0_h1 >> k) & 1ull) { uint32_t bit = (uint32_t)((c0_b1 >> k) & 1ull); cols[k].push(bit); cols[16u + k].push(bxor(bit, 1u)); }
        }
        for (uint32_t k = 0u; k < 33u; ++k) {
            if ((c2_h0 >> k) & 1ull) { uint32_t bit = (uint32_t)((c2_b0 >> k) & 1ull); cols[32u + k].push(bit); cols[16u + k].push(bxor(bit, 1u)); }
            if ((c2_h1 >> k) & 1ull) { uint32_t bit = (uint32_t)((c2_b1 >> k) & 1ull); cols[32u + k].push(bit); cols[16u + k].push(bxor(bit, 1u)); }
        }
        for (uint32_t k = 0u; k < 33u; ++k) {
            for (uint32_t i = 0u; i < tmp[k].len; ++i) cols[16u + k].push(tmp[k].at(i));
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            cols[32u + k].push(band(aah, (bb >> k) & 1u));
            cols[32u + k].push(band(bbh, (aa >> k) & 1u));
        }
        cols[48u].push(band(aah, bbh));
    }

    // Pure-CSA Karatsuba n=64 into cols[0..129).
    template <typename ColT>
    FP64MUL_NOINLINE void kcsa_64(uint64_t a, uint64_t b, ColT* cols) {
        uint32_t a_lo = (uint32_t)a, a_hi = (uint32_t)(a >> 32);
        uint32_t b_lo = (uint32_t)b, b_hi = (uint32_t)(b >> 32);
        Fp64Col64 tmp[65];
        kcsa_32(a_lo, b_lo, tmp);
        csa_reduce(tmp, 65u);
        uint64_t c0_b0 = 0ull, c0_b1 = 0ull, c0_h0 = 0ull, c0_h1 = 0ull;
        for (uint32_t k = 0u; k < 64u; ++k) {
            if (tmp[k].len > 0u) { c0_h0 |= 1ull << k; c0_b0 |= (uint64_t)tmp[k].at(0u) << k; }
            if (tmp[k].len > 1u) { c0_h1 |= 1ull << k; c0_b1 |= (uint64_t)tmp[k].at(1u) << k; }
        }
        uint8_t c0_64_len = tmp[64].len;
        uint32_t c0_64_b0 = tmp[64].at(0u), c0_64_b1 = tmp[64].at(1u);

        kcsa_32(a_hi, b_hi, tmp);
        csa_reduce(tmp, 65u);
        uint64_t c2_b0 = 0ull, c2_b1 = 0ull, c2_h0 = 0ull, c2_h1 = 0ull;
        for (uint32_t k = 0u; k < 64u; ++k) {
            if (tmp[k].len > 0u) { c2_h0 |= 1ull << k; c2_b0 |= (uint64_t)tmp[k].at(0u) << k; }
            if (tmp[k].len > 1u) { c2_h1 |= 1ull << k; c2_b1 |= (uint64_t)tmp[k].at(1u) << k; }
        }
        uint8_t c2_64_len = tmp[64].len;
        uint32_t c2_64_b0 = tmp[64].at(0u), c2_64_b1 = tmp[64].at(1u);

        uint32_t aah = 0u, bbh = 0u;
        uint32_t aa = (uint32_t)add_with_carry_u64(a_lo, a_hi, 32u, aah);
        uint32_t bb = (uint32_t)add_with_carry_u64(b_lo, b_hi, 32u, bbh);
        kcsa_32(aa, bb, tmp);

        for (uint32_t k = 0u; k < 129u; ++k) cols[k].clear();
        for (uint32_t k = 0u; k < 64u; ++k) {
            if ((c0_h0 >> k) & 1ull) { uint32_t bit = (uint32_t)((c0_b0 >> k) & 1ull); cols[k].push(bit); cols[32u + k].push(bxor(bit, 1u)); }
            if ((c0_h1 >> k) & 1ull) { uint32_t bit = (uint32_t)((c0_b1 >> k) & 1ull); cols[k].push(bit); cols[32u + k].push(bxor(bit, 1u)); }
        }
        if (c0_64_len > 0u) { cols[64u].push(c0_64_b0); cols[96u].push(bxor(c0_64_b0, 1u)); }
        if (c0_64_len > 1u) { cols[64u].push(c0_64_b1); cols[96u].push(bxor(c0_64_b1, 1u)); }

        for (uint32_t k = 0u; k < 64u; ++k) {
            if ((c2_h0 >> k) & 1ull) { uint32_t bit = (uint32_t)((c2_b0 >> k) & 1ull); cols[64u + k].push(bit); cols[32u + k].push(bxor(bit, 1u)); }
            if ((c2_h1 >> k) & 1ull) { uint32_t bit = (uint32_t)((c2_b1 >> k) & 1ull); cols[64u + k].push(bit); cols[32u + k].push(bxor(bit, 1u)); }
        }
        if (c2_64_len > 0u) { cols[128u].push(c2_64_b0); cols[96u].push(bxor(c2_64_b0, 1u)); }
        if (c2_64_len > 1u) { cols[128u].push(c2_64_b1); cols[96u].push(bxor(c2_64_b1, 1u)); }

        for (uint32_t k = 0u; k < 65u; ++k) {
            for (uint32_t i = 0u; i < tmp[k].len; ++i) cols[32u + k].push(tmp[k].at(i));
        }
        for (uint32_t k = 0u; k < 32u; ++k) {
            cols[64u + k].push(band(aah, (bb >> k) & 1u));
            cols[64u + k].push(band(bbh, (aa >> k) & 1u));
        }
        cols[96u].push(band(aah, bbh));
    }

    FP64MUL_NOINLINE void emit_mul_lane(uint64_t a, uint64_t b, uint64_t c, uint64_t q) {
        canonical_fp64(a);
        canonical_fp64(b);
        canonical_fp64(c);

        Fp64Col64 cols[129];
        kcsa_64(a, b, cols);
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if ((FP64_MUL_KCONST_LO >> bit) & 1ull) cols[bit].push(1u);
        }
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if ((FP64_MUL_KCONST_HI >> bit) & 1ull) cols[64u + bit].push(1u);
        }
        const uint32_t shifts[5] = {0u, 1u, 3u, 4u, 5u};
        for (uint32_t si = 0u; si < 5u; ++si) {
            uint32_t sh = shifts[si];
            for (uint32_t k = 0u; k < 64u; ++k) {
                cols[k + sh].push((uint32_t)((q >> k) & 1ull));
            }
        }
        csa_reduce(cols, 129u);

        uint32_t carry = 0u;
        uint64_t sum_lo = 0ull, sum_hi = 0ull;
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t x0 = cols[i].at(0u), x1 = cols[i].at(1u);
            uint32_t ab = bxor(x0, x1);
            sum_lo |= (uint64_t)bxor(ab, carry) << i;
            carry = majority(x0, x1, carry);
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t x0 = cols[64u + i].at(0u), x1 = cols[64u + i].at(1u);
            uint32_t ab = bxor(x0, x1);
            sum_hi |= (uint64_t)bxor(ab, carry) << i;
            carry = majority(x0, x1, carry);
        }
        uint32_t s128;
        {
            uint32_t x0 = cols[128].at(0u), x1 = cols[128].at(1u);
            uint32_t ab = bxor(x0, x1);
            s128 = bxor(ab, carry);
            carry = majority(x0, x1, carry);
        }
        zero(carry);
        zero(bxor(s128, 1u));
        for (uint32_t i = 0u; i < 64u; ++i) {
            zero(bxor((uint32_t)((sum_lo >> i) & 1ull), (uint32_t)((c >> i) & 1ull)));
            zero(bxor((uint32_t)((sum_hi >> i) & 1ull), (uint32_t)((q >> i) & 1ull)));
        }
    }
};

// Compact 2-row storage for reduced 129-column pure-CSA product (`p0_cols` / `p1_cols`).
struct Fp64Csa2x129 {
    uint64_t b0_lo, b0_hi, b1_lo, b1_hi;
    uint64_t h0_lo, h0_hi, h1_lo, h1_hi;
    uint8_t top_len, top_b0, top_b1;

    template <typename ColT>
    FP64MUL_DEV void capture(const ColT* cols) {
        b0_lo = b0_hi = b1_lo = b1_hi = 0ull;
        h0_lo = h0_hi = h1_lo = h1_hi = 0ull;
        for (uint32_t k = 0u; k < 64u; ++k) {
            if (cols[k].len > 0u) { h0_lo |= 1ull << k; b0_lo |= (uint64_t)cols[k].at(0u) << k; }
            if (cols[k].len > 1u) { h1_lo |= 1ull << k; b1_lo |= (uint64_t)cols[k].at(1u) << k; }
        }
        for (uint32_t k = 0u; k < 64u; ++k) {
            if (cols[64u + k].len > 0u) { h0_hi |= 1ull << k; b0_hi |= (uint64_t)cols[64u + k].at(0u) << k; }
            if (cols[64u + k].len > 1u) { h1_hi |= 1ull << k; b1_hi |= (uint64_t)cols[64u + k].at(1u) << k; }
        }
        top_len = cols[128].len;
        top_b0 = (uint8_t)cols[128].at(0u);
        top_b1 = (uint8_t)cols[128].at(1u);
    }

    FP64MUL_DEV void push_into(Fp64Col128* dst, uint32_t shift) const {
        for (uint32_t k = 0u; k < 64u; ++k) {
            if ((h0_lo >> k) & 1ull) dst[k + shift].push((uint32_t)((b0_lo >> k) & 1ull));
            if ((h1_lo >> k) & 1ull) dst[k + shift].push((uint32_t)((b1_lo >> k) & 1ull));
        }
        for (uint32_t k = 0u; k < 64u; ++k) {
            if ((h0_hi >> k) & 1ull) dst[64u + k + shift].push((uint32_t)((b0_hi >> k) & 1ull));
            if ((h1_hi >> k) & 1ull) dst[64u + k + shift].push((uint32_t)((b1_hi >> k) & 1ull));
        }
        if (top_len > 0u) dst[128u + shift].push(top_b0);
        if (top_len > 1u) dst[128u + shift].push(top_b1);
    }

    template <typename EngineT>
    FP64MUL_DEV void push_negated_into(EngineT& eng, Fp64Col128* dst) const {
        for (uint32_t k = 0u; k < 64u; ++k) {
            if ((h0_lo >> k) & 1ull) dst[k].push(eng.bxor((uint32_t)((b0_lo >> k) & 1ull), 1u));
            if ((h1_lo >> k) & 1ull) dst[k].push(eng.bxor((uint32_t)((b1_lo >> k) & 1ull), 1u));
        }
        for (uint32_t k = 0u; k < 64u; ++k) {
            if ((h0_hi >> k) & 1ull) dst[64u + k].push(eng.bxor((uint32_t)((b0_hi >> k) & 1ull), 1u));
            if ((h1_hi >> k) & 1ull) dst[64u + k].push(eng.bxor((uint32_t)((b1_hi >> k) & 1ull), 1u));
        }
        if (top_len > 0u) dst[128u].push(eng.bxor(top_b0, 1u));
        if (top_len > 1u) dst[128u].push(eng.bxor(top_b1, 1u));
    }
};

// ---- 1. Fp64PseudoMersenneMul row packer -----------------------------------
template <typename WordT, bool WRITE_AB>
FP64MUL_DEV void fp64_mul_pack_row_dense(
    uint64_t a, uint64_t b,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    uint64_t n_t,
    uint64_t row,
    uint32_t used_cols)
{
    uint64_t q = 0ull, c = 0ull;
    fp64mul_advice(a, b, q, c);

    Fp64MulBitPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row);

    // Words 0..2: (a, 0), (b, 0), (c, 0); hi halves are Gate::Linear([]) -> (0, 0, ~0).
    pk.push_word_aligned(a, 0ull, a, 0ull, a, ~0ull);
    pk.push_word_aligned(b, 0ull, b, 0ull, b, ~0ull);
    pk.push_word_aligned(c, 0ull, c, 0ull, c, ~0ull);
    // Bits 384..447: q (Gate::Input), bit 448: one (Gate::Input = 1).
    pk.push_input_bits(q, 64u);
    pk.push1(1u, 1u, 1u);

    Fp64GateEngine<WordT, WRITE_AB> eng{pk, FP64_MUL_MAJ_OPS, FP64_MUL_XOR_MAT, nullptr, 0u, 0u, 0u};
    eng.emit_mul_lane(a, b, c, q);
    pk.flush_final(used_cols);
}

// ---- 2. Fp64Mul2 row packer ------------------------------------------------
template <typename WordT, bool WRITE_AB>
FP64MUL_DEV void fp64_mul2_pack_row_dense(
    uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    uint64_t n_t,
    uint64_t row,
    uint32_t used_cols)
{
    uint64_t q0 = 0ull, c0 = 0ull, q1 = 0ull, c1 = 0ull;
    fp64mul_advice(a0, b0, q0, c0);
    fp64mul_advice(a1, b1, q1, c1);

    Fp64MulBitPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row);

    // Words 0..5: a0, b0, a1, b1, c0, c1 (hi 64 bits Gate::Linear([]) -> z=a=0, b=~0).
    pk.push_word_aligned(a0, 0ull, a0, 0ull, a0, ~0ull);
    pk.push_word_aligned(b0, 0ull, b0, 0ull, b0, ~0ull);
    pk.push_word_aligned(a1, 0ull, a1, 0ull, a1, ~0ull);
    pk.push_word_aligned(b1, 0ull, b1, 0ull, b1, ~0ull);
    pk.push_word_aligned(c0, 0ull, c0, 0ull, c0, ~0ull);
    pk.push_word_aligned(c1, 0ull, c1, 0ull, c1, ~0ull);
    // Word 6: lo = q0, hi = q1 (both Gate::Input).
    pk.push_word_aligned(q0, q1, q0, q1, q0, q1);
    // Bit 896: one (Gate::Input = 1).
    pk.push1(1u, 1u, 1u);

    Fp64GateEngine<WordT, WRITE_AB> eng0{pk, FP64_MUL_MAJ_OPS, FP64_MUL_XOR_MAT, nullptr, 0u, 0u, 0u};
    eng0.emit_mul_lane(a0, b0, c0, q0);
    Fp64GateEngine<WordT, WRITE_AB> eng1{pk, FP64_MUL_MAJ_OPS, FP64_MUL_XOR_MAT, nullptr, 0u, 0u, 0u};
    eng1.emit_mul_lane(a1, b1, c1, q1);
    pk.flush_final(used_cols);
}

// ---- 3. Fp64Ext2Mul row packer ---------------------------------------------
template <typename WordT, bool WRITE_AB>
FP64MUL_DEV void fp64_ext2_mul_pack_row_dense(
    uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    uint64_t n_t,
    uint64_t row,
    uint32_t used_cols)
{
    uint64_t q0_hi = 0ull, q0_lo = 0ull, q1_hi = 0ull, q1_lo = 0ull;
    uint64_t c0 = 0ull, c1 = 0ull;
    fp64_ext2_mul_advice(a0, a1, b0, b1, q0_hi, q0_lo, q1_hi, q1_lo, c0, c1);

    Fp64MulBitPacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row);

    // Words 0..5: a0, a1, b0, b1, c0, c1
    pk.push_word_aligned(a0, 0ull, a0, 0ull, a0, ~0ull);
    pk.push_word_aligned(a1, 0ull, a1, 0ull, a1, ~0ull);
    pk.push_word_aligned(b0, 0ull, b0, 0ull, b0, ~0ull);
    pk.push_word_aligned(b1, 0ull, b1, 0ull, b1, ~0ull);
    pk.push_word_aligned(c0, 0ull, c0, 0ull, c0, ~0ull);
    pk.push_word_aligned(c1, 0ull, c1, 0ull, c1, ~0ull);
    // Bits 768..833: q0 (66 bits), 834..898: q1 (65 bits), 899: one (1 bit).
    pk.push_input_bits(q0_lo, 64u);
    pk.push_input_bits(q0_hi, 2u);
    pk.push_input_bits(q1_lo, 64u);
    pk.push_input_bits(q1_hi, 1u);
    pk.push1(1u, 1u, 1u);

    Fp64GateEngine<WordT, WRITE_AB> eng{
        pk, FP64_EXT2_MAJ_OPS, FP64_EXT2_XOR_MAT, FP64_EXT2_ZERO_SKIP, 0u, 0u, 0u};

    eng.canonical_fp64(a0);
    eng.canonical_fp64(a1);
    eng.canonical_fp64(b0);
    eng.canonical_fp64(b1);
    eng.canonical_fp64(c0);
    eng.canonical_fp64(c1);

    // Reuse a single 132-column Fp64Col128 workspace across p0, p1, c0, and c1 phases
    // so ptxas keeps per-thread local stack compact.
    Fp64Col128 cols[132];
    Fp64Csa2x129 p0, p1;
    eng.kcsa_64(a0, b0, cols);
    eng.csa_reduce(cols, 129u);
    p0.capture(cols);
    eng.kcsa_64(a1, b1, cols);
    eng.csa_reduce(cols, 129u);
    p1.capture(cols);

    // c0 reduction (131 columns)
    {
        for (uint32_t i = 0u; i < 131u; ++i) cols[i].clear();
        p0.push_into(cols, 0u);
        p1.push_into(cols, 1u);
        for (uint32_t bit = 0u; bit < 64u; ++bit) if ((FP64_EXT2_K0_LO >> bit) & 1ull) cols[bit].push(1u);
        for (uint32_t bit = 0u; bit < 64u; ++bit) if ((FP64_EXT2_K0_HI >> bit) & 1ull) cols[64u + bit].push(1u);
        cols[128].push(1u);
        cols[129].push(1u);
        const uint32_t shifts[5] = {0u, 1u, 3u, 4u, 5u};
        for (uint32_t si = 0u; si < 5u; ++si) {
            uint32_t sh = shifts[si];
            for (uint32_t k = 0u; k < 64u; ++k) cols[k + sh].push((uint32_t)((q0_lo >> k) & 1ull));
            for (uint32_t k = 0u; k < 2u; ++k) cols[64u + k + sh].push((uint32_t)((q0_hi >> k) & 1ull));
        }
        eng.csa_reduce(cols, 131u);

        uint32_t carry = 0u;
        uint64_t sum0_lo = 0ull, sum0_hi = 0ull;
        uint32_t sum0_128 = 0u, sum0_129 = 0u, sum0_130 = 0u;
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t x0 = cols[i].at(0u), x1 = cols[i].at(1u);
            sum0_lo |= (uint64_t)eng.bxor(eng.bxor(x0, x1), carry) << i;
            carry = eng.majority(x0, x1, carry);
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t x0 = cols[64u + i].at(0u), x1 = cols[64u + i].at(1u);
            sum0_hi |= (uint64_t)eng.bxor(eng.bxor(x0, x1), carry) << i;
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[128].at(0u), x1 = cols[128].at(1u);
            sum0_128 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[129].at(0u), x1 = cols[129].at(1u);
            sum0_129 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[130].at(0u), x1 = cols[130].at(1u);
            sum0_130 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        eng.zero(carry);
        eng.zero(eng.bxor(sum0_130, 1u));
        for (uint32_t i = 0u; i < 64u; ++i) {
            eng.zero(eng.bxor((uint32_t)((sum0_lo >> i) & 1ull), (uint32_t)((c0 >> i) & 1ull)));
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            eng.zero(eng.bxor((uint32_t)((sum0_hi >> i) & 1ull), (uint32_t)((q0_lo >> i) & 1ull)));
        }
        eng.zero(eng.bxor(sum0_128, (uint32_t)(q0_hi & 1ull)));
        eng.zero(eng.bxor(sum0_129, (uint32_t)((q0_hi >> 1) & 1ull)));
    }

    // p2 = (a0 + a1) * (b0 + b1) + c1 reduction (132 columns)
    {
        uint32_t sa64 = 0u, sb64 = 0u;
        uint64_t sa = eng.add_with_carry_u64(a0, a1, 64u, sa64);
        uint64_t sb = eng.add_with_carry_u64(b0, b1, 64u, sb64);

        eng.kcsa_64(sa, sb, cols);
        cols[129].clear();
        cols[130].clear();
        cols[131].clear();
        for (uint32_t k = 0u; k < 64u; ++k) {
            cols[64u + k].push(eng.band(sa64, (uint32_t)((sb >> k) & 1ull)));
            cols[64u + k].push(eng.band(sb64, (uint32_t)((sa >> k) & 1ull)));
        }
        cols[128].push(eng.band(sa64, sb64));

        p0.push_negated_into(eng, cols);
        p1.push_negated_into(eng, cols);

        for (uint32_t bit = 0u; bit < 64u; ++bit) if ((FP64_EXT2_K1_LO >> bit) & 1ull) cols[bit].push(1u);
        for (uint32_t bit = 0u; bit < 64u; ++bit) if ((FP64_EXT2_K1_HI >> bit) & 1ull) cols[64u + bit].push(1u);
        for (uint32_t bit = 0u; bit < 3u; ++bit) if ((FP64_EXT2_K1_TOP >> bit) & 1ull) cols[128u + bit].push(1u);

        const uint32_t shifts[5] = {0u, 1u, 3u, 4u, 5u};
        for (uint32_t si = 0u; si < 5u; ++si) {
            uint32_t sh = shifts[si];
            for (uint32_t k = 0u; k < 64u; ++k) cols[k + sh].push((uint32_t)((q1_lo >> k) & 1ull));
            cols[64u + sh].push((uint32_t)(q1_hi & 1ull));
        }
        eng.csa_reduce(cols, 132u);

        uint32_t carry = 0u;
        uint64_t sum1_lo = 0ull, sum1_hi = 0ull;
        uint32_t sum1_128 = 0u, sum1_129 = 0u, sum1_130 = 0u, sum1_131 = 0u;
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t x0 = cols[i].at(0u), x1 = cols[i].at(1u);
            sum1_lo |= (uint64_t)eng.bxor(eng.bxor(x0, x1), carry) << i;
            carry = eng.majority(x0, x1, carry);
        }
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint32_t x0 = cols[64u + i].at(0u), x1 = cols[64u + i].at(1u);
            sum1_hi |= (uint64_t)eng.bxor(eng.bxor(x0, x1), carry) << i;
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[128].at(0u), x1 = cols[128].at(1u);
            sum1_128 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[129].at(0u), x1 = cols[129].at(1u);
            sum1_129 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[130].at(0u), x1 = cols[130].at(1u);
            sum1_130 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        {
            uint32_t x0 = cols[131].at(0u), x1 = cols[131].at(1u);
            sum1_131 = eng.bxor(eng.bxor(x0, x1), carry);
            carry = eng.majority(x0, x1, carry);
        }
        eng.zero(carry);
        eng.zero(eng.bxor(sum1_131, 1u));
        eng.zero(sum1_130);
        eng.zero(sum1_129);
        eng.zero(eng.bxor(sum1_128, (uint32_t)(q1_hi & 1ull)));
        for (uint32_t i = 0u; i < 64u; ++i) {
            eng.zero(eng.bxor((uint32_t)((sum1_lo >> i) & 1ull), (uint32_t)((c1 >> i) & 1ull)));
            eng.zero(eng.bxor((uint32_t)((sum1_hi >> i) & 1ull), (uint32_t)((q1_lo >> i) & 1ull)));
        }
    }
    pk.flush_final(used_cols);
}

#ifdef __CUDACC__
template <typename WordT, bool WRITE_AB>
__global__ void fp64_mul_pack_dense_kernel(
    const FlockFp64MulInput* __restrict__ inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    FlockFp64MulInput in = inputs[row];
    fp64_mul_pack_row_dense<WordT, WRITE_AB>(in.a, in.b, q_slot, a_slot, b_slot, n_t, row, used_cols);
}

template <typename WordT, bool WRITE_AB>
__global__ void fp64_mul2_pack_dense_kernel(
    const FlockFp64Mul2Input* __restrict__ inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    FlockFp64Mul2Input in = inputs[row];
    fp64_mul2_pack_row_dense<WordT, WRITE_AB>(in.a0, in.b0, in.a1, in.b1, q_slot, a_slot, b_slot, n_t, row, used_cols);
}

template <typename WordT, bool WRITE_AB>
__global__ void fp64_ext2_mul_pack_dense_kernel(
    const FlockFp64Ext2MulInput* __restrict__ inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    FlockFp64Ext2MulInput in = inputs[row];
    fp64_ext2_mul_pack_row_dense<WordT, WRITE_AB>(in.a0, in.a1, in.b0, in.b1, q_slot, a_slot, b_slot, n_t, row, used_cols);
}

template <typename WordT>
inline cudaError_t launch_fp64_mul_gpu_pack_dense(
    const FlockFp64MulInput* d_inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* d_q_slot,
    WordT* d_a_slot,
    WordT* d_b_slot,
    cudaStream_t stream)
{
    if (n_t == 0ull) return cudaSuccess;
    constexpr uint32_t TPB = 128u;
    uint32_t grid = (uint32_t)((n_t + TPB - 1ull) / TPB);
    if (d_a_slot && d_b_slot) {
        fp64_mul_pack_dense_kernel<WordT, true><<<grid, TPB, 0, stream>>>(
            d_inputs, n_t, used_cols, d_q_slot, d_a_slot, d_b_slot);
    } else {
        fp64_mul_pack_dense_kernel<WordT, false><<<grid, TPB, 0, stream>>>(
            d_inputs, n_t, used_cols, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}

template <typename WordT>
inline cudaError_t launch_fp64_mul2_gpu_pack_dense(
    const FlockFp64Mul2Input* d_inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* d_q_slot,
    WordT* d_a_slot,
    WordT* d_b_slot,
    cudaStream_t stream)
{
    if (n_t == 0ull) return cudaSuccess;
    constexpr uint32_t TPB = 128u;
    uint32_t grid = (uint32_t)((n_t + TPB - 1ull) / TPB);
    if (d_a_slot && d_b_slot) {
        fp64_mul2_pack_dense_kernel<WordT, true><<<grid, TPB, 0, stream>>>(
            d_inputs, n_t, used_cols, d_q_slot, d_a_slot, d_b_slot);
    } else {
        fp64_mul2_pack_dense_kernel<WordT, false><<<grid, TPB, 0, stream>>>(
            d_inputs, n_t, used_cols, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}

template <typename WordT>
inline cudaError_t launch_fp64_ext2_mul_gpu_pack_dense(
    const FlockFp64Ext2MulInput* d_inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* d_q_slot,
    WordT* d_a_slot,
    WordT* d_b_slot,
    cudaStream_t stream)
{
    if (n_t == 0ull) return cudaSuccess;
    constexpr uint32_t TPB = 128u;
    uint32_t grid = (uint32_t)((n_t + TPB - 1ull) / TPB);
    if (d_a_slot && d_b_slot) {
        fp64_ext2_mul_pack_dense_kernel<WordT, true><<<grid, TPB, 0, stream>>>(
            d_inputs, n_t, used_cols, d_q_slot, d_a_slot, d_b_slot);
    } else {
        fp64_ext2_mul_pack_dense_kernel<WordT, false><<<grid, TPB, 0, stream>>>(
            d_inputs, n_t, used_cols, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}
#endif
