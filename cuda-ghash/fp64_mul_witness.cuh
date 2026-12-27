// Native compiled CUDA witness packers with on-GPU advice generation for
// Fp64PseudoMersenneMul, Fp64Mul2, and Fp64Ext2Mul (mod p = 2^64 - 59, V^2 = 2).
//
// 100% bit-exact match on (z, a, b) to the pure-CSA Karatsuba boolean R1CS tables
// in crates/flock-lnps-agg/src/tables.rs:
//   - Fp64PseudoMersenneMul: k_log = 13, useful_bits =  6,469, used_cols =  51
//   - Fp64Mul2:              k_log = 14, useful_bits = 12,937, used_cols = 102
//   - Fp64Ext2Mul:           k_log = 15, useful_bits = 19,332, used_cols = 152
//
// Zero-stack streaming column CSA: each Karatsuba level emits its partial-product
// gates in exact schedule order using non-unrolled 3-step loops (avoiding code
// bloat and device-ABI spills), summarizes reduced sub-products in compact bit
// registers, and materializes/reduces one column at a time left-to-right in
// registers (carrying only the active column + carry register from col-1). This
// eliminates all per-thread local-memory arrays and stack frames while keeping
// coalesced 16-byte F128 writes across rows (`col * n_t + row`).
// Host-compilable for C++ oracle validation.
#pragma once
#include <cstdint>
#include "union_ffi.h"

#ifndef __CUDACC__
#define FP64MUL_DEV inline
#define FP64MUL_RODATA static const
#define FP64MUL_NO_UNROLL
#else
#define FP64MUL_DEV __device__ __forceinline__
#define FP64MUL_RODATA static const __device__
#define FP64MUL_NO_UNROLL _Pragma("unroll 1")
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

// Static occupancy bitmasks of reduced pure-CSA Karatsuba columns (bit k == 1 iff
// column k has > 0 or > 1 remaining bits after CSA reduction). These depend solely
// on circuit topology and never on runtime operand values.
static constexpr uint16_t FP64_KCSA8_H0      = 0x7FFFu;
static constexpr uint16_t FP64_KCSA8_H1      = 0x7E02u;
static constexpr uint32_t FP64_KCSA16_H0     = 0xFFFFFFFFu;
static constexpr uint32_t FP64_KCSA16_H1     = 0x03FA0102u;
static constexpr uint64_t FP64_KCSA32_H0     = 0xFFFFFFFFFFFFFFFFull;
static constexpr uint64_t FP64_KCSA32_H1     = 0x04000CEE06FD0102ull;
static constexpr uint64_t FP64_KCSA64_H0_LO  = 0xFFFFFFFFFFFFFFFFull;
static constexpr uint64_t FP64_KCSA64_H0_HI  = 0xFFFFFFFFFFFFFFFFull;
static constexpr uint64_t FP64_KCSA64_H1_LO  = 0x18F70FF106FD0102ull;
static constexpr uint64_t FP64_KCSA64_H1_HI  = 0x04000CF412FD27CAull;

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

FP64MUL_DEV uint32_t fp64mul_ctz32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return (uint32_t)__ffs((int)x) - 1u;
#else
    return (uint32_t)__builtin_ctz(x);
#endif
}

// Coalesced column-major 128-bit bit-stream packer (`col * n_t + row`) using a
// 32-bit running bitmask inner accumulator `(cz, ca, cb, bmask)` to avoid 64-bit
// variable shifts on every gate. When `USE_SMEM_WORDS` is true, completed 32-bit
// quarters are staged in `smem` (accessed only 1/32 gates) to save 12 registers.
template <typename WordT, bool WRITE_AB, bool USE_SMEM_WORDS = false, uint32_t SMEM_TPB = 1u, uint32_t SMEM_BASE = 0u>
struct Fp64MulBitPacker {
    WordT* __restrict__ q_cur;
    WordT* __restrict__ a_cur;
    WordT* __restrict__ b_cur;
    uint64_t n_t;
    uint32_t col;
    uint32_t quarter;
    uint32_t bmask;
    uint32_t cz, ca, cb;
    uint32_t wz[3];
    uint32_t wa[3];
    uint32_t wb[3];
    uint32_t (*smem_w)[SMEM_TPB];
    uint32_t smem_tid;

    FP64MUL_DEV void init(
        WordT* q, WordT* a, WordT* b, uint64_t nt, uint64_t r,
        uint32_t (*sw)[SMEM_TPB] = nullptr, uint32_t stid = 0u)
    {
        q_cur = q + r;
        a_cur = WRITE_AB ? (a + r) : nullptr;
        b_cur = WRITE_AB ? (b + r) : nullptr;
        n_t = nt;
        col = 0u;
        quarter = 0u;
        bmask = 1u;
        cz = 0u; ca = 0u; cb = 0u;
        wz[0] = 0u; wz[1] = 0u; wz[2] = 0u;
        wa[0] = 0u; wa[1] = 0u; wa[2] = 0u;
        wb[0] = 0u; wb[1] = 0u; wb[2] = 0u;
        smem_w = sw;
        smem_tid = stid;
    }

    FP64MUL_DEV void store_next_col(
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi)
    {
        WordT tz; tz.lo = zlo; tz.hi = zhi;
        *q_cur = tz;
        q_cur += n_t;
        if constexpr (WRITE_AB) {
            WordT ta; ta.lo = alo; ta.hi = ahi;
            WordT tb; tb.lo = blo; tb.hi = bhi;
            *a_cur = ta; a_cur += n_t;
            *b_cur = tb; b_cur += n_t;
        }
        col += 1u;
    }

    FP64MUL_DEV void push_word_aligned(
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi)
    {
        store_next_col(zlo, zhi, alo, ahi, blo, bhi);
    }

    FP64MUL_DEV void commit32(uint32_t v_z, uint32_t v_a, uint32_t v_b) {
        if constexpr (USE_SMEM_WORDS) {
            if (quarter < 3u) {
                smem_w[SMEM_BASE + quarter][smem_tid] = v_z;
                if constexpr (WRITE_AB) {
                    smem_w[SMEM_BASE + 3u + quarter][smem_tid] = v_a;
                    smem_w[SMEM_BASE + 6u + quarter][smem_tid] = v_b;
                }
                quarter += 1u;
            } else {
                const uint64_t zlo = (uint64_t)smem_w[SMEM_BASE + 0u][smem_tid] |
                                     ((uint64_t)smem_w[SMEM_BASE + 1u][smem_tid] << 32);
                const uint64_t zhi = (uint64_t)smem_w[SMEM_BASE + 2u][smem_tid] |
                                     ((uint64_t)v_z << 32);
                uint64_t alo = 0ull, ahi = 0ull, blo = 0ull, bhi = 0ull;
                if constexpr (WRITE_AB) {
                    alo = (uint64_t)smem_w[SMEM_BASE + 3u][smem_tid] |
                          ((uint64_t)smem_w[SMEM_BASE + 4u][smem_tid] << 32);
                    ahi = (uint64_t)smem_w[SMEM_BASE + 5u][smem_tid] |
                          ((uint64_t)v_a << 32);
                    blo = (uint64_t)smem_w[SMEM_BASE + 6u][smem_tid] |
                          ((uint64_t)smem_w[SMEM_BASE + 7u][smem_tid] << 32);
                    bhi = (uint64_t)smem_w[SMEM_BASE + 8u][smem_tid] |
                          ((uint64_t)v_b << 32);
                }
                store_next_col(zlo, zhi, alo, ahi, blo, bhi);
                quarter = 0u;
            }
        } else {
            if (quarter == 0u) {
                wz[0] = v_z;
                if constexpr (WRITE_AB) { wa[0] = v_a; wb[0] = v_b; }
                quarter = 1u;
            } else if (quarter == 1u) {
                wz[1] = v_z;
                if constexpr (WRITE_AB) { wa[1] = v_a; wb[1] = v_b; }
                quarter = 2u;
            } else if (quarter == 2u) {
                wz[2] = v_z;
                if constexpr (WRITE_AB) { wa[2] = v_a; wb[2] = v_b; }
                quarter = 3u;
            } else {
                const uint64_t zlo = (uint64_t)wz[0] | ((uint64_t)wz[1] << 32);
                const uint64_t zhi = (uint64_t)wz[2] | ((uint64_t)v_z << 32);
                uint64_t alo = 0ull, ahi = 0ull, blo = 0ull, bhi = 0ull;
                if constexpr (WRITE_AB) {
                    alo = (uint64_t)wa[0] | ((uint64_t)wa[1] << 32);
                    ahi = (uint64_t)wa[2] | ((uint64_t)v_a << 32);
                    blo = (uint64_t)wb[0] | ((uint64_t)wb[1] << 32);
                    bhi = (uint64_t)wb[2] | ((uint64_t)v_b << 32);
                }
                store_next_col(zlo, zhi, alo, ahi, blo, bhi);
                quarter = 0u;
            }
        }
    }

    FP64MUL_DEV void push1(uint32_t vz, uint32_t va, uint32_t vb) {
        if (vz & 1u) cz |= bmask;
        if constexpr (WRITE_AB) {
            if (va & 1u) ca |= bmask;
            if (vb & 1u) cb |= bmask;
        }
        bmask <<= 1;
        if (bmask == 0u) {
            commit32(cz, ca, cb);
            cz = 0u; ca = 0u; cb = 0u;
            bmask = 1u;
        }
    }

    FP64MUL_DEV void push32(uint32_t v_z, uint32_t v_a, uint32_t v_b) {
        if (bmask == 1u) {
            commit32(v_z, v_a, v_b);
        } else {
            const uint32_t k = fp64mul_ctz32(bmask);
            const uint32_t rk = 32u - k;
            commit32(cz | (v_z << k), ca | (v_a << k), cb | (v_b << k));
            cz = v_z >> rk;
            if constexpr (WRITE_AB) {
                ca = v_a >> rk;
                cb = v_b >> rk;
            }
        }
    }

    FP64MUL_DEV void push64(uint64_t vz64, uint64_t va64, uint64_t vb64) {
        push32((uint32_t)vz64, (uint32_t)va64, (uint32_t)vb64);
        push32((uint32_t)(vz64 >> 32), (uint32_t)(va64 >> 32), (uint32_t)(vb64 >> 32));
    }

    FP64MUL_DEV void push_input_bits(uint64_t val, uint32_t nbits) {
        if (nbits == 64u) {
            push64(val, val, val);
            return;
        }
        FP64MUL_NO_UNROLL
        for (uint32_t i = 0u; i < nbits; ++i) {
            uint32_t bit = (uint32_t)((val >> i) & 1ull);
            push1(bit, bit, bit);
        }
    }

    FP64MUL_DEV void flush_final(uint32_t used_cols) {
        if (bmask != 1u) {
            commit32(cz, ca, cb);
            cz = 0u; ca = 0u; cb = 0u;
            bmask = 1u;
        }
        if (quarter != 0u) {
            uint32_t z0 = 0u, z1 = 0u, z2 = 0u;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
            if constexpr (USE_SMEM_WORDS) {
                if (quarter > 0u) z0 = smem_w[SMEM_BASE + 0u][smem_tid];
                if (quarter > 1u) z1 = smem_w[SMEM_BASE + 1u][smem_tid];
                if (quarter > 2u) z2 = smem_w[SMEM_BASE + 2u][smem_tid];
                if constexpr (WRITE_AB) {
                    if (quarter > 0u) { a0 = smem_w[SMEM_BASE + 3u][smem_tid]; b0 = smem_w[SMEM_BASE + 6u][smem_tid]; }
                    if (quarter > 1u) { a1 = smem_w[SMEM_BASE + 4u][smem_tid]; b1 = smem_w[SMEM_BASE + 7u][smem_tid]; }
                    if (quarter > 2u) { a2 = smem_w[SMEM_BASE + 5u][smem_tid]; b2 = smem_w[SMEM_BASE + 8u][smem_tid]; }
                }
            } else {
                if (quarter > 0u) { z0 = wz[0]; a0 = wa[0]; b0 = wb[0]; }
                if (quarter > 1u) { z1 = wz[1]; a1 = wa[1]; b1 = wb[1]; }
                if (quarter > 2u) { z2 = wz[2]; a2 = wa[2]; b2 = wb[2]; }
            }
            store_next_col(
                (uint64_t)z0 | ((uint64_t)z1 << 32), (uint64_t)z2,
                (uint64_t)a0 | ((uint64_t)a1 << 32), (uint64_t)a2,
                (uint64_t)b0 | ((uint64_t)b1 << 32), (uint64_t)b2);
            quarter = 0u;
        }
        while (col < used_cols) {
            store_next_col(0ull, 0ull, 0ull, 0ull, 0ull, 0ull);
        }
    }
};

// Pure-register LIFO bit-column stacks (only the single active column + carry register
// exist at any point during streaming CSA reduction).
struct Fp64Col32 {
    uint32_t bits;
    uint32_t len;
    FP64MUL_DEV void clear() { bits = 0u; len = 0u; }
    FP64MUL_DEV void push(uint32_t b) { bits |= (b & 1u) << len; len += 1u; }
    FP64MUL_DEV uint32_t pop3() {
        len -= 3u;
        uint32_t v = (bits >> len) & 7u;
        bits &= (1u << len) - 1u;
        return v;
    }
    FP64MUL_DEV uint32_t at(uint32_t i) const { return (i < len) ? ((bits >> i) & 1u) : 0u; }
    FP64MUL_DEV void append32(const Fp64Col32& o) {
        if (o.len != 0u) {
            bits |= (o.bits << len);
            len += o.len;
        }
    }
};

struct Fp64Col64 {
    uint64_t bits;
    uint32_t len;
    FP64MUL_DEV void clear() { bits = 0ull; len = 0u; }
    FP64MUL_DEV void push(uint32_t b) { bits |= (uint64_t)(b & 1u) << len; len += 1u; }
    FP64MUL_DEV uint32_t pop3() {
        len -= 3u;
        uint32_t v = (uint32_t)((bits >> len) & 7ull);
        bits &= (1ull << len) - 1ull;
        return v;
    }
    FP64MUL_DEV uint32_t at(uint32_t i) const { return (i < len) ? (uint32_t)((bits >> i) & 1ull) : 0u; }
    FP64MUL_DEV void append32(const Fp64Col32& o) {
        if (o.len != 0u) {
            bits |= ((uint64_t)o.bits << len);
            len += o.len;
        }
    }
};

struct Fp64Col128 {
    uint64_t lo, hi;
    uint32_t len;
    FP64MUL_DEV void clear() { lo = 0ull; hi = 0ull; len = 0u; }
    FP64MUL_DEV void push(uint32_t b) {
        if (len < 64u) lo |= (uint64_t)(b & 1u) << len;
        else hi |= (uint64_t)(b & 1u) << (len - 64u);
        len += 1u;
    }
    FP64MUL_DEV uint32_t pop3() {
        len -= 3u;
        if (len >= 64u) {
            uint32_t s = len - 64u;
            uint32_t v = (uint32_t)((hi >> s) & 7ull);
            hi &= (1ull << s) - 1ull;
            return v;
        } else if (len <= 61u) {
            uint32_t v = (uint32_t)((lo >> len) & 7ull);
            lo &= (1ull << len) - 1ull;
            return v;
        } else {
            uint32_t lo_cnt = 64u - len;
            uint32_t v = (uint32_t)(((lo >> len) | (hi << lo_cnt)) & 7ull);
            lo &= (1ull << len) - 1ull;
            hi = 0ull;
            return v;
        }
    }
    FP64MUL_DEV uint32_t at(uint32_t i) const {
        if (i >= len) return 0u;
        return (i < 64u) ? (uint32_t)((lo >> i) & 1ull) : (uint32_t)((hi >> (i - 64u)) & 1ull);
    }
    FP64MUL_DEV void append64(const Fp64Col64& o) {
        if (o.len == 0u) return;
        if (len == 0u) {
            lo = o.bits;
        } else if (len < 64u) {
            lo |= (o.bits << len);
            hi |= (o.bits >> (64u - len));
        } else {
            hi |= (o.bits << (len - 64u));
        }
        len += o.len;
    }
};

// Bit-packed pure-register summaries of unreduced Karatsuba column states:
//   - Fp64Kcsa16State:  3 x uint32_t (12 bytes)
//   - Fp64Kcsa32State:  8 x uint32_t (32 bytes)
//   - Fp64Kcsa64State: 18 x uint32_t (72 bytes)
struct Fp64Kcsa16State {
    uint32_t c0_pack; // c0_b0 (bits 0..15) | c0_b1 (bits 16..31)
    uint32_t c2_pack; // c2_b0 (bits 0..15) | c2_b1 (bits 16..31)
    uint32_t ab_pack; // aa (0..7) | bb (8..15) | aah (16) | bbh (17)
};

struct Fp64Kcsa32State {
    uint32_t c0_b0, c0_b1;
    uint32_t c2_b0, c2_b1;
    uint32_t ab_pack; // aa (0..15) | bb (16..31)
    Fp64Kcsa16State mid; // mid.ab_pack bits 18..19 carry kcsa32 (aah, bbh)
};

struct Fp64Kcsa64State {
    uint64_t c0_b0, c0_b1;
    uint64_t c2_b0, c2_b1;
    uint32_t aa, bb;
    Fp64Kcsa32State mid; // mid.mid.ab_pack bits 20..21 carry kcsa64 (aah, bbh)
};

// Compact 2-row summary of reduced 129-column pure-CSA product (`p0` / `p1`).
struct Fp64Csa2x128 {
    uint64_t b0_lo, b0_hi;
    uint64_t b1_lo, b1_hi;

    template <typename ColT>
    FP64MUL_DEV void push_col(uint32_t col, uint32_t shift, ColT& dst) const {
        if (col < shift) return;
        const uint32_t k = col - shift;
        if (k < 64u) {
            dst.push((uint32_t)((b0_lo >> k) & 1ull));
            if ((FP64_KCSA64_H1_LO >> k) & 1ull) {
                dst.push((uint32_t)((b1_lo >> k) & 1ull));
            }
        } else if (k < 128u) {
            const uint32_t j = k - 64u;
            dst.push((uint32_t)((b0_hi >> j) & 1ull));
            if ((FP64_KCSA64_H1_HI >> j) & 1ull) {
                dst.push((uint32_t)((b1_hi >> j) & 1ull));
            }
        }
    }

    template <typename ColT>
    FP64MUL_DEV void push_negated_col(uint32_t col, ColT& dst) const {
        if (col < 64u) {
            dst.push((uint32_t)(((b0_lo >> col) & 1ull) ^ 1ull));
            if ((FP64_KCSA64_H1_LO >> col) & 1ull) {
                dst.push((uint32_t)(((b1_lo >> col) & 1ull) ^ 1ull));
            }
        } else if (col < 128u) {
            const uint32_t j = col - 64u;
            dst.push((uint32_t)(((b0_hi >> j) & 1ull) ^ 1ull));
            if ((FP64_KCSA64_H1_HI >> j) & 1ull) {
                dst.push((uint32_t)(((b1_hi >> j) & 1ull) ^ 1ull));
            }
        }
    }
};

// Reconstruct exact column push order for each Karatsuba level directly from registers.
template <typename ColT>
FP64MUL_DEV void fp64_kcsa8_push_col(uint32_t a, uint32_t b, uint32_t col, ColT& dst) {
    const uint32_t i_lo = (col > 7u) ? (col - 7u) : 0u;
    const uint32_t i_hi = (col < 7u) ? col : 7u;
    FP64MUL_NO_UNROLL
    for (uint32_t i = i_lo; i <= i_hi; ++i) {
        dst.push(((a >> i) & (b >> (col - i))) & 1u);
    }
}

template <typename ColT>
FP64MUL_DEV void fp64_kcsa16_push_col(const Fp64Kcsa16State& st, uint32_t col, ColT& dst) {
    const uint32_t c0_b0 = st.c0_pack & 0xffffu;
    const uint32_t c0_b1 = st.c0_pack >> 16;
    const uint32_t c2_b0 = st.c2_pack & 0xffffu;
    const uint32_t c2_b1 = st.c2_pack >> 16;
    const uint32_t aa = st.ab_pack & 0xffu;
    const uint32_t bb = (st.ab_pack >> 8) & 0xffu;
    const uint32_t aah = (st.ab_pack >> 16) & 1u;
    const uint32_t bbh = (st.ab_pack >> 17) & 1u;

    if (col >= 8u && col < 24u) {
        const uint32_t k = col - 8u;
        if ((FP64_KCSA8_H0 >> k) & 1u) dst.push(((c0_b0 >> k) & 1u) ^ 1u);
        if ((FP64_KCSA8_H1 >> k) & 1u) dst.push(((c0_b1 >> k) & 1u) ^ 1u);
    }
    if (col < 16u) {
        if ((FP64_KCSA8_H0 >> col) & 1u) dst.push((c0_b0 >> col) & 1u);
        if ((FP64_KCSA8_H1 >> col) & 1u) dst.push((c0_b1 >> col) & 1u);
    }
    if (col >= 16u && col < 32u) {
        const uint32_t k = col - 16u;
        if ((FP64_KCSA8_H0 >> k) & 1u) dst.push((c2_b0 >> k) & 1u);
        if ((FP64_KCSA8_H1 >> k) & 1u) dst.push((c2_b1 >> k) & 1u);
    }
    if (col >= 8u && col < 24u) {
        const uint32_t k = col - 8u;
        if ((FP64_KCSA8_H0 >> k) & 1u) dst.push(((c2_b0 >> k) & 1u) ^ 1u);
        if ((FP64_KCSA8_H1 >> k) & 1u) dst.push(((c2_b1 >> k) & 1u) ^ 1u);
    }
    if (col >= 8u && col < 24u) {
        fp64_kcsa8_push_col(aa, bb, col - 8u, dst);
    }
    if (col >= 16u && col < 24u) {
        const uint32_t k = col - 16u;
        dst.push(aah & ((bb >> k) & 1u));
        dst.push(bbh & ((aa >> k) & 1u));
    } else if (col == 24u) {
        dst.push(aah & bbh);
    }
}

template <typename ColT>
FP64MUL_DEV void fp64_kcsa32_push_col(const Fp64Kcsa32State& st, uint32_t col, ColT& dst) {
    const uint32_t aa = st.ab_pack & 0xffffu;
    const uint32_t bb = st.ab_pack >> 16;
    const uint32_t aah = (st.mid.ab_pack >> 18) & 1u;
    const uint32_t bbh = (st.mid.ab_pack >> 19) & 1u;

    if (col >= 16u && col < 48u) {
        const uint32_t k = col - 16u;
        dst.push(((st.c0_b0 >> k) & 1u) ^ 1u);
        if ((FP64_KCSA16_H1 >> k) & 1u) dst.push(((st.c0_b1 >> k) & 1u) ^ 1u);
    }
    if (col < 32u) {
        dst.push((st.c0_b0 >> col) & 1u);
        if ((FP64_KCSA16_H1 >> col) & 1u) dst.push((st.c0_b1 >> col) & 1u);
    }
    if (col >= 32u && col < 64u) {
        const uint32_t k = col - 32u;
        dst.push((st.c2_b0 >> k) & 1u);
        if ((FP64_KCSA16_H1 >> k) & 1u) dst.push((st.c2_b1 >> k) & 1u);
    }
    if (col >= 16u && col < 48u) {
        const uint32_t k = col - 16u;
        dst.push(((st.c2_b0 >> k) & 1u) ^ 1u);
        if ((FP64_KCSA16_H1 >> k) & 1u) dst.push(((st.c2_b1 >> k) & 1u) ^ 1u);
    }
    if (col >= 16u && col < 49u) {
        fp64_kcsa16_push_col(st.mid, col - 16u, dst);
    }
    if (col >= 32u && col < 48u) {
        const uint32_t k = col - 32u;
        dst.push(aah & ((bb >> k) & 1u));
        dst.push(bbh & ((aa >> k) & 1u));
    } else if (col == 48u) {
        dst.push(aah & bbh);
    }
}

template <typename ColT>
FP64MUL_DEV void fp64_kcsa64_push_col(const Fp64Kcsa64State& st, uint32_t col, ColT& dst) {
    const uint32_t aah = (st.mid.mid.ab_pack >> 20) & 1u;
    const uint32_t bbh = (st.mid.mid.ab_pack >> 21) & 1u;

    if (col >= 32u && col < 96u) {
        const uint32_t k = col - 32u;
        dst.push((uint32_t)(((st.c0_b0 >> k) & 1ull) ^ 1ull));
        if ((FP64_KCSA32_H1 >> k) & 1ull) dst.push((uint32_t)(((st.c0_b1 >> k) & 1ull) ^ 1ull));
    }
    if (col < 64u) {
        dst.push((uint32_t)((st.c0_b0 >> col) & 1ull));
        if ((FP64_KCSA32_H1 >> col) & 1ull) dst.push((uint32_t)((st.c0_b1 >> col) & 1ull));
    }
    if (col >= 64u && col < 128u) {
        const uint32_t k = col - 64u;
        dst.push((uint32_t)((st.c2_b0 >> k) & 1ull));
        if ((FP64_KCSA32_H1 >> k) & 1ull) dst.push((uint32_t)((st.c2_b1 >> k) & 1ull));
    }
    if (col >= 32u && col < 96u) {
        const uint32_t k = col - 32u;
        dst.push((uint32_t)(((st.c2_b0 >> k) & 1ull) ^ 1ull));
        if ((FP64_KCSA32_H1 >> k) & 1ull) dst.push((uint32_t)(((st.c2_b1 >> k) & 1ull) ^ 1ull));
    }
    if (col >= 32u && col < 97u) {
        fp64_kcsa32_push_col(st.mid, col - 32u, dst);
    }
    if (col >= 64u && col < 96u) {
        const uint32_t k = col - 64u;
        dst.push(aah & ((st.bb >> k) & 1u));
        dst.push(bbh & ((st.aa >> k) & 1u));
    } else if (col == 96u) {
        dst.push(aah & bbh);
    }
}

// Schedule-driven Boolean gate emitter sharing the exact gate order of tables.rs.
// Compile-time schedule selection avoids carrying three 64-bit table pointers in registers,
// and word-level schedule caching eliminates 32x/8x redundant global loads.
template <typename WordT, bool WRITE_AB, bool IS_EXT2, bool USE_SMEM_WORDS = false, uint32_t SMEM_TPB = 1u, uint32_t SMEM_BASE = 0u>
struct Fp64GateEngine {
    Fp64MulBitPacker<WordT, WRITE_AB, USE_SMEM_WORDS, SMEM_TPB, SMEM_BASE> pk;
    uint32_t maj_idx;
    uint32_t xor_idx;
    uint32_t zero_idx;
    uint32_t maj_word;
    uint32_t xor_word;

    FP64MUL_DEV void init(
        WordT* q, WordT* a, WordT* b, uint64_t nt, uint64_t r,
        uint32_t (*sw)[SMEM_TPB] = nullptr, uint32_t stid = 0u)
    {
        pk.init(q, a, b, nt, r, sw, stid);
        maj_idx = 0u;
        xor_idx = 0u;
        zero_idx = 0u;
        maj_word = 0u;
        xor_word = 0u;
    }

    FP64MUL_DEV uint32_t bxor(uint32_t x, uint32_t y) {
        uint32_t r = (x ^ y) & 1u;
        uint32_t idx = xor_idx++;
        if ((idx & 31u) == 0u) {
            const uint32_t* xtab = IS_EXT2 ? FP64_EXT2_XOR_MAT : FP64_MUL_XOR_MAT;
            xor_word = fp64mul_ldg_u32(xtab + (idx >> 5));
        }
        uint32_t emit = xor_word & 1u;
        xor_word >>= 1;
        if (emit) {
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
        if constexpr (IS_EXT2) {
            uint32_t idx = zero_idx++;
            if ((fp64mul_ldg_u32(FP64_EXT2_ZERO_SKIP + (idx >> 5)) >> (idx & 31u)) & 1u) {
                return;
            }
        }
        pk.push1(0u, 1u, e & 1u);
    }

    FP64MUL_DEV uint32_t majority(uint32_t a, uint32_t b, uint32_t c) {
        a &= 1u; b &= 1u; c &= 1u;
        uint32_t idx = maj_idx++;
        if ((idx & 7u) == 0u) {
            const uint32_t* mtab = IS_EXT2 ? FP64_EXT2_MAJ_OPS : FP64_MUL_MAJ_OPS;
            maj_word = fp64mul_ldg_u32(mtab + (idx >> 3));
        }
        uint32_t op = maj_word & 0xfu;
        maj_word >>= 4;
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

    FP64MUL_DEV void canonical_fp64(uint64_t val) {
        uint32_t carry = (uint32_t)(val & 1ull);
        FP64MUL_NO_UNROLL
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

    FP64MUL_DEV uint64_t add_with_carry_u64(uint64_t a, uint64_t b, uint32_t n, uint32_t& carry_out) {
        uint32_t carry = 0u;
        uint64_t out = 0ull;
        FP64MUL_NO_UNROLL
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

    FP64MUL_DEV uint32_t add_with_carry_u32(uint32_t a, uint32_t b, uint32_t n, uint32_t& carry_out) {
        uint32_t carry = 0u;
        uint32_t out = 0u;
        FP64MUL_NO_UNROLL
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (a >> i) & 1u;
            uint32_t bi = (b >> i) & 1u;
            uint32_t ab = bxor(ai, bi);
            uint32_t s = bxor(ab, carry);
            out |= s << i;
            carry = majority(ai, bi, carry);
        }
        carry_out = carry;
        return out;
    }

    // Reduce one LIFO column in registers, accumulating carries into `next_carry`.
    template <typename ColT, typename CarryT>
    FP64MUL_DEV void reduce_col(ColT& cur, CarryT& next_carry, bool has_next) {
        next_carry.clear();
        while (cur.len > 2u) {
            uint32_t top3 = cur.pop3();
            uint32_t x = (top3 >> 2) & 1u;
            uint32_t y = (top3 >> 1) & 1u;
            uint32_t z = top3 & 1u;
            uint32_t xy = bxor(x, y);
            cur.push(bxor(xy, z));
            uint32_t carry = majority(x, y, z);
            if (has_next) next_carry.push(carry);
            else zero(carry);
        }
    }

    // Emit all 64 partial-product AND gates of kcsa_8(a, b) in two 32-bit batches.
    // Using 4-bit nibbles with 7-bit spacing (`0x00204081u`) leaves a 3-bit zero guard
    // band between terms so byte expansion is 100% carry-free for all 256 values of `a`.
    FP64MUL_DEV void kcsa8_emit_only(uint32_t a, uint32_t b) {
        const uint32_t va_lo = (((a & 0x0fu) * 0x00204081u) & 0x01010101u) * 0xffu;
        const uint32_t va_hi = ((((a >> 4) & 0x0fu) * 0x00204081u) & 0x01010101u) * 0xffu;
        const uint32_t vb32  = (b & 0xffu) * 0x01010101u;
        pk.push32(va_lo & vb32, va_lo, vb32);
        pk.push32(va_hi & vb32, va_hi, vb32);
    }

    // Non-unrolled 3-step kcsa_16(a, b) emission returning bit-packed register summary.
    FP64MUL_DEV Fp64Kcsa16State kcsa16_emit(uint32_t a, uint32_t b) {
        const uint32_t a_lo = a & 0xffu, a_hi = (a >> 8) & 0xffu;
        const uint32_t b_lo = b & 0xffu, b_hi = (b >> 8) & 0xffu;
        uint32_t c0_pack = 0u, c2_pack = 0u;
        uint32_t aa = 0u, bb = 0u, aah = 0u, bbh = 0u;

        FP64MUL_NO_UNROLL
        for (uint32_t step = 0u; step < 3u; ++step) {
            uint32_t xa, xb;
            if (step == 0u) {
                xa = a_lo; xb = b_lo;
            } else if (step == 1u) {
                xa = a_hi; xb = b_hi;
            } else {
                aa = add_with_carry_u32(a_lo, a_hi, 8u, aah);
                bb = add_with_carry_u32(b_lo, b_hi, 8u, bbh);
                xa = aa; xb = bb;
            }
            kcsa8_emit_only(xa, xb);
            if (step < 2u) {
                Fp64Col32 carry;
                carry.clear();
                uint32_t b0 = 0u, b1 = 0u;
                FP64MUL_NO_UNROLL
                for (uint32_t col = 0u; col < 16u; ++col) {
                    Fp64Col32 cur;
                    cur.clear();
                    fp64_kcsa8_push_col(xa, xb, col, cur);
                    cur.append32(carry);
                    reduce_col(cur, carry, col + 1u < 16u);
                    if (cur.len > 0u) b0 |= (cur.at(0u) << col);
                    if (cur.len > 1u) b1 |= (cur.at(1u) << col);
                }
                const uint32_t packed = (b0 & 0xffffu) | (b1 << 16);
                if (step == 0u) c0_pack = packed;
                else c2_pack = packed;
            }
        }

        FP64MUL_NO_UNROLL
        for (uint32_t part = 0u; part < 2u; ++part) {
            const uint32_t pk_val = (part == 0u) ? c0_pack : c2_pack;
            const uint32_t b0 = pk_val & 0xffffu;
            const uint32_t b1 = pk_val >> 16;
            FP64MUL_NO_UNROLL
            for (uint32_t k = 0u; k < 16u; ++k) {
                if ((FP64_KCSA8_H0 >> k) & 1u) bxor((b0 >> k) & 1u, 1u);
                if ((FP64_KCSA8_H1 >> k) & 1u) bxor((b1 >> k) & 1u, 1u);
            }
        }
        FP64MUL_NO_UNROLL
        for (uint32_t k = 0u; k < 8u; ++k) {
            band(aah, (bb >> k) & 1u);
            band(bbh, (aa >> k) & 1u);
        }
        band(aah, bbh);

        Fp64Kcsa16State st;
        st.c0_pack = c0_pack;
        st.c2_pack = c2_pack;
        st.ab_pack = (aa & 0xffu) | ((bb & 0xffu) << 8) | (aah << 16) | (bbh << 17);
        return st;
    }

    // Non-unrolled 3-step kcsa_32(a, b) emission returning bit-packed register summary.
    FP64MUL_DEV Fp64Kcsa32State kcsa32_emit(uint32_t a, uint32_t b) {
        const uint32_t a_lo = a & 0xffffu, a_hi = a >> 16;
        const uint32_t b_lo = b & 0xffffu, b_hi = b >> 16;
        uint32_t c0_b0 = 0u, c0_b1 = 0u, c2_b0 = 0u, c2_b1 = 0u;
        uint32_t aa = 0u, bb = 0u, aah = 0u, bbh = 0u;
        Fp64Kcsa16State mid{0u, 0u, 0u};

        FP64MUL_NO_UNROLL
        for (uint32_t step = 0u; step < 3u; ++step) {
            uint32_t xa, xb;
            if (step == 0u) {
                xa = a_lo; xb = b_lo;
            } else if (step == 1u) {
                xa = a_hi; xb = b_hi;
            } else {
                aa = add_with_carry_u32(a_lo, a_hi, 16u, aah);
                bb = add_with_carry_u32(b_lo, b_hi, 16u, bbh);
                xa = aa; xb = bb;
            }
            Fp64Kcsa16State s16 = kcsa16_emit(xa, xb);
            if (step < 2u) {
                Fp64Col32 carry;
                carry.clear();
                uint32_t b0 = 0u, b1 = 0u;
                FP64MUL_NO_UNROLL
                for (uint32_t col = 0u; col < 33u; ++col) {
                    Fp64Col32 cur;
                    cur.clear();
                    fp64_kcsa16_push_col(s16, col, cur);
                    cur.append32(carry);
                    reduce_col(cur, carry, col + 1u < 33u);
                    if (col < 32u) {
                        if (cur.len > 0u) b0 |= (cur.at(0u) << col);
                        if (cur.len > 1u) b1 |= (cur.at(1u) << col);
                    }
                }
                if (step == 0u) { c0_b0 = b0; c0_b1 = b1; }
                else { c2_b0 = b0; c2_b1 = b1; }
            } else {
                mid = s16;
            }
        }

        FP64MUL_NO_UNROLL
        for (uint32_t part = 0u; part < 2u; ++part) {
            const uint32_t b0 = (part == 0u) ? c0_b0 : c2_b0;
            const uint32_t b1 = (part == 0u) ? c0_b1 : c2_b1;
            FP64MUL_NO_UNROLL
            for (uint32_t k = 0u; k < 32u; ++k) {
                bxor((b0 >> k) & 1u, 1u);
                if ((FP64_KCSA16_H1 >> k) & 1u) bxor((b1 >> k) & 1u, 1u);
            }
        }
        FP64MUL_NO_UNROLL
        for (uint32_t k = 0u; k < 16u; ++k) {
            band(aah, (bb >> k) & 1u);
            band(bbh, (aa >> k) & 1u);
        }
        band(aah, bbh);

        mid.ab_pack |= (aah << 18) | (bbh << 19);
        Fp64Kcsa32State st;
        st.c0_b0 = c0_b0;
        st.c0_b1 = c0_b1;
        st.c2_b0 = c2_b0;
        st.c2_b1 = c2_b1;
        st.ab_pack = (aa & 0xffffu) | (bb << 16);
        st.mid = mid;
        return st;
    }

    // Non-unrolled 3-step kcsa_64(a, b) emission returning bit-packed register summary.
    FP64MUL_DEV Fp64Kcsa64State kcsa64_emit(uint64_t a, uint64_t b) {
        const uint32_t a_lo = (uint32_t)a, a_hi = (uint32_t)(a >> 32);
        const uint32_t b_lo = (uint32_t)b, b_hi = (uint32_t)(b >> 32);
        uint64_t c0_b0 = 0ull, c0_b1 = 0ull, c2_b0 = 0ull, c2_b1 = 0ull;
        uint32_t aa = 0u, bb = 0u, aah = 0u, bbh = 0u;
        Fp64Kcsa32State mid{0u, 0u, 0u, 0u, 0u, {0u, 0u, 0u}};

        FP64MUL_NO_UNROLL
        for (uint32_t step = 0u; step < 3u; ++step) {
            uint32_t xa, xb;
            if (step == 0u) {
                xa = a_lo; xb = b_lo;
            } else if (step == 1u) {
                xa = a_hi; xb = b_hi;
            } else {
                aa = add_with_carry_u32(a_lo, a_hi, 32u, aah);
                bb = add_with_carry_u32(b_lo, b_hi, 32u, bbh);
                xa = aa; xb = bb;
            }
            Fp64Kcsa32State s32 = kcsa32_emit(xa, xb);
            if (step < 2u) {
                Fp64Col32 carry;
                carry.clear();
                uint64_t b0 = 0ull, b1 = 0ull;
                FP64MUL_NO_UNROLL
                for (uint32_t col = 0u; col < 65u; ++col) {
                    Fp64Col64 cur;
                    cur.clear();
                    fp64_kcsa32_push_col(s32, col, cur);
                    cur.append32(carry);
                    reduce_col(cur, carry, col + 1u < 65u);
                    if (col < 64u) {
                        if (cur.len > 0u) b0 |= (uint64_t)cur.at(0u) << col;
                        if (cur.len > 1u) b1 |= (uint64_t)cur.at(1u) << col;
                    }
                }
                if (step == 0u) { c0_b0 = b0; c0_b1 = b1; }
                else { c2_b0 = b0; c2_b1 = b1; }
            } else {
                mid = s32;
            }
        }

        FP64MUL_NO_UNROLL
        for (uint32_t part = 0u; part < 2u; ++part) {
            const uint64_t b0 = (part == 0u) ? c0_b0 : c2_b0;
            const uint64_t b1 = (part == 0u) ? c0_b1 : c2_b1;
            FP64MUL_NO_UNROLL
            for (uint32_t k = 0u; k < 64u; ++k) {
                bxor((uint32_t)((b0 >> k) & 1ull), 1u);
                if ((FP64_KCSA32_H1 >> k) & 1ull) bxor((uint32_t)((b1 >> k) & 1ull), 1u);
            }
        }
        FP64MUL_NO_UNROLL
        for (uint32_t k = 0u; k < 32u; ++k) {
            band(aah, (bb >> k) & 1u);
            band(bbh, (aa >> k) & 1u);
        }
        band(aah, bbh);

        mid.mid.ab_pack |= (aah << 20) | (bbh << 21);
        Fp64Kcsa64State st;
        st.c0_b0 = c0_b0;
        st.c0_b1 = c0_b1;
        st.c2_b0 = c2_b0;
        st.c2_b1 = c2_b1;
        st.aa = aa;
        st.bb = bb;
        st.mid = mid;
        return st;
    }

    // Pure-register kcsa_64(a, b) + csa_reduce(129) -> compact 2-row 128-bit summary.
    FP64MUL_DEV Fp64Csa2x128 kcsa64_reduced(uint64_t a, uint64_t b) {
        Fp64Kcsa64State st = kcsa64_emit(a, b);
        Fp64Col32 carry;
        carry.clear();
        Fp64Csa2x128 out{0ull, 0ull, 0ull, 0ull};
        FP64MUL_NO_UNROLL
        for (uint32_t col = 0u; col < 129u; ++col) {
            Fp64Col64 cur;
            cur.clear();
            fp64_kcsa64_push_col(st, col, cur);
            cur.append32(carry);
            reduce_col(cur, carry, col + 1u < 129u);
            if (col < 64u) {
                if (cur.len > 0u) out.b0_lo |= (uint64_t)cur.at(0u) << col;
                if (cur.len > 1u) out.b1_lo |= (uint64_t)cur.at(1u) << col;
            } else if (col < 128u) {
                const uint32_t j = col - 64u;
                if (cur.len > 0u) out.b0_hi |= (uint64_t)cur.at(0u) << j;
                if (cur.len > 1u) out.b1_hi |= (uint64_t)cur.at(1u) << j;
            }
        }
        return out;
    }

    FP64MUL_DEV void emit_p_negated(const Fp64Csa2x128& p) {
        FP64MUL_NO_UNROLL
        for (uint32_t k = 0u; k < 64u; ++k) {
            bxor((uint32_t)((p.b0_lo >> k) & 1ull), 1u);
            if ((FP64_KCSA64_H1_LO >> k) & 1ull) bxor((uint32_t)((p.b1_lo >> k) & 1ull), 1u);
        }
        FP64MUL_NO_UNROLL
        for (uint32_t k = 0u; k < 64u; ++k) {
            bxor((uint32_t)((p.b0_hi >> k) & 1ull), 1u);
            if ((FP64_KCSA64_H1_HI >> k) & 1ull) bxor((uint32_t)((p.b1_hi >> k) & 1ull), 1u);
        }
    }

    FP64MUL_DEV void emit_mul_lane(uint64_t a, uint64_t b, uint64_t c, uint64_t q) {
        FP64MUL_NO_UNROLL
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            uint64_t v = (ci == 0u) ? a : ((ci == 1u) ? b : c);
            canonical_fp64(v);
        }

        Fp64Kcsa64State ks = kcsa64_emit(a, b);
        Fp64Col32 carry_col;
        carry_col.clear();
        uint64_t r0_lo = 0ull, r0_hi = 0ull, r1_lo = 0ull, r1_hi = 0ull;
        uint32_t r0_128 = 0u, r1_128 = 0u;

        FP64MUL_NO_UNROLL
        for (uint32_t col = 0u; col < 129u; ++col) {
            Fp64Col64 cur;
            cur.clear();
            fp64_kcsa64_push_col(ks, col, cur);
            if (col < 64u) {
                if ((FP64_MUL_KCONST_LO >> col) & 1ull) cur.push(1u);
            } else if (col < 128u) {
                if ((FP64_MUL_KCONST_HI >> (col - 64u)) & 1ull) cur.push(1u);
            }
            if (col < 64u) cur.push((uint32_t)((q >> col) & 1ull));
            if (col >= 1u && col < 65u) cur.push((uint32_t)((q >> (col - 1u)) & 1ull));
            if (col >= 3u && col < 67u) cur.push((uint32_t)((q >> (col - 3u)) & 1ull));
            if (col >= 4u && col < 68u) cur.push((uint32_t)((q >> (col - 4u)) & 1ull));
            if (col >= 5u && col < 69u) cur.push((uint32_t)((q >> (col - 5u)) & 1ull));
            cur.append32(carry_col);
            reduce_col(cur, carry_col, col + 1u < 129u);
            if (col < 64u) {
                r0_lo |= (uint64_t)cur.at(0u) << col;
                r1_lo |= (uint64_t)cur.at(1u) << col;
            } else if (col < 128u) {
                const uint32_t j = col - 64u;
                r0_hi |= (uint64_t)cur.at(0u) << j;
                r1_hi |= (uint64_t)cur.at(1u) << j;
            } else {
                r0_128 = cur.at(0u);
                r1_128 = cur.at(1u);
            }
        }

        uint32_t carry = 0u;
        uint64_t sum_lo = 0ull, sum_hi = 0ull;
        FP64MUL_NO_UNROLL
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint64_t x0w = (half == 0u) ? r0_lo : r0_hi;
            const uint64_t x1w = (half == 0u) ? r1_lo : r1_hi;
            uint64_t sw = 0ull;
            FP64MUL_NO_UNROLL
            for (uint32_t i = 0u; i < 64u; ++i) {
                uint32_t x0 = (uint32_t)((x0w >> i) & 1ull);
                uint32_t x1 = (uint32_t)((x1w >> i) & 1ull);
                uint32_t ab = bxor(x0, x1);
                sw |= (uint64_t)bxor(ab, carry) << i;
                carry = majority(x0, x1, carry);
            }
            if (half == 0u) sum_lo = sw;
            else sum_hi = sw;
        }
        uint32_t s128;
        {
            uint32_t ab = bxor(r0_128, r1_128);
            s128 = bxor(ab, carry);
            carry = majority(r0_128, r1_128, carry);
        }
        zero(carry);
        zero(bxor(s128, 1u));
        FP64MUL_NO_UNROLL
        for (uint32_t i = 0u; i < 64u; ++i) {
            zero(bxor((uint32_t)((sum_lo >> i) & 1ull), (uint32_t)((c >> i) & 1ull)));
            zero(bxor((uint32_t)((sum_hi >> i) & 1ull), (uint32_t)((q >> i) & 1ull)));
        }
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

    Fp64GateEngine<WordT, WRITE_AB, false> eng;
    eng.init(q_slot, a_slot, b_slot, n_t, row);

    eng.pk.push_word_aligned(a, 0ull, a, 0ull, a, ~0ull);
    eng.pk.push_word_aligned(b, 0ull, b, 0ull, b, ~0ull);
    eng.pk.push_word_aligned(c, 0ull, c, 0ull, c, ~0ull);
    eng.pk.push_input_bits(q, 64u);
    eng.pk.push1(1u, 1u, 1u);

    eng.emit_mul_lane(a, b, c, q);
    eng.pk.flush_final(used_cols);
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

    Fp64GateEngine<WordT, WRITE_AB, false> eng;
    eng.init(q_slot, a_slot, b_slot, n_t, row);

    eng.pk.push_word_aligned(a0, 0ull, a0, 0ull, a0, ~0ull);
    eng.pk.push_word_aligned(b0, 0ull, b0, 0ull, b0, ~0ull);
    eng.pk.push_word_aligned(a1, 0ull, a1, 0ull, a1, ~0ull);
    eng.pk.push_word_aligned(b1, 0ull, b1, 0ull, b1, ~0ull);
    eng.pk.push_word_aligned(c0, 0ull, c0, 0ull, c0, ~0ull);
    eng.pk.push_word_aligned(c1, 0ull, c1, 0ull, c1, ~0ull);
    eng.pk.push_word_aligned(q0, q1, q0, q1, q0, q1);
    eng.pk.push1(1u, 1u, 1u);

    FP64MUL_NO_UNROLL
    for (uint32_t lane = 0u; lane < 2u; ++lane) {
        eng.maj_idx = 0u;
        eng.xor_idx = 0u;
        eng.zero_idx = 0u;
        uint64_t la = (lane == 0u) ? a0 : a1;
        uint64_t lb = (lane == 0u) ? b0 : b1;
        uint64_t lc = (lane == 0u) ? c0 : c1;
        uint64_t lq = (lane == 0u) ? q0 : q1;
        eng.emit_mul_lane(la, lb, lc, lq);
    }
    eng.pk.flush_final(used_cols);
}

// Helper for pushing q_lo (64b) + q_hi (hi_bits) at shift `sh` into column `col`.
template <typename ColT>
FP64MUL_DEV void fp64_push_q_shift(uint32_t col, uint32_t sh, uint64_t q_lo, uint64_t q_hi, uint32_t hi_bits, ColT& cur) {
    if (col < sh) return;
    const uint32_t k = col - sh;
    if (k < 64u) cur.push((uint32_t)((q_lo >> k) & 1ull));
    else if (k < 64u + hi_bits) cur.push((uint32_t)((q_hi >> (k - 64u)) & 1ull));
}

// Bank-conflict-free shared-memory staging for Fp64Ext2Mul cold values
// (`p0`, `p1`, `c0`, `c1`, `q0`, `q1` in `w[0..24]`, pending packer quarters
// in `w[25..33]`, and inputs `a0`, `a1`, `b0`, `b1` in `w[34..41]`), keeping
// register pressure comfortably below 128 regs across Karatsuba emission
// (`168 B/thread` = `21.0 KiB` per 128-thread block -> 4 blocks/SM).
template <uint32_t TPB>
struct Fp64Ext2Smem {
    static constexpr uint32_t PK_W_OFF = 25u;
    static constexpr uint32_t IN_A0_OFF = 34u;
    static constexpr uint32_t IN_A1_OFF = 36u;
    static constexpr uint32_t IN_B0_OFF = 38u;
    static constexpr uint32_t IN_B1_OFF = 40u;
    uint32_t w[42][TPB];

    FP64MUL_DEV void store_u64(uint32_t slot, uint32_t tid, uint64_t v) {
        w[slot][tid] = (uint32_t)v;
        w[slot + 1u][tid] = (uint32_t)(v >> 32);
    }
    FP64MUL_DEV uint64_t load_u64(uint32_t slot, uint32_t tid) const {
        return (uint64_t)w[slot][tid] | ((uint64_t)w[slot + 1u][tid] << 32);
    }
    FP64MUL_DEV void store_p(uint32_t idx, uint32_t tid, const Fp64Csa2x128& p) {
        const uint32_t base = idx * 8u;
        store_u64(base + 0u, tid, p.b0_lo);
        store_u64(base + 2u, tid, p.b0_hi);
        store_u64(base + 4u, tid, p.b1_lo);
        store_u64(base + 6u, tid, p.b1_hi);
    }
    FP64MUL_DEV Fp64Csa2x128 load_p(uint32_t idx, uint32_t tid) const {
        const uint32_t base = idx * 8u;
        Fp64Csa2x128 p;
        p.b0_lo = load_u64(base + 0u, tid);
        p.b0_hi = load_u64(base + 2u, tid);
        p.b1_lo = load_u64(base + 4u, tid);
        p.b1_hi = load_u64(base + 6u, tid);
        return p;
    }
};

// ---- 3. Fp64Ext2Mul row packer ---------------------------------------------
template <typename WordT, bool WRITE_AB, uint32_t TPB>
FP64MUL_DEV void fp64_ext2_mul_pack_row_dense_smem(
    uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    uint64_t n_t,
    uint64_t row,
    uint32_t used_cols,
    Fp64Ext2Smem<TPB>& smem,
    uint32_t tid)
{
    uint64_t q0_hi = 0ull, q0_lo = 0ull, q1_hi = 0ull, q1_lo = 0ull;
    uint64_t c0 = 0ull, c1 = 0ull;
    fp64_ext2_mul_advice(a0, a1, b0, b1, q0_hi, q0_lo, q1_hi, q1_lo, c0, c1);

    Fp64GateEngine<WordT, WRITE_AB, true, true, TPB, Fp64Ext2Smem<TPB>::PK_W_OFF> eng;
    eng.init(q_slot, a_slot, b_slot, n_t, row, smem.w, tid);

    eng.pk.push_word_aligned(a0, 0ull, a0, 0ull, a0, ~0ull);
    eng.pk.push_word_aligned(a1, 0ull, a1, 0ull, a1, ~0ull);
    eng.pk.push_word_aligned(b0, 0ull, b0, 0ull, b0, ~0ull);
    eng.pk.push_word_aligned(b1, 0ull, b1, 0ull, b1, ~0ull);
    eng.pk.push_word_aligned(c0, 0ull, c0, 0ull, c0, ~0ull);
    eng.pk.push_word_aligned(c1, 0ull, c1, 0ull, c1, ~0ull);
    eng.pk.push_input_bits(q0_lo, 64u);
    eng.pk.push_input_bits(q0_hi, 2u);
    eng.pk.push_input_bits(q1_lo, 64u);
    eng.pk.push_input_bits(q1_hi, 1u);
    eng.pk.push1(1u, 1u, 1u);

    // Stage advice and inputs in SMEM so registers stay free across kcsa64_emit.
    smem.store_u64(16u, tid, c0);
    smem.store_u64(18u, tid, c1);
    smem.store_u64(20u, tid, q0_lo);
    smem.store_u64(22u, tid, q1_lo);
    smem.w[24u][tid] = ((uint32_t)q0_hi & 0xffu) | (((uint32_t)q1_hi & 0xffu) << 8);
    smem.store_u64(Fp64Ext2Smem<TPB>::IN_A0_OFF, tid, a0);
    smem.store_u64(Fp64Ext2Smem<TPB>::IN_A1_OFF, tid, a1);
    smem.store_u64(Fp64Ext2Smem<TPB>::IN_B0_OFF, tid, b0);
    smem.store_u64(Fp64Ext2Smem<TPB>::IN_B1_OFF, tid, b1);

    FP64MUL_NO_UNROLL
    for (uint32_t ci = 0u; ci < 6u; ++ci) {
        const uint32_t slot = (ci < 4u) ? (Fp64Ext2Smem<TPB>::IN_A0_OFF + 2u * ci) : (16u + 2u * (ci - 4u));
        eng.canonical_fp64(smem.load_u64(slot, tid));
    }

    // Emit p0, p1, c0-check, and p2/c1-check using a single static kcsa64_emit body
    // across pass = 0 (p0), 1 (p1 + c0), 2 (p2 + c1) to keep I-cache and register pressure minimal.
    FP64MUL_NO_UNROLL
    for (uint32_t pass = 0u; pass < 3u; ++pass) {
        uint64_t ka, kb;
        uint32_t sa64 = 0u, sb64 = 0u;
        if (pass == 0u) {
            ka = smem.load_u64(Fp64Ext2Smem<TPB>::IN_A0_OFF, tid);
            kb = smem.load_u64(Fp64Ext2Smem<TPB>::IN_B0_OFF, tid);
        } else if (pass == 1u) {
            ka = smem.load_u64(Fp64Ext2Smem<TPB>::IN_A1_OFF, tid);
            kb = smem.load_u64(Fp64Ext2Smem<TPB>::IN_B1_OFF, tid);
        } else {
            ka = eng.add_with_carry_u64(
                smem.load_u64(Fp64Ext2Smem<TPB>::IN_A0_OFF, tid),
                smem.load_u64(Fp64Ext2Smem<TPB>::IN_A1_OFF, tid), 64u, sa64);
            kb = eng.add_with_carry_u64(
                smem.load_u64(Fp64Ext2Smem<TPB>::IN_B0_OFF, tid),
                smem.load_u64(Fp64Ext2Smem<TPB>::IN_B1_OFF, tid), 64u, sb64);
        }

        Fp64Kcsa64State ks = eng.kcsa64_emit(ka, kb);

        if (pass < 2u) {
            Fp64Col32 carry;
            carry.clear();
            Fp64Csa2x128 out{0ull, 0ull, 0ull, 0ull};
            FP64MUL_NO_UNROLL
            for (uint32_t col = 0u; col < 129u; ++col) {
                Fp64Col64 cur;
                cur.clear();
                fp64_kcsa64_push_col(ks, col, cur);
                cur.append32(carry);
                eng.reduce_col(cur, carry, col + 1u < 129u);
                if (col < 64u) {
                    if (cur.len > 0u) out.b0_lo |= (uint64_t)cur.at(0u) << col;
                    if (cur.len > 1u) out.b1_lo |= (uint64_t)cur.at(1u) << col;
                } else if (col < 128u) {
                    const uint32_t j = col - 64u;
                    if (cur.len > 0u) out.b0_hi |= (uint64_t)cur.at(0u) << j;
                    if (cur.len > 1u) out.b1_hi |= (uint64_t)cur.at(1u) << j;
                }
            }
            smem.store_p(pass, tid, out);
            if (pass == 0u) {
                continue;
            }

            // c0 reduction (131 columns, max column depth = 17 <= 32)
            const Fp64Csa2x128 p0 = smem.load_p(0u, tid);
            const Fp64Csa2x128 p1 = out;
            const uint64_t q0_lo_v = smem.load_u64(20u, tid);
            const uint64_t q0_hi_v = (uint64_t)(smem.w[24u][tid] & 0xffu);
            const uint64_t c0_v = smem.load_u64(16u, tid);

            Fp64Col32 carry_col;
            carry_col.clear();
            uint64_t r0_lo = 0ull, r0_hi = 0ull, r1_lo = 0ull, r1_hi = 0ull;
            uint32_t r0_top = 0u, r1_top = 0u;

            FP64MUL_NO_UNROLL
            for (uint32_t col = 0u; col < 131u; ++col) {
                Fp64Col32 cur;
                cur.clear();
                p0.push_col(col, 0u, cur);
                p1.push_col(col, 1u, cur);
                if (col < 64u) {
                    if ((FP64_EXT2_K0_LO >> col) & 1ull) cur.push(1u);
                } else if (col < 128u) {
                    if ((FP64_EXT2_K0_HI >> (col - 64u)) & 1ull) cur.push(1u);
                } else if (col == 128u || col == 129u) {
                    cur.push(1u);
                }
                fp64_push_q_shift(col, 0u, q0_lo_v, q0_hi_v, 2u, cur);
                fp64_push_q_shift(col, 1u, q0_lo_v, q0_hi_v, 2u, cur);
                fp64_push_q_shift(col, 3u, q0_lo_v, q0_hi_v, 2u, cur);
                fp64_push_q_shift(col, 4u, q0_lo_v, q0_hi_v, 2u, cur);
                fp64_push_q_shift(col, 5u, q0_lo_v, q0_hi_v, 2u, cur);
                cur.append32(carry_col);
                eng.reduce_col(cur, carry_col, col + 1u < 131u);
                if (col < 64u) {
                    r0_lo |= (uint64_t)cur.at(0u) << col;
                    r1_lo |= (uint64_t)cur.at(1u) << col;
                } else if (col < 128u) {
                    const uint32_t j = col - 64u;
                    r0_hi |= (uint64_t)cur.at(0u) << j;
                    r1_hi |= (uint64_t)cur.at(1u) << j;
                } else {
                    const uint32_t j = col - 128u;
                    r0_top |= cur.at(0u) << j;
                    r1_top |= cur.at(1u) << j;
                }
            }

            uint32_t add_c = 0u;
            uint64_t sum0_lo = 0ull, sum0_hi = 0ull;
            FP64MUL_NO_UNROLL
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint64_t x0w = (half == 0u) ? r0_lo : r0_hi;
                const uint64_t x1w = (half == 0u) ? r1_lo : r1_hi;
                uint64_t sw = 0ull;
                FP64MUL_NO_UNROLL
                for (uint32_t i = 0u; i < 64u; ++i) {
                    uint32_t x0 = (uint32_t)((x0w >> i) & 1ull);
                    uint32_t x1 = (uint32_t)((x1w >> i) & 1ull);
                    sw |= (uint64_t)eng.bxor(eng.bxor(x0, x1), add_c) << i;
                    add_c = eng.majority(x0, x1, add_c);
                }
                if (half == 0u) sum0_lo = sw;
                else sum0_hi = sw;
            }
            uint32_t sum0_top = 0u;
            FP64MUL_NO_UNROLL
            for (uint32_t i = 0u; i < 3u; ++i) {
                uint32_t x0 = (r0_top >> i) & 1u;
                uint32_t x1 = (r1_top >> i) & 1u;
                sum0_top |= eng.bxor(eng.bxor(x0, x1), add_c) << i;
                add_c = eng.majority(x0, x1, add_c);
            }
            eng.zero(add_c);
            eng.zero(eng.bxor((sum0_top >> 2) & 1u, 1u));
            FP64MUL_NO_UNROLL
            for (uint32_t i = 0u; i < 64u; ++i) {
                eng.zero(eng.bxor((uint32_t)((sum0_lo >> i) & 1ull), (uint32_t)((c0_v >> i) & 1ull)));
            }
            FP64MUL_NO_UNROLL
            for (uint32_t i = 0u; i < 64u; ++i) {
                eng.zero(eng.bxor((uint32_t)((sum0_hi >> i) & 1ull), (uint32_t)((q0_lo_v >> i) & 1ull)));
            }
            eng.zero(eng.bxor(sum0_top & 1u, (uint32_t)(q0_hi_v & 1ull)));
            eng.zero(eng.bxor((sum0_top >> 1) & 1u, (uint32_t)((q0_hi_v >> 1) & 1ull)));
        } else {
            // p2 cross-carry terms + negated p0, p1 + c1 reduction (132 columns, max depth 68 <= 128)
            FP64MUL_NO_UNROLL
            for (uint32_t k = 0u; k < 64u; ++k) {
                eng.band(sa64, (uint32_t)((kb >> k) & 1ull));
                eng.band(sb64, (uint32_t)((ka >> k) & 1ull));
            }
            eng.band(sa64, sb64);
            const Fp64Csa2x128 p0 = smem.load_p(0u, tid);
            const Fp64Csa2x128 p1 = smem.load_p(1u, tid);
            const uint64_t q1_lo_v = smem.load_u64(22u, tid);
            const uint64_t q1_hi_v = (uint64_t)((smem.w[24u][tid] >> 8) & 0xffu);
            const uint64_t c1_v = smem.load_u64(18u, tid);
            eng.emit_p_negated(p0);
            eng.emit_p_negated(p1);

            Fp64Col64 carry_col;
            carry_col.clear();
            uint64_t r0_lo = 0ull, r0_hi = 0ull, r1_lo = 0ull, r1_hi = 0ull;
            uint32_t r0_top = 0u, r1_top = 0u;

            FP64MUL_NO_UNROLL
            for (uint32_t col = 0u; col < 132u; ++col) {
                Fp64Col128 cur;
                cur.clear();
                if (col < 129u) fp64_kcsa64_push_col(ks, col, cur);
                if (col >= 64u && col < 128u) {
                    const uint32_t k = col - 64u;
                    cur.push(sa64 & (uint32_t)((kb >> k) & 1ull));
                    cur.push(sb64 & (uint32_t)((ka >> k) & 1ull));
                } else if (col == 128u) {
                    cur.push(sa64 & sb64);
                }
                p0.push_negated_col(col, cur);
                p1.push_negated_col(col, cur);
                if (col < 64u) {
                    if ((FP64_EXT2_K1_LO >> col) & 1ull) cur.push(1u);
                } else if (col < 128u) {
                    if ((FP64_EXT2_K1_HI >> (col - 64u)) & 1ull) cur.push(1u);
                } else if (col < 131u) {
                    if ((FP64_EXT2_K1_TOP >> (col - 128u)) & 1ull) cur.push(1u);
                }
                fp64_push_q_shift(col, 0u, q1_lo_v, q1_hi_v, 1u, cur);
                fp64_push_q_shift(col, 1u, q1_lo_v, q1_hi_v, 1u, cur);
                fp64_push_q_shift(col, 3u, q1_lo_v, q1_hi_v, 1u, cur);
                fp64_push_q_shift(col, 4u, q1_lo_v, q1_hi_v, 1u, cur);
                fp64_push_q_shift(col, 5u, q1_lo_v, q1_hi_v, 1u, cur);
                cur.append64(carry_col);
                eng.reduce_col(cur, carry_col, col + 1u < 132u);
                if (col < 64u) {
                    r0_lo |= (uint64_t)cur.at(0u) << col;
                    r1_lo |= (uint64_t)cur.at(1u) << col;
                } else if (col < 128u) {
                    const uint32_t j = col - 64u;
                    r0_hi |= (uint64_t)cur.at(0u) << j;
                    r1_hi |= (uint64_t)cur.at(1u) << j;
                } else {
                    const uint32_t j = col - 128u;
                    r0_top |= cur.at(0u) << j;
                    r1_top |= cur.at(1u) << j;
                }
            }

            uint32_t add_c = 0u;
            uint64_t sum1_lo = 0ull, sum1_hi = 0ull;
            FP64MUL_NO_UNROLL
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint64_t x0w = (half == 0u) ? r0_lo : r0_hi;
                const uint64_t x1w = (half == 0u) ? r1_lo : r1_hi;
                uint64_t sw = 0ull;
                FP64MUL_NO_UNROLL
                for (uint32_t i = 0u; i < 64u; ++i) {
                    uint32_t x0 = (uint32_t)((x0w >> i) & 1ull);
                    uint32_t x1 = (uint32_t)((x1w >> i) & 1ull);
                    sw |= (uint64_t)eng.bxor(eng.bxor(x0, x1), add_c) << i;
                    add_c = eng.majority(x0, x1, add_c);
                }
                if (half == 0u) sum1_lo = sw;
                else sum1_hi = sw;
            }
            uint32_t sum1_top = 0u;
            FP64MUL_NO_UNROLL
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint32_t x0 = (r0_top >> i) & 1u;
                uint32_t x1 = (r1_top >> i) & 1u;
                sum1_top |= eng.bxor(eng.bxor(x0, x1), add_c) << i;
                add_c = eng.majority(x0, x1, add_c);
            }
            eng.zero(add_c);
            eng.zero(eng.bxor((sum1_top >> 3) & 1u, 1u));
            eng.zero((sum1_top >> 2) & 1u);
            eng.zero((sum1_top >> 1) & 1u);
            eng.zero(eng.bxor(sum1_top & 1u, (uint32_t)(q1_hi_v & 1ull)));
            FP64MUL_NO_UNROLL
            for (uint32_t i = 0u; i < 64u; ++i) {
                eng.zero(eng.bxor((uint32_t)((sum1_lo >> i) & 1ull), (uint32_t)((c1_v >> i) & 1ull)));
                eng.zero(eng.bxor((uint32_t)((sum1_hi >> i) & 1ull), (uint32_t)((q1_lo_v >> i) & 1ull)));
            }
        }
    }
    eng.pk.flush_final(used_cols);
}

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
    Fp64Ext2Smem<1u> local_smem{};
    fp64_ext2_mul_pack_row_dense_smem<WordT, WRITE_AB, 1u>(
        a0, a1, b0, b1, q_slot, a_slot, b_slot, n_t, row, used_cols, local_smem, 0u);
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
__global__ void __launch_bounds__(128, 4) fp64_ext2_mul_pack_dense_kernel(
    const FlockFp64Ext2MulInput* __restrict__ inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot)
{
    __shared__ Fp64Ext2Smem<128u> smem;
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_t) return;
    FlockFp64Ext2MulInput in = inputs[row];
    fp64_ext2_mul_pack_row_dense_smem<WordT, WRITE_AB, 128u>(
        in.a0, in.a1, in.b0, in.b1, q_slot, a_slot, b_slot, n_t, row, used_cols, smem, threadIdx.x);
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
