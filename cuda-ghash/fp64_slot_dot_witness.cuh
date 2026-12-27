// Native compiled 2D-grid CUDA witness packer with on-GPU advice generation for
// Fp64SlotDot (356,320 gates, k_log = 19, 2,784 F128 columns).
//
// Splits each row into 15 completely independent subblocks:
//   - sb = 0:      Header (174 IO words + 4x70b quotients + one + 4x canonical_fp64)
//   - sb = 1:      mod 2^19 channel
//   - sb = 2..7:   6 Mersenne channels d  = [5, 7, 9, 11, 13, 17]
//   - sb = 8..14:  7 Fermat channels  df = [5, 6, 7, 8, 9, 11, 12]
//
// Zero-stack architecture: all dynamically indexed per-thread column buffers,
// folded weights, and 4-lane reduced 2-row states reside in a compact
// bank-conflict-free shared-memory workspace (`492 B/thread`, `15.4 KiB` per
// 32-thread warp block -> up to 6 warps/SM), with all device helpers inlined
// and non-unrolled so the kernel compiles with 0 bytes stack frame and 0
// local-memory spills while maximizing SM spread across the 15 subblocks.
// Host-compilable for C++ oracle validation.
#pragma once
#include <cstdint>
#include "union_ffi.h"

#ifndef __CUDACC__
#define FP64SD_DEV inline
#define FP64SD_RODATA static const
#define FP64SD_NO_UNROLL
#else
#define FP64SD_DEV __device__ __forceinline__
#define FP64SD_RODATA static const __device__
#define FP64SD_NO_UNROLL _Pragma("unroll 1")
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

FP64SD_DEV uint32_t fp64sd_ctz32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return (uint32_t)__ffs((int)x) - 1u;
#else
    return (uint32_t)__builtin_ctz(x);
#endif
}

FP64SD_DEV uint32_t fp64sd_brev_n(uint32_t v, uint32_t n) {
#ifdef __CUDA_ARCH__
    return __brev(v) >> (32u - n);
#else
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < n; ++i) r = (r << 1) | ((v >> i) & 1u);
    return r;
#endif
}

FP64SD_DEV uint32_t fp64sd_sub_mod(uint32_t fx, uint32_t sub, uint32_t m_val) {
    return (fx >= sub) ? (fx - sub) : (fx + m_val - sub);
}

FP64SD_DEV uint32_t fp64sd_add_mod(uint32_t fx, uint32_t add, uint32_t m_val) {
    uint32_t s = fx + add;
    return (s >= m_val) ? (s - m_val) : s;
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

// Bank-conflict-free shared-memory workspace for Fp64SlotDot (`492 B/thread`).
// Layout of `aux[36][TPB]`:
//   - All subblocks at entry: `aux[16..32]` holds advice (`q_lo[4]` = 8 u32,
//     `acc_out[4]` = 8 u32, packed `q_hi[4]` = 1 u32 at slot 32).
//   - `pow2` (`sb == 1`): `aux[0..15]` holds 4-lane reduced 2-row state (`b0, b1, h0, h1`);
//     `aux[16..32]` preserves advice through finalization.
//   - `mersenne` / `fermat` (`sb >= 2`):
//     * Folding phase: `aux[0..15]` stores `acc_in_m[4], bias_m[4], acc_out_m[4], q_m[4]`,
//       reading raw advice from `aux[16..32]`.
//     * Accumulation phase: raw advice is dead, so `aux[16..35]` stores
//       `lane_b0[4], lane_b1[4], lane_h0[4], lane_h1[4], fixed[4]`.
template <uint32_t TPB>
struct Fp64SdSmem {
    uint32_t col_lo[19][TPB];
    uint32_t col_hi[19][TPB];
    uint32_t col_len[19][TPB];
    uint32_t w_fold[30][TPB];
    uint32_t aux[36][TPB];

    static constexpr uint32_t ADV_QLO_OFF  = 16u; // 8 u32 (2 per r)
    static constexpr uint32_t ADV_ACC_OFF  = 24u; // 8 u32 (2 per r)
    static constexpr uint32_t ADV_QHI_SLOT = 32u; // 4 x 6-bit packed (byte per r)

    static constexpr uint32_t M_ACC_IN_OFF  = 0u;
    static constexpr uint32_t M_BIAS_OFF    = 4u;
    static constexpr uint32_t M_ACC_OUT_OFF = 8u;
    static constexpr uint32_t M_Q_OFF       = 12u;

    static constexpr uint32_t POW2_B0_OFF = 0u;
    static constexpr uint32_t POW2_B1_OFF = 4u;
    static constexpr uint32_t POW2_H0_OFF = 8u;
    static constexpr uint32_t POW2_H1_OFF = 12u;

    static constexpr uint32_t CRT_B0_OFF    = 16u;
    static constexpr uint32_t CRT_B1_OFF    = 20u;
    static constexpr uint32_t CRT_H0_OFF    = 24u;
    static constexpr uint32_t CRT_H1_OFF    = 28u;
    static constexpr uint32_t CRT_FIXED_OFF = 32u;

    FP64SD_DEV void store_u64(uint32_t slot, uint32_t tid, uint64_t v) {
        aux[slot][tid] = (uint32_t)v;
        aux[slot + 1u][tid] = (uint32_t)(v >> 32);
    }

    FP64SD_DEV uint64_t load_u64(uint32_t slot, uint32_t tid) const {
        return (uint64_t)aux[slot][tid] | ((uint64_t)aux[slot + 1u][tid] << 32);
    }

    FP64SD_DEV uint64_t load_q_lo(uint32_t r, uint32_t tid) const {
        return load_u64(ADV_QLO_OFF + 2u * r, tid);
    }

    FP64SD_DEV uint64_t load_q_hi(uint32_t r, uint32_t tid) const {
        return (uint64_t)((aux[ADV_QHI_SLOT][tid] >> (8u * r)) & 0xffu);
    }

    FP64SD_DEV uint64_t load_acc_out(uint32_t r, uint32_t tid) const {
        return load_u64(ADV_ACC_OFF + 2u * r, tid);
    }

    FP64SD_DEV void col_clear(uint32_t width, uint32_t tid) {
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < width; ++i) {
            col_lo[i][tid] = 0u;
            col_hi[i][tid] = 0u;
            col_len[i][tid] = 0u;
        }
    }

    FP64SD_DEV void col_push(uint32_t pos, uint32_t bit, uint32_t tid) {
        uint32_t cl = col_len[pos][tid];
        uint32_t b = bit & 1u;
        if (cl < 32u) col_lo[pos][tid] |= (b << cl);
        else col_hi[pos][tid] |= (b << (cl - 32u));
        col_len[pos][tid] = cl + 1u;
    }

    FP64SD_DEV void col_append(uint32_t pos, uint32_t bits, uint32_t nbits, uint32_t tid) {
        if (nbits == 0u) return;
        uint32_t cl = col_len[pos][tid];
        uint64_t cb = col_load(pos, tid);
        cb |= ((uint64_t)bits << cl);
        col_store(pos, cb, cl + nbits, tid);
    }

    FP64SD_DEV uint64_t col_load(uint32_t pos, uint32_t tid) const {
        return (uint64_t)col_lo[pos][tid] | ((uint64_t)col_hi[pos][tid] << 32);
    }

    FP64SD_DEV void col_store(uint32_t pos, uint64_t v, uint32_t cl, uint32_t tid) {
        col_lo[pos][tid] = (uint32_t)v;
        col_hi[pos][tid] = (uint32_t)(v >> 32);
        col_len[pos][tid] = cl;
    }

    FP64SD_DEV void pack_lane(
        uint32_t r, uint32_t width, uint32_t tid,
        uint32_t b0_off, uint32_t b1_off, uint32_t h0_off, uint32_t h1_off)
    {
        uint32_t b0 = 0u, b1 = 0u, h0 = 0u, h1 = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < width; ++i) {
            uint32_t cl = col_len[i][tid];
            uint32_t lo = col_lo[i][tid];
            if (cl > 0u) { h0 |= (1u << i); b0 |= ((lo & 1u) << i); }
            if (cl > 1u) { h1 |= (1u << i); b1 |= (((lo >> 1) & 1u) << i); }
        }
        aux[b0_off + r][tid] = b0;
        aux[b1_off + r][tid] = b1;
        aux[h0_off + r][tid] = h0;
        aux[h1_off + r][tid] = h1;
    }

    FP64SD_DEV void unpack_lane(
        uint32_t r, uint32_t width, uint32_t clear_to, uint32_t tid,
        uint32_t b0_off, uint32_t b1_off, uint32_t h0_off, uint32_t h1_off)
    {
        uint32_t b0 = aux[b0_off + r][tid];
        uint32_t b1 = aux[b1_off + r][tid];
        uint32_t h0 = aux[h0_off + r][tid];
        uint32_t h1 = aux[h1_off + r][tid];
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < width; ++i) {
            uint32_t cl = 0u;
            uint32_t lo = 0u;
            if ((h0 >> i) & 1u) { lo |= ((b0 >> i) & 1u); cl = 1u; }
            if ((h1 >> i) & 1u) { lo |= (((b1 >> i) & 1u) << 1); cl = 2u; }
            col_lo[i][tid] = lo;
            col_hi[i][tid] = 0u;
            col_len[i][tid] = cl;
        }
        FP64SD_NO_UNROLL
        for (uint32_t i = width; i < clear_to; ++i) {
            col_lo[i][tid] = 0u;
            col_hi[i][tid] = 0u;
            col_len[i][tid] = 0u;
        }
    }
};

// Exact inline 192-bit advice_with_bias writing directly into `smem`.
template <uint32_t TPB>
FP64SD_DEV void fp64_sd_compute_advice_smem(
    const FlockFp64SlotDotRow& row,
    const FlockFp64SlotDotChunk& ch,
    Fp64SdSmem<TPB>& smem,
    uint32_t tid)
{
    uint32_t q_hi_pack = 0u;
    FP64SD_NO_UNROLL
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
        FP64SD_NO_UNROLL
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
        smem.store_u64(Fp64SdSmem<TPB>::ADV_QLO_OFF + 2u * r, tid, qr_lo);
        smem.store_u64(Fp64SdSmem<TPB>::ADV_ACC_OFF + 2u * r, tid, rem);
        q_hi_pack |= (((uint32_t)(q_top + qr_hi) & 0xffu) << (8u * r));
    }
    smem.aux[Fp64SdSmem<TPB>::ADV_QHI_SLOT][tid] = q_hi_pack;
}

// Coalesced column-major subblock bit-packer: 32-bit running bitmask accumulator
// with bulk `push_bits32` support, incremental column pointers, plain 16-byte F128
// stores on interior columns, and atomicOr only on shared partial boundary columns.
template <typename WordT, bool WRITE_AB>
struct Fp64SdSubblockPacker {
    WordT* __restrict__ q_base;
    WordT* __restrict__ a_base;
    WordT* __restrict__ b_base;
    WordT* __restrict__ q_cur;
    WordT* __restrict__ a_cur;
    WordT* __restrict__ b_cur;
    uint64_t n_t;
    uint64_t row;
    uint32_t quarter;
    uint32_t bmask;
    bool first_partial;
    uint32_t cz, ca, cb;
    uint32_t wz[3];
    uint32_t wa[3];
    uint32_t wb[3];

    FP64SD_DEV void init(
        WordT* q, WordT* a, WordT* b, uint64_t nt, uint64_t r, uint32_t gate_start)
    {
        q_base = q; a_base = a; b_base = b;
        n_t = nt; row = r;
        const uint32_t col = gate_start >> 7;
        const uint32_t bit_pos = gate_start & 127u;
        const uint64_t off = (uint64_t)col * nt + r;
        q_cur = q + off;
        a_cur = WRITE_AB ? (a + off) : nullptr;
        b_cur = WRITE_AB ? (b + off) : nullptr;
        quarter = bit_pos >> 5;
        bmask = 1u << (bit_pos & 31u);
        first_partial = (bit_pos != 0u);
        cz = 0u; ca = 0u; cb = 0u;
        wz[0] = 0u; wz[1] = 0u; wz[2] = 0u;
        wa[0] = 0u; wa[1] = 0u; wa[2] = 0u;
        wb[0] = 0u; wb[1] = 0u; wb[2] = 0u;
    }

    FP64SD_DEV void store_col(
        uint32_t c,
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi) const
    {
        const uint64_t idx = (uint64_t)c * n_t + row;
        WordT tz; tz.lo = zlo; tz.hi = zhi;
        q_base[idx] = tz;
        if constexpr (WRITE_AB) {
            WordT ta; ta.lo = alo; ta.hi = ahi;
            WordT tb; tb.lo = blo; tb.hi = bhi;
            a_base[idx] = ta;
            b_base[idx] = tb;
        }
    }

    FP64SD_DEV void atomic_or_word(WordT* ptr, uint64_t lo, uint64_t hi) const {
#ifdef __CUDA_ARCH__
        if (lo != 0ull) atomicOr(reinterpret_cast<unsigned long long*>(&ptr->lo), (unsigned long long)lo);
        if (hi != 0ull) atomicOr(reinterpret_cast<unsigned long long*>(&ptr->hi), (unsigned long long)hi);
#else
        ptr->lo |= lo;
        ptr->hi |= hi;
#endif
    }

    FP64SD_DEV void commit_full_col(
        uint64_t zlo, uint64_t zhi,
        uint64_t alo, uint64_t ahi,
        uint64_t blo, uint64_t bhi)
    {
        if (first_partial) {
            atomic_or_word(q_cur, zlo, zhi);
            if constexpr (WRITE_AB) {
                atomic_or_word(a_cur, alo, ahi);
                atomic_or_word(b_cur, blo, bhi);
            }
            first_partial = false;
        } else {
            WordT tz; tz.lo = zlo; tz.hi = zhi;
            *q_cur = tz;
            if constexpr (WRITE_AB) {
                WordT ta; ta.lo = alo; ta.hi = ahi;
                WordT tb; tb.lo = blo; tb.hi = bhi;
                *a_cur = ta;
                *b_cur = tb;
            }
        }
        q_cur += n_t;
        if constexpr (WRITE_AB) {
            a_cur += n_t;
            b_cur += n_t;
        }
    }

    FP64SD_DEV void commit32(uint32_t v_z, uint32_t v_a, uint32_t v_b) {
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
            commit_full_col(zlo, zhi, alo, ahi, blo, bhi);
            wz[0] = 0u; wz[1] = 0u; wz[2] = 0u;
            wa[0] = 0u; wa[1] = 0u; wa[2] = 0u;
            wb[0] = 0u; wb[1] = 0u; wb[2] = 0u;
            quarter = 0u;
        }
    }

    FP64SD_DEV void push1(uint32_t vz, uint32_t va, uint32_t vb) {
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

    FP64SD_DEV void push_bits32(uint32_t vz, uint32_t va, uint32_t vb, uint32_t nbits) {
        const uint32_t k = fp64sd_ctz32(bmask);
        const uint32_t mask_n = (nbits == 32u) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
        vz &= mask_n;
        if constexpr (WRITE_AB) { va &= mask_n; vb &= mask_n; }
        cz |= (vz << k);
        if constexpr (WRITE_AB) { ca |= (va << k); cb |= (vb << k); }
        const uint32_t tot = k + nbits;
        if (tot < 32u) {
            bmask = 1u << tot;
        } else {
            commit32(cz, ca, cb);
            const uint32_t rem = tot - 32u;
            if (rem > 0u) {
                const uint32_t rk = 32u - k;
                cz = vz >> rk;
                if constexpr (WRITE_AB) { ca = va >> rk; cb = vb >> rk; }
                bmask = 1u << rem;
            } else {
                cz = 0u; ca = 0u; cb = 0u;
                bmask = 1u;
            }
        }
    }

    FP64SD_DEV void push_input_bits64(uint64_t val, uint32_t nbits) {
        if (nbits == 64u) {
            uint32_t lo = (uint32_t)val, hi = (uint32_t)(val >> 32);
            push_bits32(lo, lo, lo, 32u);
            push_bits32(hi, hi, hi, 32u);
            return;
        }
        uint32_t lo = (uint32_t)val;
        push_bits32(lo, lo, lo, nbits);
    }

    FP64SD_DEV void finish() {
        if (bmask == 1u && quarter == 0u) return;
        uint32_t z3 = 0u, a3 = 0u, b3 = 0u;
        if (bmask != 1u) {
            if (quarter == 0u) {
                wz[0] = cz;
                if constexpr (WRITE_AB) { wa[0] = ca; wb[0] = cb; }
            } else if (quarter == 1u) {
                wz[1] = cz;
                if constexpr (WRITE_AB) { wa[1] = ca; wb[1] = cb; }
            } else if (quarter == 2u) {
                wz[2] = cz;
                if constexpr (WRITE_AB) { wa[2] = ca; wb[2] = cb; }
            } else {
                z3 = cz;
                if constexpr (WRITE_AB) { a3 = ca; b3 = cb; }
            }
            cz = 0u; ca = 0u; cb = 0u;
            bmask = 1u;
        }
        const uint64_t zlo = (uint64_t)wz[0] | ((uint64_t)wz[1] << 32);
        const uint64_t zhi = (uint64_t)wz[2] | ((uint64_t)z3 << 32);
        atomic_or_word(q_cur, zlo, zhi);
        if constexpr (WRITE_AB) {
            const uint64_t alo = (uint64_t)wa[0] | ((uint64_t)wa[1] << 32);
            const uint64_t ahi = (uint64_t)wa[2] | ((uint64_t)a3 << 32);
            const uint64_t blo = (uint64_t)wb[0] | ((uint64_t)wb[1] << 32);
            const uint64_t bhi = (uint64_t)wb[2] | ((uint64_t)b3 << 32);
            atomic_or_word(a_cur, alo, ahi);
            atomic_or_word(b_cur, blo, bhi);
        }
        wz[0] = 0u; wz[1] = 0u; wz[2] = 0u;
        wa[0] = 0u; wa[1] = 0u; wa[2] = 0u;
        wb[0] = 0u; wb[1] = 0u; wb[2] = 0u;
        quarter = 0u;
    }
};

// Schedule-driven Boolean gate engine for Fp64SlotDot operating directly on `Fp64SdSmem`
// with word-level schedule caching (8x fewer maj loads, 32x fewer lin loads).
template <typename WordT, bool WRITE_AB, uint32_t TPB>
struct Fp64SdEngine {
    Fp64SdSubblockPacker<WordT, WRITE_AB> pk;
    Fp64SdSmem<TPB>& smem;
    uint32_t tid;
    uint32_t maj_off;
    uint32_t lin_off;
    uint32_t maj_idx;
    uint32_t lin_idx;
    uint32_t maj_word;
    uint32_t lin_word;

    FP64SD_DEV uint32_t band(uint32_t x, uint32_t y) {
        uint32_t va = x & 1u;
        uint32_t vb = y & 1u;
        uint32_t vz = va & vb;
        pk.push1(vz, va, vb);
        return vz;
    }

    FP64SD_DEV void maybe_lin(uint32_t s) {
        uint32_t idx = lin_idx++;
        if ((idx & 31u) == 0u) {
            lin_word = fp64sd_ldg_u32(FP64_SD_LIN_EMIT + lin_off + (idx >> 5));
        }
        uint32_t emit = lin_word & 1u;
        lin_word >>= 1;
        if (emit) {
            uint32_t v = s & 1u;
            pk.push1(v, v, 1u);
        }
    }

    FP64SD_DEV void zero(uint32_t e) {
        pk.push1(0u, 1u, e & 1u);
    }

    FP64SD_DEV uint32_t majority(uint32_t a, uint32_t b, uint32_t c) {
        a &= 1u; b &= 1u; c &= 1u;
        uint32_t idx = maj_idx++;
        if ((idx & 7u) == 0u) {
            maj_word = fp64sd_ldg_u32(FP64_SD_MAJ_OPS + maj_off + (idx >> 3));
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
        uint32_t xz = x ^ z;
        uint32_t yz = y ^ z;
        uint32_t prod = emit_prod ? band(xz, yz) : (xz & yz);
        return prod ^ z;
    }

    FP64SD_DEV void canonical_fp64(uint64_t val) {
        uint32_t carry = (uint32_t)(val & 1ull);
        FP64SD_NO_UNROLL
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
        FP64SD_NO_UNROLL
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
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t ai = (a >> i) & 1u;
            uint32_t bi = (b >> i) & 1u;
            out |= ((ai ^ bi ^ carry) << i);
            if (i + 1u < n) carry = majority(ai, bi, carry);
        }
        return out;
    }

    // LIFO CSA reduction on `smem.col_*` (exact non-truncating) with batched carries.
    FP64SD_DEV void csa_reduce_lifo(uint32_t width) {
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < width; ++i) {
            uint64_t cb = smem.col_load(i, tid);
            uint32_t cl = smem.col_len[i][tid];
            uint32_t carries = 0u, nc = 0u;
            while (cl > 2u) {
                cl -= 3u;
                uint32_t top3 = (uint32_t)((cb >> cl) & 7ull);
                cb &= (1ull << cl) - 1ull;
                uint32_t x = (top3 >> 2) & 1u;
                uint32_t y = (top3 >> 1) & 1u;
                uint32_t z = top3 & 1u;
                cb |= ((uint64_t)(x ^ y ^ z) << cl);
                cl += 1u;
                uint32_t carry = majority(x, y, z);
                if (i + 1u < width) { carries |= (carry << nc); nc += 1u; }
                else zero(carry);
            }
            smem.col_store(i, cb, cl, tid);
            if (nc > 0u) smem.col_append(i + 1u, carries, nc, tid);
        }
    }

    // FIFO CSA reduction on `smem.col_*` (exact non-truncating) with batched carries.
    FP64SD_DEV void csa_reduce_fifo(uint32_t width) {
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < width; ++i) {
            uint64_t cb = smem.col_load(i, tid);
            uint32_t cl = smem.col_len[i][tid];
            uint32_t carries = 0u, nc = 0u;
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
                if (i + 1u < width) { carries |= (carry << nc); nc += 1u; }
                else zero(carry);
            }
            smem.col_store(i, cb, cl, tid);
            if (nc > 0u) smem.col_append(i + 1u, carries, nc, tid);
        }
    }

    // Truncated FIFO CSA reduction on `smem.col_*` (for mod 2^19) with batched carries.
    FP64SD_DEV void csa_reduce_trunc_fifo(uint32_t width) {
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < width; ++i) {
            uint64_t cb = smem.col_load(i, tid);
            uint32_t cl = smem.col_len[i][tid];
            uint32_t carries = 0u, nc = 0u;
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
                    carries |= (majority(x, y, z) << nc);
                    nc += 1u;
                }
            }
            smem.col_store(i, cb, cl, tid);
            if (nc > 0u) smem.col_append(i + 1u, carries, nc, tid);
        }
    }

    // Cyclic Mersenne FIFO CSA reduction on `smem.col_*` (`d >= 5`) with batched carries.
    FP64SD_DEV void csa_reduce_mersenne_fifo(uint32_t d) {
        for (;;) {
            bool changed = false;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < d; ++i) {
                uint64_t cb = smem.col_load(i, tid);
                uint32_t cl = smem.col_len[i][tid];
                if (cl <= 2u) continue;
                uint32_t carries = 0u, nc = 0u;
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
                    carries |= (majority(u, v, w) << nc);
                    nc += 1u;
                }
                smem.col_store(i, cb, cl, tid);
                uint32_t nxt = (i + 1u < d) ? (i + 1u) : 0u;
                smem.col_append(nxt, carries, nc, tid);
                changed = true;
            }
            if (!changed) break;
        }
    }

    // Cyclic negated-carry Fermat FIFO CSA reduction on `smem.col_*` (`df >= 5`) with batched carries.
    FP64SD_DEV void csa_reduce_fermat_fifo(uint32_t& fixed, uint32_t df) {
        const uint32_t m_val = (1u << df) + 1u;
        for (;;) {
            bool changed = false;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < df; ++i) {
                uint64_t cb = smem.col_load(i, tid);
                uint32_t cl = smem.col_len[i][tid];
                if (cl <= 2u) continue;
                uint32_t carries = 0u, nc = 0u;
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
                    carries |= (majority(u, v, w) << nc);
                    nc += 1u;
                }
                smem.col_store(i, cb, cl, tid);
                if (i + 1u < df) {
                    smem.col_append(i + 1u, carries, nc, tid);
                } else {
                    const uint32_t neg_mask = (1u << nc) - 1u;
                    smem.col_append(0u, carries ^ neg_mask, nc, tid);
                    fixed = fp64sd_sub_mod(fixed, nc, m_val);
                }
                changed = true;
            }
            if (!changed) break;
        }
    }

    // Truncated 19-bit schoolbook multiply with bulk gate emission + __brev column fill.
    FP64SD_DEV uint32_t mul_trunc_19(uint32_t x, uint32_t y) {
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < 19u; ++i) {
            uint32_t xi = (x >> i) & 1u;
            pk.push_bits32(xi ? y : 0u, xi ? 0x7FFFFu : 0u, y, 19u - i);
        }
        const uint32_t y_rev = fp64sd_brev_n(y, 19u);
        FP64SD_NO_UNROLL
        for (uint32_t pos = 0u; pos < 19u; ++pos) {
            const uint32_t cnt = pos + 1u;
            const uint32_t col_bits = (x & (y_rev >> (18u - pos))) & ((1u << cnt) - 1u);
            smem.col_store(pos, (uint64_t)col_bits, cnt, tid);
        }
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < 19u; ++i) {
            uint64_t cb = smem.col_load(i, tid);
            uint32_t cl = smem.col_len[i][tid];
            uint32_t carries = 0u, nc = 0u;
            while (cl > 2u) {
                cl -= 3u;
                uint32_t top3 = (uint32_t)((cb >> cl) & 7ull);
                cb &= (1ull << cl) - 1ull;
                uint32_t u = (top3 >> 2) & 1u;
                uint32_t v = (top3 >> 1) & 1u;
                uint32_t w = top3 & 1u;
                cb |= ((uint64_t)(u ^ v ^ w) << cl);
                cl += 1u;
                if (i + 1u < 19u) {
                    carries |= (majority(u, v, w) << nc);
                    nc += 1u;
                }
            }
            smem.col_store(i, cb, cl, tid);
            if (nc > 0u) smem.col_append(i + 1u, carries, nc, tid);
        }
        uint32_t aa = 0u, bb = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < 19u; ++i) {
            uint32_t cl = smem.col_len[i][tid];
            uint32_t lo = smem.col_lo[i][tid];
            if (cl > 0u) aa |= ((lo & 1u) << i);
            if (cl > 1u) bb |= (((lo >> 1) & 1u) << i);
        }
        return add_trunc_u32(aa, bb, 19u);
    }

    // Fold x (x_bits <= 70) modulo Mersenne 2^d - 1 (`d <= 17`). Reuses `smem.col_*`.
    FP64SD_DEV uint32_t fold_mod_mersenne(uint64_t x_lo, uint64_t x_hi, uint32_t x_bits, uint32_t d) {
        smem.col_clear(d, tid);
        uint32_t pos = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < x_bits; ++i) {
            uint32_t bval = (i < 64u) ? (uint32_t)((x_lo >> i) & 1ull) : (uint32_t)((x_hi >> (i - 64u)) & 1ull);
            smem.col_push(pos, bval, tid);
            pos += 1u;
            if (pos == d) pos = 0u;
        }
        for (;;) {
            bool changed = false;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < d; ++i) {
                uint64_t cb = smem.col_load(i, tid);
                uint32_t cl = smem.col_len[i][tid];
                if (cl <= 2u) continue;
                uint32_t carries = 0u, nc = 0u;
                while (cl > 2u) {
                    cl -= 3u;
                    uint32_t top3 = (uint32_t)((cb >> cl) & 7ull);
                    cb &= (1ull << cl) - 1ull;
                    uint32_t u = (top3 >> 2) & 1u;
                    uint32_t v = (top3 >> 1) & 1u;
                    uint32_t w = top3 & 1u;
                    cb |= ((uint64_t)(u ^ v ^ w) << cl);
                    cl += 1u;
                    carries |= (majority(u, v, w) << nc);
                    nc += 1u;
                }
                smem.col_store(i, cb, cl, tid);
                uint32_t nxt = (i + 1u < d) ? (i + 1u) : 0u;
                smem.col_append(nxt, carries, nc, tid);
                changed = true;
            }
            if (!changed) break;
        }
        uint32_t aa = 0u, bb = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t cl = smem.col_len[i][tid];
            uint32_t lo = smem.col_lo[i][tid];
            if (cl > 0u) aa |= ((lo & 1u) << i);
            if (cl > 1u) bb |= (((lo >> 1) & 1u) << i);
        }
        uint32_t carry = 0u;
        uint32_t s = add_with_carry_u32(aa, bb, d, carry);
        uint32_t out = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t si = (s >> i) & 1u;
            uint32_t ob = si ^ carry;
            out |= (ob << i);
            if (i + 1u < d) carry = band(si, carry);
        }
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < d; ++i) maybe_lin((out >> i) & 1u);
        return out;
    }

    FP64SD_DEV uint32_t add_mod_mersenne(uint32_t x, uint32_t y, uint32_t d) {
        uint32_t carry = 0u;
        uint32_t s = add_with_carry_u32(x, y, d, carry);
        uint32_t out = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t si = (s >> i) & 1u;
            out |= ((si ^ carry) << i);
            if (i + 1u < d) carry = band(si, carry);
        }
        return out;
    }

    // Fold x (x_bits <= 70) modulo Fermat 2^df + 1 (`df <= 12`). Returns `df + 1` bits.
    // Reuses `smem.col_*`.
    FP64SD_DEV uint32_t fold_mod_fermat(uint64_t x_lo, uint64_t x_hi, uint32_t x_bits, uint32_t df) {
        const uint32_t m = (1u << df) + 1u;
        uint64_t cur_lo = x_lo;
        uint64_t cur_hi = x_hi;
        uint32_t cur_bits = x_bits;
        while (cur_bits > 2u * df) {
            uint64_t blocks = (cur_bits + df - 1u) / df;
            uint64_t max_val = blocks * ((1ull << df) - 1ull) + (uint64_t)m;
            uint32_t w = fp64sd_bit_len64(max_val);
            if (w < df + 2u) w = df + 2u;
            smem.col_clear(w, tid);
            uint32_t fixed = 0u;
            uint32_t blk = 0u, r = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < cur_bits; ++i) {
                uint32_t bval = (i < 64u) ? (uint32_t)((cur_lo >> i) & 1ull)
                                          : (uint32_t)((cur_hi >> (i - 64u)) & 1ull);
                if ((blk & 1u) == 0u) {
                    smem.col_push(r, bval, tid);
                } else {
                    smem.col_push(r, bval ^ 1u, tid);
                    fixed = fp64sd_sub_mod(fixed, 1u << r, m);
                }
                r += 1u;
                if (r == df) { r = 0u; blk += 1u; }
            }
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < w; ++i) {
                if ((fixed >> i) & 1u) smem.col_push(i, 1u, tid);
            }
            csa_reduce_lifo(w);
            uint32_t aa = 0u, bb = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < w; ++i) {
                uint32_t cl = smem.col_len[i][tid];
                uint32_t lo = smem.col_lo[i][tid];
                if (cl > 0u) aa |= ((lo & 1u) << i);
                if (cl > 1u) bb |= (((lo >> 1) & 1u) << i);
            }
            cur_lo = (uint64_t)add_trunc_u32(aa, bb, w);
            cur_hi = 0ull;
            cur_bits = w;
        }
        uint32_t not_borrow = 1u;
        uint32_t diff = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < df; ++i) {
            uint32_t a_i = (i < cur_bits) ? (uint32_t)((cur_lo >> i) & 1ull) : 0u;
            uint32_t c_i = (df + i < cur_bits) ? (uint32_t)((cur_lo >> (df + i)) & 1ull) : 0u;
            uint32_t nb = c_i ^ 1u;
            diff |= ((a_i ^ nb ^ not_borrow) << i);
            not_borrow = majority(a_i, nb, not_borrow);
        }
        uint32_t c = not_borrow ^ 1u;
        uint32_t out = 0u;
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i < df; ++i) {
            uint32_t di = (diff >> i) & 1u;
            out |= ((di ^ c) << i);
            c = band(di, c);
        }
        out |= (c << df);
        FP64SD_NO_UNROLL
        for (uint32_t i = 0u; i <= df; ++i) maybe_lin((out >> i) & 1u);
        return out;
    }
};

// Execute one subblock (`sb in [0, 15)`) for row `row_idx` using bank-conflict-free `smem`.
template <typename WordT, bool WRITE_AB, uint32_t TPB>
FP64SD_DEV void fp64_sd_pack_subblock_dense_smem(
    uint32_t sb,
    const FlockFp64SlotDotRow* __restrict__ rows,
    const FlockFp64SlotDotChunk* __restrict__ chunks,
    uint64_t n_t,
    uint64_t row_idx,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    Fp64SdSmem<TPB>& smem,
    uint32_t tid)
{
    using SmemT = Fp64SdSmem<TPB>;
    const FlockFp64SlotDotRow& row = rows[row_idx];
    const FlockFp64SlotDotChunk& ch = chunks[row.chunk];

    // Compute 192-bit advice once into `smem.aux[16..32]` for all 15 subblocks.
    fp64_sd_compute_advice_smem(row, ch, smem, tid);

    if (sb == 0u) {
        // ---- Subblock 0: Header + 4x canonical_fp64 ------------------------
        Fp64SdEngine<WordT, WRITE_AB, TPB> eng{{}, smem, tid, 0u, 0u, 0u, 0u, 0u, 0u};
        eng.pk.init(q_slot, a_slot, b_slot, n_t, row_idx, 174u * 128u);

        const uint64_t BIT63 = 1ull << 63;
        const uint64_t MASK76_HI = 0xFFFull;

        FP64SD_NO_UNROLL
        for (uint32_t wi = 0u; wi < 15u; ++wi) {
            uint64_t lo = row.w[2u * wi], hi = row.w[2u * wi + 1u];
            eng.pk.store_col(wi, lo, hi, lo, hi, lo, hi);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            FP64SD_NO_UNROLL
            for (uint32_t k = 0u; k < 30u; ++k) {
                FlockF128 v = ch.wgt_crt[r][k];
                uint64_t zhi = v.hi & ~BIT63;
                eng.pk.store_col(15u + r * 30u + k, v.lo, zhi, v.lo, zhi, v.lo, zhi | BIT63);
            }
        }
        FP64SD_NO_UNROLL
        for (uint32_t k = 0u; k < 30u; ++k) {
            FlockF128 v = ch.wgt_mod29[k];
            uint64_t zhi = v.hi & MASK76_HI;
            eng.pk.store_col(135u + k, v.lo, zhi, v.lo, zhi, v.lo, zhi | ~MASK76_HI);
        }
        eng.pk.store_col(165u, row.acc_in[0], row.acc_in[1], row.acc_in[0], row.acc_in[1], row.acc_in[0], row.acc_in[1]);
        eng.pk.store_col(166u, row.acc_in[2], row.acc_in[3], row.acc_in[2], row.acc_in[3], row.acc_in[2], row.acc_in[3]);
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            FlockF128 v = ch.bias_crt[r];
            uint64_t zhi = v.hi & ~BIT63;
            eng.pk.store_col(167u + r, v.lo, zhi, v.lo, zhi, v.lo, zhi | BIT63);
        }
        {
            FlockF128 v = ch.bias_mod29;
            uint64_t zhi = v.hi & MASK76_HI;
            eng.pk.store_col(171u, v.lo, zhi, v.lo, zhi, v.lo, zhi | ~MASK76_HI);
        }
        uint64_t ao0 = smem.load_acc_out(0u, tid), ao1 = smem.load_acc_out(1u, tid);
        uint64_t ao2 = smem.load_acc_out(2u, tid), ao3 = smem.load_acc_out(3u, tid);
        eng.pk.store_col(172u, ao0, ao1, ao0, ao1, ao0, ao1);
        eng.pk.store_col(173u, ao2, ao3, ao2, ao3, ao2, ao3);

        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            eng.pk.push_input_bits64(smem.load_q_lo(r, tid), 64u);
            eng.pk.push_input_bits64(smem.load_q_hi(r, tid), 6u);
        }
        eng.pk.push1(1u, 1u, 1u);
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            eng.canonical_fp64(smem.load_acc_out(r, tid));
        }
        eng.pk.finish();
        return;
    }

    if (sb == 1u) {
        // ---- Subblock 1: mod 2^19 channel ----------------------------------
        Fp64SdEngine<WordT, WRITE_AB, TPB> eng{
            {}, smem, tid,
            fp64sd_ldg_u32(FP64_SD_CH_MAJ_OFF + 0u),
            fp64sd_ldg_u32(FP64_SD_CH_LIN_OFF + 0u),
            0u, 0u, 0u, 0u};
        eng.pk.init(q_slot, a_slot, b_slot, n_t, row_idx, fp64sd_ldg_u32(FP64_SD_SB_START + 1u));

        constexpr uint32_t D0 = 19u;
        constexpr uint32_t MASK0 = (1u << D0) - 1u;
        constexpr uint32_t P_MOD0 = (uint32_t)(FP64_SD_MODULUS_U64 & MASK0);

        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::POW2_B0_OFF + r][tid] = (uint32_t)(row.acc_in[r] & MASK0);
            smem.aux[SmemT::POW2_B1_OFF + r][tid] = 0u;
            smem.aux[SmemT::POW2_H0_OFF + r][tid] = MASK0;
            smem.aux[SmemT::POW2_H1_OFF + r][tid] = 0u;
        }

        FP64SD_NO_UNROLL
        for (uint32_t m = 0u; m < 15u; ++m) {
            uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
            uint32_t wk0 = (uint32_t)(row.w[k0] & MASK0);
            uint32_t wk1 = (uint32_t)(row.w[k1] & MASK0);
            uint32_t w_prod = eng.mul_trunc_19(wk0, wk1);
            FP64SD_NO_UNROLL
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t wgt_k1 = fp64sd_extract_bits(ch.wgt_mod29[k1], r * D0, D0);
                uint32_t wgt_k0 = fp64sd_extract_bits(ch.wgt_mod29[k0], r * D0, D0);
                uint32_t s0 = eng.add_trunc_u32(wk0, wgt_k1, D0);
                uint32_t s1 = eng.add_trunc_u32(wk1, wgt_k0, D0);
                smem.unpack_lane(r, D0, D0, tid,
                    SmemT::POW2_B0_OFF, SmemT::POW2_B1_OFF, SmemT::POW2_H0_OFF, SmemT::POW2_H1_OFF);
                FP64SD_NO_UNROLL
                for (uint32_t i = 0u; i < D0; ++i) {
                    uint32_t si = (s0 >> i) & 1u;
                    eng.pk.push_bits32(si ? s1 : 0u, si ? MASK0 : 0u, s1, D0 - i);
                }
                const uint32_t s1_rev = fp64sd_brev_n(s1, D0);
                FP64SD_NO_UNROLL
                for (uint32_t pos = 0u; pos < D0; ++pos) {
                    const uint32_t cnt = pos + 1u;
                    const uint32_t col_bits = (s0 & (s1_rev >> (D0 - 1u - pos))) & ((1u << cnt) - 1u);
                    smem.col_append(pos, col_bits, cnt, tid);
                }
                FP64SD_NO_UNROLL
                for (uint32_t b = 0u; b < D0; ++b) smem.col_push(b, ((w_prod >> b) & 1u) ^ 1u, tid);
                smem.col_push(0u, 1u, tid);
                eng.csa_reduce_trunc_fifo(D0);
                smem.pack_lane(r, D0, tid,
                    SmemT::POW2_B0_OFF, SmemT::POW2_B1_OFF, SmemT::POW2_H0_OFF, SmemT::POW2_H1_OFF);
            }
        }

        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.unpack_lane(r, D0, D0, tid,
                SmemT::POW2_B0_OFF, SmemT::POW2_B1_OFF, SmemT::POW2_H0_OFF, SmemT::POW2_H1_OFF);
            uint32_t fixed = 0u;
            uint32_t bias_r = fp64sd_extract_bits(ch.bias_mod29, r * D0, D0);
            uint32_t ao_r = (uint32_t)(smem.load_acc_out(r, tid) & MASK0);
            uint32_t qr = (uint32_t)(smem.load_q_lo(r, tid) & MASK0);
            FP64SD_NO_UNROLL
            for (uint32_t b = 0u; b < D0; ++b) {
                smem.col_push(b, ((ao_r >> b) & 1u) ^ 1u, tid);
                fixed = (fixed + (1u << D0) - (1u << b)) & MASK0;
                smem.col_push(b, ((bias_r >> b) & 1u) ^ 1u, tid);
                fixed = (fixed + (1u << D0) - (1u << b)) & MASK0;
            }
            FP64SD_NO_UNROLL
            for (uint32_t s = 0u; s < D0; ++s) {
                if ((P_MOD0 >> s) & 1u) {
                    FP64SD_NO_UNROLL
                    for (uint32_t k = 0u; k < D0 - s; ++k) {
                        smem.col_push(s + k, ((qr >> k) & 1u) ^ 1u, tid);
                        fixed = (fixed + (1u << D0) - (1u << (s + k))) & MASK0;
                    }
                }
            }
            FP64SD_NO_UNROLL
            for (uint32_t b = 0u; b < D0; ++b) {
                if ((fixed >> b) & 1u) smem.col_push(b, 1u, tid);
            }
            eng.csa_reduce_trunc_fifo(D0);
            uint32_t aa = 0u, bb = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < D0; ++i) {
                uint32_t cl = smem.col_len[i][tid];
                uint32_t lo = smem.col_lo[i][tid];
                if (cl > 0u) aa |= ((lo & 1u) << i);
                if (cl > 1u) bb |= (((lo >> 1) & 1u) << i);
            }
            uint32_t s = eng.add_trunc_u32(aa, bb, D0);
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < D0; ++i) eng.zero((s >> i) & 1u);
        }
        eng.pk.finish();
        return;
    }

    if (sb <= 7u) {
        // ---- Subblocks 2..7: Mersenne channels d = [5, 7, 9, 11, 13, 17] ---
        const uint32_t mi = sb - 2u;
        const uint32_t d = fp64sd_ldg_u32(FP64_SD_MERS_D + mi);
        const uint32_t bit_off = fp64sd_ldg_u32(FP64_SD_MERS_OFF + mi);
        const uint32_t m_val = (1u << d) - 1u;
        const uint32_t p_m = (uint32_t)(FP64_SD_MODULUS_U64 % (uint64_t)m_val);

        Fp64SdEngine<WordT, WRITE_AB, TPB> eng{
            {}, smem, tid,
            fp64sd_ldg_u32(FP64_SD_CH_MAJ_OFF + 1u + mi),
            fp64sd_ldg_u32(FP64_SD_CH_LIN_OFF + 1u + mi),
            0u, 0u, 0u, 0u};
        eng.pk.init(q_slot, a_slot, b_slot, n_t, row_idx, fp64sd_ldg_u32(FP64_SD_SB_START + 2u + mi));

        FP64SD_NO_UNROLL
        for (uint32_t k = 0u; k < 30u; ++k) {
            smem.w_fold[k][tid] = eng.fold_mod_mersenne(row.w[k], 0ull, 64u, d);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_ACC_IN_OFF + r][tid] = eng.fold_mod_mersenne(row.acc_in[r], 0ull, 64u, d);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_BIAS_OFF + r][tid] = fp64sd_extract_bits(ch.bias_crt[r], bit_off, d);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_ACC_OUT_OFF + r][tid] = eng.fold_mod_mersenne(smem.load_acc_out(r, tid), 0ull, 64u, d);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_Q_OFF + r][tid] = eng.fold_mod_mersenne(smem.load_q_lo(r, tid), smem.load_q_hi(r, tid), 70u, d);
        }

        // Advice slots `aux[16..32]` are now dead and reused for `lane_b0..h1 + fixed`.
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::CRT_FIXED_OFF + r][tid] = 0u;
        }

        FP64SD_NO_UNROLL
        for (uint32_t m = 0u; m < 15u; ++m) {
            uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
            uint32_t wk0 = smem.w_fold[k0][tid];
            uint32_t wk1 = smem.w_fold[k1][tid];
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < d; ++i) {
                uint32_t wi = (wk0 >> i) & 1u;
                eng.pk.push_bits32(wi ? wk1 : 0u, wi ? m_val : 0u, wk1, d);
            }
            const uint64_t wk1_rev = (uint64_t)fp64sd_brev_n(wk1, d);
            const uint64_t wk1_rev2 = wk1_rev | (wk1_rev << d);
            FP64SD_NO_UNROLL
            for (uint32_t pos = 0u; pos < d; ++pos) {
                const uint32_t col_bits = wk0 & (uint32_t)((wk1_rev2 >> (d - 1u - pos)) & (uint64_t)m_val);
                smem.col_store(pos, (uint64_t)col_bits, d, tid);
            }
            eng.csa_reduce_mersenne_fifo(d);
            uint32_t wp0 = 0u, wp1 = 0u, wp0_has = 0u, wp1_has = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < d; ++i) {
                uint32_t cl = smem.col_len[i][tid];
                uint32_t lo = smem.col_lo[i][tid];
                if (cl > 0u) { wp0_has |= (1u << i); wp0 |= ((lo & 1u) << i); }
                if (cl > 1u) { wp1_has |= (1u << i); wp1 |= (((lo >> 1) & 1u) << i); }
            }
            FP64SD_NO_UNROLL
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t wgt_k1 = fp64sd_extract_bits(ch.wgt_crt[r][k1], bit_off, d);
                uint32_t wgt_k0 = fp64sd_extract_bits(ch.wgt_crt[r][k0], bit_off, d);
                uint32_t s0 = eng.add_mod_mersenne(wk0, wgt_k1, d);
                uint32_t s1 = eng.add_mod_mersenne(wk1, wgt_k0, d);

                uint32_t fx = smem.aux[SmemT::CRT_FIXED_OFF + r][tid];
                if (m == 0u) {
                    smem.col_clear(d, tid);
                    uint32_t aim = smem.aux[SmemT::M_ACC_IN_OFF + r][tid];
                    uint32_t bm  = smem.aux[SmemT::M_BIAS_OFF + r][tid];
                    uint32_t aom = smem.aux[SmemT::M_ACC_OUT_OFF + r][tid];
                    FP64SD_NO_UNROLL
                    for (uint32_t b = 0u; b < d; ++b) {
                        uint32_t b3 = ((aim >> b) & 1u) | ((((bm >> b) & 1u) ^ 1u) << 1) | ((((aom >> b) & 1u) ^ 1u) << 2);
                        smem.col_store(b, (uint64_t)b3, 3u, tid);
                    }
                    // Subtracting 2 * sum_{b=0..d-1} 2^b = 2 * (2^d - 1) === 0 (mod m_val).
                } else {
                    smem.unpack_lane(r, d, d, tid,
                        SmemT::CRT_B0_OFF, SmemT::CRT_B1_OFF, SmemT::CRT_H0_OFF, SmemT::CRT_H1_OFF);
                }

                FP64SD_NO_UNROLL
                for (uint32_t i = 0u; i < d; ++i) {
                    uint32_t si = (s0 >> i) & 1u;
                    eng.pk.push_bits32(si ? s1 : 0u, si ? m_val : 0u, s1, d);
                }
                const uint64_t s1_rev = (uint64_t)fp64sd_brev_n(s1, d);
                const uint64_t s1_rev2 = s1_rev | (s1_rev << d);
                FP64SD_NO_UNROLL
                for (uint32_t pos = 0u; pos < d; ++pos) {
                    uint32_t col_bits = s0 & (uint32_t)((s1_rev2 >> (d - 1u - pos)) & (uint64_t)m_val);
                    uint32_t nbits = d;
                    if ((wp0_has >> pos) & 1u) {
                        col_bits |= ((((wp0 >> pos) & 1u) ^ 1u) << nbits);
                        nbits += 1u;
                        fx = fp64sd_sub_mod(fx, 1u << pos, m_val);
                    }
                    if ((wp1_has >> pos) & 1u) {
                        col_bits |= ((((wp1 >> pos) & 1u) ^ 1u) << nbits);
                        nbits += 1u;
                        fx = fp64sd_sub_mod(fx, 1u << pos, m_val);
                    }
                    smem.col_append(pos, col_bits, nbits, tid);
                }
                eng.csa_reduce_mersenne_fifo(d);
                smem.pack_lane(r, d, tid,
                    SmemT::CRT_B0_OFF, SmemT::CRT_B1_OFF, SmemT::CRT_H0_OFF, SmemT::CRT_H1_OFF);
                smem.aux[SmemT::CRT_FIXED_OFF + r][tid] = fx;
            }
        }

        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.unpack_lane(r, d, d, tid,
                SmemT::CRT_B0_OFF, SmemT::CRT_B1_OFF, SmemT::CRT_H0_OFF, SmemT::CRT_H1_OFF);
            uint32_t fx = smem.aux[SmemT::CRT_FIXED_OFF + r][tid];
            uint32_t qmr = smem.aux[SmemT::M_Q_OFF + r][tid];
            FP64SD_NO_UNROLL
            for (uint32_t s = 0u; s < d; ++s) {
                if ((p_m >> s) & 1u) {
                    FP64SD_NO_UNROLL
                    for (uint32_t k = 0u; k < d; ++k) {
                        uint32_t pos = (s + k < d) ? (s + k) : (s + k - d);
                        smem.col_push(pos, ((qmr >> k) & 1u) ^ 1u, tid);
                        fx = fp64sd_sub_mod(fx, 1u << pos, m_val);
                    }
                }
            }
            FP64SD_NO_UNROLL
            for (uint32_t b = 0u; b < d; ++b) {
                if ((fx >> b) & 1u) smem.col_push(b, 1u, tid);
            }
            eng.csa_reduce_mersenne_fifo(d);
            uint32_t aa = 0u, bb = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < d; ++i) {
                uint32_t cl = smem.col_len[i][tid];
                uint32_t lo = smem.col_lo[i][tid];
                if (cl > 0u) aa |= ((lo & 1u) << i);
                if (cl > 1u) bb |= (((lo >> 1) & 1u) << i);
            }
            uint32_t carry = 0u;
            uint32_t s = eng.add_with_carry_u32(aa, bb, d, carry);
            uint32_t v = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < d; ++i) {
                uint32_t si = (s >> i) & 1u;
                v |= ((si ^ carry) << i);
                if (i + 1u < d) carry = eng.band(si, carry);
            }
            uint32_t v0 = v & 1u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 1u; i < d; ++i) eng.zero(((v >> i) & 1u) ^ v0);
        }
        eng.pk.finish();
        return;
    }

    // ---- Subblocks 8..14: Fermat channels df = [5, 6, 7, 8, 9, 11, 12] -----
    {
        const uint32_t fi = sb - 8u;
        const uint32_t df = fp64sd_ldg_u32(FP64_SD_FERM_D + fi);
        const uint32_t bit_off = fp64sd_ldg_u32(FP64_SD_FERM_OFF + fi);
        const uint32_t m_val = (1u << df) + 1u;
        const uint32_t p_m = (uint32_t)(FP64_SD_MODULUS_U64 % (uint64_t)m_val);

        Fp64SdEngine<WordT, WRITE_AB, TPB> eng{
            {}, smem, tid,
            fp64sd_ldg_u32(FP64_SD_CH_MAJ_OFF + 7u + fi),
            fp64sd_ldg_u32(FP64_SD_CH_LIN_OFF + 7u + fi),
            0u, 0u, 0u, 0u};
        eng.pk.init(q_slot, a_slot, b_slot, n_t, row_idx, fp64sd_ldg_u32(FP64_SD_SB_START + 8u + fi));

        FP64SD_NO_UNROLL
        for (uint32_t k = 0u; k < 30u; ++k) {
            smem.w_fold[k][tid] = eng.fold_mod_fermat(row.w[k], 0ull, 64u, df);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_ACC_IN_OFF + r][tid] = eng.fold_mod_fermat(row.acc_in[r], 0ull, 64u, df);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_BIAS_OFF + r][tid] = fp64sd_extract_bits(ch.bias_crt[r], bit_off, df + 1u);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_ACC_OUT_OFF + r][tid] = eng.fold_mod_fermat(smem.load_acc_out(r, tid), 0ull, 64u, df);
        }
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::M_Q_OFF + r][tid] = eng.fold_mod_fermat(smem.load_q_lo(r, tid), smem.load_q_hi(r, tid), 70u, df);
        }

        // Advice slots `aux[16..32]` are now dead and reused for `lane_b0..h1 + fixed`.
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.aux[SmemT::CRT_FIXED_OFF + r][tid] = 0u;
        }

        const uint32_t full_mask_df1 = (1u << (df + 1u)) - 1u;
        const uint32_t mask_df = (1u << df) - 1u;
        auto push_pos_f = [&](uint32_t& fx, uint32_t x, uint32_t nb) {
            FP64SD_NO_UNROLL
            for (uint32_t bit = 0u; bit < nb; ++bit) {
                uint32_t bval = (x >> bit) & 1u;
                if (bit < df) smem.col_push(bit, bval, tid);
                else { smem.col_push(0u, bval ^ 1u, tid); fx = fp64sd_sub_mod(fx, 1u, m_val); }
            }
        };
        auto push_neg_f_masked = [&](uint32_t& fx, uint32_t x, uint32_t mask, uint32_t nb) {
            FP64SD_NO_UNROLL
            for (uint32_t bit = 0u; bit < nb; ++bit) {
                if (((mask >> bit) & 1u) == 0u) continue;
                uint32_t bval = (x >> bit) & 1u;
                if (bit < df) {
                    smem.col_push(bit, bval ^ 1u, tid);
                    fx = fp64sd_sub_mod(fx, 1u << bit, m_val);
                } else {
                    smem.col_push(0u, bval, tid);
                }
            }
        };
        auto push_mul_f = [&](uint32_t& fx, uint32_t x, uint32_t y) {
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i <= df; ++i) {
                uint32_t xi = (x >> i) & 1u;
                eng.pk.push_bits32(xi ? y : 0u, xi ? full_mask_df1 : 0u, y, df + 1u);
            }
            const uint32_t y_rev = fp64sd_brev_n(y, df + 1u);
            {
                const uint32_t b0 = (x & y) & 1u;
                const uint32_t neg_bits = ((x & y_rev) ^ full_mask_df1) & full_mask_df1;
                const uint32_t b_last = ((x >> df) & (y >> df)) & 1u;
                const uint32_t col0 = b0 | (neg_bits << 1) | (b_last << (df + 2u));
                smem.col_append(0u, col0, df + 3u, tid);
                fx = fp64sd_sub_mod(fx, df + 1u, m_val);
            }
            FP64SD_NO_UNROLL
            for (uint32_t pos = 1u; pos < df; ++pos) {
                const uint32_t pos_cnt = pos + 1u;
                const uint32_t neg_cnt = df - pos + 1u;
                const uint32_t pos_bits = (x & (y_rev >> (df - pos))) & ((1u << pos_cnt) - 1u);
                const uint32_t neg_mask = (1u << neg_cnt) - 1u;
                const uint32_t neg_bits = (((x >> pos) & y_rev) ^ neg_mask) & neg_mask;
                smem.col_append(pos, pos_bits | (neg_bits << pos_cnt), df + 2u, tid);
                const uint32_t sub = neg_cnt << pos;
                const uint32_t sub_lo = sub & mask_df;
                const uint32_t sub_hi = sub >> df;
                fx = fp64sd_sub_mod(fp64sd_add_mod(fx, sub_hi, m_val), sub_lo, m_val);
            }
        };

        FP64SD_NO_UNROLL
        for (uint32_t m = 0u; m < 15u; ++m) {
            uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
            uint32_t wk0 = smem.w_fold[k0][tid];
            uint32_t wk1 = smem.w_fold[k1][tid];
            smem.col_clear(df, tid);
            uint32_t wp_fix = 0u;
            push_mul_f(wp_fix, wk0, wk1);
            eng.csa_reduce_fermat_fifo(wp_fix, df);
            uint32_t wp0 = 0u, wp1 = 0u, wp0_has = 0u, wp1_has = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < df; ++i) {
                uint32_t cl = smem.col_len[i][tid];
                uint32_t lo = smem.col_lo[i][tid];
                if (cl > 0u) { wp0_has |= (1u << i); wp0 |= ((lo & 1u) << i); }
                if (cl > 1u) { wp1_has |= (1u << i); wp1 |= (((lo >> 1) & 1u) << i); }
            }
            uint32_t neg_wp_fix = (wp_fix == 0u) ? 0u : (m_val - wp_fix);
            FP64SD_NO_UNROLL
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t wgt_k1 = fp64sd_extract_bits(ch.wgt_crt[r][k1], bit_off, df + 1u);
                uint32_t wgt_k0 = fp64sd_extract_bits(ch.wgt_crt[r][k0], bit_off, df + 1u);
                uint32_t c0 = 0u, c1 = 0u;
                uint32_t s0_raw = eng.add_with_carry_u32(wk0, wgt_k1, df + 1u, c0);
                uint32_t s0 = (s0_raw & mask_df) ^ (c0 ? mask_df : 0u);
                s0 |= (((s0_raw >> df) & 1u) << df);
                uint32_t s1_raw = eng.add_with_carry_u32(wk1, wgt_k0, df + 1u, c1);
                uint32_t s1 = (s1_raw & mask_df) ^ (c1 ? mask_df : 0u);
                s1 |= (((s1_raw >> df) & 1u) << df);

                uint32_t fx = smem.aux[SmemT::CRT_FIXED_OFF + r][tid];
                if (m == 0u) {
                    smem.col_clear(df, tid);
                    push_pos_f(fx, smem.aux[SmemT::M_ACC_IN_OFF + r][tid], df + 1u);
                    push_neg_f_masked(fx, smem.aux[SmemT::M_BIAS_OFF + r][tid], full_mask_df1, df + 1u);
                    push_neg_f_masked(fx, smem.aux[SmemT::M_ACC_OUT_OFF + r][tid], full_mask_df1, df + 1u);
                } else {
                    smem.unpack_lane(r, df, df, tid,
                        SmemT::CRT_B0_OFF, SmemT::CRT_B1_OFF, SmemT::CRT_H0_OFF, SmemT::CRT_H1_OFF);
                }

                push_mul_f(fx, s0, s1);
                push_neg_f_masked(fx, wp0, wp0_has, df);
                push_neg_f_masked(fx, wp1, wp1_has, df);
                fx = fp64sd_add_mod(fx, neg_wp_fix, m_val);
                eng.csa_reduce_fermat_fifo(fx, df);
                smem.pack_lane(r, df, tid,
                    SmemT::CRT_B0_OFF, SmemT::CRT_B1_OFF, SmemT::CRT_H0_OFF, SmemT::CRT_H1_OFF);
                smem.aux[SmemT::CRT_FIXED_OFF + r][tid] = fx;
            }
        }

        const uint32_t wide_w = df + 3u;
        FP64SD_NO_UNROLL
        for (uint32_t r = 0u; r < 4u; ++r) {
            smem.unpack_lane(r, df, wide_w, tid,
                SmemT::CRT_B0_OFF, SmemT::CRT_B1_OFF, SmemT::CRT_H0_OFF, SmemT::CRT_H1_OFF);
            uint32_t fx = smem.aux[SmemT::CRT_FIXED_OFF + r][tid];
            uint32_t qfr = smem.aux[SmemT::M_Q_OFF + r][tid];
            FP64SD_NO_UNROLL
            for (uint32_t s = 0u; s <= df; ++s) {
                if ((p_m >> s) & 1u) {
                    FP64SD_NO_UNROLL
                    for (uint32_t k = 0u; k <= df; ++k) {
                        uint32_t idx = s + k;
                        uint32_t blk, pos;
                        if (idx < df) { blk = 0u; pos = idx; }
                        else if (idx < 2u * df) { blk = 1u; pos = idx - df; }
                        else { blk = 2u; pos = 0u; }
                        uint32_t qbit = (qfr >> k) & 1u;
                        if (blk & 1u) {
                            smem.col_push(pos, qbit, tid);
                        } else {
                            smem.col_push(pos, qbit ^ 1u, tid);
                            fx = fp64sd_sub_mod(fx, 1u << pos, m_val);
                        }
                    }
                }
            }
            eng.csa_reduce_fermat_fifo(fx, df);
            FP64SD_NO_UNROLL
            for (uint32_t b = 0u; b <= df; ++b) {
                if ((fx >> b) & 1u) smem.col_push(b, 1u, tid);
            }
            eng.csa_reduce_fifo(wide_w);
            uint32_t aa = 0u, bb = 0u;
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i < wide_w; ++i) {
                uint32_t cl = smem.col_len[i][tid];
                uint32_t lo = smem.col_lo[i][tid];
                if (cl > 0u) aa |= ((lo & 1u) << i);
                if (cl > 1u) bb |= (((lo >> 1) & 1u) << i);
            }
            uint32_t s = eng.add_trunc_u32(aa, bb, wide_w);
            uint32_t rem = eng.fold_mod_fermat((uint64_t)s, 0ull, wide_w, df);
            FP64SD_NO_UNROLL
            for (uint32_t i = 0u; i <= df; ++i) eng.zero((rem >> i) & 1u);
        }
        eng.pk.finish();
    }
}

// Host-callable overload preserving the original signature for C++ oracle validation.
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
    Fp64SdSmem<1u> local_smem{};
    fp64_sd_pack_subblock_dense_smem<WordT, WRITE_AB, 1u>(
        sb, rows, chunks, n_t, row_idx, q_slot, a_slot, b_slot, local_smem, 0u);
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
    __shared__ Fp64SdSmem<32u> smem;
    uint64_t row = (uint64_t)blockIdx.x * 32ull + threadIdx.x;
    if (row >= n_t) return;
    fp64_sd_pack_subblock_dense_smem<WordT, WRITE_AB, 32u>(
        blockIdx.y, rows, chunks, n_t, row, q_slot, a_slot, b_slot, smem, threadIdx.x);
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
    constexpr uint32_t TPB = 32u;
    const uint32_t gx = (uint32_t)((n_t + TPB - 1ull) / TPB);
    dim3 zgrid(gx, FP64_SD_NUM_BOUNDARY_COLS, 1u);
    dim3 pgrid(gx, FP64_SD_NUM_SUBBLOCKS, 1u);
    if (d_a_slot && d_b_slot) {
        fp64_sd_zero_boundary_cols_kernel<WordT, true><<<zgrid, TPB, 0, stream>>>(
            n_t, d_q_slot, d_a_slot, d_b_slot);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        fp64_sd_pack_dense_kernel<WordT, true><<<pgrid, TPB, 0, stream>>>(
            d_rows, d_chunks, n_t, d_q_slot, d_a_slot, d_b_slot);
    } else {
        fp64_sd_zero_boundary_cols_kernel<WordT, false><<<zgrid, TPB, 0, stream>>>(
            n_t, d_q_slot, nullptr, nullptr);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        fp64_sd_pack_dense_kernel<WordT, false><<<pgrid, TPB, 0, stream>>>(
            d_rows, d_chunks, n_t, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}
#endif
