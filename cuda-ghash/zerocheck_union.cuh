// Union Circuit Zerocheck Prover on GPU (M3: cuda-ghash/zerocheck_union.cuh)
//
// Exact GPU implementation matching:
//   * crates/flock-core/src/zerocheck.rs (`prove_packed_padded_streaming_capture_s_hat_v_c_with_grinding`)
//   * crates/flock-core/src/zerocheck/univariate_skip_optimized.rs (`K_SKIP=6`, `N_INNER=7`, extract_c + s_hat_v_c)
//   * crates/flock-core/src/zerocheck/multilinear.rs (`LiveLayout`, streaming sparse 2-pass R2->4 + tail)
//
// Key design features:
//   * Computes BatchMajor `(a_tile, b_tile)` directly on GPU from resident `d_q` and
//     per-table `(A_0, B_0)` CSRs in small reusable tiles (~128-256 MiB), avoiding
//     full 15 GiB `(A, B)` witness materialization.
//   * Computes C-side two-bank extract directly from resident `d_q` in Round 1.
//   * Uses per-context `fast_affine::FastAffineAlloc` arena; zero global caches;
//     `-rdc=true` safe (no inclusion of `blake3_merkle.cuh` / `blake3_pow.cuh`;
//     templates used for `__global__` kernels to ensure clean COMDAT linkage).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cstring>
#include <vector>

#include "blake3_challenger.hpp"
#include "f128.cuh"
#include "fast_affine_ntt.cuh"
#include "fast_affine_pcs.cuh"
#include "ntt_host.hpp"
#include "phi8_table.cuh"
#include "union_ffi.h"

#ifndef FLOCK_UNION_ERR_MACROS
#define FLOCK_UNION_ERR_MACROS
#define UNION_CUDA_TRY(expr)                                                      \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            return (int)FLOCK_CUDA_ERR_CUDA;                                      \
        }                                                                         \
    } while (0)
#endif

namespace flock_union {

// ---- Shared Device RAII Buffer backed by FastAffineAlloc --------------------

template <typename T>
struct DevBuf {
    fast_affine::FastAffineAlloc alloc{};
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(const fast_affine::FastAffineAlloc& a) : alloc(a) {}
    ~DevBuf() { reset(); }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : alloc(o.alloc), ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            alloc = o.alloc;
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    int allocate(const fast_affine::FastAffineAlloc& a, size_t n) {
        reset();
        alloc = a;
        count = n;
        if (n == 0) return 0;
        size_t bytes = n * sizeof(T);
        void* vp = nullptr;
        cudaError_t e = alloc.allocate(&vp, bytes);
        if (e != cudaSuccess || !vp) {
            ptr = nullptr;
            count = 0;
            return (e == cudaErrorMemoryAllocation || !vp) ? (int)FLOCK_CUDA_ERR_OOM
                                                           : (int)FLOCK_CUDA_ERR_CUDA;
        }
        ptr = reinterpret_cast<T*>(vp);
        return 0;
    }

    void reset() {
        if (ptr) {
            alloc.free(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
};

// ---- Resident Table & Padding Structures ------------------------------------

struct alignas(16) AbHalfGroup {
    uint32_t half_id;
    uint32_t op_begin;
    uint32_t op_end;
    uint32_t _pad;
};

struct alignas(16) AbShiftOp {
    uint64_t src_mask;
    int32_t shift;    // dst_bit - src_bit in [-63, +63]
    uint32_t dst_reg; // 0=a_lo, 1=a_hi, 2=b_lo, 3=b_hi
};

struct UnionTableDevice {
    uint32_t k_log = 0;
    uint32_t useful_bits = 0;
    uint64_t padded_word_start = 0; // slot_offset_bits >> 7
    uint64_t n_t = 0;
    uint64_t dense_word_start = 0;
    uint32_t used_cols = 0;
    int32_t const_pin_col = -1;
    uint64_t slot_prefix = 0;
    uint32_t slot_prefix_bits = 0;

    uint32_t a_num_rows = 0;
    uint32_t a_num_cols = 0;
    uint64_t a_nnz = 0;
    const uint32_t* d_a_row_ptr = nullptr;
    const uint32_t* d_a_col_idx = nullptr;
    const uint32_t* d_a_csc_col_ptr = nullptr;
    const uint32_t* d_a_csc_row_idx = nullptr;

    uint32_t b_num_rows = 0;
    uint32_t b_num_cols = 0;
    uint64_t b_nnz = 0;
    const uint32_t* d_b_row_ptr = nullptr;
    const uint32_t* d_b_col_idx = nullptr;
    const uint32_t* d_b_csc_col_ptr = nullptr;
    const uint32_t* d_b_csc_row_idx = nullptr;

    // Optional precompiled word-level shift-mask schedule for (A_0 * z, B_0 * z)
    const uint32_t* d_ab_col_group_ptr = nullptr; // len used_cols + 1
    const AbHalfGroup* d_ab_groups = nullptr;
    const AbShiftOp* d_ab_ops = nullptr;
};

struct BooleanDenseSlotDev {
    uint64_t padded_word_start = 0;
    uint64_t dense_word_start = 0;
    uint32_t used_cols = 0;
    uint64_t n_t = 0;
};

struct PaddingRunSpec {
    uint32_t k_log = 0;
    uint64_t useful_bits_per_block = 0;
    uint64_t n_blocks = 0;
};

struct IntervalU64 {
    uint64_t start = 0;
    uint64_t end = 0;
};

struct LiveLayoutHost {
    std::vector<IntervalU64> intervals;
    std::vector<uint64_t> offs;
    uint64_t len = 0;

    void init(std::vector<IntervalU64> ivs) {
        intervals = std::move(ivs);
        offs.resize(intervals.size());
        uint64_t acc = 0;
        for (size_t i = 0; i < intervals.size(); i++) {
            offs[i] = acc;
            acc += intervals[i].end - intervals[i].start;
        }
        len = acc;
    }

    uint64_t rank_or_max(uint64_t y) const {
        size_t lo = 0, hi = intervals.size();
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (intervals[mid].end <= y) lo = mid + 1;
            else hi = mid;
        }
        if (lo >= intervals.size() || intervals[lo].start > y) return UINT64_MAX;
        return offs[lo] + (y - intervals[lo].start);
    }
};

// ---- GF(2^8) + F128 Math Helpers --------------------------------------------

inline uint8_t gf8_mul_host(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) r ^= a;
        uint8_t hi = a & 0x80;
        a <<= 1;
        if (hi) a ^= 0x1b;
        b >>= 1;
    }
    return r;
}

inline uint8_t gf8_inv_host(uint8_t a) {
    if (a == 0) return 0;
    uint8_t r = 1, p = a;
    uint8_t e = 254;
    while (e) {
        if (e & 1) r = gf8_mul_host(r, p);
        p = gf8_mul_host(p, p);
        e >>= 1;
    }
    return r;
}

inline F128 mul_by_x_host(F128 v) {
    uint64_t mask = (v.hi >> 63) ? ~0ull : 0ull;
    return F128{(v.lo << 1) ^ (0x87ull & mask), (v.hi << 1) | (v.lo >> 63)};
}

inline F128 f128_one() { return F128{1ull, 0ull}; }

inline F128 f128_square_host(F128 x) { return fast_affine::fa_mul_host(x, x); }

// Note: reuse ::f128_inv_host(F128) from ntt_host.hpp to avoid overload ambiguity.

inline uint32_t bits_for_numerator(uint64_t n) {
    uint32_t b = 0;
    while (n > 0) { b++; n >>= 1; }
    return b;
}

inline std::vector<F128> build_eq_table_hd(const F128* pts, size_t n) {
    std::vector<F128> out((size_t)1 << n);
    out[0] = f128_one();
    for (size_t j = 0; j < n; j++) {
        F128 r = pts[j];
        F128 rp1 = f128_add_hd(f128_one(), r);
        size_t half = (size_t)1 << j;
        for (size_t i = 0; i < half; i++) {
            F128 v = out[i];
            out[i] = fast_affine::fa_mul_host(v, rp1);
            out[i + half] = fast_affine::fa_mul_host(v, r);
        }
    }
    return out;
}

inline void split_eq_lengths(size_t n, size_t max_n_hi, size_t& n_hi, size_t& n_lo) {
    n_hi = std::min(n / 2, max_n_hi);
    n_lo = n - n_hi;
}

// ---- Grinding schedule helpers matching ZerocheckGrinding ------------------

struct ZcGrindingSchedule {
    bool enabled = false;
    uint32_t initial_bits = 0;
    uint32_t skip_bits = 0;
    uint32_t round_bits = 0;

    static ZcGrindingSchedule from_cfg(const FlockGrindingConfig& g, uint32_t m) {
        ZcGrindingSchedule s;
        s.enabled = (g.zc_enabled != 0) || (g.zc_initial_bits > 0) ||
                    (g.zc_skip_bits > 0) || (g.zc_round_bits > 0);
        if (!s.enabled) return s;
        s.initial_bits = (g.zc_initial_bits > 0) ? g.zc_initial_bits : bits_for_numerator(m);
        s.skip_bits = (g.zc_skip_bits > 0) ? g.zc_skip_bits : bits_for_numerator((1u << 7) - 1u);
        s.round_bits = (g.zc_round_bits > 0) ? g.zc_round_bits : bits_for_numerator(2u);
        return s;
    }
};

// ---- Additive Cantor NTT in GF(2^8) for fallback mcol/f8mul & R1 Lagrange --

inline void build_zc_f8mul_fallback(uint8_t* out_256x256) {
    for (int a = 0; a < 256; a++) {
        for (int b = 0; b < 256; b++) {
            out_256x256[a * 256 + b] = gf8_mul_host((uint8_t)a, (uint8_t)b);
        }
    }
}

// Cantor subspace evaluation for GF(2^8) matching crates/flock-core/src/ntt/additive.rs
inline void cantor_subspace_consts_gf8(uint8_t* s_consts, int k) {
    // Subspace basis beta_0..beta_{k-1} for standard binary subspace (1, x, x^2, ...)
    // In Cantor basis over GF(2^8): basis[i] = 1 << i (standard F_2 basis).
    // W_i(X) with W_0(X) = X, W_{i+1}(X) = W_i(X) * (W_i(X) + W_i(1 << i)).
    std::vector<uint8_t> basis(k);
    for (int i = 0; i < k; i++) basis[i] = (uint8_t)(1u << i);
    for (int i = 0; i < k; i++) {
        uint8_t wi_beta = basis[i];
        s_consts[i] = wi_beta;
        uint8_t inv = gf8_inv_host(wi_beta);
        for (int j = i + 1; j < k; j++) {
            uint8_t b = gf8_mul_host(basis[j], inv);
            basis[j] = gf8_mul_host(b, b) ^ b;
        }
    }
}

inline void ntt_gf8_forward(std::vector<uint8_t>& v, int k, uint8_t shift_eval) {
    // Exact inverse of inverse Cantor butterfly; follows AdditiveNttGf8::forward
    std::vector<uint8_t> basis(k);
    for (int i = 0; i < k; i++) basis[i] = (uint8_t)(1u << i);
    std::vector<uint8_t> layer_shifts(k);
    std::vector<std::vector<uint8_t>> layer_basis(k);
    uint8_t s = shift_eval;
    for (int i = 0; i < k; i++) {
        layer_shifts[i] = s;
        layer_basis[i].assign(basis.begin() + i, basis.end());
        uint8_t wi_b = basis[i];
        uint8_t inv = gf8_inv_host(wi_b);
        uint8_t s_norm = gf8_mul_host(s, inv);
        s = gf8_mul_host(s_norm, s_norm) ^ s_norm;
        for (int j = i + 1; j < k; j++) {
            uint8_t b_norm = gf8_mul_host(basis[j], inv);
            basis[j] = gf8_mul_host(b_norm, b_norm) ^ b_norm;
        }
    }
    for (int layer = k - 1; layer >= 0; layer--) {
        int half = 1 << layer;
        int blocks = 1 << (k - 1 - layer);
        uint8_t inv_w = gf8_inv_host(layer_basis[layer][0]);
        for (int g = 0; g < blocks; g++) {
            uint8_t tw = layer_shifts[layer];
            for (int bit = 0; bit < k - 1 - layer; bit++) {
                if ((g >> bit) & 1) tw ^= layer_basis[layer][1 + bit];
            }
            tw = gf8_mul_host(tw, inv_w);
            int base = g * (2 * half);
            for (int i = 0; i < half; i++) {
                uint8_t u = v[base + i];
                uint8_t w = v[base + half + i];
                uint8_t lo = u ^ gf8_mul_host(tw, w);
                uint8_t hi = lo ^ w;
                v[base + i] = lo;
                v[base + half + i] = hi;
            }
        }
    }
}

inline void ntt_gf8_inverse(std::vector<uint8_t>& v, int k, uint8_t shift_eval) {
    std::vector<uint8_t> basis(k);
    for (int i = 0; i < k; i++) basis[i] = (uint8_t)(1u << i);
    std::vector<uint8_t> layer_shifts(k);
    std::vector<std::vector<uint8_t>> layer_basis(k);
    uint8_t s = shift_eval;
    for (int i = 0; i < k; i++) {
        layer_shifts[i] = s;
        layer_basis[i].assign(basis.begin() + i, basis.end());
        uint8_t wi_b = basis[i];
        uint8_t inv = gf8_inv_host(wi_b);
        uint8_t s_norm = gf8_mul_host(s, inv);
        s = gf8_mul_host(s_norm, s_norm) ^ s_norm;
        for (int j = i + 1; j < k; j++) {
            uint8_t b_norm = gf8_mul_host(basis[j], inv);
            basis[j] = gf8_mul_host(b_norm, b_norm) ^ b_norm;
        }
    }
    for (int layer = 0; layer < k; layer++) {
        int half = 1 << layer;
        int blocks = 1 << (k - 1 - layer);
        uint8_t inv_w = gf8_inv_host(layer_basis[layer][0]);
        for (int g = 0; g < blocks; g++) {
            uint8_t tw = layer_shifts[layer];
            for (int bit = 0; bit < k - 1 - layer; bit++) {
                if ((g >> bit) & 1) tw ^= layer_basis[layer][1 + bit];
            }
            tw = gf8_mul_host(tw, inv_w);
            int base = g * (2 * half);
            for (int i = 0; i < half; i++) {
                uint8_t lo = v[base + i];
                uint8_t hi = v[base + half + i];
                uint8_t w = lo ^ hi;
                uint8_t u = lo ^ gf8_mul_host(tw, w);
                v[base + i] = u;
                v[base + half + i] = w;
            }
        }
    }
}

// Build exact 64x64 column matrix mcol[col * 64 + lane] for k_skip=6 (S={0..63}, Lambda={64..127})
inline void build_zc_mcol_fallback(uint8_t* out_64x64) {
    const int k = 6;
    const int ell = 64;
    std::vector<std::vector<uint8_t>> cols(8, std::vector<uint8_t>(ell));
    for (int t = 0; t < 8; t++) {
        std::fill(cols[t].begin(), cols[t].end(), 0);
        cols[t][t] = 1;
        ntt_gf8_inverse(cols[t], k, 0);
        ntt_gf8_forward(cols[t], k, 64);
    }
    for (int b = 0; b < 8; b++) {
        int shift = 8 * b;
        for (int t = 0; t < 8; t++) {
            int col = 8 * b + t;
            for (int i = 0; i < ell; i++) {
                out_64x64[col * ell + i] = cols[t][i ^ shift];
            }
        }
    }
}

inline std::vector<F128> ntt_extend_f128_vec_ghash_host(
    const F128* in_s, const uint8_t* mcol_64x64) {
    const int ell = 64;
    F128 gamma_pow[128];
    gamma_pow[0] = f128_one();
    for (int b = 1; b < 128; b++) gamma_pow[b] = mul_by_x_host(gamma_pow[b - 1]);
    std::vector<F128> out(ell, F128{0, 0});
    for (int b = 0; b < 128; b++) {
        uint64_t mask_bits = 0;
        for (int z = 0; z < ell; z++) {
            uint64_t bit = (b < 64) ? ((in_s[z].lo >> b) & 1ull) : ((in_s[z].hi >> (b - 64)) & 1ull);
            if (bit) mask_bits |= (1ull << z);
        }
        uint8_t out_bytes[64] = {};
        uint64_t m = mask_bits;
        while (m) {
            int c = __builtin_ctzll(m);
            m &= m - 1;
            for (int lane = 0; lane < ell; lane++) {
                out_bytes[lane] ^= mcol_64x64[c * ell + lane];
            }
        }
        F128 gb = gamma_pow[b];
        for (int lane = 0; lane < ell; lane++) {
            out[lane] = f128_add_hd(out[lane], f128_mul_hd(gb, PHI_8_TABLE[out_bytes[lane]]));
        }
    }
    return out;
}

// Lagrange weights over Lambda = {phi8(64 + i)} for i in 0..64 matching lagrange_weights_naive(6, z)
inline std::vector<F128> lagrange_weights_lambda_host(int k_skip, F128 z) {
    size_t ell = (size_t)1 << k_skip;
    std::vector<F128> domain(ell);
    for (size_t i = 0; i < ell; i++) {
        domain[i] = PHI_8_TABLE[ell + i];
    }
    std::vector<F128> weights(ell);
    for (size_t i = 0; i < ell; i++) {
        F128 num = f128_one();
        F128 den = f128_one();
        F128 xi = domain[i];
        for (size_t j = 0; j < ell; j++) {
            if (j == i) continue;
            num = f128_mul_hd(num, f128_add_hd(z, domain[j]));
            den = f128_mul_hd(den, f128_add_hd(xi, domain[j]));
        }
        weights[i] = f128_mul_hd(num, f128_inv_host(den));
    }
    return weights;
}

// Lagrange weights over S = {phi8(i)} for i in 0..2^k_skip matching lagrange_weights_naive(k_skip, z)
inline std::vector<F128> lagrange_weights_s_host(int k_skip, F128 z) {
    size_t ell = (size_t)1 << k_skip;
    std::vector<F128> domain(ell);
    for (size_t i = 0; i < ell; i++) {
        domain[i] = PHI_8_TABLE[i];
    }
    for (size_t i = 0; i < ell; i++) {
        if (z.lo == domain[i].lo && z.hi == domain[i].hi) {
            std::vector<F128> ind(ell, F128{0, 0});
            ind[i] = f128_one();
            return ind;
        }
    }
    std::vector<F128> weights(ell);
    for (size_t i = 0; i < ell; i++) {
        F128 num = f128_one();
        F128 den = f128_one();
        F128 xi = domain[i];
        for (size_t j = 0; j < ell; j++) {
            if (j == i) continue;
            num = f128_mul_hd(num, f128_add_hd(z, domain[j]));
            den = f128_mul_hd(den, f128_add_hd(xi, domain[j]));
        }
        weights[i] = f128_mul_hd(num, f128_inv_host(den));
    }
    return weights;
}

inline F128 interpolate_at_z_on_lambda_host(const F128* evals, int k_skip, F128 z) {
    auto w = lagrange_weights_lambda_host(k_skip, z);
    F128 acc{0, 0};
    for (size_t i = 0; i < w.size(); i++) {
        acc = f128_add_hd(acc, f128_mul_hd(evals[i], w[i]));
    }
    return acc;
}

// ---- PaddingSpec & LiveLayout Interval Utilities ----------------------------

inline std::vector<IntervalU64> merge_intervals_u64(std::vector<IntervalU64> ivs) {
    if (ivs.empty()) return ivs;
    std::sort(ivs.begin(), ivs.end(), [](const IntervalU64& a, const IntervalU64& b) {
        return (a.start < b.start) || (a.start == b.start && a.end < b.end);
    });
    std::vector<IntervalU64> out;
    out.reserve(ivs.size());
    for (const auto& iv : ivs) {
        if (iv.start >= iv.end) continue;
        if (!out.empty() && out.back().end >= iv.start) {
            if (iv.end > out.back().end) out.back().end = iv.end;
        } else {
            out.push_back(iv);
        }
    }
    return out;
}

inline std::vector<IntervalU64> shrink_intervals_u64(const std::vector<IntervalU64>& ivs) {
    std::vector<IntervalU64> out;
    out.reserve(ivs.size());
    for (const auto& iv : ivs) {
        uint64_t s2 = iv.start >> 1;
        uint64_t e2 = (iv.end + 1) >> 1;
        if (s2 >= e2) continue;
        if (!out.empty() && out.back().end >= s2) {
            if (e2 > out.back().end) out.back().end = e2;
        } else {
            out.push_back(IntervalU64{s2, e2});
        }
    }
    return out;
}

inline bool padding_is_single_run(const std::vector<PaddingRunSpec>& runs) {
    return runs.size() == 1;
}

inline std::vector<IntervalU64> padding_useful_bit_intervals(const std::vector<PaddingRunSpec>& runs) {
    std::vector<IntervalU64> out;
    uint64_t cursor = 0;
    for (const auto& r : runs) {
        uint64_t block_bits = 1ull << r.k_log;
        if (r.useful_bits_per_block >= block_bits) {
            uint64_t total = r.n_blocks * block_bits;
            if (total > 0) out.push_back(IntervalU64{cursor, cursor + total});
        } else if (r.useful_bits_per_block > 0) {
            for (uint64_t b = 0; b < r.n_blocks; b++) {
                uint64_t s = cursor + b * block_bits;
                out.push_back(IntervalU64{s, s + r.useful_bits_per_block});
            }
        }
        cursor += r.n_blocks * block_bits;
    }
    return merge_intervals_u64(std::move(out));
}

inline std::vector<IntervalU64> padding_useful_block_intervals(
    const std::vector<PaddingRunSpec>& runs, uint32_t shift_bits) {
    std::vector<IntervalU64> out;
    uint64_t bit_cursor = 0;
    for (const auto& r : runs) {
        uint64_t block_bits = 1ull << r.k_log;
        if (r.useful_bits_per_block >= block_bits) {
            uint64_t s = bit_cursor >> shift_bits;
            uint64_t e = (bit_cursor + r.n_blocks * block_bits + (1ull << shift_bits) - 1) >> shift_bits;
            if (s < e) out.push_back(IntervalU64{s, e});
        } else if (r.useful_bits_per_block > 0) {
            for (uint64_t b = 0; b < r.n_blocks; b++) {
                uint64_t bs = bit_cursor + b * block_bits;
                uint64_t be = bs + r.useful_bits_per_block;
                uint64_t s = bs >> shift_bits;
                uint64_t e = (be + (1ull << shift_bits) - 1) >> shift_bits;
                if (s < e) out.push_back(IntervalU64{s, e});
            }
        }
        bit_cursor += r.n_blocks * block_bits;
    }
    return merge_intervals_u64(std::move(out));
}

// Compact device-side descriptor for a non-empty useful padding run.
// Sorted strictly by [start_bit, end_bit); enables O(log R) evaluation of the
// per-window medium-chunk count without allocating a 2^(m_bool - 13) byte table.
struct alignas(16) PaddingRunDev {
    uint64_t start_bit;
    uint64_t end_bit;
    uint64_t useful_bits; // clamped to <= (1ull << k_log), always > 0
    uint32_t k_log;
    uint32_t _pad;
};

static constexpr uint32_t ZC_PRUN_SMEM_MAX = 64u;

inline std::vector<PaddingRunDev> build_padding_runs_dev_host(
    const std::vector<PaddingRunSpec>& runs)
{
    std::vector<PaddingRunDev> out;
    out.reserve(runs.size());
    uint64_t cursor = 0ull;
    for (const auto& r : runs) {
        const uint64_t block_bits = (r.k_log < 63u) ? (1ull << r.k_log) : (1ull << 63);
        const uint64_t total_bits = r.n_blocks * block_bits;
        const uint64_t ub = std::min<uint64_t>(r.useful_bits_per_block, block_bits);
        if (r.n_blocks > 0ull && ub > 0ull) {
            out.push_back(PaddingRunDev{cursor, cursor + total_bits, ub, r.k_log, 0u});
        }
        cursor += total_bits;
    }
    return out;
}

// Evaluates the exact number of active 512-bit medium sub-windows (in 0..16)
// inside the 8192-bit outer window `[x_outer << 13, (x_outer + 1) << 13)`.
__host__ __device__ __forceinline__ uint8_t zc_eval_b_med_count(
    const PaddingRunDev* __restrict__ runs,
    uint32_t num_runs,
    uint64_t x_outer)
{
    if (num_runs == 0u) return 0u;
    const uint64_t w_start = x_outer << 13;
    const uint64_t w_end = w_start + 8192ull;

    // Binary search for the last run with start_bit < w_end.
    uint32_t lo = 0u, hi = num_runs;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (runs[mid].start_bit < w_end) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == 0u) return 0u;
    const PaddingRunDev r = runs[lo - 1u];
    if (r.end_bit <= w_start) return 0u;

    const uint64_t clip_end = (w_end < r.end_bit) ? w_end : r.end_bit;
    const uint64_t rel_end = clip_end - r.start_bit;
    const uint64_t b_last = (rel_end - 1ull) >> r.k_log;
    const uint64_t blk_uend = r.start_bit + (b_last << r.k_log) + r.useful_bits;
    if (blk_uend <= w_start) return 0u;

    const uint64_t hi_bit = (w_end < blk_uend) ? w_end : blk_uend;
    const uint64_t hi_in_win = hi_bit - w_start;
    return (uint8_t)((hi_in_win + 511ull) >> 9);
}

inline void build_b_med_counts_host(
    const std::vector<PaddingRunSpec>& runs,
    uint32_t m,
    uint64_t& out_within_outer_mask,
    std::vector<uint8_t>& out_counts) {
    const uint32_t K_SKIP = 6;
    const uint32_t N_INNER = 7;
    const uint64_t STRIDE = 1ull << (K_SKIP + N_INNER); // 8192 bits
    const uint64_t B_MED_WIN = 1ull << (K_SKIP + 3);   // 512 bits
    const uint8_t N_B_MED_MAX = 16;

    if (padding_is_single_run(runs)) {
        const auto& r = runs[0];
        if (r.k_log < K_SKIP + N_INNER) {
            out_within_outer_mask = 0;
            out_counts.assign(1, N_B_MED_MAX);
            return;
        }
        uint32_t within_bits = r.k_log - K_SKIP - N_INNER;
        uint64_t within_cnt = 1ull << within_bits;
        out_within_outer_mask = within_cnt - 1;
        out_counts.resize(within_cnt);
        for (uint64_t w = 0; w < within_cnt; w++) {
            uint64_t bstart = w * STRIDE;
            if (bstart >= r.useful_bits_per_block) {
                out_counts[w] = 0;
            } else {
                uint64_t left = r.useful_bits_per_block - bstart;
                uint64_t proc = (left + B_MED_WIN - 1) / B_MED_WIN;
                out_counts[w] = (uint8_t)std::min<uint64_t>(proc, N_B_MED_MAX);
            }
        }
        return;
    }

    uint64_t n_outer = 1ull << (m - K_SKIP - N_INNER);
    out_within_outer_mask = n_outer - 1;
    out_counts.assign(n_outer, 0);
    auto ivs = padding_useful_bit_intervals(runs);
    for (const auto& iv : ivs) {
        if (iv.start >= iv.end) continue;
        uint64_t w0 = iv.start / STRIDE;
        uint64_t w1 = (iv.end - 1) / STRIDE;
        for (uint64_t w = w0; w <= w1 && w < n_outer; w++) {
            uint64_t w_base = w * STRIDE;
            uint64_t hi_in_win = std::min(iv.end, w_base + STRIDE) - w_base;
            uint8_t cnt = (uint8_t)std::min<uint64_t>((hi_in_win + B_MED_WIN - 1) / B_MED_WIN, N_B_MED_MAX);
            if (cnt > out_counts[w]) out_counts[w] = cnt;
        }
    }
}

// ---- GPU Kernels for BatchMajor (A_0, B_0) Tile Evaluation -----------------

// Evaluates `(A_0 * z, B_0 * z)` for one table `t` across all overlapping columns `[c0, c1]`
// and row range `[row_begin, row_end)` into `d_a_tile` and `d_b_tile` using a 2D grid:
//   - `blockIdx.x` = row tile (`blockDim.x` consecutive coalesced witness rows)
//   - `blockIdx.y` = output column offset `c - c0` in `[0, c1 - c0]`
// Note: Every warp processes 32 consecutive rows in lockstep, sharing uniform CSR `row_ptr`/`col_idx`
// reads via `__ldg`, reading 8-byte `uint64_t` halves of `d_q` coalesced, and register-caching `d_q`
// when consecutive nonzeros fall in the same 64-bit half-word.
template <int Tag = 0>
__global__ void zc_eval_ab_table_2d_kernel(
    const uint64_t* __restrict__ d_q_u64,
    uint64_t dense_word_start,
    uint64_t padded_word_start,
    uint64_t n_t,
    uint32_t used_cols,
    uint32_t nu,
    uint32_t c0,
    uint32_t c1,
    uint64_t row_begin,
    uint64_t row_end,
    uint64_t ov_start,
    uint64_t ov_end,
    uint64_t tile_word_start,
    uint32_t a_num_rows,
    const uint32_t* __restrict__ a_row_ptr,
    const uint32_t* __restrict__ a_col_idx,
    uint32_t b_num_rows,
    const uint32_t* __restrict__ b_row_ptr,
    const uint32_t* __restrict__ b_col_idx,
    F128* __restrict__ d_a_tile,
    F128* __restrict__ d_b_tile)
{
    uint32_t c = c0 + blockIdx.y;
    uint64_t row = row_begin + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c > c1 || row >= row_end) return;

    uint64_t gword = padded_word_start + ((uint64_t)c << nu) + row;
    if (gword < ov_start || gword >= ov_end) return;

    uint64_t a_lo = 0, a_hi = 0;
    uint32_t base_bit = c * 128u;
    uint64_t cached_half = ~0ull;
    uint64_t cached_word = 0ull;

    for (uint32_t b = 0; b < 128u; b++) {
        uint32_t mrow = base_bit + b;
        uint32_t parity = 0;
        if (mrow < a_num_rows) {
            uint32_t p0 = __ldg(&a_row_ptr[mrow]);
            uint32_t p1 = __ldg(&a_row_ptr[mrow + 1]);
            for (uint32_t k = p0; k < p1; k++) {
                uint32_t col = __ldg(&a_col_idx[k]);
                uint32_t cw = col >> 7;
                if (cw < used_cols) {
                    uint64_t half_id = col >> 6;
                    if (half_id != cached_half) {
                        cached_half = half_id;
                        cached_word = __ldg(d_q_u64 + ((dense_word_start + (uint64_t)cw * n_t + row) << 1) + (half_id & 1ull));
                    }
                    parity ^= (uint32_t)((cached_word >> (col & 63u)) & 1ull);
                }
            }
        }
        if (parity & 1u) {
            if (b < 64u) a_lo |= (1ull << b);
            else a_hi |= (1ull << (b - 64u));
        }
    }

    uint64_t b_lo = 0, b_hi = 0;
    for (uint32_t b = 0; b < 128u; b++) {
        uint32_t mrow = base_bit + b;
        uint32_t parity = 0;
        if (mrow < b_num_rows) {
            uint32_t p0 = __ldg(&b_row_ptr[mrow]);
            uint32_t p1 = __ldg(&b_row_ptr[mrow + 1]);
            for (uint32_t k = p0; k < p1; k++) {
                uint32_t col = __ldg(&b_col_idx[k]);
                uint32_t cw = col >> 7;
                if (cw < used_cols) {
                    uint64_t half_id = col >> 6;
                    if (half_id != cached_half) {
                        cached_half = half_id;
                        cached_word = __ldg(d_q_u64 + ((dense_word_start + (uint64_t)cw * n_t + row) << 1) + (half_id & 1ull));
                    }
                    parity ^= (uint32_t)((cached_word >> (col & 63u)) & 1ull);
                }
            }
        }
        if (parity & 1u) {
            if (b < 64u) b_lo |= (1ull << b);
            else b_hi |= (1ull << (b - 64u));
        }
    }

    uint64_t dst_idx = gword - tile_word_start;
    d_a_tile[dst_idx] = F128{a_lo, a_hi};
    d_b_tile[dst_idx] = F128{b_lo, b_hi};
}

// Fast word-level shift-mask evaluator for `(A_0 * z, B_0 * z)`.
// Loads each distinct input `uint64_t` half-word from `d_q` EXACTLY ONCE per output column `c`,
// coalesced across 32 consecutive rows per warp, and scatters all matching bit lanes via
// masked shift + XOR (up to 64 constraints per 3 instructions, zero warp divergence).
template <int Tag = 0>
__global__ void zc_eval_ab_shiftmask_2d_kernel(
    const uint64_t* __restrict__ d_q_u64,
    uint64_t dense_word_start,
    uint64_t padded_word_start,
    uint64_t n_t,
    uint32_t nu,
    uint32_t c0,
    uint32_t c1,
    uint64_t row_begin,
    uint64_t row_end,
    uint64_t ov_start,
    uint64_t ov_end,
    uint64_t tile_word_start,
    const uint32_t* __restrict__ d_col_group_ptr,
    const AbHalfGroup* __restrict__ d_groups,
    const AbShiftOp* __restrict__ d_ops,
    F128* __restrict__ d_a_tile,
    F128* __restrict__ d_b_tile)
{
    uint32_t c = c0 + blockIdx.y;
    uint64_t row = row_begin + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c > c1 || row >= row_end) return;

    uint64_t gword = padded_word_start + ((uint64_t)c << nu) + row;
    if (gword < ov_start || gword >= ov_end) return;

    uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    uint32_t g_begin = __ldg(&d_col_group_ptr[c]);
    uint32_t g_end = __ldg(&d_col_group_ptr[c + 1]);

    for (uint32_t gi = g_begin; gi < g_end; gi++) {
        uint4 gval = __ldg(reinterpret_cast<const uint4*>(d_groups + gi));
        uint32_t half_id = gval.x;
        uint32_t op_begin = gval.y;
        uint32_t op_end = gval.z;

        uint64_t w = __ldg(d_q_u64 + ((dense_word_start + (uint64_t)(half_id >> 1) * n_t + row) << 1) + (half_id & 1u));
        for (uint32_t oi = op_begin; oi < op_end; oi++) {
            ulonglong2 oval = __ldg(reinterpret_cast<const ulonglong2*>(d_ops + oi));
            uint64_t src_mask = oval.x;
            int32_t sh = (int32_t)(oval.y & 0xffffffffull);
            uint32_t dst_reg = (uint32_t)(oval.y >> 32);

            uint64_t m = w & src_mask;
            uint64_t contrib = (sh >= 0) ? (m << sh) : (m >> (-sh));
            if (dst_reg == 0u) r0 ^= contrib;
            else if (dst_reg == 1u) r1 ^= contrib;
            else if (dst_reg == 2u) r2 ^= contrib;
            else r3 ^= contrib;
        }
    }

    uint64_t dst_idx = gword - tile_word_start;
    d_a_tile[dst_idx] = F128{r0, r1};
    d_b_tile[dst_idx] = F128{r2, r3};
}

// Compact dense-table evaluator for `(A_0 * z, B_0 * z)`: writes columns `[c0, c0 + n_cols_chunk)`
// directly to `d_a_out[out_base + (c - c0) * n_t + row]` with zero dead padding and zero memset.
// Processes 2 coalesced rows per thread to amortize block-uniform `d_groups`/`d_ops` loads & shift decoding.
template <int Tag = 0>
__global__ void zc_eval_ab_shiftmask_dense_kernel(
    const uint64_t* __restrict__ d_q_u64,
    uint64_t dense_word_start,
    uint64_t n_t,
    uint32_t c0,
    uint32_t n_cols_chunk,
    uint64_t out_base,
    const uint32_t* __restrict__ d_col_group_ptr,
    const AbHalfGroup* __restrict__ d_groups,
    const AbShiftOp* __restrict__ d_ops,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out)
{
    uint32_t c_rel = blockIdx.y;
    uint64_t row0 = (uint64_t)blockIdx.x * (2ull * (uint64_t)blockDim.x) + (uint64_t)threadIdx.x;
    if (c_rel >= n_cols_chunk || row0 >= n_t) return;
    uint64_t row1 = row0 + (uint64_t)blockDim.x;
    bool has_r1 = (row1 < n_t);
    uint32_t c = c0 + c_rel;

    uint64_t r0_0 = 0, r1_0 = 0, r2_0 = 0, r3_0 = 0;
    uint64_t r0_1 = 0, r1_1 = 0, r2_1 = 0, r3_1 = 0;
    uint32_t g_begin = __ldg(&d_col_group_ptr[c]);
    uint32_t g_end = __ldg(&d_col_group_ptr[c + 1]);

    for (uint32_t gi = g_begin; gi < g_end; gi++) {
        uint4 gval = __ldg(reinterpret_cast<const uint4*>(d_groups + gi));
        uint32_t half_id = gval.x;
        uint32_t op_begin = gval.y;
        uint32_t op_end = gval.z;

        uint64_t col_base = dense_word_start + (uint64_t)(half_id >> 1) * n_t;
        uint32_t half_bit = half_id & 1u;
        uint64_t w0 = __ldg(d_q_u64 + ((col_base + row0) << 1) + half_bit);
        uint64_t w1 = has_r1 ? __ldg(d_q_u64 + ((col_base + row1) << 1) + half_bit) : 0ull;
        for (uint32_t oi = op_begin; oi < op_end; oi++) {
            ulonglong2 oval = __ldg(reinterpret_cast<const ulonglong2*>(d_ops + oi));
            uint64_t src_mask = oval.x;
            int32_t sh = (int32_t)(oval.y & 0xffffffffull);
            uint32_t dst_reg = (uint32_t)(oval.y >> 32);

            uint64_t m0 = w0 & src_mask;
            uint64_t m1 = w1 & src_mask;
            uint64_t c0v = (sh >= 0) ? (m0 << sh) : (m0 >> (-sh));
            uint64_t c1v = (sh >= 0) ? (m1 << sh) : (m1 >> (-sh));
            if (dst_reg == 0u) { r0_0 ^= c0v; r0_1 ^= c1v; }
            else if (dst_reg == 1u) { r1_0 ^= c0v; r1_1 ^= c1v; }
            else if (dst_reg == 2u) { r2_0 ^= c0v; r2_1 ^= c1v; }
            else { r3_0 ^= c0v; r3_1 ^= c1v; }
        }
    }

    uint64_t dst_base = out_base + (uint64_t)c_rel * n_t;
    d_a_out[dst_base + row0] = F128{r0_0, r1_0};
    d_b_out[dst_base + row0] = F128{r2_0, r3_0};
    if (has_r1) {
        d_a_out[dst_base + row1] = F128{r0_1, r1_1};
        d_b_out[dst_base + row1] = F128{r2_1, r3_1};
    }
}

template <int Tag = 0>
__global__ void zc_eval_ab_csr_dense_kernel(
    const uint64_t* __restrict__ d_q_u64,
    uint64_t dense_word_start,
    uint64_t n_t,
    uint32_t used_cols,
    uint32_t c0,
    uint32_t n_cols_chunk,
    uint64_t out_base,
    uint32_t a_num_rows,
    const uint32_t* __restrict__ a_row_ptr,
    const uint32_t* __restrict__ a_col_idx,
    uint32_t b_num_rows,
    const uint32_t* __restrict__ b_row_ptr,
    const uint32_t* __restrict__ b_col_idx,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out)
{
    uint32_t c_rel = blockIdx.y;
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c_rel >= n_cols_chunk || row >= n_t) return;
    uint32_t c = c0 + c_rel;

    uint32_t base_bit = c << 7;
    uint64_t cached_half = ~0ull;
    uint64_t cached_word = 0ull;

    uint64_t a_lo = 0, a_hi = 0;
    for (uint32_t b = 0; b < 128u; b++) {
        uint32_t mrow = base_bit + b;
        uint32_t parity = 0;
        if (mrow < a_num_rows) {
            uint32_t p0 = __ldg(&a_row_ptr[mrow]);
            uint32_t p1 = __ldg(&a_row_ptr[mrow + 1]);
            for (uint32_t k = p0; k < p1; k++) {
                uint32_t col = __ldg(&a_col_idx[k]);
                uint32_t cw = col >> 7;
                if (cw < used_cols) {
                    uint64_t half_id = col >> 6;
                    if (half_id != cached_half) {
                        cached_half = half_id;
                        cached_word = __ldg(d_q_u64 + ((dense_word_start + (uint64_t)cw * n_t + row) << 1) + (half_id & 1ull));
                    }
                    parity ^= (uint32_t)((cached_word >> (col & 63u)) & 1ull);
                }
            }
        }
        if (parity & 1u) {
            if (b < 64u) a_lo |= (1ull << b);
            else a_hi |= (1ull << (b - 64u));
        }
    }

    uint64_t b_lo = 0, b_hi = 0;
    for (uint32_t b = 0; b < 128u; b++) {
        uint32_t mrow = base_bit + b;
        uint32_t parity = 0;
        if (mrow < b_num_rows) {
            uint32_t p0 = __ldg(&b_row_ptr[mrow]);
            uint32_t p1 = __ldg(&b_row_ptr[mrow + 1]);
            for (uint32_t k = p0; k < p1; k++) {
                uint32_t col = __ldg(&b_col_idx[k]);
                uint32_t cw = col >> 7;
                if (cw < used_cols) {
                    uint64_t half_id = col >> 6;
                    if (half_id != cached_half) {
                        cached_half = half_id;
                        cached_word = __ldg(d_q_u64 + ((dense_word_start + (uint64_t)cw * n_t + row) << 1) + (half_id & 1ull));
                    }
                    parity ^= (uint32_t)((cached_word >> (col & 63u)) & 1ull);
                }
            }
        }
        if (parity & 1u) {
            if (b < 64u) b_lo |= (1ull << b);
            else b_hi |= (1ull << (b - 64u));
        }
    }

    uint64_t dst_idx = out_base + (uint64_t)c_rel * n_t + row;
    d_a_out[dst_idx] = F128{a_lo, a_hi};
    d_b_out[dst_idx] = F128{b_lo, b_hi};
}

inline int eval_ab_dense_chunk_gpu(
    const F128* d_q,
    const UnionTableDevice& t,
    uint32_t c0,
    uint32_t n_cols_chunk,
    uint64_t out_base,
    F128* d_a_out,
    F128* d_b_out,
    cudaStream_t stream)
{
    if (t.n_t == 0 || n_cols_chunk == 0) return 0;
    const uint64_t* d_q_u64 = reinterpret_cast<const uint64_t*>(d_q);
    unsigned tpb = (t.n_t >= 4096ull) ? 256u : 64u;
    if (t.d_ab_col_group_ptr && t.d_ab_groups && t.d_ab_ops) {
        dim3 grid((unsigned)((t.n_t + 2ull * tpb - 1ull) / (2ull * tpb)), n_cols_chunk);
        zc_eval_ab_shiftmask_dense_kernel<0><<<grid, tpb, 0, stream>>>(
            d_q_u64, t.dense_word_start, t.n_t, c0, n_cols_chunk, out_base,
            t.d_ab_col_group_ptr, t.d_ab_groups, t.d_ab_ops, d_a_out, d_b_out);
    } else {
        dim3 grid((unsigned)((t.n_t + tpb - 1ull) / tpb), n_cols_chunk);
        zc_eval_ab_csr_dense_kernel<0><<<grid, tpb, 0, stream>>>(
            d_q_u64, t.dense_word_start, t.n_t, t.used_cols, c0, n_cols_chunk, out_base,
            t.a_num_rows, t.d_a_row_ptr, t.d_a_col_idx,
            t.b_num_rows, t.d_b_row_ptr, t.d_b_col_idx,
            d_a_out, d_b_out);
    }
    UNION_CUDA_TRY(cudaGetLastError());
    return 0;
}

// Evaluates `(A_0 * z, B_0 * z)` into a BatchMajor tile `[word_start, word_start + tile_words)`.
inline int eval_ab_tile_from_q_gpu(
    const F128* d_q,
    const std::vector<UnionTableDevice>& tables,
    uint32_t nu,
    uint64_t word_start,
    uint64_t tile_words,
    F128* d_a_tile,
    F128* d_b_tile,
    cudaStream_t stream)
{
    if (tile_words == 0) return 0;
    UNION_CUDA_TRY(cudaMemsetAsync(d_a_tile, 0, tile_words * sizeof(F128), stream));
    UNION_CUDA_TRY(cudaMemsetAsync(d_b_tile, 0, tile_words * sizeof(F128), stream));

    const uint64_t tile_end = word_start + tile_words;
    const uint64_t* d_q_u64 = reinterpret_cast<const uint64_t*>(d_q);

    for (const auto& t : tables) {
        if (t.n_t == 0 || t.used_cols == 0) continue;
        uint64_t slot_end = t.padded_word_start + ((uint64_t)t.used_cols << nu);
        if (slot_end <= word_start || t.padded_word_start >= tile_end) continue;

        uint64_t ov_start = std::max(word_start, t.padded_word_start);
        uint64_t ov_end = std::min(tile_end, slot_end);
        uint32_t c0 = (uint32_t)((ov_start - t.padded_word_start) >> nu);
        uint32_t c1 = (uint32_t)((ov_end - 1ull - t.padded_word_start) >> nu);

        uint64_t r0 = 0ull;
        uint64_t r1_excl = t.n_t;
        if (c0 == c1) {
            uint64_t col_word_base = t.padded_word_start + ((uint64_t)c0 << nu);
            r0 = (ov_start > col_word_base) ? (ov_start - col_word_base) : 0ull;
            r1_excl = std::min<uint64_t>(t.n_t, ov_end - col_word_base);
            if (r0 >= r1_excl) continue;
        }

        uint64_t row_span = r1_excl - r0;
        unsigned tpb = (row_span >= 4096ull) ? 256u : 64u;
        dim3 grid((unsigned)((row_span + tpb - 1) / tpb), c1 - c0 + 1u);
        if (t.d_ab_col_group_ptr && t.d_ab_groups && t.d_ab_ops) {
            zc_eval_ab_shiftmask_2d_kernel<0><<<grid, tpb, 0, stream>>>(
                d_q_u64, t.dense_word_start, t.padded_word_start, t.n_t, nu,
                c0, c1, r0, r1_excl, ov_start, ov_end, word_start,
                t.d_ab_col_group_ptr, t.d_ab_groups, t.d_ab_ops,
                d_a_tile, d_b_tile);
        } else {
            zc_eval_ab_table_2d_kernel<0><<<grid, tpb, 0, stream>>>(
                d_q_u64, t.dense_word_start, t.padded_word_start, t.n_t, t.used_cols, nu,
                c0, c1, r0, r1_excl, ov_start, ov_end, word_start,
                t.a_num_rows, t.d_a_row_ptr, t.d_a_col_idx,
                t.b_num_rows, t.d_b_row_ptr, t.d_b_col_idx,
                d_a_tile, d_b_tile);
        }
    }
    UNION_CUDA_TRY(cudaGetLastError());
    return 0;
}

// ---- Round 1 GPU Kernels (Shift-Reduce AB + Two-Bank Extract C) -------------

__device__ __forceinline__ uint8_t zc_gf8_reduce_u16(uint16_t p) {
    uint16_t h = p >> 8;
    uint16_t t = (p & 0xff) ^ h ^ (uint16_t)(h << 1) ^ (uint16_t)(h << 3) ^ (uint16_t)(h << 4);
    uint16_t h2 = t >> 8;
    return (uint8_t)((t & 0xff) ^ h2 ^ (uint16_t)(h2 << 1) ^ (uint16_t)(h2 << 3) ^ (uint16_t)(h2 << 4));
}

__device__ __forceinline__ F128 zc_mul_gamma(F128 z) {
    uint64_t mask = (uint64_t)0 - (z.hi >> 63);
    return F128{(z.lo << 1) ^ (0x87ull & mask), (z.hi << 1) | (z.lo >> 63)};
}

// Exact 64-bit unsigned division by runtime-invariant divisor d >= 1 (Granlund-Montgomery).
// Eliminates slow 64-bit integer divisions inside GPU hot loops.
struct FastDivU64 {
    uint64_t d;
    uint64_t mult;
    uint32_t shift;
    uint32_t is_pow2;

    static inline FastDivU64 make(uint64_t d) {
        FastDivU64 f{};
        f.d = d;
        if ((d & (d - 1ull)) == 0ull) {
            f.is_pow2 = 1u;
            f.shift = (d > 1ull) ? (uint32_t)__builtin_ctzll(d) : 0u;
            f.mult = 0ull;
        } else {
            f.is_pow2 = 0u;
            uint32_t p = 63u - (uint32_t)__builtin_clzll(d);
            uint64_t diff = (p == 63u) ? (0ull - d) : ((1ull << (p + 1u)) - d);
            f.mult = (uint64_t)(((__uint128_t)diff << 64) / d) + 1ull;
            f.shift = p;
        }
        return f;
    }

    __device__ __forceinline__ uint64_t div(uint64_t n) const {
        if (is_pow2) return n >> shift;
        uint64_t t = __umul64hi(mult, n);
        return (t + ((n - t) >> 1)) >> shift;
    }
};

// Reduce a degree-<=21 GF(2)[x] polynomial mod AES poly 0x11b (x^8 + x^4 + x^3 + x + 1).
// Since x^16 == (0x1b)^2 == 0x5e (mod 0x11b), folding (p >> 16) * 0x5e into (p & 0xffff)
// fits strictly in 16 bits, then zc_gf8_reduce_u16 completes the reduction bit-identically.
__device__ __forceinline__ uint8_t zc_gf8_reduce_u22(uint32_t p) {
    uint64_t lo16 = clmad_lo((uint64_t)(p >> 16), 0x5eull, (uint64_t)(p & 0xffffu));
    return zc_gf8_reduce_u16((uint16_t)lo16);
}

__device__ __forceinline__ F128 zc_warp_xor_reduce(F128 v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.lo ^= __shfl_down_sync(0xffffffffu, v.lo, off);
        v.hi ^= __shfl_down_sync(0xffffffffu, v.hi, off);
    }
    return v;
}

template <int Tag = 0>
__global__ void zc_scale_f128_kernel(F128* __restrict__ data, F128 scalar, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = ghash_mul_karatsuba(data[i], scalar);
}

// Warp-shuffle F2-linear phi_8 lookup (0 SMEM, 0 bank conflicts).
// Lanes 0..15 hold d_phi[lane]; lanes 16..31 hold d_phi[(lane - 16) << 4].
__device__ __forceinline__ F128 zc_phi8_shfl_load(const F128* __restrict__ d_phi, int lane) {
    uint32_t idx = (lane < 16) ? (uint32_t)lane : ((uint32_t)(lane - 16) << 4);
    ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(d_phi) + idx);
    return F128{v.x, v.y};
}

__device__ __forceinline__ F128 zc_phi8_shfl(F128 my_phi, uint32_t idx) {
    uint32_t lo_src = idx & 15u;
    uint32_t hi_src = 16u + ((idx >> 4) & 15u);
    u64 lo = __shfl_sync(0xffffffffu, my_phi.lo, lo_src)
           ^ __shfl_sync(0xffffffffu, my_phi.lo, hi_src);
    u64 hi = __shfl_sync(0xffffffffu, my_phi.hi, lo_src)
           ^ __shfl_sync(0xffffffffu, my_phi.hi, hi_src);
    return F128{lo, hi};
}

// Parity-split warp-shuffle phi_8 lookup for C-side extraction (1 shuffle per mask):
// Lanes 0..15 hold d_phi[spread_even(lane)] (bits 0,2,4,6);
// lanes 16..31 hold d_phi[spread_odd(lane - 16)] (bits 1,3,5,7).
__device__ __forceinline__ F128 zc_phi8_parity_load(const F128* __restrict__ d_phi, int lane) {
    uint32_t n = (uint32_t)(lane & 15);
    uint32_t spread = (n & 1u) | ((n & 2u) << 1) | ((n & 4u) << 2) | ((n & 8u) << 3);
    uint32_t idx = (lane < 16) ? spread : (spread << 1);
    ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(d_phi) + idx);
    return F128{v.x, v.y};
}

__device__ __forceinline__ F128 zc_phi8_parity_even(F128 my_phi, uint32_t byte_val) {
    uint32_t src = (byte_val & 1u) | ((byte_val >> 1) & 2u)
                 | ((byte_val >> 2) & 4u) | ((byte_val >> 3) & 8u);
    return F128{__shfl_sync(0xffffffffu, my_phi.lo, src),
                __shfl_sync(0xffffffffu, my_phi.hi, src)};
}

__device__ __forceinline__ F128 zc_phi8_parity_odd(F128 my_phi, uint32_t byte_val) {
    uint32_t src = 16u + (((byte_val >> 1) & 1u) | ((byte_val >> 2) & 2u)
                        | ((byte_val >> 3) & 4u) | ((byte_val >> 4) & 8u));
    return F128{__shfl_sync(0xffffffffu, my_phi.lo, src),
                __shfl_sync(0xffffffffu, my_phi.hi, src)};
}

// Processes a tile of `(a_tile, b_tile)` spanning outer windows `[win_start, win_start + num_wins)`.
// One warp handles 1 outer window (64 words = 16 b_med chunks x 64 bytes), 32 lanes handle
// output lanes `{lane, lane + 32}`.
// Accumulates into `d_raw_ab[64]`.
template <int W = 4>
__global__ void __launch_bounds__(W * 32, 7) zc_round1_ab_tile_kernel(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ b_packed,
    const PaddingRunDev* __restrict__ d_padding_runs,
    uint32_t num_padding_runs,
    const F128* __restrict__ d_eq_lo_scaled,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const uint64_t* __restrict__ d_t0,    // 256 * 8 u64 (16 KiB, L1-resident via __ldg)
    const uint8_t* __restrict__ /*d_f8mul*/,  // unused: register clmad GF(2^8) mul
    const F128* __restrict__ d_phi,       // 256 F128 (warp-shuffled via F2-linearity)
    uint64_t win_start,
    uint64_t num_wins,
    F128* __restrict__ d_raw_ab)
{
    __shared__ PaddingRunDev s_pruns[ZC_PRUN_SMEM_MAX];
    alignas(16) __shared__ uint64_t s_wbuf[W * 128];

    if (num_padding_runs <= ZC_PRUN_SMEM_MAX) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_padding_runs);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_pruns);
        const uint32_t n_u32 = num_padding_runs * (uint32_t)(sizeof(PaddingRunDev) / sizeof(uint32_t));
        for (uint32_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            dst_u32[i] = __ldg(&src_u32[i]);
        }
    }
    __syncthreads();
    const PaddingRunDev* pruns = (num_padding_runs <= ZC_PRUN_SMEM_MAX) ? s_pruns : d_padding_runs;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint64_t* wbuf = s_wbuf + wid * 128;
    const uint8_t* wbuf_u8 = reinterpret_cast<const uint8_t*>(wbuf);
    const F128 my_phi = zc_phi8_shfl_load(d_phi, lane);
    const ulonglong2* eq_lo_u2 = reinterpret_cast<const ulonglong2*>(d_eq_lo_scaled);
    const ulonglong2* eq_hi_u2 = reinterpret_cast<const ulonglong2*>(d_eq_hi);

    F128 pab0{0, 0}, pab1{0, 0};

    const uint64_t total_warps = (uint64_t)gridDim.x * W;
    const uint64_t warp_id = (uint64_t)blockIdx.x * W + wid;

    for (uint64_t local_w = warp_id; local_w < num_wins; local_w += total_warps) {
        uint64_t x_outer = win_start + local_w;
        uint8_t n_b_med = zc_eval_b_med_count(pruns, num_padding_runs, x_outer);
        if (n_b_med == 0) continue;

        F128 chunk0{0, 0}, chunk1{0, 0};
        uint64_t win_byte_base = local_w * 1024ull;

        for (int j = (int)n_b_med - 1; j >= 0; j--) {
            uint64_t base = win_byte_base + (uint64_t)j * 64ull;
            uint64_t my_scol = 0ull;
            if (lane < 16) {
                const uint8_t* ptr = (lane < 8) ? a_packed : b_packed;
                my_scol = __ldcs(reinterpret_cast<const uint64_t*>(ptr + base) + (lane & 7));
            }

            #pragma unroll 1
            for (int r = 0; r < 4; r++) {
                int bld = lane + 32 * r;
                int cl = bld >> 4;
                int win = bld & 15;
                int wt = win >> 3;
                int wcol = win & 7;
                uint64_t src = __shfl_sync(0xffffffffu, my_scol, (wt << 3) | cl);
                uint64_t word = 0ull;
                if (src != 0ull) {
#pragma unroll
                    for (int b = 0; b < 8; b++) {
                        uint32_t val = (uint32_t)((src >> (8 * b)) & 0xffu);
                        if (val != 0u) {
                            word ^= __ldg(&d_t0[(val << 3) + (wcol ^ b)]);
                        }
                    }
                }
                wbuf[bld] = word;
            }
            __syncwarp();

            uint64_t acc0 = 0, acc1 = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint8_t* wcb = wbuf_u8 + k * 128;
                uint64_t aL = (uint64_t)wcb[lane];
                uint64_t aH = (uint64_t)wcb[32 + lane];
                uint64_t bL = (uint64_t)wcb[64 + lane];
                uint64_t bH = (uint64_t)wcb[96 + lane];
                acc0 = clmad_lo(aL << k, bL, acc0);
                acc1 = clmad_lo(aH << k, bH, acc1);
            }
            __syncwarp();
            chunk0 = f128_add(zc_mul_gamma(chunk0), zc_phi8_shfl(my_phi, zc_gf8_reduce_u22((uint32_t)acc0)));
            chunk1 = f128_add(zc_mul_gamma(chunk1), zc_phi8_shfl(my_phi, zc_gf8_reduce_u22((uint32_t)acc1)));
        }
        uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
        ulonglong2 elo = __ldg(&eq_lo_u2[x_outer & lo_mask]);
        ulonglong2 ehi = __ldg(&eq_hi_u2[x_outer >> n_lo_bits]);
        F128 eq_o = ghash_mul_karatsuba(F128{elo.x, elo.y}, F128{ehi.x, ehi.y});
        pab0 = f128_add(pab0, ghash_mul_karatsuba(eq_o, chunk0));
        pab1 = f128_add(pab1, ghash_mul_karatsuba(eq_o, chunk1));
    }

    // Block-level XOR reduction across W warps reusing s_wbuf (zero extra SMEM).
    __syncthreads();
    F128* s_red = reinterpret_cast<F128*>(s_wbuf);
    s_red[wid * 64 + lane] = pab0;
    s_red[wid * 64 + lane + 32] = pab1;
    __syncthreads();
    if (wid == 0) {
        F128 t0 = s_red[lane];
        F128 t1 = s_red[lane + 32];
#pragma unroll
        for (int w = 1; w < W; w++) {
            t0 = f128_add(t0, s_red[w * 64 + lane]);
            t1 = f128_add(t1, s_red[w * 64 + lane + 32]);
        }
        atomicXor((unsigned long long*)&d_raw_ab[lane].lo, t0.lo);
        atomicXor((unsigned long long*)&d_raw_ab[lane].hi, t0.hi);
        atomicXor((unsigned long long*)&d_raw_ab[lane + 32].lo, t1.lo);
        atomicXor((unsigned long long*)&d_raw_ab[lane + 32].hi, t1.hi);
    }
}

// Compact dense-table Round 1 AB kernel: mirrors `zc_round1_c_extract_kernel`,
// reading `(d_a_dense, d_b_dense)` directly for columns `[c0, c0 + n_cols_chunk)`
// with zero dead padded windows.
// Uses L1-resident __ldg for d_t0 (16 KiB), warp-shuffle F2-linear phi_8, register-shuffled
// streaming witness loads, and bank-conflict-free byte LDS on s_wbuf (6 KiB SMEM/block).
template <int W = 4>
__global__ void __launch_bounds__(W * 32, 7) zc_round1_ab_dense_kernel(
    const F128* __restrict__ d_a_dense,
    const F128* __restrict__ d_b_dense,
    uint64_t dense_base,
    uint64_t padded_word_start,
    uint64_t n_t,
    uint32_t c0,
    uint32_t n_cols_chunk,
    uint32_t nu,
    FastDivU64 wins_div,
    const PaddingRunDev* __restrict__ d_padding_runs,
    uint32_t num_padding_runs,
    const F128* __restrict__ d_eq_lo_scaled,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const uint64_t* __restrict__ d_t0,
    const uint8_t* __restrict__ /*d_f8mul*/,
    const F128* __restrict__ d_phi,
    F128* __restrict__ d_raw_ab)
{
    __shared__ PaddingRunDev s_pruns[ZC_PRUN_SMEM_MAX];
    alignas(16) __shared__ uint64_t s_wbuf[W * 128];

    if (num_padding_runs <= ZC_PRUN_SMEM_MAX) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_padding_runs);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_pruns);
        const uint32_t n_u32 = num_padding_runs * (uint32_t)(sizeof(PaddingRunDev) / sizeof(uint32_t));
        for (uint32_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            dst_u32[i] = __ldg(&src_u32[i]);
        }
    }
    __syncthreads();
    const PaddingRunDev* pruns = (num_padding_runs <= ZC_PRUN_SMEM_MAX) ? s_pruns : d_padding_runs;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint64_t* wbuf = s_wbuf + wid * 128;
    const uint8_t* wbuf_u8 = reinterpret_cast<const uint8_t*>(wbuf);
    const F128 my_phi = zc_phi8_shfl_load(d_phi, lane);
    const uint64_t* a_u64 = reinterpret_cast<const uint64_t*>(d_a_dense);
    const uint64_t* b_u64 = reinterpret_cast<const uint64_t*>(d_b_dense);
    const ulonglong2* eq_lo_u2 = reinterpret_cast<const ulonglong2*>(d_eq_lo_scaled);
    const ulonglong2* eq_hi_u2 = reinterpret_cast<const ulonglong2*>(d_eq_hi);

    F128 pab0{0, 0}, pab1{0, 0};

    const uint64_t wins_per_col = wins_div.d;
    const uint64_t total_col_wins = (uint64_t)n_cols_chunk * wins_per_col;
    const uint64_t total_warps = (uint64_t)gridDim.x * W;
    const uint64_t warp_id = (uint64_t)blockIdx.x * W + wid;

    for (uint64_t idx = warp_id; idx < total_col_wins; idx += total_warps) {
        uint64_t c_rel = wins_div.div(idx);
        uint64_t rw = idx - c_rel * wins_per_col;
        uint64_t col = (uint64_t)c0 + c_rel;
        uint64_t row_base = rw * 64ull;
        uint64_t x_outer = (padded_word_start + (col << nu) + row_base) >> 6;
        uint8_t n_b_med = zc_eval_b_med_count(pruns, num_padding_runs, x_outer);
        if (n_b_med == 0) continue;

        F128 chunk0{0, 0}, chunk1{0, 0};
        uint64_t q_base_u64 = (dense_base + c_rel * n_t + row_base) << 1;
        uint32_t valid_words = (row_base < n_t)
            ? (uint32_t)((n_t - row_base < 64ull) ? (n_t - row_base) : 64ull)
            : 0u;

        for (int j = (int)n_b_med - 1; j >= 0; j--) {
            uint64_t my_scol = 0ull;
            if (lane < 16) {
                uint32_t w_idx = ((uint32_t)j << 2) + (uint32_t)((lane & 7) >> 1);
                if (w_idx < valid_words) {
                    const uint64_t* src_u64 = (lane < 8) ? a_u64 : b_u64;
                    my_scol = __ldcs(&src_u64[q_base_u64 + ((uint32_t)j << 3) + (uint32_t)(lane & 7)]);
                }
            }

            #pragma unroll 1
            for (int r = 0; r < 4; r++) {
                int bld = lane + 32 * r;
                int cl = bld >> 4;
                int win = bld & 15;
                int wt = win >> 3;
                int wcol = win & 7;
                uint64_t src = __shfl_sync(0xffffffffu, my_scol, (wt << 3) | cl);
                uint64_t word = 0ull;
                if (src != 0ull) {
#pragma unroll
                    for (int b = 0; b < 8; b++) {
                        uint32_t val = (uint32_t)((src >> (8 * b)) & 0xffu);
                        if (val != 0u) {
                            word ^= __ldg(&d_t0[(val << 3) + (wcol ^ b)]);
                        }
                    }
                }
                wbuf[bld] = word;
            }
            __syncwarp();

            uint64_t acc0 = 0, acc1 = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint8_t* wcb = wbuf_u8 + k * 128;
                uint64_t aL = (uint64_t)wcb[lane];
                uint64_t aH = (uint64_t)wcb[32 + lane];
                uint64_t bL = (uint64_t)wcb[64 + lane];
                uint64_t bH = (uint64_t)wcb[96 + lane];
                acc0 = clmad_lo(aL << k, bL, acc0);
                acc1 = clmad_lo(aH << k, bH, acc1);
            }
            __syncwarp();
            chunk0 = f128_add(zc_mul_gamma(chunk0), zc_phi8_shfl(my_phi, zc_gf8_reduce_u22((uint32_t)acc0)));
            chunk1 = f128_add(zc_mul_gamma(chunk1), zc_phi8_shfl(my_phi, zc_gf8_reduce_u22((uint32_t)acc1)));
        }
        uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
        ulonglong2 elo = __ldg(&eq_lo_u2[x_outer & lo_mask]);
        ulonglong2 ehi = __ldg(&eq_hi_u2[x_outer >> n_lo_bits]);
        F128 eq_o = ghash_mul_karatsuba(F128{elo.x, elo.y}, F128{ehi.x, ehi.y});
        pab0 = f128_add(pab0, ghash_mul_karatsuba(eq_o, chunk0));
        pab1 = f128_add(pab1, ghash_mul_karatsuba(eq_o, chunk1));
    }

    __syncthreads();
    F128* s_red = reinterpret_cast<F128*>(s_wbuf);
    s_red[wid * 64 + lane] = pab0;
    s_red[wid * 64 + lane + 32] = pab1;
    __syncthreads();
    if (wid == 0) {
        F128 t0 = s_red[lane];
        F128 t1 = s_red[lane + 32];
#pragma unroll
        for (int w = 1; w < W; w++) {
            t0 = f128_add(t0, s_red[w * 64 + lane]);
            t1 = f128_add(t1, s_red[w * 64 + lane + 32]);
        }
        atomicXor((unsigned long long*)&d_raw_ab[lane].lo, t0.lo);
        atomicXor((unsigned long long*)&d_raw_ab[lane].hi, t0.hi);
        atomicXor((unsigned long long*)&d_raw_ab[lane + 32].lo, t1.lo);
        atomicXor((unsigned long long*)&d_raw_ab[lane + 32].hi, t1.hi);
    }
}

// Processes C-side two-bank extract directly from `d_q` using `BooleanDenseSlotDev`.
// One warp per `(slot s, used_col c, row_outer)` window `[x_outer]`, 32 lanes handle `{lane, lane + 32}`.
template <int W = 4>
__global__ void __launch_bounds__(W * 32, 6) zc_round1_c_extract_kernel(
    const F128* __restrict__ d_q,
    uint64_t dense_word_start,
    uint64_t padded_word_start,
    uint64_t n_t,
    uint32_t used_cols,
    uint32_t nu,
    FastDivU64 wins_div,
    const PaddingRunDev* __restrict__ d_padding_runs,
    uint32_t num_padding_runs,
    const F128* __restrict__ d_eq_lo_scaled,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const F128* __restrict__ d_phi,
    F128* __restrict__ d_raw_c0,
    F128* __restrict__ d_raw_c1)
{
    __shared__ PaddingRunDev s_pruns[ZC_PRUN_SMEM_MAX];
    __shared__ F128 s_red[W * 128];
    if (num_padding_runs <= ZC_PRUN_SMEM_MAX) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(d_padding_runs);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_pruns);
        const uint32_t n_u32 = num_padding_runs * (uint32_t)(sizeof(PaddingRunDev) / sizeof(uint32_t));
        for (uint32_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            dst_u32[i] = __ldg(&src_u32[i]);
        }
    }
    __syncthreads();
    const PaddingRunDev* pruns = (num_padding_runs <= ZC_PRUN_SMEM_MAX) ? s_pruns : d_padding_runs;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const F128 my_phi = zc_phi8_parity_load(d_phi, lane);
    const uint64_t* q_u64 = reinterpret_cast<const uint64_t*>(d_q);
    const ulonglong2* eq_lo_u2 = reinterpret_cast<const ulonglong2*>(d_eq_lo_scaled);
    const ulonglong2* eq_hi_u2 = reinterpret_cast<const ulonglong2*>(d_eq_hi);
    const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;

    const uint64_t wins_per_col = wins_div.d;
    const uint64_t total_col_wins = (uint64_t)used_cols * wins_per_col;
    const uint64_t total_warps = (uint64_t)gridDim.x * W;
    const uint64_t warp_id = (uint64_t)blockIdx.x * W + wid;

    F128 pc0_a{0, 0}, pc0_b{0, 0};
    F128 pc1_a{0, 0}, pc1_b{0, 0};

    for (uint64_t idx = warp_id; idx < total_col_wins; idx += total_warps) {
        uint64_t col = wins_div.div(idx);
        uint64_t rw = idx - col * wins_per_col;
        uint64_t row_base = rw * 64ull;
        uint64_t word_base = padded_word_start + (col << nu) + row_base;
        uint64_t x_outer = word_base >> 6;
        uint8_t n_b_med = zc_eval_b_med_count(pruns, num_padding_runs, x_outer);
        if (n_b_med == 0) continue;

        F128 ch0_a{0, 0}, ch0_b{0, 0}, ch1_a{0, 0}, ch1_b{0, 0};
        uint64_t q_base = dense_word_start + col * n_t + row_base;

        for (int j = (int)n_b_med - 1; j >= 0; j--) {
            uint64_t w_off = (uint64_t)j * 4ull;
            uint64_t my_crow = 0ull;
            if (lane < 8) {
                uint64_t r = row_base + w_off + (uint64_t)(lane >> 1);
                if (r < n_t) {
                    my_crow = __ldcs(&q_u64[((q_base + w_off) << 1) + (uint64_t)lane]);
                }
            }

            // bit_transpose_64bytes: lane `l` gets bit `l` from rows k=0..7 via warp shuffle
            uint32_t byte_a = 0u, byte_b = 0u;
#pragma unroll 1
            for (int k = 0; k < 8; k++) {
                uint64_t rk = __shfl_sync(0xffffffffu, my_crow, k);
                byte_a |= (uint32_t)(((rk >> lane) & 1ull) << k);
                byte_b |= (uint32_t)(((rk >> (lane + 32)) & 1ull) << k);
            }
            ch0_a = f128_add(zc_mul_gamma(ch0_a), zc_phi8_parity_even(my_phi, byte_a));
            ch0_b = f128_add(zc_mul_gamma(ch0_b), zc_phi8_parity_even(my_phi, byte_b));
            ch1_a = f128_add(zc_mul_gamma(ch1_a), zc_phi8_parity_odd(my_phi, byte_a));
            ch1_b = f128_add(zc_mul_gamma(ch1_b), zc_phi8_parity_odd(my_phi, byte_b));
        }
        ulonglong2 elo = __ldg(&eq_lo_u2[x_outer & lo_mask]);
        ulonglong2 ehi = __ldg(&eq_hi_u2[x_outer >> n_lo_bits]);
        F128 eq_o = ghash_mul_karatsuba(F128{elo.x, elo.y}, F128{ehi.x, ehi.y});
        pc0_a = f128_add(pc0_a, ghash_mul_karatsuba(eq_o, ch0_a));
        pc0_b = f128_add(pc0_b, ghash_mul_karatsuba(eq_o, ch0_b));
        pc1_a = f128_add(pc1_a, ghash_mul_karatsuba(eq_o, ch1_a));
        pc1_b = f128_add(pc1_b, ghash_mul_karatsuba(eq_o, ch1_b));
    }

    s_red[wid * 128 + lane] = pc0_a;
    s_red[wid * 128 + lane + 32] = pc0_b;
    s_red[wid * 128 + lane + 64] = pc1_a;
    s_red[wid * 128 + lane + 96] = pc1_b;
    __syncthreads();

    if (wid == 0) {
        F128 t0 = s_red[lane];
        F128 t1 = s_red[lane + 32];
#pragma unroll
        for (int w = 1; w < W; w++) {
            t0 = f128_add(t0, s_red[w * 128 + lane]);
            t1 = f128_add(t1, s_red[w * 128 + lane + 32]);
        }
        atomicXor((unsigned long long*)&d_raw_c0[lane].lo, t0.lo);
        atomicXor((unsigned long long*)&d_raw_c0[lane].hi, t0.hi);
        atomicXor((unsigned long long*)&d_raw_c0[lane + 32].lo, t1.lo);
        atomicXor((unsigned long long*)&d_raw_c0[lane + 32].hi, t1.hi);
    }
    if (wid == ((W >= 2) ? 1 : 0)) {
        F128 t0 = s_red[64 + lane];
        F128 t1 = s_red[96 + lane];
#pragma unroll
        for (int w = 1; w < W; w++) {
            t0 = f128_add(t0, s_red[w * 128 + 64 + lane]);
            t1 = f128_add(t1, s_red[w * 128 + 96 + lane]);
        }
        atomicXor((unsigned long long*)&d_raw_c1[lane].lo, t0.lo);
        atomicXor((unsigned long long*)&d_raw_c1[lane].hi, t0.hi);
        atomicXor((unsigned long long*)&d_raw_c1[lane + 32].lo, t1.lo);
        atomicXor((unsigned long long*)&d_raw_c1[lane + 32].hi, t1.hi);
    }
}

// ---- Round 2..m GPU Kernels (Pass 1 / Pass 2 + Sparse & Dense Tail) --------

// 4-bit nibble LUT (16 * 16 = 256 F128s = 4 KiB SMEM vs 32 KiB 8-bit LUT -> 4x occupancy).
__device__ __forceinline__ void zc_load_fold_nib_lut(
    F128* __restrict__ s_nib,
    const F128* __restrict__ d_fold_tab)
{
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        int nib = i >> 4;
        int val = i & 15;
        int byte_idx = nib >> 1;
        int tab_idx = (nib & 1) ? (val << 4) : val;
        s_nib[i] = d_fold_tab[byte_idx * 256 + tab_idx];
    }
}

__device__ __forceinline__ F128 zc_fold_row_lut4(
    const F128* __restrict__ s_nib, const uint8_t* __restrict__ row8)
{
    F128 acc{0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        uint8_t b = row8[j];
        F128 v0 = s_nib[(2 * j) * 16 + (b & 0xfu)];
        F128 v1 = s_nib[(2 * j + 1) * 16 + (b >> 4)];
        acc.lo ^= v0.lo ^ v1.lo;
        acc.hi ^= v0.hi ^ v1.hi;
    }
    return acc;
}

__device__ __forceinline__ F128 zc_fold_u64_lut4(
    const F128* __restrict__ s_nib, uint64_t w)
{
    F128 acc{0, 0};
#pragma unroll
    for (int n = 0; n < 16; n++) {
        F128 v = s_nib[n * 16 + ((w >> (4 * n)) & 0xfu)];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    return acc;
}

__device__ __forceinline__ F128 zc_fold_row_lut8(
    const F128* __restrict__ table, const uint8_t* __restrict__ row8)
{
    F128 acc{0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        F128 v = table[j * 256 + row8[j]];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    return acc;
}

__device__ __forceinline__ F128 zc_fold_u64_lut8(
    const F128* __restrict__ table, uint64_t w)
{
    F128 acc{0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        F128 v = table[j * 256 + ((w >> (8 * j)) & 0xffu)];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    return acc;
}

// Compact dense-table Pass 1 kernel (Round 2 + deferred Round 3): reads `(d_a_dense, d_b_dense)`
// directly for columns `[c0, c0 + n_cols_chunk)` with O(1) indexing and zero binary search.
template <int Tag = 0>
__global__ void zc_pass1_round23_dense_kernel(
    const F128* __restrict__ d_a_dense,
    const F128* __restrict__ d_b_dense,
    uint64_t dense_base,
    uint64_t padded_word_start,
    uint64_t n_t,
    uint32_t c0,
    uint32_t n_cols_chunk,
    uint32_t nu,
    FastDivU64 groups_div,
    const F128* __restrict__ d_fold_tab,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128 kappa,
    F128* __restrict__ d_out_p1,
    F128* __restrict__ d_out_pinf,
    F128* __restrict__ d_out_w6)
{
    __shared__ F128 s_nib[16 * 16]; // 4 KiB
    __shared__ F128 s_wred[8][8];   // 1 KiB (up to 8 warps = 256 threads)
    zc_load_fold_nib_lut(s_nib, d_fold_tab);
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 p1_e{}, pi_e{}, p1_o{}, pi_o{}, w0{}, w1{}, w2{}, w3{};

    uint64_t groups_per_col = groups_div.d;
    uint64_t total_groups = (uint64_t)n_cols_chunk * groups_per_col;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t idx = tid; idx < total_groups; idx += stride) {
        uint64_t c_rel = groups_div.div(idx);
        uint64_t gu = idx - c_rel * groups_per_col;
        uint64_t col = (uint64_t)c0 + c_rel;
        uint64_t u = ((padded_word_start + (col << nu)) >> 1) + gu;
        uint64_t po = 2ull * u + 1ull;
        uint64_t row0 = 2ull * gu;
        uint64_t row1 = row0 + 1ull;
        uint64_t q_base = dense_base + c_rel * n_t;

        F128 wa0 = d_a_dense[q_base + row0];
        F128 wb0 = d_b_dense[q_base + row0];
        F128 a0 = zc_fold_u64_lut4(s_nib, wa0.lo);
        F128 a1 = zc_fold_u64_lut4(s_nib, wa0.hi);
        F128 b0 = zc_fold_u64_lut4(s_nib, wb0.lo);
        F128 b1 = zc_fold_u64_lut4(s_nib, wb0.hi);

        bool od_ok = (row1 < n_t);
        F128 a2{0, 0}, a3{0, 0}, b2{0, 0}, b3{0, 0};
        if (od_ok) {
            F128 wa1 = d_a_dense[q_base + row1];
            F128 wb1 = d_b_dense[q_base + row1];
            a2 = zc_fold_u64_lut4(s_nib, wa1.lo);
            a3 = zc_fold_u64_lut4(s_nib, wa1.hi);
            b2 = zc_fold_u64_lut4(s_nib, wb1.lo);
            b3 = zc_fold_u64_lut4(s_nib, wb1.hi);
        }

        F128 wt = ghash_mul_karatsuba(d_eq_lo[po & lo_mask], d_eq_hi[po >> n_lo_bits]);
        F128 a0w = ghash_mul_karatsuba(wt, a0);
        F128 a1w = ghash_mul_karatsuba(wt, a1);
        F128 a2w = ghash_mul_karatsuba(wt, a2);
        F128 a3w = ghash_mul_karatsuba(wt, a3);

        f256_xor(p1_e, mul_unreduced_karatsuba(a1w, b1));
        f256_xor(pi_e, mul_unreduced_karatsuba(f128_add(a0w, a1w), f128_add(b0, b1)));
        if (od_ok) {
            f256_xor(p1_o, mul_unreduced_karatsuba(a3w, b3));
            f256_xor(pi_o, mul_unreduced_karatsuba(f128_add(a2w, a3w), f128_add(b2, b3)));
            f256_xor(w0, mul_unreduced_karatsuba(a2w, b2));
        }
        F128 e_aw = f128_add(a0w, a2w), e_b = f128_add(b0, b2);
        F128 o_aw = f128_add(a1w, a3w), o_b = f128_add(b1, b3);
        f256_xor(w1, mul_unreduced_karatsuba(e_aw, e_b));
        f256_xor(w2, mul_unreduced_karatsuba(o_aw, o_b));
        f256_xor(w3, mul_unreduced_karatsuba(f128_add(e_aw, o_aw), f128_add(e_b, o_b)));
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    F128 vals[8] = {
        f256_reduce(p1_e), f256_reduce(pi_e),
        f256_reduce(p1_o), f256_reduce(pi_o),
        f256_reduce(w0), f256_reduce(w1), f256_reduce(w2), f256_reduce(w3)
    };
#pragma unroll
    for (int k = 0; k < 8; k++) {
        F128 vr = zc_warp_xor_reduce(vals[k]);
        if (lane == 0) s_wred[k][wid] = vr;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        F128 acc8[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            F128 s = s_wred[k][0];
            for (int w = 1; w < n_warps; w++) s = f128_add(s, s_wred[k][w]);
            acc8[k] = s;
        }
        F128 pe1 = acc8[0], pei = acc8[1];
        F128 po1 = acc8[2], poi = acc8[3];
        F128 m1 = f128_add(ghash_mul_karatsuba(kappa, pe1), po1);
        F128 mi = f128_add(ghash_mul_karatsuba(kappa, pei), poi);
        atomicXor((unsigned long long*)&d_out_p1->lo, m1.lo);
        atomicXor((unsigned long long*)&d_out_p1->hi, m1.hi);
        atomicXor((unsigned long long*)&d_out_pinf->lo, mi.lo);
        atomicXor((unsigned long long*)&d_out_pinf->hi, mi.hi);

        for (int k = 0; k < 6; k++) {
            atomicXor((unsigned long long*)&d_out_w6[k].lo, acc8[2 + k].lo);
            atomicXor((unsigned long long*)&d_out_w6[k].hi, acc8[2 + k].hi);
        }
    }
}

// Compact dense-table Pass 2 kernel (4->1 fold + Round 4 message): reads `(d_a_dense, d_b_dense)`
// directly with O(1) `d_col_dst_base[c_rel]` output indexing and zero binary search.
template <int Tag = 0>
__global__ void zc_pass2_fold4_dense_kernel(
    const F128* __restrict__ d_a_dense,
    const F128* __restrict__ d_b_dense,
    uint64_t dense_base,
    uint64_t padded_word_start,
    uint64_t n_t,
    uint32_t c0,
    uint32_t n_cols_chunk,
    uint32_t nu,
    FastDivU64 pairs_div,
    const uint64_t* __restrict__ d_col_dst_base,
    const F128* __restrict__ d_fold_tab,
    F128 l0, F128 l1, F128 l2, F128 l3,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    F128* __restrict__ d_m4_1,
    F128* __restrict__ d_m4_inf)
{
    __shared__ F128 s_nib4[4][256]; // 16 KiB pre-scaled 4-bit nibble LUTs for l0..l3
    __shared__ F128 s_wred[2][8];   // 256 B
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        int nib = i >> 4;
        int val = i & 15;
        int byte_idx = nib >> 1;
        int tab_idx = (nib & 1) ? (val << 4) : val;
        F128 base = d_fold_tab[byte_idx * 256 + tab_idx];
        s_nib4[0][i] = ghash_mul_karatsuba(l0, base);
        s_nib4[1][i] = ghash_mul_karatsuba(l1, base);
        s_nib4[2][i] = ghash_mul_karatsuba(l2, base);
        s_nib4[3][i] = ghash_mul_karatsuba(l3, base);
    }
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint64_t pairs_per_col = pairs_div.d;
    uint64_t total_pairs = (uint64_t)n_cols_chunk * pairs_per_col;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    F256 m1_acc{}, mi_acc{};

    auto fold_grp = [&](uint64_t q_base, uint64_t r0, F128& out_a, F128& out_b) {
        if (r0 >= n_t) {
            out_a = F128{0, 0};
            out_b = F128{0, 0};
            return;
        }
        F128 wa0 = d_a_dense[q_base + r0];
        F128 wb0 = d_b_dense[q_base + r0];
        F128 sa = f128_add(zc_fold_u64_lut4(s_nib4[0], wa0.lo), zc_fold_u64_lut4(s_nib4[1], wa0.hi));
        F128 sb = f128_add(zc_fold_u64_lut4(s_nib4[0], wb0.lo), zc_fold_u64_lut4(s_nib4[1], wb0.hi));
        if (r0 + 1ull < n_t) {
            F128 wa1 = d_a_dense[q_base + r0 + 1ull];
            F128 wb1 = d_b_dense[q_base + r0 + 1ull];
            sa = f128_add(sa, f128_add(zc_fold_u64_lut4(s_nib4[2], wa1.lo), zc_fold_u64_lut4(s_nib4[3], wa1.hi)));
            sb = f128_add(sb, f128_add(zc_fold_u64_lut4(s_nib4[2], wb1.lo), zc_fold_u64_lut4(s_nib4[3], wb1.hi)));
        }
        out_a = sa;
        out_b = sb;
    };

    for (uint64_t idx = tid; idx < total_pairs; idx += stride) {
        uint64_t c_rel = pairs_div.div(idx);
        uint64_t kp = idx - c_rel * pairs_per_col;
        uint64_t col = (uint64_t)c0 + c_rel;
        uint64_t p = ((padded_word_start + (col << nu)) >> 2) + kp;
        uint64_t q_base = dense_base + c_rel * n_t;
        uint64_t r0 = 4ull * kp;

        F128 ae, be, ao, bo;
        fold_grp(q_base, r0, ae, be);
        fold_grp(q_base, r0 + 2ull, ao, bo);

        uint64_t dst_slot = d_col_dst_base[c_rel] + 2ull * kp;
        d_a_out[dst_slot] = ae;
        d_a_out[dst_slot + 1] = ao;
        d_b_out[dst_slot] = be;
        d_b_out[dst_slot + 1] = bo;

        F128 ew = ghash_mul_karatsuba(d_eq_lo[p & lo_mask], d_eq_hi[p >> n_lo_bits]);
        f256_xor(m1_acc, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(ao, bo)));
        f256_xor(mi_acc, mul_unreduced_karatsuba(
                             ew, ghash_mul_karatsuba(f128_add(ae, ao), f128_add(be, bo))));
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    F128 r1 = zc_warp_xor_reduce(f256_reduce(m1_acc));
    F128 ri = zc_warp_xor_reduce(f256_reduce(mi_acc));
    if (lane == 0) {
        s_wred[0][wid] = r1;
        s_wred[1][wid] = ri;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        F128 sm1 = s_wred[0][0], smi = s_wred[1][0];
        for (int w = 1; w < n_warps; w++) {
            sm1 = f128_add(sm1, s_wred[0][w]);
            smi = f128_add(smi, s_wred[1][w]);
        }
        atomicXor((unsigned long long*)&d_m4_1->lo, sm1.lo);
        atomicXor((unsigned long long*)&d_m4_1->hi, sm1.hi);
        atomicXor((unsigned long long*)&d_m4_inf->lo, smi.lo);
        atomicXor((unsigned long long*)&d_m4_inf->hi, smi.hi);
    }
}

// Compact dense-table Round 2 fold kernel (fallback when `!use_2pass`).
template <int Tag = 0>
__global__ void zc_round2_fold_dense_kernel(
    const F128* __restrict__ d_a_dense,
    const F128* __restrict__ d_b_dense,
    uint64_t dense_base,
    FastDivU64 nt_div,
    uint32_t n_cols_chunk,
    const uint64_t* __restrict__ d_col_dst_base,
    const F128* __restrict__ d_fold_tab,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out)
{
    __shared__ F128 s_nib[16 * 16];
    zc_load_fold_nib_lut(s_nib, d_fold_tab);
    __syncthreads();

    uint64_t n_t = nt_div.d;
    uint64_t total_words = (uint64_t)n_cols_chunk * n_t;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = tid; idx < total_words; idx += stride) {
        uint64_t c_rel = nt_div.div(idx);
        uint64_t row = idx - c_rel * n_t;
        F128 wa = d_a_dense[dense_base + idx];
        F128 wb = d_b_dense[dense_base + idx];
        uint64_t dst = d_col_dst_base[c_rel] + 2ull * row;
        d_a_out[dst] = zc_fold_u64_lut4(s_nib, wa.lo);
        d_a_out[dst + 1] = zc_fold_u64_lut4(s_nib, wa.hi);
        d_b_out[dst] = zc_fold_u64_lut4(s_nib, wb.lo);
        d_b_out[dst + 1] = zc_fold_u64_lut4(s_nib, wb.hi);
    }
}

// Pass 1 streaming kernel: processes a tile `[group_tile_start, group_tile_start + num_groups_in_tile)`
// where each group u = [4u, 4u+1, 4u+2, 4u+3] corresponds to 2 F128 words in `(a_tile, b_tile)`.
// `d_group_live_flags[u]` bits: bit0 = pair(2u) live, bit1 = pair(2u+1) live (or interval checks).
// Accumulates 8 F128 sums per block into `d_part_8[blockIdx.x * 8 + k]`.
template <int Tag = 0>
__global__ void zc_pass1_round23_tile_kernel(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ b_packed,
    const F128* __restrict__ d_fold_tab, // 8 * 256
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128 kappa,
    const IntervalU64* __restrict__ d_pair_ivs,
    uint32_t num_pair_ivs,
    uint64_t group_tile_start,
    uint64_t tile_groups,
    F128* __restrict__ d_out_p1,
    F128* __restrict__ d_out_pinf,
    F128* __restrict__ d_out_w6)
{
    __shared__ F128 s_nib[16 * 16]; // 4 KiB
    __shared__ F128 s_wred[8][8];   // 1 KiB
    zc_load_fold_nib_lut(s_nib, d_fold_tab);
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 p1_e{}, pi_e{}, p1_o{}, pi_o{}, w0{}, w1{}, w2{}, w3{};

    auto pair_is_live = [&](uint64_t p) -> bool {
        uint32_t lo = 0, hi = num_pair_ivs;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_pair_ivs[mid].end <= p) lo = mid + 1;
            else hi = mid;
        }
        return (lo < num_pair_ivs) && (d_pair_ivs[lo].start <= p);
    };

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t lu = tid; lu < tile_groups; lu += stride) {
        uint64_t u = group_tile_start + lu;
        uint64_t pe = 2ull * u;
        uint64_t po = pe + 1ull;
        bool ev_ok = pair_is_live(pe);
        bool od_ok = pair_is_live(po);
        if (!ev_ok && !od_ok) continue;

        F128 a0{0, 0}, a1{0, 0}, b0{0, 0}, b1{0, 0};
        F128 a2{0, 0}, a3{0, 0}, b2{0, 0}, b3{0, 0};
        if (ev_ok) {
            uint64_t x0 = 4ull * lu;
            a0 = zc_fold_row_lut4(s_nib, a_packed + x0 * 8ull);
            a1 = zc_fold_row_lut4(s_nib, a_packed + (x0 + 1ull) * 8ull);
            b0 = zc_fold_row_lut4(s_nib, b_packed + x0 * 8ull);
            b1 = zc_fold_row_lut4(s_nib, b_packed + (x0 + 1ull) * 8ull);
        }
        if (od_ok) {
            uint64_t x2 = 4ull * lu + 2ull;
            a2 = zc_fold_row_lut4(s_nib, a_packed + x2 * 8ull);
            a3 = zc_fold_row_lut4(s_nib, a_packed + (x2 + 1ull) * 8ull);
            b2 = zc_fold_row_lut4(s_nib, b_packed + x2 * 8ull);
            b3 = zc_fold_row_lut4(s_nib, b_packed + (x2 + 1ull) * 8ull);
        }
        F128 wt = ghash_mul_karatsuba(d_eq_lo[po & lo_mask], d_eq_hi[po >> n_lo_bits]);
        F128 a0w = ghash_mul_karatsuba(wt, a0);
        F128 a1w = ghash_mul_karatsuba(wt, a1);
        F128 a2w = ghash_mul_karatsuba(wt, a2);
        F128 a3w = ghash_mul_karatsuba(wt, a3);

        if (ev_ok) {
            f256_xor(p1_e, mul_unreduced_karatsuba(a1w, b1));
            f256_xor(pi_e, mul_unreduced_karatsuba(f128_add(a0w, a1w), f128_add(b0, b1)));
        }
        if (od_ok) {
            f256_xor(p1_o, mul_unreduced_karatsuba(a3w, b3));
            f256_xor(pi_o, mul_unreduced_karatsuba(f128_add(a2w, a3w), f128_add(b2, b3)));
            f256_xor(w0, mul_unreduced_karatsuba(a2w, b2));
        }
        F128 e_aw = f128_add(a0w, a2w), e_b = f128_add(b0, b2);
        F128 o_aw = f128_add(a1w, a3w), o_b = f128_add(b1, b3);
        f256_xor(w1, mul_unreduced_karatsuba(e_aw, e_b));
        f256_xor(w2, mul_unreduced_karatsuba(o_aw, o_b));
        f256_xor(w3, mul_unreduced_karatsuba(f128_add(e_aw, o_aw), f128_add(e_b, o_b)));
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    F128 vals[8] = {
        f256_reduce(p1_e), f256_reduce(pi_e),
        f256_reduce(p1_o), f256_reduce(pi_o),
        f256_reduce(w0), f256_reduce(w1), f256_reduce(w2), f256_reduce(w3)
    };
#pragma unroll
    for (int k = 0; k < 8; k++) {
        F128 vr = zc_warp_xor_reduce(vals[k]);
        if (lane == 0) s_wred[k][wid] = vr;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        F128 acc8[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            F128 s = s_wred[k][0];
            for (int w = 1; w < n_warps; w++) s = f128_add(s, s_wred[k][w]);
            acc8[k] = s;
        }
        F128 pe1 = acc8[0], pei = acc8[1];
        F128 po1 = acc8[2], poi = acc8[3];
        F128 m1 = f128_add(ghash_mul_karatsuba(kappa, pe1), po1);
        F128 mi = f128_add(ghash_mul_karatsuba(kappa, pei), poi);
        atomicXor((unsigned long long*)&d_out_p1->lo, m1.lo);
        atomicXor((unsigned long long*)&d_out_p1->hi, m1.hi);
        atomicXor((unsigned long long*)&d_out_pinf->lo, mi.lo);
        atomicXor((unsigned long long*)&d_out_pinf->hi, mi.hi);

        for (int k = 0; k < 6; k++) {
            atomicXor((unsigned long long*)&d_out_w6[k].lo, acc8[2 + k].lo);
            atomicXor((unsigned long long*)&d_out_w6[k].hi, acc8[2 + k].hi);
        }
    }
}

// Pass 2 streaming kernel: folds groups `g = [u_start, u_end)` covered by `tile`
// via `table` and `lambda[0..3]` directly into compacted `d_a_q`, `d_b_q` (stored at
// `store_out` offsets), and simultaneously computes Round 4 message `(d_m4_1, d_m4_inf)`.
template <int Tag = 0>
__global__ void zc_pass2_fold4_tile_kernel(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ b_packed,
    uint64_t group_tile_start,
    uint64_t group_tile_end,
    const F128* __restrict__ d_fold_tab, // 8 * 256
    F128 l0, F128 l1, F128 l2, F128 l3,
    const IntervalU64* __restrict__ d_pair_cover,
    const uint64_t* __restrict__ d_store_offs, // store_out.offs (2 * out_pair_slot)
    uint32_t num_pair_cover,
    const IntervalU64* __restrict__ d_group_ivs,
    uint32_t num_group_ivs,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    F128* __restrict__ d_m4_1,
    F128* __restrict__ d_m4_inf)
{
    __shared__ F128 s_nib[16 * 16]; // 4 KiB
    __shared__ F128 s_wred[2][8];   // 256 B
    zc_load_fold_nib_lut(s_nib, d_fold_tab);
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    auto group_is_live = [&](uint64_t g) -> bool {
        uint32_t lo = 0, hi = num_group_ivs;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_group_ivs[mid].end <= g) lo = mid + 1;
            else hi = mid;
        }
        return (lo < num_group_ivs) && (d_group_ivs[lo].start <= g);
    };

    auto fold_group = [&](uint64_t g, F128& out_a, F128& out_b) {
        if (!group_is_live(g)) {
            out_a = F128{0, 0};
            out_b = F128{0, 0};
            return;
        }
        uint64_t local_g = g - group_tile_start;
        const uint8_t* ap = a_packed + local_g * 32ull;
        const uint8_t* bp = b_packed + local_g * 32ull;
        F128 a0 = zc_fold_row_lut4(s_nib, ap + 0);
        F128 a1 = zc_fold_row_lut4(s_nib, ap + 8);
        F128 a2 = zc_fold_row_lut4(s_nib, ap + 16);
        F128 a3 = zc_fold_row_lut4(s_nib, ap + 24);
        F128 b0 = zc_fold_row_lut4(s_nib, bp + 0);
        F128 b1 = zc_fold_row_lut4(s_nib, bp + 8);
        F128 b2 = zc_fold_row_lut4(s_nib, bp + 16);
        F128 b3 = zc_fold_row_lut4(s_nib, bp + 24);

        out_a = f128_add(f128_add(ghash_mul_karatsuba(l0, a0), ghash_mul_karatsuba(l1, a1)),
                         f128_add(ghash_mul_karatsuba(l2, a2), ghash_mul_karatsuba(l3, a3)));
        out_b = f128_add(f128_add(ghash_mul_karatsuba(l0, b0), ghash_mul_karatsuba(l1, b1)),
                         f128_add(ghash_mul_karatsuba(l2, b2), ghash_mul_karatsuba(l3, b3)));
    };

    uint64_t p_tile_start = group_tile_start >> 1;
    uint64_t p_tile_end = (group_tile_end + 1ull) >> 1;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    F256 m1_acc{}, mi_acc{};
    uint32_t iv0 = 0, iv1 = num_pair_cover;
    while (iv0 < iv1) {
        uint32_t mid = iv0 + ((iv1 - iv0) >> 1);
        if (d_pair_cover[mid].end <= p_tile_start) iv0 = mid + 1;
        else iv1 = mid;
    }

    uint64_t total_pairs = 0;
    for (uint32_t iv = iv0; iv < num_pair_cover; iv++) {
        uint64_t ps = d_pair_cover[iv].start;
        uint64_t pe = d_pair_cover[iv].end;
        if (ps >= p_tile_end) break;
        uint64_t s = (ps > p_tile_start) ? ps : p_tile_start;
        uint64_t e = (pe < p_tile_end) ? pe : p_tile_end;
        if (s < e) total_pairs += (e - s);
    }

    for (uint64_t k = tid; k < total_pairs; k += stride) {
        uint64_t rem = k;
        uint64_t p = 0;
        uint64_t dst_slot = 0;
        for (uint32_t iv = iv0; iv < num_pair_cover; iv++) {
            uint64_t ps = d_pair_cover[iv].start;
            uint64_t pe = d_pair_cover[iv].end;
            uint64_t s = (ps > p_tile_start) ? ps : p_tile_start;
            uint64_t e = (pe < p_tile_end) ? pe : p_tile_end;
            if (s < e) {
                uint64_t len = e - s;
                if (rem < len) {
                    p = s + rem;
                    dst_slot = d_store_offs[iv] + 2ull * (p - ps);
                    break;
                }
                rem -= len;
            }
        }
        F128 ae, be, ao, bo;
        fold_group(2ull * p, ae, be);
        fold_group(2ull * p + 1ull, ao, bo);
        d_a_out[dst_slot] = ae;
        d_a_out[dst_slot + 1] = ao;
        d_b_out[dst_slot] = be;
        d_b_out[dst_slot + 1] = bo;

        F128 ew = ghash_mul_karatsuba(d_eq_lo[p & lo_mask], d_eq_hi[p >> n_lo_bits]);
        f256_xor(m1_acc, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(ao, bo)));
        f256_xor(mi_acc, mul_unreduced_karatsuba(
                             ew, ghash_mul_karatsuba(f128_add(ae, ao), f128_add(be, bo))));
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    F128 r1 = zc_warp_xor_reduce(f256_reduce(m1_acc));
    F128 ri = zc_warp_xor_reduce(f256_reduce(mi_acc));
    if (lane == 0) {
        s_wred[0][wid] = r1;
        s_wred[1][wid] = ri;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        F128 sm1 = s_wred[0][0], smi = s_wred[1][0];
        for (int w = 1; w < n_warps; w++) {
            sm1 = f128_add(sm1, s_wred[0][w]);
            smi = f128_add(smi, s_wred[1][w]);
        }
        atomicXor((unsigned long long*)&d_m4_1->lo, sm1.lo);
        atomicXor((unsigned long long*)&d_m4_1->hi, sm1.hi);
        atomicXor((unsigned long long*)&d_m4_inf->lo, smi.lo);
        atomicXor((unsigned long long*)&d_m4_inf->hi, smi.hi);
    }
}

// Generic streaming Round 2 fold: folds packed `(a_tile, b_tile)` directly using `UniSkipFoldTable`
// into sparse `d_a_out, d_b_out` covering `store_out` (`[0, 2^n_mlv)` or compacted `LiveLayout`).
template <int Tag = 0>
__global__ void zc_round2_fold_tile_kernel(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ b_packed,
    uint64_t elem_tile_start,
    uint64_t tile_elems,
    const F128* __restrict__ d_fold_tab,
    const IntervalU64* __restrict__ d_store_ivs,
    const uint64_t* __restrict__ d_store_offs,
    uint32_t num_store_ivs,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out)
{
    __shared__ F128 s_nib[16 * 16];
    zc_load_fold_nib_lut(s_nib, d_fold_tab);
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t elem_tile_end = elem_tile_start + tile_elems;

    uint32_t iv0 = 0, iv1 = num_store_ivs;
    while (iv0 < iv1) {
        uint32_t mid = iv0 + ((iv1 - iv0) >> 1);
        if (d_store_ivs[mid].end <= elem_tile_start) iv0 = mid + 1;
        else iv1 = mid;
    }

    uint64_t total_live = 0;
    for (uint32_t iv = iv0; iv < num_store_ivs; iv++) {
        uint64_t s = d_store_ivs[iv].start;
        uint64_t e = d_store_ivs[iv].end;
        if (s >= elem_tile_end) break;
        uint64_t a = (s > elem_tile_start) ? s : elem_tile_start;
        uint64_t b = (e < elem_tile_end) ? e : elem_tile_end;
        if (a < b) total_live += (b - a);
    }

    for (uint64_t k = tid; k < total_live; k += stride) {
        uint64_t rem = k;
        uint64_t y = 0, slot = 0;
        for (uint32_t iv = iv0; iv < num_store_ivs; iv++) {
            uint64_t s = d_store_ivs[iv].start;
            uint64_t e = d_store_ivs[iv].end;
            uint64_t a = (s > elem_tile_start) ? s : elem_tile_start;
            uint64_t b = (e < elem_tile_end) ? e : elem_tile_end;
            if (a < b) {
                uint64_t len = b - a;
                if (rem < len) {
                    y = a + rem;
                    slot = d_store_offs[iv] + (y - s);
                    break;
                }
                rem -= len;
            }
        }
        uint64_t local_y = y - elem_tile_start;
        d_a_out[slot] = zc_fold_row_lut4(s_nib, a_packed + local_y * 8ull);
        d_b_out[slot] = zc_fold_row_lut4(s_nib, b_packed + local_y * 8ull);
    }
}

// Sparse pair-fold + next-round message over `LiveLayout` `st_in` -> `st_out` (with `pair_cover_out`).
// Uses warp-uniform interval lookup: interior warps do 0-1 search per warp and direct indexed loads
// for y0..y0+3 (eliminating the 5 per-thread binary searches!).
template <int Tag = 0>
__global__ void zc_sparse_fold_and_msg_kernel(
    const F128* __restrict__ d_a_in,
    const F128* __restrict__ d_b_in,
    const IntervalU64* __restrict__ d_in_ivs,
    const uint64_t* __restrict__ d_in_offs,
    uint32_t num_in_ivs,
    const IntervalU64* __restrict__ d_out_pair_cover,
    const uint64_t* __restrict__ d_out_offs, // offs into d_a_out for d_out_pair_cover[iv] * 2
    uint32_t num_out_pairs_ivs,
    uint64_t total_out_pairs,
    F128 rho,
    bool emit_msg,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    F128* __restrict__ d_m1,
    F128* __restrict__ d_mi)
{
    __shared__ F128 s_wred[2][8];

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 m1_acc{}, mi_acc{};

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint64_t warp_id = ((uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x) >> 5;
    uint64_t num_warps_grid = ((uint64_t)gridDim.x * (uint64_t)blockDim.x) >> 5;
    uint64_t total_warps_work = (total_out_pairs + 31ull) >> 5;

    for (uint64_t w = warp_id; w < total_warps_work; w += num_warps_grid) {
        uint64_t k_base = w << 5;
        uint64_t k_last = (k_base + 31ull < total_out_pairs) ? (k_base + 31ull) : (total_out_pairs - 1ull);
        uint64_t k = k_base + (uint64_t)lane;
        bool active = (k < total_out_pairs);

        uint32_t out_iv_q = 0u;
        if (lane == 0 || lane == 1) {
            uint64_t t2 = 2ull * ((lane == 0) ? k_base : k_last);
            uint32_t lo = 0u, hi = num_out_pairs_ivs;
            while (lo + 1u < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (d_out_offs[mid] <= t2) lo = mid;
                else hi = mid;
            }
            out_iv_q = lo;
        }
        uint32_t out_iv0 = __shfl_sync(0xffffffffu, out_iv_q, 0);
        uint32_t out_iv1 = __shfl_sync(0xffffffffu, out_iv_q, 1);

        uint64_t p = 0ull;
        if (out_iv0 == out_iv1) {
            p = d_out_pair_cover[out_iv0].start + (k - (d_out_offs[out_iv0] >> 1));
        } else if (active) {
            uint64_t t2 = 2ull * k;
            uint32_t lo = out_iv0, hi = out_iv1 + 1u;
            while (lo + 1u < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (d_out_offs[mid] <= t2) lo = mid;
                else hi = mid;
            }
            p = d_out_pair_cover[lo].start + (k - (d_out_offs[lo] >> 1));
        }

        bool in_fast = false;
        uint64_t in_iv_start = 0ull, in_iv_off = 0ull;
        if (out_iv0 == out_iv1 && num_in_ivs > 0u) {
            uint64_t p_first = d_out_pair_cover[out_iv0].start + (k_base - (d_out_offs[out_iv0] >> 1));
            uint64_t y_first = 4ull * p_first;
            uint64_t y_end_req = 4ull * (p_first + (k_last - k_base)) + 4ull;
            uint32_t in_iv_q = 0u;
            if (lane == 0) {
                uint32_t lo = 0u, hi = num_in_ivs;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (d_in_ivs[mid].end <= y_first) lo = mid + 1u;
                    else hi = mid;
                }
                in_iv_q = lo;
            }
            uint32_t in_iv = __shfl_sync(0xffffffffu, in_iv_q, 0);
            if (in_iv < num_in_ivs) {
                uint64_t ivs = d_in_ivs[in_iv].start;
                uint64_t ive = d_in_ivs[in_iv].end;
                if (ivs <= y_first && y_end_req <= ive) {
                    in_fast = true;
                    in_iv_start = ivs;
                    in_iv_off = d_in_offs[in_iv];
                }
            }
        }

        if (active) {
            F128 a00, b00, a01, b01, a10, b10, a11, b11;
            uint64_t y0 = 4ull * p;
            if (in_fast) {
                uint64_t base_slot = in_iv_off + (y0 - in_iv_start);
                a00 = d_a_in[base_slot + 0ull]; b00 = d_b_in[base_slot + 0ull];
                a01 = d_a_in[base_slot + 1ull]; b01 = d_b_in[base_slot + 1ull];
                a10 = d_a_in[base_slot + 2ull]; b10 = d_b_in[base_slot + 2ull];
                a11 = d_a_in[base_slot + 3ull]; b11 = d_b_in[base_slot + 3ull];
            } else {
                uint32_t lo = 0u, hi = num_in_ivs;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (d_in_ivs[mid].end <= y0) lo = mid + 1u;
                    else hi = mid;
                }
                auto load_step = [&](uint64_t y, F128& av, F128& bv) {
                    while (lo < num_in_ivs && d_in_ivs[lo].end <= y) lo++;
                    if (lo < num_in_ivs && d_in_ivs[lo].start <= y) {
                        uint64_t slot = d_in_offs[lo] + (y - d_in_ivs[lo].start);
                        av = d_a_in[slot];
                        bv = d_b_in[slot];
                    } else {
                        av = F128{0, 0};
                        bv = F128{0, 0};
                    }
                };
                load_step(y0 + 0ull, a00, b00);
                load_step(y0 + 1ull, a01, b01);
                load_step(y0 + 2ull, a10, b10);
                load_step(y0 + 3ull, a11, b11);
            }

            F128 ae = f128_add(a00, ghash_mul_karatsuba(rho, f128_add(a00, a01)));
            F128 be = f128_add(b00, ghash_mul_karatsuba(rho, f128_add(b00, b01)));
            F128 ao = f128_add(a10, ghash_mul_karatsuba(rho, f128_add(a10, a11)));
            F128 bo = f128_add(b10, ghash_mul_karatsuba(rho, f128_add(b10, b11)));

            uint64_t dst_slot = 2ull * k;
            d_a_out[dst_slot] = ae;
            d_a_out[dst_slot + 1] = ao;
            d_b_out[dst_slot] = be;
            d_b_out[dst_slot + 1] = bo;

            if (emit_msg) {
                F128 ew = ghash_mul_karatsuba(d_eq_lo[p & lo_mask], d_eq_hi[p >> n_lo_bits]);
                f256_xor(m1_acc, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(ao, bo)));
                f256_xor(mi_acc, mul_unreduced_karatsuba(
                                     ew, ghash_mul_karatsuba(f128_add(ae, ao), f128_add(be, bo))));
            }
        }
    }

    if (emit_msg) {
        int n_warps = blockDim.x >> 5;
        F128 r1 = zc_warp_xor_reduce(f256_reduce(m1_acc));
        F128 ri = zc_warp_xor_reduce(f256_reduce(mi_acc));
        if (lane == 0) {
            s_wred[0][wid] = r1;
            s_wred[1][wid] = ri;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            F128 sm1 = s_wred[0][0], smi = s_wred[1][0];
            for (int w = 1; w < n_warps; w++) {
                sm1 = f128_add(sm1, s_wred[0][w]);
                smi = f128_add(smi, s_wred[1][w]);
            }
            atomicXor((unsigned long long*)&d_m1->lo, sm1.lo);
            atomicXor((unsigned long long*)&d_m1->hi, sm1.hi);
            atomicXor((unsigned long long*)&d_mi->lo, smi.lo);
            atomicXor((unsigned long long*)&d_mi->hi, smi.hi);
        }
    }
}

// Expand compacted LiveLayout `st` into dense `domain`-sized buffers `(d_a_dense, d_b_dense)`.
template <int Tag = 0>
__global__ void zc_expand_to_dense_kernel(
    const F128* __restrict__ d_a_in,
    const F128* __restrict__ d_b_in,
    const IntervalU64* __restrict__ d_ivs,
    const uint64_t* __restrict__ d_offs,
    uint32_t num_ivs,
    F128* __restrict__ d_a_dense,
    F128* __restrict__ d_b_dense)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint32_t iv = 0; iv < num_ivs; iv++) {
        uint64_t s = d_ivs[iv].start;
        uint64_t e = d_ivs[iv].end;
        uint64_t len = e - s;
        uint64_t off = d_offs[iv];
        for (uint64_t i = tid; i < len; i += stride) {
            d_a_dense[s + i] = d_a_in[off + i];
            d_b_dense[s + i] = d_b_in[off + i];
        }
    }
}

// Dense message evaluation (adjacent pairs `(2x, 2x+1)`).
template <int Tag = 0>
__global__ void zc_dense_msg_kernel(
    const F128* __restrict__ d_a,
    const F128* __restrict__ d_b,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    uint64_t n_pairs,
    F128* __restrict__ d_m1,
    F128* __restrict__ d_mi)
{
    __shared__ F128 s_wred[2][8];
    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 m1_acc{}, mi_acc{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = tid; p < n_pairs; p += stride) {
        F128 a0 = d_a[2ull * p], a1 = d_a[2ull * p + 1ull];
        F128 b0 = d_b[2ull * p], b1 = d_b[2ull * p + 1ull];
        F128 ew = ghash_mul_karatsuba(d_eq_lo[p & lo_mask], d_eq_hi[p >> n_lo_bits]);
        f256_xor(m1_acc, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(mi_acc, mul_unreduced_karatsuba(
                             ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    F128 r1 = zc_warp_xor_reduce(f256_reduce(m1_acc));
    F128 ri = zc_warp_xor_reduce(f256_reduce(mi_acc));
    if (lane == 0) {
        s_wred[0][wid] = r1;
        s_wred[1][wid] = ri;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        F128 sm1 = s_wred[0][0], smi = s_wred[1][0];
        for (int w = 1; w < n_warps; w++) {
            sm1 = f128_add(sm1, s_wred[0][w]);
            smi = f128_add(smi, s_wred[1][w]);
        }
        atomicXor((unsigned long long*)&d_m1->lo, sm1.lo);
        atomicXor((unsigned long long*)&d_m1->hi, sm1.hi);
        atomicXor((unsigned long long*)&d_mi->lo, smi.lo);
        atomicXor((unsigned long long*)&d_mi->hi, smi.hi);
    }
}

// Fused dense fold + next-round message out-of-place: reads 4 inputs (4p..4p+3),
// writes 2 folded outputs (2p, 2p+1), and accumulates (m1, mi) in ONE pass (2x less traffic!).
template <int Tag = 0>
__global__ void zc_dense_fold_and_msg_oop_kernel(
    const F128* __restrict__ d_a_in,
    const F128* __restrict__ d_b_in,
    F128 rho,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    uint64_t n_pairs,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    F128* __restrict__ d_m1,
    F128* __restrict__ d_mi)
{
    __shared__ F128 s_wred[2][8];
    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 m1_acc{}, mi_acc{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint64_t base = 4ull * p;
        F128 a00 = d_a_in[base + 0ull], a01 = d_a_in[base + 1ull];
        F128 a10 = d_a_in[base + 2ull], a11 = d_a_in[base + 3ull];
        F128 b00 = d_b_in[base + 0ull], b01 = d_b_in[base + 1ull];
        F128 b10 = d_b_in[base + 2ull], b11 = d_b_in[base + 3ull];
        F128 ae = f128_add(a00, ghash_mul_karatsuba(rho, f128_add(a00, a01)));
        F128 ao = f128_add(a10, ghash_mul_karatsuba(rho, f128_add(a10, a11)));
        F128 be = f128_add(b00, ghash_mul_karatsuba(rho, f128_add(b00, b01)));
        F128 bo = f128_add(b10, ghash_mul_karatsuba(rho, f128_add(b10, b11)));
        d_a_out[2ull * p] = ae;
        d_a_out[2ull * p + 1ull] = ao;
        d_b_out[2ull * p] = be;
        d_b_out[2ull * p + 1ull] = bo;

        F128 ew = ghash_mul_karatsuba(d_eq_lo[p & lo_mask], d_eq_hi[p >> n_lo_bits]);
        f256_xor(m1_acc, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(ao, bo)));
        f256_xor(mi_acc, mul_unreduced_karatsuba(
                             ew, ghash_mul_karatsuba(f128_add(ae, ao), f128_add(be, bo))));
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    F128 r1 = zc_warp_xor_reduce(f256_reduce(m1_acc));
    F128 ri = zc_warp_xor_reduce(f256_reduce(mi_acc));
    if (lane == 0) {
        s_wred[0][wid] = r1;
        s_wred[1][wid] = ri;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        F128 sm1 = s_wred[0][0], smi = s_wred[1][0];
        for (int w = 1; w < n_warps; w++) {
            sm1 = f128_add(sm1, s_wred[0][w]);
            smi = f128_add(smi, s_wred[1][w]);
        }
        atomicXor((unsigned long long*)&d_m1->lo, sm1.lo);
        atomicXor((unsigned long long*)&d_m1->hi, sm1.hi);
        atomicXor((unsigned long long*)&d_mi->lo, smi.lo);
        atomicXor((unsigned long long*)&d_mi->hi, smi.hi);
    }
}

// Dense fold `(2x, 2x+1)` out-of-place.
template <int Tag = 0>
__global__ void zc_dense_fold_oop_kernel(
    const F128* __restrict__ d_a_in,
    const F128* __restrict__ d_b_in,
    F128 rho,
    uint64_t half,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t x = tid; x < half; x += stride) {
        F128 a0 = d_a_in[2ull * x], a1 = d_a_in[2ull * x + 1ull];
        F128 b0 = d_b_in[2ull * x], b1 = d_b_in[2ull * x + 1ull];
        d_a_out[x] = f128_add(a0, ghash_mul_karatsuba(rho, f128_add(a0, a1)));
        d_b_out[x] = f128_add(b0, ghash_mul_karatsuba(rho, f128_add(b0, b1)));
    }
}

// ---- Proof & Claim Output Structures ----------------------------------------

struct ZerocheckProofOut {
    std::vector<F128> round1_ab;
    std::vector<F128> round1_c;
    std::vector<std::pair<F128, F128>> multilinear_rounds;
    F128 final_a_eval{0, 0};
    F128 final_b_eval{0, 0};
    F128 final_c_eval{0, 0};
    std::vector<uint64_t> grinding_nonces;
};

struct ZerocheckClaimOut {
    std::vector<F128> r_a_point;   // [z_skip_point?] No: claim point = (z, r_rest[..])? Wait: stored as z_skip + mlv_rhos + r
    F128 z_skip{0, 0};
    std::vector<F128> a_point_mlv; // mlv_rhos
    std::vector<F128> r_init;      // length m_bool
    F128 final_a_eval{0, 0};
    F128 final_b_eval{0, 0};
    F128 final_c_eval{0, 0};
};

// Precomputed device tables for Round 1 uploaded once per context (or per call in tests).
struct ZerocheckTablesDev {
    std::vector<uint8_t> mcol_64x64;
    std::vector<uint8_t> f8mul_256x256;
    DevBuf<uint64_t> d_t0;
    DevBuf<uint8_t> d_f8mul;
    DevBuf<F128> d_phi;
    DevBuf<F128> d_convert;

    int init(
        const fast_affine::FastAffineAlloc& alloc,
        const uint8_t* opt_mcol,
        const uint8_t* opt_f8mul,
        cudaStream_t stream)
    {
        mcol_64x64.resize(64 * 64);
        f8mul_256x256.resize(256 * 256);
        if (opt_mcol) std::memcpy(mcol_64x64.data(), opt_mcol, 4096);
        else build_zc_mcol_fallback(mcol_64x64.data());
        if (opt_f8mul) std::memcpy(f8mul_256x256.data(), opt_f8mul, 65536);
        else build_zc_f8mul_fallback(f8mul_256x256.data());

        // Pack mpacked and build t0[256 * 8]
        uint64_t mpacked[64 * 8] = {};
        for (int col = 0; col < 64; col++) {
            for (int w = 0; w < 8; w++) {
                uint64_t v = 0;
                for (int b = 0; b < 8; b++) {
                    v |= (uint64_t)mcol_64x64[col * 64 + w * 8 + b] << (8 * b);
                }
                mpacked[col * 8 + w] = v;
            }
        }
        std::vector<uint64_t> t0(256 * 8, 0ull);
        for (int val = 0; val < 256; val++) {
            for (int w = 0; w < 8; w++) {
                uint64_t acc = 0;
                for (int bit = 0; bit < 8; bit++) {
                    if ((val >> bit) & 1) acc ^= mpacked[bit * 8 + w];
                }
                t0[val * 8 + w] = acc;
            }
        }
        int rc = d_t0.allocate(alloc, 256 * 8); if (rc) return rc;
        rc = d_f8mul.allocate(alloc, 256 * 256); if (rc) return rc;
        rc = d_phi.allocate(alloc, 256); if (rc) return rc;
        rc = d_convert.allocate(alloc, 16 * 256); if (rc) return rc;

        UNION_CUDA_TRY(cudaMemcpyAsync(d_t0.ptr, t0.data(), t0.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_f8mul.ptr, f8mul_256x256.data(), 65536, cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_phi.ptr, PHI_8_TABLE, 256 * sizeof(F128), cudaMemcpyHostToDevice, stream));

        std::vector<F128> conv(16 * 256);
        F128 gp = f128_one();
        for (int b = 0; b < 16; b++) {
            for (int v = 0; v < 256; v++) conv[b * 256 + v] = f128_mul_hd(gp, PHI_8_TABLE[v]);
            gp = mul_by_x_host(gp);
        }
        UNION_CUDA_TRY(cudaMemcpyAsync(d_convert.ptr, conv.data(), conv.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        return 0;
    }
};

// ---- Top-Level Union Zerocheck Prover --------------------------------------

inline int prove_zerocheck_union_gpu(
    const F128* d_q,
    const std::vector<UnionTableDevice>& tables,
    const std::vector<PaddingRunSpec>& bool_padding_runs,
    uint32_t nu,
    uint32_t m_bool,
    const ZerocheckTablesDev& zc_tabs,
    const ZcGrindingSchedule& grinding,
    Blake3Challenger& challenger,
    ZerocheckProofOut& out_proof,
    ZerocheckClaimOut& out_claim,
    std::vector<F128>& out_s_hat_v_c,
    const fast_affine::FastAffineAlloc& alloc,
    fast_affine::FastAffinePowState* pow_state,
    cudaStream_t stream,
    F128* d_a_pre_full = nullptr,
    F128* d_b_pre_full = nullptr,
    uint64_t pre_full_len = 0,
    const uint8_t* pre_full_ready = nullptr,
    const F128* const* d_a_table_pre = nullptr,
    const F128* const* d_b_table_pre = nullptr,
    DevBuf<F128>* d_a_pre_owner = nullptr,
    DevBuf<F128>* d_b_pre_owner = nullptr,
    const PaddingRunDev* d_padding_runs_cached = nullptr,
    uint32_t num_padding_runs_cached = 0u)
{
    const uint32_t K_SKIP = 6;
    const uint32_t N_INNER = 7;
    if (m_bool < K_SKIP + N_INNER) return (int)FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;

    challenger.observe_label("flock-zerocheck-v0");
    out_proof = ZerocheckProofOut{};
    out_claim = ZerocheckClaimOut{};

    auto grind_or_sample_u32 = [&](uint32_t bits, F128& out_val) -> int {
        if (bits != 0) {
            uint64_t nonce = 0;
            int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128(
                challenger, bits, nonce, out_val, pow_state, stream);
            if (rc) return rc;
            out_proof.grinding_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = challenger.sample_f128();
            out_val = F128{s.lo, s.hi};
        }
        return 0;
    };

    // 1. Sample initial r[0..m_bool) matching crates/flock-core/src/zerocheck.rs:
    //    sample/grind r_skip[0..K_SKIP], then sample r_outer[K_SKIP+N_INNER..m_bool),
    //    and overwrite [K_SKIP..K_SKIP+N_INNER) with small + medium friendly coords.
    uint32_t n_outer_rand = m_bool - K_SKIP - N_INNER;
    std::vector<F128> r(m_bool);
    if (grinding.enabled && grinding.initial_bits != 0) {
        uint64_t nonce = 0;
        std::vector<F128> r_skip(K_SKIP);
        int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128_vec(
            challenger, grinding.initial_bits, nonce, r_skip.data(), K_SKIP, pow_state, stream);
        if (rc) return rc;
        out_proof.grinding_nonces.push_back(nonce);
        for (uint32_t i = 0; i < K_SKIP; i++) r[i] = r_skip[i];
    } else {
        std::vector<blake3_ch::ChF128> tmp(K_SKIP);
        challenger.sample_f128_vec(tmp.data(), K_SKIP);
        for (uint32_t i = 0; i < K_SKIP; i++) r[i] = F128{tmp[i].lo, tmp[i].hi};
    }
    {
        std::vector<blake3_ch::ChF128> tmp(n_outer_rand);
        challenger.sample_f128_vec(tmp.data(), n_outer_rand);
        for (uint32_t i = 0; i < n_outer_rand; i++) {
            r[K_SKIP + N_INNER + i] = F128{tmp[i].lo, tmp[i].hi};
        }
    }

    // Overwrite friendly coordinates: r[k_skip..k_skip+3] = small, r[k_skip+3..k_skip+7] = medium
    r[K_SKIP + 0] = PHI_8_TABLE[0xF7];
    r[K_SKIP + 1] = PHI_8_TABLE[0x53];
    r[K_SKIP + 2] = PHI_8_TABLE[0xB5];
    {
        F128 g = F128{2ull, 0ull}; // gamma^1
        for (int idx = 0; idx < 4; idx++) {
            F128 denom = f128_add_hd(f128_one(), g);
            r[K_SKIP + 3 + idx] = f128_mul_hd(g, f128_inv_host(denom));
            g = f128_square_host(g);
        }
    }
    out_claim.r_init = r;

    // 2. Prepare compact padding-run descriptors & eq_outer for Round 1.
    //    When the caller caches `d_padding_runs_cached` in the persistent GPU context,
    //    zero host allocation and zero per-batch HtoD upload occur.
    const PaddingRunDev* d_pruns_ptr = d_padding_runs_cached;
    uint32_t num_pruns = num_padding_runs_cached;
    DevBuf<PaddingRunDev> d_pruns_tmp(alloc);
    if (d_pruns_ptr == nullptr && !bool_padding_runs.empty()) {
        auto h_pruns = build_padding_runs_dev_host(bool_padding_runs);
        num_pruns = (uint32_t)h_pruns.size();
        if (num_pruns > 0u) {
            if (int rc = d_pruns_tmp.allocate(alloc, num_pruns)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(
                d_pruns_tmp.ptr, h_pruns.data(),
                (size_t)num_pruns * sizeof(PaddingRunDev),
                cudaMemcpyHostToDevice, stream));
            d_pruns_ptr = d_pruns_tmp.ptr;
        }
    }

    uint32_t n_outer_vars = m_bool - (K_SKIP + N_INNER);
    size_t r1_hi_bits = 0, r1_lo_bits = 0;
    split_eq_lengths(n_outer_vars, 16, r1_hi_bits, r1_lo_bits);

    // d_inv = 1 / prod_{j in 0..4} (1 + gamma^{2^j})
    F128 d_inv_val;
    {
        F128 prod = f128_one();
        F128 g = F128{2ull, 0ull};
        for (int i = 0; i < 4; i++) {
            prod = f128_mul_hd(prod, f128_add_hd(f128_one(), g));
            g = f128_square_host(g);
        }
        d_inv_val = f128_inv_host(prod);
    }

    DevBuf<F128> d_eq_lo_r1(alloc), d_eq_hi_r1(alloc);
    DevBuf<F128> d_raw_ab(alloc), d_raw_c0(alloc), d_raw_c1(alloc);
    if (int rc = d_eq_lo_r1.allocate(alloc, 1ull << r1_lo_bits)) return rc;
    if (int rc = d_eq_hi_r1.allocate(alloc, 1ull << r1_hi_bits)) return rc;
    if (int rc = d_raw_ab.allocate(alloc, 64)) return rc;
    if (int rc = d_raw_c0.allocate(alloc, 64)) return rc;
    if (int rc = d_raw_c1.allocate(alloc, 64)) return rc;

    UNION_CUDA_TRY(cudaMemsetAsync(d_raw_ab.ptr, 0, 64 * sizeof(F128), stream));
    UNION_CUDA_TRY(cudaMemsetAsync(d_raw_c0.ptr, 0, 64 * sizeof(F128), stream));
    UNION_CUDA_TRY(cudaMemsetAsync(d_raw_c1.ptr, 0, 64 * sizeof(F128), stream));

    if (int rc = fast_affine::fa_build_eq_device(d_eq_lo_r1.ptr, r.data() + K_SKIP + N_INNER, (int)r1_lo_bits, stream)) return rc;
    if (int rc = fast_affine::fa_build_eq_device(d_eq_hi_r1.ptr, r.data() + K_SKIP + N_INNER + r1_lo_bits, (int)r1_hi_bits, stream)) return rc;

    // Scale d_eq_lo_r1 by d_inv_val directly on GPU (zero sync, zero DtoH/HtoD).
    {
        uint64_t n_lo = 1ull << r1_lo_bits;
        unsigned sb = (unsigned)((n_lo + 255ull) / 256ull);
        if (sb == 0) sb = 1;
        zc_scale_f128_kernel<0><<<sb, 256, 0, stream>>>(d_eq_lo_r1.ptr, d_inv_val, n_lo);
        UNION_CUDA_TRY(cudaGetLastError());
    }

    // 3. Round 1 C-side extract directly from d_q
    for (const auto& t : tables) {
        if (t.n_t == 0 || t.used_cols == 0) continue;
        uint64_t wins_per_col = (t.n_t + 63ull) / 64ull;
        FastDivU64 wins_div = FastDivU64::make(wins_per_col);
        uint64_t wins = (uint64_t)t.used_cols * wins_per_col;
        const int W = 4;
        unsigned grid = (unsigned)std::min<uint64_t>((wins + W - 1) / W, 8192ull);
        if (grid == 0) grid = 1;
        zc_round1_c_extract_kernel<W><<<grid, W * 32, 0, stream>>>(
            d_q, t.dense_word_start, t.padded_word_start, t.n_t, t.used_cols, nu, wins_div,
            d_pruns_ptr, num_pruns, d_eq_lo_r1.ptr, d_eq_hi_r1.ptr, (uint32_t)r1_lo_bits,
            zc_tabs.d_phi.ptr, d_raw_c0.ptr, d_raw_c1.ptr);
    }

    // 4. Round 1 AB-side: compact dense-table layout eliminates all dead padded words
    // and memsets. On >= 48 GiB GPUs (or small circuits), cache compact `(d_a_dense, d_b_dense)`
    // ONCE across Round 1 + Pass 1 + Pass 2; on 32 GiB GPUs, stream dense column chunks
    // (`<= 512 MiB`) using the same zero-padding kernels.
    uint64_t total_bool_words = 1ull << (m_bool - 7);
    bool use_dense_tables = (nu >= 6u);
    uint64_t dense_alloc_words = 0ull;
    uint64_t max_col_n_t = 0ull;
    for (const auto& t : tables) {
        if (t.n_t == 0 || t.used_cols == 0) continue;
        if ((t.padded_word_start & 63ull) != 0ull || t.n_t > (1ull << nu)) {
            use_dense_tables = false;
            break;
        }
        uint64_t end_w = t.dense_word_start + (uint64_t)t.used_cols * t.n_t;
        if (end_w > dense_alloc_words) dense_alloc_words = end_w;
        if (t.n_t > max_col_n_t) max_col_n_t = t.n_t;
    }
    if (dense_alloc_words == 0ull) use_dense_tables = false;

    const bool use_pre_full = use_dense_tables && (d_a_pre_full != nullptr) &&
                              (d_b_pre_full != nullptr) && (pre_full_len >= dense_alloc_words);
    auto has_table_pre = [&](size_t ti) -> bool {
        return (!use_pre_full) && (d_a_table_pre != nullptr) && (d_b_table_pre != nullptr) &&
               (d_a_table_pre[ti] != nullptr) && (d_b_table_pre[ti] != nullptr);
    };

    size_t vram_free = 0, vram_total = 0;
    bool dense_ab_cached = false;
    bool full_ab_cached = false;
    uint64_t tile_words = 0ull;
    if (use_pre_full) {
        dense_ab_cached = true;
        tile_words = dense_alloc_words;
    } else if (use_dense_tables) {
        if (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess) {
            uint64_t dense_ab_bytes = 2ull * dense_alloc_words * sizeof(F128);
            dense_ab_cached = (dense_ab_bytes <= (256ull << 20)) ||
                              (vram_total >= (48ull << 30) && dense_ab_bytes + (24ull << 30) <= vram_total);
        }
        tile_words = dense_ab_cached
                         ? dense_alloc_words
                         : std::min<uint64_t>(dense_alloc_words,
                                              std::max<uint64_t>(1ull << 23, max_col_n_t));
    } else {
        bool allow_full_cache = false;
        if (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess) {
            uint64_t full_ab_bytes = 2ull * total_bool_words * sizeof(F128);
            allow_full_cache = (full_ab_bytes <= (256ull << 20)) ||
                               (vram_total >= (48ull << 30) && full_ab_bytes + (24ull << 30) <= vram_total);
        }
        tile_words = allow_full_cache
                         ? total_bool_words
                         : std::min<uint64_t>(1ull << 24, total_bool_words);
        if (tile_words < 64) tile_words = total_bool_words;
        full_ab_cached = (tile_words == total_bool_words);
    }

    bool any_needs_tile = !use_pre_full;
    if (use_dense_tables && !use_pre_full) {
        any_needs_tile = false;
        for (size_t ti = 0; ti < tables.size(); ti++) {
            if (tables[ti].n_t > 0 && tables[ti].used_cols > 0 && !has_table_pre(ti)) {
                any_needs_tile = true;
                break;
            }
        }
    }

    DevBuf<F128> d_a_tile(alloc), d_b_tile(alloc);
    if (any_needs_tile) {
        if (int rc = d_a_tile.allocate(alloc, tile_words)) return rc;
        if (int rc = d_b_tile.allocate(alloc, tile_words)) return rc;
    }
    F128* a_dense_ptr = use_pre_full ? d_a_pre_full : d_a_tile.ptr;
    F128* b_dense_ptr = use_pre_full ? d_b_pre_full : d_b_tile.ptr;

    if (use_dense_tables) {
        const int W = 4;
        for (size_t ti = 0; ti < tables.size(); ti++) {
            const auto& t = tables[ti];
            if (t.n_t == 0 || t.used_cols == 0) continue;
            uint64_t wins_per_col = (t.n_t + 63ull) / 64ull;
            FastDivU64 wins_div = FastDivU64::make(wins_per_col);
            if (has_table_pre(ti)) {
                uint64_t wins = (uint64_t)t.used_cols * wins_per_col;
                unsigned grid = (unsigned)std::min<uint64_t>((wins + W - 1) / W, 8192ull);
                if (grid == 0) grid = 1;
                zc_round1_ab_dense_kernel<W><<<grid, W * 32, 0, stream>>>(
                    d_a_table_pre[ti], d_b_table_pre[ti], 0ull, t.padded_word_start,
                    t.n_t, 0u, t.used_cols, nu, wins_div,
                    d_pruns_ptr, num_pruns, d_eq_lo_r1.ptr, d_eq_hi_r1.ptr, (uint32_t)r1_lo_bits,
                    zc_tabs.d_t0.ptr, zc_tabs.d_f8mul.ptr, zc_tabs.d_phi.ptr, d_raw_ab.ptr);
            } else if (dense_ab_cached) {
                if (!(use_pre_full && pre_full_ready != nullptr && pre_full_ready[ti] != 0u)) {
                    if (int rc = eval_ab_dense_chunk_gpu(
                            d_q, t, 0u, t.used_cols, t.dense_word_start,
                            a_dense_ptr, b_dense_ptr, stream)) {
                        return rc;
                    }
                }
                uint64_t wins = (uint64_t)t.used_cols * wins_per_col;
                unsigned grid = (unsigned)std::min<uint64_t>((wins + W - 1) / W, 8192ull);
                if (grid == 0) grid = 1;
                zc_round1_ab_dense_kernel<W><<<grid, W * 32, 0, stream>>>(
                    a_dense_ptr, b_dense_ptr, t.dense_word_start, t.padded_word_start,
                    t.n_t, 0u, t.used_cols, nu, wins_div,
                    d_pruns_ptr, num_pruns, d_eq_lo_r1.ptr, d_eq_hi_r1.ptr, (uint32_t)r1_lo_bits,
                    zc_tabs.d_t0.ptr, zc_tabs.d_f8mul.ptr, zc_tabs.d_phi.ptr, d_raw_ab.ptr);
            } else {
                uint32_t chunk_cols = (uint32_t)std::max<uint64_t>(1ull, tile_words / t.n_t);
                for (uint32_t c0 = 0; c0 < t.used_cols; c0 += chunk_cols) {
                    uint32_t n_cc = std::min<uint32_t>(chunk_cols, t.used_cols - c0);
                    if (int rc = eval_ab_dense_chunk_gpu(
                            d_q, t, c0, n_cc, 0ull, a_dense_ptr, b_dense_ptr, stream)) {
                        return rc;
                    }
                    uint64_t wins = (uint64_t)n_cc * wins_per_col;
                    unsigned grid = (unsigned)std::min<uint64_t>((wins + W - 1) / W, 8192ull);
                    if (grid == 0) grid = 1;
                    zc_round1_ab_dense_kernel<W><<<grid, W * 32, 0, stream>>>(
                        a_dense_ptr, b_dense_ptr, 0ull, t.padded_word_start,
                        t.n_t, c0, n_cc, nu, wins_div,
                        d_pruns_ptr, num_pruns, d_eq_lo_r1.ptr, d_eq_hi_r1.ptr, (uint32_t)r1_lo_bits,
                        zc_tabs.d_t0.ptr, zc_tabs.d_f8mul.ptr, zc_tabs.d_phi.ptr, d_raw_ab.ptr);
                }
            }
        }
    } else {
        for (uint64_t w_start = 0; w_start < total_bool_words; w_start += tile_words) {
            uint64_t cur_words = std::min<uint64_t>(tile_words, total_bool_words - w_start);
            // Check if any window in this tile overlaps any boolean table
            bool any_active = false;
            uint64_t w_end = w_start + cur_words;
            for (const auto& t : tables) {
                uint64_t se = t.padded_word_start + ((uint64_t)t.used_cols << nu);
                if (!(se <= w_start || t.padded_word_start >= w_end)) { any_active = true; break; }
            }
            if (!any_active) continue;

            if (int rc = eval_ab_tile_from_q_gpu(
                    d_q, tables, nu, w_start, cur_words, d_a_tile.ptr, d_b_tile.ptr, stream)) {
                return rc;
            }

            uint64_t win_start = w_start >> 6;
            uint64_t num_wins = (cur_words + 63ull) >> 6;
            const int W = 4;
            unsigned grid = (unsigned)std::min<uint64_t>((num_wins + W - 1) / W, 8192ull);
            if (grid == 0) grid = 1;
            zc_round1_ab_tile_kernel<W><<<grid, W * 32, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                d_pruns_ptr, num_pruns, d_eq_lo_r1.ptr, d_eq_hi_r1.ptr, (uint32_t)r1_lo_bits,
                zc_tabs.d_t0.ptr, zc_tabs.d_f8mul.ptr, zc_tabs.d_phi.ptr,
                win_start, num_wins, d_raw_ab.ptr);
        }
    }

    std::vector<F128> h_raw_ab(64), h_raw_c0(64), h_raw_c1(64);
    UNION_CUDA_TRY(cudaMemcpyAsync(h_raw_ab.data(), d_raw_ab.ptr, 64 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
    UNION_CUDA_TRY(cudaMemcpyAsync(h_raw_c0.data(), d_raw_c0.ptr, 64 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
    UNION_CUDA_TRY(cudaMemcpyAsync(h_raw_c1.data(), d_raw_c1.ptr, 64 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
    UNION_CUDA_TRY(cudaStreamSynchronize(stream));

    d_eq_lo_r1.reset();
    d_eq_hi_r1.reset();
    d_pruns_tmp.reset();
    d_raw_ab.reset();
    d_raw_c0.reset();
    d_raw_c1.reset();

    std::vector<F128> res_c_comb(64);
    for (int i = 0; i < 64; i++) res_c_comb[i] = f128_add_hd(h_raw_c0[i], h_raw_c1[i]);
    std::vector<F128> res_c_lifted = ntt_extend_f128_vec_ghash_host(res_c_comb.data(), zc_tabs.mcol_64x64.data());

    F128 c_s = PHI_8_TABLE[0x1C];
    out_proof.round1_ab.resize(64);
    out_proof.round1_c.resize(64);
    for (int i = 0; i < 64; i++) {
        out_proof.round1_ab[i] = f128_mul_hd(c_s, h_raw_ab[i]);
        out_proof.round1_c[i] = f128_mul_hd(c_s, res_c_lifted[i]);
    }

    F128 c_2 = f128_mul_hd(f128_add_hd(f128_one(), PHI_8_TABLE[0x53]),
                           f128_add_hd(f128_one(), PHI_8_TABLE[0xB5]));
    F128 alpha_inv = PHI_8_TABLE[gf8_inv_host(0x02)];
    F128 c2_ai = f128_mul_hd(c_2, alpha_inv);
    out_s_hat_v_c.resize(128);
    for (int i = 0; i < 64; i++) {
        out_s_hat_v_c[i] = f128_mul_hd(c_2, h_raw_c0[i]);
        out_s_hat_v_c[64 + i] = f128_mul_hd(c2_ai, h_raw_c1[i]);
    }

    // 5. Observe Round 1 message, sample univariate-skip challenge z
    {
        std::vector<blake3_ch::ChF128> ch_ab(64), ch_c(64);
        for (int i = 0; i < 64; i++) {
            ch_ab[i] = blake3_ch::ChF128{out_proof.round1_ab[i].lo, out_proof.round1_ab[i].hi};
            ch_c[i] = blake3_ch::ChF128{out_proof.round1_c[i].lo, out_proof.round1_c[i].hi};
        }
        challenger.observe_f128_slice(ch_ab.data(), 64);
        challenger.observe_f128_slice(ch_c.data(), 64);
    }
    F128 z_skip{};
    if (int rc = grind_or_sample_u32(grinding.skip_bits, z_skip)) return rc;
    out_claim.z_skip = z_skip;
    out_proof.final_c_eval = interpolate_at_z_on_lambda_host(out_proof.round1_c.data(), K_SKIP, z_skip);
    out_claim.final_c_eval = out_proof.final_c_eval;

    // 6. Build UniSkipFoldTable(6, z_skip) over S = {phi8(0..63)}
    std::vector<F128> fold_tab(8 * 256, F128{0, 0});
    {
        auto w = lagrange_weights_s_host(K_SKIP, z_skip);
        for (int j = 0; j < 8; j++) {
            for (int b = 0; b < 8; b++) fold_tab[j * 256 + (1 << b)] = w[j * 8 + b];
            for (int v = 3; v < 256; v++) {
                if ((v & (v - 1)) == 0) continue;
                int lb = v & -v;
                fold_tab[j * 256 + v] = f128_add_hd(fold_tab[j * 256 + (v ^ lb)], fold_tab[j * 256 + lb]);
            }
        }
    }
    DevBuf<F128> d_fold_tab(alloc);
    if (int rc = d_fold_tab.allocate(alloc, 8 * 256)) return rc;
    UNION_CUDA_TRY(cudaMemcpyAsync(d_fold_tab.ptr, fold_tab.data(), fold_tab.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));

    uint32_t n_mlv = m_bool - K_SKIP;
    std::vector<F128> mlv_arg(n_mlv);
    mlv_arg[0] = f128_one();
    for (uint32_t j = 1; j < n_mlv; j++) mlv_arg[j] = r[K_SKIP + j];

    uint64_t domain = 1ull << n_mlv;
    LiveLayoutHost cur_layout;
    DevBuf<F128> d_a_cur(alloc), d_b_cur(alloc);
    bool is_sparse = false;
    uint32_t round_idx = 0; // index into multilinear rounds completed so far

    auto eval_live_pairs = padding_useful_block_intervals(bool_padding_runs, K_SKIP + 1);
    uint64_t live_elems_r2 = 0;
    for (const auto& iv : padding_useful_block_intervals(bool_padding_runs, K_SKIP)) {
        live_elems_r2 += (iv.end - iv.start);
    }

    // Use 2-pass sparse streaming R2->4 whenever multi-run sparse gate holds and n_mlv >= 3 and r[K_SKIP+1] != 0
    bool use_2pass = (!padding_is_single_run(bool_padding_runs)) &&
                     (n_mlv >= 3) && (domain >= 8) && (live_elems_r2 * 2ull <= domain) &&
                     !(r[K_SKIP + 1].lo == 0 && r[K_SKIP + 1].hi == 0);

    if (use_2pass) {
        auto pair_ivs = padding_useful_block_intervals(bool_padding_runs, K_SKIP + 1);
        LiveLayoutHost groups;
        groups.init(shrink_intervals_u64(pair_ivs));

        // Pass 1: Round 2 + deferred Round 3
        uint32_t n_vars = n_mlv - 1;
        size_t hi_b = 0, lo_b = 0;
        split_eq_lengths(n_vars, 12, hi_b, lo_b);
        if ((1ull << lo_b) < 2ull && n_vars >= 2) {
            lo_b += 1;
            hi_b -= 1;
        }
        DevBuf<F128> d_eq_lo(alloc), d_eq_hi(alloc);
        DevBuf<IntervalU64> d_p_ivs(alloc);
        DevBuf<F128> d_m1(alloc), d_mi(alloc), d_w6(alloc);
        if (int rc = d_eq_lo.allocate(alloc, 1ull << lo_b)) return rc;
        if (int rc = d_eq_hi.allocate(alloc, 1ull << hi_b)) return rc;
        if (int rc = d_p_ivs.allocate(alloc, pair_ivs.size())) return rc;
        if (int rc = d_m1.allocate(alloc, 1)) return rc;
        if (int rc = d_mi.allocate(alloc, 1)) return rc;
        if (int rc = d_w6.allocate(alloc, 6)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_lo.ptr, mlv_arg.data() + 1, (int)lo_b, stream)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_hi.ptr, mlv_arg.data() + 1 + lo_b, (int)hi_b, stream)) return rc;
        UNION_CUDA_TRY(cudaMemcpyAsync(d_p_ivs.ptr, pair_ivs.data(), pair_ivs.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_m1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_mi.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_w6.ptr, 0, 6 * sizeof(F128), stream));

        F128 r1 = mlv_arg[1];
        F128 r1_inv = f128_inv_host(r1);
        F128 kappa = f128_mul_hd(f128_add_hd(f128_one(), r1), r1_inv);

        if (use_dense_tables) {
            for (size_t ti = 0; ti < tables.size(); ti++) {
                const auto& t = tables[ti];
                if (t.n_t == 0 || t.used_cols == 0) continue;
                uint64_t g_per_col = (t.n_t + 1ull) >> 1;
                FastDivU64 groups_div = FastDivU64::make(g_per_col);
                if (has_table_pre(ti)) {
                    uint64_t ng = (uint64_t)t.used_cols * g_per_col;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((ng + tpb - 1) / tpb, 8192ull);
                    if (grid == 0) grid = 1;
                    zc_pass1_round23_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                        d_a_table_pre[ti], d_b_table_pre[ti], 0ull, t.padded_word_start,
                        t.n_t, 0u, t.used_cols, nu, groups_div,
                        d_fold_tab.ptr, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b, kappa,
                        d_m1.ptr, d_mi.ptr, d_w6.ptr);
                } else if (dense_ab_cached) {
                    uint64_t ng = (uint64_t)t.used_cols * g_per_col;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((ng + tpb - 1) / tpb, 8192ull);
                    if (grid == 0) grid = 1;
                    zc_pass1_round23_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                        a_dense_ptr, b_dense_ptr, t.dense_word_start, t.padded_word_start,
                        t.n_t, 0u, t.used_cols, nu, groups_div,
                        d_fold_tab.ptr, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b, kappa,
                        d_m1.ptr, d_mi.ptr, d_w6.ptr);
                } else {
                    uint32_t chunk_cols = (uint32_t)std::max<uint64_t>(1ull, tile_words / t.n_t);
                    for (uint32_t c0 = 0; c0 < t.used_cols; c0 += chunk_cols) {
                        uint32_t n_cc = std::min<uint32_t>(chunk_cols, t.used_cols - c0);
                        if (int rc = eval_ab_dense_chunk_gpu(
                                d_q, t, c0, n_cc, 0ull, a_dense_ptr, b_dense_ptr, stream)) {
                            return rc;
                        }
                        uint64_t ng = (uint64_t)n_cc * g_per_col;
                        unsigned tpb = 256u;
                        unsigned grid = (unsigned)std::min<uint64_t>((ng + tpb - 1) / tpb, 8192ull);
                        if (grid == 0) grid = 1;
                        zc_pass1_round23_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                            a_dense_ptr, b_dense_ptr, 0ull, t.padded_word_start,
                            t.n_t, c0, n_cc, nu, groups_div,
                            d_fold_tab.ptr, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b, kappa,
                            d_m1.ptr, d_mi.ptr, d_w6.ptr);
                    }
                }
            }
        } else if (full_ab_cached) {
            uint64_t ng = groups.intervals.empty() ? 0ull : groups.intervals.back().end;
            if (ng > 0) {
                unsigned tpb = 256u;
                unsigned grid = (unsigned)std::min<uint64_t>((ng + tpb - 1) / tpb, 8192ull);
                if (grid == 0) grid = 1;
                zc_pass1_round23_tile_kernel<0><<<grid, tpb, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                    reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                    d_fold_tab.ptr, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b, kappa,
                    d_p_ivs.ptr, (uint32_t)pair_ivs.size(), 0ull, ng,
                    d_m1.ptr, d_mi.ptr, d_w6.ptr);
            }
        } else {
            // Stream macro-tiles over groups: pack consecutive intervals up to `max_g_per_tile`
            size_t gi = 0;
            uint64_t g_pos = groups.intervals.empty() ? 0ull : groups.intervals[0].start;
            uint64_t max_g_per_tile = std::max<uint64_t>(1ull, tile_words / 2ull);
            while (gi < groups.intervals.size()) {
                uint64_t g0 = g_pos;
                uint64_t g_limit = g0 + max_g_per_tile;
                uint64_t g1 = g0;
                while (gi < groups.intervals.size() && groups.intervals[gi].start < g_limit) {
                    if (groups.intervals[gi].end <= g_limit) {
                        g1 = groups.intervals[gi].end;
                        gi++;
                        if (gi < groups.intervals.size()) g_pos = groups.intervals[gi].start;
                    } else {
                        g1 = g_limit;
                        g_pos = g_limit;
                        break;
                    }
                }
                uint64_t ng = g1 - g0;
                if (ng == 0) continue;
                uint64_t w_start = g0 * 2ull;
                uint64_t w_cnt = ng * 2ull;
                if (int rc = eval_ab_tile_from_q_gpu(
                        d_q, tables, nu, w_start, w_cnt, d_a_tile.ptr, d_b_tile.ptr, stream)) {
                    return rc;
                }

                unsigned tpb = 256u;
                unsigned grid = (unsigned)std::min<uint64_t>((ng + tpb - 1) / tpb, 8192ull);
                if (grid == 0) grid = 1;
                zc_pass1_round23_tile_kernel<0><<<grid, tpb, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                    reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                    d_fold_tab.ptr, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b, kappa,
                    d_p_ivs.ptr, (uint32_t)pair_ivs.size(), g0, ng,
                    d_m1.ptr, d_mi.ptr, d_w6.ptr);
            }
        }

        F128 sum1{}, sum_inf{}, agg[6]{};
        UNION_CUDA_TRY(cudaMemcpyAsync(&sum1, d_m1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&sum_inf, d_mi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(agg, d_w6.ptr, 6 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_eq_lo.reset(); d_eq_hi.reset(); d_p_ivs.reset(); d_m1.reset(); d_mi.reset(); d_w6.reset();

        F128 m1a = f128_mul_hd(mlv_arg[0], sum1);
        F128 mia = sum_inf;
        out_proof.multilinear_rounds.push_back({m1a, mia});
        challenger.observe_f128(blake3_ch::ChF128{m1a.lo, m1a.hi});
        challenger.observe_f128(blake3_ch::ChF128{mia.lo, mia.hi});
        F128 rho1{};
        if (int rc = grind_or_sample_u32(grinding.round_bits, rho1)) return rc;
        out_claim.a_point_mlv.push_back(rho1);

        F128 w[6] = {
            f128_mul_hd(r1_inv, agg[2]),
            f128_mul_hd(r1_inv, agg[0]),
            f128_mul_hd(r1_inv, agg[1]),
            f128_mul_hd(r1_inv, agg[3]),
            f128_mul_hd(r1_inv, agg[4]),
            f128_mul_hd(r1_inv, agg[5]),
        };
        F128 rho1_sq = f128_square_host(rho1);
        F128 c0 = w[0], c1 = f128_add_hd(f128_add_hd(w[0], w[1]), w[2]), c2 = w[2];
        F128 c3 = w[3], c4 = f128_add_hd(f128_add_hd(w[3], w[4]), w[5]), c5 = w[5];
        F128 m1b = f128_add_hd(f128_add_hd(c0, f128_mul_hd(c1, rho1)), f128_mul_hd(c2, rho1_sq));
        F128 mib = f128_add_hd(f128_add_hd(c3, f128_mul_hd(c4, rho1)), f128_mul_hd(c5, rho1_sq));
        out_proof.multilinear_rounds.push_back({m1b, mib});
        challenger.observe_f128(blake3_ch::ChF128{m1b.lo, m1b.hi});
        challenger.observe_f128(blake3_ch::ChF128{mib.lo, mib.hi});
        F128 rho2{};
        if (int rc = grind_or_sample_u32(grinding.round_bits, rho2)) return rc;
        out_claim.a_point_mlv.push_back(rho2);

        // Pass 2: Fold 4 -> 1 directly to quarter level and emit Round 4 message
        uint64_t quarter = domain >> 2;
        auto pair_cover = shrink_intervals_u64(groups.intervals);
        std::vector<IntervalU64> store_ivs;
        store_ivs.reserve(pair_cover.size());
        for (const auto& p : pair_cover) store_ivs.push_back(IntervalU64{2ull * p.start, 2ull * p.end});
        cur_layout.init(std::move(store_ivs));
        is_sparse = true;

        if (int rc = d_a_cur.allocate(alloc, cur_layout.len)) return rc;
        if (int rc = d_b_cur.allocate(alloc, cur_layout.len)) return rc;

        uint32_t q_eq_vars = (n_mlv - 2) - 1;
        size_t q_hi_b = 0, q_lo_b = 0;
        split_eq_lengths(q_eq_vars, 12, q_hi_b, q_lo_b);
        DevBuf<F128> dq_lo(alloc), dq_hi(alloc), dm4_1(alloc), dm4_i(alloc);
        DevBuf<IntervalU64> d_pc(alloc), d_givs(alloc);
        DevBuf<uint64_t> d_soffs(alloc);
        if (int rc = dq_lo.allocate(alloc, 1ull << q_lo_b)) return rc;
        if (int rc = dq_hi.allocate(alloc, 1ull << q_hi_b)) return rc;
        if (int rc = dm4_1.allocate(alloc, 1)) return rc;
        if (int rc = dm4_i.allocate(alloc, 1)) return rc;
        if (int rc = d_pc.allocate(alloc, pair_cover.size())) return rc;
        if (int rc = d_soffs.allocate(alloc, cur_layout.offs.size())) return rc;
        if (int rc = d_givs.allocate(alloc, groups.intervals.size())) return rc;

        std::vector<F128> r_next4(n_mlv - 2);
        r_next4[0] = f128_one();
        for (uint32_t j = 1; j < n_mlv - 2; j++) r_next4[j] = mlv_arg[2 + j];
        if (int rc = fast_affine::fa_build_eq_device(dq_lo.ptr, r_next4.data() + 1, (int)q_lo_b, stream)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(dq_hi.ptr, r_next4.data() + 1 + q_lo_b, (int)q_hi_b, stream)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(dm4_1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(dm4_i.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_pc.ptr, pair_cover.data(), pair_cover.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_soffs.ptr, cur_layout.offs.data(), cur_layout.offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_givs.ptr, groups.intervals.data(), groups.intervals.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));

        F128 op1 = f128_add_hd(f128_one(), rho1);
        F128 op2 = f128_add_hd(f128_one(), rho2);
        F128 lam0 = f128_mul_hd(op1, op2);
        F128 lam1 = f128_mul_hd(rho1, op2);
        F128 lam2 = f128_mul_hd(op1, rho2);
        F128 lam3 = f128_mul_hd(rho1, rho2);

        bool pass2_dense_ok = use_dense_tables;
        std::vector<uint64_t> h_col_dst_all;
        std::vector<size_t> t_col_dst_off(tables.size(), 0);
        uint64_t total_dense_slots_p2 = 0ull;
        if (pass2_dense_ok) {
            for (size_t ti = 0; ti < tables.size(); ti++) {
                const auto& t = tables[ti];
                t_col_dst_off[ti] = h_col_dst_all.size();
                if (t.n_t == 0 || t.used_cols == 0) continue;
                uint64_t pairs_per_col = (t.n_t + 3ull) >> 2;
                for (uint32_t c = 0; c < t.used_cols; c++) {
                    uint64_t p_s = (t.padded_word_start + ((uint64_t)c << nu)) >> 2;
                    uint64_t p_e = p_s + pairs_per_col;
                    size_t lo = 0, hi = pair_cover.size();
                    while (lo < hi) {
                        size_t mid = lo + ((hi - lo) >> 1);
                        if (pair_cover[mid].end <= p_s) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo >= pair_cover.size() || pair_cover[lo].start > p_s || pair_cover[lo].end < p_e) {
                        pass2_dense_ok = false;
                        break;
                    }
                    h_col_dst_all.push_back(cur_layout.offs[lo] + 2ull * (p_s - pair_cover[lo].start));
                    total_dense_slots_p2 += 2ull * pairs_per_col;
                }
                if (!pass2_dense_ok) break;
            }
        }

        if (pass2_dense_ok) {
            if (total_dense_slots_p2 < cur_layout.len && cur_layout.len > 0) {
                UNION_CUDA_TRY(cudaMemsetAsync(d_a_cur.ptr, 0, cur_layout.len * sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(d_b_cur.ptr, 0, cur_layout.len * sizeof(F128), stream));
            }
            DevBuf<uint64_t> d_col_dst_all(alloc);
            if (!h_col_dst_all.empty()) {
                if (int rc = d_col_dst_all.allocate(alloc, h_col_dst_all.size())) return rc;
                UNION_CUDA_TRY(cudaMemcpyAsync(d_col_dst_all.ptr, h_col_dst_all.data(),
                    h_col_dst_all.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            }
            for (size_t ti = 0; ti < tables.size(); ti++) {
                const auto& t = tables[ti];
                if (t.n_t == 0 || t.used_cols == 0) continue;
                uint64_t pairs_per_col = (t.n_t + 3ull) >> 2;
                FastDivU64 pairs_div = FastDivU64::make(pairs_per_col);
                const uint64_t* t_dst = d_col_dst_all.ptr + t_col_dst_off[ti];
                if (has_table_pre(ti)) {
                    uint64_t np = (uint64_t)t.used_cols * pairs_per_col;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((np + tpb - 1) / tpb, 8192ull);
                    if (grid == 0) grid = 1;
                    zc_pass2_fold4_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                        d_a_table_pre[ti], d_b_table_pre[ti], 0ull, t.padded_word_start,
                        t.n_t, 0u, t.used_cols, nu, pairs_div, t_dst,
                        d_fold_tab.ptr, lam0, lam1, lam2, lam3,
                        dq_lo.ptr, dq_hi.ptr, (uint32_t)q_lo_b,
                        d_a_cur.ptr, d_b_cur.ptr, dm4_1.ptr, dm4_i.ptr);
                } else if (dense_ab_cached) {
                    uint64_t np = (uint64_t)t.used_cols * pairs_per_col;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((np + tpb - 1) / tpb, 8192ull);
                    if (grid == 0) grid = 1;
                    zc_pass2_fold4_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                        a_dense_ptr, b_dense_ptr, t.dense_word_start, t.padded_word_start,
                        t.n_t, 0u, t.used_cols, nu, pairs_div, t_dst,
                        d_fold_tab.ptr, lam0, lam1, lam2, lam3,
                        dq_lo.ptr, dq_hi.ptr, (uint32_t)q_lo_b,
                        d_a_cur.ptr, d_b_cur.ptr, dm4_1.ptr, dm4_i.ptr);
                } else {
                    uint32_t chunk_cols = (uint32_t)std::max<uint64_t>(1ull, tile_words / t.n_t);
                    for (uint32_t c0 = 0; c0 < t.used_cols; c0 += chunk_cols) {
                        uint32_t n_cc = std::min<uint32_t>(chunk_cols, t.used_cols - c0);
                        if (int rc = eval_ab_dense_chunk_gpu(
                                d_q, t, c0, n_cc, 0ull, a_dense_ptr, b_dense_ptr, stream)) {
                            return rc;
                        }
                        uint64_t np = (uint64_t)n_cc * pairs_per_col;
                        unsigned tpb = 256u;
                        unsigned grid = (unsigned)std::min<uint64_t>((np + tpb - 1) / tpb, 8192ull);
                        if (grid == 0) grid = 1;
                        zc_pass2_fold4_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                            a_dense_ptr, b_dense_ptr, 0ull, t.padded_word_start,
                            t.n_t, c0, n_cc, nu, pairs_div, t_dst + c0,
                            d_fold_tab.ptr, lam0, lam1, lam2, lam3,
                            dq_lo.ptr, dq_hi.ptr, (uint32_t)q_lo_b,
                            d_a_cur.ptr, d_b_cur.ptr, dm4_1.ptr, dm4_i.ptr);
                    }
                }
            }
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        } else if (full_ab_cached) {
            if (!pair_cover.empty()) {
                uint64_t g_start = 0ull;
                uint64_t g_cur_end = 2ull * pair_cover.back().end;
                uint64_t ng = g_cur_end - g_start;
                unsigned tpb = 256u;
                unsigned grid = (unsigned)std::min<uint64_t>((ng / 2ull + tpb - 1) / tpb, 8192ull);
                if (grid == 0) grid = 1;
                zc_pass2_fold4_tile_kernel<0><<<grid, tpb, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                    reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                    g_start, g_cur_end, d_fold_tab.ptr, lam0, lam1, lam2, lam3,
                    d_pc.ptr, d_soffs.ptr, (uint32_t)pair_cover.size(),
                    d_givs.ptr, (uint32_t)groups.intervals.size(),
                    dq_lo.ptr, dq_hi.ptr, (uint32_t)q_lo_b,
                    d_a_cur.ptr, d_b_cur.ptr, dm4_1.ptr, dm4_i.ptr);
            }
        } else {
            size_t pi = 0;
            uint64_t p_pos = pair_cover.empty() ? 0ull : pair_cover[0].start;
            uint64_t max_p_per_tile = std::max<uint64_t>(1ull, tile_words / 4ull);
            while (pi < pair_cover.size()) {
                uint64_t p0 = p_pos;
                uint64_t p_limit = p0 + max_p_per_tile;
                uint64_t p1 = p0;
                while (pi < pair_cover.size() && pair_cover[pi].start < p_limit) {
                    if (pair_cover[pi].end <= p_limit) {
                        p1 = pair_cover[pi].end;
                        pi++;
                        if (pi < pair_cover.size()) p_pos = pair_cover[pi].start;
                    } else {
                        p1 = p_limit;
                        p_pos = p_limit;
                        break;
                    }
                }
                uint64_t g_start = 2ull * p0;
                uint64_t g_cur_end = 2ull * p1;
                uint64_t ng = g_cur_end - g_start;
                if (ng == 0) continue;
                if (int rc = eval_ab_tile_from_q_gpu(
                        d_q, tables, nu, g_start * 2ull, ng * 2ull, d_a_tile.ptr, d_b_tile.ptr, stream)) {
                    return rc;
                }

                unsigned tpb = 256u;
                unsigned grid = (unsigned)std::min<uint64_t>((ng / 2ull + tpb - 1) / tpb, 8192ull);
                if (grid == 0) grid = 1;
                zc_pass2_fold4_tile_kernel<0><<<grid, tpb, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                    reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                    g_start, g_cur_end, d_fold_tab.ptr, lam0, lam1, lam2, lam3,
                    d_pc.ptr, d_soffs.ptr, (uint32_t)pair_cover.size(),
                    d_givs.ptr, (uint32_t)groups.intervals.size(),
                    dq_lo.ptr, dq_hi.ptr, (uint32_t)q_lo_b,
                    d_a_cur.ptr, d_b_cur.ptr, dm4_1.ptr, dm4_i.ptr);
            }
        }
        F128 m4_1{}, m4_i{};
        UNION_CUDA_TRY(cudaMemcpyAsync(&m4_1, dm4_1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&m4_i, dm4_i.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        dq_lo.reset(); dq_hi.reset(); dm4_1.reset(); dm4_i.reset();
        d_pc.reset(); d_soffs.reset(); d_givs.reset();

        out_proof.multilinear_rounds.push_back({m4_1, m4_i});
        challenger.observe_f128(blake3_ch::ChF128{m4_1.lo, m4_1.hi});
        challenger.observe_f128(blake3_ch::ChF128{m4_i.lo, m4_i.hi});
        F128 rho3{};
        if (int rc = grind_or_sample_u32(grinding.round_bits, rho3)) return rc;
        out_claim.a_point_mlv.push_back(rho3);

        domain = quarter;
        round_idx = 2; // rho1, rho2 folded; rho3 pending fold
    } else {
        // Fallback / small or single-run path: materialize compacted `(a_cur, b_cur)` at k_skip level
        auto elem_ivs = padding_useful_block_intervals(bool_padding_runs, K_SKIP);
        cur_layout.init(std::move(elem_ivs));
        is_sparse = !padding_is_single_run(bool_padding_runs) && (cur_layout.len * 2ull <= domain);
        if (!is_sparse) {
            cur_layout.init({IntervalU64{0ull, domain}});
        }
        if (int rc = d_a_cur.allocate(alloc, cur_layout.len)) return rc;
        if (int rc = d_b_cur.allocate(alloc, cur_layout.len)) return rc;

        DevBuf<IntervalU64> d_sivs(alloc);
        DevBuf<uint64_t> d_soffs(alloc);
        if (int rc = d_sivs.allocate(alloc, cur_layout.intervals.size())) return rc;
        if (int rc = d_soffs.allocate(alloc, cur_layout.offs.size())) return rc;
        UNION_CUDA_TRY(cudaMemcpyAsync(d_sivs.ptr, cur_layout.intervals.data(), cur_layout.intervals.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_soffs.ptr, cur_layout.offs.data(), cur_layout.offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

        // Stream elements: 1 word = 2 elems (`k_skip=6` -> 8 bytes/elem)
        bool r2_dense_ok = use_dense_tables;
        std::vector<uint64_t> h_r2_col_dst;
        std::vector<size_t> t_r2_col_off(tables.size(), 0);
        uint64_t total_r2_elems = 0ull;
        if (r2_dense_ok) {
            for (size_t ti = 0; ti < tables.size(); ti++) {
                const auto& t = tables[ti];
                t_r2_col_off[ti] = h_r2_col_dst.size();
                if (t.n_t == 0 || t.used_cols == 0) continue;
                for (uint32_t c = 0; c < t.used_cols; c++) {
                    uint64_t y_s = 2ull * (t.padded_word_start + ((uint64_t)c << nu));
                    uint64_t y_e = y_s + 2ull * t.n_t;
                    size_t lo = 0, hi = cur_layout.intervals.size();
                    while (lo < hi) {
                        size_t mid = lo + ((hi - lo) >> 1);
                        if (cur_layout.intervals[mid].end <= y_s) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo >= cur_layout.intervals.size() || cur_layout.intervals[lo].start > y_s || cur_layout.intervals[lo].end < y_e) {
                        r2_dense_ok = false;
                        break;
                    }
                    h_r2_col_dst.push_back(cur_layout.offs[lo] + (y_s - cur_layout.intervals[lo].start));
                    total_r2_elems += 2ull * t.n_t;
                }
                if (!r2_dense_ok) break;
            }
        }
        if (r2_dense_ok) {
            if (total_r2_elems < cur_layout.len && cur_layout.len > 0) {
                UNION_CUDA_TRY(cudaMemsetAsync(d_a_cur.ptr, 0, cur_layout.len * sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(d_b_cur.ptr, 0, cur_layout.len * sizeof(F128), stream));
            }
            DevBuf<uint64_t> d_r2_col_dst(alloc);
            if (!h_r2_col_dst.empty()) {
                if (int rc = d_r2_col_dst.allocate(alloc, h_r2_col_dst.size())) return rc;
                UNION_CUDA_TRY(cudaMemcpyAsync(d_r2_col_dst.ptr, h_r2_col_dst.data(),
                    h_r2_col_dst.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            }
            for (size_t ti = 0; ti < tables.size(); ti++) {
                const auto& t = tables[ti];
                if (t.n_t == 0 || t.used_cols == 0) continue;
                FastDivU64 nt_div = FastDivU64::make(t.n_t);
                const uint64_t* t_dst = d_r2_col_dst.ptr + t_r2_col_off[ti];
                if (has_table_pre(ti)) {
                    uint64_t nw = (uint64_t)t.used_cols * t.n_t;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((nw + tpb - 1) / tpb, 65535ull);
                    if (grid == 0) grid = 1;
                    zc_round2_fold_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                        d_a_table_pre[ti], d_b_table_pre[ti], 0ull, nt_div, t.used_cols,
                        t_dst, d_fold_tab.ptr, d_a_cur.ptr, d_b_cur.ptr);
                } else if (dense_ab_cached) {
                    uint64_t nw = (uint64_t)t.used_cols * t.n_t;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((nw + tpb - 1) / tpb, 65535ull);
                    if (grid == 0) grid = 1;
                    zc_round2_fold_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                        a_dense_ptr, b_dense_ptr, t.dense_word_start, nt_div, t.used_cols,
                        t_dst, d_fold_tab.ptr, d_a_cur.ptr, d_b_cur.ptr);
                } else {
                    uint32_t chunk_cols = (uint32_t)std::max<uint64_t>(1ull, tile_words / t.n_t);
                    for (uint32_t c0 = 0; c0 < t.used_cols; c0 += chunk_cols) {
                        uint32_t n_cc = std::min<uint32_t>(chunk_cols, t.used_cols - c0);
                        if (int rc = eval_ab_dense_chunk_gpu(
                                d_q, t, c0, n_cc, 0ull, a_dense_ptr, b_dense_ptr, stream)) {
                            return rc;
                        }
                        uint64_t nw = (uint64_t)n_cc * t.n_t;
                        unsigned tpb = 256u;
                        unsigned grid = (unsigned)std::min<uint64_t>((nw + tpb - 1) / tpb, 65535ull);
                        if (grid == 0) grid = 1;
                        zc_round2_fold_dense_kernel<0><<<grid, tpb, 0, stream>>>(
                            a_dense_ptr, b_dense_ptr, 0ull, nt_div, n_cc,
                            t_dst + c0, d_fold_tab.ptr, d_a_cur.ptr, d_b_cur.ptr);
                    }
                }
            }
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        } else if (full_ab_cached) {
            if (!cur_layout.intervals.empty()) {
                uint64_t cnt_e = cur_layout.intervals.back().end;
                unsigned tpb = 256u;
                unsigned grid = (unsigned)std::min<uint64_t>((cnt_e + tpb - 1) / tpb, 2048ull);
                if (grid == 0) grid = 1;
                zc_round2_fold_tile_kernel<0><<<grid, tpb, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                    reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                    0ull, cnt_e, d_fold_tab.ptr,
                    d_sivs.ptr, d_soffs.ptr, (uint32_t)cur_layout.intervals.size(),
                    d_a_cur.ptr, d_b_cur.ptr);
            }
        } else {
            for (const auto& iv : cur_layout.intervals) {
                uint64_t y0 = iv.start;
                while (y0 < iv.end) {
                    uint64_t y_aligned = y0 & ~1ull;
                    uint64_t max_e = tile_words * 2ull;
                    uint64_t y1 = std::min(iv.end, y_aligned + max_e);
                    uint64_t w_start = y_aligned >> 1;
                    uint64_t w_end = (y1 + 1ull) >> 1;
                    uint64_t w_cnt = w_end - w_start;
                    if (int rc = eval_ab_tile_from_q_gpu(
                            d_q, tables, nu, w_start, w_cnt, d_a_tile.ptr, d_b_tile.ptr, stream)) {
                        return rc;
                    }
                    uint64_t cnt_e = y1 - y_aligned;
                    unsigned tpb = 256u;
                    unsigned grid = (unsigned)std::min<uint64_t>((cnt_e + tpb - 1) / tpb, 2048ull);
                    if (grid == 0) grid = 1;
                    zc_round2_fold_tile_kernel<0><<<grid, tpb, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_a_tile.ptr),
                        reinterpret_cast<const uint8_t*>(d_b_tile.ptr),
                        y_aligned, cnt_e, d_fold_tab.ptr,
                        d_sivs.ptr, d_soffs.ptr, (uint32_t)cur_layout.intervals.size(),
                        d_a_cur.ptr, d_b_cur.ptr);
                    y0 = y1;
                }
            }
        }
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_sivs.reset();
        d_soffs.reset();

        if (!is_sparse) {
            // Ensure zero outside intervals
        }
        // Compute Round 2 message (`round_idx = 0`)
        if (n_mlv > 0) {
            uint64_t n_pairs = domain >> 1;
            if (is_sparse) {
                // Expand or compute directly — for sparse small fallback, expand if small else run msg kernel
                DevBuf<F128> da_d(alloc), db_d(alloc);
                if (int rc = da_d.allocate(alloc, domain)) return rc;
                if (int rc = db_d.allocate(alloc, domain)) return rc;
                UNION_CUDA_TRY(cudaMemsetAsync(da_d.ptr, 0, domain * sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(db_d.ptr, 0, domain * sizeof(F128), stream));
                DevBuf<IntervalU64> di(alloc); DevBuf<uint64_t> doff(alloc);
                if (int rc = di.allocate(alloc, cur_layout.intervals.size())) return rc;
                if (int rc = doff.allocate(alloc, cur_layout.offs.size())) return rc;
                UNION_CUDA_TRY(cudaMemcpyAsync(di.ptr, cur_layout.intervals.data(), cur_layout.intervals.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(doff.ptr, cur_layout.offs.data(), cur_layout.offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                zc_expand_to_dense_kernel<0><<<256, 256, 0, stream>>>(
                    d_a_cur.ptr, d_b_cur.ptr, di.ptr, doff.ptr, (uint32_t)cur_layout.intervals.size(),
                    da_d.ptr, db_d.ptr);
                d_a_cur = std::move(da_d);
                d_b_cur = std::move(db_d);
                is_sparse = false;
            }
            size_t hb = 0, lb = 0;
            split_eq_lengths(n_mlv - 1, 12, hb, lb);
            DevBuf<F128> dlo(alloc), dhi(alloc), dm1(alloc), dmi(alloc);
            if (int rc = dlo.allocate(alloc, 1ull << lb)) return rc;
            if (int rc = dhi.allocate(alloc, 1ull << hb)) return rc;
            if (int rc = dm1.allocate(alloc, 1)) return rc;
            if (int rc = dmi.allocate(alloc, 1)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(dlo.ptr, mlv_arg.data() + 1, (int)lb, stream)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(dhi.ptr, mlv_arg.data() + 1 + lb, (int)hb, stream)) return rc;
            UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
            UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
            unsigned grid = (unsigned)std::min<uint64_t>((n_pairs + 255) / 256, 8192ull);
            if (grid == 0) grid = 1;
            zc_dense_msg_kernel<0><<<grid, 256, 0, stream>>>(
                d_a_cur.ptr, d_b_cur.ptr, dlo.ptr, dhi.ptr, (uint32_t)lb, n_pairs, dm1.ptr, dmi.ptr);
            F128 m1{}, mi{};
            UNION_CUDA_TRY(cudaMemcpyAsync(&m1, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(&mi, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            m1 = f128_mul_hd(mlv_arg[0], m1);
            out_proof.multilinear_rounds.push_back({m1, mi});
            challenger.observe_f128(blake3_ch::ChF128{m1.lo, m1.hi});
            challenger.observe_f128(blake3_ch::ChF128{mi.lo, mi.hi});
            F128 rho1{};
            if (int rc = grind_or_sample_u32(grinding.round_bits, rho1)) return rc;
            out_claim.a_point_mlv.push_back(rho1);
        }
        round_idx = 0;
    }

    // Free tile & precomputed AB buffers immediately before tail rounds allocate d_a_alt/d_b_alt.
    d_a_tile.reset();
    d_b_tile.reset();
    d_fold_tab.reset();
    if (d_a_pre_owner) d_a_pre_owner->reset();
    if (d_b_pre_owner) d_b_pre_owner->reset();

    // 7. Tail rounds: fold pending challenge `a_point_mlv.back()` and compute remaining rounds
    // Pre-allocate reusable ping-pong & metadata buffers outside the loop to eliminate per-round alloc churn.
    DevBuf<F128> d_a_alt(alloc), d_b_alt(alloc);
    DevBuf<F128> d_t_lo(alloc), d_t_hi(alloc), d_t_m1(alloc), d_t_mi(alloc);
    DevBuf<IntervalU64> d_t_in_i(alloc), d_t_pc_o(alloc);
    DevBuf<uint64_t> d_t_in_o(alloc), d_t_out_o(alloc);
    auto ensure_buf = [&](auto& buf, size_t need) -> int {
        if (need > buf.count) return buf.allocate(alloc, need);
        return 0;
    };

    while (round_idx < n_mlv) {
        // Pull remaining array (<= 32768 elems) to host once & finish all remaining rounds with PCLMUL!
        if (domain <= 32768ull) {
            std::vector<F128> ha(domain, F128{0, 0}), hb_v(domain, F128{0, 0});
            if (is_sparse) {
                if (cur_layout.len > 0) {
                    std::vector<F128> sa(cur_layout.len), sb(cur_layout.len);
                    UNION_CUDA_TRY(cudaMemcpyAsync(sa.data(), d_a_cur.ptr, cur_layout.len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    UNION_CUDA_TRY(cudaMemcpyAsync(sb.data(), d_b_cur.ptr, cur_layout.len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                    for (size_t iv = 0; iv < cur_layout.intervals.size(); iv++) {
                        uint64_t s = cur_layout.intervals[iv].start;
                        uint64_t e = cur_layout.intervals[iv].end;
                        uint64_t off = cur_layout.offs[iv];
                        for (uint64_t i = 0; i < (e - s); i++) {
                            ha[s + i] = sa[off + i];
                            hb_v[s + i] = sb[off + i];
                        }
                    }
                } else {
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                }
            } else {
                UNION_CUDA_TRY(cudaMemcpyAsync(ha.data(), d_a_cur.ptr, domain * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(hb_v.data(), d_b_cur.ptr, domain * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            }
            d_a_cur.reset();
            d_b_cur.reset();
            d_a_alt.reset();
            d_b_alt.reset();

            while (round_idx < n_mlv) {
                F128 rc_cur = out_claim.a_point_mlv.back();
                uint64_t h = domain >> 1;
                for (uint64_t x = 0; x < h; x++) {
                    ha[x] = f128_add_hd(ha[2 * x], fast_affine::fa_mul_host(rc_cur, f128_add_hd(ha[2 * x], ha[2 * x + 1])));
                    hb_v[x] = f128_add_hd(hb_v[2 * x], fast_affine::fa_mul_host(rc_cur, f128_add_hd(hb_v[2 * x], hb_v[2 * x + 1])));
                }
                domain = h;
                if (round_idx + 1 < n_mlv) {
                    uint64_t np = domain >> 1;
                    auto eq = build_eq_table_hd(mlv_arg.data() + round_idx + 2, (size_t)(n_mlv - round_idx - 2));
                    F128 g1{0, 0}, gi{0, 0};
                    for (uint64_t p = 0; p < np; p++) {
                        g1 = f128_add_hd(g1, fast_affine::fa_mul_host(eq[p], fast_affine::fa_mul_host(ha[2 * p + 1], hb_v[2 * p + 1])));
                        gi = f128_add_hd(gi, fast_affine::fa_mul_host(eq[p], fast_affine::fa_mul_host(
                            f128_add_hd(ha[2 * p], ha[2 * p + 1]),
                            f128_add_hd(hb_v[2 * p], hb_v[2 * p + 1]))));
                    }
                    F128 m1 = g1;
                    out_proof.multilinear_rounds.push_back({m1, gi});
                    challenger.observe_f128(blake3_ch::ChF128{m1.lo, m1.hi});
                    challenger.observe_f128(blake3_ch::ChF128{gi.lo, gi.hi});
                    F128 rho_nxt{};
                    if (int rc = grind_or_sample_u32(grinding.round_bits, rho_nxt)) return rc;
                    out_claim.a_point_mlv.push_back(rho_nxt);
                }
                round_idx++;
            }
            out_proof.final_a_eval = ha[0];
            out_proof.final_b_eval = hb_v[0];
            break;
        }

        F128 rho_cur = out_claim.a_point_mlv.back();
        bool emit_next = (round_idx + 1 < n_mlv);

        if (is_sparse && (cur_layout.len * 2ull <= domain)) {
            auto live_out = shrink_intervals_u64(cur_layout.intervals);
            auto pair_cover = shrink_intervals_u64(live_out);
            std::vector<IntervalU64> out_ivs;
            out_ivs.reserve(pair_cover.size());
            uint64_t total_out_pairs = 0;
            if (emit_next) {
                for (const auto& p : pair_cover) {
                    out_ivs.push_back(IntervalU64{2ull * p.start, 2ull * p.end});
                    total_out_pairs += (p.end - p.start);
                }
            } else {
                out_ivs = live_out;
            }

            if (emit_next) {
                LiveLayoutHost nxt_layout;
                nxt_layout.init(std::move(out_ivs));
                if (int rc = ensure_buf(d_a_alt, nxt_layout.len)) return rc;
                if (int rc = ensure_buf(d_b_alt, nxt_layout.len)) return rc;

                uint64_t next_domain = domain >> 1;
                uint32_t rem_vars = n_mlv - (round_idx + 1) - 1;
                size_t hb = 0, lb = 0;
                split_eq_lengths(rem_vars, 12, hb, lb);
                if (int rc = ensure_buf(d_t_lo, 1ull << lb)) return rc;
                if (int rc = ensure_buf(d_t_hi, 1ull << hb)) return rc;
                if (int rc = ensure_buf(d_t_m1, 1)) return rc;
                if (int rc = ensure_buf(d_t_mi, 1)) return rc;
                if (int rc = ensure_buf(d_t_in_i, cur_layout.intervals.size())) return rc;
                if (int rc = ensure_buf(d_t_in_o, cur_layout.offs.size())) return rc;
                if (int rc = ensure_buf(d_t_pc_o, pair_cover.size())) return rc;
                if (int rc = ensure_buf(d_t_out_o, nxt_layout.offs.size())) return rc;

                if (int rc = fast_affine::fa_build_eq_device(d_t_lo.ptr, mlv_arg.data() + round_idx + 2, (int)lb, stream)) return rc;
                if (int rc = fast_affine::fa_build_eq_device(d_t_hi.ptr, mlv_arg.data() + round_idx + 2 + lb, (int)hb, stream)) return rc;
                UNION_CUDA_TRY(cudaMemsetAsync(d_t_m1.ptr, 0, sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(d_t_mi.ptr, 0, sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(d_t_in_i.ptr, cur_layout.intervals.data(), cur_layout.intervals.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(d_t_in_o.ptr, cur_layout.offs.data(), cur_layout.offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(d_t_pc_o.ptr, pair_cover.data(), pair_cover.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(d_t_out_o.ptr, nxt_layout.offs.data(), nxt_layout.offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

                unsigned grid = (unsigned)std::min<uint64_t>((total_out_pairs + 255ull) / 256ull, 8192ull);
                if (grid == 0) grid = 1;
                zc_sparse_fold_and_msg_kernel<0><<<grid, 256, 0, stream>>>(
                    d_a_cur.ptr, d_b_cur.ptr,
                    d_t_in_i.ptr, d_t_in_o.ptr, (uint32_t)cur_layout.intervals.size(),
                    d_t_pc_o.ptr, d_t_out_o.ptr, (uint32_t)pair_cover.size(), total_out_pairs,
                    rho_cur, true, d_t_lo.ptr, d_t_hi.ptr, (uint32_t)lb,
                    d_a_alt.ptr, d_b_alt.ptr, d_t_m1.ptr, d_t_mi.ptr);

                F128 m1{}, mi{};
                UNION_CUDA_TRY(cudaMemcpyAsync(&m1, d_t_m1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(&mi, d_t_mi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));

                std::swap(d_a_cur, d_a_alt);
                std::swap(d_b_cur, d_b_alt);
                cur_layout = std::move(nxt_layout);
                domain = next_domain;

                out_proof.multilinear_rounds.push_back({m1, mi});
                challenger.observe_f128(blake3_ch::ChF128{m1.lo, m1.hi});
                challenger.observe_f128(blake3_ch::ChF128{mi.lo, mi.hi});
                F128 rho_nxt{};
                if (int rc = grind_or_sample_u32(grinding.round_bits, rho_nxt)) return rc;
                out_claim.a_point_mlv.push_back(rho_nxt);
                round_idx++;
                continue;
            }
        }

        // Transition sparse -> dense if needed before dense fold
        if (is_sparse) {
            if (int rc = ensure_buf(d_a_alt, domain)) return rc;
            if (int rc = ensure_buf(d_b_alt, domain)) return rc;
            UNION_CUDA_TRY(cudaMemsetAsync(d_a_alt.ptr, 0, domain * sizeof(F128), stream));
            UNION_CUDA_TRY(cudaMemsetAsync(d_b_alt.ptr, 0, domain * sizeof(F128), stream));
            if (int rc = ensure_buf(d_t_in_i, cur_layout.intervals.size())) return rc;
            if (int rc = ensure_buf(d_t_in_o, cur_layout.offs.size())) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_t_in_i.ptr, cur_layout.intervals.data(), cur_layout.intervals.size() * sizeof(IntervalU64), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_t_in_o.ptr, cur_layout.offs.data(), cur_layout.offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            zc_expand_to_dense_kernel<0><<<256, 256, 0, stream>>>(
                d_a_cur.ptr, d_b_cur.ptr, d_t_in_i.ptr, d_t_in_o.ptr, (uint32_t)cur_layout.intervals.size(),
                d_a_alt.ptr, d_b_alt.ptr);
            std::swap(d_a_cur, d_a_alt);
            std::swap(d_b_cur, d_b_alt);
            is_sparse = false;
        }

        // Dense fold domain -> domain / 2 (fused with next-round message in ONE pass when emit_next!)
        uint64_t half = domain >> 1;
        if (int rc = ensure_buf(d_a_alt, half)) return rc;
        if (int rc = ensure_buf(d_b_alt, half)) return rc;

        if (emit_next) {
            uint64_t n_pairs = half >> 1;
            uint32_t rem_vars = n_mlv - (round_idx + 1) - 1;
            size_t hb = 0, lb = 0;
            split_eq_lengths(rem_vars, 12, hb, lb);
            if (int rc = ensure_buf(d_t_lo, 1ull << lb)) return rc;
            if (int rc = ensure_buf(d_t_hi, 1ull << hb)) return rc;
            if (int rc = ensure_buf(d_t_m1, 1)) return rc;
            if (int rc = ensure_buf(d_t_mi, 1)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(d_t_lo.ptr, mlv_arg.data() + round_idx + 2, (int)lb, stream)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(d_t_hi.ptr, mlv_arg.data() + round_idx + 2 + lb, (int)hb, stream)) return rc;
            UNION_CUDA_TRY(cudaMemsetAsync(d_t_m1.ptr, 0, sizeof(F128), stream));
            UNION_CUDA_TRY(cudaMemsetAsync(d_t_mi.ptr, 0, sizeof(F128), stream));
            unsigned mg = (unsigned)std::min<uint64_t>((n_pairs + 255ull) / 256ull, 8192ull);
            if (mg == 0) mg = 1;
            zc_dense_fold_and_msg_oop_kernel<0><<<mg, 256, 0, stream>>>(
                d_a_cur.ptr, d_b_cur.ptr, rho_cur,
                d_t_lo.ptr, d_t_hi.ptr, (uint32_t)lb, n_pairs,
                d_a_alt.ptr, d_b_alt.ptr, d_t_m1.ptr, d_t_mi.ptr);
            std::swap(d_a_cur, d_a_alt);
            std::swap(d_b_cur, d_b_alt);
            domain = half;

            F128 m1{}, mi{};
            UNION_CUDA_TRY(cudaMemcpyAsync(&m1, d_t_m1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(&mi, d_t_mi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            out_proof.multilinear_rounds.push_back({m1, mi});
            challenger.observe_f128(blake3_ch::ChF128{m1.lo, m1.hi});
            challenger.observe_f128(blake3_ch::ChF128{mi.lo, mi.hi});
            F128 rho_nxt{};
            if (int rc = grind_or_sample_u32(grinding.round_bits, rho_nxt)) return rc;
            out_claim.a_point_mlv.push_back(rho_nxt);
        } else {
            unsigned grid = (unsigned)std::min<uint64_t>((half + 255ull) / 256ull, 65535ull);
            if (grid == 0) grid = 1;
            zc_dense_fold_oop_kernel<0><<<grid, 256, 0, stream>>>(
                d_a_cur.ptr, d_b_cur.ptr, rho_cur, half, d_a_alt.ptr, d_b_alt.ptr);
            std::swap(d_a_cur, d_a_alt);
            std::swap(d_b_cur, d_b_alt);
            domain = half;
        }
        round_idx++;
    }

    if (d_a_cur.ptr != nullptr) {
        UNION_CUDA_TRY(cudaMemcpyAsync(&out_proof.final_a_eval, d_a_cur.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&out_proof.final_b_eval, d_b_cur.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_a_cur.reset();
        d_b_cur.reset();
    }

    // Observe final_a_eval and final_b_eval (note final_c_eval is already bound via round1_c!)
    challenger.observe_f128(blake3_ch::ChF128{out_proof.final_a_eval.lo, out_proof.final_a_eval.hi});
    challenger.observe_f128(blake3_ch::ChF128{out_proof.final_b_eval.lo, out_proof.final_b_eval.hi});

    out_claim.final_a_eval = out_proof.final_a_eval;
    out_claim.final_b_eval = out_proof.final_b_eval;
    return 0;
}

} // namespace flock_union
