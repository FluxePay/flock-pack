// Union Circuit Merged Opening & Jagged Multipoint Prover on GPU (M3: cuda-ghash/open_merged_union.cuh)
//
// Exact GPU port matching:
//   * crates/flock-core/src/pcs.rs (`open_batch_merged`, `merged_sumcheck_rounds_virtual`, `block_first_phase`)
//   * crates/flock-core/src/pcs/ring_switch.rs (`prove_batched_padded_with_precomputed_unbatched_and_grinding`, `linearized_coefficients`)
//   * crates/flock-core/src/pcs/jagged.rs (`JaggedParams`, `prove_multipoint_twisted_with_grinding`, `prove_frobenius_assist_with_grinding`)
//   * fast_affine::prove_affine_l0 (from cuda-ghash/fast_affine_pcs.cuh)
//
// Peak VRAM discipline (32 GiB ceiling at m=36):
//   * Merged sumcheck streams virtual W on the fly for Rounds 0 and 1, materializes
//     `(q_2, W_2)` at quarter size (<= 3.76 GiB total), and shrinks 2x per round while
//     capturing `seeded_stats` at `len == 1 << initial_k`.
//   * Multipoint twisted sumcheck computes the 128 * n_rs + n_g dual values on GPU with
//     zero 2^m intermediate eq tables, streams Round 0 of `(a_bar, b_bar)` directly from
//     eq_row/eq_col, and materializes at half size (<= 3.75 GiB) shrinking 2x per round.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
#include <emmintrin.h>
#include <wmmintrin.h>
#define OM_HAS_X86_PCLMUL 1
#endif

#include "blake3_challenger.hpp"
#include "f128.cuh"
#include "fast_affine_ntt.cuh"
#include "fast_affine_pcs.cuh"
#include "lincheck_union.cuh"
#include "ntt_host.hpp"
#include "product_gkr.cuh"
#include "union_ffi.h"
#include "zerocheck_union.cuh"

namespace flock_union {

// ---- Grinding schedules matching OpeningGrinding & MultipointGrinding --------

struct OpenGrindingSchedule {
    uint32_t ring_switch_bits = 0;
    uint32_t claim_batch_bits = 0;
    uint32_t merged_round_bits = 0;
    uint32_t mp_gamma_bits = 0;
    uint32_t mp_round_bits = 0;
    uint32_t mp_anchor_round_bits = 0;

    static OpenGrindingSchedule from_cfg(const FlockGrindingConfig& g) {
        OpenGrindingSchedule s;
        bool on = (g.zc_enabled != 0) || (g.open_ring_switch_bits > 0) ||
                  (g.open_claim_batch_bits > 0) || (g.open_merged_round_bits > 0) ||
                  (g.open_mp_gamma_bits > 0) || (g.open_mp_round_bits > 0) ||
                  (g.open_mp_anchor_round_bits > 0);
        if (!on) return s;
        s.ring_switch_bits = (g.open_ring_switch_bits > 0) ? g.open_ring_switch_bits : 3u;
        s.claim_batch_bits = (g.open_claim_batch_bits > 0) ? g.open_claim_batch_bits : 6u;
        s.merged_round_bits = (g.open_merged_round_bits > 0) ? g.open_merged_round_bits : 2u;
        s.mp_gamma_bits = (g.open_mp_gamma_bits > 0) ? g.open_mp_gamma_bits : 1u;
        s.mp_round_bits = (g.open_mp_round_bits > 0) ? g.open_mp_round_bits : 2u;
        s.mp_anchor_round_bits = (g.open_mp_anchor_round_bits > 0) ? g.open_mp_anchor_round_bits : 2u;
        return s;
    }

    uint32_t claim_batch_bits_for(size_t claim_count) const {
        return (claim_count > 1) ? claim_batch_bits : 0u;
    }

    uint32_t mp_gamma_bits_for(size_t n_rs, size_t n_groups) const {
        if (mp_gamma_bits == 0) return 0u;
        size_t total = 128ull * n_rs + n_groups;
        size_t deg = (total > 0) ? (total - 1ull) : 0ull;
        return std::max(mp_gamma_bits, bits_for_numerator(deg));
    }
};

// ---- Ring-Switch, Moore Inverse, and Basis Math ----------------------------

inline F128 bit_basis_hd(size_t t) {
    return (t < 64) ? F128{1ull << t, 0ull} : F128{0ull, 1ull << (t - 64)};
}

inline std::vector<F128> compute_moore_inverse_hd() {
    const size_t N = 128;
    std::vector<F128> m(N * N, F128{0, 0});
    for (size_t t = 0; t < N; t++) {
        F128 x = bit_basis_hd(t);
        for (size_t j = 0; j < N; j++) {
            m[t * N + j] = x;
            x = fast_affine::fa_mul_host(x, x);
        }
    }
    std::vector<F128> inv(N * N, F128{0, 0});
    for (size_t i = 0; i < N; i++) inv[i * N + i] = f128_one();

    for (size_t col = 0; col < N; col++) {
        size_t piv = col;
        while (piv < N && m[piv * N + col].lo == 0 && m[piv * N + col].hi == 0) piv++;
        if (piv != col) {
            for (size_t k = 0; k < N; k++) {
                std::swap(m[col * N + k], m[piv * N + k]);
                std::swap(inv[col * N + k], inv[piv * N + k]);
            }
        }
        F128 p = fast_affine::fa_inv_host(m[col * N + col]);
        for (size_t k = 0; k < N; k++) {
            m[col * N + k] = fast_affine::fa_mul_host(m[col * N + k], p);
            inv[col * N + k] = fast_affine::fa_mul_host(inv[col * N + k], p);
        }
        for (size_t r = 0; r < N; r++) {
            if (r != col && (m[r * N + col].lo != 0 || m[r * N + col].hi != 0)) {
                F128 f = m[r * N + col];
                for (size_t k = 0; k < N; k++) {
                    m[r * N + k] = f128_add_hd(m[r * N + k], fast_affine::fa_mul_host(f, m[col * N + k]));
                    inv[r * N + k] = f128_add_hd(inv[r * N + k], fast_affine::fa_mul_host(f, inv[col * N + k]));
                }
            }
        }
    }
    return inv;
}

inline std::vector<F128> compute_sqrt_basis_hd() {
    std::vector<F128> t(128);
    for (size_t b = 0; b < 128; b++) {
        F128 x = bit_basis_hd(b);
        for (int s = 0; s < 127; s++) x = fast_affine::fa_mul_host(x, x);
        t[b] = x;
    }
    return t;
}

inline F128 frob_inv_hd(F128 x, const F128* sqrt_basis) {
    F128 acc{0, 0};
    uint64_t lo = x.lo;
    while (lo) {
        int b = __builtin_ctzll(lo);
        lo &= lo - 1;
        acc = f128_add_hd(acc, sqrt_basis[b]);
    }
    uint64_t hi = x.hi;
    while (hi) {
        int b = __builtin_ctzll(hi);
        hi &= hi - 1;
        acc = f128_add_hd(acc, sqrt_basis[64 + b]);
    }
    return acc;
}

inline std::vector<F128> tensor_algebra_transpose_hd(const std::vector<F128>& s_hat_v) {
    std::vector<F128> u(128, F128{0, 0});
    for (size_t i_skip = 0; i_skip < 128; i_skip++) {
        F128 elem = s_hat_v[i_skip];
        for (int b = 0; b < 64; b++) {
            if ((elem.lo >> b) & 1ull) {
                if (i_skip < 64) u[b].lo |= (1ull << i_skip);
                else u[b].hi |= (1ull << (i_skip - 64));
            }
            if ((elem.hi >> b) & 1ull) {
                if (i_skip < 64) u[64 + b].lo |= (1ull << i_skip);
                else u[64 + b].hi |= (1ull << (i_skip - 64));
            }
        }
    }
    return u;
}

inline std::vector<F128> build_fold_nibble_table_hd(const std::vector<F128>& eq_r_dp) {
    // 32 nibbles * 16 entries = 512 F128 = 8 KiB (fits cleanly in __shared__ memory!)
    std::vector<F128> tab(32 * 16, F128{0, 0});
    for (size_t k = 0; k < 32; k++) {
        for (size_t v = 1; v < 16; v++) {
            size_t lb = v & (~v + 1);
            tab[k * 16 + v] = f128_add_hd(
                tab[k * 16 + (v ^ lb)],
                eq_r_dp[k * 4 + __builtin_ctz((unsigned)lb)]);
        }
    }
    return tab;
}

inline std::vector<F128> build_fold_byte_table_hd(const std::vector<F128>& eq_r_dp) {
    std::vector<F128> tab(16 * 256, F128{0, 0});
    for (size_t k = 0; k < 16; k++) {
        for (size_t v = 1; v < 256; v++) {
            size_t lb = v & (~v + 1);
            tab[k * 256 + v] = f128_add_hd(
                tab[k * 256 + (v ^ lb)],
                eq_r_dp[k * 8 + __builtin_ctz((unsigned)lb)]);
        }
    }
    return tab;
}

inline F128 fold_one_slot_hd(F128 elem, const F128* table_16x256) {
    F128 acc{0, 0};
    for (int k = 0; k < 8; k++) {
        uint8_t b0 = (uint8_t)(elem.lo >> (8 * k));
        uint8_t b1 = (uint8_t)(elem.hi >> (8 * k));
        acc = f128_add_hd(acc, table_16x256[k * 256 + b0]);
        acc = f128_add_hd(acc, table_16x256[(8 + k) * 256 + b1]);
    }
    return acc;
}

inline std::vector<F128> linearized_coefficients_hd(
    const F128* table_16x256, const F128* moore_inv)
{
    std::vector<F128> phi(128);
    for (size_t t = 0; t < 128; t++) phi[t] = fold_one_slot_hd(bit_basis_hd(t), table_16x256);
    std::vector<F128> coeffs(128, F128{0, 0});
    for (size_t j = 0; j < 128; j++) {
        F128 acc{0, 0};
        for (size_t t = 0; t < 128; t++) {
            acc = f128_add_hd(acc, fast_affine::fa_mul_host(moore_inv[j * 128 + t], phi[t]));
        }
        coeffs[j] = acc;
    }
    return coeffs;
}

// ---- JaggedParams & ScalarClaimGroups --------------------------------------

struct JaggedParamsHost {
    uint32_t n = 0; // nu
    uint32_t k = 0; // col_bits_total
    uint32_t m = 0; // dense_log
    std::vector<uint64_t> col_prefix_sums;

    uint64_t area() const { return col_prefix_sums.back(); }

    static JaggedParamsHost from_heights(const std::vector<uint64_t>& heights, uint32_t nu, uint32_t dense_log) {
        JaggedParamsHost p;
        p.n = nu;
        uint32_t kb = 0;
        while ((1ull << kb) < heights.size()) kb++;
        p.k = kb;
        p.m = dense_log;
        p.col_prefix_sums.resize(heights.size() + 1, 0ull);
        for (size_t i = 0; i < heights.size(); i++) {
            p.col_prefix_sums[i + 1] = p.col_prefix_sums[i] + heights[i];
        }
        return p;
    }
};

struct ScalarGroupHost {
    std::vector<F128> z_row;
    std::vector<F128> cols; // len 2^k
};

inline std::vector<ScalarGroupHost> scalar_claim_groups_hd(
    const std::vector<PackedDirectClaimOut>& pds,
    const F128* gammas_pd,
    uint32_t nu,
    uint32_t k_cols)
{
    std::vector<ScalarGroupHost> groups;
    size_t n_cols = (size_t)1 << k_cols;
    for (size_t idx = 0; idx < pds.size(); idx++) {
        const auto& pt = pds[idx].point;
        F128 gamma = gammas_pd[idx];
        // Find matching z_row in first-occurrence order
        size_t g_idx = groups.size();
        for (size_t g = 0; g < groups.size(); g++) {
            bool eq = true;
            for (uint32_t j = 0; j < nu; j++) {
                if (groups[g].z_row[j].lo != pt[j].lo || groups[g].z_row[j].hi != pt[j].hi) {
                    eq = false; break;
                }
            }
            if (eq) { g_idx = g; break; }
        }
        if (g_idx == groups.size()) {
            ScalarGroupHost sg;
            sg.z_row.assign(pt.begin(), pt.begin() + nu);
            sg.cols.assign(n_cols, F128{0, 0});
            groups.push_back(std::move(sg));
        }
        // Check if z_col is one-hot boolean (all gather/public_col claims are!)
        bool is_bool = true;
        size_t hot = 0;
        for (uint32_t j = 0; j < k_cols; j++) {
            F128 c = pt[nu + j];
            if (c.lo == 0 && c.hi == 0) {}
            else if (c.lo == 1 && c.hi == 0) hot |= ((size_t)1 << j);
            else { is_bool = false; break; }
        }
        if (is_bool) {
            groups[g_idx].cols[hot] = f128_add_hd(groups[g_idx].cols[hot], gamma);
        } else {
            auto eq_col = build_eq_table_hd(pt.data() + nu, k_cols);
            for (size_t c = 0; c < n_cols; c++) {
                groups[g_idx].cols[c] = f128_add_hd(
                    groups[g_idx].cols[c], fast_affine::fa_mul_host(gamma, eq_col[c]));
            }
        }
    }
    return groups;
}

// ---- Proof Outputs ---------------------------------------------------------

struct RingSwitchProofOut {
    std::vector<F128> s_hat_v;
    uint64_t grinding_nonce = 0;
};

struct FrobeniusAssistProofOut {
    F128 v{0, 0};
    std::vector<std::pair<F128, F128>> rounds;
    std::vector<uint64_t> grinding_nonces;
};

struct MultipointTwistedProofOut {
    std::vector<std::vector<F128>> values;
    std::vector<F128> group_values;
    uint64_t gamma_grinding_nonce = 0;
    std::vector<std::pair<F128, F128>> rounds;
    std::vector<uint64_t> round_grinding_nonces;
    FrobeniusAssistProofOut anchor;
};

struct MergedOpenProofOut {
    std::vector<RingSwitchProofOut> ring_switches;
    std::vector<uint64_t> batching_nonces;
    std::vector<std::pair<F128, F128>> merged_rounds;
    std::vector<uint64_t> merged_round_nonces;
    F128 q_eval{0, 0};
    MultipointTwistedProofOut frobenius;
    fast_affine::FastAffineProof inner;
};

// ---- GPU Kernels for Merged Sumcheck & Multipoint Twisted Sumcheck ---------

__device__ __forceinline__ F128 om_ldg_f128(const F128* ptr) {
    ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(ptr));
    return F128{v.x, v.y};
}

__device__ __forceinline__ F128 om_fold_one_slot(F128 elem, const F128* __restrict__ tab) {
    F128 acc{0, 0};
#pragma unroll
    for (int k = 0; k < 8; k++) {
        uint8_t b0 = (uint8_t)(elem.lo >> (8 * k));
        uint8_t b1 = (uint8_t)(elem.hi >> (8 * k));
        F128 v0 = om_ldg_f128(tab + k * 256 + b0);
        F128 v1 = om_ldg_f128(tab + (8 + k) * 256 + b1);
        acc.lo ^= v0.lo ^ v1.lo;
        acc.hi ^= v0.hi ^ v1.hi;
    }
    return acc;
}

__device__ __forceinline__ F128 om_frob_inv(F128 x, const F128* __restrict__ s_sqrt_basis) {
    F128 acc{0, 0};
    uint64_t lo = x.lo;
    while (lo) {
        int b = __ffsll((long long)lo) - 1;
        lo &= lo - 1ull;
        F128 v = s_sqrt_basis[b];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    uint64_t hi = x.hi;
    while (hi) {
        int b = __ffsll((long long)hi) - 1;
        hi &= hi - 1ull;
        F128 v = s_sqrt_basis[64 + b];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    return acc;
}

__device__ __forceinline__ void om_find_col_row_with_end(
    uint64_t e,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    uint32_t& out_col,
    uint64_t& out_row,
    uint64_t& out_col_end)
{
    uint32_t lo = 0, hi = n_cols;
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (__ldg(&d_col_ps[mid]) <= e) lo = mid;
        else hi = mid;
    }
    out_col = lo;
    uint64_t ps = __ldg(&d_col_ps[lo]);
    out_row = e - ps;
    out_col_end = __ldg(&d_col_ps[lo + 1u]);
}

__device__ __forceinline__ void om_advance_col_row(
    uint64_t e_next,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    uint32_t& col,
    uint64_t& row,
    uint64_t& col_end)
{
    if (e_next < col_end) {
        row++;
    } else {
        om_find_col_row_with_end(e_next, d_col_ps, n_cols, col, row, col_end);
    }
}

__device__ __forceinline__ F128 om_eval_virtual_w_at_col_row(
    uint32_t col,
    uint64_t row,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    const F128* __restrict__ d_rs_tab, // n_rs * 4096
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride)
{
    F128 acc{0, 0};
    for (uint32_t i = 0; i < n_rs; i++) {
        F128 x = ghash_mul_karatsuba(
            om_ldg_f128(d_rs_eq_row + i * rs_row_stride + row),
            om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col));
        F128 v = om_fold_one_slot(x, d_rs_tab + i * 4096ull);
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    for (uint32_t g = 0; g < n_g; g++) {
        F128 v = ghash_mul_karatsuba(
            om_ldg_f128(d_g_eq_row + g * g_row_stride + row),
            om_ldg_f128(d_g_cols + g * g_col_stride + col));
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
    }
    return acc;
}

__device__ __forceinline__ F128 om_fold_one_slot_nib(F128 elem, const F128* __restrict__ s_nib) {
    F128 acc{0, 0};
    uint64_t lo = elem.lo;
    uint64_t hi = elem.hi;
#pragma unroll
    for (int k = 0; k < 16; k++) {
        uint32_t n0 = (uint32_t)(lo & 0xfull);
        uint32_t n1 = (uint32_t)(hi & 0xfull);
        lo >>= 4;
        hi >>= 4;
        F128 v0 = s_nib[k * 16 + n0];
        F128 v1 = s_nib[(16 + k) * 16 + n1];
        acc.lo ^= v0.lo ^ v1.lo;
        acc.hi ^= v0.hi ^ v1.hi;
    }
    return acc;
}

inline size_t om_query_total_vram_bytes() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    return prop.totalGlobalMem;
}

__device__ __forceinline__ F128 om_warp_xor_reduce(F128 v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.lo ^= __shfl_xor_sync(0xffffffffu, v.lo, off);
        v.hi ^= __shfl_xor_sync(0xffffffffu, v.hi, off);
    }
    return v;
}

__device__ __forceinline__ void om_block_reduce2_atomic(F128 v0, F128 v1, F128* __restrict__ d_out2) {
    __shared__ F128 s_w0[8], s_w1[8];
    v0 = om_warp_xor_reduce(v0);
    v1 = om_warp_xor_reduce(v1);
    int tx = threadIdx.x;
    int lane = tx & 31;
    int warp = tx >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) {
        s_w0[warp] = v0;
        s_w1[warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        F128 r0 = (lane < nwarps) ? s_w0[lane] : F128{0, 0};
        F128 r1 = (lane < nwarps) ? s_w1[lane] : F128{0, 0};
        r0 = om_warp_xor_reduce(r0);
        r1 = om_warp_xor_reduce(r1);
        if (lane == 0) {
            if (r0.lo != 0ull) atomicXor((unsigned long long*)&d_out2[0].lo, r0.lo);
            if (r0.hi != 0ull) atomicXor((unsigned long long*)&d_out2[0].hi, r0.hi);
            if (r1.lo != 0ull) atomicXor((unsigned long long*)&d_out2[1].lo, r1.lo);
            if (r1.hi != 0ull) atomicXor((unsigned long long*)&d_out2[1].hi, r1.hi);
        }
    }
}

__device__ __forceinline__ F128 om_sel4(uint8_t idx, F128 v0, F128 v1, F128 v2, F128 v3) {
    F128 a = (idx & 1u) ? v1 : v0;
    F128 b = (idx & 1u) ? v3 : v2;
    return (idx & 2u) ? b : a;
}

__device__ __forceinline__ F128 om_eval_virtual_w_cached(
    uint64_t row,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128 rs_c[4],
    const F128* __restrict__ s_rs_nib,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128 g_c[4])
{
    F128 acc{0, 0};
    for (uint32_t i = 0; i < n_rs; i++) {
        F128 rc = rs_c[i];
        if (rc.lo != 0ull || rc.hi != 0ull) {
            F128 x = ghash_mul_karatsuba(om_ldg_f128(d_rs_eq_row + i * rs_row_stride + row), rc);
            F128 v = om_fold_one_slot_nib(x, s_rs_nib + i * 512u);
            acc.lo ^= v.lo;
            acc.hi ^= v.hi;
        }
    }
    for (uint32_t g = 0; g < n_g; g++) {
        F128 gc = g_c[g];
        if (gc.lo != 0ull || gc.hi != 0ull) {
            F128 v = ghash_mul_karatsuba(om_ldg_f128(d_g_eq_row + g * g_row_stride + row), gc);
            acc.lo ^= v.lo;
            acc.hi ^= v.hi;
        }
    }
    return acc;
}

__device__ __forceinline__ F128 om_eval_virtual_w_smem(
    uint32_t col,
    uint64_t row,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    const F128* __restrict__ s_rs_nib, // n_rs * 512 in shared memory (when n_rs <= 4)
    const F128* __restrict__ d_rs_tab, // fallback global 16*256 table
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride)
{
    F128 acc{0, 0};
    for (uint32_t i = 0; i < n_rs; i++) {
        F128 rc = om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col);
        if (rc.lo != 0ull || rc.hi != 0ull) {
            F128 x = ghash_mul_karatsuba(
                om_ldg_f128(d_rs_eq_row + i * rs_row_stride + row), rc);
            F128 v = (n_rs <= 4u)
                         ? om_fold_one_slot_nib(x, s_rs_nib + i * 512u)
                         : om_fold_one_slot(x, d_rs_tab + i * 4096ull);
            acc.lo ^= v.lo;
            acc.hi ^= v.hi;
        }
    }
    for (uint32_t g = 0; g < n_g; g++) {
        F128 gc = om_ldg_f128(d_g_cols + g * g_col_stride + col);
        if (gc.lo != 0ull || gc.hi != 0ull) {
            F128 v = ghash_mul_karatsuba(
                om_ldg_f128(d_g_eq_row + g * g_row_stride + row), gc);
            acc.lo ^= v.lo;
            acc.hi ^= v.hi;
        }
    }
    return acc;
}

// Merged Sumcheck Round 0: compute `(u0 = sum_j q[2j] * W(2j), u2 = sum_j (q0+q1)*(W0+W1))`
// Uses warp-cooperative column lookup + hoisted warp-uniform column weights + 8 KiB/claim SMEM nibble LUT.
// When WriteW0=true (high-VRAM tier >= 48 GiB), materializes `d_w0[0..area-1]` in the same pass
// so Round 1 and Round 2 fold linearly with zero virtual-W recomputation!
template <bool WriteW0, int Tag = 0>
__global__ void om_merged_round0_kernel(
    const F128* __restrict__ d_q,
    uint64_t q_len,
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    const F128* __restrict__ d_rs_nib,
    const F128* __restrict__ d_rs_tab,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_w0,
    F128* __restrict__ d_msg2)
{
    __shared__ F128 s_rs_nib[4 * 512];
    if (n_rs > 0 && n_rs <= 4u) {
        uint32_t total_nib = n_rs * 512u;
        for (uint32_t idx = threadIdx.x; idx < total_nib; idx += blockDim.x) {
            s_rs_nib[idx] = d_rs_nib[idx];
        }
    }
    __syncthreads();

    uint64_t n_pairs = (area + 1ull) >> 1;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t warp_id = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    uint64_t n_wchunks = (n_pairs + 31ull) >> 5;

    F256 a0{}, a2{};
    for (uint64_t wc = warp_id; wc < n_wchunks; wc += total_warps) {
        uint64_t j_base = wc * 32ull;
        uint64_t e_base = 2ull * j_base;
        uint64_t e_last = e_base + 63ull;
        uint32_t col0 = 0; uint64_t row0 = 0, col_end0 = 0;
        if (lane == 0u && e_base < area) {
            om_find_col_row_with_end(e_base, d_col_ps, n_cols, col0, row0, col_end0);
        }
        col0 = __shfl_sync(0xffffffffu, col0, 0);
        row0 = __shfl_sync(0xffffffffu, row0, 0);
        col_end0 = __shfl_sync(0xffffffffu, col_end0, 0);
        bool single_col = (e_last < col_end0);
        bool use_cached = single_col && (n_rs <= 4u) && (n_g <= 4u);

        F128 rs_c[4], g_c[4];
        if (use_cached) {
            for (uint32_t i = 0; i < n_rs; i++) {
                rs_c[i] = om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col0);
            }
            for (uint32_t g = 0; g < n_g; g++) {
                g_c[g] = om_ldg_f128(d_g_cols + g * g_col_stride + col0);
            }
        }

        uint64_t j = j_base + lane;
        if (j < n_pairs) {
            uint64_t e0 = 2ull * j, e1 = e0 + 1ull;
            F128 q0 = (e0 < q_len) ? om_ldg_f128(d_q + e0) : F128{0, 0};
            F128 q1 = (e1 < q_len) ? om_ldg_f128(d_q + e1) : F128{0, 0};
            F128 w0{0, 0}, w1{0, 0};
            if (e0 < area) {
                if (use_cached) {
                    uint64_t r0 = row0 + (uint64_t)(2u * lane);
                    w0 = om_eval_virtual_w_cached(r0, n_rs, d_rs_eq_row, rs_row_stride, rs_c, s_rs_nib, n_g, d_g_eq_row, g_row_stride, g_c);
                    if (e1 < area) {
                        w1 = om_eval_virtual_w_cached(r0 + 1ull, n_rs, d_rs_eq_row, rs_row_stride, rs_c, s_rs_nib, n_g, d_g_eq_row, g_row_stride, g_c);
                    }
                } else if (single_col) {
                    uint64_t r0 = row0 + (uint64_t)(2u * lane);
                    w0 = om_eval_virtual_w_smem(col0, r0, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    if (e1 < area) {
                        w1 = om_eval_virtual_w_smem(col0, r0 + 1ull, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    }
                } else {
                    uint32_t col = 0; uint64_t row = 0, col_end = 0;
                    om_find_col_row_with_end(e0, d_col_ps, n_cols, col, row, col_end);
                    w0 = om_eval_virtual_w_smem(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    if (e1 < area) {
                        om_advance_col_row(e1, d_col_ps, n_cols, col, row, col_end);
                        w1 = om_eval_virtual_w_smem(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    }
                }
                if constexpr (WriteW0) {
                    d_w0[e0] = w0;
                    if (e1 < area) d_w0[e1] = w1;
                }
            }
            f256_xor(a0, mul_unreduced_karatsuba(q0, w0));
            f256_xor(a2, mul_unreduced_karatsuba(f128_add(q0, q1), f128_add(w0, w1)));
        }
    }
    om_block_reduce2_atomic(f256_reduce(a0), f256_reduce(a2), d_msg2);
}

// Merged Sumcheck Round 1 (32 GiB tier): fold q -> q1 (`len = q1_live_len`), stream & materialize
// w1 at `r0` on the fly so Round 2 folds linearly without recomputing virtual W, AND emit `(g1_1, ginf_1)`!
template <bool WriteW1, int Tag = 0>
__global__ void om_merged_fold0_and_round1_kernel(
    const F128* __restrict__ d_q,
    uint64_t q_len,
    uint64_t area,
    F128 r0,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    const F128* __restrict__ d_rs_nib,
    const F128* __restrict__ d_rs_tab,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_q1,
    F128* __restrict__ d_w1,
    uint64_t q1_live_len,
    F128* __restrict__ d_msg2)
{
    __shared__ F128 s_rs_nib[4 * 512];
    if (n_rs > 0 && n_rs <= 4u) {
        uint32_t total_nib = n_rs * 512u;
        for (uint32_t idx = threadIdx.x; idx < total_nib; idx += blockDim.x) {
            s_rs_nib[idx] = d_rs_nib[idx];
        }
    }
    __syncthreads();

    uint64_t n_quads = (q1_live_len + 1ull) >> 1;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t warp_id = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    uint64_t n_wchunks = (n_quads + 31ull) >> 5;

    F256 a1{}, ai{};
    for (uint64_t wc = warp_id; wc < n_wchunks; wc += total_warps) {
        uint64_t k_base = wc * 32ull;
        uint64_t e_base = 4ull * k_base;
        uint64_t e_last = e_base + 127ull;
        uint32_t col0 = 0; uint64_t row0 = 0, col_end0 = 0;
        if (lane == 0u && e_base < area) {
            om_find_col_row_with_end(e_base, d_col_ps, n_cols, col0, row0, col_end0);
        }
        col0 = __shfl_sync(0xffffffffu, col0, 0);
        row0 = __shfl_sync(0xffffffffu, row0, 0);
        col_end0 = __shfl_sync(0xffffffffu, col_end0, 0);
        bool single_col = (e_last < col_end0);
        bool use_cached = single_col && (n_rs <= 4u) && (n_g <= 4u);

        F128 rs_c[4], g_c[4];
        if (use_cached) {
            for (uint32_t i = 0; i < n_rs; i++) {
                rs_c[i] = om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col0);
            }
            for (uint32_t g = 0; g < n_g; g++) {
                g_c[g] = om_ldg_f128(d_g_cols + g * g_col_stride + col0);
            }
        }

        uint64_t k = k_base + lane;
        if (k < n_quads) {
            uint64_t j0 = 2ull * k, j1 = j0 + 1ull;
            auto eval_q_pair = [&](uint64_t j) -> F128 {
                if (j >= q1_live_len) return F128{0, 0};
                F128 q0 = (2ull * j < q_len) ? om_ldg_f128(d_q + 2ull * j) : F128{0, 0};
                F128 q1 = (2ull * j + 1ull < q_len) ? om_ldg_f128(d_q + 2ull * j + 1ull) : F128{0, 0};
                return f128_add(q0, ghash_mul_karatsuba(r0, f128_add(q0, q1)));
            };
            F128 qq0 = eval_q_pair(j0), qq1 = eval_q_pair(j1);

            uint64_t base_e = 4ull * k;
            F128 ww0{0, 0}, ww1{0, 0};
            if (base_e < area) {
                F128 w0{0, 0}, w1{0, 0}, w2{0, 0}, w3{0, 0};
                if (use_cached) {
                    uint64_t rr = row0 + (uint64_t)(4u * lane);
                    w0 = om_eval_virtual_w_cached(rr, n_rs, d_rs_eq_row, rs_row_stride, rs_c, s_rs_nib, n_g, d_g_eq_row, g_row_stride, g_c);
                    if (base_e + 1ull < area) w1 = om_eval_virtual_w_cached(rr + 1ull, n_rs, d_rs_eq_row, rs_row_stride, rs_c, s_rs_nib, n_g, d_g_eq_row, g_row_stride, g_c);
                    if (base_e + 2ull < area) w2 = om_eval_virtual_w_cached(rr + 2ull, n_rs, d_rs_eq_row, rs_row_stride, rs_c, s_rs_nib, n_g, d_g_eq_row, g_row_stride, g_c);
                    if (base_e + 3ull < area) w3 = om_eval_virtual_w_cached(rr + 3ull, n_rs, d_rs_eq_row, rs_row_stride, rs_c, s_rs_nib, n_g, d_g_eq_row, g_row_stride, g_c);
                } else if (single_col) {
                    uint64_t rr = row0 + (uint64_t)(4u * lane);
                    w0 = om_eval_virtual_w_smem(col0, rr, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    if (base_e + 1ull < area) w1 = om_eval_virtual_w_smem(col0, rr + 1ull, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    if (base_e + 2ull < area) w2 = om_eval_virtual_w_smem(col0, rr + 2ull, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    if (base_e + 3ull < area) w3 = om_eval_virtual_w_smem(col0, rr + 3ull, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                } else {
                    uint32_t col = 0; uint64_t row = 0, col_end = 0;
                    om_find_col_row_with_end(base_e, d_col_ps, n_cols, col, row, col_end);
                    w0 = om_eval_virtual_w_smem(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    if (base_e + 1ull < area) {
                        om_advance_col_row(base_e + 1ull, d_col_ps, n_cols, col, row, col_end);
                        w1 = om_eval_virtual_w_smem(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                    }
                    if (base_e + 2ull < area) {
                        om_advance_col_row(base_e + 2ull, d_col_ps, n_cols, col, row, col_end);
                        w2 = om_eval_virtual_w_smem(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                        if (base_e + 3ull < area) {
                            om_advance_col_row(base_e + 3ull, d_col_ps, n_cols, col, row, col_end);
                            w3 = om_eval_virtual_w_smem(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, s_rs_nib, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                        }
                    }
                }
                ww0 = f128_add(w0, ghash_mul_karatsuba(r0, f128_add(w0, w1)));
                if (base_e + 2ull < area) {
                    ww1 = f128_add(w2, ghash_mul_karatsuba(r0, f128_add(w2, w3)));
                }
            }
            if (j0 < q1_live_len) {
                d_q1[j0] = qq0;
                if constexpr (WriteW1) d_w1[j0] = ww0;
            }
            if (j1 < q1_live_len) {
                d_q1[j1] = qq1;
                if constexpr (WriteW1) d_w1[j1] = ww1;
            }
            f256_xor(a1, mul_unreduced_karatsuba(qq1, ww1));
            f256_xor(ai, mul_unreduced_karatsuba(f128_add(qq0, qq1), f128_add(ww0, ww1)));
        }
    }
    om_block_reduce2_atomic(f256_reduce(a1), f256_reduce(ai), d_msg2);
}

// Generic fused fold+next-msg over dense/trimmed `(d_q_in, d_w_in)` -> `(d_q_out, d_w_out)`
// Supports independent `q_in_len` and `w_in_len` so Round 1 (high-VRAM tier) can fold `(d_q, d_w0)` directly.
template <int Tag = 0>
__global__ void om_fold_and_round_oop_kernel(
    const F128* __restrict__ d_q_in,
    uint64_t q_in_len,
    const F128* __restrict__ d_w_in,
    uint64_t w_in_len,
    uint64_t out_len,
    F128 r,
    bool emit_msg,
    F128* __restrict__ d_q_out,
    F128* __restrict__ d_w_out,
    F128* __restrict__ d_msg2)
{
    uint64_t n_pairs = (out_len + 1ull) >> 1;
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint64_t j0 = 2ull * p, j1 = j0 + 1ull;
        auto fold_pair = [&](const F128* src, uint64_t src_len, uint64_t j) -> F128 {
            if (j >= out_len) return F128{0, 0};
            F128 v0 = (2ull * j < src_len) ? om_ldg_f128(src + 2ull * j) : F128{0, 0};
            F128 v1 = (2ull * j + 1ull < src_len) ? om_ldg_f128(src + 2ull * j + 1ull) : F128{0, 0};
            return f128_add(v0, ghash_mul_karatsuba(r, f128_add(v0, v1)));
        };
        F128 q0 = fold_pair(d_q_in, q_in_len, j0), q1 = fold_pair(d_q_in, q_in_len, j1);
        F128 w0 = fold_pair(d_w_in, w_in_len, j0), w1 = fold_pair(d_w_in, w_in_len, j1);
        if (j0 < out_len) { d_q_out[j0] = q0; d_w_out[j0] = w0; }
        if (j1 < out_len) { d_q_out[j1] = q1; d_w_out[j1] = w1; }
        if (emit_msg) {
            f256_xor(a1, mul_unreduced_karatsuba(q1, w1));
            f256_xor(ai, mul_unreduced_karatsuba(f128_add(q0, q1), f128_add(w0, w1)));
        }
    }
    if (emit_msg) {
        om_block_reduce2_atomic(f256_reduce(a1), f256_reduce(ai), d_msg2);
    }
}

// Exact O(m * nb) branching-program DP kernel for multipoint dual values:
// Computes `sum_b w[claim][b] * g_hat(z_row[claim], z_idx[task], tc[b], tn[b])`
// Parallelized across BOTH tasks (`blockIdx.x`) AND boundary blocks (`blockIdx.y` * 128 threads),
// keeping `s_eq4s` + `s_sp` in shared memory and DP state strictly in 4 F128 registers (zero spills!).
struct OmDpTrans {
    uint8_t i0, o0, i1, o1;
};

template <int Tag = 0>
__global__ void om_mp_dual_dp_kernel(
    uint32_t num_tasks,
    uint32_t m,
    uint32_t nu,
    uint32_t nb,
    const uint64_t* __restrict__ d_tc,
    const uint64_t* __restrict__ d_tn,
    const F128* __restrict__ d_z_rows,         // n_wrows * nu
    const uint32_t* __restrict__ d_task_w_idx, // maps task -> weight row in d_weights
    const F128* __restrict__ d_weights,        // n_weight_rows * nb
    const F128* __restrict__ d_z_idx,          // num_tasks * m
    F128* __restrict__ d_out)                  // num_tasks
{
    uint32_t task = blockIdx.x;
    if (task >= num_tasks) return;

    __shared__ OmDpTrans s_sp[4][4];
    __shared__ F128 s_eq4s[64][4]; // m < 64
    __shared__ F128 s_warp[4];

    int tx = threadIdx.x;
    if (tx < 16) {
        int cd = tx >> 2;
        int s = tx & 3;
        int c = cd & 1, d = (cd >> 1) & 1;
        int carry = s & 1, cmp = (s >> 1) & 1;
        int sum0 = carry + c;
        int b0 = sum0 & 1;
        int nc0 = sum0 >> 1;
        int ncmp0 = (b0 == d) ? cmp : d;
        s_sp[cd][s].i0 = (uint8_t)(2 * b0);
        s_sp[cd][s].o0 = (uint8_t)(nc0 + (ncmp0 << 1));

        int sum1 = 1 + carry + c;
        int b1 = sum1 & 1;
        int nc1 = sum1 >> 1;
        int ncmp1 = (b1 == d) ? cmp : d;
        s_sp[cd][s].i1 = (uint8_t)(1 + 2 * b1);
        s_sp[cd][s].o1 = (uint8_t)(nc1 + (ncmp1 << 1));
    }

    uint32_t w_idx = d_task_w_idx[task];
    const F128* zr = d_z_rows + (uint64_t)w_idx * nu;
    const F128* zi = d_z_idx + (uint64_t)task * m;
    for (uint32_t l = (uint32_t)tx; l <= m && l < 64u; l += (uint32_t)blockDim.x) {
        F128 a = (l < nu) ? om_ldg_f128(zr + l) : F128{0, 0};
        F128 b = (l < m) ? om_ldg_f128(zi + l) : F128{0, 0};
        F128 a0 = f128_add(F128{1, 0}, a);
        F128 b0 = f128_add(F128{1, 0}, b);
        s_eq4s[l][0] = ghash_mul_karatsuba(a0, b0);
        s_eq4s[l][1] = ghash_mul_karatsuba(a, b0);
        s_eq4s[l][2] = ghash_mul_karatsuba(a0, b);
        s_eq4s[l][3] = ghash_mul_karatsuba(a, b);
    }
    __syncthreads();

    const F128* w_row = d_weights + (uint64_t)w_idx * nb;
    uint32_t b_start = blockIdx.y * (uint32_t)blockDim.x + (uint32_t)tx;
    uint32_t b_stride = gridDim.y * (uint32_t)blockDim.x;
    F256 acc{};

    for (uint32_t b = b_start; b < nb; b += b_stride) {
        F128 wb = om_ldg_f128(w_row + b);
        if (wb.lo == 0ull && wb.hi == 0ull) continue;
        uint64_t tc = __ldg(&d_tc[b]);
        uint64_t tn = __ldg(&d_tn[b]);

        F128 st0{0, 0}, st1{0, 0}, st2{1, 0}, st3{0, 0}; // sfx[m+1]: STATE_SUCCESS = 2
        for (int l = (int)m; l > 0; l--) {
            uint32_t cd = (uint32_t)(((tc >> l) & 1ull) | (((tn >> l) & 1ull) << 1));
            OmDpTrans t0 = s_sp[cd][0];
            OmDpTrans t1 = s_sp[cd][1];
            OmDpTrans t2 = s_sp[cd][2];
            OmDpTrans t3 = s_sp[cd][3];

            F128 n0 = f128_add(
                ghash_mul_karatsuba(s_eq4s[l][t0.i0], om_sel4(t0.o0, st0, st1, st2, st3)),
                ghash_mul_karatsuba(s_eq4s[l][t0.i1], om_sel4(t0.o1, st0, st1, st2, st3)));
            F128 n1 = f128_add(
                ghash_mul_karatsuba(s_eq4s[l][t1.i0], om_sel4(t1.o0, st0, st1, st2, st3)),
                ghash_mul_karatsuba(s_eq4s[l][t1.i1], om_sel4(t1.o1, st0, st1, st2, st3)));
            F128 n2 = f128_add(
                ghash_mul_karatsuba(s_eq4s[l][t2.i0], om_sel4(t2.o0, st0, st1, st2, st3)),
                ghash_mul_karatsuba(s_eq4s[l][t2.i1], om_sel4(t2.o1, st0, st1, st2, st3)));
            F128 n3 = f128_add(
                ghash_mul_karatsuba(s_eq4s[l][t3.i0], om_sel4(t3.o0, st0, st1, st2, st3)),
                ghash_mul_karatsuba(s_eq4s[l][t3.i1], om_sel4(t3.o1, st0, st1, st2, st3)));
            st0 = n0; st1 = n1; st2 = n2; st3 = n3;
        }
        // Final level l = 0: only state 0 is needed
        {
            uint32_t cd = (uint32_t)((tc & 1ull) | ((tn & 1ull) << 1));
            OmDpTrans t0 = s_sp[cd][0];
            F128 res0 = f128_add(
                ghash_mul_karatsuba(s_eq4s[0][t0.i0], om_sel4(t0.o0, st0, st1, st2, st3)),
                ghash_mul_karatsuba(s_eq4s[0][t0.i1], om_sel4(t0.o1, st0, st1, st2, st3)));
            f256_xor(acc, mul_unreduced_karatsuba(wb, res0));
        }
    }

    F128 val = om_warp_xor_reduce(f256_reduce(acc));
    int lane = tx & 31;
    int warp = tx >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (tx == 0) {
        F128 tot = f128_add(f128_add(s_warp[0], s_warp[1]), f128_add(s_warp[2], s_warp[3]));
        if (gridDim.y == 1u) {
            d_out[task] = tot;
        } else {
            if (tot.lo != 0ull) atomicXor((unsigned long long*)&d_out[task].lo, tot.lo);
            if (tot.hi != 0ull) atomicXor((unsigned long long*)&d_out[task].hi, tot.hi);
        }
    }
}

__device__ __forceinline__ void om_mp_eval_ab_cached(
    uint64_t e,
    uint64_t area,
    uint64_t row,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128 rs_sc[4],
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128 g_sc[4],
    F128& out_a,
    F128& out_b)
{
    if (e >= area) {
        out_a = F128{0, 0}; out_b = F128{0, 0};
        return;
    }
    F128 va{0, 0};
    for (uint32_t i = 0; i < n_rs; i++) {
        F128 sc = rs_sc[i];
        if (sc.lo != 0ull || sc.hi != 0ull) {
            F128 v = ghash_mul_karatsuba(om_ldg_f128(d_rs_eq_row + i * rs_row_stride + row), sc);
            va = f128_add(va, v);
        }
    }
    F128 vb{0, 0};
    for (uint32_t k = 0; k < n_g; k++) {
        F128 sc = g_sc[k];
        if (sc.lo != 0ull || sc.hi != 0ull) {
            F128 v = ghash_mul_karatsuba(om_ldg_f128(d_g_eq_row + k * g_row_stride + row), sc);
            vb = f128_add(vb, v);
        }
    }
    out_a = va;
    out_b = vb;
}

__device__ __forceinline__ void om_mp_eval_ab_col_row(
    uint64_t e,
    uint64_t area,
    uint32_t col,
    uint64_t row,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_scales,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    uint32_t n_g,
    const F128* __restrict__ d_g_scales,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128& out_a,
    F128& out_b)
{
    if (e >= area) {
        out_a = F128{0, 0}; out_b = F128{0, 0};
        return;
    }
    F128 va{0, 0};
    for (uint32_t i = 0; i < n_rs; i++) {
        F128 rc = om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col);
        if (rc.lo != 0ull || rc.hi != 0ull) {
            F128 v = ghash_mul_karatsuba(
                om_ldg_f128(d_rs_scales + i),
                ghash_mul_karatsuba(om_ldg_f128(d_rs_eq_row + i * rs_row_stride + row), rc));
            va = f128_add(va, v);
        }
    }
    F128 vb{0, 0};
    for (uint32_t k = 0; k < n_g; k++) {
        F128 gc = om_ldg_f128(d_g_cols + k * g_col_stride + col);
        if (gc.lo != 0ull || gc.hi != 0ull) {
            F128 v = ghash_mul_karatsuba(
                om_ldg_f128(d_g_scales + k),
                ghash_mul_karatsuba(om_ldg_f128(d_g_eq_row + k * g_row_stride + row), gc));
            vb = f128_add(vb, v);
        }
    }
    out_a = va;
    out_b = vb;
}

// Multipoint Round 0 message directly from virtual weights with hoisted warp-uniform `scale * col` factors.
template <int Tag = 0>
__global__ void om_mp_round0_msg_kernel(
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const F128* __restrict__ d_partner_nib, // 32 * 16 = 512
    F128 partner_scale_g,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_scales,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    uint32_t n_g,
    const F128* __restrict__ d_g_scales,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_msg2)
{
    __shared__ F128 s_pnib[512];
    if (n_rs > 0) {
        for (uint32_t idx = threadIdx.x; idx < 512u; idx += blockDim.x) {
            s_pnib[idx] = d_partner_nib[idx];
        }
    }
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint64_t half_area = (area + 1ull) >> 1;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t warp_id = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    uint64_t n_wchunks = (half_area + 31ull) >> 5;
    F256 a1{}, ai{};

    for (uint64_t wc = warp_id; wc < n_wchunks; wc += total_warps) {
        uint64_t j_base = wc * 32ull;
        uint64_t e_base = 2ull * j_base;
        uint64_t e_last = e_base + 63ull;
        uint32_t col0 = 0; uint64_t row0 = 0, col_end0 = 0;
        if (lane == 0u && e_base < area) {
            om_find_col_row_with_end(e_base, d_col_ps, n_cols, col0, row0, col_end0);
        }
        col0 = __shfl_sync(0xffffffffu, col0, 0);
        row0 = __shfl_sync(0xffffffffu, row0, 0);
        col_end0 = __shfl_sync(0xffffffffu, col_end0, 0);
        bool single_col = (e_last < col_end0);
        bool use_cached = single_col && (n_rs <= 4u) && (n_g <= 4u);

        F128 rs_sc[4], g_sc[4];
        if (use_cached) {
            for (uint32_t i = 0; i < n_rs; i++) {
                rs_sc[i] = ghash_mul_karatsuba(
                    om_ldg_f128(d_rs_scales + i),
                    om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col0));
            }
            for (uint32_t k = 0; k < n_g; k++) {
                g_sc[k] = ghash_mul_karatsuba(
                    om_ldg_f128(d_g_scales + k),
                    om_ldg_f128(d_g_cols + k * g_col_stride + col0));
            }
        }

        uint64_t j = j_base + lane;
        if (j < half_area) {
            uint64_t e0 = 2ull * j, e1 = e0 + 1ull;
            F128 eq0 = ghash_mul_karatsuba(
                om_ldg_f128(d_eq_lo + (e0 & lo_mask)),
                om_ldg_f128(d_eq_hi + (e0 >> n_lo_bits)));
            F128 eq1 = ghash_mul_karatsuba(
                om_ldg_f128(d_eq_lo + (e1 & lo_mask)),
                om_ldg_f128(d_eq_hi + (e1 >> n_lo_bits)));

            F128 a0, b0, a1_v, b1_v;
            if (use_cached) {
                uint64_t rr = row0 + (uint64_t)(2u * lane);
                om_mp_eval_ab_cached(e0, area, rr, n_rs, d_rs_eq_row, rs_row_stride, rs_sc, n_g, d_g_eq_row, g_row_stride, g_sc, a0, b0);
                om_mp_eval_ab_cached(e1, area, rr + 1ull, n_rs, d_rs_eq_row, rs_row_stride, rs_sc, n_g, d_g_eq_row, g_row_stride, g_sc, a1_v, b1_v);
            } else if (single_col) {
                uint64_t rr = row0 + (uint64_t)(2u * lane);
                om_mp_eval_ab_col_row(e0, area, col0, rr, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a0, b0);
                om_mp_eval_ab_col_row(e1, area, col0, rr + 1ull, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a1_v, b1_v);
            } else {
                uint32_t col = 0; uint64_t row = 0, col_end = 0;
                if (e0 < area) om_find_col_row_with_end(e0, d_col_ps, n_cols, col, row, col_end);
                om_mp_eval_ab_col_row(e0, area, col, row, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a0, b0);
                if (e1 < area) om_advance_col_row(e1, d_col_ps, n_cols, col, row, col_end);
                om_mp_eval_ab_col_row(e1, area, col, row, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a1_v, b1_v);
            }

            if (n_rs > 0) {
                F128 g0 = om_fold_one_slot_nib(eq0, s_pnib);
                F128 g1 = om_fold_one_slot_nib(eq1, s_pnib);
                f256_xor(a1, mul_unreduced_karatsuba(a1_v, g1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(a0, a1_v), f128_add(g0, g1)));
            }
            if (n_g > 0) {
                F128 e0v = ghash_mul_karatsuba(partner_scale_g, eq0);
                F128 e1v = ghash_mul_karatsuba(partner_scale_g, eq1);
                f256_xor(a1, mul_unreduced_karatsuba(b1_v, e1v));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(b0, b1_v), f128_add(e0v, e1v)));
            }
        }
    }
    om_block_reduce2_atomic(f256_reduce(a1), f256_reduce(ai), d_msg2);
}

// Fused Multipoint Round 0 fold -> (d_a_out, d_b_out) AND Round 1 message accumulation in ONE pass!
// Eliminates writing and immediately re-reading up to 8 GiB of `(d_a_mp, d_b_mp)`.
template <int Tag = 0>
__global__ void om_mp_fold0_and_round1_msg_kernel(
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const F128* __restrict__ d_partner_nib,
    F128 partner_scale_g,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_scales,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    uint32_t n_g,
    const F128* __restrict__ d_g_scales,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128 r0,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    uint64_t cur_mp_len,
    F128* __restrict__ d_msg2)
{
    __shared__ F128 s_pnib[512];
    if (n_rs > 0) {
        for (uint32_t idx = threadIdx.x; idx < 512u; idx += blockDim.x) {
            s_pnib[idx] = d_partner_nib[idx];
        }
    }
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint64_t n_pairs_1 = (cur_mp_len + 1ull) >> 1;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t warp_id = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    uint64_t n_wchunks = (n_pairs_1 + 31ull) >> 5;
    F256 a1{}, ai{};

    for (uint64_t wc = warp_id; wc < n_wchunks; wc += total_warps) {
        uint64_t p_base = wc * 32ull;
        uint64_t e_base = 4ull * p_base;
        uint64_t e_last = e_base + 127ull;
        uint32_t col0 = 0; uint64_t row0 = 0, col_end0 = 0;
        if (lane == 0u && e_base < area) {
            om_find_col_row_with_end(e_base, d_col_ps, n_cols, col0, row0, col_end0);
        }
        col0 = __shfl_sync(0xffffffffu, col0, 0);
        row0 = __shfl_sync(0xffffffffu, row0, 0);
        col_end0 = __shfl_sync(0xffffffffu, col_end0, 0);
        bool single_col = (e_last < col_end0);
        bool use_cached = single_col && (n_rs <= 4u) && (n_g <= 4u);

        F128 rs_sc[4], g_sc[4];
        if (use_cached) {
            for (uint32_t i = 0; i < n_rs; i++) {
                rs_sc[i] = ghash_mul_karatsuba(
                    om_ldg_f128(d_rs_scales + i),
                    om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col0));
            }
            for (uint32_t k = 0; k < n_g; k++) {
                g_sc[k] = ghash_mul_karatsuba(
                    om_ldg_f128(d_g_scales + k),
                    om_ldg_f128(d_g_cols + k * g_col_stride + col0));
            }
        }

        uint64_t p = p_base + lane;
        if (p < n_pairs_1) {
            uint64_t u0 = 2ull * p, u1 = u0 + 1ull;
            uint64_t e0 = 4ull * p, e1 = e0 + 1ull, e2 = e0 + 2ull, e3 = e0 + 3ull;
            F128 a00, b00, a01, b01, a10, b10, a11, b11;
            if (use_cached) {
                uint64_t rr = row0 + (uint64_t)(4u * lane);
                om_mp_eval_ab_cached(e0, area, rr,        n_rs, d_rs_eq_row, rs_row_stride, rs_sc, n_g, d_g_eq_row, g_row_stride, g_sc, a00, b00);
                om_mp_eval_ab_cached(e1, area, rr + 1ull, n_rs, d_rs_eq_row, rs_row_stride, rs_sc, n_g, d_g_eq_row, g_row_stride, g_sc, a01, b01);
                om_mp_eval_ab_cached(e2, area, rr + 2ull, n_rs, d_rs_eq_row, rs_row_stride, rs_sc, n_g, d_g_eq_row, g_row_stride, g_sc, a10, b10);
                om_mp_eval_ab_cached(e3, area, rr + 3ull, n_rs, d_rs_eq_row, rs_row_stride, rs_sc, n_g, d_g_eq_row, g_row_stride, g_sc, a11, b11);
            } else if (single_col) {
                uint64_t rr = row0 + (uint64_t)(4u * lane);
                om_mp_eval_ab_col_row(e0, area, col0, rr,        n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a00, b00);
                om_mp_eval_ab_col_row(e1, area, col0, rr + 1ull, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a01, b01);
                om_mp_eval_ab_col_row(e2, area, col0, rr + 2ull, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a10, b10);
                om_mp_eval_ab_col_row(e3, area, col0, rr + 3ull, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a11, b11);
            } else {
                uint32_t col = 0; uint64_t row = 0, col_end = 0;
                if (e0 < area) om_find_col_row_with_end(e0, d_col_ps, n_cols, col, row, col_end);
                om_mp_eval_ab_col_row(e0, area, col, row, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a00, b00);
                if (e1 < area) om_advance_col_row(e1, d_col_ps, n_cols, col, row, col_end);
                om_mp_eval_ab_col_row(e1, area, col, row, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a01, b01);
                if (e2 < area) om_advance_col_row(e2, d_col_ps, n_cols, col, row, col_end);
                om_mp_eval_ab_col_row(e2, area, col, row, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a10, b10);
                if (e3 < area) om_advance_col_row(e3, d_col_ps, n_cols, col, row, col_end);
                om_mp_eval_ab_col_row(e3, area, col, row, n_rs, d_rs_scales, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, n_g, d_g_scales, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride, a11, b11);
            }

            F128 eq0 = ghash_mul_karatsuba(
                om_ldg_f128(d_eq_lo + (u0 & lo_mask)),
                om_ldg_f128(d_eq_hi + (u0 >> n_lo_bits)));
            F128 eq1 = ghash_mul_karatsuba(
                om_ldg_f128(d_eq_lo + (u1 & lo_mask)),
                om_ldg_f128(d_eq_hi + (u1 >> n_lo_bits)));

            if (n_rs > 0) {
                F128 au0 = f128_add(a00, ghash_mul_karatsuba(r0, f128_add(a00, a01)));
                F128 au1 = f128_add(a10, ghash_mul_karatsuba(r0, f128_add(a10, a11)));
                if (u0 < cur_mp_len) d_a_out[u0] = au0;
                if (u1 < cur_mp_len) d_a_out[u1] = au1;
                F128 g0 = om_fold_one_slot_nib(eq0, s_pnib);
                F128 g1 = om_fold_one_slot_nib(eq1, s_pnib);
                f256_xor(a1, mul_unreduced_karatsuba(au1, g1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(au0, au1), f128_add(g0, g1)));
            }
            if (n_g > 0) {
                F128 bu0 = f128_add(b00, ghash_mul_karatsuba(r0, f128_add(b00, b01)));
                F128 bu1 = f128_add(b10, ghash_mul_karatsuba(r0, f128_add(b10, b11)));
                if (u0 < cur_mp_len) d_b_out[u0] = bu0;
                if (u1 < cur_mp_len) d_b_out[u1] = bu1;
                F128 e0v = ghash_mul_karatsuba(partner_scale_g, eq0);
                F128 e1v = ghash_mul_karatsuba(partner_scale_g, eq1);
                f256_xor(a1, mul_unreduced_karatsuba(bu1, e1v));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(bu0, bu1), f128_add(e0v, e1v)));
            }
        }
    }
    om_block_reduce2_atomic(f256_reduce(a1), f256_reduce(ai), d_msg2);
}

// Multipoint Rounds 1..m_mp-1: out-of-place fold `d_in -> d_out` (optionally) and/or emit message against virtual `partner`
template <int Tag = 0>
__global__ void om_mp_fold_and_msg_kernel(
    const F128* __restrict__ d_a_in,
    const F128* __restrict__ d_b_in,
    uint64_t in_len,
    bool do_fold,
    F128 r_prev,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    bool emit_msg,
    uint32_t n_rs,
    uint32_t n_g,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const F128* __restrict__ d_partner_nib,
    F128 partner_scale_g,
    F128* __restrict__ d_msg2)
{
    __shared__ F128 s_pnib[512];
    if (emit_msg && n_rs > 0) {
        for (uint32_t idx = threadIdx.x; idx < 512u; idx += blockDim.x) {
            s_pnib[idx] = d_partner_nib[idx];
        }
    }
    __syncthreads();

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint64_t cur_len = do_fold ? ((in_len + 1ull) >> 1) : in_len;
    uint64_t n_pairs = (cur_len + 1ull) >> 1;
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint64_t u0 = 2ull * p, u1 = u0 + 1ull;
        auto get_val = [&](const F128* buf, uint64_t u) -> F128 {
            if (!buf) return F128{0, 0};
            if (!do_fold) return (u < in_len) ? om_ldg_f128(buf + u) : F128{0, 0};
            F128 x0 = (2ull * u < in_len) ? om_ldg_f128(buf + 2ull * u) : F128{0, 0};
            F128 x1 = (2ull * u + 1ull < in_len) ? om_ldg_f128(buf + 2ull * u + 1ull) : F128{0, 0};
            return f128_add(x0, ghash_mul_karatsuba(r_prev, f128_add(x0, x1)));
        };

        F128 eq0{}, eq1{};
        if (emit_msg) {
            eq0 = ghash_mul_karatsuba(om_ldg_f128(d_eq_lo + (u0 & lo_mask)), om_ldg_f128(d_eq_hi + (u0 >> n_lo_bits)));
            eq1 = ghash_mul_karatsuba(om_ldg_f128(d_eq_lo + (u1 & lo_mask)), om_ldg_f128(d_eq_hi + (u1 >> n_lo_bits)));
        }

        if (n_rs > 0) {
            F128 a0 = get_val(d_a_in, u0), a1_v = get_val(d_a_in, u1);
            if (do_fold) {
                if (u0 < cur_len) d_a_out[u0] = a0;
                if (u1 < cur_len) d_a_out[u1] = a1_v;
            }
            if (emit_msg) {
                F128 g0 = om_fold_one_slot_nib(eq0, s_pnib);
                F128 g1 = om_fold_one_slot_nib(eq1, s_pnib);
                f256_xor(a1, mul_unreduced_karatsuba(a1_v, g1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(a0, a1_v), f128_add(g0, g1)));
            }
        }
        if (n_g > 0) {
            F128 b0 = get_val(d_b_in, u0), b1_v = get_val(d_b_in, u1);
            if (do_fold) {
                if (u0 < cur_len) d_b_out[u0] = b0;
                if (u1 < cur_len) d_b_out[u1] = b1_v;
            }
            if (emit_msg) {
                F128 e0 = ghash_mul_karatsuba(partner_scale_g, eq0);
                F128 e1 = ghash_mul_karatsuba(partner_scale_g, eq1);
                f256_xor(a1, mul_unreduced_karatsuba(b1_v, e1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(b0, b1_v), f128_add(e0, e1)));
            }
        }
    }

    if (emit_msg) {
        om_block_reduce2_atomic(f256_reduce(a1), f256_reduce(ai), d_msg2);
    }
}

// ---- Frobenius Assist Host Prover (runs over ~O(n_cols) blocks, <= ~2 ms) ----

inline F128 eq_at_hd(const std::vector<F128>& a, const std::vector<F128>& b) {
    // In characteristic 2, (1 + a_i)(1 + b_i) + a_i*b_i = 1 + a_i + b_i.
    F128 acc = f128_one();
    for (size_t i = 0; i < a.size(); i++) {
        F128 f = f128_add_hd(f128_one(), f128_add_hd(a[i], b[i]));
        acc = fast_affine::fa_mul_host(acc, f);
    }
    return acc;
}

// ---- Fast Host PCLMUL Helpers for Frobenius Assist & Tail Sumcheck ---------

struct AssistSparseTrans {
    uint8_t i0, o0, i1, o1;
};

#if defined(OM_HAS_X86_PCLMUL)
inline bool om_cpu_has_pclmul() {
#ifdef __PCLMUL__
    return true;
#else
    static const bool has = __builtin_cpu_supports("pclmul");
    return has;
#endif
}

__attribute__((target("pclmul,sse2")))
inline __m128i om_f128_load_xmm(F128 a) {
    return _mm_set_epi64x((long long)a.hi, (long long)a.lo);
}

__attribute__((target("pclmul,sse2")))
inline F128 om_f128_store_xmm(__m128i v) {
    F128 out;
    out.lo = (u64)_mm_cvtsi128_si64(v);
    out.hi = (u64)_mm_cvtsi128_si64(_mm_srli_si128(v, 8));
    return out;
}

__attribute__((target("pclmul,sse2")))
inline __m128i om_karatsuba_reduce_xmm(__m128i acc0, __m128i accm, __m128i acc2, __m128i poly) {
    __m128i t1 = _mm_xor_si128(accm, _mm_xor_si128(acc0, acc2));
    t1 = _mm_xor_si128(t1, _mm_xor_si128(_mm_slli_si128(acc2, 8), _mm_clmulepi64_si128(acc2, poly, 0x01)));
    return _mm_xor_si128(acc0, _mm_xor_si128(_mm_slli_si128(t1, 8), _mm_clmulepi64_si128(t1, poly, 0x01)));
}

__attribute__((target("pclmul,sse2")))
inline __m128i om_mul_xmm(__m128i va, __m128i vb, __m128i poly) {
    __m128i t0 = _mm_clmulepi64_si128(va, vb, 0x00);
    __m128i t2 = _mm_clmulepi64_si128(va, vb, 0x11);
    __m128i vax = _mm_xor_si128(va, _mm_srli_si128(va, 8));
    __m128i vbx = _mm_xor_si128(vb, _mm_srli_si128(vb, 8));
    __m128i tm = _mm_clmulepi64_si128(vax, vbx, 0x00);
    return om_karatsuba_reduce_xmm(t0, tm, t2, poly);
}

__attribute__((target("pclmul,sse2")))
inline void om_assist_level_sfx_pclmul(
    const AssistSparseTrans sparse[4][4],
    const std::array<F128, 4>& eq4_l,
    const uint8_t* cd_l,
    const uint32_t* par_l,
    size_t n_blocks,
    const std::array<F128, 4>* src_base,
    std::array<F128, 4>* dst_base)
{
    const __m128i poly = _mm_set_epi64x(0, 0x87LL);
    __m128i eqv[4], eqx[4];
    for (int i = 0; i < 4; i++) {
        eqv[i] = om_f128_load_xmm(eq4_l[i]);
        eqx[i] = _mm_xor_si128(eqv[i], _mm_srli_si128(eqv[i], 8));
    }
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t tag = cd_l[b];
        const auto& src = src_base[par_l[b]];
        __m128i sv[4], sx[4];
        for (int j = 0; j < 4; j++) {
            sv[j] = om_f128_load_xmm(src[j]);
            sx[j] = _mm_xor_si128(sv[j], _mm_srli_si128(sv[j], 8));
        }
        auto& dst = dst_base[b];
        for (int s = 0; s < 4; s++) {
            const auto& tr = sparse[tag][s];
            __m128i a0 = eqv[tr.i0], ax0 = eqx[tr.i0], b0 = sv[tr.o0], bx0 = sx[tr.o0];
            __m128i a1 = eqv[tr.i1], ax1 = eqx[tr.i1], b1 = sv[tr.o1], bx1 = sx[tr.o1];
            __m128i t0 = _mm_xor_si128(_mm_clmulepi64_si128(a0, b0, 0x00),
                                       _mm_clmulepi64_si128(a1, b1, 0x00));
            __m128i t2 = _mm_xor_si128(_mm_clmulepi64_si128(a0, b0, 0x11),
                                       _mm_clmulepi64_si128(a1, b1, 0x11));
            __m128i tm = _mm_xor_si128(_mm_clmulepi64_si128(ax0, bx0, 0x00),
                                       _mm_clmulepi64_si128(ax1, bx1, 0x00));
            dst[s] = om_f128_store_xmm(om_karatsuba_reduce_xmm(t0, tm, t2, poly));
        }
    }
}

__attribute__((target("pclmul,sse2")))
inline F128 om_assist_init_v_pclmul(
    const F128* p,
    const std::array<F128, 4>* sfx0,
    size_t nb)
{
    const __m128i poly = _mm_set_epi64x(0, 0x87LL);
    __m128i acc0 = _mm_setzero_si128();
    __m128i accm = _mm_setzero_si128();
    __m128i acc2 = _mm_setzero_si128();
    for (size_t b = 0; b < nb; b++) {
        F128 w = p[b];
        if ((w.lo | w.hi) == 0ull) continue;
        __m128i vw = om_f128_load_xmm(w);
        __m128i vwx = _mm_xor_si128(vw, _mm_srli_si128(vw, 8));
        __m128i vs = om_f128_load_xmm(sfx0[b][0]);
        __m128i vsx = _mm_xor_si128(vs, _mm_srli_si128(vs, 8));
        acc0 = _mm_xor_si128(acc0, _mm_clmulepi64_si128(vw, vs, 0x00));
        acc2 = _mm_xor_si128(acc2, _mm_clmulepi64_si128(vw, vs, 0x11));
        accm = _mm_xor_si128(accm, _mm_clmulepi64_si128(vwx, vsx, 0x00));
    }
    return om_f128_store_xmm(om_karatsuba_reduce_xmm(acc0, accm, acc2, poly));
}

__attribute__((target("pclmul,sse2")))
inline void om_assist_fold_p_pclmul(
    const uint32_t* kids,
    size_t n_kids,
    const uint8_t* prev_cd,
    const F128* prev_p,
    size_t prev_n,
    const std::array<F128, 4>& ch4,
    F128* np_out)
{
    const __m128i poly = _mm_set_epi64x(0, 0x87LL);
    __m128i cv[4], cx[4];
    for (int i = 0; i < 4; i++) {
        cv[i] = om_f128_load_xmm(ch4[i]);
        cx[i] = _mm_xor_si128(cv[i], _mm_srli_si128(cv[i], 8));
    }
    for (size_t b = 0; b < n_kids; b++) {
        size_t lo = kids[b];
        size_t hi = (b + 1 < n_kids) ? (size_t)kids[b + 1] : prev_n;
        __m128i acc0 = _mm_setzero_si128();
        __m128i accm = _mm_setzero_si128();
        __m128i acc2 = _mm_setzero_si128();
        for (size_t c = lo; c < hi; c++) {
            F128 w = prev_p[c];
            if ((w.lo | w.hi) == 0ull) continue;
            uint8_t t = prev_cd[c];
            __m128i vw = om_f128_load_xmm(w);
            __m128i vwx = _mm_xor_si128(vw, _mm_srli_si128(vw, 8));
            acc0 = _mm_xor_si128(acc0, _mm_clmulepi64_si128(cv[t], vw, 0x00));
            acc2 = _mm_xor_si128(acc2, _mm_clmulepi64_si128(cv[t], vw, 0x11));
            accm = _mm_xor_si128(accm, _mm_clmulepi64_si128(cx[t], vwx, 0x00));
        }
        np_out[b] = om_f128_store_xmm(om_karatsuba_reduce_xmm(acc0, accm, acc2, poly));
    }
}

__attribute__((target("pclmul,sse2")))
inline void om_assist_accum_bk_pclmul(
    const F128* p,
    size_t n_p,
    const uint8_t* cd_l,
    const uint32_t* par_l,
    const std::array<F128, 4>* sfx_base,
    std::array<std::array<F128, 4>, 4>& bk_out)
{
    const __m128i poly = _mm_set_epi64x(0, 0x87LL);
    __m128i a0[4][4], am[4][4], a2[4][4];
    for (int t = 0; t < 4; t++) {
        for (int j = 0; j < 4; j++) {
            a0[t][j] = _mm_setzero_si128();
            am[t][j] = _mm_setzero_si128();
            a2[t][j] = _mm_setzero_si128();
        }
    }
    for (size_t b = 0; b < n_p; b++) {
        F128 w = p[b];
        if ((w.lo | w.hi) == 0ull) continue;
        uint8_t t = cd_l[b];
        const auto& svec = sfx_base[par_l[b]];
        __m128i vw = om_f128_load_xmm(w);
        __m128i vwx = _mm_xor_si128(vw, _mm_srli_si128(vw, 8));
        for (int j = 0; j < 4; j++) {
            __m128i vs = om_f128_load_xmm(svec[j]);
            __m128i vsx = _mm_xor_si128(vs, _mm_srli_si128(vs, 8));
            a0[t][j] = _mm_xor_si128(a0[t][j], _mm_clmulepi64_si128(vw, vs, 0x00));
            a2[t][j] = _mm_xor_si128(a2[t][j], _mm_clmulepi64_si128(vw, vs, 0x11));
            am[t][j] = _mm_xor_si128(am[t][j], _mm_clmulepi64_si128(vwx, vsx, 0x00));
        }
    }
    for (int t = 0; t < 4; t++) {
        for (int j = 0; j < 4; j++) {
            bk_out[t][j] = om_f128_store_xmm(om_karatsuba_reduce_xmm(a0[t][j], am[t][j], a2[t][j], poly));
        }
    }
}

__attribute__((target("pclmul,sse2")))
inline void om_mp_fold_inplace_pclmul(
    F128* arr,
    uint64_t cur_len,
    uint64_t nxt_len,
    __m128i vr,
    __m128i vrx,
    __m128i poly)
{
    for (uint64_t u = 0; u < nxt_len; u++) {
        __m128i vx0 = om_f128_load_xmm(arr[2ull * u]);
        __m128i vx1 = (2ull * u + 1ull < cur_len) ? om_f128_load_xmm(arr[2ull * u + 1ull]) : _mm_setzero_si128();
        __m128i vd = _mm_xor_si128(vx0, vx1);
        __m128i vdx = _mm_xor_si128(vd, _mm_srli_si128(vd, 8));
        __m128i prod = om_karatsuba_reduce_xmm(
            _mm_clmulepi64_si128(vr, vd, 0x00),
            _mm_clmulepi64_si128(vrx, vdx, 0x00),
            _mm_clmulepi64_si128(vr, vd, 0x11),
            poly);
        arr[u] = om_f128_store_xmm(_mm_xor_si128(vx0, prod));
    }
}

__attribute__((target("pclmul,sse2")))
inline void om_mp_host_fold_and_msg_pclmul(
    F128* ha_mp,
    F128* hb_mp,
    size_t n_rs,
    uint32_t n_g,
    uint64_t cur_len,
    uint64_t nxt_len,
    F128 r,
    const F128* heq,
    const F128* partner_tab,
    F128 partner_scale_g,
    F128& g1_out,
    F128& gi_out)
{
    const __m128i poly = _mm_set_epi64x(0, 0x87LL);
    const __m128i vr = om_f128_load_xmm(r);
    const __m128i vrx = _mm_xor_si128(vr, _mm_srli_si128(vr, 8));

    if (n_rs > 0) om_mp_fold_inplace_pclmul(ha_mp, cur_len, nxt_len, vr, vrx, poly);
    if (n_g > 0) om_mp_fold_inplace_pclmul(hb_mp, cur_len, nxt_len, vr, vrx, poly);

    uint64_t np = (nxt_len + 1ull) >> 1;
    __m128i s1_0 = _mm_setzero_si128(), s1_m = _mm_setzero_si128(), s1_2 = _mm_setzero_si128();
    __m128i si_0 = _mm_setzero_si128(), si_m = _mm_setzero_si128(), si_2 = _mm_setzero_si128();
    const __m128i vpg = om_f128_load_xmm(partner_scale_g);

    for (uint64_t p = 0; p < np; p++) {
        uint64_t u0 = 2ull * p, u1 = u0 + 1ull;
        F128 eq0 = heq[u0], eq1 = heq[u1];
        if (n_rs > 0) {
            F128 a0 = ha_mp[u0], a1_v = (u1 < nxt_len) ? ha_mp[u1] : F128{0, 0};
            F128 g0 = fold_one_slot_hd(eq0, partner_tab);
            F128 g1 = fold_one_slot_hd(eq1, partner_tab);
            __m128i va1 = om_f128_load_xmm(a1_v), vg1 = om_f128_load_xmm(g1);
            __m128i va1x = _mm_xor_si128(va1, _mm_srli_si128(va1, 8));
            __m128i vg1x = _mm_xor_si128(vg1, _mm_srli_si128(vg1, 8));
            s1_0 = _mm_xor_si128(s1_0, _mm_clmulepi64_si128(va1, vg1, 0x00));
            s1_2 = _mm_xor_si128(s1_2, _mm_clmulepi64_si128(va1, vg1, 0x11));
            s1_m = _mm_xor_si128(s1_m, _mm_clmulepi64_si128(va1x, vg1x, 0x00));

            __m128i vad = _mm_xor_si128(om_f128_load_xmm(a0), va1);
            __m128i vgd = _mm_xor_si128(om_f128_load_xmm(g0), vg1);
            __m128i vadx = _mm_xor_si128(vad, _mm_srli_si128(vad, 8));
            __m128i vgdx = _mm_xor_si128(vgd, _mm_srli_si128(vgd, 8));
            si_0 = _mm_xor_si128(si_0, _mm_clmulepi64_si128(vad, vgd, 0x00));
            si_2 = _mm_xor_si128(si_2, _mm_clmulepi64_si128(vad, vgd, 0x11));
            si_m = _mm_xor_si128(si_m, _mm_clmulepi64_si128(vadx, vgdx, 0x00));
        }
        if (n_g > 0) {
            F128 b0 = hb_mp[u0], b1_v = (u1 < nxt_len) ? hb_mp[u1] : F128{0, 0};
            __m128i ve0 = om_mul_xmm(vpg, om_f128_load_xmm(eq0), poly);
            __m128i ve1 = om_mul_xmm(vpg, om_f128_load_xmm(eq1), poly);
            __m128i vb1 = om_f128_load_xmm(b1_v);
            __m128i vb1x = _mm_xor_si128(vb1, _mm_srli_si128(vb1, 8));
            __m128i ve1x = _mm_xor_si128(ve1, _mm_srli_si128(ve1, 8));
            s1_0 = _mm_xor_si128(s1_0, _mm_clmulepi64_si128(vb1, ve1, 0x00));
            s1_2 = _mm_xor_si128(s1_2, _mm_clmulepi64_si128(vb1, ve1, 0x11));
            s1_m = _mm_xor_si128(s1_m, _mm_clmulepi64_si128(vb1x, ve1x, 0x00));

            __m128i vbd = _mm_xor_si128(om_f128_load_xmm(b0), vb1);
            __m128i ved = _mm_xor_si128(ve0, ve1);
            __m128i vbdx = _mm_xor_si128(vbd, _mm_srli_si128(vbd, 8));
            __m128i vedx = _mm_xor_si128(ved, _mm_srli_si128(ved, 8));
            si_0 = _mm_xor_si128(si_0, _mm_clmulepi64_si128(vbd, ved, 0x00));
            si_2 = _mm_xor_si128(si_2, _mm_clmulepi64_si128(vbd, ved, 0x11));
            si_m = _mm_xor_si128(si_m, _mm_clmulepi64_si128(vbdx, vedx, 0x00));
        }
    }
    g1_out = om_f128_store_xmm(om_karatsuba_reduce_xmm(s1_0, s1_m, s1_2, poly));
    gi_out = om_f128_store_xmm(om_karatsuba_reduce_xmm(si_0, si_m, si_2, poly));
}
#endif

inline FrobeniusAssistProofOut prove_frobenius_assist_host(
    const JaggedParamsHost& params,
    const std::vector<std::pair<const F128*, const F128*>>& rs_points, // (z_row, z_col)
    const std::vector<std::vector<F128>>& rs_coeffs,                   // len 128 per RS claim
    const std::vector<ScalarGroupHost>& groups,
    const std::vector<F128>& group_coeffs,
    const std::vector<F128>& rho,
    uint32_t round_grinding_bits,
    Blake3Challenger& ch,
    fast_affine::FastAffinePowState* pow_state,
    cudaStream_t stream,
    const F128* precomputed_bound_weights = nullptr,
    size_t precomputed_nb = 0)
{
    uint32_t m = params.m;
    // Build sparse transitions[cd][s][2] = (idx_eq4, next_state)
    AssistSparseTrans sparse[4][4]{};
    for (int cd = 0; cd < 4; cd++) {
        bool c = (cd & 1) != 0, d = (cd & 2) != 0;
        for (int s = 0; s < 4; s++) {
            int carry = s & 1, cmp = (s >> 1) & 1;
            for (int a = 0; a < 2; a++) {
                int sum = a + carry + (int)c;
                bool b = (sum & 1) != 0;
                int ncarry = sum >> 1;
                int ncmp = (b == d) ? cmp : (int)d;
                int nstate = ncarry + (ncmp << 1);
                if (a == 0) { sparse[cd][s].i0 = (uint8_t)(a + 2 * (int)b); sparse[cd][s].o0 = (uint8_t)nstate; }
                else        { sparse[cd][s].i1 = (uint8_t)(a + 2 * (int)b); sparse[cd][s].o1 = (uint8_t)nstate; }
            }
        }
    }

    // assist_boundaries
    struct Bound { uint64_t tc, tnext; uint32_t run; };
    std::vector<Bound> bounds;
    size_t n_col = params.col_prefix_sums.size() - 1;
    for (size_t y = 0; y < n_col; y++) {
        uint64_t tc = params.col_prefix_sums[y], tn = params.col_prefix_sums[y + 1];
        if (!bounds.empty() && bounds.back().tc == tc && bounds.back().tnext == tn) bounds.back().run++;
        else bounds.push_back(Bound{tc, tn, 1});
    }

    // AssistBlocks
    struct Blocks {
        std::vector<std::vector<uint32_t>> starts, parent, first_child;
        std::vector<std::vector<uint8_t>> cd;
        std::vector<size_t> off;
        size_t total() const { return off.back(); }
    } blk;
    size_t nb = bounds.size();
    blk.starts.resize(m + 2);
    blk.parent.resize(m + 1);
    blk.first_child.resize(m + 1);
    blk.cd.resize(m + 1);
    blk.starts[0].resize(nb);
    for (size_t i = 0; i < nb; i++) blk.starts[0][i] = (uint32_t)i;
    auto shr64 = [](uint64_t v, uint32_t s) -> uint64_t {
        return (s >= 64u) ? 0ull : (v >> s);
    };
    for (uint32_t l = 0; l <= m; l++) {
        bool has_prev = false;
        uint64_t prev_hi_tc = 0, prev_hi_tn = 0;
        const auto& st = blk.starts[l];
        for (size_t b = 0; b < st.size(); b++) {
            uint64_t tc = bounds[st[b]].tc, tn = bounds[st[b]].tnext;
            uint8_t tag = (uint8_t)((shr64(tc, l) & 1ull) | ((shr64(tn, l) & 1ull) << 1));
            uint64_t hi_tc = shr64(tc, l + 1u);
            uint64_t hi_tn = shr64(tn, l + 1u);
            bool same = has_prev && (hi_tc == prev_hi_tc) && (hi_tn == prev_hi_tn);
            if (!same) {
                blk.starts[l + 1].push_back(st[b]);
                blk.first_child[l].push_back((uint32_t)b);
                prev_hi_tc = hi_tc;
                prev_hi_tn = hi_tn;
                has_prev = true;
            }
            blk.cd[l].push_back(tag);
            blk.parent[l].push_back((uint32_t)(blk.starts[l + 1].size() - 1));
        }
    }
    blk.off.resize(m + 3, 0);
    for (size_t l = 0; l <= m + 1; l++) blk.off[l + 1] = blk.off[l] + blk.starts[l].size();

    // Expand specs (RS + groups) and merge identical z_row
    struct Spec {
        std::vector<F128> z_row;
        std::vector<F128> col_w; // per bound block
    };
    std::vector<Spec> merged;
    auto add_spec = [&](const std::vector<F128>& zr, const std::vector<F128>& w_bounds) {
        for (auto& m_sp : merged) {
            bool eq = (m_sp.z_row.size() == zr.size());
            if (eq) {
                for (size_t i = 0; i < zr.size(); i++) {
                    if (m_sp.z_row[i].lo != zr[i].lo || m_sp.z_row[i].hi != zr[i].hi) { eq = false; break; }
                }
            }
            if (eq) {
                for (size_t i = 0; i < nb; i++) m_sp.col_w[i] = f128_add_hd(m_sp.col_w[i], w_bounds[i]);
                return;
            }
        }
        merged.push_back(Spec{zr, w_bounds});
    };

    // Exploit characteristic-2 Frobenius linearity:
    //   sum_{y in bound_b} eq(z_col^{2^j}, y) == (sum_{y in bound_b} eq(z_col, y))^{2^j}.
    // This builds `eq_col` at most once per RS claim (or zero times when precomputed
    // bound sums are supplied) instead of up to 128 times per RS claim.
    const bool use_precomp_w = (precomputed_bound_weights != nullptr && precomputed_nb == nb);
    for (size_t i = 0; i < rs_points.size(); i++) {
        int last_nz = -1;
        for (int j = 0; j < 128; j++) {
            F128 c = rs_coeffs[i][(size_t)j];
            if (c.lo != 0 || c.hi != 0) last_nz = j;
        }
        if (last_nz < 0) continue;

        std::vector<F128> zr(rs_points[i].first, rs_points[i].first + params.n);
        std::vector<F128> s_cur(nb, F128{0, 0});
        if (use_precomp_w) {
            std::memcpy(s_cur.data(), precomputed_bound_weights + i * nb, nb * sizeof(F128));
        } else {
            auto eq_col = build_eq_table_hd(rs_points[i].second, params.k);
            size_t y = 0;
            for (size_t b = 0; b < nb; b++) {
                F128 s{0, 0};
                for (uint32_t r = 0; r < bounds[b].run; r++) s = f128_add_hd(s, eq_col[y++]);
                s_cur[b] = s;
            }
        }

        std::vector<F128> wb(nb, F128{0, 0});
        for (int j = 0; j <= last_nz; j++) {
            F128 c = rs_coeffs[i][(size_t)j];
            if (c.lo != 0 || c.hi != 0) {
                for (size_t b = 0; b < nb; b++) {
                    wb[b] = fast_affine::fa_mul_host(c, s_cur[b]);
                }
                add_spec(zr, wb);
            }
            if (j < last_nz) {
                for (auto& x : zr) x = fast_affine::fa_mul_host(x, x);
                for (auto& s : s_cur) s = fast_affine::fa_mul_host(s, s);
            }
        }
    }
    for (size_t k = 0; k < groups.size(); k++) {
        std::vector<F128> wb(nb, F128{0, 0});
        if (use_precomp_w) {
            const F128* src = precomputed_bound_weights + (rs_points.size() + k) * nb;
            for (size_t b = 0; b < nb; b++) {
                wb[b] = fast_affine::fa_mul_host(group_coeffs[k], src[b]);
            }
        } else {
            size_t y = 0;
            for (size_t b = 0; b < nb; b++) {
                F128 s{0, 0};
                for (uint32_t r = 0; r < bounds[b].run; r++) s = f128_add_hd(s, groups[k].cols[y++]);
                wb[b] = fast_affine::fa_mul_host(group_coeffs[k], s);
            }
        }
        add_spec(groups[k].z_row, wb);
    }

    struct Stmt {
        std::vector<std::array<F128, 4>> eq4s;
        std::vector<std::array<F128, 4>> sfx;
        std::vector<F128> p;
        std::vector<F128> p_tmp;
        std::array<F128, 4> prefix_row{};
    };
    std::vector<Stmt> sts(merged.size());
    size_t max_zr_len = 0;
    for (const auto& sp : merged) max_zr_len = std::max(max_zr_len, sp.z_row.size());
    uint32_t lo_shared = std::min<uint32_t>(m + 1u, (uint32_t)max_zr_len);
    if (lo_shared < 1u) lo_shared = 1u;

#if defined(OM_HAS_X86_PCLMUL)
    const bool use_pclmul = om_cpu_has_pclmul();
#endif

    size_t tail_base = blk.off[lo_shared];
    std::vector<std::array<F128, 4>> shared_tail(blk.total() - tail_base, std::array<F128, 4>{});
    shared_tail[blk.off[m + 1] - tail_base][2] = f128_one(); // STATE_SUCCESS = 2
    for (int l = (int)m; l >= (int)lo_shared; l--) {
        F128 b = (l < (int)rho.size()) ? rho[l] : F128{0, 0};
        F128 b0 = f128_add_hd(f128_one(), b), b1 = b;
        std::array<F128, 4> eq4s_l = {{b0, F128{0, 0}, b1, F128{0, 0}}};
        size_t dbase = blk.off[l] - tail_base, sbase = blk.off[l + 1] - tail_base;
#if defined(OM_HAS_X86_PCLMUL)
        if (use_pclmul) {
            om_assist_level_sfx_pclmul(
                sparse, eq4s_l, blk.cd[l].data(), blk.parent[l].data(),
                blk.starts[l].size(), shared_tail.data() + sbase, shared_tail.data() + dbase);
            continue;
        }
#endif
        for (size_t b_i = 0; b_i < blk.starts[l].size(); b_i++) {
            uint8_t tag = blk.cd[l][b_i];
            uint32_t par = blk.parent[l][b_i];
            const auto& src = shared_tail[sbase + par];
            for (int s = 0; s < 4; s++) {
                const auto& tr = sparse[tag][s];
                shared_tail[dbase + b_i][s] = f128_add_hd(
                    fast_affine::fa_mul_host(eq4s_l[tr.i0], src[tr.o0]),
                    fast_affine::fa_mul_host(eq4s_l[tr.i1], src[tr.o1]));
            }
        }
    }

    for (size_t si = 0; si < merged.size(); si++) {
        auto& st = sts[si];
        st.eq4s.resize(m + 1);
        for (uint32_t l = 0; l <= m; l++) {
            F128 a = (l < merged[si].z_row.size()) ? merged[si].z_row[l] : F128{0, 0};
            F128 b = (l < rho.size()) ? rho[l] : F128{0, 0};
            F128 a0 = f128_add_hd(f128_one(), a), a1 = a;
            F128 b0 = f128_add_hd(f128_one(), b), b1 = b;
            st.eq4s[l] = {
                fast_affine::fa_mul_host(a0, b0), fast_affine::fa_mul_host(a1, b0),
                fast_affine::fa_mul_host(a0, b1), fast_affine::fa_mul_host(a1, b1)};
        }
        st.sfx.assign(tail_base, std::array<F128, 4>{});
        for (int l = (int)lo_shared - 1; l >= 0; l--) {
            bool parent_in_tail = ((uint32_t)(l + 1) == lo_shared);
            const auto& src_vec = parent_in_tail ? shared_tail : st.sfx;
            size_t dbase = blk.off[l];
            size_t sbase = parent_in_tail ? 0ull : blk.off[l + 1];
#if defined(OM_HAS_X86_PCLMUL)
            if (use_pclmul) {
                om_assist_level_sfx_pclmul(
                    sparse, st.eq4s[l], blk.cd[l].data(), blk.parent[l].data(),
                    blk.starts[l].size(), src_vec.data() + sbase, st.sfx.data() + dbase);
                continue;
            }
#endif
            for (size_t b = 0; b < blk.starts[l].size(); b++) {
                uint8_t tag = blk.cd[l][b];
                uint32_t par = blk.parent[l][b];
                const auto& src = src_vec[sbase + par];
                for (int s = 0; s < 4; s++) {
                    const auto& tr = sparse[tag][s];
                    st.sfx[dbase + b][s] = f128_add_hd(
                        fast_affine::fa_mul_host(st.eq4s[l][tr.i0], src[tr.o0]),
                        fast_affine::fa_mul_host(st.eq4s[l][tr.i1], src[tr.o1]));
                }
            }
        }
        st.p = std::move(merged[si].col_w);
        st.p_tmp.reserve(st.p.size());
        st.prefix_row = std::array<F128, 4>{{f128_one(), F128{0, 0}, F128{0, 0}, F128{0, 0}}};
    }

    F128 v{0, 0};
    for (const auto& st : sts) {
#if defined(OM_HAS_X86_PCLMUL)
        if (use_pclmul) {
            v = f128_add_hd(v, om_assist_init_v_pclmul(st.p.data(), st.sfx.data() + blk.off[0], nb));
            continue;
        }
#endif
        for (size_t b = 0; b < nb; b++) {
            F128 w = st.p[b];
            if ((w.lo | w.hi) == 0ull) continue;
            v = f128_add_hd(v, fast_affine::fa_mul_host(w, st.sfx[blk.off[0] + b][0]));
        }
    }

    FrobeniusAssistProofOut out;
    out.v = v;
    ch.observe_label("flock-frobenius-assist-v0");
    ch.observe_f128(blake3_ch::ChF128{v.lo, v.hi});

    auto dot4 = [](const std::array<F128, 4>& a, const std::array<F128, 4>& b) -> F128 {
        F128 r{0, 0};
        for (int i = 0; i < 4; i++) r = f128_add_hd(r, fast_affine::fa_mul_host(a[i], b[i]));
        return r;
    };
    auto add4 = [](const std::array<F128, 4>& a, const std::array<F128, 4>& b) {
        return std::array<F128, 4>{{
            f128_add_hd(a[0], b[0]), f128_add_hd(a[1], b[1]),
            f128_add_hd(a[2], b[2]), f128_add_hd(a[3], b[3])}};
    };
    auto comb4 = [](F128 c0, const std::array<F128, 4>& a, F128 c1, const std::array<F128, 4>& b) {
        return std::array<F128, 4>{{
            f128_add_hd(fast_affine::fa_mul_host(c0, a[0]), fast_affine::fa_mul_host(c1, b[0])),
            f128_add_hd(fast_affine::fa_mul_host(c0, a[1]), fast_affine::fa_mul_host(c1, b[1])),
            f128_add_hd(fast_affine::fa_mul_host(c0, a[2]), fast_affine::fa_mul_host(c1, b[2])),
            f128_add_hd(fast_affine::fa_mul_host(c0, a[3]), fast_affine::fa_mul_host(c1, b[3]))}};
    };

    std::array<F128, 4> ch4{};
    bool has_ch4 = false;

    std::vector<std::array<std::array<F128, 4>, 4>> per_u(sts.size()), per_bk(sts.size());
    std::vector<std::pair<std::array<F128, 4>, std::array<F128, 4>>> folded(sts.size());
    auto grind_or_sample_assist = [&](F128& r_out) {
        if (round_grinding_bits != 0u) {
            uint64_t nonce = 0;
            if (round_grinding_bits <= 10u) {
                nonce = ch.grind_pow(round_grinding_bits);
                blake3_ch::ChF128 s = ch.sample_f128();
                r_out = F128{s.lo, s.hi};
            } else {
                fast_affine::fa_blake3_pow_grind_and_sample_f128(
                    ch, round_grinding_bits, nonce, r_out, pow_state, stream);
            }
            out.grinding_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = ch.sample_f128();
            r_out = F128{s.lo, s.hi};
        }
    };

    for (uint32_t l = 0; l <= m; l++) {
        for (size_t si = 0; si < sts.size(); si++) {
            auto& st = sts[si];
            if (has_ch4) {
                const auto& kids = blk.first_child[l - 1];
                const auto& prev_cd = blk.cd[l - 1];
                size_t nc = st.p.size();
                st.p_tmp.resize(kids.size());
#if defined(OM_HAS_X86_PCLMUL)
                if (use_pclmul) {
                    om_assist_fold_p_pclmul(
                        kids.data(), kids.size(), prev_cd.data(),
                        st.p.data(), nc, ch4, st.p_tmp.data());
                } else
#endif
                {
                    for (size_t b = 0; b < kids.size(); b++) {
                        size_t lo = kids[b], hi = (b + 1 < kids.size()) ? kids[b + 1] : nc;
                        F128 acc{0, 0};
                        for (size_t c = lo; c < hi; c++) {
                            F128 w = st.p[c];
                            if ((w.lo | w.hi) == 0ull) continue;
                            acc = f128_add_hd(acc, fast_affine::fa_mul_host(ch4[prev_cd[c]], w));
                        }
                        st.p_tmp[b] = acc;
                    }
                }
                st.p.swap(st.p_tmp);
            }
            std::array<std::array<F128, 4>, 4> bk{};
            size_t pbase = blk.off[l + 1];
            bool in_tail = (pbase >= tail_base);
            const auto& sfx_src = in_tail ? shared_tail : st.sfx;
            size_t adj_base = in_tail ? (pbase - tail_base) : pbase;
#if defined(OM_HAS_X86_PCLMUL)
            if (use_pclmul) {
                om_assist_accum_bk_pclmul(
                    st.p.data(), st.p.size(), blk.cd[l].data(),
                    blk.parent[l].data(), sfx_src.data() + adj_base, bk);
            } else
#endif
            {
                for (size_t b = 0; b < st.p.size(); b++) {
                    F128 w = st.p[b];
                    if ((w.lo | w.hi) == 0ull) continue;
                    uint8_t t = blk.cd[l][b];
                    const auto& svec = sfx_src[adj_base + blk.parent[l][b]];
                    for (int j = 0; j < 4; j++) {
                        bk[t][j] = f128_add_hd(bk[t][j], fast_affine::fa_mul_host(w, svec[j]));
                    }
                }
            }
            per_bk[si] = bk;

            std::array<std::array<F128, 4>, 4> uv{};
            for (int cd = 0; cd < 4; cd++) {
                for (int s = 0; s < 4; s++) {
                    const auto& tr = sparse[cd][s];
                    uv[cd][tr.o0] = f128_add_hd(uv[cd][tr.o0], fast_affine::fa_mul_host(st.prefix_row[s], st.eq4s[l][tr.i0]));
                    uv[cd][tr.o1] = f128_add_hd(uv[cd][tr.o1], fast_affine::fa_mul_host(st.prefix_row[s], st.eq4s[l][tr.i1]));
                }
            }
            per_u[si] = uv;
        }

        F128 g1{0, 0}, gi{0, 0};
        for (size_t si = 0; si < sts.size(); si++) {
            g1 = f128_add_hd(g1, f128_add_hd(dot4(per_u[si][1], per_bk[si][1]), dot4(per_u[si][3], per_bk[si][3])));
            gi = f128_add_hd(gi, f128_add_hd(
                dot4(add4(per_u[si][0], per_u[si][1]), add4(per_bk[si][0], per_bk[si][1])),
                dot4(add4(per_u[si][2], per_u[si][3]), add4(per_bk[si][2], per_bk[si][3]))));
        }
        ch.observe_f128(blake3_ch::ChF128{g1.lo, g1.hi});
        ch.observe_f128(blake3_ch::ChF128{gi.lo, gi.hi});
        F128 rc{};
        grind_or_sample_assist(rc);
        out.rounds.push_back({g1, gi});

        F128 rc1 = f128_add_hd(f128_one(), rc);
        F128 dg1{0, 0}, dgi{0, 0};
        for (size_t si = 0; si < sts.size(); si++) {
            auto ud0 = comb4(rc1, per_u[si][0], rc, per_u[si][1]);
            auto ud1 = comb4(rc1, per_u[si][2], rc, per_u[si][3]);
            auto d0 = comb4(rc1, per_bk[si][0], rc, per_bk[si][1]);
            auto d1 = comb4(rc1, per_bk[si][2], rc, per_bk[si][3]);
            dg1 = f128_add_hd(dg1, dot4(ud1, d1));
            dgi = f128_add_hd(dgi, dot4(add4(ud0, ud1), add4(d0, d1)));
            folded[si] = {ud0, ud1};
        }
        ch.observe_f128(blake3_ch::ChF128{dg1.lo, dg1.hi});
        ch.observe_f128(blake3_ch::ChF128{dgi.lo, dgi.hi});
        F128 rd{};
        grind_or_sample_assist(rd);
        out.rounds.push_back({dg1, dgi});

        F128 rd1 = f128_add_hd(f128_one(), rd);
        for (size_t si = 0; si < sts.size(); si++) {
            sts[si].prefix_row = comb4(rd1, folded[si].first, rd, folded[si].second);
        }
        ch4 = {
            fast_affine::fa_mul_host(rc1, rd1), fast_affine::fa_mul_host(rc, rd1),
            fast_affine::fa_mul_host(rc1, rd), fast_affine::fa_mul_host(rc, rd)};
        has_ch4 = true;
    }
    return out;
}

// ---- Top-Level Merged Opening Prover ---------------------------------------

inline int prove_open_batch_merged_union_gpu(
    const FlockPcsConfig& pcs_cfg,
    const F128* d_q,
    const uint8_t* d_l0_tree,
    uint64_t q_len,
    uint32_t nu,
    const std::vector<uint64_t>& heights,
    const std::vector<std::vector<F128>>& x_outers, // [x_ab_full, x_c_full]
    const std::vector<std::vector<F128>>& precomputed_s_hat_v,
    const std::vector<PackedDirectClaimOut>& packed_direct,
    const std::vector<F128>& moore_inv,
    const std::vector<F128>& sqrt_basis,
    const OpenGrindingSchedule& grinding,
    Blake3Challenger& challenger,
    MergedOpenProofOut& out_proof,
    const fast_affine::FastAffineAlloc& alloc,
    fast_affine::FastAffinePowState* pow_state,
    cudaStream_t stream,
    const F128* d_l0_codeword = nullptr,
    bool l0_codeword_lane_major = false,
    uint32_t l0_codeword_live_lanes = 0)
{
    out_proof = MergedOpenProofOut{};
    challenger.observe_label("flock-merged-open-v1");

    size_t n_rs = x_outers.size();
    size_t n_pd = packed_direct.size();
    uint32_t dense_log = pcs_cfg.m - 7u;
    JaggedParamsHost params = JaggedParamsHost::from_heights(heights, nu, dense_log);
    uint64_t area = params.area();
    uint32_t n_cols = (uint32_t)heights.size();

    // 1. Ring Switch (with precomputed s_hat_v)
    struct RsWork {
        F128 sumcheck_claim{0, 0};
        std::vector<F128> eq_r_dp;
        std::vector<F128> table_16x256;
        std::vector<F128> table_32x16;
    };
    std::vector<RsWork> rs_work(n_rs);
    out_proof.ring_switches.resize(n_rs);
    for (size_t i = 0; i < n_rs; i++) {
        challenger.observe_label("flock-ring-switch-v0");
        const auto& s_hat_v = precomputed_s_hat_v[i];
        out_proof.ring_switches[i].s_hat_v = s_hat_v;
        std::vector<blake3_ch::ChF128> ch_s(128);
        for (size_t b = 0; b < 128; b++) ch_s[b] = blake3_ch::ChF128{s_hat_v[b].lo, s_hat_v[b].hi};
        challenger.observe_f128_slice(ch_s.data(), 128);

        std::vector<F128> r_dp(7);
        if (grinding.ring_switch_bits != 0) {
            uint64_t nonce = 0;
            if (int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128_vec(
                    challenger, grinding.ring_switch_bits, nonce, r_dp.data(), 7, pow_state, stream)) {
                return rc;
            }
            out_proof.ring_switches[i].grinding_nonce = nonce;
        } else {
            std::vector<blake3_ch::ChF128> ch_r(7);
            challenger.sample_f128_vec(ch_r.data(), 7);
            for (int b = 0; b < 7; b++) r_dp[b] = F128{ch_r[b].lo, ch_r[b].hi};
        }
        auto eq_r_dp = build_eq_table_hd(r_dp.data(), 7);
        auto s_hat_u = tensor_algebra_transpose_hd(s_hat_v);
        F128 sc{0, 0};
        for (size_t b = 0; b < 128; b++) sc = f128_add_hd(sc, fast_affine::fa_mul_host(s_hat_u[b], eq_r_dp[b]));
        rs_work[i].sumcheck_claim = sc;
        rs_work[i].eq_r_dp = std::move(eq_r_dp);
    }

    // 2. Observe packed_direct values & sample/grind batching gammas
    for (const auto& pd : packed_direct) {
        challenger.observe_f128(blake3_ch::ChF128{pd.value.lo, pd.value.hi});
    }
    size_t n_gammas = n_rs + n_pd;
    uint32_t batch_bits = grinding.claim_batch_bits_for(n_gammas);
    std::vector<F128> gammas(n_gammas);
    if (batch_bits != 0) {
        uint64_t nonce = 0;
        if (int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128_vec(
                challenger, batch_bits, nonce, gammas.data(), n_gammas, pow_state, stream)) {
            return rc;
        }
        out_proof.batching_nonces.push_back(nonce);
    } else {
        std::vector<blake3_ch::ChF128> cg(n_gammas);
        challenger.sample_f128_vec(cg.data(), n_gammas);
        for (size_t i = 0; i < n_gammas; i++) gammas[i] = F128{cg[i].lo, cg[i].hi};
    }

    F128 target{0, 0};
    std::vector<std::vector<F128>> coeffs(n_rs);
    for (size_t i = 0; i < n_rs; i++) {
        target = f128_add_hd(target, fast_affine::fa_mul_host(gammas[i], rs_work[i].sumcheck_claim));
        std::vector<F128> scaled(128);
        for (size_t b = 0; b < 128; b++) scaled[b] = fast_affine::fa_mul_host(gammas[i], rs_work[i].eq_r_dp[b]);
        rs_work[i].table_16x256 = build_fold_byte_table_hd(scaled);
        rs_work[i].table_32x16 = build_fold_nibble_table_hd(scaled);
        coeffs[i] = linearized_coefficients_hd(rs_work[i].table_16x256.data(), moore_inv.data());
    }
    for (size_t i = 0; i < n_pd; i++) {
        target = f128_add_hd(target, fast_affine::fa_mul_host(gammas[n_rs + i], packed_direct[i].value));
    }

    auto pd_groups = scalar_claim_groups_hd(packed_direct, gammas.data() + n_rs, nu, params.k);
    uint32_t n_g = (uint32_t)pd_groups.size();

    // Upload virtual weight descriptors once for both Merged Sumcheck and Multipoint
    uint64_t row_stride = 1ull << nu;
    uint64_t col_stride = 1ull << params.k;
    DevBuf<uint64_t> d_col_ps(alloc);
    DevBuf<F128> d_rs_row(alloc), d_rs_col(alloc), d_rs_tab(alloc), d_rs_nib(alloc);
    DevBuf<F128> d_g_row(alloc), d_g_col(alloc);
    if (int rc = d_col_ps.allocate(alloc, params.col_prefix_sums.size())) return rc;
    UNION_CUDA_TRY(cudaMemcpyAsync(d_col_ps.ptr, params.col_prefix_sums.data(),
        params.col_prefix_sums.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

    if (n_rs > 0) {
        if (int rc = d_rs_row.allocate(alloc, n_rs * row_stride)) return rc;
        if (int rc = d_rs_col.allocate(alloc, n_rs * col_stride)) return rc;
        if (int rc = d_rs_tab.allocate(alloc, n_rs * 4096ull)) return rc;
        if (int rc = d_rs_nib.allocate(alloc, n_rs * 512ull)) return rc;
        for (size_t i = 0; i < n_rs; i++) {
            if (int rc = fast_affine::fa_build_eq_device(d_rs_row.ptr + i * row_stride, x_outers[i].data() + 1, (int)nu, stream)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(d_rs_col.ptr + i * col_stride, x_outers[i].data() + 1 + nu, (int)params.k, stream)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_rs_tab.ptr + i * 4096ull, rs_work[i].table_16x256.data(),
                4096ull * sizeof(F128), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_rs_nib.ptr + i * 512ull, rs_work[i].table_32x16.data(),
                512ull * sizeof(F128), cudaMemcpyHostToDevice, stream));
        }
    }
    if (n_g > 0) {
        if (int rc = d_g_row.allocate(alloc, n_g * row_stride)) return rc;
        if (int rc = d_g_col.allocate(alloc, n_g * col_stride)) return rc;
        for (uint32_t g = 0; g < n_g; g++) {
            if (int rc = fast_affine::fa_build_eq_device(d_g_row.ptr + g * row_stride, pd_groups[g].z_row.data(), (int)nu, stream)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_g_col.ptr + g * col_stride, pd_groups[g].cols.data(),
                col_stride * sizeof(F128), cudaMemcpyHostToDevice, stream));
        }
    }
    UNION_CUDA_TRY(cudaStreamSynchronize(stream));

    // 3. Merged Sumcheck (automatic VRAM-tiered virtual-W elimination + ping-pong fold)
    //   * High-VRAM tier (>= 48 GiB, e.g. 96 GiB RTX PRO 6000): materialize `d_w0` in Round 0
    //     (1x virtual-W evaluation total; Rounds 1..2 fold linearly).
    //   * 32 GiB tier (< 48 GiB, e.g. 32 GiB RTX PRO 4500): stream Round 0, materialize `d_w1`
    //     in Round 1 (2x virtual-W evaluation total; Round 2 folds linearly; peak < 24 GiB).
    const size_t vram_total = om_query_total_vram_bytes();
    const bool high_vram = (vram_total >= (48ull << 30));

    uint32_t seed_len = 1u << pcs_cfg.initial_k;
    uint32_t live_lanes = (pcs_cfg.num_lanes == 0) ? seed_len : pcs_cfg.num_lanes;
    std::vector<F128> rho;
    rho.reserve(dense_log);
    std::vector<F128> seeded_stats;
    F128 q_eval{0, 0};

    auto grind_merged_round = [&](F128& out_r) -> int {
        if (grinding.merged_round_bits != 0) {
            uint64_t nonce = 0;
            int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128(
                challenger, grinding.merged_round_bits, nonce, out_r, pow_state, stream);
            if (rc) return rc;
            out_proof.merged_round_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = challenger.sample_f128();
            out_r = F128{s.lo, s.hi};
        }
        return 0;
    };

    if (dense_log >= 2) {
        DevBuf<F128> d_msg2(alloc);
        if (int rc = d_msg2.allocate(alloc, 2)) return rc;
        F128 h_msg2[2]{};

        // Round 0
        DevBuf<F128> d_w0(alloc);
        const bool mat_w0 = high_vram && (area > 0);
        if (mat_w0) {
            if (int rc = d_w0.allocate(alloc, area)) return rc;
        }
        UNION_CUDA_TRY(cudaMemsetAsync(d_msg2.ptr, 0, 2 * sizeof(F128), stream));
        uint64_t n_pairs_0 = (area + 1ull) >> 1;
        unsigned g0 = (unsigned)std::min<uint64_t>((n_pairs_0 + 255) / 256, 8192);
        if (g0 == 0) g0 = 1;
        if (mat_w0) {
            om_merged_round0_kernel<true, 0><<<g0, 256, 0, stream>>>(
                d_q, q_len, area, d_col_ps.ptr, n_cols, (uint32_t)n_rs,
                d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_nib.ptr, d_rs_tab.ptr,
                n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
                d_w0.ptr, d_msg2.ptr);
        } else {
            om_merged_round0_kernel<false, 0><<<g0, 256, 0, stream>>>(
                d_q, q_len, area, d_col_ps.ptr, n_cols, (uint32_t)n_rs,
                d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_nib.ptr, d_rs_tab.ptr,
                n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
                nullptr, d_msg2.ptr);
        }
        UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2, d_msg2.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

        F128 g1_0 = f128_add_hd(target, h_msg2[0]);
        F128 gi_0 = h_msg2[1];
        challenger.observe_f128(blake3_ch::ChF128{g1_0.lo, g1_0.hi});
        challenger.observe_f128(blake3_ch::ChF128{gi_0.lo, gi_0.hi});
        F128 r0{};
        if (int rc = grind_merged_round(r0)) return rc;
        out_proof.merged_rounds.push_back({g1_0, gi_0});
        rho.push_back(r0);

        // Round 1: materialize `(d_q1, d_w1)` at half size
        uint64_t q1_len = std::max<uint64_t>(n_pairs_0, (q_len + 1ull) >> 1);
        DevBuf<F128> d_q1(alloc), d_w1(alloc);
        if (int rc = d_q1.allocate(alloc, q1_len)) return rc;
        if (int rc = d_w1.allocate(alloc, q1_len)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(d_msg2.ptr, 0, 2 * sizeof(F128), stream));
        uint64_t n_quads = (q1_len + 1ull) >> 1;
        unsigned g1k = (unsigned)std::min<uint64_t>((n_quads + 255) / 256, 8192);
        if (g1k == 0) g1k = 1;
        if (mat_w0) {
            om_fold_and_round_oop_kernel<0><<<g1k, 256, 0, stream>>>(
                d_q, q_len, d_w0.ptr, area, q1_len, r0, true,
                d_q1.ptr, d_w1.ptr, d_msg2.ptr);
        } else {
            om_merged_fold0_and_round1_kernel<true, 0><<<g1k, 256, 0, stream>>>(
                d_q, q_len, area, r0, d_col_ps.ptr, n_cols, (uint32_t)n_rs,
                d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_nib.ptr, d_rs_tab.ptr,
                n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
                d_q1.ptr, d_w1.ptr, q1_len, d_msg2.ptr);
        }
        UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2, d_msg2.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_w0.reset(); // Free full-size W0 immediately!

        F128 g1_1 = h_msg2[0], gi_1 = h_msg2[1];
        challenger.observe_f128(blake3_ch::ChF128{g1_1.lo, g1_1.hi});
        challenger.observe_f128(blake3_ch::ChF128{gi_1.lo, gi_1.hi});
        F128 r1{};
        if (int rc = grind_merged_round(r1)) return rc;
        out_proof.merged_rounds.push_back({g1_1, gi_1});
        rho.push_back(r1);

        if ((1ull << (dense_log - 1u)) == seed_len && seeded_stats.empty()) {
            seeded_stats.assign(live_lanes, F128{0, 0});
            size_t copy_n = std::min<size_t>(live_lanes, q1_len);
            UNION_CUDA_TRY(cudaMemcpyAsync(seeded_stats.data(), d_q1.ptr, copy_n * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }

        // Round 2: linear fold `(d_q1, d_w1) -> (d_q_cur, d_w_cur)` at quarter size + Round 2 msg
        uint64_t cur_len = (q1_len + 1ull) >> 1;
        if (cur_len < 2ull) cur_len = 2ull;
        DevBuf<F128> d_q_cur(alloc), d_w_cur(alloc);
        if (int rc = d_q_cur.allocate(alloc, cur_len)) return rc;
        if (int rc = d_w_cur.allocate(alloc, cur_len)) return rc;
        bool emit_r2 = (dense_log > 2u);
        if (emit_r2) {
            UNION_CUDA_TRY(cudaMemsetAsync(d_msg2.ptr, 0, 2 * sizeof(F128), stream));
        }
        unsigned g2k = (unsigned)std::min<uint64_t>((((cur_len + 1ull) >> 1) + 255) / 256, 8192);
        if (g2k == 0) g2k = 1;
        om_fold_and_round_oop_kernel<0><<<g2k, 256, 0, stream>>>(
            d_q1.ptr, q1_len, d_w1.ptr, q1_len, cur_len, r1, emit_r2,
            d_q_cur.ptr, d_w_cur.ptr, d_msg2.ptr);
        if ((1ull << (dense_log - 2u)) == seed_len && seeded_stats.empty()) {
            seeded_stats.assign(live_lanes, F128{0, 0});
            size_t copy_n = std::min<size_t>(live_lanes, cur_len);
            UNION_CUDA_TRY(cudaMemcpyAsync(seeded_stats.data(), d_q_cur.ptr, copy_n * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        }
        if (emit_r2) {
            UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2, d_msg2.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        }
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_q1.reset(); // Free half-size buffers immediately!
        d_w1.reset();

        F128 g1_cur = emit_r2 ? h_msg2[0] : F128{0, 0};
        F128 gi_cur = emit_r2 ? h_msg2[1] : F128{0, 0};

        // Rounds 2 .. dense_log - 1 (reusable ping-pong buffers on GPU; pull to host once cur_len <= 16384)
        DevBuf<F128> d_q_pong(alloc), d_w_pong(alloc);
        bool on_host = false;
        std::vector<F128> hq_cur, hw_cur;
        for (uint32_t round = 2u; round < dense_log; round++) {
            challenger.observe_f128(blake3_ch::ChF128{g1_cur.lo, g1_cur.hi});
            challenger.observe_f128(blake3_ch::ChF128{gi_cur.lo, gi_cur.hi});
            F128 r_cur{};
            if (int rc = grind_merged_round(r_cur)) return rc;
            out_proof.merged_rounds.push_back({g1_cur, gi_cur});
            rho.push_back(r_cur);

            uint64_t nxt_len = (cur_len + 1ull) >> 1;
            if (nxt_len < 1ull) nxt_len = 1ull;
            bool emit_nxt = (round + 1u < dense_log);

            if (!on_host && cur_len <= 16384ull) {
                hq_cur.resize(cur_len);
                hw_cur.resize(cur_len);
                UNION_CUDA_TRY(cudaMemcpyAsync(hq_cur.data(), d_q_cur.ptr, cur_len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(hw_cur.data(), d_w_cur.ptr, cur_len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                d_q_cur.reset();
                d_w_cur.reset();
                d_q_pong.reset();
                d_w_pong.reset();
                on_host = true;
            }

            if (on_host) {
                std::vector<F128> hq_nxt(nxt_len, F128{0, 0}), hw_nxt(nxt_len, F128{0, 0});
                for (uint64_t j = 0; j < nxt_len; j++) {
                    F128 q0 = (2ull * j < cur_len) ? hq_cur[2ull * j] : F128{0, 0};
                    F128 q1 = (2ull * j + 1ull < cur_len) ? hq_cur[2ull * j + 1ull] : F128{0, 0};
                    F128 w0 = (2ull * j < cur_len) ? hw_cur[2ull * j] : F128{0, 0};
                    F128 w1 = (2ull * j + 1ull < cur_len) ? hw_cur[2ull * j + 1ull] : F128{0, 0};
                    hq_nxt[j] = f128_add_hd(q0, fast_affine::fa_mul_host(r_cur, f128_add_hd(q0, q1)));
                    hw_nxt[j] = f128_add_hd(w0, fast_affine::fa_mul_host(r_cur, f128_add_hd(w0, w1)));
                }
                hq_cur = std::move(hq_nxt);
                hw_cur = std::move(hw_nxt);
                cur_len = nxt_len;

                if ((dense_log - 1u - round) == pcs_cfg.initial_k && seeded_stats.empty()) {
                    seeded_stats.assign(live_lanes, F128{0, 0});
                    size_t copy_n = std::min<size_t>(live_lanes, cur_len);
                    for (size_t i = 0; i < copy_n; i++) seeded_stats[i] = hq_cur[i];
                }
                if (emit_nxt) {
                    F128 s1{0, 0}, si{0, 0};
                    uint64_t np = (cur_len + 1ull) >> 1;
                    for (uint64_t p = 0; p < np; p++) {
                        F128 q0 = hq_cur[2ull * p];
                        F128 q1 = (2ull * p + 1ull < cur_len) ? hq_cur[2ull * p + 1ull] : F128{0, 0};
                        F128 w0 = hw_cur[2ull * p];
                        F128 w1 = (2ull * p + 1ull < cur_len) ? hw_cur[2ull * p + 1ull] : F128{0, 0};
                        s1 = f128_add_hd(s1, fast_affine::fa_mul_host(q1, w1));
                        si = f128_add_hd(si, fast_affine::fa_mul_host(f128_add_hd(q0, q1), f128_add_hd(w0, w1)));
                    }
                    g1_cur = s1;
                    gi_cur = si;
                }
            } else {
                if (d_q_pong.count < nxt_len) {
                    if (int rc = d_q_pong.allocate(alloc, nxt_len)) return rc;
                    if (int rc = d_w_pong.allocate(alloc, nxt_len)) return rc;
                }
                if (emit_nxt) {
                    UNION_CUDA_TRY(cudaMemsetAsync(d_msg2.ptr, 0, 2 * sizeof(F128), stream));
                }
                unsigned gk = (unsigned)std::min<uint64_t>((((nxt_len + 1ull) >> 1) + 255) / 256, 8192);
                if (gk == 0) gk = 1;
                om_fold_and_round_oop_kernel<0><<<gk, 256, 0, stream>>>(
                    d_q_cur.ptr, cur_len, d_w_cur.ptr, cur_len, nxt_len, r_cur, emit_nxt,
                    d_q_pong.ptr, d_w_pong.ptr, d_msg2.ptr);
                if ((dense_log - 1u - round) == pcs_cfg.initial_k && seeded_stats.empty()) {
                    seeded_stats.assign(live_lanes, F128{0, 0});
                    size_t copy_n = std::min<size_t>(live_lanes, nxt_len);
                    UNION_CUDA_TRY(cudaMemcpyAsync(seeded_stats.data(), d_q_pong.ptr, copy_n * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                }
                if (emit_nxt) {
                    UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2, d_msg2.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                }
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                if (emit_nxt) {
                    g1_cur = h_msg2[0];
                    gi_cur = h_msg2[1];
                }
                std::swap(d_q_cur, d_q_pong);
                std::swap(d_w_cur, d_w_pong);
                cur_len = nxt_len;
            }
        }
        if (on_host) {
            q_eval = hq_cur[0];
        } else {
            UNION_CUDA_TRY(cudaMemcpyAsync(&q_eval, d_q_cur.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            d_q_cur.reset();
            d_w_cur.reset();
            d_q_pong.reset();
            d_w_pong.reset();
        }
    } else {
        // Tiny dense_log < 2 corner case
        return (int)FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
    }

    out_proof.q_eval = q_eval;

    // 4. Fork ch_a = challenger.fork("flock-par-assist-v1") for multipoint_twisted.
    // The anchor Frobenius assist uses only `ch_a` and host inputs; when its
    // grinding is host-side (<= 10 bits), run it concurrently on a background
    // thread overlapped with GPU `fast_affine::prove_affine_l0`, joining before
    // merging `ch_a` back into `challenger`.
    Blake3Challenger ch_a = challenger.fork("flock-par-assist-v1");
    std::vector<F128> cached_bound_weights;
    size_t cached_nb = 0;
    std::vector<F128> gpow_anchor;
    std::vector<F128> mp_point_anchor;
    struct AnchorJoinGuard {
        std::thread th;
        ~AnchorJoinGuard() { if (th.joinable()) th.join(); }
        void join_now() { if (th.joinable()) th.join(); }
    } anchor_guard;
    {
        auto& mp = out_proof.frobenius;
        mp.values.resize(n_rs);
        for (size_t i = 0; i < n_rs; i++) mp.values[i].assign(128, F128{0, 0});
        mp.group_values.assign(n_g, F128{0, 0});

        // Compute all 128 * n_rs + n_g dual values via exact O(m * nb) branching-program DP on GPU
        // (replaces the 64B-op brute-force 2^m scan; ~0.5 ms total).
        size_t hi_b = 0, lo_b = 0;
        split_eq_lengths(dense_log, 15, hi_b, lo_b);
        DevBuf<F128> d_eq_lo(alloc), d_eq_hi(alloc);
        if (int rc = d_eq_lo.allocate(alloc, 1ull << lo_b)) return rc;
        if (int rc = d_eq_hi.allocate(alloc, 1ull << hi_b)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_lo.ptr, rho.data(), (int)lo_b, stream)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_hi.ptr, rho.data() + lo_b, (int)hi_b, stream)) return rc;

        uint32_t total_dp_tasks = (uint32_t)(n_rs * 128ull + n_g);
        if (total_dp_tasks > 0 && area > 0) {
            struct DpBound { uint64_t tc, tn; uint32_t run; };
            std::vector<DpBound> bounds;
            bounds.reserve(n_cols);
            for (uint32_t y = 0; y < n_cols; y++) {
                uint64_t tc = params.col_prefix_sums[y], tn = params.col_prefix_sums[y + 1];
                if (!bounds.empty() && bounds.back().tc == tc && bounds.back().tn == tn) bounds.back().run++;
                else bounds.push_back(DpBound{tc, tn, 1u});
            }
            uint32_t nb = (uint32_t)bounds.size();
            cached_nb = nb;
            std::vector<uint64_t> h_tc(nb), h_tn(nb);
            for (uint32_t b = 0; b < nb; b++) { h_tc[b] = bounds[b].tc; h_tn[b] = bounds[b].tn; }

            uint32_t n_wrows = (uint32_t)(n_rs + n_g);
            std::vector<F128> h_z_rows((size_t)n_wrows * nu, F128{0, 0});
            std::vector<F128> h_weights((size_t)n_wrows * nb, F128{0, 0});
            for (size_t i = 0; i < n_rs; i++) {
                std::memcpy(h_z_rows.data() + i * nu, x_outers[i].data() + 1, nu * sizeof(F128));
                auto eq_col = build_eq_table_hd(x_outers[i].data() + 1 + nu, params.k);
                size_t y = 0;
                for (uint32_t b = 0; b < nb; b++) {
                    F128 s{0, 0};
                    for (uint32_t r = 0; r < bounds[b].run; r++) s = f128_add_hd(s, eq_col[y++]);
                    h_weights[i * nb + b] = s;
                }
            }
            for (uint32_t g = 0; g < n_g; g++) {
                size_t row_id = n_rs + g;
                std::memcpy(h_z_rows.data() + row_id * nu, pd_groups[g].z_row.data(), nu * sizeof(F128));
                size_t y = 0;
                for (uint32_t b = 0; b < nb; b++) {
                    F128 s{0, 0};
                    for (uint32_t r = 0; r < bounds[b].run; r++) s = f128_add_hd(s, pd_groups[g].cols[y++]);
                    h_weights[row_id * nb + b] = s;
                }
            }
            cached_bound_weights = h_weights;

            // Build rho_pows[0..127] on host (128 * dense_log F128, < 0.05 ms)
            std::vector<F128> h_rho_pows(128ull * dense_log);
            std::vector<F128> r_cur = rho;
            for (size_t j = 0; j < 128; j++) {
                std::memcpy(h_rho_pows.data() + j * dense_log, r_cur.data(), dense_log * sizeof(F128));
                if (j + 1 < 128) {
                    for (F128& x : r_cur) x = frob_inv_hd(x, sqrt_basis.data());
                }
            }

            std::vector<uint32_t> h_task_w(total_dp_tasks);
            std::vector<F128> h_z_idx((size_t)total_dp_tasks * dense_log);
            for (size_t i = 0; i < n_rs; i++) {
                for (size_t j = 0; j < 128; j++) {
                    size_t t = i * 128 + j;
                    h_task_w[t] = (uint32_t)i;
                    std::memcpy(h_z_idx.data() + t * dense_log, h_rho_pows.data() + j * dense_log, dense_log * sizeof(F128));
                }
            }
            for (uint32_t g = 0; g < n_g; g++) {
                size_t t = n_rs * 128 + g;
                h_task_w[t] = (uint32_t)(n_rs + g);
                std::memcpy(h_z_idx.data() + t * dense_log, rho.data(), dense_log * sizeof(F128));
            }

            DevBuf<uint64_t> d_tc(alloc), d_tn(alloc);
            DevBuf<uint32_t> d_tw(alloc);
            DevBuf<F128> d_zr(alloc), d_wt(alloc), d_zi(alloc), d_dp_out(alloc);
            if (int rc = d_tc.allocate(alloc, nb)) return rc;
            if (int rc = d_tn.allocate(alloc, nb)) return rc;
            if (int rc = d_tw.allocate(alloc, total_dp_tasks)) return rc;
            if (int rc = d_zr.allocate(alloc, h_z_rows.size())) return rc;
            if (int rc = d_wt.allocate(alloc, h_weights.size())) return rc;
            if (int rc = d_zi.allocate(alloc, h_z_idx.size())) return rc;
            if (int rc = d_dp_out.allocate(alloc, total_dp_tasks)) return rc;

            UNION_CUDA_TRY(cudaMemcpyAsync(d_tc.ptr, h_tc.data(), nb * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_tn.ptr, h_tn.data(), nb * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_tw.ptr, h_task_w.data(), total_dp_tasks * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_zr.ptr, h_z_rows.data(), h_z_rows.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_wt.ptr, h_weights.data(), h_weights.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_zi.ptr, h_z_idx.data(), h_z_idx.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));

            uint32_t blocks_per_task = std::max(1u, std::min<uint32_t>((nb + 127u) / 128u, 16u));
            if (blocks_per_task > 1u) {
                UNION_CUDA_TRY(cudaMemsetAsync(d_dp_out.ptr, 0, total_dp_tasks * sizeof(F128), stream));
            }
            dim3 dp_grid(total_dp_tasks, blocks_per_task, 1u);
            om_mp_dual_dp_kernel<0><<<dp_grid, 128, 0, stream>>>(
                total_dp_tasks, dense_log, nu, nb,
                d_tc.ptr, d_tn.ptr, d_zr.ptr, d_tw.ptr, d_wt.ptr, d_zi.ptr, d_dp_out.ptr);

            std::vector<F128> h_dp_out(total_dp_tasks);
            UNION_CUDA_TRY(cudaMemcpyAsync(h_dp_out.data(), d_dp_out.ptr, total_dp_tasks * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));

            for (size_t i = 0; i < n_rs; i++) {
                mp.values[i].assign(h_dp_out.begin() + i * 128, h_dp_out.begin() + (i + 1) * 128);
            }
            for (uint32_t g = 0; g < n_g; g++) {
                mp.group_values[g] = h_dp_out[n_rs * 128 + g];
            }
        } else {
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }

        ch_a.observe_label("flock-multipoint-twisted-v1");
        for (const auto& vs : mp.values) {
            for (const F128& v : vs) ch_a.observe_f128(blake3_ch::ChF128{v.lo, v.hi});
        }
        for (const F128& v : mp.group_values) ch_a.observe_f128(blake3_ch::ChF128{v.lo, v.hi});

        uint32_t g_bits = grinding.mp_gamma_bits_for(n_rs, n_g);
        F128 gamma_mp{};
        if (g_bits != 0) {
            if (int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128(
                    ch_a, g_bits, mp.gamma_grinding_nonce, gamma_mp, pow_state, stream)) {
                return rc;
            }
        } else {
            blake3_ch::ChF128 s = ch_a.sample_f128();
            gamma_mp = F128{s.lo, s.hi};
        }

        std::vector<F128> gpow(128 * n_rs + n_g);
        {
            F128 p = f128_one();
            for (size_t i = 0; i < gpow.size(); i++) {
                gpow[i] = p;
                p = fast_affine::fa_mul_host(p, gamma_mp);
            }
        }

        // Build Partner::twisted images + 4-bit nibble table (8 KiB for SMEM) + byte table (host)
        std::vector<F128> images(128, F128{0, 0});
        std::vector<F128> partner_tab(4096, F128{0, 0});
        std::vector<F128> partner_nib(512, F128{0, 0});
        auto rebuild_partner_tab = [&](bool need_nibble) {
            std::fill(partner_tab.begin(), partner_tab.end(), F128{0, 0});
            for (int k = 0; k < 16; k++) {
                for (int v = 1; v < 256; v++) {
                    int lb = v & -v;
                    partner_tab[k * 256 + v] = f128_add_hd(
                        partner_tab[k * 256 + (v ^ lb)],
                        images[k * 8 + __builtin_ctz((unsigned)lb)]);
                }
            }
            if (need_nibble) {
                partner_nib = build_fold_nibble_table_hd(images);
            }
        };
        if (n_rs > 0) {
            for (size_t b = 0; b < 128; b++) {
                F128 cur = bit_basis_hd(b);
                for (size_t j = 0; j < 128; j++) {
                    images[b] = f128_add_hd(images[b], fast_affine::fa_mul_host(gpow[j], cur));
                    cur = frob_inv_hd(cur, sqrt_basis.data());
                }
            }
            rebuild_partner_tab(true);
        }
        F128 partner_scale_g = f128_one();

        DevBuf<F128> d_partner_nib(alloc), d_rs_scales(alloc), d_g_scales(alloc);
        if (int rc = d_partner_nib.allocate(alloc, 512)) return rc;
        if (n_rs > 0) {
            if (int rc = d_rs_scales.allocate(alloc, n_rs)) return rc;
            std::vector<F128> hs(n_rs);
            for (size_t i = 0; i < n_rs; i++) hs[i] = gpow[128 * i];
            UNION_CUDA_TRY(cudaMemcpyAsync(d_rs_scales.ptr, hs.data(), n_rs * sizeof(F128), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_partner_nib.ptr, partner_nib.data(), 512 * sizeof(F128), cudaMemcpyHostToDevice, stream));
        }
        if (n_g > 0) {
            if (int rc = d_g_scales.allocate(alloc, n_g)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_g_scales.ptr, gpow.data() + 128 * n_rs, n_g * sizeof(F128), cudaMemcpyHostToDevice, stream));
        }

        // Two-product sumcheck over m_mp = dense_log rounds
        DevBuf<F128> d_msg2_mp(alloc);
        if (int rc = d_msg2_mp.allocate(alloc, 2)) return rc;
        F128 h_msg2_mp[2]{};
        UNION_CUDA_TRY(cudaMemsetAsync(d_msg2_mp.ptr, 0, 2 * sizeof(F128), stream));

        // Round 0 msg (streamed from virtual weights, 0 buffer allocation)
        uint64_t half_area = (area + 1ull) >> 1;
        unsigned g0_mp = (unsigned)std::min<uint64_t>((half_area + 255) / 256, 8192);
        if (g0_mp == 0) g0_mp = 1;
        om_mp_round0_msg_kernel<0><<<g0_mp, 256, 0, stream>>>(
            area, d_col_ps.ptr, n_cols, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
            d_partner_nib.ptr, partner_scale_g,
            (uint32_t)n_rs, d_rs_scales.ptr, d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride,
            n_g, d_g_scales.ptr, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
            d_msg2_mp.ptr);

        UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2_mp, d_msg2_mp.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        F128 g1_mp = h_msg2_mp[0], gi_mp = h_msg2_mp[1];

        std::vector<F128> mp_point;
        mp_point.reserve(dense_log);
        uint64_t cur_mp_len = half_area;
        DevBuf<F128> d_a_mp(alloc), d_b_mp(alloc);
        DevBuf<F128> d_a_pong(alloc), d_b_pong(alloc);
        bool mp_on_host = false;
        std::vector<F128> ha_mp, hb_mp;

        for (uint32_t i = 0; i < dense_log; i++) {
            ch_a.observe_f128(blake3_ch::ChF128{g1_mp.lo, g1_mp.hi});
            ch_a.observe_f128(blake3_ch::ChF128{gi_mp.lo, gi_mp.hi});
            F128 r{};
            if (grinding.mp_round_bits != 0) {
                uint64_t nonce = 0;
                if (int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128(
                        ch_a, grinding.mp_round_bits, nonce, r, pow_state, stream)) {
                    return rc;
                }
                mp.round_grinding_nonces.push_back(nonce);
            } else {
                blake3_ch::ChF128 s = ch_a.sample_f128();
                r = F128{s.lo, s.hi};
            }
            mp.rounds.push_back({g1_mp, gi_mp});
            mp_point.push_back(r);
            if (i + 1u == dense_log) break;

            // Advance partner at (rho[i], r)
            if (n_rs > 0) {
                F128 c = f128_add_hd(f128_one(), rho[i]);
                std::vector<F128> nxt(128);
                for (size_t b = 0; b < 128; b++) {
                    F128 applied = fold_one_slot_hd(fast_affine::fa_mul_host(c, bit_basis_hd(b)), partner_tab.data());
                    nxt[b] = f128_add_hd(applied, fast_affine::fa_mul_host(r, images[b]));
                }
                images = std::move(nxt);
                rebuild_partner_tab(!mp_on_host);
                if (!mp_on_host) {
                    UNION_CUDA_TRY(cudaMemcpyAsync(d_partner_nib.ptr, partner_nib.data(), 512 * sizeof(F128), cudaMemcpyHostToDevice, stream));
                }
            }
            if (n_g > 0) {
                partner_scale_g = fast_affine::fa_mul_host(partner_scale_g, f128_add_hd(f128_add_hd(f128_one(), rho[i]), r));
            }

            uint32_t rem = dense_log - (i + 1u);
            split_eq_lengths(rem, 15, hi_b, lo_b);

            if (i == 0u) {
                if (int rc = fast_affine::fa_build_eq_device(d_eq_lo.ptr, rho.data() + i + 1u, (int)lo_b, stream)) return rc;
                if (int rc = fast_affine::fa_build_eq_device(d_eq_hi.ptr, rho.data() + i + 1u + lo_b, (int)hi_b, stream)) return rc;
                if (n_rs > 0) { if (int rc = d_a_mp.allocate(alloc, cur_mp_len)) return rc; }
                if (n_g > 0)  { if (int rc = d_b_mp.allocate(alloc, cur_mp_len)) return rc; }

                UNION_CUDA_TRY(cudaMemsetAsync(d_msg2_mp.ptr, 0, 2 * sizeof(F128), stream));
                unsigned gm1 = (unsigned)std::min<uint64_t>((((cur_mp_len + 1ull) >> 1) + 255) / 256, 8192);
                if (gm1 == 0) gm1 = 1;
                // Fused Round 0 fold -> (d_a_mp, d_b_mp) + Round 1 message in ONE pass!
                om_mp_fold0_and_round1_msg_kernel<0><<<gm1, 256, 0, stream>>>(
                    area, d_col_ps.ptr, n_cols, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
                    d_partner_nib.ptr, partner_scale_g,
                    (uint32_t)n_rs, d_rs_scales.ptr, d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride,
                    n_g, d_g_scales.ptr, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
                    r, d_a_mp.ptr, d_b_mp.ptr, cur_mp_len, d_msg2_mp.ptr);
                UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2_mp, d_msg2_mp.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                g1_mp = h_msg2_mp[0];
                gi_mp = h_msg2_mp[1];

                // Safe to free virtual-weight buffers after fused kernel completes
                d_rs_row.reset(); d_rs_col.reset(); d_rs_tab.reset(); d_rs_nib.reset(); d_rs_scales.reset();
                d_g_row.reset(); d_g_col.reset(); d_g_scales.reset(); d_col_ps.reset();
            } else {
                uint64_t nxt_len = (cur_mp_len + 1ull) >> 1;
                if (nxt_len < 1ull) nxt_len = 1ull;

                if (!mp_on_host && cur_mp_len <= 8192ull && rem <= 14u) {
                    if (n_rs > 0) {
                        ha_mp.resize(cur_mp_len);
                        UNION_CUDA_TRY(cudaMemcpyAsync(ha_mp.data(), d_a_mp.ptr, cur_mp_len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    }
                    if (n_g > 0) {
                        hb_mp.resize(cur_mp_len);
                        UNION_CUDA_TRY(cudaMemcpyAsync(hb_mp.data(), d_b_mp.ptr, cur_mp_len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    }
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                    d_a_mp.reset(); d_b_mp.reset();
                    d_a_pong.reset(); d_b_pong.reset();
                    mp_on_host = true;
                }

                if (mp_on_host) {
                    auto heq = build_eq_table_hd(rho.data() + i + 1u, rem);
#if defined(OM_HAS_X86_PCLMUL)
                    if (om_cpu_has_pclmul()) {
                        om_mp_host_fold_and_msg_pclmul(
                            ha_mp.data(), hb_mp.data(), n_rs, n_g, cur_mp_len, nxt_len,
                            r, heq.data(), partner_tab.data(), partner_scale_g, g1_mp, gi_mp);
                        cur_mp_len = nxt_len;
                    } else
#endif
                    {
                        if (n_rs > 0) {
                            for (uint64_t u = 0; u < nxt_len; u++) {
                                F128 x0 = ha_mp[2ull * u];
                                F128 x1 = (2ull * u + 1ull < cur_mp_len) ? ha_mp[2ull * u + 1ull] : F128{0, 0};
                                ha_mp[u] = f128_add_hd(x0, fast_affine::fa_mul_host(r, f128_add_hd(x0, x1)));
                            }
                        }
                        if (n_g > 0) {
                            for (uint64_t u = 0; u < nxt_len; u++) {
                                F128 x0 = hb_mp[2ull * u];
                                F128 x1 = (2ull * u + 1ull < cur_mp_len) ? hb_mp[2ull * u + 1ull] : F128{0, 0};
                                hb_mp[u] = f128_add_hd(x0, fast_affine::fa_mul_host(r, f128_add_hd(x0, x1)));
                            }
                        }
                        cur_mp_len = nxt_len;
                        uint64_t np = (cur_mp_len + 1ull) >> 1;
                        F128 s1{0, 0}, si{0, 0};
                        for (uint64_t p = 0; p < np; p++) {
                            uint64_t u0 = 2ull * p, u1 = u0 + 1ull;
                            F128 eq0 = heq[u0], eq1 = heq[u1];
                            if (n_rs > 0) {
                                F128 a0 = ha_mp[u0], a1_v = (u1 < cur_mp_len) ? ha_mp[u1] : F128{0, 0};
                                F128 g0 = fold_one_slot_hd(eq0, partner_tab.data());
                                F128 g1 = fold_one_slot_hd(eq1, partner_tab.data());
                                s1 = f128_add_hd(s1, fast_affine::fa_mul_host(a1_v, g1));
                                si = f128_add_hd(si, fast_affine::fa_mul_host(f128_add_hd(a0, a1_v), f128_add_hd(g0, g1)));
                            }
                            if (n_g > 0) {
                                F128 b0 = hb_mp[u0], b1_v = (u1 < cur_mp_len) ? hb_mp[u1] : F128{0, 0};
                                F128 e0 = fast_affine::fa_mul_host(partner_scale_g, eq0);
                                F128 e1 = fast_affine::fa_mul_host(partner_scale_g, eq1);
                                s1 = f128_add_hd(s1, fast_affine::fa_mul_host(b1_v, e1));
                                si = f128_add_hd(si, fast_affine::fa_mul_host(f128_add_hd(b0, b1_v), f128_add_hd(e0, e1)));
                            }
                        }
                        g1_mp = s1;
                        gi_mp = si;
                    }
                } else {
                    if (int rc = fast_affine::fa_build_eq_device(d_eq_lo.ptr, rho.data() + i + 1u, (int)lo_b, stream)) return rc;
                    if (int rc = fast_affine::fa_build_eq_device(d_eq_hi.ptr, rho.data() + i + 1u + lo_b, (int)hi_b, stream)) return rc;
                    if (n_rs > 0 && d_a_pong.count < nxt_len) {
                        if (int rc = d_a_pong.allocate(alloc, nxt_len)) return rc;
                    }
                    if (n_g > 0 && d_b_pong.count < nxt_len) {
                        if (int rc = d_b_pong.allocate(alloc, nxt_len)) return rc;
                    }
                    UNION_CUDA_TRY(cudaMemsetAsync(d_msg2_mp.ptr, 0, 2 * sizeof(F128), stream));
                    unsigned gm = (unsigned)std::min<uint64_t>((((nxt_len + 1ull) >> 1) + 255) / 256, 8192);
                    if (gm == 0) gm = 1;
                    om_mp_fold_and_msg_kernel<0><<<gm, 256, 0, stream>>>(
                        d_a_mp.ptr, d_b_mp.ptr, cur_mp_len, true, r, d_a_pong.ptr, d_b_pong.ptr,
                        true, (uint32_t)n_rs, n_g, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
                        d_partner_nib.ptr, partner_scale_g, d_msg2_mp.ptr);
                    UNION_CUDA_TRY(cudaMemcpyAsync(h_msg2_mp, d_msg2_mp.ptr, 2 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                    g1_mp = h_msg2_mp[0];
                    gi_mp = h_msg2_mp[1];
                    std::swap(d_a_mp, d_a_pong);
                    std::swap(d_b_mp, d_b_pong);
                    cur_mp_len = nxt_len;
                }
            }
        }

        d_a_mp.reset(); d_b_mp.reset();
        d_a_pong.reset(); d_b_pong.reset();
        d_eq_lo.reset(); d_eq_hi.reset();
        d_partner_nib.reset(); d_msg2_mp.reset();

        // Anchor Frobenius Assist at mp_point.
        gpow_anchor = std::move(gpow);
        mp_point_anchor = std::move(mp_point);
        auto run_anchor = [n_rs, n_g, nu, cached_nb, &rho, &gpow_anchor, &mp_point_anchor,
                           &sqrt_basis, &x_outers, &out_proof, &params, &pd_groups,
                           &grinding, &ch_a, &cached_bound_weights](
                              fast_affine::FastAffinePowState* ps_arg, cudaStream_t st_arg) {
            std::vector<std::pair<const F128*, const F128*>> anchor_pts(n_rs);
            std::vector<std::vector<F128>> anchor_coeffs(n_rs, std::vector<F128>(128, F128{0, 0}));

            // twisted_eq_at(gpow, rho_inverse_powers(rho), mp_point)
            F128 g_at{0, 0};
            if (n_rs > 0) {
                std::vector<F128> rho_cur = rho;
                for (size_t j = 0; j < 128; j++) {
                    g_at = f128_add_hd(g_at, fast_affine::fa_mul_host(gpow_anchor[j], eq_at_hd(rho_cur, mp_point_anchor)));
                    for (F128& x : rho_cur) {
                        x = frob_inv_hd(x, sqrt_basis.data());
                    }
                }
            }
            F128 e_at = (n_g > 0) ? eq_at_hd(rho, mp_point_anchor) : F128{0, 0};
            for (size_t i = 0; i < n_rs; i++) {
                anchor_pts[i] = {x_outers[i].data() + 1, x_outers[i].data() + 1 + nu};
                anchor_coeffs[i][0] = fast_affine::fa_mul_host(gpow_anchor[128 * i], g_at);
            }
            std::vector<F128> anchor_g_coeffs(n_g);
            for (uint32_t k = 0; k < n_g; k++) {
                anchor_g_coeffs[k] = fast_affine::fa_mul_host(gpow_anchor[128 * n_rs + k], e_at);
            }

            out_proof.frobenius.anchor = prove_frobenius_assist_host(
                params, anchor_pts, anchor_coeffs, pd_groups, anchor_g_coeffs,
                mp_point_anchor, grinding.mp_anchor_round_bits, ch_a, ps_arg, st_arg,
                cached_bound_weights.empty() ? nullptr : cached_bound_weights.data(),
                cached_nb);
        };

        if (grinding.mp_anchor_round_bits <= 10u) {
            // Pure host CPU execution (zero CUDA calls): overlap with GPU prove_affine_l0.
            anchor_guard.th = std::thread([run_anchor]() {
                run_anchor(nullptr, nullptr);
            });
        } else {
            run_anchor(pow_state, stream);
        }
    }

    // 5. fast_affine::prove_affine_l0 on parent challenger (gamma = 1, target = q_eval)
    uint64_t lane_words_c0 = 1ull << pcs_cfg.initial_log_msg_cols;
    uint32_t active_live_lanes = (q_len > 0)
        ? (uint32_t)std::min<uint64_t>((q_len + lane_words_c0 - 1ull) >> pcs_cfg.initial_log_msg_cols, (uint64_t)live_lanes)
        : 0u;
    const bool use_retained_l0_cw = (d_l0_codeword != nullptr) &&
                                    (!l0_codeword_lane_major || l0_codeword_live_lanes > 0u);
    uint32_t l0_live_hint = (use_retained_l0_cw && l0_codeword_lane_major)
                                ? l0_codeword_live_lanes
                                : active_live_lanes;
    if (int rc = fast_affine::prove_affine_l0(
            pcs_cfg, challenger, d_q, d_l0_tree, rho.data(),
            f128_one(), q_eval, seeded_stats.empty() ? nullptr : seeded_stats.data(),
            out_proof.inner, alloc, pow_state, stream,
            use_retained_l0_cw ? d_l0_codeword : nullptr,
            l0_live_hint,
            use_retained_l0_cw && l0_codeword_lane_major)) {
        return rc;
    }

    // 6. Wait for overlapped host anchor assist, then merge child challenger into parent.
    anchor_guard.join_now();
    challenger.merge_child(ch_a);

    return 0;
}

} // namespace flock_union
