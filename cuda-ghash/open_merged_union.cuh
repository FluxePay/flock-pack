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
#include <vector>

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
            x = f128_mul_hd(x, x);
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
        for (int s = 0; s < 127; s++) x = f128_mul_hd(x, x);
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
                    groups[g_idx].cols[c], f128_mul_hd(gamma, eq_col[c]));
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

// Merged Sumcheck Round 0: compute `(u0 = sum_j q[2j] * W(2j), u2 = sum_j (q0+q1)*(W0+W1))`
template <int Tag = 0>
__global__ void om_merged_round0_kernel(
    const F128* __restrict__ d_q,
    uint64_t q_len,
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    const F128* __restrict__ d_rs_tab,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_u0,
    F128* __restrict__ d_u2)
{
    __shared__ F128 s0[256], s2[256];
    uint64_t n_pairs = (area + 1ull) >> 1;
    F256 a0{}, a2{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t j = tid; j < n_pairs; j += stride) {
        uint64_t e0 = 2ull * j, e1 = e0 + 1ull;
        F128 q0 = (e0 < q_len) ? om_ldg_f128(d_q + e0) : F128{0, 0};
        F128 q1 = (e1 < q_len) ? om_ldg_f128(d_q + e1) : F128{0, 0};
        F128 w0{0, 0}, w1{0, 0};
        if (e0 < area) {
            uint32_t col = 0; uint64_t row = 0, col_end = 0;
            om_find_col_row_with_end(e0, d_col_ps, n_cols, col, row, col_end);
            w0 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
            if (e1 < area) {
                om_advance_col_row(e1, d_col_ps, n_cols, col, row, col_end);
                w1 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
            }
        }
        f256_xor(a0, mul_unreduced_karatsuba(q0, w0));
        f256_xor(a2, mul_unreduced_karatsuba(f128_add(q0, q1), f128_add(w0, w1)));
    }
    int tx = threadIdx.x;
    s0[tx] = f256_reduce(a0);
    s2[tx] = f256_reduce(a2);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) { s0[tx] = f128_add(s0[tx], s0[tx + s]); s2[tx] = f128_add(s2[tx], s2[tx + s]); }
        __syncthreads();
    }
    if (tx == 0) {
        atomicXor((unsigned long long*)&d_u0->lo, s0[0].lo);
        atomicXor((unsigned long long*)&d_u0->hi, s0[0].hi);
        atomicXor((unsigned long long*)&d_u2->lo, s2[0].lo);
        atomicXor((unsigned long long*)&d_u2->hi, s2[0].hi);
    }
}

// Merged Sumcheck Round 1: fold q -> q1 (`len = n_pairs_0`), stream w1 at `r0` on the fly,
// emit `(g1_1, ginf_1)` for pairs of q1/w1!
template <int Tag = 0>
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
    const F128* __restrict__ d_rs_tab,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_q1,
    uint64_t q1_live_len,
    F128* __restrict__ d_g1,
    F128* __restrict__ d_ginf)
{
    __shared__ F128 s1[256], si[256];
    uint64_t n_quads = (q1_live_len + 1ull) >> 1;
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t k = tid; k < n_quads; k += stride) {
        uint64_t j0 = 2ull * k, j1 = j0 + 1ull;
        auto eval_q_pair = [&](uint64_t j) -> F128 {
            if (j >= q1_live_len) return F128{0, 0};
            F128 q0 = (2ull * j < q_len) ? om_ldg_f128(d_q + 2ull * j) : F128{0, 0};
            F128 q1 = (2ull * j + 1ull < q_len) ? om_ldg_f128(d_q + 2ull * j + 1ull) : F128{0, 0};
            return f128_add(q0, ghash_mul_karatsuba(r0, f128_add(q0, q1)));
        };
        F128 qq0 = eval_q_pair(j0), qq1 = eval_q_pair(j1);
        if (j0 < q1_live_len) d_q1[j0] = qq0;
        if (j1 < q1_live_len) d_q1[j1] = qq1;

        uint64_t base_e = 4ull * k;
        F128 ww0{0, 0}, ww1{0, 0};
        if (base_e < area) {
            uint32_t col = 0; uint64_t row = 0, col_end = 0;
            om_find_col_row_with_end(base_e, d_col_ps, n_cols, col, row, col_end);
            F128 w0 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
            F128 w1{0, 0}, w2{0, 0}, w3{0, 0};
            if (base_e + 1ull < area) {
                om_advance_col_row(base_e + 1ull, d_col_ps, n_cols, col, row, col_end);
                w1 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
            }
            ww0 = f128_add(w0, ghash_mul_karatsuba(r0, f128_add(w0, w1)));
            if (base_e + 2ull < area) {
                om_advance_col_row(base_e + 2ull, d_col_ps, n_cols, col, row, col_end);
                w2 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                if (base_e + 3ull < area) {
                    om_advance_col_row(base_e + 3ull, d_col_ps, n_cols, col, row, col_end);
                    w3 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                }
                ww1 = f128_add(w2, ghash_mul_karatsuba(r0, f128_add(w2, w3)));
            }
        }
        f256_xor(a1, mul_unreduced_karatsuba(qq1, ww1));
        f256_xor(ai, mul_unreduced_karatsuba(f128_add(qq0, qq1), f128_add(ww0, ww1)));
    }
    int tx = threadIdx.x;
    s1[tx] = f256_reduce(a1);
    si[tx] = f256_reduce(ai);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) { s1[tx] = f128_add(s1[tx], s1[tx + s]); si[tx] = f128_add(si[tx], si[tx + s]); }
        __syncthreads();
    }
    if (tx == 0) {
        atomicXor((unsigned long long*)&d_g1->lo, s1[0].lo);
        atomicXor((unsigned long long*)&d_g1->hi, s1[0].hi);
        atomicXor((unsigned long long*)&d_ginf->lo, si[0].lo);
        atomicXor((unsigned long long*)&d_ginf->hi, si[0].hi);
    }
}

// Merged Sumcheck Round 2: fold q1 -> q2 AND materialize w2 at quarter size + compute Round 2 msg!
template <int Tag = 0>
__global__ void om_merged_fold1_and_round2_kernel(
    const F128* __restrict__ d_q1,
    uint64_t q1_len,
    uint64_t area,
    F128 r0,
    F128 r1,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    const F128* __restrict__ d_rs_tab,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_q2,
    F128* __restrict__ d_w2,
    uint64_t q2_live_len,
    bool emit_msg,
    F128* __restrict__ d_g1,
    F128* __restrict__ d_ginf)
{
    __shared__ F128 s1[256], si[256];
    uint64_t n_pairs = (q2_live_len + 1ull) >> 1;
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint64_t k0 = 2ull * p, k1 = k0 + 1ull;
        auto fold_q1 = [&](uint64_t k) -> F128 {
            if (k >= q2_live_len) return F128{0, 0};
            F128 a = (2ull * k < q1_len) ? d_q1[2ull * k] : F128{0, 0};
            F128 b = (2ull * k + 1ull < q1_len) ? d_q1[2ull * k + 1ull] : F128{0, 0};
            return f128_add(a, ghash_mul_karatsuba(r1, f128_add(a, b)));
        };
        auto fold_w2 = [&](uint64_t k) -> F128 {
            uint64_t base_e = 4ull * k;
            if (base_e >= area) return F128{0, 0};
            uint32_t col = 0; uint64_t row = 0, col_end = 0;
            om_find_col_row_with_end(base_e, d_col_ps, n_cols, col, row, col_end);
            F128 w00 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
            F128 w01{0, 0}, w10{0, 0}, w11{0, 0};
            if (base_e + 1ull < area) {
                om_advance_col_row(base_e + 1ull, d_col_ps, n_cols, col, row, col_end);
                w01 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
            }
            if (base_e + 2ull < area) {
                om_advance_col_row(base_e + 2ull, d_col_ps, n_cols, col, row, col_end);
                w10 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                if (base_e + 3ull < area) {
                    om_advance_col_row(base_e + 3ull, d_col_ps, n_cols, col, row, col_end);
                    w11 = om_eval_virtual_w_at_col_row(col, row, n_rs, d_rs_eq_row, rs_row_stride, d_rs_eq_col, rs_col_stride, d_rs_tab, n_g, d_g_eq_row, g_row_stride, d_g_cols, g_col_stride);
                }
            }
            F128 u0 = f128_add(w00, ghash_mul_karatsuba(r0, f128_add(w00, w01)));
            F128 u1 = f128_add(w10, ghash_mul_karatsuba(r0, f128_add(w10, w11)));
            return f128_add(u0, ghash_mul_karatsuba(r1, f128_add(u0, u1)));
        };
        F128 qq0 = fold_q1(k0), qq1 = fold_q1(k1);
        F128 ww0 = fold_w2(k0), ww1 = fold_w2(k1);
        if (k0 < q2_live_len) { d_q2[k0] = qq0; d_w2[k0] = ww0; }
        if (k1 < q2_live_len) { d_q2[k1] = qq1; d_w2[k1] = ww1; }
        if (emit_msg) {
            f256_xor(a1, mul_unreduced_karatsuba(qq1, ww1));
            f256_xor(ai, mul_unreduced_karatsuba(f128_add(qq0, qq1), f128_add(ww0, ww1)));
        }
    }
    if (emit_msg) {
        int tx = threadIdx.x;
        s1[tx] = f256_reduce(a1);
        si[tx] = f256_reduce(ai);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tx < s) { s1[tx] = f128_add(s1[tx], s1[tx + s]); si[tx] = f128_add(si[tx], si[tx + s]); }
            __syncthreads();
        }
        if (tx == 0) {
            atomicXor((unsigned long long*)&d_g1->lo, s1[0].lo);
            atomicXor((unsigned long long*)&d_g1->hi, s1[0].hi);
            atomicXor((unsigned long long*)&d_ginf->lo, si[0].lo);
            atomicXor((unsigned long long*)&d_ginf->hi, si[0].hi);
        }
    }
}

// Generic fused fold+next-msg over dense/trimmed `(d_q_in, d_w_in)` -> `(d_q_out, d_w_out)`
template <int Tag = 0>
__global__ void om_fold_and_round_oop_kernel(
    const F128* __restrict__ d_q_in,
    const F128* __restrict__ d_w_in,
    uint64_t in_len,
    uint64_t out_len,
    F128 r,
    bool emit_msg,
    F128* __restrict__ d_q_out,
    F128* __restrict__ d_w_out,
    F128* __restrict__ d_g1,
    F128* __restrict__ d_ginf)
{
    __shared__ F128 s1[256], si[256];
    uint64_t n_pairs = (out_len + 1ull) >> 1;
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint64_t j0 = 2ull * p, j1 = j0 + 1ull;
        auto fold_pair = [&](const F128* src, uint64_t j) -> F128 {
            if (j >= out_len) return F128{0, 0};
            F128 v0 = (2ull * j < in_len) ? src[2ull * j] : F128{0, 0};
            F128 v1 = (2ull * j + 1ull < in_len) ? src[2ull * j + 1ull] : F128{0, 0};
            return f128_add(v0, ghash_mul_karatsuba(r, f128_add(v0, v1)));
        };
        F128 q0 = fold_pair(d_q_in, j0), q1 = fold_pair(d_q_in, j1);
        F128 w0 = fold_pair(d_w_in, j0), w1 = fold_pair(d_w_in, j1);
        if (j0 < out_len) { d_q_out[j0] = q0; d_w_out[j0] = w0; }
        if (j1 < out_len) { d_q_out[j1] = q1; d_w_out[j1] = w1; }
        if (emit_msg) {
            f256_xor(a1, mul_unreduced_karatsuba(q1, w1));
            f256_xor(ai, mul_unreduced_karatsuba(f128_add(q0, q1), f128_add(w0, w1)));
        }
    }
    if (emit_msg) {
        int tx = threadIdx.x;
        s1[tx] = f256_reduce(a1);
        si[tx] = f256_reduce(ai);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tx < s) { s1[tx] = f128_add(s1[tx], s1[tx + s]); si[tx] = f128_add(si[tx], si[tx + s]); }
            __syncthreads();
        }
        if (tx == 0) {
            atomicXor((unsigned long long*)&d_g1->lo, s1[0].lo);
            atomicXor((unsigned long long*)&d_g1->hi, s1[0].hi);
            atomicXor((unsigned long long*)&d_ginf->lo, si[0].lo);
            atomicXor((unsigned long long*)&d_ginf->hi, si[0].hi);
        }
    }
}

// Precompute transposed Frobenius-inverse table `d_eq_frob_T[idx * 128 + j] = frob^{-j}(d_eq[idx])`
template <int Tag = 0>
__global__ void om_build_frob_table_kernel(
    const F128* __restrict__ d_eq,
    uint64_t len,
    const F128* __restrict__ d_sqrt_basis,
    F128* __restrict__ d_eq_frob_T)
{
    __shared__ F128 s_sqrt[128];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) s_sqrt[i] = d_sqrt_basis[i];
    __syncthreads();
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    F128 v = d_eq[idx];
    F128* dst = d_eq_frob_T + idx * 128ull;
    for (int j = 0; j < 128; j++) {
        dst[j] = v;
        if (j + 1 < 128) v = om_frob_inv(v, s_sqrt);
    }
}

// Warp-coalesced single-pass group values (`n_g` groups)
template <int Tag = 0>
__global__ void om_mp_dual_group_values_kernel(
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    uint32_t n_g,
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128* __restrict__ d_g_vals)
{
    __shared__ F128 s_acc[256];
    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint32_t lane = threadIdx.x & 31u;
    uint64_t warp_id = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint64_t total_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    uint64_t n_wchunks = (area + 31ull) >> 5;

    for (uint32_t g_base = 0; g_base < n_g; g_base += 4u) {
        uint32_t rem_g = n_g - g_base;
        uint32_t g_cnt = (rem_g < 4u) ? rem_g : 4u;
        F256 acc[4]{};
        for (uint64_t wc = warp_id; wc < n_wchunks; wc += total_warps) {
            uint64_t e0 = wc * 32ull;
            uint64_t e_end = (area < e0 + 32ull) ? area : (e0 + 32ull);
            uint32_t col0 = 0; uint64_t row0 = 0, col_end0 = 0;
            if (lane == 0u) om_find_col_row_with_end(e0, d_col_ps, n_cols, col0, row0, col_end0);
            col0 = __shfl_sync(0xffffffffu, col0, 0);
            row0 = __shfl_sync(0xffffffffu, row0, 0);
            col_end0 = __shfl_sync(0xffffffffu, col_end0, 0);

            uint64_t e = e0 + lane;
            if (e < e_end) {
                uint32_t col = col0;
                uint64_t row = row0 + lane;
                if (e_end > col_end0) {
                    uint64_t dummy_end = 0;
                    om_find_col_row_with_end(e, d_col_ps, n_cols, col, row, dummy_end);
                }
                F128 eq = ghash_mul_karatsuba(om_ldg_f128(d_eq_lo + (e & lo_mask)),
                                              om_ldg_f128(d_eq_hi + (e >> n_lo_bits)));
                for (uint32_t gg = 0; gg < g_cnt; gg++) {
                    F128 w = ghash_mul_karatsuba(
                        om_ldg_f128(d_g_eq_row + (g_base + gg) * g_row_stride + row),
                        om_ldg_f128(d_g_cols + (g_base + gg) * g_col_stride + col));
                    f256_xor(acc[gg], mul_unreduced_karatsuba(w, eq));
                }
            }
        }
        int tx = threadIdx.x;
        for (uint32_t gg = 0; gg < g_cnt; gg++) {
            s_acc[tx] = f256_reduce(acc[gg]);
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tx < s) s_acc[tx] = f128_add(s_acc[tx], s_acc[tx + s]);
                __syncthreads();
            }
            if (tx == 0) {
                atomicXor((unsigned long long*)&d_g_vals[g_base + gg].lo, s_acc[0].lo);
                atomicXor((unsigned long long*)&d_g_vals[g_base + gg].hi, s_acc[0].hi);
            }
            __syncthreads();
        }
    }
}

// Single-pass 128-twist RS dual values (`blockDim.x = 128`, thread `j` = twist index, coalesced `d_eq_*_frob_T`)
template <int Tag = 0>
__global__ void om_mp_dual_rs_values_kernel(
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    const F128* __restrict__ d_eq_lo_frob_T,
    const F128* __restrict__ d_eq_hi_frob_T,
    uint32_t n_lo_bits,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    F128* __restrict__ d_rs_vals) // n_rs * 128
{
    __shared__ uint32_t s_lo[128];
    __shared__ uint32_t s_hi[128];
    __shared__ F128 s_w[2][128];
    __shared__ uint32_t s_col0;
    __shared__ uint64_t s_row0, s_col_end0;

    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint64_t n_chunks = (area + 127ull) >> 7;
    uint32_t tx = threadIdx.x; // also twist index `j` in 0..127

    for (uint32_t rs_base = 0; rs_base < n_rs; rs_base += 2u) {
        uint32_t rem_rs = n_rs - rs_base;
        uint32_t rs_cnt = (rem_rs < 2u) ? rem_rs : 2u;
        F256 acc0{}, acc1{};

        for (uint64_t cid = blockIdx.x; cid < n_chunks; cid += gridDim.x) {
            uint64_t e0 = cid * 128ull;
            uint64_t e_end = (area < e0 + 128ull) ? area : (e0 + 128ull);
            uint32_t cnt = (uint32_t)(e_end - e0);

            if (tx == 0u) om_find_col_row_with_end(e0, d_col_ps, n_cols, s_col0, s_row0, s_col_end0);
            __syncthreads();

            if (tx < cnt) {
                uint64_t e = e0 + tx;
                s_lo[tx] = (uint32_t)(e & lo_mask);
                s_hi[tx] = (uint32_t)(e >> n_lo_bits);
                uint32_t col = s_col0;
                uint64_t row = s_row0 + tx;
                if (e_end > s_col_end0) {
                    uint64_t dummy_end = 0;
                    om_find_col_row_with_end(e, d_col_ps, n_cols, col, row, dummy_end);
                }
                for (uint32_t i = 0; i < rs_cnt; i++) {
                    s_w[i][tx] = ghash_mul_karatsuba(
                        om_ldg_f128(d_rs_eq_row + (rs_base + i) * rs_row_stride + row),
                        om_ldg_f128(d_rs_eq_col + (rs_base + i) * rs_col_stride + col));
                }
            }
            __syncthreads();

            for (uint32_t r = 0; r < cnt; r++) {
                F128 eq_lo_v = om_ldg_f128(d_eq_lo_frob_T + (uint64_t)s_lo[r] * 128ull + tx);
                F128 eq_hi_v = om_ldg_f128(d_eq_hi_frob_T + (uint64_t)s_hi[r] * 128ull + tx);
                F128 eq_j = ghash_mul_karatsuba(eq_lo_v, eq_hi_v);
                f256_xor(acc0, mul_unreduced_karatsuba(s_w[0][r], eq_j));
                if (rs_cnt > 1u) {
                    f256_xor(acc1, mul_unreduced_karatsuba(s_w[1][r], eq_j));
                }
            }
            __syncthreads();
        }

        F128 v0 = f256_reduce(acc0);
        atomicXor((unsigned long long*)&d_rs_vals[rs_base * 128u + tx].lo, v0.lo);
        atomicXor((unsigned long long*)&d_rs_vals[rs_base * 128u + tx].hi, v0.hi);
        if (rs_cnt > 1u) {
            F128 v1 = f256_reduce(acc1);
            atomicXor((unsigned long long*)&d_rs_vals[(rs_base + 1u) * 128u + tx].lo, v1.lo);
            atomicXor((unsigned long long*)&d_rs_vals[(rs_base + 1u) * 128u + tx].hi, v1.hi);
        }
    }
}

// Multipoint Round 0 message + Round 0 fold directly from virtual weights!
template <int Tag = 0>
__global__ void om_mp_round0_and_fold_kernel(
    bool emit_msg_only,
    uint64_t area,
    const uint64_t* __restrict__ d_col_ps,
    uint32_t n_cols,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    const F128* __restrict__ d_partner_tab, // 16 * 256
    F128 partner_scale_g,
    uint32_t n_rs,
    const F128* __restrict__ d_rs_scales, // gpow[128*i]
    const F128* __restrict__ d_rs_eq_row, uint64_t rs_row_stride,
    const F128* __restrict__ d_rs_eq_col, uint64_t rs_col_stride,
    uint32_t n_g,
    const F128* __restrict__ d_g_scales,  // gpow[128*n_rs + k]
    const F128* __restrict__ d_g_eq_row, uint64_t g_row_stride,
    const F128* __restrict__ d_g_cols,   uint64_t g_col_stride,
    F128 r0,
    F128* __restrict__ d_a_out,
    F128* __restrict__ d_b_out,
    F128* __restrict__ d_g1,
    F128* __restrict__ d_ginf)
{
    __shared__ F128 s1[256], si[256];
    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    uint64_t half_area = (area + 1ull) >> 1;
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    auto eval_ab = [&](uint64_t e, uint32_t col, uint64_t row, F128& out_a, F128& out_b, F128& out_eq) {
        // Partner eq(rho, e) is defined over all of [0, 2^dense_log), even when e >= area (odd area).
        out_eq = ghash_mul_karatsuba(
            om_ldg_f128(d_eq_lo + (e & lo_mask)),
            om_ldg_f128(d_eq_hi + (e >> n_lo_bits)));
        if (e >= area) {
            out_a = F128{0, 0}; out_b = F128{0, 0};
            return;
        }
        F128 va{0, 0};
        for (uint32_t i = 0; i < n_rs; i++) {
            F128 v = ghash_mul_karatsuba(
                d_rs_scales[i],
                ghash_mul_karatsuba(om_ldg_f128(d_rs_eq_row + i * rs_row_stride + row),
                                    om_ldg_f128(d_rs_eq_col + i * rs_col_stride + col)));
            va = f128_add(va, v);
        }
        F128 vb{0, 0};
        for (uint32_t k = 0; k < n_g; k++) {
            F128 v = ghash_mul_karatsuba(
                d_g_scales[k],
                ghash_mul_karatsuba(om_ldg_f128(d_g_eq_row + k * g_row_stride + row),
                                    om_ldg_f128(d_g_cols + k * g_col_stride + col)));
            vb = f128_add(vb, v);
        }
        out_a = va;
        out_b = vb;
    };

    for (uint64_t j = tid; j < half_area; j += stride) {
        uint64_t e0 = 2ull * j, e1 = e0 + 1ull;
        uint32_t col = 0; uint64_t row = 0, col_end = 0;
        F128 a0, b0, eq0, a1_v, b1_v, eq1;
        if (e0 < area) {
            om_find_col_row_with_end(e0, d_col_ps, n_cols, col, row, col_end);
        }
        eval_ab(e0, col, row, a0, b0, eq0);
        if (e1 < area) {
            om_advance_col_row(e1, d_col_ps, n_cols, col, row, col_end);
        }
        eval_ab(e1, col, row, a1_v, b1_v, eq1);

        if (emit_msg_only) {
            if (n_rs > 0) {
                F128 g0 = om_fold_one_slot(eq0, d_partner_tab);
                F128 g1 = om_fold_one_slot(eq1, d_partner_tab);
                f256_xor(a1, mul_unreduced_karatsuba(a1_v, g1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(a0, a1_v), f128_add(g0, g1)));
            }
            if (n_g > 0) {
                F128 e0 = ghash_mul_karatsuba(partner_scale_g, eq0);
                F128 e1 = ghash_mul_karatsuba(partner_scale_g, eq1);
                f256_xor(a1, mul_unreduced_karatsuba(b1_v, e1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(b0, b1_v), f128_add(e0, e1)));
            }
        } else {
            if (n_rs > 0) d_a_out[j] = f128_add(a0, ghash_mul_karatsuba(r0, f128_add(a0, a1_v)));
            if (n_g > 0)  d_b_out[j] = f128_add(b0, ghash_mul_karatsuba(r0, f128_add(b0, b1_v)));
        }
    }

    if (emit_msg_only) {
        int tx = threadIdx.x;
        s1[tx] = f256_reduce(a1);
        si[tx] = f256_reduce(ai);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tx < s) { s1[tx] = f128_add(s1[tx], s1[tx + s]); si[tx] = f128_add(si[tx], si[tx + s]); }
            __syncthreads();
        }
        if (tx == 0) {
            atomicXor((unsigned long long*)&d_g1->lo, s1[0].lo);
            atomicXor((unsigned long long*)&d_g1->hi, s1[0].hi);
            atomicXor((unsigned long long*)&d_ginf->lo, si[0].lo);
            atomicXor((unsigned long long*)&d_ginf->hi, si[0].hi);
        }
    }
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
    const F128* __restrict__ d_partner_tab,
    F128 partner_scale_g,
    F128* __restrict__ d_g1,
    F128* __restrict__ d_ginf)
{
    __shared__ F128 s1[256], si[256];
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
            if (!do_fold) return (u < in_len) ? buf[u] : F128{0, 0};
            F128 x0 = (2ull * u < in_len) ? buf[2ull * u] : F128{0, 0};
            F128 x1 = (2ull * u + 1ull < in_len) ? buf[2ull * u + 1ull] : F128{0, 0};
            return f128_add(x0, ghash_mul_karatsuba(r_prev, f128_add(x0, x1)));
        };

        if (n_rs > 0) {
            F128 a0 = get_val(d_a_in, u0), a1_v = get_val(d_a_in, u1);
            if (do_fold) {
                if (u0 < cur_len) d_a_out[u0] = a0;
                if (u1 < cur_len) d_a_out[u1] = a1_v;
            }
            if (emit_msg) {
                F128 eq0 = ghash_mul_karatsuba(d_eq_lo[u0 & lo_mask], d_eq_hi[u0 >> n_lo_bits]);
                F128 eq1 = ghash_mul_karatsuba(d_eq_lo[u1 & lo_mask], d_eq_hi[u1 >> n_lo_bits]);
                F128 g0 = om_fold_one_slot(eq0, d_partner_tab);
                F128 g1 = om_fold_one_slot(eq1, d_partner_tab);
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
                F128 eq0 = ghash_mul_karatsuba(d_eq_lo[u0 & lo_mask], d_eq_hi[u0 >> n_lo_bits]);
                F128 eq1 = ghash_mul_karatsuba(d_eq_lo[u1 & lo_mask], d_eq_hi[u1 >> n_lo_bits]);
                F128 e0 = ghash_mul_karatsuba(partner_scale_g, eq0);
                F128 e1 = ghash_mul_karatsuba(partner_scale_g, eq1);
                f256_xor(a1, mul_unreduced_karatsuba(b1_v, e1));
                f256_xor(ai, mul_unreduced_karatsuba(f128_add(b0, b1_v), f128_add(e0, e1)));
            }
        }
    }

    if (emit_msg) {
        int tx = threadIdx.x;
        s1[tx] = f256_reduce(a1);
        si[tx] = f256_reduce(ai);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tx < s) { s1[tx] = f128_add(s1[tx], s1[tx + s]); si[tx] = f128_add(si[tx], si[tx + s]); }
            __syncthreads();
        }
        if (tx == 0) {
            atomicXor((unsigned long long*)&d_g1->lo, s1[0].lo);
            atomicXor((unsigned long long*)&d_g1->hi, s1[0].hi);
            atomicXor((unsigned long long*)&d_ginf->lo, si[0].lo);
            atomicXor((unsigned long long*)&d_ginf->hi, si[0].hi);
        }
    }
}

// ---- Frobenius Assist Host Prover (runs over ~O(n_cols) blocks, <= ~2 ms) ----

inline F128 eq_at_hd(const std::vector<F128>& a, const std::vector<F128>& b) {
    F128 acc = f128_one();
    for (size_t i = 0; i < a.size(); i++) {
        F128 ab = f128_mul_hd(a[i], b[i]);
        F128 f = f128_add_hd(f128_one(), f128_add_hd(f128_add_hd(a[i], b[i]), F128{0, 0}));
        // Wait: eq(a, b) = prod (1 + a_i + b_i) in char 2? NO! (1+a)(1+b) + a*b = 1 + a + b + 2ab = 1 + a + b!!
        // YES! In char 2, (1+a)(1+b) + ab = 1 + a + b! Wait: verify!
        // (1+a)(1+b) + ab = 1 + a + b + ab + ab = 1 + a + b!
        (void)ab;
        acc = f128_mul_hd(acc, f);
    }
    return acc;
}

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
    cudaStream_t stream)
{
    uint32_t m = params.m;
    // Build sparse transitions[cd][s][2] = (idx_eq4, next_state)
    struct Trans { uint8_t i0, o0, i1, o1; };
    Trans sparse[4][4]{};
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

    for (size_t i = 0; i < rs_points.size(); i++) {
        std::vector<F128> zr(rs_points[i].first, rs_points[i].first + params.n);
        std::vector<F128> zc(rs_points[i].second, rs_points[i].second + params.k);
        for (size_t j = 0; j < 128; j++) {
            F128 c = rs_coeffs[i][j];
            if (c.lo != 0 || c.hi != 0) {
                auto eq_col = build_eq_table_hd(zc.data(), params.k);
                std::vector<F128> wb(nb, F128{0, 0});
                size_t y = 0;
                for (size_t b = 0; b < nb; b++) {
                    F128 s{0, 0};
                    for (uint32_t r = 0; r < bounds[b].run; r++) s = f128_add_hd(s, eq_col[y++]);
                    wb[b] = f128_mul_hd(c, s);
                }
                add_spec(zr, wb);
            }
            for (auto& x : zr) x = f128_square_host(x);
            for (auto& x : zc) x = f128_square_host(x);
        }
    }
    for (size_t k = 0; k < groups.size(); k++) {
        std::vector<F128> wb(nb, F128{0, 0});
        size_t y = 0;
        for (size_t b = 0; b < nb; b++) {
            F128 s{0, 0};
            for (uint32_t r = 0; r < bounds[b].run; r++) s = f128_add_hd(s, groups[k].cols[y++]);
            wb[b] = f128_mul_hd(group_coeffs[k], s);
        }
        add_spec(groups[k].z_row, wb);
    }

    struct Stmt {
        std::vector<std::array<F128, 4>> eq4s;
        std::vector<std::array<F128, 4>> sfx;
        std::vector<F128> p;
        std::array<F128, 4> prefix_row{};
    };
    std::vector<Stmt> sts(merged.size());
    size_t max_zr_len = 0;
    for (const auto& sp : merged) max_zr_len = std::max(max_zr_len, sp.z_row.size());
    uint32_t lo_shared = std::min<uint32_t>(m + 1u, (uint32_t)max_zr_len);
    if (lo_shared < 1u) lo_shared = 1u;

    size_t tail_base = blk.off[lo_shared];
    std::vector<std::array<F128, 4>> shared_tail(blk.total() - tail_base, std::array<F128, 4>{});
    shared_tail[blk.off[m + 1] - tail_base][2] = f128_one(); // STATE_SUCCESS = 2
    for (int l = (int)m; l >= (int)lo_shared; l--) {
        F128 b = (l < (int)rho.size()) ? rho[l] : F128{0, 0};
        F128 b0 = f128_add_hd(f128_one(), b), b1 = b;
        std::array<F128, 4> eq4s_l = {{b0, F128{0, 0}, b1, F128{0, 0}}};
        size_t dbase = blk.off[l] - tail_base, sbase = blk.off[l + 1] - tail_base;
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
        st.p = merged[si].col_w;
        st.prefix_row = std::array<F128, 4>{{f128_one(), F128{0, 0}, F128{0, 0}, F128{0, 0}}};
    }

    F128 v{0, 0};
    for (const auto& st : sts) {
        for (size_t b = 0; b < nb; b++) {
            v = f128_add_hd(v, fast_affine::fa_mul_host(st.p[b], st.sfx[blk.off[0] + b][0]));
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

    for (uint32_t l = 0; l <= m; l++) {
        std::vector<std::array<std::array<F128, 4>, 4>> per_u(sts.size()), per_bk(sts.size());
        for (size_t si = 0; si < sts.size(); si++) {
            auto& st = sts[si];
            if (has_ch4) {
                const auto& kids = blk.first_child[l - 1];
                const auto& prev_cd = blk.cd[l - 1];
                size_t nc = st.p.size();
                std::vector<F128> np(kids.size(), F128{0, 0});
                for (size_t b = 0; b < kids.size(); b++) {
                    size_t lo = kids[b], hi = (b + 1 < kids.size()) ? kids[b + 1] : nc;
                    F128 acc{0, 0};
                    for (size_t c = lo; c < hi; c++) acc = f128_add_hd(acc, fast_affine::fa_mul_host(ch4[prev_cd[c]], st.p[c]));
                    np[b] = acc;
                }
                st.p = std::move(np);
            }
            std::array<std::array<F128, 4>, 4> bk{};
            size_t pbase = blk.off[l + 1];
            bool in_tail = (pbase >= tail_base);
            const auto& sfx_src = in_tail ? shared_tail : st.sfx;
            size_t adj_base = in_tail ? (pbase - tail_base) : pbase;
            for (size_t b = 0; b < st.p.size(); b++) {
                F128 w = st.p[b];
                uint8_t t = blk.cd[l][b];
                const auto& svec = sfx_src[adj_base + blk.parent[l][b]];
                for (int j = 0; j < 4; j++) bk[t][j] = f128_add_hd(bk[t][j], fast_affine::fa_mul_host(w, svec[j]));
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
        if (round_grinding_bits != 0) {
            uint64_t nonce = 0;
            fast_affine::fa_blake3_pow_grind_and_sample_f128(ch, round_grinding_bits, nonce, rc, pow_state, stream);
            out.grinding_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = ch.sample_f128(); rc = F128{s.lo, s.hi};
        }
        out.rounds.push_back({g1, gi});

        F128 rc1 = f128_add_hd(f128_one(), rc);
        F128 dg1{0, 0}, dgi{0, 0};
        std::vector<std::pair<std::array<F128, 4>, std::array<F128, 4>>> folded(sts.size());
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
        if (round_grinding_bits != 0) {
            uint64_t nonce = 0;
            fast_affine::fa_blake3_pow_grind_and_sample_f128(ch, round_grinding_bits, nonce, rd, pow_state, stream);
            out.grinding_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = ch.sample_f128(); rd = F128{s.lo, s.hi};
        }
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
    cudaStream_t stream)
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
        for (size_t b = 0; b < 128; b++) sc = f128_add_hd(sc, f128_mul_hd(s_hat_u[b], eq_r_dp[b]));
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
        target = f128_add_hd(target, f128_mul_hd(gammas[i], rs_work[i].sumcheck_claim));
        std::vector<F128> scaled(128);
        for (size_t b = 0; b < 128; b++) scaled[b] = f128_mul_hd(gammas[i], rs_work[i].eq_r_dp[b]);
        rs_work[i].table_16x256 = build_fold_byte_table_hd(scaled);
        coeffs[i] = linearized_coefficients_hd(rs_work[i].table_16x256.data(), moore_inv.data());
    }
    for (size_t i = 0; i < n_pd; i++) {
        target = f128_add_hd(target, f128_mul_hd(gammas[n_rs + i], packed_direct[i].value));
    }

    auto pd_groups = scalar_claim_groups_hd(packed_direct, gammas.data() + n_rs, nu, params.k);
    uint32_t n_g = (uint32_t)pd_groups.size();

    // Upload virtual weight descriptors once for both Merged Sumcheck and Multipoint
    uint64_t row_stride = 1ull << nu;
    uint64_t col_stride = 1ull << params.k;
    DevBuf<uint64_t> d_col_ps(alloc);
    DevBuf<F128> d_rs_row(alloc), d_rs_col(alloc), d_rs_tab(alloc);
    DevBuf<F128> d_g_row(alloc), d_g_col(alloc);
    if (int rc = d_col_ps.allocate(alloc, params.col_prefix_sums.size())) return rc;
    UNION_CUDA_TRY(cudaMemcpyAsync(d_col_ps.ptr, params.col_prefix_sums.data(),
        params.col_prefix_sums.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

    if (n_rs > 0) {
        if (int rc = d_rs_row.allocate(alloc, n_rs * row_stride)) return rc;
        if (int rc = d_rs_col.allocate(alloc, n_rs * col_stride)) return rc;
        if (int rc = d_rs_tab.allocate(alloc, n_rs * 4096ull)) return rc;
        for (size_t i = 0; i < n_rs; i++) {
            if (int rc = fast_affine::fa_build_eq_device(d_rs_row.ptr + i * row_stride, x_outers[i].data() + 1, (int)nu, stream)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(d_rs_col.ptr + i * col_stride, x_outers[i].data() + 1 + nu, (int)params.k, stream)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_rs_tab.ptr + i * 4096ull, rs_work[i].table_16x256.data(),
                4096ull * sizeof(F128), cudaMemcpyHostToDevice, stream));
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

    // 3. Merged Sumcheck (2-round streaming virtual-W + ping-pong fold, capturing seeded_stats)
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
        DevBuf<F128> dm1(alloc), dmi(alloc);
        if (int rc = dm1.allocate(alloc, 1)) return rc;
        if (int rc = dmi.allocate(alloc, 1)) return rc;

        // Round 0
        UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
        uint64_t n_pairs_0 = (area + 1ull) >> 1;
        unsigned g0 = (unsigned)std::min<uint64_t>((n_pairs_0 + 255) / 256, 4096);
        if (g0 == 0) g0 = 1;
        om_merged_round0_kernel<0><<<g0, 256, 0, stream>>>(
            d_q, q_len, area, d_col_ps.ptr, n_cols, (uint32_t)n_rs,
            d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_tab.ptr,
            n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
            dm1.ptr, dmi.ptr);
        F128 u0{}, u2{};
        UNION_CUDA_TRY(cudaMemcpyAsync(&u0, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&u2, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

        F128 g1_0 = f128_add_hd(target, u0);
        F128 gi_0 = u2;
        challenger.observe_f128(blake3_ch::ChF128{g1_0.lo, g1_0.hi});
        challenger.observe_f128(blake3_ch::ChF128{gi_0.lo, gi_0.hi});
        F128 r0{};
        if (int rc = grind_merged_round(r0)) return rc;
        out_proof.merged_rounds.push_back({g1_0, gi_0});
        rho.push_back(r0);

        // Round 1: materialize q1 (`q1_len <= ceil(area/2)`), stream w1 on the fly
        uint64_t q1_len = std::max<uint64_t>(n_pairs_0, (q_len + 1ull) >> 1);
        DevBuf<F128> d_q1(alloc);
        if (int rc = d_q1.allocate(alloc, q1_len)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
        uint64_t n_quads = (q1_len + 1ull) >> 1;
        unsigned g1k = (unsigned)std::min<uint64_t>((n_quads + 255) / 256, 4096);
        if (g1k == 0) g1k = 1;
        om_merged_fold0_and_round1_kernel<0><<<g1k, 256, 0, stream>>>(
            d_q, q_len, area, r0, d_col_ps.ptr, n_cols, (uint32_t)n_rs,
            d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_tab.ptr,
            n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
            d_q1.ptr, q1_len, dm1.ptr, dmi.ptr);
        F128 g1_1{}, gi_1{};
        UNION_CUDA_TRY(cudaMemcpyAsync(&g1_1, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&gi_1, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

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

        // Round 2: fold q1 -> q2 AND materialize w2 at quarter size
        uint64_t cur_len = (q1_len + 1ull) >> 1;
        if (cur_len < 2ull) cur_len = 2ull;
        DevBuf<F128> d_q_cur(alloc), d_w_cur(alloc);
        if (int rc = d_q_cur.allocate(alloc, cur_len)) return rc;
        if (int rc = d_w_cur.allocate(alloc, cur_len)) return rc;
        bool emit_r2 = (dense_log > 2u);
        UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
        unsigned g2k = (unsigned)std::min<uint64_t>((((cur_len + 1ull) >> 1) + 255) / 256, 4096);
        if (g2k == 0) g2k = 1;
        om_merged_fold1_and_round2_kernel<0><<<g2k, 256, 0, stream>>>(
            d_q1.ptr, q1_len, area, r0, r1, d_col_ps.ptr, n_cols, (uint32_t)n_rs,
            d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_tab.ptr,
            n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
            d_q_cur.ptr, d_w_cur.ptr, cur_len, emit_r2, dm1.ptr, dmi.ptr);
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_q1.reset(); // Free half-size buffer immediately!

        if ((1ull << (dense_log - 2u)) == seed_len) {
            seeded_stats.assign(live_lanes, F128{0, 0});
            size_t copy_n = std::min<size_t>(live_lanes, cur_len);
            UNION_CUDA_TRY(cudaMemcpyAsync(seeded_stats.data(), d_q_cur.ptr, copy_n * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }

        F128 g1_cur{}, gi_cur{};
        if (emit_r2) {
            UNION_CUDA_TRY(cudaMemcpyAsync(&g1_cur, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(&gi_cur, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }

        // Rounds 2 .. dense_log - 1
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
            DevBuf<F128> d_q_nxt(alloc), d_w_nxt(alloc);
            if (int rc = d_q_nxt.allocate(alloc, nxt_len)) return rc;
            if (int rc = d_w_nxt.allocate(alloc, nxt_len)) return rc;
            if (emit_nxt) {
                UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
            }
            unsigned gk = (unsigned)std::min<uint64_t>((((nxt_len + 1ull) >> 1) + 255) / 256, 4096);
            if (gk == 0) gk = 1;
            om_fold_and_round_oop_kernel<0><<<gk, 256, 0, stream>>>(
                d_q_cur.ptr, d_w_cur.ptr, cur_len, nxt_len, r_cur, emit_nxt,
                d_q_nxt.ptr, d_w_nxt.ptr, dm1.ptr, dmi.ptr);
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            d_q_cur = std::move(d_q_nxt);
            d_w_cur = std::move(d_w_nxt);
            cur_len = nxt_len;

            if ((dense_log - 1u - round) == pcs_cfg.initial_k && seeded_stats.empty()) {
                seeded_stats.assign(live_lanes, F128{0, 0});
                size_t copy_n = std::min<size_t>(live_lanes, cur_len);
                UNION_CUDA_TRY(cudaMemcpyAsync(seeded_stats.data(), d_q_cur.ptr, copy_n * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            }
            if (emit_nxt) {
                UNION_CUDA_TRY(cudaMemcpyAsync(&g1_cur, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(&gi_cur, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            }
        }
        UNION_CUDA_TRY(cudaMemcpyAsync(&q_eval, d_q_cur.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_q_cur.reset();
        d_w_cur.reset();
    } else {
        // Tiny dense_log < 2 corner case
        return (int)FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
    }

    out_proof.q_eval = q_eval;

    // 4. Fork ch_a = challenger.fork("flock-par-assist-v1") for multipoint_twisted
    Blake3Challenger ch_a = challenger.fork("flock-par-assist-v1");
    {
        auto& mp = out_proof.frobenius;
        mp.values.resize(n_rs);
        for (size_t i = 0; i < n_rs; i++) mp.values[i].assign(128, F128{0, 0});
        mp.group_values.assign(n_g, F128{0, 0});

        size_t hi_b = 0, lo_b = 0;
        split_eq_lengths(dense_log, 15, hi_b, lo_b);
        DevBuf<F128> d_eq_lo(alloc), d_eq_hi(alloc), d_sqrt(alloc);
        DevBuf<F128> d_rs_vals(alloc), d_g_vals(alloc);
        if (int rc = d_eq_lo.allocate(alloc, 1ull << lo_b)) return rc;
        if (int rc = d_eq_hi.allocate(alloc, 1ull << hi_b)) return rc;
        if (int rc = d_sqrt.allocate(alloc, 128)) return rc;
        if (int rc = d_rs_vals.allocate(alloc, std::max<size_t>(1, n_rs * 128))) return rc;
        if (int rc = d_g_vals.allocate(alloc, std::max<uint32_t>(1u, n_g))) return rc;

        if (int rc = fast_affine::fa_build_eq_device(d_eq_lo.ptr, rho.data(), (int)lo_b, stream)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_hi.ptr, rho.data() + lo_b, (int)hi_b, stream)) return rc;
        UNION_CUDA_TRY(cudaMemcpyAsync(d_sqrt.ptr, sqrt_basis.data(), 128 * sizeof(F128), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_rs_vals.ptr, 0, std::max<size_t>(1, n_rs * 128) * sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_g_vals.ptr, 0, std::max<uint32_t>(1u, n_g) * sizeof(F128), stream));

        if (n_g > 0 && area > 0) {
            uint64_t n_wchunks = (area + 31ull) >> 5;
            unsigned g_grp = (unsigned)std::min<uint64_t>((n_wchunks + 7ull) >> 3, 2048ull);
            if (g_grp == 0) g_grp = 1;
            om_mp_dual_group_values_kernel<0><<<g_grp, 256, 0, stream>>>(
                area, d_col_ps.ptr, n_cols, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
                n_g, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride, d_g_vals.ptr);
        }

        DevBuf<F128> d_eq_lo_frob(alloc), d_eq_hi_frob(alloc);
        if (n_rs > 0 && area > 0) {
            uint64_t lo_len = 1ull << lo_b;
            uint64_t hi_len = 1ull << hi_b;
            if (int rc = d_eq_lo_frob.allocate(alloc, lo_len * 128ull)) return rc;
            if (int rc = d_eq_hi_frob.allocate(alloc, hi_len * 128ull)) return rc;
            unsigned g_lo_f = (unsigned)((lo_len + 255ull) >> 8);
            unsigned g_hi_f = (unsigned)((hi_len + 255ull) >> 8);
            if (g_lo_f == 0) g_lo_f = 1;
            if (g_hi_f == 0) g_hi_f = 1;
            om_build_frob_table_kernel<0><<<g_lo_f, 256, 0, stream>>>(d_eq_lo.ptr, lo_len, d_sqrt.ptr, d_eq_lo_frob.ptr);
            om_build_frob_table_kernel<0><<<g_hi_f, 256, 0, stream>>>(d_eq_hi.ptr, hi_len, d_sqrt.ptr, d_eq_hi_frob.ptr);

            uint64_t n_chunks = (area + 127ull) >> 7;
            unsigned g_rs = (unsigned)std::min<uint64_t>(n_chunks, 1024ull);
            if (g_rs == 0) g_rs = 1;
            om_mp_dual_rs_values_kernel<0><<<g_rs, 128, 0, stream>>>(
                area, d_col_ps.ptr, n_cols, d_eq_lo_frob.ptr, d_eq_hi_frob.ptr, (uint32_t)lo_b,
                (uint32_t)n_rs, d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride, d_rs_vals.ptr);
        }

        if (n_rs > 0) {
            std::vector<F128> tmp(n_rs * 128);
            UNION_CUDA_TRY(cudaMemcpyAsync(tmp.data(), d_rs_vals.ptr, n_rs * 128 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < n_rs; i++) {
                mp.values[i].assign(tmp.begin() + i * 128, tmp.begin() + (i + 1) * 128);
            }
        }
        if (n_g > 0) {
            UNION_CUDA_TRY(cudaMemcpyAsync(mp.group_values.data(), d_g_vals.ptr, n_g * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }
        if (n_rs == 0 && n_g == 0) UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        d_eq_lo_frob.reset();
        d_eq_hi_frob.reset();
        d_rs_vals.reset();
        d_g_vals.reset();
        d_sqrt.reset();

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
                p = f128_mul_hd(p, gamma_mp);
            }
        }

        // Build Partner::twisted images + linear_byte_tables (if n_rs > 0)
        // inv_frob_basis[j][b] = bit_basis(b)^{2^-j}
        std::vector<F128> images(128, F128{0, 0});
        std::vector<F128> partner_tab(4096, F128{0, 0});
        auto rebuild_partner_tab = [&]() {
            std::fill(partner_tab.begin(), partner_tab.end(), F128{0, 0});
            for (int k = 0; k < 16; k++) {
                for (int v = 1; v < 256; v++) {
                    int lb = v & -v;
                    partner_tab[k * 256 + v] = f128_add_hd(
                        partner_tab[k * 256 + (v ^ lb)],
                        images[k * 8 + __builtin_ctz((unsigned)lb)]);
                }
            }
        };
        if (n_rs > 0) {
            for (size_t b = 0; b < 128; b++) {
                F128 cur = bit_basis_hd(b);
                for (size_t j = 0; j < 128; j++) {
                    images[b] = f128_add_hd(images[b], f128_mul_hd(gpow[j], cur));
                    cur = frob_inv_hd(cur, sqrt_basis.data());
                }
            }
            rebuild_partner_tab();
        }
        F128 partner_scale_g = f128_one();

        DevBuf<F128> d_partner_tab(alloc), d_rs_scales(alloc), d_g_scales(alloc);
        if (int rc = d_partner_tab.allocate(alloc, 4096)) return rc;
        if (n_rs > 0) {
            if (int rc = d_rs_scales.allocate(alloc, n_rs)) return rc;
            std::vector<F128> hs(n_rs);
            for (size_t i = 0; i < n_rs; i++) hs[i] = gpow[128 * i];
            UNION_CUDA_TRY(cudaMemcpyAsync(d_rs_scales.ptr, hs.data(), n_rs * sizeof(F128), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_partner_tab.ptr, partner_tab.data(), 4096 * sizeof(F128), cudaMemcpyHostToDevice, stream));
        }
        if (n_g > 0) {
            if (int rc = d_g_scales.allocate(alloc, n_g)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_g_scales.ptr, gpow.data() + 128 * n_rs, n_g * sizeof(F128), cudaMemcpyHostToDevice, stream));
        }

        // Two-product sumcheck over m_mp = dense_log rounds
        DevBuf<F128> dm1(alloc), dmi(alloc);
        if (int rc = dm1.allocate(alloc, 1)) return rc;
        if (int rc = dmi.allocate(alloc, 1)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));

        // Round 0 msg (streamed from virtual weights, 0 buffer allocation)
        uint64_t half_area = (area + 1ull) >> 1;
        unsigned g0_mp = (unsigned)std::min<uint64_t>((half_area + 255) / 256, 4096);
        if (g0_mp == 0) g0_mp = 1;
        om_mp_round0_and_fold_kernel<0><<<g0_mp, 256, 0, stream>>>(
            true, area, d_col_ps.ptr, n_cols, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
            d_partner_tab.ptr, partner_scale_g,
            (uint32_t)n_rs, d_rs_scales.ptr, d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride,
            n_g, d_g_scales.ptr, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
            F128{0, 0}, nullptr, nullptr, dm1.ptr, dmi.ptr);

        F128 g1_mp{}, gi_mp{};
        UNION_CUDA_TRY(cudaMemcpyAsync(&g1_mp, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&gi_mp, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

        std::vector<F128> mp_point;
        mp_point.reserve(dense_log);
        uint64_t cur_mp_len = half_area;
        DevBuf<F128> d_a_mp(alloc), d_b_mp(alloc);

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
                    F128 applied = fold_one_slot_hd(f128_mul_hd(c, bit_basis_hd(b)), partner_tab.data());
                    nxt[b] = f128_add_hd(applied, f128_mul_hd(r, images[b]));
                }
                images = std::move(nxt);
                rebuild_partner_tab();
                UNION_CUDA_TRY(cudaMemcpyAsync(d_partner_tab.ptr, partner_tab.data(), 4096 * sizeof(F128), cudaMemcpyHostToDevice, stream));
            }
            if (n_g > 0) {
                partner_scale_g = f128_mul_hd(partner_scale_g, f128_add_hd(f128_add_hd(f128_one(), rho[i]), r));
            }

            // Build next SplitEq(&rho[i + 1..])
            uint32_t rem = dense_log - (i + 1u);
            split_eq_lengths(rem, 15, hi_b, lo_b);
            if (int rc = fast_affine::fa_build_eq_device(d_eq_lo.ptr, rho.data() + i + 1u, (int)lo_b, stream)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(d_eq_hi.ptr, rho.data() + i + 1u + lo_b, (int)hi_b, stream)) return rc;

            if (i == 0u) {
                // Fold Round 0 directly from virtual weights into half-size d_a_mp, d_b_mp, then emit Round 1 msg
                if (n_rs > 0) { if (int rc = d_a_mp.allocate(alloc, cur_mp_len)) return rc; }
                if (n_g > 0)  { if (int rc = d_b_mp.allocate(alloc, cur_mp_len)) return rc; }
                om_mp_round0_and_fold_kernel<0><<<g0_mp, 256, 0, stream>>>(
                    false, area, d_col_ps.ptr, n_cols, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
                    d_partner_tab.ptr, partner_scale_g,
                    (uint32_t)n_rs, d_rs_scales.ptr, d_rs_row.ptr, row_stride, d_rs_col.ptr, col_stride,
                    n_g, d_g_scales.ptr, d_g_row.ptr, row_stride, d_g_col.ptr, col_stride,
                    r, d_a_mp.ptr, d_b_mp.ptr, nullptr, nullptr);

                // Free virtual weight eq buffers before Round 1+
                d_rs_row.reset(); d_rs_col.reset(); d_rs_tab.reset(); d_rs_scales.reset();
                d_g_row.reset(); d_g_col.reset(); d_g_scales.reset(); d_col_ps.reset();

                UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
                unsigned gm = (unsigned)std::min<uint64_t>((((cur_mp_len + 1ull) >> 1) + 255) / 256, 4096);
                if (gm == 0) gm = 1;
                om_mp_fold_and_msg_kernel<0><<<gm, 256, 0, stream>>>(
                    d_a_mp.ptr, d_b_mp.ptr, cur_mp_len, false, F128{0, 0}, nullptr, nullptr,
                    true, (uint32_t)n_rs, n_g, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
                    d_partner_tab.ptr, partner_scale_g, dm1.ptr, dmi.ptr);
            } else {
                uint64_t nxt_len = (cur_mp_len + 1ull) >> 1;
                if (nxt_len < 1ull) nxt_len = 1ull;
                DevBuf<F128> d_a_nxt(alloc), d_b_nxt(alloc);
                if (n_rs > 0) { if (int rc = d_a_nxt.allocate(alloc, nxt_len)) return rc; }
                if (n_g > 0)  { if (int rc = d_b_nxt.allocate(alloc, nxt_len)) return rc; }
                UNION_CUDA_TRY(cudaMemsetAsync(dm1.ptr, 0, sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(dmi.ptr, 0, sizeof(F128), stream));
                unsigned gm = (unsigned)std::min<uint64_t>((((nxt_len + 1ull) >> 1) + 255) / 256, 4096);
                if (gm == 0) gm = 1;
                om_mp_fold_and_msg_kernel<0><<<gm, 256, 0, stream>>>(
                    d_a_mp.ptr, d_b_mp.ptr, cur_mp_len, true, r, d_a_nxt.ptr, d_b_nxt.ptr,
                    true, (uint32_t)n_rs, n_g, d_eq_lo.ptr, d_eq_hi.ptr, (uint32_t)lo_b,
                    d_partner_tab.ptr, partner_scale_g, dm1.ptr, dmi.ptr);
                d_a_mp = std::move(d_a_nxt);
                d_b_mp = std::move(d_b_nxt);
                cur_mp_len = nxt_len;
            }
            UNION_CUDA_TRY(cudaMemcpyAsync(&g1_mp, dm1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(&gi_mp, dmi.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }

        d_a_mp.reset(); d_b_mp.reset();
        d_eq_lo.reset(); d_eq_hi.reset();
        d_partner_tab.reset(); dm1.reset(); dmi.reset();

        // Anchor Frobenius Assist at mp_point
        std::vector<std::pair<const F128*, const F128*>> anchor_pts(n_rs);
        std::vector<std::vector<F128>> anchor_coeffs(n_rs, std::vector<F128>(128, F128{0, 0}));

        // twisted_eq_at(gpow, rho_inverse_powers(rho), mp_point) = sum_j gpow[j] * eq(rho^{2^-j}, mp_point)
        F128 g_at{0, 0};
        if (n_rs > 0) {
            std::vector<F128> rho_cur = rho;
            for (size_t j = 0; j < 128; j++) {
                g_at = f128_add_hd(g_at, f128_mul_hd(gpow[j], eq_at_hd(rho_cur, mp_point)));
                for (F128& x : rho_cur) {
                    x = frob_inv_hd(x, sqrt_basis.data());
                }
            }
        }
        F128 e_at = (n_g > 0) ? eq_at_hd(rho, mp_point) : F128{0, 0};
        for (size_t i = 0; i < n_rs; i++) {
            anchor_pts[i] = {x_outers[i].data() + 1, x_outers[i].data() + 1 + nu};
            anchor_coeffs[i][0] = f128_mul_hd(gpow[128 * i], g_at);
        }
        std::vector<F128> anchor_g_coeffs(n_g);
        for (uint32_t k = 0; k < n_g; k++) {
            anchor_g_coeffs[k] = f128_mul_hd(gpow[128 * n_rs + k], e_at);
        }

        mp.anchor = prove_frobenius_assist_host(
            params, anchor_pts, anchor_coeffs, pd_groups, anchor_g_coeffs,
            mp_point, grinding.mp_anchor_round_bits, ch_a, pow_state, stream);
    }

    // 5. fast_affine::prove_affine_l0 on parent challenger (gamma = 1, target = q_eval)
    if (int rc = fast_affine::prove_affine_l0(
            pcs_cfg, challenger, d_q, d_l0_tree, rho.data(),
            f128_one(), q_eval, seeded_stats.empty() ? nullptr : seeded_stats.data(),
            out_proof.inner, alloc, pow_state, stream, nullptr, live_lanes)) {
        return rc;
    }

    // 6. Merge assist child challenger back into parent challenger
    challenger.merge_child(ch_a);

    return 0;
}

} // namespace flock_union
