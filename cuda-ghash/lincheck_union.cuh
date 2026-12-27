// Union Circuit Boolean Lincheck Prover on GPU (M3: cuda-ghash/lincheck_union.cuh)
//
// Exact GPU port matching:
//   * crates/flock-core/src/lincheck/union.rs (`prove_union_from_dense_q_with_grinding`, `bitbank_fold_from_dense_q`)
//   * crates/flock-core/src/lincheck.rs (`column_sumcheck_prove`, `build_quirky_eq_table_from_weights`)
//   * crates/flock-core/src/pcs/ring_switch.rs (`s_hat_v_from_z_vec`)
//
// Produces bit-identical `LincheckProof` (`rounds`, `z_partial`, `matrix_evals`, `grinding_nonces`),
// `LincheckClaim` (`r_inner_skip`, `r_inner_rest`, `w`), `z_vec_pre`, and `s_hat_v_ab`.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <vector>

#include "blake3_challenger.hpp"
#include "f128.cuh"
#include "fast_affine_pcs.cuh"
#include "ntt_host.hpp"
#include "phi8_table.cuh"
#include "union_ffi.h"
#include "zerocheck_union.cuh"

namespace flock_union {

// ---- Grinding schedule matching LincheckGrinding ---------------------------

struct LcGrindingSchedule {
    uint32_t alpha_bits = 0;
    uint32_t beta_bits = 0;
    uint32_t round_bits = 0;
    uint32_t skip_bits = 0;

    static LcGrindingSchedule from_cfg(const FlockGrindingConfig& g, uint32_t k_skip) {
        LcGrindingSchedule s;
        bool on = (g.zc_enabled != 0) || (g.lc_alpha_bits > 0) || (g.lc_beta_bits > 0) ||
                  (g.lc_round_bits > 0) || (g.lc_skip_bits > 0);
        if (!on) return s;
        s.alpha_bits = (g.lc_alpha_bits > 0) ? g.lc_alpha_bits : 1u;
        s.beta_bits = (g.lc_beta_bits > 0) ? g.lc_beta_bits : 1u;
        s.round_bits = (g.lc_round_bits > 0) ? g.lc_round_bits : 2u;
        s.skip_bits = (g.lc_skip_bits > 0) ? g.lc_skip_bits : k_skip;
        return s;
    }
};

// ---- Host Helpers for Lincheck ---------------------------------------------

inline F128 eq_prefix_weight_host(const F128* coords, size_t n_coords, uint64_t bits) {
    F128 acc = f128_one();
    for (size_t j = 0; j < n_coords; j++) {
        F128 factor = ((bits >> j) & 1ull) ? coords[j] : f128_add_hd(f128_one(), coords[j]);
        acc = fast_affine::fa_mul_host(acc, factor);
    }
    return acc;
}

// build_quirky_eq_table_from_weights(z_skip_weights[2^k_skip], x_inner_rest[inner])
// LSB-first: low `k_skip` bits index `z_skip_weights`, high `inner` bits index `eq(x_inner_rest)`.
inline std::vector<F128> build_quirky_eq_table_hd(
    const std::vector<F128>& z_skip_weights,
    const F128* x_inner_rest,
    size_t inner_len)
{
    size_t n_skip = z_skip_weights.size();
    std::vector<F128> cur = z_skip_weights;
    cur.reserve(n_skip << inner_len);
    for (size_t j = 0; j < inner_len; j++) {
        F128 r = x_inner_rest[j];
        size_t len = cur.size();
        cur.resize(2 * len);
        for (size_t i = 0; i < len; i++) {
            F128 v = cur[i];
            F128 vr = fast_affine::fa_mul_host(v, r);
            cur[i] = f128_add_hd(v, vr);
            cur[i + len] = vr;
        }
    }
    return cur;
}

// ---- GPU Kernels for Lincheck ----------------------------------------------

// Direct bit-bank fold from resident `d_q` against `d_eq_outer[0..2^nu)`.
// 4-bit nibble LUT + warp `__ballot_sync` 32x32 bit-transpose:
//   - 128 threads cooperatively load 128 rows of `col_ptr` (into `s_q[128]`) and `d_eq_outer`
//     (exchanged within 4-thread sub-warps via `__shfl_sync` to build 32 4-bit nibble LUTs
//     `s_lut[32][16]` = 8 KiB SMEM, 0 `s_eq` SMEM).
//   - Each warp `wid` transposes 32 rows at a time via `__ballot_sync` into 32-bit bit-columns
//     `my_col`, then accumulates 8 4-bit nibble LUT lookups per 32 rows (32 lookups per 128 rows
//     instead of 128 scalar bit-extracts + 256 SMEM reads).
template <int Tag = 0>
__global__ void lc_bitbank_fold_col_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_eq_outer,
    uint64_t dense_word_start,
    uint64_t n_t,
    uint32_t used_cols,
    uint32_t useful_bits,
    uint32_t blocks_per_col,
    uint64_t z_vec_off,
    F128* __restrict__ d_z_vec)
{
    __shared__ F128 s_q[128];
    __shared__ F128 s_lut[32][16];

    uint32_t col = blockIdx.x;
    uint32_t sub = blockIdx.y;
    if (col >= used_cols) return;

    uint32_t tx = threadIdx.x; // 0..127 (both tile loader and bit position `b`)
    uint32_t wid = tx >> 5;    // 0..3
    uint32_t lane = tx & 31u;  // 0..31
    uint32_t grp_base = lane & ~3u;
    uint32_t g = tx >> 2;      // 0..31 (4-row group)
    uint32_t sub_t = tx & 3u;  // 0..3 (quarter of 16-entry nibble LUT)

    uint64_t global_bit = (uint64_t)col * 128ull + tx;
    bool active_bit = (global_bit < useful_bits);

    const F128* col_ptr = d_q + dense_word_start + (uint64_t)col * n_t;
    F128 acc{0, 0};

    uint64_t num_tiles = (n_t + 127ull) >> 7;

    for (uint64_t tile = sub; tile < num_tiles; tile += blocks_per_col) {
        uint64_t base = tile << 7;
        uint64_t r = base + tx;
        F128 my_q{0, 0};
        F128 my_eq{0, 0};
        if (r < n_t) {
            ulonglong2 qv = __ldg(reinterpret_cast<const ulonglong2*>(col_ptr + r));
            ulonglong2 ev = __ldg(reinterpret_cast<const ulonglong2*>(d_eq_outer + r));
            my_q = F128{qv.x, qv.y};
            my_eq = F128{ev.x, ev.y};
        }
        s_q[tx] = my_q;

        // Build 4-bit nibble LUT for 4-row group `g` using intra-warp shuffles (zero extra barrier).
        F128 e0{__shfl_sync(0xffffffffu, my_eq.lo, grp_base + 0u),
                __shfl_sync(0xffffffffu, my_eq.hi, grp_base + 0u)};
        F128 e1{__shfl_sync(0xffffffffu, my_eq.lo, grp_base + 1u),
                __shfl_sync(0xffffffffu, my_eq.hi, grp_base + 1u)};
        F128 e2{__shfl_sync(0xffffffffu, my_eq.lo, grp_base + 2u),
                __shfl_sync(0xffffffffu, my_eq.hi, grp_base + 2u)};
        F128 e3{__shfl_sync(0xffffffffu, my_eq.lo, grp_base + 3u),
                __shfl_sync(0xffffffffu, my_eq.hi, grp_base + 3u)};

        F128 base_v{0, 0};
        if (sub_t & 1u) { base_v.lo ^= e2.lo; base_v.hi ^= e2.hi; }
        if (sub_t & 2u) { base_v.lo ^= e3.lo; base_v.hi ^= e3.hi; }
        uint32_t m0 = sub_t << 2;
        F128 v1{base_v.lo ^ e0.lo, base_v.hi ^ e0.hi};
        F128 v2{base_v.lo ^ e1.lo, base_v.hi ^ e1.hi};
        F128 v3{v2.lo ^ e0.lo, v2.hi ^ e0.hi};
        s_lut[g][m0 + 0u] = base_v;
        s_lut[g][m0 + 1u] = v1;
        s_lut[g][m0 + 2u] = v2;
        s_lut[g][m0 + 3u] = v3;
        __syncthreads();

        // Transpose 32 rows at a time via `__ballot_sync` (all 32 warp lanes participate).
        #pragma unroll
        for (uint32_t chunk = 0; chunk < 4; chunk++) {
            F128 qrow = s_q[(chunk << 5) + lane];
            uint32_t w32 = (wid == 0u) ? (uint32_t)qrow.lo
                         : (wid == 1u) ? (uint32_t)(qrow.lo >> 32)
                         : (wid == 2u) ? (uint32_t)qrow.hi
                                       : (uint32_t)(qrow.hi >> 32);
            uint32_t my_col = 0u;
            #pragma unroll
            for (uint32_t b = 0; b < 32; b++) {
                uint32_t col_b = __ballot_sync(0xffffffffu, (w32 >> b) & 1u);
                if (lane == b) my_col = col_b;
            }
            uint32_t g0 = chunk << 3;
            #pragma unroll
            for (uint32_t n = 0; n < 8; n++) {
                uint32_t nib = (my_col >> (n << 2)) & 0xfu;
                F128 v = s_lut[g0 + n][nib];
                acc.lo ^= v.lo;
                acc.hi ^= v.hi;
            }
        }
        __syncthreads();
    }

    if (!active_bit) return;
    F128* dst = &d_z_vec[z_vec_off + global_bit];
    if (blocks_per_col == 1u) {
        *dst = acc;
    } else {
        atomicXor((unsigned long long*)&dst->lo, acc.lo);
        atomicXor((unsigned long long*)&dst->hi, acc.hi);
    }
}

template <int Tag = 0>
__global__ void lc_add_const_pins_kernel(
    const uint64_t* __restrict__ d_offs,
    const F128* __restrict__ d_betas,
    uint32_t n_pins,
    F128* __restrict__ d_comb_vec)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pins) return;
    uint64_t off = d_offs[i];
    F128 v = d_comb_vec[off];
    F128 b = d_betas[i];
    d_comb_vec[off] = F128{v.lo ^ b.lo, v.hi ^ b.hi};
}

// Query and cache the current device SM count for hardware-agnostic grid sizing.
inline uint32_t lc_cached_sm_count() {
    static int cached_dev = -1;
    static uint32_t cached_sms = 0u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1u;
    if (dev != cached_dev || cached_sms == 0u) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cached_dev = dev;
            cached_sms = (uint32_t)sms;
        } else {
            return 1u;
        }
    }
    return cached_sms;
}

// Binary search returning unique column c in [lo, hi) with col_ptr[c] <= k < col_ptr[c + 1].
// Precondition: lo < hi and col_ptr[lo] <= k < col_ptr[hi].
__device__ __forceinline__ uint32_t lc_csc_find_col(
    const uint32_t* __restrict__ col_ptr,
    uint32_t lo,
    uint32_t hi,
    uint32_t k)
{
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (__ldg(&col_ptr[mid]) <= k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ void lc_csc_emit_col(
    F128* __restrict__ d_comb_out,
    uint32_t col,
    uint64_t lo,
    uint64_t hi,
    bool is_interior)
{
    if (is_interior) {
        d_comb_out[col] = F128{lo, hi};
    } else {
        if (lo != 0ull) atomicXor((unsigned long long*)&d_comb_out[col].lo, (unsigned long long)lo);
        if (hi != 0ull) atomicXor((unsigned long long*)&d_comb_out[col].hi, (unsigned long long)hi);
    }
}

// Load-balanced NZ-partitioned CSC comb vector on GPU:
//   comb[c] = XOR_{r in col[c], r < eq_len} eq_inner[r]
// Precondition: d_comb_out[0..num_cols) is pre-zeroed.
// Each block processes contiguous tiles of `tile_nz` nonzeros (multiple of 256):
//   - Single-column tiles (e.g. high-fanout constant-wire columns) execute a
//     block-wide 4x-unrolled coalesced gather + block XOR reduce with 1 atomicXor.
//   - Multi-column tiles split across 8 warps; each warp uses a warp-wide loop
//     for single-column sub-slices and a 32-lane coalesced Hillis-Steele
//     segmented XOR scan with direct stores for interior columns.
template <int Tag = 0>
__global__ void lc_comb_csc_kernel(
    const F128* __restrict__ d_eq_inner,
    uint32_t eq_len,
    uint32_t num_cols,
    const uint32_t* __restrict__ d_csc_col_ptr,
    const uint32_t* __restrict__ d_csc_row_idx,
    uint32_t tile_nz,
    F128* __restrict__ d_comb_out)
{
    const uint32_t total_nnz = __ldg(&d_csc_col_ptr[num_cols]);
    if (total_nnz == 0u || num_cols == 0u) return;

    __shared__ uint32_t s_c_bounds[2];
    __shared__ uint64_t s_warp_lo[8];
    __shared__ uint64_t s_warp_hi[8];

    const ulonglong2* __restrict__ eq_u2 = reinterpret_cast<const ulonglong2*>(d_eq_inner);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t grid_stride = (uint64_t)gridDim.x * (uint64_t)tile_nz;

    for (uint64_t k0_64 = (uint64_t)blockIdx.x * (uint64_t)tile_nz;
         k0_64 < (uint64_t)total_nnz;
         k0_64 += grid_stride)
    {
        const uint32_t k0 = (uint32_t)k0_64;
        const uint32_t k1 = (k0_64 + (uint64_t)tile_nz < (uint64_t)total_nnz)
                                ? (k0 + tile_nz)
                                : total_nnz;

        __syncthreads();
        if (tid == 0u) {
            uint32_t cf = lc_csc_find_col(d_csc_col_ptr, 0u, num_cols, k0);
            uint32_t cl = lc_csc_find_col(d_csc_col_ptr, cf, num_cols, k1 - 1u);
            s_c_bounds[0] = cf;
            s_c_bounds[1] = cl;
        }
        __syncthreads();

        const uint32_t c_first = s_c_bounds[0];
        const uint32_t c_last = s_c_bounds[1];

        if (c_first == c_last) {
            // Fast path: entire tile belongs to one high-degree column.
            uint64_t acc_lo = 0ull, acc_hi = 0ull;
            uint32_t k = k0 + tid;
            for (; k + 768u < k1; k += 1024u) {
                uint32_t r0 = __ldg(&d_csc_row_idx[k]);
                uint32_t r1 = __ldg(&d_csc_row_idx[k + 256u]);
                uint32_t r2 = __ldg(&d_csc_row_idx[k + 512u]);
                uint32_t r3 = __ldg(&d_csc_row_idx[k + 768u]);
                if (r0 < eq_len) { ulonglong2 e = __ldg(&eq_u2[r0]); acc_lo ^= e.x; acc_hi ^= e.y; }
                if (r1 < eq_len) { ulonglong2 e = __ldg(&eq_u2[r1]); acc_lo ^= e.x; acc_hi ^= e.y; }
                if (r2 < eq_len) { ulonglong2 e = __ldg(&eq_u2[r2]); acc_lo ^= e.x; acc_hi ^= e.y; }
                if (r3 < eq_len) { ulonglong2 e = __ldg(&eq_u2[r3]); acc_lo ^= e.x; acc_hi ^= e.y; }
            }
            for (; k < k1; k += 256u) {
                uint32_t r = __ldg(&d_csc_row_idx[k]);
                if (r < eq_len) {
                    ulonglong2 e = __ldg(&eq_u2[r]);
                    acc_lo ^= e.x;
                    acc_hi ^= e.y;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc_lo ^= __shfl_down_sync(0xffffffffu, acc_lo, off);
                acc_hi ^= __shfl_down_sync(0xffffffffu, acc_hi, off);
            }
            if (lane == 0u) {
                s_warp_lo[warp_id] = acc_lo;
                s_warp_hi[warp_id] = acc_hi;
            }
            __syncthreads();
            if (tid < 8u) {
                uint64_t wlo = s_warp_lo[tid];
                uint64_t whi = s_warp_hi[tid];
                wlo ^= __shfl_down_sync(0xffu, wlo, 4);
                whi ^= __shfl_down_sync(0xffu, whi, 4);
                wlo ^= __shfl_down_sync(0xffu, wlo, 2);
                whi ^= __shfl_down_sync(0xffu, whi, 2);
                wlo ^= __shfl_down_sync(0xffu, wlo, 1);
                whi ^= __shfl_down_sync(0xffu, whi, 1);
                if (tid == 0u) {
                    bool full_col = (__ldg(&d_csc_col_ptr[c_first]) == k0) &&
                                    (__ldg(&d_csc_col_ptr[c_first + 1u]) == k1);
                    lc_csc_emit_col(d_comb_out, c_first, wlo, whi, full_col);
                }
            }
            continue;
        }

        // Multi-column tile: partition [k0, k1) into 32-aligned warp sub-slices.
        const uint32_t block_nz = k1 - k0;
        const uint32_t warp_chunk = (((block_nz + 7u) >> 3) + 31u) & ~31u;
        const uint32_t wk0 = k0 + warp_id * warp_chunk;
        if (wk0 >= k1) continue;
        const uint32_t wk1 = (wk0 + warp_chunk < k1) ? (wk0 + warp_chunk) : k1;

        uint32_t wc_first = 0u, wc_last = 0u;
        if (lane == 0u) {
            wc_first = lc_csc_find_col(d_csc_col_ptr, c_first, c_last + 1u, wk0);
            wc_last = lc_csc_find_col(d_csc_col_ptr, wc_first, c_last + 1u, wk1 - 1u);
        }
        wc_first = __shfl_sync(0xffffffffu, wc_first, 0);
        wc_last = __shfl_sync(0xffffffffu, wc_last, 0);

        if (wc_first == wc_last) {
            uint64_t acc_lo = 0ull, acc_hi = 0ull;
            for (uint32_t k = wk0 + lane; k < wk1; k += 32u) {
                uint32_t r = __ldg(&d_csc_row_idx[k]);
                if (r < eq_len) {
                    ulonglong2 e = __ldg(&eq_u2[r]);
                    acc_lo ^= e.x;
                    acc_hi ^= e.y;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc_lo ^= __shfl_down_sync(0xffffffffu, acc_lo, off);
                acc_hi ^= __shfl_down_sync(0xffffffffu, acc_hi, off);
            }
            if (lane == 0u) {
                bool full_col = (__ldg(&d_csc_col_ptr[wc_first]) == wk0) &&
                                (__ldg(&d_csc_col_ptr[wc_first + 1u]) == wk1);
                lc_csc_emit_col(d_comb_out, wc_first, acc_lo, acc_hi, full_col);
            }
            continue;
        }

        // General warp sub-slice spanning [wc_first, wc_last] in 32-element coalesced steps.
        uint32_t carry_col = UINT32_MAX;
        uint64_t carry_lo = 0ull, carry_hi = 0ull;
        uint32_t cur_lo_col = wc_first;

        for (uint32_t base = wk0; base < wk1; base += 32u) {
            const uint32_t end = (base + 32u < wk1) ? (base + 32u) : wk1;
            const uint32_t cnt = end - base;

            uint32_t sc0 = 0u, sc1 = 0u;
            if (lane == 0u) {
                sc0 = lc_csc_find_col(d_csc_col_ptr, cur_lo_col, wc_last + 1u, base);
                sc1 = (cnt == 1u) ? sc0
                                  : lc_csc_find_col(d_csc_col_ptr, sc0, wc_last + 1u, end - 1u);
                cur_lo_col = sc1;
            }
            sc0 = __shfl_sync(0xffffffffu, sc0, 0);
            sc1 = __shfl_sync(0xffffffffu, sc1, 0);

            uint64_t v_lo = 0ull, v_hi = 0ull;
            if (lane < cnt) {
                uint32_t r = __ldg(&d_csc_row_idx[base + lane]);
                if (r < eq_len) {
                    ulonglong2 e = __ldg(&eq_u2[r]);
                    v_lo = e.x;
                    v_hi = e.y;
                }
            }

            if (sc0 == sc1) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v_lo ^= __shfl_down_sync(0xffffffffu, v_lo, off);
                    v_hi ^= __shfl_down_sync(0xffffffffu, v_hi, off);
                }
                if (lane == 0u) {
                    if (carry_col == sc0) {
                        carry_lo ^= v_lo;
                        carry_hi ^= v_hi;
                    } else {
                        if (carry_col != UINT32_MAX) {
                            bool interior = (carry_col != wc_first) && (carry_col != wc_last);
                            lc_csc_emit_col(d_comb_out, carry_col, carry_lo, carry_hi, interior);
                        }
                        carry_col = sc0;
                        carry_lo = v_lo;
                        carry_hi = v_hi;
                    }
                }
            } else {
                uint32_t my_col = (lane < cnt)
                    ? lc_csc_find_col(d_csc_col_ptr, sc0, sc1 + 1u, base + lane)
                    : UINT32_MAX;

                if (lane == 0u && carry_col != UINT32_MAX) {
                    if (carry_col == sc0) {
                        v_lo ^= carry_lo;
                        v_hi ^= carry_hi;
                    } else {
                        bool interior = (carry_col != wc_first) && (carry_col != wc_last);
                        lc_csc_emit_col(d_comb_out, carry_col, carry_lo, carry_hi, interior);
                    }
                    carry_col = UINT32_MAX;
                    carry_lo = 0ull;
                    carry_hi = 0ull;
                }

#pragma unroll
                for (int delta = 1; delta < 32; delta <<= 1) {
                    uint32_t prev_col = __shfl_up_sync(0xffffffffu, my_col, delta);
                    uint64_t prev_lo = __shfl_up_sync(0xffffffffu, v_lo, delta);
                    uint64_t prev_hi = __shfl_up_sync(0xffffffffu, v_hi, delta);
                    if ((int)lane >= delta && prev_col == my_col) {
                        v_lo ^= prev_lo;
                        v_hi ^= prev_hi;
                    }
                }

                uint32_t next_col = __shfl_down_sync(0xffffffffu, my_col, 1);
                bool has_more = (end < wk1);
                uint32_t tail_col = __shfl_sync(0xffffffffu, my_col, 31);
                uint64_t tail_lo = __shfl_sync(0xffffffffu, v_lo, 31);
                uint64_t tail_hi = __shfl_sync(0xffffffffu, v_hi, 31);
                if (has_more && lane == 0u) {
                    carry_col = tail_col;
                    carry_lo = tail_lo;
                    carry_hi = tail_hi;
                }

                bool is_seg_end = (lane < cnt) &&
                                  ((lane + 1u == cnt) ? !has_more : (next_col != my_col));
                if (is_seg_end) {
                    bool interior = (my_col != wc_first) && (my_col != wc_last);
                    lc_csc_emit_col(d_comb_out, my_col, v_lo, v_hi, interior);
                }
            }
        }

        if (lane == 0u && carry_col != UINT32_MAX) {
            bool interior = (carry_col != wc_first) && (carry_col != wc_last);
            lc_csc_emit_col(d_comb_out, carry_col, carry_lo, carry_hi, interior);
        }
    }
}

// Compute CSR comb vector on GPU (via atomicXor, zero extra CSC memory):
template <int Tag = 0>
__global__ void lc_comb_csr_kernel(
    const F128* __restrict__ d_eq_inner,
    uint32_t num_rows,
    uint32_t out_cols,
    const uint32_t* __restrict__ d_row_ptr,
    const uint32_t* __restrict__ d_col_idx,
    F128* __restrict__ d_comb_out)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t r = warp_id; r < num_rows; r += total_warps) {
        F128 er = d_eq_inner[r];
        if (er.lo == 0 && er.hi == 0) continue;
        uint32_t p0 = d_row_ptr[r];
        uint32_t p1 = d_row_ptr[r + 1];
        for (uint32_t k = p0 + lane; k < p1; k += 32u) {
            uint32_t c = d_col_idx[k];
            if (c < out_cols) {
                atomicXor((unsigned long long*)&d_comb_out[c].lo, er.lo);
                atomicXor((unsigned long long*)&d_comb_out[c].hi, er.hi);
            }
        }
    }
}

// Combine per-type `comb_a` and `comb_b` into union `comb_vec`:
// `comb_vec[off + i] = w_t * (alpha * comb_a[i] + comb_b[i])`
template <int Tag = 0>
__global__ void lc_combine_and_place_kernel(
    const F128* __restrict__ d_comb_a,
    const F128* __restrict__ d_comb_b,
    uint64_t len,
    F128 alpha,
    F128 w_t,
    uint64_t off,
    F128* __restrict__ d_comb_vec)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < len; i += stride) {
        F128 v = f128_add(ghash_mul_karatsuba(alpha, d_comb_a[i]), d_comb_b[i]);
        d_comb_vec[off + i] = ghash_mul_karatsuba(w_t, v);
    }
}

// Top-bit sumcheck round eval: `half = cur_len / 2`, pairs `(i, i + half)`.
template <int Tag = 0>
__global__ void lc_sumcheck_eval_kernel(
    const F128* __restrict__ d_c,
    const F128* __restrict__ d_z,
    uint64_t half,
    F128* __restrict__ d_e1,
    F128* __restrict__ d_einf)
{
    __shared__ F128 s1[8], si[8];
    F256 a1{}, ai{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < half; i += stride) {
        F128 c0 = d_c[i], c1 = d_c[i + half];
        F128 z0 = d_z[i], z1 = d_z[i + half];
        f256_xor(a1, mul_unreduced_karatsuba(c1, z1));
        f256_xor(ai, mul_unreduced_karatsuba(f128_add(c0, c1), f128_add(z0, z1)));
    }
    F128 r1 = zc_warp_xor_reduce(f256_reduce(a1));
    F128 ri = zc_warp_xor_reduce(f256_reduce(ai));
    int tx = threadIdx.x;
    int wid = tx >> 5;
    int lane = tx & 31;
    if (lane == 0) {
        s1[wid] = r1;
        si[wid] = ri;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        F128 v1 = (lane < nwarps) ? s1[lane] : F128{0, 0};
        F128 vi = (lane < nwarps) ? si[lane] : F128{0, 0};
        v1 = zc_warp_xor_reduce(v1);
        vi = zc_warp_xor_reduce(vi);
        if (lane == 0) {
            atomicXor((unsigned long long*)&d_e1->lo, v1.lo);
            atomicXor((unsigned long long*)&d_e1->hi, v1.hi);
            atomicXor((unsigned long long*)&d_einf->lo, vi.lo);
            atomicXor((unsigned long long*)&d_einf->hi, vi.hi);
        }
    }
}

// Top-bit bind both `(c, z)` and emit next round's `(e1, einf)` if `emit_next`!
template <int Tag = 0>
__global__ void lc_sumcheck_bind_and_eval_kernel(
    F128* __restrict__ d_c,
    F128* __restrict__ d_z,
    uint64_t quarter, // half_next = cur_len / 4
    F128 r,
    bool emit_next,
    F128* __restrict__ d_e1,
    F128* __restrict__ d_einf)
{
    __shared__ F128 s1[8], si[8];
    F256 a1{}, ai{};
    uint64_t half = quarter * 2ull;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < quarter; i += stride) {
        uint64_t j = i + quarter;
        F128 c0 = f128_add(d_c[i], ghash_mul_karatsuba(r, f128_add(d_c[i], d_c[i + half])));
        F128 z0 = f128_add(d_z[i], ghash_mul_karatsuba(r, f128_add(d_z[i], d_z[i + half])));
        F128 c1 = f128_add(d_c[j], ghash_mul_karatsuba(r, f128_add(d_c[j], d_c[j + half])));
        F128 z1 = f128_add(d_z[j], ghash_mul_karatsuba(r, f128_add(d_z[j], d_z[j + half])));
        d_c[i] = c0;
        d_z[i] = z0;
        d_c[j] = c1;
        d_z[j] = z1;
        if (emit_next) {
            f256_xor(a1, mul_unreduced_karatsuba(c1, z1));
            f256_xor(ai, mul_unreduced_karatsuba(f128_add(c0, c1), f128_add(z0, z1)));
        }
    }
    if (emit_next) {
        F128 r1 = zc_warp_xor_reduce(f256_reduce(a1));
        F128 ri = zc_warp_xor_reduce(f256_reduce(ai));
        int tx = threadIdx.x;
        int wid = tx >> 5;
        int lane = tx & 31;
        if (lane == 0) {
            s1[wid] = r1;
            si[wid] = ri;
        }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            F128 v1 = (lane < nwarps) ? s1[lane] : F128{0, 0};
            F128 vi = (lane < nwarps) ? si[lane] : F128{0, 0};
            v1 = zc_warp_xor_reduce(v1);
            vi = zc_warp_xor_reduce(vi);
            if (lane == 0) {
                atomicXor((unsigned long long*)&d_e1->lo, v1.lo);
                atomicXor((unsigned long long*)&d_e1->hi, v1.hi);
                atomicXor((unsigned long long*)&d_einf->lo, vi.lo);
                atomicXor((unsigned long long*)&d_einf->hi, vi.hi);
            }
        }
    }
}

template <int Tag = 0>
__global__ void lc_sumcheck_bind_top_kernel(
    F128* __restrict__ d_v,
    uint64_t half,
    F128 r)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < half; i += stride) {
        F128 v0 = d_v[i];
        d_v[i] = f128_add(v0, ghash_mul_karatsuba(r, f128_add(v0, d_v[i + half])));
    }
}

// Build quirky eq table `eq_in[(j << 6) | s] = z_skip_w[s] * eq_rest[j]` directly on GPU.
template <int Tag = 0>
__global__ void lc_mul_skip_eq_kernel(
    const F128* __restrict__ d_z_skip_w, // len 64
    const F128* __restrict__ d_eq_rest,  // len 1 << inner
    uint64_t comb_len,                   // 64 << inner
    F128* __restrict__ d_eq_in)
{
    __shared__ F128 s_zw[64];
    if (threadIdx.x < 64u) {
        s_zw[threadIdx.x] = d_z_skip_w[threadIdx.x];
    }
    __syncthreads();
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = tid; idx < comb_len; idx += stride) {
        d_eq_in[idx] = ghash_mul_karatsuba(s_zw[idx & 63ull], d_eq_rest[idx >> 6]);
    }
}

// Step 10 GPU reduction:
//   va = sum_j eq_rr[j] * sum_{s=0..63} z_partial[s] * comb_a[j*64 + s]
//   vb = sum_j eq_rr[j] * sum_{s=0..63} z_partial[s] * comb_b[j*64 + s]
// Bit-identical to host loop over GF(2^128) (exact finite-field distributivity & XOR).
template <int Tag = 0>
__global__ void lc_matrix_eval_table_kernel(
    const F128* __restrict__ d_eq_rr,     // len 1 << inner
    const F128* __restrict__ d_z_partial, // len 64
    const F128* __restrict__ d_ca,        // len comb_len
    const F128* __restrict__ d_cb,        // len comb_len
    uint64_t comb_len,
    F128* __restrict__ d_out_va,
    F128* __restrict__ d_out_vb)
{
    __shared__ F128 s_zp[64];
    __shared__ F128 sa[8], sb[8];
    if (threadIdx.x < 64u) {
        s_zp[threadIdx.x] = d_z_partial[threadIdx.x];
    }
    __syncthreads();

    F256 aa{}, ab{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = tid; idx < comb_len; idx += stride) {
        F128 w = ghash_mul_karatsuba(d_eq_rr[idx >> 6], s_zp[idx & 63ull]);
        f256_xor(aa, mul_unreduced_karatsuba(w, d_ca[idx]));
        f256_xor(ab, mul_unreduced_karatsuba(w, d_cb[idx]));
    }
    F128 ra = zc_warp_xor_reduce(f256_reduce(aa));
    F128 rb = zc_warp_xor_reduce(f256_reduce(ab));
    int tx = threadIdx.x;
    int wid = tx >> 5;
    int lane = tx & 31;
    if (lane == 0) {
        sa[wid] = ra;
        sb[wid] = rb;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        F128 va = (lane < nwarps) ? sa[lane] : F128{0, 0};
        F128 vb = (lane < nwarps) ? sb[lane] : F128{0, 0};
        va = zc_warp_xor_reduce(va);
        vb = zc_warp_xor_reduce(vb);
        if (lane == 0) {
            atomicXor((unsigned long long*)&d_out_va->lo, va.lo);
            atomicXor((unsigned long long*)&d_out_va->hi, va.hi);
            atomicXor((unsigned long long*)&d_out_vb->lo, vb.lo);
            atomicXor((unsigned long long*)&d_out_vb->hi, vb.hi);
        }
    }
}

// Step 11 GPU reduction: `s_hat_v_ab[b] = sum_{k=0..n_blocks-1} eq_tail[k] * z_vec_pre[k*128 + b]`
// Launch with blockDim.x = 128 (threadIdx.x = b in 0..127).
template <int Tag = 0>
__global__ void lc_s_hat_v_ab_kernel(
    const F128* __restrict__ d_eq_tail,   // len n_blocks
    const F128* __restrict__ d_z_vec_pre, // len n_blocks * 128
    uint64_t n_blocks,
    F128* __restrict__ d_s_hat_out)       // len 128 (zero-initialized)
{
    uint32_t b = threadIdx.x;
    if (b >= 128u) return;
    F256 acc{};
    for (uint64_t k = (uint64_t)blockIdx.x; k < n_blocks; k += (uint64_t)gridDim.x) {
        f256_xor(acc, mul_unreduced_karatsuba(d_eq_tail[k], d_z_vec_pre[(k << 7) + b]));
    }
    F128 r = f256_reduce(acc);
    if (gridDim.x == 1u) {
        d_s_hat_out[b] = r;
    } else {
        atomicXor((unsigned long long*)&d_s_hat_out[b].lo, r.lo);
        atomicXor((unsigned long long*)&d_s_hat_out[b].hi, r.hi);
    }
}

// ---- Bitbank Fold Helper (Host/GPU) ----------------------------------------

inline int union_bitbank_fold_from_dense_q_gpu(
    const F128* d_q,
    const std::vector<UnionTableDevice>& tables,
    uint32_t nu,
    uint32_t m_bool,
    const F128* x_outer, // len nu
    F128* d_z_vec_out,   // device buffer len 1 << (m_bool - nu)
    const fast_affine::FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    uint32_t col_vars = m_bool - nu;
    uint64_t z_len = 1ull << col_vars;
    UNION_CUDA_TRY(cudaMemsetAsync(d_z_vec_out, 0, z_len * sizeof(F128), stream));

    DevBuf<F128> d_eq_outer(alloc);
    if (int rc = d_eq_outer.allocate(alloc, 1ull << nu)) return rc;
    if (int rc = fast_affine::fa_build_eq_device(d_eq_outer.ptr, x_outer, (int)nu, stream)) return rc;

    for (const auto& t : tables) {
        if (t.n_t == 0 || t.used_cols == 0) continue;
        uint64_t z_vec_off = (t.padded_word_start >> nu) << 7;
        uint32_t num_tiles = (uint32_t)((t.n_t + 127ull) >> 7);
        uint32_t max_bpc = (t.used_cols < 16u) ? 64u : 32u;
        uint32_t blocks_per_col = std::min<uint32_t>(
            std::max<uint32_t>(1u, num_tiles / 8u), max_bpc);
        if (blocks_per_col > num_tiles) blocks_per_col = std::max<uint32_t>(1u, num_tiles);
        dim3 grid(t.used_cols, blocks_per_col);
        lc_bitbank_fold_col_kernel<0><<<grid, 128, 0, stream>>>(
            d_q, d_eq_outer.ptr, t.dense_word_start, t.n_t,
            t.used_cols, t.useful_bits, blocks_per_col, z_vec_off, d_z_vec_out);
    }
    UNION_CUDA_TRY(cudaGetLastError());
    return 0;
}

// ---- Lincheck Outputs & Prover ---------------------------------------------

struct LincheckProofOut {
    std::vector<std::pair<F128, F128>> rounds;
    std::vector<F128> z_partial;
    std::vector<std::pair<F128, F128>> matrix_evals;
    std::vector<uint64_t> grinding_nonces;
};

struct LincheckClaimOut {
    F128 r_inner_skip{0, 0};
    std::vector<F128> r_inner_rest;
    F128 w{0, 0};
};

inline int prove_lincheck_union_gpu(
    const F128* d_q,
    const std::vector<UnionTableDevice>& tables,
    uint32_t nu,
    uint32_t m_bool,
    F128 zc_z_skip,
    const F128* x_inner_rest_ab, // length m_bool - nu - 6
    const F128* x_outer_ab,      // length nu
    const LcGrindingSchedule& grinding,
    Blake3Challenger& challenger,
    LincheckProofOut& out_proof,
    LincheckClaimOut& out_claim,
    std::vector<F128>& out_z_vec_pre,
    std::vector<F128>& out_s_hat_v_ab,
    const fast_affine::FastAffineAlloc& alloc,
    fast_affine::FastAffinePowState* pow_state,
    cudaStream_t stream)
{
    const uint32_t K_SKIP = 6;
    uint32_t col_vars = m_bool - nu;
    uint32_t inner_rest_len = col_vars - K_SKIP;
    uint64_t n_cols_union = 1ull << col_vars;
    size_t num_tables = tables.size();

    out_proof = LincheckProofOut{};
    out_claim = LincheckClaimOut{};

    auto grind_or_sample = [&](uint32_t bits, F128& out_v) -> int {
        if (bits != 0) {
            uint64_t nonce = 0;
            int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128(
                challenger, bits, nonce, out_v, pow_state, stream);
            if (rc) return rc;
            out_proof.grinding_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = challenger.sample_f128();
            out_v = F128{s.lo, s.hi};
        }
        return 0;
    };

    challenger.observe_label("flock-lincheck-v0");

    // 1. Sample alpha
    F128 alpha{};
    if (int rc = grind_or_sample(grinding.alpha_bits, alpha)) return rc;

    // 2. Per-type (comb_a_t, comb_b_t) kept resident on GPU in compact `d_ca_all`/`d_cb_all`
    //    buffers (eliminating 50 synchronous pageable D2H transfers and scalar CPU Step 10!).
    // Match SkipPoint::Phi8(z_skip).weights(k_skip) -> lagrange_weights_naive over S = {phi8(0..63)}!
    auto z_skip_weights = lagrange_weights_s_host(K_SKIP, zc_z_skip);
    size_t n_skip = 1ull << K_SKIP;

    DevBuf<F128> d_comb_vec(alloc), d_z_vec(alloc), d_z_vec_pre(alloc);
    if (int rc = d_comb_vec.allocate(alloc, n_cols_union)) return rc;
    if (int rc = d_z_vec.allocate(alloc, n_cols_union)) return rc;
    if (int rc = d_z_vec_pre.allocate(alloc, n_cols_union)) return rc;
    UNION_CUDA_TRY(cudaMemsetAsync(d_comb_vec.ptr, 0, n_cols_union * sizeof(F128), stream));

    std::vector<uint64_t> table_comb_off(num_tables, 0ull);
    uint64_t sum_comb_len = 0;
    uint64_t max_comb_len = 0;
    for (size_t t = 0; t < num_tables; t++) {
        uint64_t cl = 1ull << tables[t].k_log;
        table_comb_off[t] = sum_comb_len;
        sum_comb_len += cl;
        if (cl > max_comb_len) max_comb_len = cl;
    }
    DevBuf<F128> d_ca_all(alloc), d_cb_all(alloc);
    DevBuf<F128> d_eq_in(alloc), d_eq_rest(alloc), d_z_skip_w(alloc);
    if (sum_comb_len > 0) {
        if (int rc = d_ca_all.allocate(alloc, sum_comb_len)) return rc;
        if (int rc = d_cb_all.allocate(alloc, sum_comb_len)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(d_ca_all.ptr, 0, sum_comb_len * sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_cb_all.ptr, 0, sum_comb_len * sizeof(F128), stream));
    }
    const uint32_t sm_count = lc_cached_sm_count();
    auto launch_csc_comb = [&](uint64_t comb_len, uint32_t raw_cols, uint64_t nnz_hint,
                               const uint32_t* d_col_ptr, const uint32_t* d_row_idx,
                               F128* d_out) {
        uint32_t ncols = std::min<uint32_t>(raw_cols, (uint32_t)comb_len);
        if (ncols == 0u || nnz_hint == 0ull) return;
        uint64_t target_blocks = std::max<uint64_t>(1ull, (uint64_t)sm_count * 4ull);
        uint64_t tile_nz = (nnz_hint + target_blocks - 1ull) / target_blocks;
        tile_nz = ((tile_nz + 255ull) / 256ull) * 256ull;
        if (tile_nz < 512ull) tile_nz = 512ull;
        if (tile_nz > 4096ull) tile_nz = 4096ull;
        unsigned grid = (unsigned)std::min<uint64_t>((nnz_hint + tile_nz - 1ull) / tile_nz, 65535ull);
        if (grid == 0u) grid = 1u;
        lc_comb_csc_kernel<0><<<grid, 256, 0, stream>>>(
            d_eq_in.ptr, (uint32_t)comb_len, ncols,
            d_col_ptr, d_row_idx, (uint32_t)tile_nz, d_out);
    };
    if (max_comb_len > 0) {
        if (int rc = d_eq_in.allocate(alloc, max_comb_len)) return rc;
        if (int rc = d_eq_rest.allocate(alloc, std::max<uint64_t>(1ull, max_comb_len >> K_SKIP))) return rc;
        if (int rc = d_z_skip_w.allocate(alloc, n_skip)) return rc;
        UNION_CUDA_TRY(cudaMemcpyAsync(
            d_z_skip_w.ptr, z_skip_weights.data(), n_skip * sizeof(F128),
            cudaMemcpyHostToDevice, stream));
    }
    uint32_t last_built_inner = UINT32_MAX;

    for (size_t t = 0; t < num_tables; t++) {
        const auto& tb = tables[t];
        uint32_t inner = tb.k_log - K_SKIP;
        uint64_t comb_len = 1ull << tb.k_log;
        F128* d_ca_t = d_ca_all.ptr + table_comb_off[t];
        F128* d_cb_t = d_cb_all.ptr + table_comb_off[t];

        if (inner != last_built_inner) {
            if (inner == 0u) {
                UNION_CUDA_TRY(cudaMemcpyAsync(
                    d_eq_in.ptr, d_z_skip_w.ptr, n_skip * sizeof(F128),
                    cudaMemcpyDeviceToDevice, stream));
            } else {
                if (int rc = fast_affine::fa_build_eq_device(
                        d_eq_rest.ptr, x_inner_rest_ab, (int)inner, stream)) {
                    return rc;
                }
                unsigned eq_grid = (unsigned)std::min<uint64_t>((comb_len + 255ull) / 256ull, 8192ull);
                if (eq_grid == 0) eq_grid = 1;
                lc_mul_skip_eq_kernel<0><<<eq_grid, 256, 0, stream>>>(
                    d_z_skip_w.ptr, d_eq_rest.ptr, comb_len, d_eq_in.ptr);
            }
            last_built_inner = inner;
        }

        if (tb.d_a_csc_col_ptr && tb.d_a_csc_row_idx) {
            launch_csc_comb(comb_len, tb.a_num_cols, tb.a_nnz,
                            tb.d_a_csc_col_ptr, tb.d_a_csc_row_idx, d_ca_t);
        } else {
            unsigned grid = std::min<unsigned>((tb.a_num_rows + 7u) / 8u, 8192u);
            if (grid == 0) grid = 1;
            lc_comb_csr_kernel<0><<<grid, 256, 0, stream>>>(
                d_eq_in.ptr, tb.a_num_rows, (uint32_t)comb_len,
                tb.d_a_row_ptr, tb.d_a_col_idx, d_ca_t);
        }

        if (tb.d_b_csc_col_ptr && tb.d_b_csc_row_idx) {
            launch_csc_comb(comb_len, tb.b_num_cols, tb.b_nnz,
                            tb.d_b_csc_col_ptr, tb.d_b_csc_row_idx, d_cb_t);
        } else {
            unsigned grid = std::min<unsigned>((tb.b_num_rows + 7u) / 8u, 8192u);
            if (grid == 0) grid = 1;
            lc_comb_csr_kernel<0><<<grid, 256, 0, stream>>>(
                d_eq_in.ptr, tb.b_num_rows, (uint32_t)comb_len,
                tb.d_b_row_ptr, tb.d_b_col_idx, d_cb_t);
        }

        bool single = (num_tables == 1 && tb.k_log == col_vars);
        F128 w_t = single ? f128_one()
                          : eq_prefix_weight_host(x_inner_rest_ab + inner,
                                                  inner_rest_len - inner, tb.slot_prefix);
        uint64_t off = single ? 0ull : ((tb.padded_word_start >> nu) << 7);
        unsigned grid = (unsigned)std::min<uint64_t>((comb_len + 255ull) / 256ull, 65535ull);
        if (grid == 0) grid = 1;
        lc_combine_and_place_kernel<0><<<grid, 256, 0, stream>>>(
            d_ca_t, d_cb_t, comb_len, alpha, w_t, off, d_comb_vec.ptr);
    }
    d_eq_in.reset();
    d_eq_rest.reset();
    d_z_skip_w.reset();

    // 2b. Const-wire pins (per table in slot order, batched into 1 kernel launch)
    {
        std::vector<uint64_t> pin_offs;
        std::vector<F128> pin_betas;
        for (size_t t = 0; t < num_tables; t++) {
            if (tables[t].const_pin_col >= 0) {
                F128 beta{};
                if (int rc = grind_or_sample(grinding.beta_bits, beta)) return rc;
                uint64_t off = ((tables[t].padded_word_start >> nu) << 7) + (uint64_t)tables[t].const_pin_col;
                pin_offs.push_back(off);
                pin_betas.push_back(beta);
            }
        }
        if (!pin_offs.empty()) {
            DevBuf<uint64_t> d_po(alloc);
            DevBuf<F128> d_pb(alloc);
            if (int rc = d_po.allocate(alloc, pin_offs.size())) return rc;
            if (int rc = d_pb.allocate(alloc, pin_betas.size())) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_po.ptr, pin_offs.data(), pin_offs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_pb.ptr, pin_betas.data(), pin_betas.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
            unsigned pgrid = (unsigned)((pin_offs.size() + 63) / 64);
            lc_add_const_pins_kernel<0><<<pgrid, 64, 0, stream>>>(
                d_po.ptr, d_pb.ptr, (uint32_t)pin_offs.size(), d_comb_vec.ptr);
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }
    }

    // 3. Bitbank fold from dense d_q -> d_z_vec, keeping a fast device-to-device snapshot
    //    `d_z_vec_pre` for Step 11 on GPU (eliminates 32 MiB synchronous pageable D2H!).
    if (int rc = union_bitbank_fold_from_dense_q_gpu(
            d_q, tables, nu, m_bool, x_outer_ab, d_z_vec.ptr, alloc, stream)) {
        return rc;
    }
    UNION_CUDA_TRY(cudaMemcpyAsync(
        d_z_vec_pre.ptr, d_z_vec.ptr, n_cols_union * sizeof(F128),
        cudaMemcpyDeviceToDevice, stream));
    out_z_vec_pre.clear();

    // 4-5. Top-bit product sumcheck over inner_rest_len rounds
    std::vector<F128> r_rounds;
    r_rounds.reserve(inner_rest_len);
    if (inner_rest_len == 0) {
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
    } else {
        DevBuf<F128> d_e1(alloc), d_einf(alloc);
        if (int rc = d_e1.allocate(alloc, 1)) return rc;
        if (int rc = d_einf.allocate(alloc, 1)) return rc;

        uint64_t cur_len = n_cols_union;
        F128 e1{}, einf{};
        UNION_CUDA_TRY(cudaMemsetAsync(d_e1.ptr, 0, sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemsetAsync(d_einf.ptr, 0, sizeof(F128), stream));
        unsigned grid0 = (unsigned)std::min<uint64_t>((cur_len / 2ull + 255ull) / 256ull, 8192ull);
        if (grid0 == 0) grid0 = 1;
        lc_sumcheck_eval_kernel<0><<<grid0, 256, 0, stream>>>(
            d_comb_vec.ptr, d_z_vec.ptr, cur_len / 2ull, d_e1.ptr, d_einf.ptr);
        UNION_CUDA_TRY(cudaMemcpyAsync(&e1, d_e1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(&einf, d_einf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

        bool lc_on_host = false;
        std::vector<F128> h_comb, h_z;
        for (uint32_t round = 0; round < inner_rest_len; round++) {
            challenger.observe_f128(blake3_ch::ChF128{e1.lo, e1.hi});
            challenger.observe_f128(blake3_ch::ChF128{einf.lo, einf.hi});
            F128 rr{};
            if (int rc = grind_or_sample(grinding.round_bits, rr)) return rc;
            out_proof.rounds.push_back({e1, einf});
            r_rounds.push_back(rr);

            if (!lc_on_host && cur_len <= 32768ull) {
                h_comb.resize(cur_len);
                h_z.resize(cur_len);
                UNION_CUDA_TRY(cudaMemcpyAsync(h_comb.data(), d_comb_vec.ptr, cur_len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(h_z.data(), d_z_vec.ptr, cur_len * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                lc_on_host = true;
            }

            if (lc_on_host) {
                uint64_t half = cur_len >> 1;
                if (round + 1 < inner_rest_len && cur_len >= 4ull) {
                    uint64_t q = cur_len >> 2;
                    F128 s1{0, 0}, si{0, 0};
                    for (uint64_t i = 0; i < q; i++) {
                        uint64_t j = i + q;
                        F128 c0 = f128_add_hd(h_comb[i], fast_affine::fa_mul_host(rr, f128_add_hd(h_comb[i], h_comb[i + half])));
                        F128 z0 = f128_add_hd(h_z[i], fast_affine::fa_mul_host(rr, f128_add_hd(h_z[i], h_z[i + half])));
                        F128 c1 = f128_add_hd(h_comb[j], fast_affine::fa_mul_host(rr, f128_add_hd(h_comb[j], h_comb[j + half])));
                        F128 z1 = f128_add_hd(h_z[j], fast_affine::fa_mul_host(rr, f128_add_hd(h_z[j], h_z[j + half])));
                        h_comb[i] = c0;
                        h_z[i] = z0;
                        h_comb[j] = c1;
                        h_z[j] = z1;
                        s1 = f128_add_hd(s1, fast_affine::fa_mul_host(c1, z1));
                        si = f128_add_hd(si, fast_affine::fa_mul_host(f128_add_hd(c0, c1), f128_add_hd(z0, z1)));
                    }
                    cur_len = half;
                    e1 = s1;
                    einf = si;
                } else {
                    for (uint64_t i = 0; i < half; i++) {
                        h_z[i] = f128_add_hd(h_z[i], fast_affine::fa_mul_host(rr, f128_add_hd(h_z[i], h_z[i + half])));
                    }
                    cur_len = half;
                }
            } else if (round + 1 < inner_rest_len) {
                uint64_t quarter = cur_len / 4ull;
                UNION_CUDA_TRY(cudaMemsetAsync(d_e1.ptr, 0, sizeof(F128), stream));
                UNION_CUDA_TRY(cudaMemsetAsync(d_einf.ptr, 0, sizeof(F128), stream));
                unsigned mg = (unsigned)std::min<uint64_t>((quarter + 255ull) / 256ull, 8192ull);
                if (mg == 0) mg = 1;
                lc_sumcheck_bind_and_eval_kernel<0><<<mg, 256, 0, stream>>>(
                    d_comb_vec.ptr, d_z_vec.ptr, quarter, rr, true, d_e1.ptr, d_einf.ptr);
                UNION_CUDA_TRY(cudaMemcpyAsync(&e1, d_e1.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(&einf, d_einf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                cur_len >>= 1;
            } else {
                uint64_t half = cur_len / 2ull;
                unsigned mg = (unsigned)std::min<uint64_t>((half + 255ull) / 256ull, 8192ull);
                if (mg == 0) mg = 1;
                lc_sumcheck_bind_top_kernel<0><<<mg, 256, 0, stream>>>(d_z_vec.ptr, half, rr);
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                cur_len >>= 1;
            }
        }
        if (lc_on_host) {
            size_t n_skip_copy = std::min<size_t>(1ull << K_SKIP, cur_len);
            out_proof.z_partial.assign(h_z.begin(), h_z.begin() + n_skip_copy);
        }
    }

    // 6. z_partial (len 64)
    if (out_proof.z_partial.size() != n_skip) {
        out_proof.z_partial.resize(n_skip);
        UNION_CUDA_TRY(cudaMemcpyAsync(out_proof.z_partial.data(), d_z_vec.ptr, n_skip * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
    }
    d_comb_vec.reset();
    d_z_vec.reset();

    {
        std::vector<blake3_ch::ChF128> ch_zp(n_skip);
        for (size_t i = 0; i < n_skip; i++) {
            ch_zp[i] = blake3_ch::ChF128{out_proof.z_partial[i].lo, out_proof.z_partial[i].hi};
        }
        challenger.observe_f128_slice(ch_zp.data(), n_skip);
    }

    // 7. Fresh r_inner_skip
    F128 r_inner_skip{};
    if (int rc = grind_or_sample(grinding.skip_bits, r_inner_skip)) return rc;
    out_claim.r_inner_skip = r_inner_skip;

    // 8. w = <lambda_S(r_inner_skip), z_partial> (SkipPoint::Phi8.weights uses S = {phi8(0..63)})
    auto lambda_w = lagrange_weights_s_host(K_SKIP, r_inner_skip);
    F128 w_val{0, 0};
    for (size_t i = 0; i < n_skip; i++) {
        w_val = f128_add_hd(w_val, fast_affine::fa_mul_host(lambda_w[i], out_proof.z_partial[i]));
    }
    out_claim.w = w_val;

    // 9. Reverse r_rounds -> LSB-first r_inner_rest
    std::reverse(r_rounds.begin(), r_rounds.end());
    out_claim.r_inner_rest = std::move(r_rounds);

    // 10. Matrix evals per boolean table + 11. s_hat_v_ab — BOTH fused on GPU (< 0.3 ms total)!
    out_proof.matrix_evals.resize(num_tables);
    out_s_hat_v_ab.assign(128, F128{0, 0});
    {
        DevBuf<F128> d_zp(alloc), d_mat_evals(alloc), d_eq_rr(alloc), d_s_hat(alloc), d_eq_tail(alloc);
        if (int rc = d_zp.allocate(alloc, n_skip)) return rc;
        if (int rc = d_mat_evals.allocate(alloc, std::max<size_t>(1, num_tables) * 2ull)) return rc;
        if (int rc = d_eq_rr.allocate(alloc, std::max<uint64_t>(1ull, max_comb_len >> K_SKIP))) return rc;
        if (int rc = d_s_hat.allocate(alloc, 128)) return rc;

        UNION_CUDA_TRY(cudaMemcpyAsync(
            d_zp.ptr, out_proof.z_partial.data(), n_skip * sizeof(F128),
            cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemsetAsync(
            d_mat_evals.ptr, 0, std::max<size_t>(1, num_tables) * 2ull * sizeof(F128), stream));

        const F128 one_v = f128_one();
        uint32_t last_rr_inner = UINT32_MAX;
        for (size_t t = 0; t < num_tables; t++) {
            uint32_t inner = tables[t].k_log - K_SKIP;
            uint64_t comb_len = 1ull << tables[t].k_log;
            if (inner != last_rr_inner) {
                if (inner == 0u) {
                    UNION_CUDA_TRY(cudaMemcpyAsync(
                        d_eq_rr.ptr, &one_v, sizeof(F128), cudaMemcpyHostToDevice, stream));
                } else {
                    if (int rc = fast_affine::fa_build_eq_device(
                            d_eq_rr.ptr, out_claim.r_inner_rest.data(), (int)inner, stream)) {
                        return rc;
                    }
                }
                last_rr_inner = inner;
            }
            unsigned grid = (unsigned)std::min<uint64_t>((comb_len + 255ull) / 256ull, 2048ull);
            if (grid == 0) grid = 1;
            lc_matrix_eval_table_kernel<0><<<grid, 256, 0, stream>>>(
                d_eq_rr.ptr, d_zp.ptr,
                d_ca_all.ptr + table_comb_off[t],
                d_cb_all.ptr + table_comb_off[t],
                comb_len,
                d_mat_evals.ptr + 2ull * t,
                d_mat_evals.ptr + 2ull * t + 1ull);
        }

        if (out_claim.r_inner_rest.size() <= 1) {
            UNION_CUDA_TRY(cudaMemcpyAsync(
                d_s_hat.ptr, d_z_vec_pre.ptr, 128ull * sizeof(F128),
                cudaMemcpyDeviceToDevice, stream));
        } else {
            uint32_t tail_len = (uint32_t)(out_claim.r_inner_rest.size() - 1);
            uint64_t n_blocks = 1ull << tail_len;
            if (int rc = d_eq_tail.allocate(alloc, n_blocks)) return rc;
            if (int rc = fast_affine::fa_build_eq_device(
                    d_eq_tail.ptr, out_claim.r_inner_rest.data() + 1, (int)tail_len, stream)) {
                return rc;
            }
            unsigned sgrid = (unsigned)std::min<uint64_t>(n_blocks, 512ull);
            if (sgrid == 0) sgrid = 1;
            if (sgrid > 1u) {
                UNION_CUDA_TRY(cudaMemsetAsync(d_s_hat.ptr, 0, 128ull * sizeof(F128), stream));
            }
            lc_s_hat_v_ab_kernel<0><<<sgrid, 128, 0, stream>>>(
                d_eq_tail.ptr, d_z_vec_pre.ptr, n_blocks, d_s_hat.ptr);
        }

        std::vector<F128> h_mat_evals(num_tables * 2ull);
        if (num_tables > 0) {
            UNION_CUDA_TRY(cudaMemcpyAsync(
                h_mat_evals.data(), d_mat_evals.ptr,
                num_tables * 2ull * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        }
        UNION_CUDA_TRY(cudaMemcpyAsync(
            out_s_hat_v_ab.data(), d_s_hat.ptr, 128ull * sizeof(F128),
            cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        for (size_t t = 0; t < num_tables; t++) {
            out_proof.matrix_evals[t] = {h_mat_evals[2ull * t], h_mat_evals[2ull * t + 1ull]};
        }
    }
    d_ca_all.reset();
    d_cb_all.reset();
    d_z_vec_pre.reset();

    return 0;
}

} // namespace flock_union
