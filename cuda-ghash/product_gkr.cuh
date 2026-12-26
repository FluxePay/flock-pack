// Union Circuit Wiring Product-GKR Prover on GPU (M3: cuda-ghash/product_gkr.cuh)
//
// Exact GPU port matching:
//   * crates/flock-core/src/circuit.rs (`prove_wiring_from_dense_with_grinding`, `prove_wiring_impl`)
//   * crates/flock-core/src/product_gkr.rs (`prove_batched_grouped`, `BatchedGrinding`, `GVec`)
//
// Peak VRAM optimization for mu=29 within 32 GiB:
//   * Never materializes full V_mu leaves (`lhs_buf`, `rhs_buf`) in VRAM!
//   * Builds V_{mu-1} (LHS + RHS) directly on the fly from resident `d_q` + `d_public` + `d_sigma`.
//   * Pops and frees V_0 .. V_{mu-1} layer-by-layer during layers k = 0 .. mu-2.
//   * At final layer k = mu-1, streams V_mu leaves on the fly for Round 0 message and
//     Round 0 fold into `cur[0..3]`.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "blake3_challenger.hpp"
#include "f128.cuh"
#include "fast_affine_pcs.cuh"
#include "ntt_host.hpp"
#include "union_ffi.h"
#include "zerocheck_union.cuh"

namespace flock_union {

// ---- Grinding schedule matching BatchedGrinding & challenger targets -------

inline uint64_t pow_target_for_bits_u64(uint32_t bits) {
    if (bits == 0) return UINT64_MAX;
    if (bits >= 64) return 1ull;
    return 1ull << (64u - bits);
}

inline uint64_t grinding_target_for_degree_u64(uint64_t degree) {
    if (degree == 0) return UINT64_MAX;
    return UINT64_MAX / degree;
}

struct GkrGrindingSchedule {
    uint32_t fingerprint_bits = 0;
    uint32_t lambda_bits = 0;
    uint32_t round_bits = 0;
    uint32_t close_bits = 0;

    static GkrGrindingSchedule from_cfg(const FlockGrindingConfig& g) {
        GkrGrindingSchedule s;
        bool on = (g.zc_enabled != 0) || (g.gkr_fingerprint_bits > 0) ||
                  (g.gkr_lambda_bits > 0) || (g.gkr_round_bits > 0) || (g.gkr_close_bits > 0);
        if (!on) return s;
        s.fingerprint_bits = (g.gkr_fingerprint_bits > 0) ? g.gkr_fingerprint_bits : 1u;
        s.lambda_bits = (g.gkr_lambda_bits > 0) ? g.gkr_lambda_bits : 1u;
        s.round_bits = (g.gkr_round_bits > 0) ? g.gkr_round_bits : 2u;
        s.close_bits = (g.gkr_close_bits > 0) ? g.gkr_close_bits : 1u;
        return s;
    }

    uint64_t fingerprint_target_for(uint64_t live_entries) const {
        if (fingerprint_bits == 0) return UINT64_MAX;
        uint64_t t1 = pow_target_for_bits_u64(fingerprint_bits);
        uint64_t deg = (live_entries > 0) ? (live_entries - 1ull) : 0ull;
        uint64_t t2 = grinding_target_for_degree_u64(deg);
        return std::min(t1, t2);
    }
};

// ---- Device Slot Descriptor for GKR Leaf Evaluation ------------------------

struct GkrSlotDevice {
    uint8_t kind = FLOCK_CELL_PAD;
    uint32_t ty_or_pub_idx = 0;
    uint64_t live_count = 0;
    uint64_t dense_q_base = 0;
};

// Compact Grouped Layer on GPU (mirrors product_gkr.rs::GVec)
struct GVecGpu {
    DevBuf<F128> d_buf;
    std::vector<uint64_t> lens;
    std::vector<uint64_t> offsets;
    uint64_t rows = 0;
    uint64_t total = 0;

    void reset() {
        d_buf.reset();
        lens.clear();
        offsets.clear();
        rows = 0;
        total = 0;
    }
};

struct GViewGpu {
    const F128* d_buf = nullptr;
    std::vector<uint64_t> lens;
    std::vector<uint64_t> offsets; // relative to d_buf (offsets[0] == 0)
    uint64_t rows = 0;
    uint64_t total = 0;
};

inline std::vector<uint64_t> prefix_offsets_u64(const std::vector<uint64_t>& lens) {
    std::vector<uint64_t> offs(lens.size() + 1, 0ull);
    for (size_t i = 0; i < lens.size(); i++) offs[i + 1] = offs[i] + lens[i];
    return offs;
}

// Split GVecGpu into two halves (zero-copy view slices into d_buf)
inline void gvec_split_views(const GVecGpu& gv, GViewGpu& v0, GViewGpu& v1) {
    if (gv.lens.size() >= 2) {
        size_t gh = gv.lens.size() / 2;
        uint64_t mid = gv.offsets[gh];
        v0.d_buf = gv.d_buf.ptr;
        v0.lens.assign(gv.lens.begin(), gv.lens.begin() + gh);
        v0.offsets.assign(gv.offsets.begin(), gv.offsets.begin() + gh + 1);
        v0.rows = gv.rows;
        v0.total = mid;

        v1.d_buf = gv.d_buf.ptr ? (gv.d_buf.ptr + mid) : nullptr;
        v1.lens.assign(gv.lens.begin() + gh, gv.lens.end());
        v1.offsets.resize(gv.lens.size() - gh + 1);
        for (size_t i = 0; i < v1.offsets.size(); i++) {
            v1.offsets[i] = gv.offsets[gh + i] - mid;
        }
        v1.rows = gv.rows;
        v1.total = gv.total - mid;
    } else {
        uint64_t h = gv.rows / 2ull;
        uint64_t len = gv.lens[0];
        uint64_t lo_len = std::min<uint64_t>(len, h);
        uint64_t hi_len = std::min<uint64_t>((len > h) ? (len - h) : 0ull, h);
        v0.d_buf = gv.d_buf.ptr;
        v0.lens = {lo_len};
        v0.offsets = {0ull, lo_len};
        v0.rows = h;
        v0.total = lo_len;

        v1.d_buf = gv.d_buf.ptr ? (gv.d_buf.ptr + lo_len) : nullptr;
        v1.lens = {hi_len};
        v1.offsets = {0ull, hi_len};
        v1.rows = h;
        v1.total = hi_len;
    }
}

// Device helper: read witness word w(gkr_slot, r) for cell x = (g << nu) + r
__device__ __forceinline__ F128 gkr_read_w(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t gkr_slot,
    uint64_t r)
{
    const GkrSlotDevice sl = d_gkr_slots[gkr_slot];
    if (r >= sl.live_count) return F128{0, 0};
    if (sl.kind == FLOCK_CELL_GATE) {
        return d_q[sl.dense_q_base + r];
    } else if (sl.kind == FLOCK_CELL_PUBLIC) {
        return d_public[((uint64_t)sl.ty_or_pub_idx << nu) + r];
    }
    return F128{0, 0};
}

// Device helper: 128-bit load via read-only cache
__device__ __forceinline__ F128 gkr_ldg_f128(const F128* ptr) {
    ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(ptr));
    return F128{v.x, v.y};
}

// Fast exact 128x32 GHASH multiply: bit-identical to ghash_mul_karatsuba(a, F128{(uint64_t)s, 0ull}).
// Uses 4 CLMADs (vs 6) and a 3-shift reduction (since r3 == 0 and r2 < 2^31 < 2^57 => t_hi == 0, ov == 0).
__device__ __forceinline__ F128 ghash_mul_u32(F128 a, uint32_t s) {
    u64 sv = (u64)s;
    u64 r0 = clmul_lo(a.lo, sv);
    u64 ll_hi = clmul_hi(a.lo, sv);
    u64 r1 = clmad_lo(a.hi, sv, ll_hi);
    u64 r2 = clmul_hi(a.hi, sv);
    u64 t_lo = r2 ^ (r2 << 1) ^ (r2 << 2) ^ (r2 << 7);
    return F128{r0 ^ t_lo, r1};
}

// Fused wb ^ ghash_mul_u32(a, s): folds wb into clmad_lo ^ c operand.
__device__ __forceinline__ F128 gkr_add_mul_u32(F128 wb, F128 a, uint32_t s) {
    u64 sv = (u64)s;
    u64 r0 = clmad_lo(a.lo, sv, wb.lo);
    u64 ll_hi = clmul_hi(a.lo, sv);
    u64 r1 = clmad_lo(a.hi, sv, ll_hi ^ wb.hi);
    u64 r2 = clmul_hi(a.hi, sv);
    u64 t_lo = r2 ^ (r2 << 1) ^ (r2 << 2) ^ (r2 << 7);
    return F128{r0 ^ t_lo, r1};
}

// Unreduced 128x32 carryless product (r3 == 0, 4 CLMADs vs 6).
__device__ __forceinline__ F256 mul_unreduced_u32(F128 a, uint32_t s) {
    u64 sv = (u64)s;
    u64 r0 = clmul_lo(a.lo, sv);
    u64 ll_hi = clmul_hi(a.lo, sv);
    u64 r1 = clmad_lo(a.hi, sv, ll_hi);
    u64 r2 = clmul_hi(a.hi, sv);
    return F256{r0, r1, r2, 0ull};
}

// Precomputed O(1) block-to-(group, row-slice) task descriptor (eliminates per-element binary search).
struct __align__(16) GkrBlockTask {
    uint64_t start;
    uint32_t group;
    uint32_t len;
};

inline void build_gkr_block_schedule(
    const uint64_t* cnts,
    uint32_t ng,
    uint64_t total,
    uint64_t target_blocks,
    std::vector<GkrBlockTask>& out_tasks)
{
    out_tasks.clear();
    if (total == 0ull || ng == 0u) return;
    if (target_blocks == 0ull) target_blocks = 1ull;
    uint64_t chunk = (total + target_blocks - 1ull) / target_blocks;
    chunk = ((chunk + 255ull) / 256ull) * 256ull;
    if (chunk < 256ull) chunk = 256ull;
    if (chunk > (1ull << 30)) chunk = (1ull << 30);
    out_tasks.reserve((size_t)(total / chunk) + ng + 16);
    for (uint32_t g = 0; g < ng; g++) {
        uint64_t c = cnts[g];
        uint64_t s = 0ull;
        while (s < c) {
            uint64_t n = std::min<uint64_t>(chunk, c - s);
            out_tasks.push_back(GkrBlockTask{s, g, (uint32_t)n});
            s += n;
        }
    }
}

// Compute LHS leaf f(x) + alpha * x + beta, and RHS leaf g(x) + alpha * sigma(x) + beta
// using a preloaded GkrSlotDevice (dead entries are 1).
__device__ __forceinline__ void gkr_eval_leaf_pair_slot(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice& sl,
    uint32_t nu,
    uint32_t gkr_slot,
    uint64_t r,
    F128 alpha,
    F128 beta,
    F128& out_l,
    F128& out_r)
{
    if (r >= sl.live_count) {
        out_l = F128{1, 0};
        out_r = F128{1, 0};
        return;
    }
    F128 w{0, 0};
    if (sl.kind == FLOCK_CELL_GATE) w = gkr_ldg_f128(d_q + sl.dense_q_base + r);
    else if (sl.kind == FLOCK_CELL_PUBLIC) w = gkr_ldg_f128(d_public + ((uint64_t)sl.ty_or_pub_idx << nu) + r);

    uint64_t x = ((uint64_t)gkr_slot << nu) + r;
    uint32_t sig = __ldg(d_sigma + x);
    F128 wb = f128_add(w, beta);
    out_l = gkr_add_mul_u32(wb, alpha, (uint32_t)x);
    out_r = gkr_add_mul_u32(wb, alpha, sig);
}

// Evaluate consecutive even/odd leaf pair (r0 = 2*p, r1 = 2*p + 1) for a preloaded slot.
// Exploits x1 = x0 ^ 1 => alpha * x1 = (alpha * x0) ^ alpha to save 4 CLMADs.
__device__ __forceinline__ void gkr_eval_leaf_pair_2rows_slot(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice& sl,
    uint32_t nu,
    uint32_t gkr_slot,
    uint64_t r0, // must be even!
    F128 alpha,
    F128 beta,
    F128& out_l0, F128& out_r0,
    F128& out_l1, F128& out_r1)
{
    if (r0 >= sl.live_count) {
        out_l0 = F128{1, 0}; out_r0 = F128{1, 0};
        out_l1 = F128{1, 0}; out_r1 = F128{1, 0};
        return;
    }
    uint64_t r1 = r0 + 1ull;
    if (r1 >= sl.live_count) {
        gkr_eval_leaf_pair_slot(d_q, d_public, d_sigma, sl, nu, gkr_slot, r0, alpha, beta, out_l0, out_r0);
        out_l1 = F128{1, 0}; out_r1 = F128{1, 0};
        return;
    }
    F128 w0{0, 0}, w1{0, 0};
    if (sl.kind == FLOCK_CELL_GATE) {
        const F128* qp = d_q + sl.dense_q_base + r0;
        w0 = gkr_ldg_f128(qp);
        w1 = gkr_ldg_f128(qp + 1);
    } else if (sl.kind == FLOCK_CELL_PUBLIC) {
        const F128* pp = d_public + ((uint64_t)sl.ty_or_pub_idx << nu) + r0;
        w0 = gkr_ldg_f128(pp);
        w1 = gkr_ldg_f128(pp + 1);
    }
    uint64_t x0 = ((uint64_t)gkr_slot << nu) + r0;
    uint32_t sig0 = __ldg(d_sigma + x0);
    uint32_t sig1 = __ldg(d_sigma + x0 + 1ull);
    F128 wb0 = f128_add(w0, beta);
    F128 wb1 = f128_add(w1, beta);
    F128 ax0 = ghash_mul_u32(alpha, (uint32_t)x0);
    F128 ax1 = f128_add(ax0, alpha);
    out_l0 = f128_add(wb0, ax0);
    out_l1 = f128_add(wb1, ax1);
    out_r0 = gkr_add_mul_u32(wb0, alpha, sig0);
    out_r1 = gkr_add_mul_u32(wb1, alpha, sig1);
}

// Compute LHS leaf f(x) + alpha * x + beta, and RHS leaf g(x) + alpha * sigma(x) + beta
// (where cell x is live iff r < counts[q]; dead entries are 1)
__device__ __forceinline__ void gkr_eval_leaf_pair(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t gkr_slot,
    uint64_t r,
    F128 alpha,
    F128 beta,
    F128& out_l,
    F128& out_r)
{
    const GkrSlotDevice sl = d_gkr_slots[gkr_slot];
    gkr_eval_leaf_pair_slot(d_q, d_public, d_sigma, sl, nu, gkr_slot, r, alpha, beta, out_l, out_r);
}

// ---- GPU Kernels for Sigma Construction & GKR Tree -------------------------

template <int Tag = 0>
__global__ void gkr_init_sigma_identity_kernel(uint32_t* d_sigma, uint64_t n_cells) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t x = i; x < n_cells; x += stride) {
        d_sigma[x] = (uint32_t)x;
    }
}

template <int Tag = 0>
__global__ void gkr_apply_copy_classes_kernel(
    const uint32_t* __restrict__ d_ptr,
    const uint32_t* __restrict__ d_cells,
    uint32_t num_classes,
    const uint32_t* __restrict__ d_iota_to_gkr,
    uint32_t nu,
    uint32_t* __restrict__ d_sigma)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_classes) return;
    uint32_t p0 = d_ptr[cid];
    uint32_t p1 = d_ptr[cid + 1];
    uint32_t len = p1 - p0;
    if (len <= 1u) return;

    uint64_t row_mask = (1ull << nu) - 1ull;
    auto map_cell = [&](uint32_t c) -> uint32_t {
        if (!d_iota_to_gkr) return c;
        uint32_t iota = c >> nu;
        uint32_t row = c & (uint32_t)row_mask;
        return (d_iota_to_gkr[iota] << nu) | row;
    };

    uint32_t first = map_cell(d_cells[p0]);
    uint32_t prev = first;
    for (uint32_t k = 1u; k < len; k++) {
        uint32_t cur = map_cell(d_cells[p0 + k]);
        d_sigma[prev] = cur;
        prev = cur;
    }
    d_sigma[prev] = first;
}

__device__ __forceinline__ F128 gkr_warp_xor_reduce(F128 v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.lo ^= __shfl_xor_sync(0xffffffffu, v.lo, off);
        v.hi ^= __shfl_xor_sync(0xffffffffu, v.hi, off);
    }
    return v;
}

__device__ __forceinline__ void gkr_block_reduce4_atomic(
    const F256& ol, const F256& il, const F256& oor, const F256& ir,
    F128* __restrict__ d_res4)
{
    __shared__ F128 s_w[4][8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    F128 r0 = gkr_warp_xor_reduce(f256_reduce(ol));
    F128 r1 = gkr_warp_xor_reduce(f256_reduce(il));
    F128 r2 = gkr_warp_xor_reduce(f256_reduce(oor));
    F128 r3 = gkr_warp_xor_reduce(f256_reduce(ir));
    if (lane == 0) {
        s_w[0][wid] = r0;
        s_w[1][wid] = r1;
        s_w[2][wid] = r2;
        s_w[3][wid] = r3;
    }
    __syncthreads();
    if (wid == 0) {
        F128 a0 = (lane < 8) ? s_w[0][lane] : F128{0, 0};
        F128 a1 = (lane < 8) ? s_w[1][lane] : F128{0, 0};
        F128 a2 = (lane < 8) ? s_w[2][lane] : F128{0, 0};
        F128 a3 = (lane < 8) ? s_w[3][lane] : F128{0, 0};
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a0.lo ^= __shfl_xor_sync(0xffffffffu, a0.lo, off);
            a0.hi ^= __shfl_xor_sync(0xffffffffu, a0.hi, off);
            a1.lo ^= __shfl_xor_sync(0xffffffffu, a1.lo, off);
            a1.hi ^= __shfl_xor_sync(0xffffffffu, a1.hi, off);
            a2.lo ^= __shfl_xor_sync(0xffffffffu, a2.lo, off);
            a2.hi ^= __shfl_xor_sync(0xffffffffu, a2.hi, off);
            a3.lo ^= __shfl_xor_sync(0xffffffffu, a3.lo, off);
            a3.hi ^= __shfl_xor_sync(0xffffffffu, a3.hi, off);
        }
        if (lane == 0) {
            atomicXor((unsigned long long*)&d_res4[0].lo, a0.lo);
            atomicXor((unsigned long long*)&d_res4[0].hi, a0.hi);
            atomicXor((unsigned long long*)&d_res4[1].lo, a1.lo);
            atomicXor((unsigned long long*)&d_res4[1].hi, a1.hi);
            atomicXor((unsigned long long*)&d_res4[2].lo, a2.lo);
            atomicXor((unsigned long long*)&d_res4[2].hi, a2.hi);
            atomicXor((unsigned long long*)&d_res4[3].lo, a3.lo);
            atomicXor((unsigned long long*)&d_res4[3].hi, a3.hi);
        }
    }
}

// Single-block warp-cooperative 4-accumulator reduction writing directly to `d_res4`
// (no `cudaMemsetAsync` and no global `atomicXor`). Requires `blockDim.x == 256`.
__device__ __forceinline__ void gkr_block_reduce4_direct(
    const F256& ol, const F256& il, const F256& oor, const F256& ir,
    F128* __restrict__ d_res4)
{
    __shared__ F128 s_w[4][8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    F128 r0 = gkr_warp_xor_reduce(f256_reduce(ol));
    F128 r1 = gkr_warp_xor_reduce(f256_reduce(il));
    F128 r2 = gkr_warp_xor_reduce(f256_reduce(oor));
    F128 r3 = gkr_warp_xor_reduce(f256_reduce(ir));
    if (lane == 0) {
        s_w[0][wid] = r0;
        s_w[1][wid] = r1;
        s_w[2][wid] = r2;
        s_w[3][wid] = r3;
    }
    __syncthreads();
    if (wid == 0) {
        F128 a0 = (lane < 8) ? s_w[0][lane] : F128{0, 0};
        F128 a1 = (lane < 8) ? s_w[1][lane] : F128{0, 0};
        F128 a2 = (lane < 8) ? s_w[2][lane] : F128{0, 0};
        F128 a3 = (lane < 8) ? s_w[3][lane] : F128{0, 0};
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a0.lo ^= __shfl_xor_sync(0xffffffffu, a0.lo, off);
            a0.hi ^= __shfl_xor_sync(0xffffffffu, a0.hi, off);
            a1.lo ^= __shfl_xor_sync(0xffffffffu, a1.lo, off);
            a1.hi ^= __shfl_xor_sync(0xffffffffu, a1.hi, off);
            a2.lo ^= __shfl_xor_sync(0xffffffffu, a2.lo, off);
            a2.hi ^= __shfl_xor_sync(0xffffffffu, a2.hi, off);
            a3.lo ^= __shfl_xor_sync(0xffffffffu, a3.lo, off);
            a3.hi ^= __shfl_xor_sync(0xffffffffu, a3.hi, off);
        }
        if (lane == 0) {
            d_res4[0] = a0;
            d_res4[1] = a1;
            d_res4[2] = a2;
            d_res4[3] = a3;
        }
    }
}

// By-value small eq-table point (up to 16 variables -> <= 256 lo + <= 256 hi entries in SMEM).
struct GkrSmallEqPt {
    F128 pt[16];
};

__device__ __forceinline__ void gkr_build_eq_smem_256(
    const GkrSmallEqPt& eq_pt,
    uint32_t n_lo,
    uint32_t n_hi,
    F128* __restrict__ s_eq_lo,
    F128* __restrict__ s_eq_hi)
{
    if (threadIdx.x == 0) {
        s_eq_lo[0] = F128{1ull, 0ull};
        s_eq_hi[0] = F128{1ull, 0ull};
    }
    __syncthreads();
    for (uint32_t j = 0u; j < n_lo; ++j) {
        uint32_t half = 1u << j;
        F128 r = eq_pt.pt[j];
        F128 rp1 = F128{r.lo ^ 1ull, r.hi};
        if (threadIdx.x < half) {
            F128 v = s_eq_lo[threadIdx.x];
            s_eq_lo[threadIdx.x] = ghash_mul_karatsuba(v, rp1);
            s_eq_lo[threadIdx.x + half] = ghash_mul_karatsuba(v, r);
        }
        __syncthreads();
    }
    for (uint32_t j = 0u; j < n_hi; ++j) {
        uint32_t half = 1u << j;
        F128 r = eq_pt.pt[n_lo + j];
        F128 rp1 = F128{r.lo ^ 1ull, r.hi};
        if (threadIdx.x < half) {
            F128 v = s_eq_hi[threadIdx.x];
            s_eq_hi[threadIdx.x] = ghash_mul_karatsuba(v, rp1);
            s_eq_hi[threadIdx.x + half] = ghash_mul_karatsuba(v, r);
        }
        __syncthreads();
    }
}

// Binary search for group `g` in `[0, cur_ng)` with `work_offs[g] <= idx < work_offs[g + 1]`.
// Handles arbitrarily many consecutive zero-work groups cleanly.
__device__ __forceinline__ uint32_t gkr_find_group_bsearch(
    const uint64_t* __restrict__ work_offs,
    uint32_t cur_ng,
    uint64_t idx)
{
    uint32_t lo = 0u, hi = cur_ng;
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (work_offs[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Fused leaf-to-V_{mu-1} kernel (high-bit group pairing: g in 0..ng/2 combines q=g and q=g+ng/2).
// Uses precomputed O(1) block-to-(group, row-slice) schedule (0 binary searches, full SM saturation).
template <int Tag = 0>
__global__ void gkr_build_v_mu_minus_1_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t ng_half,
    const uint64_t* __restrict__ d_offsets_out,
    const GkrBlockTask* __restrict__ d_tasks,
    F128 alpha,
    F128 beta,
    F128* __restrict__ d_l_out,
    F128* __restrict__ d_r_out)
{
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t r_start = task.start;
    const uint32_t len = task.len;
    const uint64_t out_base = d_offsets_out[g] + r_start;
    const GkrSlotDevice sl0 = d_gkr_slots[g];
    const GkrSlotDevice sl1 = d_gkr_slots[g + ng_half];

    for (uint32_t i = threadIdx.x; i < len; i += 256u) {
        uint64_t r = r_start + (uint64_t)i;
        F128 l0, r0, l1, r1;
        gkr_eval_leaf_pair_slot(d_q, d_public, d_sigma, sl0, nu, g, r, alpha, beta, l0, r0);
        gkr_eval_leaf_pair_slot(d_q, d_public, d_sigma, sl1, nu, g + ng_half, r, alpha, beta, l1, r1);
        d_l_out[out_base + i] = ghash_mul_karatsuba(l0, l1);
        d_r_out[out_base + i] = ghash_mul_karatsuba(r0, r1);
    }
}

// Build V_{k} from V_{k+1} (high-bit group pairing when ng >= 2; O(1) block schedule, 0 binary searches).
template <int Tag = 0>
__global__ void gkr_build_prev_pair_multi_kernel(
    const F128* __restrict__ d_l_in,
    const F128* __restrict__ d_r_in,
    const uint64_t* __restrict__ d_lens_in,
    const uint64_t* __restrict__ d_offs_in,
    uint32_t gh,
    const uint64_t* __restrict__ d_offs_out,
    const GkrBlockTask* __restrict__ d_tasks,
    F128* __restrict__ d_l_out,
    F128* __restrict__ d_r_out)
{
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t r_start = task.start;
    const uint32_t len = task.len;
    const uint64_t len0 = d_lens_in[g];
    const uint64_t off0 = d_offs_in[g];
    const uint64_t len1 = d_lens_in[g + gh];
    const uint64_t off1 = d_offs_in[g + gh];
    const uint64_t out_base = d_offs_out[g] + r_start;

    for (uint32_t i = threadIdx.x; i < len; i += 256u) {
        uint64_t r = r_start + (uint64_t)i;
        F128 l0 = (r < len0) ? gkr_ldg_f128(d_l_in + off0 + r) : F128{1, 0};
        F128 r0 = (r < len0) ? gkr_ldg_f128(d_r_in + off0 + r) : F128{1, 0};
        F128 l1 = (r < len1) ? gkr_ldg_f128(d_l_in + off1 + r) : F128{1, 0};
        F128 r1 = (r < len1) ? gkr_ldg_f128(d_r_in + off1 + r) : F128{1, 0};
        d_l_out[out_base + i] = ghash_mul_karatsuba(l0, l1);
        d_r_out[out_base + i] = ghash_mul_karatsuba(r0, r1);
    }
}

template <int Tag = 0>
__global__ void gkr_build_prev_pair_single_kernel(
    const F128* __restrict__ d_l_in,
    const F128* __restrict__ d_r_in,
    uint64_t h,
    uint64_t len_in,
    uint64_t lp,
    F128* __restrict__ d_l_out,
    F128* __restrict__ d_r_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t x = tid; x < lp; x += stride) {
        F128 l0 = gkr_ldg_f128(d_l_in + x);
        F128 r0 = gkr_ldg_f128(d_r_in + x);
        F128 l1 = (x + h < len_in) ? gkr_ldg_f128(d_l_in + x + h) : F128{1, 0};
        F128 r1 = (x + h < len_in) ? gkr_ldg_f128(d_r_in + x + h) : F128{1, 0};
        d_l_out[x] = ghash_mul_karatsuba(l0, l1);
        d_r_out[x] = ghash_mul_karatsuba(r0, r1);
    }
}

// Compute sumcheck message over active pairs across groups (rows >= 2; O(1) block schedule).
// Uses invariant: v0/v2 share (v02_lens, v02_offs) and v1/v3 share (v13_lens, v13_offs).
template <int Tag = 0>
__global__ void gkr_gv_message_rows_kernel(
    const F128* __restrict__ v0_buf,
    const F128* __restrict__ v1_buf,
    const F128* __restrict__ v2_buf,
    const F128* __restrict__ v3_buf,
    const uint64_t* __restrict__ v02_lens, const uint64_t* __restrict__ v02_offs,
    const uint64_t* __restrict__ v13_lens, const uint64_t* __restrict__ v13_offs,
    const GkrBlockTask* __restrict__ d_tasks,
    uint64_t pr, // rows / 2
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_res4)
{
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t p_start = task.start;
    const uint32_t len = task.len;
    const uint64_t l02 = v02_lens[g];
    const uint64_t o02 = v02_offs[g];
    const uint64_t l13 = v13_lens[g];
    const uint64_t o13 = v13_offs[g];
    const uint64_t x_base = (uint64_t)g * pr;
    const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;

    F256 ol{}, il{}, oor{}, ir{};
    for (uint32_t i = threadIdx.x; i < len; i += 256u) {
        uint64_t p = p_start + (uint64_t)i;
        uint64_t r0 = 2ull * p, r1 = r0 + 1ull;
        uint64_t x = x_base + p;
        F128 ew = ghash_mul_karatsuba(gkr_ldg_f128(d_eq_lo + (x & lo_mask)),
                                      gkr_ldg_f128(d_eq_hi + (x >> n_lo_bits)));

        F128 a0 = (r0 < l02) ? gkr_ldg_f128(v0_buf + o02 + r0) : F128{1, 0};
        F128 a1 = (r1 < l02) ? gkr_ldg_f128(v0_buf + o02 + r1) : F128{1, 0};
        F128 c0 = (r0 < l02) ? gkr_ldg_f128(v2_buf + o02 + r0) : F128{1, 0};
        F128 c1 = (r1 < l02) ? gkr_ldg_f128(v2_buf + o02 + r1) : F128{1, 0};

        F128 b0 = (r0 < l13) ? gkr_ldg_f128(v1_buf + o13 + r0) : F128{1, 0};
        F128 b1 = (r1 < l13) ? gkr_ldg_f128(v1_buf + o13 + r1) : F128{1, 0};
        F128 d0 = (r0 < l13) ? gkr_ldg_f128(v3_buf + o13 + r0) : F128{1, 0};
        F128 d1 = (r1 < l13) ? gkr_ldg_f128(v3_buf + o13 + r1) : F128{1, 0};

        f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
        f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
        f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
    }
    gkr_block_reduce4_atomic(ol, il, oor, ir, d_res4);
}

// Fused 4-vector fold + optional next-round message kernel!
// Reads cur[0..3] ONCE, folds all 4 into nxt[0..3], and when EmitMsg=true simultaneously
// computes the next round's (one_l, inf_l, one_r, inf_r) from the just-folded values in registers.
template <bool EmitMsg>
__global__ void gkr_gv_fold4_and_next_msg_kernel(
    const F128* __restrict__ in0,
    const F128* __restrict__ in1,
    const F128* __restrict__ in2,
    const F128* __restrict__ in3,
    const uint64_t* __restrict__ in_lens02, const uint64_t* __restrict__ in_offs02,
    const uint64_t* __restrict__ in_lens13, const uint64_t* __restrict__ in_offs13,
    const uint64_t* __restrict__ out_offs02,
    const uint64_t* __restrict__ out_offs13,
    const GkrBlockTask* __restrict__ d_tasks,
    F128 rho,
    F128* __restrict__ out0,
    F128* __restrict__ out1,
    F128* __restrict__ out2,
    F128* __restrict__ out3,
    uint64_t pr_next, // rows_mid / 2 (used only when EmitMsg=true)
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_res4)
{
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t t_start = task.start;
    const uint32_t len = task.len;

    const uint64_t il02 = in_lens02[g];
    const uint64_t io02 = in_offs02[g];
    const uint64_t oo02 = out_offs02[g];
    const uint64_t ml02 = (il02 + 1ull) >> 1;

    const uint64_t il13 = in_lens13[g];
    const uint64_t io13 = in_offs13[g];
    const uint64_t oo13 = out_offs13[g];
    const uint64_t ml13 = (il13 + 1ull) >> 1;

    if constexpr (EmitMsg) {
        const uint64_t x_base = (uint64_t)g * pr_next;
        const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
        F256 ol{}, il{}, oor{}, ir{};

        for (uint32_t i = threadIdx.x; i < len; i += 256u) {
            uint64_t p = t_start + (uint64_t)i;
            uint64_t r0 = 2ull * p;
            uint64_t r1 = r0 + 1ull;

            F128 a0{1, 0}, c0{1, 0}, a1{1, 0}, c1{1, 0};
            if (r0 < ml02) {
                uint64_t u0 = 2ull * r0;
                uint64_t u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in0 + io02 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + io02 + u1) : F128{1, 0};
                a0 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out0[oo02 + r0] = a0;

                F128 y0 = gkr_ldg_f128(in2 + io02 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + io02 + u1) : F128{1, 0};
                c0 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out2[oo02 + r0] = c0;
            }
            if (r1 < ml02) {
                uint64_t u0 = 2ull * r1;
                uint64_t u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in0 + io02 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + io02 + u1) : F128{1, 0};
                a1 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out0[oo02 + r1] = a1;

                F128 y0 = gkr_ldg_f128(in2 + io02 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + io02 + u1) : F128{1, 0};
                c1 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out2[oo02 + r1] = c1;
            }

            F128 b0{1, 0}, d0{1, 0}, b1{1, 0}, d1{1, 0};
            if (r0 < ml13) {
                uint64_t u0 = 2ull * r0;
                uint64_t u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in1 + io13 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + io13 + u1) : F128{1, 0};
                b0 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out1[oo13 + r0] = b0;

                F128 y0 = gkr_ldg_f128(in3 + io13 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + io13 + u1) : F128{1, 0};
                d0 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out3[oo13 + r0] = d0;
            }
            if (r1 < ml13) {
                uint64_t u0 = 2ull * r1;
                uint64_t u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in1 + io13 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + io13 + u1) : F128{1, 0};
                b1 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out1[oo13 + r1] = b1;

                F128 y0 = gkr_ldg_f128(in3 + io13 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + io13 + u1) : F128{1, 0};
                d1 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out3[oo13 + r1] = d1;
            }

            uint64_t x = x_base + p;
            F128 ew = ghash_mul_karatsuba(gkr_ldg_f128(d_eq_lo + (x & lo_mask)),
                                          gkr_ldg_f128(d_eq_hi + (x >> n_lo_bits)));
            f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
            f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
            f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
            f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
        }
        gkr_block_reduce4_atomic(ol, il, oor, ir, d_res4);
    } else {
        for (uint32_t i = threadIdx.x; i < len; i += 256u) {
            uint64_t r = t_start + (uint64_t)i;
            uint64_t u0 = 2ull * r;
            uint64_t u1 = u0 + 1ull;
            if (r < ml02) {
                F128 x0 = gkr_ldg_f128(in0 + io02 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + io02 + u1) : F128{1, 0};
                out0[oo02 + r] = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));

                F128 y0 = gkr_ldg_f128(in2 + io02 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + io02 + u1) : F128{1, 0};
                out2[oo02 + r] = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
            }
            if (r < ml13) {
                F128 x0 = gkr_ldg_f128(in1 + io13 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + io13 + u1) : F128{1, 0};
                out1[oo13 + r] = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));

                F128 y0 = gkr_ldg_f128(in3 + io13 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + io13 + u1) : F128{1, 0};
                out3[oo13 + r] = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
            }
        }
    }
}

// Single-block warp-cooperative message kernel for single-group small rounds (`cur_ng == 1`).
// Builds `s_eq_lo` and `s_eq_hi` on-chip from `eq_pt` (zero metadata upload, zero memset, zero atomics).
template <int Tag = 0>
__global__ void gkr_gv_msg_single_group_small_kernel(
    const F128* __restrict__ v0_buf,
    const F128* __restrict__ v1_buf,
    const F128* __restrict__ v2_buf,
    const F128* __restrict__ v3_buf,
    uint64_t l02,
    uint64_t l13,
    uint64_t lp,
    GkrSmallEqPt eq_pt,
    uint32_t n_lo,
    uint32_t n_hi,
    F128* __restrict__ d_res4)
{
    __shared__ F128 s_eq_lo[256];
    __shared__ F128 s_eq_hi[256];
    gkr_build_eq_smem_256(eq_pt, n_lo, n_hi, s_eq_lo, s_eq_hi);

    const uint64_t lo_mask = (1ull << n_lo) - 1ull;
    F256 ol{}, il{}, oor{}, ir{};
    for (uint64_t p = (uint64_t)threadIdx.x; p < lp; p += 256ull) {
        uint64_t r0 = 2ull * p, r1 = r0 + 1ull;
        F128 ew = ghash_mul_karatsuba(s_eq_lo[p & lo_mask], s_eq_hi[p >> n_lo]);

        F128 a0 = (r0 < l02) ? gkr_ldg_f128(v0_buf + r0) : F128{1, 0};
        F128 a1 = (r1 < l02) ? gkr_ldg_f128(v0_buf + r1) : F128{1, 0};
        F128 c0 = (r0 < l02) ? gkr_ldg_f128(v2_buf + r0) : F128{1, 0};
        F128 c1 = (r1 < l02) ? gkr_ldg_f128(v2_buf + r1) : F128{1, 0};

        F128 b0 = (r0 < l13) ? gkr_ldg_f128(v1_buf + r0) : F128{1, 0};
        F128 b1 = (r1 < l13) ? gkr_ldg_f128(v1_buf + r1) : F128{1, 0};
        F128 d0 = (r0 < l13) ? gkr_ldg_f128(v3_buf + r0) : F128{1, 0};
        F128 d1 = (r1 < l13) ? gkr_ldg_f128(v3_buf + r1) : F128{1, 0};

        f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
        f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
        f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
    }
    gkr_block_reduce4_direct(ol, il, oor, ir, d_res4);
}

// Single-block fused fold4 + optional next-round message kernel for single-group small rounds (`cur_ng == 1`).
template <bool EmitMsg>
__global__ void gkr_gv_fold4_single_group_small_kernel(
    const F128* __restrict__ in0,
    const F128* __restrict__ in1,
    const F128* __restrict__ in2,
    const F128* __restrict__ in3,
    uint64_t il02,
    uint64_t il13,
    F128 rho,
    F128* __restrict__ out0,
    F128* __restrict__ out1,
    F128* __restrict__ out2,
    F128* __restrict__ out3,
    uint64_t lp_next,
    GkrSmallEqPt eq_pt,
    uint32_t n_lo,
    uint32_t n_hi,
    F128* __restrict__ d_res4)
{
    const uint64_t ml02 = (il02 + 1ull) >> 1;
    const uint64_t ml13 = (il13 + 1ull) >> 1;

    if constexpr (EmitMsg) {
        __shared__ F128 s_eq_lo[256];
        __shared__ F128 s_eq_hi[256];
        gkr_build_eq_smem_256(eq_pt, n_lo, n_hi, s_eq_lo, s_eq_hi);

        const uint64_t lo_mask = (1ull << n_lo) - 1ull;
        F256 ol{}, il{}, oor{}, ir{};

        for (uint64_t p = (uint64_t)threadIdx.x; p < lp_next; p += 256ull) {
            uint64_t r0 = 2ull * p;
            uint64_t r1 = r0 + 1ull;

            F128 a0{1, 0}, c0{1, 0}, a1{1, 0}, c1{1, 0};
            if (r0 < ml02) {
                uint64_t u0 = 2ull * r0, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in0 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + u1) : F128{1, 0};
                a0 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out0[r0] = a0;

                F128 y0 = gkr_ldg_f128(in2 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + u1) : F128{1, 0};
                c0 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out2[r0] = c0;
            }
            if (r1 < ml02) {
                uint64_t u0 = 2ull * r1, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in0 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + u1) : F128{1, 0};
                a1 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out0[r1] = a1;

                F128 y0 = gkr_ldg_f128(in2 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + u1) : F128{1, 0};
                c1 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out2[r1] = c1;
            }

            F128 b0{1, 0}, d0{1, 0}, b1{1, 0}, d1{1, 0};
            if (r0 < ml13) {
                uint64_t u0 = 2ull * r0, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in1 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + u1) : F128{1, 0};
                b0 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out1[r0] = b0;

                F128 y0 = gkr_ldg_f128(in3 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + u1) : F128{1, 0};
                d0 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out3[r0] = d0;
            }
            if (r1 < ml13) {
                uint64_t u0 = 2ull * r1, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in1 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + u1) : F128{1, 0};
                b1 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out1[r1] = b1;

                F128 y0 = gkr_ldg_f128(in3 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + u1) : F128{1, 0};
                d1 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out3[r1] = d1;
            }

            F128 ew = ghash_mul_karatsuba(s_eq_lo[p & lo_mask], s_eq_hi[p >> n_lo]);
            f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
            f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
            f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
            f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
        }
        gkr_block_reduce4_direct(ol, il, oor, ir, d_res4);
    } else {
        const uint64_t max_ml = (ml02 > ml13) ? ml02 : ml13;
        for (uint64_t r = (uint64_t)threadIdx.x; r < max_ml; r += 256ull) {
            uint64_t u0 = 2ull * r, u1 = u0 + 1ull;
            if (r < ml02) {
                F128 x0 = gkr_ldg_f128(in0 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + u1) : F128{1, 0};
                out0[r] = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));

                F128 y0 = gkr_ldg_f128(in2 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + u1) : F128{1, 0};
                out2[r] = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
            }
            if (r < ml13) {
                F128 x0 = gkr_ldg_f128(in1 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + u1) : F128{1, 0};
                out1[r] = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));

                F128 y0 = gkr_ldg_f128(in3 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + u1) : F128{1, 0};
                out3[r] = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
            }
        }
    }
}

// Single-block warp-cooperative message kernel for small multi-group rounds (`cur_ng > 1`).
// Avoids sparse multi-block launches, `cudaMemsetAsync`, and global `atomicXor`.
template <int Tag = 0>
__global__ void gkr_gv_msg_coop_single_block_kernel(
    const F128* __restrict__ v0_buf,
    const F128* __restrict__ v1_buf,
    const F128* __restrict__ v2_buf,
    const F128* __restrict__ v3_buf,
    const uint64_t* __restrict__ v02_lens, const uint64_t* __restrict__ v02_offs,
    const uint64_t* __restrict__ v13_lens, const uint64_t* __restrict__ v13_offs,
    const uint64_t* __restrict__ work_offs,
    uint32_t cur_ng,
    uint64_t total_pairs,
    uint64_t pr,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_res4)
{
    const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 ol{}, il{}, oor{}, ir{};

    for (uint64_t idx = (uint64_t)threadIdx.x; idx < total_pairs; idx += 256ull) {
        uint32_t g = gkr_find_group_bsearch(work_offs, cur_ng, idx);
        uint64_t p = idx - work_offs[g];
        uint64_t l02 = v02_lens[g];
        uint64_t o02 = v02_offs[g];
        uint64_t l13 = v13_lens[g];
        uint64_t o13 = v13_offs[g];
        uint64_t r0 = 2ull * p, r1 = r0 + 1ull;
        uint64_t x = (uint64_t)g * pr + p;
        F128 ew = ghash_mul_karatsuba(gkr_ldg_f128(d_eq_lo + (x & lo_mask)),
                                      gkr_ldg_f128(d_eq_hi + (x >> n_lo_bits)));

        F128 a0 = (r0 < l02) ? gkr_ldg_f128(v0_buf + o02 + r0) : F128{1, 0};
        F128 a1 = (r1 < l02) ? gkr_ldg_f128(v0_buf + o02 + r1) : F128{1, 0};
        F128 c0 = (r0 < l02) ? gkr_ldg_f128(v2_buf + o02 + r0) : F128{1, 0};
        F128 c1 = (r1 < l02) ? gkr_ldg_f128(v2_buf + o02 + r1) : F128{1, 0};

        F128 b0 = (r0 < l13) ? gkr_ldg_f128(v1_buf + o13 + r0) : F128{1, 0};
        F128 b1 = (r1 < l13) ? gkr_ldg_f128(v1_buf + o13 + r1) : F128{1, 0};
        F128 d0 = (r0 < l13) ? gkr_ldg_f128(v3_buf + o13 + r0) : F128{1, 0};
        F128 d1 = (r1 < l13) ? gkr_ldg_f128(v3_buf + o13 + r1) : F128{1, 0};

        f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
        f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
        f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
    }
    gkr_block_reduce4_direct(ol, il, oor, ir, d_res4);
}

// Single-block warp-cooperative fused fold4 + optional next-round message kernel for small multi-group rounds.
template <bool EmitMsg>
__global__ void gkr_gv_fold4_coop_single_block_kernel(
    const F128* __restrict__ in0,
    const F128* __restrict__ in1,
    const F128* __restrict__ in2,
    const F128* __restrict__ in3,
    const uint64_t* __restrict__ in_lens02, const uint64_t* __restrict__ in_offs02,
    const uint64_t* __restrict__ in_lens13, const uint64_t* __restrict__ in_offs13,
    const uint64_t* __restrict__ out_offs02,
    const uint64_t* __restrict__ out_offs13,
    const uint64_t* __restrict__ work_offs,
    uint32_t cur_ng,
    uint64_t total_work,
    F128 rho,
    F128* __restrict__ out0,
    F128* __restrict__ out1,
    F128* __restrict__ out2,
    F128* __restrict__ out3,
    uint64_t pr_next,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_res4)
{
    if constexpr (EmitMsg) {
        const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
        F256 ol{}, il{}, oor{}, ir{};

        for (uint64_t idx = (uint64_t)threadIdx.x; idx < total_work; idx += 256ull) {
            uint32_t g = gkr_find_group_bsearch(work_offs, cur_ng, idx);
            uint64_t p = idx - work_offs[g];
            uint64_t il02 = in_lens02[g];
            uint64_t io02 = in_offs02[g];
            uint64_t oo02 = out_offs02[g];
            uint64_t ml02 = (il02 + 1ull) >> 1;

            uint64_t il13 = in_lens13[g];
            uint64_t io13 = in_offs13[g];
            uint64_t oo13 = out_offs13[g];
            uint64_t ml13 = (il13 + 1ull) >> 1;

            uint64_t r0 = 2ull * p;
            uint64_t r1 = r0 + 1ull;

            F128 a0{1, 0}, c0{1, 0}, a1{1, 0}, c1{1, 0};
            if (r0 < ml02) {
                uint64_t u0 = 2ull * r0, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in0 + io02 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + io02 + u1) : F128{1, 0};
                a0 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out0[oo02 + r0] = a0;

                F128 y0 = gkr_ldg_f128(in2 + io02 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + io02 + u1) : F128{1, 0};
                c0 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out2[oo02 + r0] = c0;
            }
            if (r1 < ml02) {
                uint64_t u0 = 2ull * r1, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in0 + io02 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + io02 + u1) : F128{1, 0};
                a1 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out0[oo02 + r1] = a1;

                F128 y0 = gkr_ldg_f128(in2 + io02 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + io02 + u1) : F128{1, 0};
                c1 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out2[oo02 + r1] = c1;
            }

            F128 b0{1, 0}, d0{1, 0}, b1{1, 0}, d1{1, 0};
            if (r0 < ml13) {
                uint64_t u0 = 2ull * r0, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in1 + io13 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + io13 + u1) : F128{1, 0};
                b0 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out1[oo13 + r0] = b0;

                F128 y0 = gkr_ldg_f128(in3 + io13 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + io13 + u1) : F128{1, 0};
                d0 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out3[oo13 + r0] = d0;
            }
            if (r1 < ml13) {
                uint64_t u0 = 2ull * r1, u1 = u0 + 1ull;
                F128 x0 = gkr_ldg_f128(in1 + io13 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + io13 + u1) : F128{1, 0};
                b1 = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));
                out1[oo13 + r1] = b1;

                F128 y0 = gkr_ldg_f128(in3 + io13 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + io13 + u1) : F128{1, 0};
                d1 = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
                out3[oo13 + r1] = d1;
            }

            uint64_t x = (uint64_t)g * pr_next + p;
            F128 ew = ghash_mul_karatsuba(gkr_ldg_f128(d_eq_lo + (x & lo_mask)),
                                          gkr_ldg_f128(d_eq_hi + (x >> n_lo_bits)));
            f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
            f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
            f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
            f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
        }
        gkr_block_reduce4_direct(ol, il, oor, ir, d_res4);
    } else {
        for (uint64_t idx = (uint64_t)threadIdx.x; idx < total_work; idx += 256ull) {
            uint32_t g = gkr_find_group_bsearch(work_offs, cur_ng, idx);
            uint64_t r = idx - work_offs[g];
            uint64_t il02 = in_lens02[g];
            uint64_t io02 = in_offs02[g];
            uint64_t oo02 = out_offs02[g];
            uint64_t ml02 = (il02 + 1ull) >> 1;

            uint64_t il13 = in_lens13[g];
            uint64_t io13 = in_offs13[g];
            uint64_t oo13 = out_offs13[g];
            uint64_t ml13 = (il13 + 1ull) >> 1;

            uint64_t u0 = 2ull * r, u1 = u0 + 1ull;
            if (r < ml02) {
                F128 x0 = gkr_ldg_f128(in0 + io02 + u0);
                F128 x1 = (u1 < il02) ? gkr_ldg_f128(in0 + io02 + u1) : F128{1, 0};
                out0[oo02 + r] = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));

                F128 y0 = gkr_ldg_f128(in2 + io02 + u0);
                F128 y1 = (u1 < il02) ? gkr_ldg_f128(in2 + io02 + u1) : F128{1, 0};
                out2[oo02 + r] = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
            }
            if (r < ml13) {
                F128 x0 = gkr_ldg_f128(in1 + io13 + u0);
                F128 x1 = (u1 < il13) ? gkr_ldg_f128(in1 + io13 + u1) : F128{1, 0};
                out1[oo13 + r] = f128_add(x0, ghash_mul_karatsuba(rho, f128_add(x0, x1)));

                F128 y0 = gkr_ldg_f128(in3 + io13 + u0);
                F128 y1 = (u1 < il13) ? gkr_ldg_f128(in3 + io13 + u1) : F128{1, 0};
                out3[oo13 + r] = f128_add(y0, ghash_mul_karatsuba(rho, f128_add(y0, y1)));
            }
        }
    }
}

// Streaming Round 0 message for last layer k = mu - 1 (computed directly from d_q + d_sigma!)
// Uses O(1) block schedule, preloaded GkrSlotDevice, ghash_mul_u32, and x1 = x0 ^ 1 linearity.
template <int Tag = 0>
__global__ void gkr_last_layer_r0_msg_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t ng_half,
    const GkrBlockTask* __restrict__ d_tasks,
    uint64_t pr,
    F128 alpha,
    F128 beta,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_res4)
{
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t p_start = task.start;
    const uint32_t len = task.len;
    const GkrSlotDevice sl0 = d_gkr_slots[g];
    const GkrSlotDevice sl1 = d_gkr_slots[g + ng_half];
    const uint64_t x_base = (uint64_t)g * pr;
    const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;

    F256 ol{}, il{}, oor{}, ir{};
    for (uint32_t i = threadIdx.x; i < len; i += 256u) {
        uint64_t p = p_start + (uint64_t)i;
        uint64_t r0 = 2ull * p;
        uint64_t x = x_base + p;
        F128 ew = ghash_mul_karatsuba(gkr_ldg_f128(d_eq_lo + (x & lo_mask)),
                                      gkr_ldg_f128(d_eq_hi + (x >> n_lo_bits)));

        F128 a0, c0, a1, c1, b0, d0, b1, d1;
        gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl0, nu, g, r0, alpha, beta, a0, c0, a1, c1);
        gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl1, nu, g + ng_half, r0, alpha, beta, b0, d0, b1, d1);

        f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
        f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
        f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
    }
    gkr_block_reduce4_atomic(ol, il, oor, ir, d_res4);
}

// Fused Streaming Round 0 fold + optional Round 1 message for last layer k = mu - 1!
// Eliminates both separate fold launches AND the 8 GiB re-read of cur[0..3] for Round 1 message.
template <bool EmitMsg>
__global__ void gkr_last_layer_r0_fold_and_r1_msg_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t ng_half,
    const uint64_t* __restrict__ out_offs02,
    const uint64_t* __restrict__ out_offs13,
    const GkrBlockTask* __restrict__ d_tasks,
    F128 alpha,
    F128 beta,
    F128 rho0,
    F128* __restrict__ out0,
    F128* __restrict__ out1,
    F128* __restrict__ out2,
    F128* __restrict__ out3,
    uint64_t pr_r1, // rows_per_slot / 4 (used only when EmitMsg=true)
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_res4)
{
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t t_start = task.start;
    const uint32_t len = task.len;
    const GkrSlotDevice sl0 = d_gkr_slots[g];
    const GkrSlotDevice sl1 = d_gkr_slots[g + ng_half];
    const uint64_t ml02 = (sl0.live_count + 1ull) >> 1;
    const uint64_t ml13 = (sl1.live_count + 1ull) >> 1;
    const uint64_t oo02 = out_offs02[g];
    const uint64_t oo13 = out_offs13[g];

    if constexpr (EmitMsg) {
        const uint64_t x_base = (uint64_t)g * pr_r1;
        const uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
        F256 ol{}, il{}, oor{}, ir{};

        for (uint32_t i = threadIdx.x; i < len; i += 256u) {
            uint64_t p = t_start + (uint64_t)i;
            uint64_t r0 = 2ull * p;
            uint64_t r1 = r0 + 1ull;

            F128 a0{1, 0}, c0{1, 0}, a1{1, 0}, c1{1, 0};
            if (r0 < ml02) {
                F128 l0, r0v, l1, r1v;
                gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl0, nu, g, 2ull * r0, alpha, beta, l0, r0v, l1, r1v);
                a0 = f128_add(l0, ghash_mul_karatsuba(rho0, f128_add(l0, l1)));
                c0 = f128_add(r0v, ghash_mul_karatsuba(rho0, f128_add(r0v, r1v)));
                out0[oo02 + r0] = a0;
                out2[oo02 + r0] = c0;
            }
            if (r1 < ml02) {
                F128 l0, r0v, l1, r1v;
                gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl0, nu, g, 2ull * r1, alpha, beta, l0, r0v, l1, r1v);
                a1 = f128_add(l0, ghash_mul_karatsuba(rho0, f128_add(l0, l1)));
                c1 = f128_add(r0v, ghash_mul_karatsuba(rho0, f128_add(r0v, r1v)));
                out0[oo02 + r1] = a1;
                out2[oo02 + r1] = c1;
            }

            F128 b0{1, 0}, d0{1, 0}, b1{1, 0}, d1{1, 0};
            if (r0 < ml13) {
                F128 l0, r0v, l1, r1v;
                gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl1, nu, g + ng_half, 2ull * r0, alpha, beta, l0, r0v, l1, r1v);
                b0 = f128_add(l0, ghash_mul_karatsuba(rho0, f128_add(l0, l1)));
                d0 = f128_add(r0v, ghash_mul_karatsuba(rho0, f128_add(r0v, r1v)));
                out1[oo13 + r0] = b0;
                out3[oo13 + r0] = d0;
            }
            if (r1 < ml13) {
                F128 l0, r0v, l1, r1v;
                gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl1, nu, g + ng_half, 2ull * r1, alpha, beta, l0, r0v, l1, r1v);
                b1 = f128_add(l0, ghash_mul_karatsuba(rho0, f128_add(l0, l1)));
                d1 = f128_add(r0v, ghash_mul_karatsuba(rho0, f128_add(r0v, r1v)));
                out1[oo13 + r1] = b1;
                out3[oo13 + r1] = d1;
            }

            uint64_t x = x_base + p;
            F128 ew = ghash_mul_karatsuba(gkr_ldg_f128(d_eq_lo + (x & lo_mask)),
                                          gkr_ldg_f128(d_eq_hi + (x >> n_lo_bits)));
            f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
            f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
            f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
            f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
        }
        gkr_block_reduce4_atomic(ol, il, oor, ir, d_res4);
    } else {
        for (uint32_t i = threadIdx.x; i < len; i += 256u) {
            uint64_t r = t_start + (uint64_t)i;
            if (r < ml02) {
                F128 l0, r0v, l1, r1v;
                gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl0, nu, g, 2ull * r, alpha, beta, l0, r0v, l1, r1v);
                out0[oo02 + r] = f128_add(l0, ghash_mul_karatsuba(rho0, f128_add(l0, l1)));
                out2[oo02 + r] = f128_add(r0v, ghash_mul_karatsuba(rho0, f128_add(r0v, r1v)));
            }
            if (r < ml13) {
                F128 l0, r0v, l1, r1v;
                gkr_eval_leaf_pair_2rows_slot(d_q, d_public, d_sigma, sl1, nu, g + ng_half, 2ull * r, alpha, beta, l0, r0v, l1, r1v);
                out1[oo13 + r] = f128_add(l0, ghash_mul_karatsuba(rho0, f128_add(l0, l1)));
                out3[oo13 + r] = f128_add(r0v, ghash_mul_karatsuba(rho0, f128_add(r0v, r1v)));
            }
        }
    }
}

// Sparse masked sigma eval at `rho`: Sum_{live (g, r)} eq_hi[g] * eq_lo[r] * F128(sigma[(g<<nu)+r], 0)
// Uses O(1) block schedule, preloaded eq_hi[g], and 4-CLMAD mul_unreduced_u32!
template <int Tag = 0>
__global__ void gkr_sparse_sigma_eval_kernel(
    const uint32_t* __restrict__ d_sigma,
    const GkrBlockTask* __restrict__ d_tasks,
    uint32_t nu,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    F128* __restrict__ d_out)
{
    __shared__ F128 s_w[8];
    const GkrBlockTask task = d_tasks[blockIdx.x];
    const uint32_t g = task.group;
    const uint64_t r_start = task.start;
    const uint32_t len = task.len;
    const F128 eh = gkr_ldg_f128(d_eq_hi + g);
    const uint64_t sig_base = ((uint64_t)g << nu) + r_start;

    F256 acc{};
    for (uint32_t i = threadIdx.x; i < len; i += 256u) {
        uint64_t r = r_start + (uint64_t)i;
        uint32_t s = __ldg(d_sigma + sig_base + i);
        F128 ew = ghash_mul_karatsuba(eh, gkr_ldg_f128(d_eq_lo + r));
        f256_xor(acc, mul_unreduced_u32(ew, s));
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    F128 v = gkr_warp_xor_reduce(f256_reduce(acc));
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        F128 a = (lane < 8) ? s_w[lane] : F128{0, 0};
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a.lo ^= __shfl_xor_sync(0xffffffffu, a.lo, off);
            a.hi ^= __shfl_xor_sync(0xffffffffu, a.hi, off);
        }
        if (lane == 0) {
            atomicXor((unsigned long long*)&d_out->lo, a.lo);
            atomicXor((unsigned long long*)&d_out->hi, a.hi);
        }
    }
}

// Dot product `<d_q[base .. base + live], d_eq[0 .. live]>` for gather claims
template <int Tag = 0>
__global__ void gkr_dot_product_kernel(
    const F128* __restrict__ d_a,
    const F128* __restrict__ d_eq,
    uint64_t len,
    F128* __restrict__ d_out)
{
    __shared__ F128 s_acc[256];
    F256 acc{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < len; i += stride) {
        f256_xor(acc, mul_unreduced_karatsuba(d_a[i], d_eq[i]));
    }
    int tx = threadIdx.x;
    s_acc[tx] = f256_reduce(acc);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) s_acc[tx] = f128_add(s_acc[tx], s_acc[tx + s]);
        __syncthreads();
    }
    if (tx == 0) {
        atomicXor((unsigned long long*)&d_out->lo, s_acc[0].lo);
        atomicXor((unsigned long long*)&d_out->hi, s_acc[0].hi);
    }
}

// ---- Host Helper Formulas Matching product_gkr.rs ---------------------------

inline F128 range_eq_sum_hd(
    const std::vector<F128>& lo,
    const std::vector<F128>& hi,
    const std::vector<F128>& plo,
    const std::vector<F128>& phi,
    uint64_t a,
    uint64_t b)
{
    if (a >= b) return F128{0, 0};
    uint64_t bsz = lo.size();
    F128 lo_tot = plo[bsz];
    uint64_t ba = a / bsz, ra = a % bsz;
    uint64_t bb = b / bsz, rb = b % bsz;
    if (ba == bb) {
        return fast_affine::fa_mul_host(hi[ba], f128_add_hd(plo[rb], plo[ra]));
    }
    F128 acc = fast_affine::fa_mul_host(hi[ba], f128_add_hd(lo_tot, plo[ra]));
    acc = f128_add_hd(acc, fast_affine::fa_mul_host(f128_add_hd(phi[bb], phi[ba + 1]), lo_tot));
    if (rb > 0) {
        acc = f128_add_hd(acc, fast_affine::fa_mul_host(hi[bb], plo[rb]));
    }
    return acc;
}

inline F128 gkr_eq_prefix_sum_hd(const F128* p, size_t len, uint64_t n) {
    if (len < 64 && n >= (1ull << len)) return f128_one();
    F128 acc{0, 0};
    F128 run = f128_one();
    for (int j = (int)len - 1; j >= 0; j--) {
        if ((n >> j) & 1ull) {
            acc = f128_add_hd(acc, fast_affine::fa_mul_host(run, f128_add_hd(f128_one(), p[j])));
            run = fast_affine::fa_mul_host(run, p[j]);
        } else {
            run = fast_affine::fa_mul_host(run, f128_add_hd(f128_one(), p[j]));
        }
    }
    return acc;
}

inline F128 gkr_eq_prefix_id_sum_hd(const F128* p, size_t nv, uint64_t n, const F128* basis) {
    if (nv < 64 && n >= (1ull << nv)) {
        F128 acc{0, 0};
        for (size_t j = 0; j < nv; j++) acc = f128_add_hd(acc, fast_affine::fa_mul_host(basis[j], p[j]));
        return acc;
    }
    F128 acc{0, 0};
    F128 run = f128_one();
    for (int t = (int)nv - 1; t >= 0; t--) {
        if ((n >> t) & 1ull) {
            F128 cube = fast_affine::fa_mul_host(run, f128_add_hd(f128_one(), p[t]));
            F128 idsum{0, 0};
            for (int j = 0; j < (int)nv; j++) {
                if (j > t) {
                    if ((n >> j) & 1ull) idsum = f128_add_hd(idsum, basis[j]);
                } else if (j < t) {
                    idsum = f128_add_hd(idsum, fast_affine::fa_mul_host(basis[j], p[j]));
                }
            }
            acc = f128_add_hd(acc, fast_affine::fa_mul_host(cube, idsum));
            run = fast_affine::fa_mul_host(run, p[t]);
        } else {
            run = fast_affine::fa_mul_host(run, f128_add_hd(f128_one(), p[t]));
        }
    }
    return acc;
}

// ---- Output Structures -----------------------------------------------------

struct BatchedLayerProofOut {
    std::vector<std::pair<F128, F128>> rounds;
    F128 vl0{0, 0};
    F128 vl1{0, 0};
    F128 vr0{0, 0};
    F128 vr1{0, 0};
};

struct ProductGkrProofOut {
    F128 top_lhs{0, 0};
    F128 top_rhs{0, 0};
    std::vector<BatchedLayerProofOut> layers;
    F128 f_eval{0, 0};
    F128 g_eval{0, 0};
    F128 s_sigma_eval{0, 0};
    std::vector<uint64_t> grinding_nonces;
};

struct PackedDirectClaimOut {
    std::vector<F128> point; // len m_words = nu + col_bits_total
    F128 value{0, 0};
};

struct WiringProofOut {
    ProductGkrProofOut gkr;
    std::vector<F128> gather;
};

// Batched dot product kernel for ALL gather + public_col slots in ONE launch!
// Grid: blockIdx.y = slot index s in [0, num_slots), blockIdx.x = chunk within slot (blocks_per_slot).
template <int Tag = 0>
__global__ void gkr_batched_dot_product_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_eq_row,
    const uint64_t* __restrict__ d_q_bases,
    const uint64_t* __restrict__ d_lives,
    uint32_t num_slots,
    F128* __restrict__ d_out)
{
    __shared__ F128 s_acc[256];
    uint32_t s = blockIdx.y;
    if (s >= num_slots) return;
    uint64_t live = d_lives[s];
    if (live == 0ull) return;
    const F128* col = d_q + d_q_bases[s];

    F256 acc{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < live; i += stride) {
        ulonglong2 qv = __ldg(reinterpret_cast<const ulonglong2*>(col + i));
        ulonglong2 ev = __ldg(reinterpret_cast<const ulonglong2*>(d_eq_row + i));
        f256_xor(acc, mul_unreduced_karatsuba(F128{qv.x, qv.y}, F128{ev.x, ev.y}));
    }
    int tx = threadIdx.x;
    s_acc[tx] = f256_reduce(acc);
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tx < step) s_acc[tx] = f128_add(s_acc[tx], s_acc[tx + step]);
        __syncthreads();
    }
    if (tx == 0) {
        if (gridDim.x == 1u) {
            d_out[s] = s_acc[0];
        } else {
            atomicXor((unsigned long long*)&d_out[s].lo, s_acc[0].lo);
            atomicXor((unsigned long long*)&d_out[s].hi, s_acc[0].hi);
        }
    }
}

struct GVecHost {
    std::vector<F128> buf;
    std::vector<uint64_t> lens;
    std::vector<uint64_t> offsets;
    uint64_t rows = 0;
    uint64_t total = 0;

    inline F128 load(size_t g, uint64_t r) const {
        return (r < lens[g]) ? buf[offsets[g] + r] : f128_one();
    }
    inline F128 val0(size_t g) const {
        return (lens[g] > 0) ? buf[offsets[g]] : f128_one();
    }
};

inline std::pair<F128, F128> compute_gvec_message_host(
    const GVecHost vs[4],
    F128 lambda,
    const std::vector<F128>& pt)
{
    uint64_t rows = vs[0].rows;
    size_t ng = vs[0].lens.size();
    F128 one_plus_lam = f128_add_hd(f128_one(), lambda);
    size_t n_hi = 0, n_lo = 0;
    split_eq_lengths(pt.size(), 16, n_hi, n_lo);
    auto eq_lo = build_eq_table_hd(pt.data(), n_lo);
    auto eq_hi = build_eq_table_hd(pt.data() + n_lo, n_hi);

    if (rows >= 2) {
        std::vector<F128> plo(eq_lo.size() + 1, F128{0, 0}), phi(eq_hi.size() + 1, F128{0, 0});
        for (size_t i = 0; i < eq_lo.size(); i++) plo[i + 1] = f128_add_hd(plo[i], eq_lo[i]);
        for (size_t i = 0; i < eq_hi.size(); i++) phi[i + 1] = f128_add_hd(phi[i], eq_hi[i]);
        uint64_t pr = rows / 2ull;
        uint64_t lo_mask = (1ull << n_lo) - 1ull;
        F128 tail_mass{0, 0}, ol{0, 0}, il{0, 0}, oor{0, 0}, ir{0, 0};
        for (size_t g = 0; g < ng; g++) {
            uint64_t lmax = std::max<uint64_t>(std::max<uint64_t>(vs[0].lens[g], vs[1].lens[g]),
                                               std::max<uint64_t>(vs[2].lens[g], vs[3].lens[g]));
            uint64_t lp = std::min<uint64_t>((lmax + 1ull) / 2ull, pr);
            tail_mass = f128_add_hd(tail_mass, range_eq_sum_hd(eq_lo, eq_hi, plo, phi, g * pr + lp, (g + 1) * pr));
            for (uint64_t p = 0; p < lp; p++) {
                uint64_t x = g * pr + p;
                F128 ew = fast_affine::fa_mul_host(eq_lo[x & lo_mask], eq_hi[x >> n_lo]);
                F128 a0 = vs[0].load(g, 2 * p), a1 = vs[0].load(g, 2 * p + 1);
                F128 b0 = vs[1].load(g, 2 * p), b1 = vs[1].load(g, 2 * p + 1);
                F128 c0 = vs[2].load(g, 2 * p), c1 = vs[2].load(g, 2 * p + 1);
                F128 d0 = vs[3].load(g, 2 * p), d1 = vs[3].load(g, 2 * p + 1);
                ol = f128_add_hd(ol, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(a1, b1)));
                il = f128_add_hd(il, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(f128_add_hd(a0, a1), f128_add_hd(b0, b1))));
                oor = f128_add_hd(oor, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(c1, d1)));
                ir = f128_add_hd(ir, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(f128_add_hd(c0, c1), f128_add_hd(d0, d1))));
            }
        }
        return {f128_add_hd(f128_add_hd(ol, fast_affine::fa_mul_host(lambda, oor)), fast_affine::fa_mul_host(one_plus_lam, tail_mass)),
                f128_add_hd(il, fast_affine::fa_mul_host(lambda, ir))};
    } else {
        uint64_t lo_mask = (1ull << n_lo) - 1ull;
        F128 ol{0, 0}, il{0, 0}, oor{0, 0}, ir{0, 0};
        for (size_t x = 0; x < ng / 2; x++) {
            F128 a0 = vs[0].val0(2 * x), a1 = vs[0].val0(2 * x + 1);
            F128 b0 = vs[1].val0(2 * x), b1 = vs[1].val0(2 * x + 1);
            F128 c0 = vs[2].val0(2 * x), c1 = vs[2].val0(2 * x + 1);
            F128 d0 = vs[3].val0(2 * x), d1 = vs[3].val0(2 * x + 1);
            F128 ew = fast_affine::fa_mul_host(eq_lo[x & lo_mask], eq_hi[x >> n_lo]);
            ol = f128_add_hd(ol, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(a1, b1)));
            il = f128_add_hd(il, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(f128_add_hd(a0, a1), f128_add_hd(b0, b1))));
            oor = f128_add_hd(oor, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(c1, d1)));
            ir = f128_add_hd(ir, fast_affine::fa_mul_host(ew, fast_affine::fa_mul_host(f128_add_hd(c0, c1), f128_add_hd(d0, d1))));
        }
        return {f128_add_hd(ol, fast_affine::fa_mul_host(lambda, oor)),
                f128_add_hd(il, fast_affine::fa_mul_host(lambda, ir))};
    }
}

inline GVecHost fold_gvec_host(const GVecHost& v, F128 rho) {
    GVecHost out;
    size_t ng = v.lens.size();
    if (v.rows >= 2) {
        out.rows = v.rows / 2ull;
        out.lens.resize(ng);
        for (size_t g = 0; g < ng; g++) out.lens[g] = (v.lens[g] + 1ull) / 2ull;
        out.offsets = prefix_offsets_u64(out.lens);
        out.total = out.offsets.back();
        out.buf.resize(out.total);
        for (size_t g = 0; g < ng; g++) {
            uint64_t ol = out.lens[g];
            uint64_t ooff = out.offsets[g];
            for (uint64_t p = 0; p < ol; p++) {
                F128 a = v.load(g, 2 * p), b = v.load(g, 2 * p + 1);
                out.buf[ooff + p] = f128_add_hd(a, fast_affine::fa_mul_host(rho, f128_add_hd(a, b)));
            }
        }
    } else {
        size_t gh = ng / 2;
        out.rows = 1;
        out.lens.resize(gh);
        out.buf.reserve(gh);
        for (size_t j = 0; j < gh; j++) {
            if (v.lens[2 * j] == 0 && v.lens[2 * j + 1] == 0) {
                out.lens[j] = 0;
            } else {
                F128 a = v.val0(2 * j), b = v.val0(2 * j + 1);
                out.buf.push_back(f128_add_hd(a, fast_affine::fa_mul_host(rho, f128_add_hd(a, b))));
                out.lens[j] = 1;
            }
        }
        out.offsets = prefix_offsets_u64(out.lens);
        out.total = out.offsets.back();
    }
    return out;
}

// ---- Reusable Packed Metadata Staging + Ping-Pong GKR Helpers --------------

// Keep Product-GKR reductions on GPU down to <= 1024 active elements so large
// layers never stall on multi-megabyte DtoH transfers + CPU loops; below 1024
// elements (<= 64 KiB total), the remaining rounds finish on host in microseconds.
static constexpr uint64_t GKR_HOST_CUTOFF = 1024ull;
// Below this pair/item threshold, dispatch a single 256-thread warp-cooperative
// block writing directly to `d_res4` (avoiding memset, atomics, and tiny grids).
static constexpr uint64_t GKR_SINGLE_BLOCK_MAX_PAIRS = 4096ull;

struct GkrMetaScratch {
    DevBuf<uint8_t> d_buf;
    DevBuf<F128> d_res4;
    uint8_t* h_pinned = nullptr;
    size_t h_cap = 0;
    size_t cursor = 0;
    bool h_is_pinned = false;
    F128* h_res4 = nullptr;
    bool h_res4_pinned = false;
    F128 h_res4_fallback[4]{};
    const fast_affine::FastAffineAlloc* alloc_ptr = nullptr;

    explicit GkrMetaScratch(const fast_affine::FastAffineAlloc& alloc)
        : d_buf(alloc), d_res4(alloc), alloc_ptr(&alloc) {}

    ~GkrMetaScratch() {
        if (h_pinned) {
            if (h_is_pinned) cudaFreeHost(h_pinned);
            else std::free(h_pinned);
        }
        if (h_res4 && h_res4_pinned) cudaFreeHost(h_res4);
    }

    int init() {
        if (int rc = d_res4.allocate(*alloc_ptr, 4)) return rc;
        if (cudaHostAlloc(&h_res4, 4 * sizeof(F128), cudaHostAllocDefault) == cudaSuccess) {
            h_res4_pinned = true;
        } else {
            h_res4 = h_res4_fallback;
            h_res4_pinned = false;
        }
        return ensure_cap(4ull << 20);
    }

    int ensure_cap(size_t need) {
        if (need <= h_cap && d_buf.ptr != nullptr && d_buf.count >= need) return 0;
        size_t new_cap = std::max<size_t>(need, std::max<size_t>(h_cap * 2ull, 4ull << 20));
        new_cap = (new_cap + 4095ull) & ~4095ull;
        if (new_cap > h_cap) {
            uint8_t* np = nullptr;
            bool is_pin = false;
            if (cudaHostAlloc(&np, new_cap, cudaHostAllocDefault) == cudaSuccess) {
                is_pin = true;
            } else {
                np = reinterpret_cast<uint8_t*>(std::malloc(new_cap));
                if (!np) return (int)FLOCK_CUDA_ERR_OOM;
            }
            if (h_pinned && cursor > 0) std::memcpy(np, h_pinned, cursor);
            if (h_pinned) {
                if (h_is_pinned) cudaFreeHost(h_pinned);
                else std::free(h_pinned);
            }
            h_pinned = np;
            h_is_pinned = is_pin;
            h_cap = new_cap;
        }
        if (!d_buf.ptr || d_buf.count < new_cap) {
            if (int rc = d_buf.allocate(*alloc_ptr, new_cap)) return rc;
        }
        return 0;
    }

    void begin_pack() { cursor = 0; }

    template <typename T>
    int push_slice(const T* src, size_t count, size_t& out_off) {
        size_t aligned = (cursor + 15ull) & ~15ull;
        size_t nbytes = count * sizeof(T);
        if (int rc = ensure_cap(aligned + std::max<size_t>(nbytes, 16ull))) return rc;
        if (nbytes > 0) std::memcpy(h_pinned + aligned, src, nbytes);
        out_off = aligned;
        cursor = aligned + nbytes;
        return 0;
    }

    int upload(cudaStream_t stream) {
        if (cursor == 0) return 0;
        UNION_CUDA_TRY(cudaMemcpyAsync(d_buf.ptr, h_pinned, cursor, cudaMemcpyHostToDevice, stream));
        return 0;
    }

    template <typename T>
    const T* dev_ptr(size_t off) const {
        return reinterpret_cast<const T*>(d_buf.ptr + off);
    }
};

struct GkrFourState {
    const F128* ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    std::vector<uint64_t> lens02;
    std::vector<uint64_t> offs02;
    uint64_t total02 = 0;
    std::vector<uint64_t> lens13;
    std::vector<uint64_t> offs13;
    uint64_t total13 = 0;
    uint64_t rows = 0;

    inline uint64_t max_tot() const { return std::max(total02, total13); }
};

// ---- Top-Level Wiring Product-GKR Prover -----------------------------------

inline int prove_wiring_union_gpu(
    const F128* d_q,
    const F128* d_public,
    const FlockWiringDesc& wiring,
    uint32_t nu,
    uint32_t col_bits_total, // m_total - 7 - nu
    const GkrGrindingSchedule& grinding,
    Blake3Challenger& ch,
    WiringProofOut& out_proof,
    std::vector<PackedDirectClaimOut>& out_claims,
    const fast_affine::FastAffineAlloc& alloc,
    fast_affine::FastAffinePowState* pow_state,
    cudaStream_t stream,
    const uint32_t* pre_d_sigma = nullptr) // optional already-resident sigma on device
{
    uint32_t mu = wiring.mu;
    uint32_t ng = wiring.num_cell_slots;
    uint64_t n_cells = 1ull << mu;
    uint64_t rows_per_slot = 1ull << nu;

    out_proof = WiringProofOut{};
    out_claims.clear();

    GkrMetaScratch meta(alloc);
    if (int rc = meta.init()) return rc;

    // 1. Ensure device `sigma` is ready (`pre_d_sigma` or upload / reconstruct from copy_classes)
    DevBuf<uint32_t> d_sigma_owned(alloc);
    const uint32_t* d_sigma = pre_d_sigma;
    if (!d_sigma) {
        if (int rc = d_sigma_owned.allocate(alloc, n_cells)) return rc;
        if (wiring.sigma && wiring.sigma_len == n_cells) {
            UNION_CUDA_TRY(cudaMemcpyAsync(d_sigma_owned.ptr, wiring.sigma, n_cells * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        } else if (wiring.copy_class_ptr && wiring.copy_class_cells) {
            unsigned g_init = (unsigned)std::min<uint64_t>((n_cells + 255) / 256, 8192);
            gkr_init_sigma_identity_kernel<0><<<g_init, 256, 0, stream>>>(d_sigma_owned.ptr, n_cells);

            std::vector<uint32_t> h_iota_to_gkr(ng);
            bool need_remap = false;
            for (uint32_t i = 0; i < ng; i++) {
                h_iota_to_gkr[i] = wiring.cell_slots[i].gkr_slot;
                if (h_iota_to_gkr[i] != i) need_remap = true;
            }
            DevBuf<uint32_t> d_ptr(alloc), d_cells(alloc), d_remap(alloc);
            if (int rc = d_ptr.allocate(alloc, wiring.num_copy_classes + 1)) return rc;
            if (int rc = d_cells.allocate(alloc, wiring.num_wired_cells)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_ptr.ptr, wiring.copy_class_ptr, (wiring.num_copy_classes + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(d_cells.ptr, wiring.copy_class_cells, wiring.num_wired_cells * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            if (need_remap) {
                if (int rc = d_remap.allocate(alloc, ng)) return rc;
                UNION_CUDA_TRY(cudaMemcpyAsync(d_remap.ptr, h_iota_to_gkr.data(), ng * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            }
            unsigned g_cc = (wiring.num_copy_classes + 255u) / 256u;
            if (g_cc > 0) {
                gkr_apply_copy_classes_kernel<0><<<g_cc, 256, 0, stream>>>(
                    d_ptr.ptr, d_cells.ptr, wiring.num_copy_classes,
                    need_remap ? d_remap.ptr : nullptr, nu, d_sigma_owned.ptr);
            }
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        } else {
            return (int)FLOCK_CUDA_ERR_INVALID_ARG;
        }
        d_sigma = d_sigma_owned.ptr;
    }

    // 2. Upload GkrSlotDevice table in `gkr_slot` order
    std::vector<uint64_t> mask_counts(ng);
    std::vector<GkrSlotDevice> h_gkr_slots(ng);
    uint64_t live_total = 0;
    for (uint32_t q = 0; q < ng; q++) {
        uint32_t iota = wiring.gkr_owner_slots[q];
        const auto& cs = wiring.cell_slots[iota];
        uint64_t lc = wiring.gkr_live_counts[q];
        mask_counts[q] = lc;
        live_total += lc;
        h_gkr_slots[q] = GkrSlotDevice{cs.kind, cs.ty_or_pub_idx, lc, cs.dense_q_base};
    }
    DevBuf<GkrSlotDevice> d_gkr_slots(alloc);
    if (int rc = d_gkr_slots.allocate(alloc, ng)) return rc;
    UNION_CUDA_TRY(cudaMemcpyAsync(d_gkr_slots.ptr, h_gkr_slots.data(), ng * sizeof(GkrSlotDevice), cudaMemcpyHostToDevice, stream));

    // 3. Domain tag + (alpha, beta) fingerprint
    ch.observe_label("flock-product-gkr-batched-v0");

    auto grind_sample_bits = [&](uint32_t bits, F128& out_v) -> int {
        if (bits != 0) {
            uint64_t nonce = 0;
            int rc = fast_affine::fa_blake3_pow_grind_and_sample_f128(
                ch, bits, nonce, out_v, pow_state, stream);
            if (rc) return rc;
            out_proof.gkr.grinding_nonces.push_back(nonce);
        } else {
            blake3_ch::ChF128 s = ch.sample_f128();
            out_v = F128{s.lo, s.hi};
        }
        return 0;
    };

    F128 alpha{};
    if (grinding.fingerprint_bits != 0) {
        uint64_t target = grinding.fingerprint_target_for(live_total);
        uint64_t nonce = 0;
        if (int rc = fast_affine::fa_blake3_pow_grind_below_and_sample_f128(
                ch, target, nonce, alpha, pow_state, stream)) {
            return rc;
        }
        out_proof.gkr.grinding_nonces.push_back(nonce);
    } else {
        blake3_ch::ChF128 s = ch.sample_f128();
        alpha = F128{s.lo, s.hi};
    }
    F128 beta{};
    {
        blake3_ch::ChF128 s = ch.sample_f128();
        beta = F128{s.lo, s.hi};
    }

    // 4. Build V_{mu-1} directly from d_q + d_sigma, then V_{mu-2} .. V_0
    // Precompute all layer metadata + O(1) block schedules, upload in ONE H2D copy,
    // and launch all mu tree-build kernels back-to-back with ZERO intermediate syncs.
    std::vector<GVecGpu> layers_l(mu + 1);
    std::vector<GVecGpu> layers_r(mu + 1);
    struct TreeLayerPlan {
        bool is_multi = false;
        uint32_t gh = 0;
        uint64_t h_single = 0;
        uint64_t len_in_single = 0;
        size_t off_lens_in = 0;
        size_t off_offs_in = 0;
        size_t off_offs_out = 0;
        size_t off_tasks = 0;
        uint32_t num_tasks = 0;
    };
    std::vector<TreeLayerPlan> tree_plans(mu + 1);
    std::vector<GkrBlockTask> tmp_tasks;
    meta.begin_pack();

    // Plan d = 1 (V_{mu-1})
    {
        uint32_t gh = ng / 2u;
        layers_l[1].rows = rows_per_slot;
        layers_r[1].rows = rows_per_slot;
        layers_l[1].lens.resize(gh);
        for (uint32_t g = 0; g < gh; g++) {
            layers_l[1].lens[g] = std::max(mask_counts[g], mask_counts[g + gh]);
        }
        layers_l[1].offsets = prefix_offsets_u64(layers_l[1].lens);
        layers_l[1].total = layers_l[1].offsets.back();
        layers_r[1].lens = layers_l[1].lens;
        layers_r[1].offsets = layers_l[1].offsets;
        layers_r[1].total = layers_l[1].total;

        tree_plans[1].is_multi = true;
        tree_plans[1].gh = gh;
        if (layers_l[1].total > 0) {
            build_gkr_block_schedule(layers_l[1].lens.data(), gh, layers_l[1].total, 8192ull, tmp_tasks);
            tree_plans[1].num_tasks = (uint32_t)tmp_tasks.size();
            if (int rc = meta.push_slice(layers_l[1].offsets.data(), gh + 1, tree_plans[1].off_offs_out)) return rc;
            if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), tree_plans[1].off_tasks)) return rc;
        }
    }

    // Plan d = 2 .. mu (V_{mu-2} .. V_0)
    for (uint32_t d = 1; d < mu; d++) {
        const auto& pl = layers_l[d];
        auto& nl = layers_l[d + 1];
        auto& nr = layers_r[d + 1];
        auto& plan = tree_plans[d + 1];
        if (pl.lens.size() >= 2) {
            uint32_t gh = (uint32_t)(pl.lens.size() / 2);
            nl.rows = pl.rows;
            nl.lens.resize(gh);
            for (uint32_t g = 0; g < gh; g++) nl.lens[g] = std::max(pl.lens[g], pl.lens[g + gh]);
            nl.offsets = prefix_offsets_u64(nl.lens);
            nl.total = nl.offsets.back();
            nr.rows = nl.rows; nr.lens = nl.lens; nr.offsets = nl.offsets; nr.total = nl.total;
            plan.is_multi = true;
            plan.gh = gh;
            if (nl.total > 0) {
                build_gkr_block_schedule(nl.lens.data(), gh, nl.total, 8192ull, tmp_tasks);
                plan.num_tasks = (uint32_t)tmp_tasks.size();
                if (int rc = meta.push_slice(pl.lens.data(), pl.lens.size(), plan.off_lens_in)) return rc;
                if (int rc = meta.push_slice(pl.offsets.data(), pl.offsets.size(), plan.off_offs_in)) return rc;
                if (int rc = meta.push_slice(nl.offsets.data(), nl.offsets.size(), plan.off_offs_out)) return rc;
                if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), plan.off_tasks)) return rc;
            }
        } else {
            uint64_t h = pl.rows / 2ull;
            uint64_t len = pl.lens[0];
            uint64_t lp = std::min(len, h);
            nl.rows = h;
            nl.lens = {lp};
            nl.offsets = {0ull, lp};
            nl.total = lp;
            nr.rows = h; nr.lens = nl.lens; nr.offsets = nl.offsets; nr.total = lp;
            plan.is_multi = false;
            plan.h_single = h;
            plan.len_in_single = len;
        }
    }

    if (int rc = meta.upload(stream)) return rc;

    // Launch d = 1
    if (layers_l[1].total > 0) {
        if (int rc = layers_l[1].d_buf.allocate(alloc, layers_l[1].total)) return rc;
        if (int rc = layers_r[1].d_buf.allocate(alloc, layers_r[1].total)) return rc;
        gkr_build_v_mu_minus_1_kernel<0><<<tree_plans[1].num_tasks, 256, 0, stream>>>(
            d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, tree_plans[1].gh,
            meta.dev_ptr<uint64_t>(tree_plans[1].off_offs_out),
            meta.dev_ptr<GkrBlockTask>(tree_plans[1].off_tasks),
            alpha, beta, layers_l[1].d_buf.ptr, layers_r[1].d_buf.ptr);
    }

    // Launch d = 2 .. mu
    for (uint32_t d = 1; d < mu; d++) {
        const auto& pl = layers_l[d];
        const auto& pr_v = layers_r[d];
        auto& nl = layers_l[d + 1];
        auto& nr = layers_r[d + 1];
        const auto& plan = tree_plans[d + 1];
        if (nl.total == 0) continue;
        if (int rc = nl.d_buf.allocate(alloc, nl.total)) return rc;
        if (int rc = nr.d_buf.allocate(alloc, nr.total)) return rc;
        if (plan.is_multi) {
            gkr_build_prev_pair_multi_kernel<0><<<plan.num_tasks, 256, 0, stream>>>(
                pl.d_buf.ptr, pr_v.d_buf.ptr,
                meta.dev_ptr<uint64_t>(plan.off_lens_in),
                meta.dev_ptr<uint64_t>(plan.off_offs_in),
                plan.gh,
                meta.dev_ptr<uint64_t>(plan.off_offs_out),
                meta.dev_ptr<GkrBlockTask>(plan.off_tasks),
                nl.d_buf.ptr, nr.d_buf.ptr);
        } else {
            unsigned grid = (unsigned)std::min<uint64_t>((nl.total + 255ull) / 256ull, 8192ull);
            if (grid == 0) grid = 1;
            gkr_build_prev_pair_single_kernel<0><<<grid, 256, 0, stream>>>(
                pl.d_buf.ptr, pr_v.d_buf.ptr, plan.h_single, plan.len_in_single, nl.total,
                nl.d_buf.ptr, nr.d_buf.ptr);
        }
    }

    F128 top_lhs = f128_one();
    F128 top_rhs = f128_one();
    if (layers_l[mu].lens[0] > 0) {
        UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[0], layers_l[mu].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
    }
    if (layers_r[mu].lens[0] > 0) {
        UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[1], layers_r[mu].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
    }
    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
    if (layers_l[mu].lens[0] > 0) top_lhs = meta.h_res4[0];
    if (layers_r[mu].lens[0] > 0) top_rhs = meta.h_res4[1];
    layers_l[mu].reset();
    layers_r[mu].reset();

    out_proof.gkr.top_lhs = top_lhs;
    out_proof.gkr.top_rhs = top_rhs;
    ch.observe_f128(blake3_ch::ChF128{top_lhs.lo, top_lhs.hi});
    ch.observe_f128(blake3_ch::ChF128{top_rhs.lo, top_rhs.hi});

    // Helper: build split eq tables + tail_mass + pair counts for rows >= 2 message
    std::vector<F128> eq_lo_h, eq_hi_h, plo_h, phi_h;
    std::vector<uint64_t> pair_cnts_h;

    auto prepare_msg_eq_and_tasks = [&](
        const std::vector<uint64_t>& l02,
        const std::vector<uint64_t>& l13,
        uint64_t pr,
        const F128* eq_pt_data,
        size_t eq_pt_len,
        size_t& out_n_lo,
        F128& out_tail_mass,
        uint64_t& out_total_pairs,
        std::vector<GkrBlockTask>& out_tasks)
    {
        size_t n_hi = 0, n_lo = 0;
        split_eq_lengths(eq_pt_len, 16, n_hi, n_lo);
        out_n_lo = n_lo;
        eq_lo_h = build_eq_table_hd(eq_pt_data, n_lo);
        eq_hi_h = build_eq_table_hd(eq_pt_data + n_lo, n_hi);
        plo_h.assign(eq_lo_h.size() + 1, F128{0, 0});
        for (size_t i = 0; i < eq_lo_h.size(); i++) plo_h[i + 1] = f128_add_hd(plo_h[i], eq_lo_h[i]);
        phi_h.assign(eq_hi_h.size() + 1, F128{0, 0});
        for (size_t i = 0; i < eq_hi_h.size(); i++) phi_h[i + 1] = f128_add_hd(phi_h[i], eq_hi_h[i]);

        uint32_t cur_ng = (uint32_t)l02.size();
        pair_cnts_h.resize(cur_ng);
        uint64_t tot_p = 0;
        F128 tm{0, 0};
        for (uint32_t g = 0; g < cur_ng; g++) {
            uint64_t lmax = std::max(l02[g], l13[g]);
            uint64_t lp_g = std::min<uint64_t>((lmax + 1ull) >> 1, pr);
            pair_cnts_h[g] = lp_g;
            tot_p += lp_g;
            tm = f128_add_hd(tm, range_eq_sum_hd(eq_lo_h, eq_hi_h, plo_h, phi_h,
                                                 (uint64_t)g * pr + lp_g, (uint64_t)(g + 1) * pr));
        }
        out_tail_mass = tm;
        out_total_pairs = tot_p;
        build_gkr_block_schedule(pair_cnts_h.data(), cur_ng, tot_p, 4096ull, out_tasks);
    };

    auto alloc_flat_four = [&](DevBuf<F128>& flat, uint64_t t02, uint64_t t13, F128* ptrs[4]) -> int {
        uint64_t need = 2ull * (t02 + t13);
        if (need == 0ull) {
            for (int m = 0; m < 4; m++) ptrs[m] = nullptr;
            return 0;
        }
        if (int rc = flat.allocate(alloc, need)) return rc;
        ptrs[0] = (t02 > 0) ? (flat.ptr) : nullptr;
        ptrs[1] = (t13 > 0) ? (flat.ptr + t02) : nullptr;
        ptrs[2] = (t02 > 0) ? (flat.ptr + t02 + t13) : nullptr;
        ptrs[3] = (t13 > 0) ? (flat.ptr + 2ull * t02 + t13) : nullptr;
        return 0;
    };

    auto pull_four_to_host = [&](const GkrFourState& st, GVecHost hcur[4]) -> int {
        for (int m = 0; m < 4; m++) {
            bool is02 = (m == 0 || m == 2);
            const auto& ln = is02 ? st.lens02 : st.lens13;
            const auto& of = is02 ? st.offs02 : st.offs13;
            uint64_t tot = is02 ? st.total02 : st.total13;
            hcur[m].rows = st.rows;
            hcur[m].lens = ln;
            hcur[m].offsets = of;
            hcur[m].total = tot;
            hcur[m].buf.resize(tot);
            if (tot > 0) {
                UNION_CUDA_TRY(cudaMemcpyAsync(hcur[m].buf.data(), st.ptr[m], tot * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            }
        }
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        return 0;
    };

    auto read_four_val0 = [&](const GkrFourState& st, BatchedLayerProofOut& out_lp) -> int {
        F128 vals[4] = {f128_one(), f128_one(), f128_one(), f128_one()};
        bool any = false;
        if (st.lens02[0] > 0) {
            UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[0], st.ptr[0] + st.offs02[0], sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[2], st.ptr[2] + st.offs02[0], sizeof(F128), cudaMemcpyDeviceToHost, stream));
            any = true;
        }
        if (st.lens13[0] > 0) {
            UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[1], st.ptr[1] + st.offs13[0], sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[3], st.ptr[3] + st.offs13[0], sizeof(F128), cudaMemcpyDeviceToHost, stream));
            any = true;
        }
        if (any) {
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            if (st.lens02[0] > 0) { vals[0] = meta.h_res4[0]; vals[2] = meta.h_res4[2]; }
            if (st.lens13[0] > 0) { vals[1] = meta.h_res4[1]; vals[3] = meta.h_res4[3]; }
        }
        out_lp.vl0 = vals[0]; out_lp.vl1 = vals[1]; out_lp.vr0 = vals[2]; out_lp.vr1 = vals[3];
        return 0;
    };

    // 5. Run k = 0 .. mu - 1 layer reductions (fused fold4+next_msg, ping-pong buffers, 1 sync/GPU round)
    std::vector<F128> r_pt;
    F128 claim_l{0, 0}, claim_r{0, 0};
    out_proof.gkr.layers.resize(mu);

    for (uint32_t k = 0; k < mu; k++) {
        F128 lambda{};
        if (int rc = grind_sample_bits(grinding.lambda_bits, lambda)) return rc;
        F128 one_plus_lam = f128_add_hd(f128_one(), lambda);

        auto& lp = out_proof.gkr.layers[k];
        std::vector<F128> r_prime;
        r_prime.reserve(k + 1);

        GVecGpu layer_l, layer_r;
        DevBuf<F128> d_ping(alloc), d_pong(alloc);
        F128* ping_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        F128* pong_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        GkrFourState state;
        int active_buf = -1; // -1 = layer_l/layer_r, 0 = d_ping, 1 = d_pong
        bool on_host = false;
        GVecHost hcur[4];
        bool have_prefetched_msg = false;
        std::pair<F128, F128> prefetched_msg{};
        uint32_t start_round = 0;

        if (k + 1 < mu) {
            uint32_t stack_idx = mu - 1 - k;
            layer_l = std::move(layers_l[stack_idx]);
            layer_r = std::move(layers_r[stack_idx]);
            GViewGpu l0v, l1v, r0v, r1v;
            gvec_split_views(layer_l, l0v, l1v);
            gvec_split_views(layer_r, r0v, r1v);

            state.ptr[0] = l0v.d_buf; state.ptr[1] = l1v.d_buf;
            state.ptr[2] = r0v.d_buf; state.ptr[3] = r1v.d_buf;
            state.lens02 = std::move(l0v.lens);
            state.offs02 = std::move(l0v.offsets);
            state.total02 = l0v.total;
            state.lens13 = std::move(l1v.lens);
            state.offs13 = std::move(l1v.offsets);
            state.total13 = l1v.total;
            state.rows = l0v.rows;
            start_round = 0;
        } else {
            // Last layer k = mu - 1: all layers V_{0..mu-1} have been freed!
            // Stream V_mu on the fly for Round 0 msg + fused (Round 0 fold + Round 1 msg)!
            uint32_t gh = ng / 2u;
            std::vector<uint64_t> l0_lens(mask_counts.begin(), mask_counts.begin() + gh);
            std::vector<uint64_t> l1_lens(mask_counts.begin() + gh, mask_counts.end());

            // Round 0 message directly from d_q + d_sigma (0-bsearch + ghash_mul_u32)
            {
                uint64_t pr = rows_per_slot / 2ull;
                size_t n_lo = 0;
                F128 tail_mass{0, 0};
                uint64_t total_pairs = 0;
                prepare_msg_eq_and_tasks(
                    l0_lens, l1_lens, pr,
                    (k > 1u) ? (r_pt.data() + 1) : nullptr, (k > 1u) ? (k - 1u) : 0u,
                    n_lo, tail_mass, total_pairs, tmp_tasks);

                F128 res4[4]{};
                if (total_pairs > 0) {
                    size_t off_eq_lo = 0, off_eq_hi = 0, off_tasks = 0;
                    meta.begin_pack();
                    if (int rc = meta.push_slice(eq_lo_h.data(), eq_lo_h.size(), off_eq_lo)) return rc;
                    if (int rc = meta.push_slice(eq_hi_h.data(), eq_hi_h.size(), off_eq_hi)) return rc;
                    if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
                    if (int rc = meta.upload(stream)) return rc;
                    UNION_CUDA_TRY(cudaMemsetAsync(meta.d_res4.ptr, 0, 4 * sizeof(F128), stream));
                    gkr_last_layer_r0_msg_kernel<0><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
                        d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, gh,
                        meta.dev_ptr<GkrBlockTask>(off_tasks), pr, alpha, beta,
                        meta.dev_ptr<F128>(off_eq_lo), meta.dev_ptr<F128>(off_eq_hi),
                        (uint32_t)n_lo, meta.d_res4.ptr);
                    UNION_CUDA_TRY(cudaMemcpyAsync(meta.h_res4, meta.d_res4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                    for (int m = 0; m < 4; m++) res4[m] = meta.h_res4[m];
                }
                F128 g1 = f128_add_hd(f128_add_hd(res4[0], f128_mul_hd(lambda, res4[2])),
                                      f128_mul_hd(one_plus_lam, tail_mass));
                F128 gi = f128_add_hd(res4[1], f128_mul_hd(lambda, res4[3]));
                ch.observe_f128(blake3_ch::ChF128{g1.lo, g1.hi});
                ch.observe_f128(blake3_ch::ChF128{gi.lo, gi.hi});
                F128 rho0{};
                if (int rc = grind_sample_bits(grinding.round_bits, rho0)) return rc;
                lp.rounds.push_back({g1, gi});
                r_prime.push_back(rho0);
            }

            // Round 0 fold (+ fused Round 1 message when staying on GPU!)
            {
                F128 rho0 = r_prime[0];
                state.rows = rows_per_slot / 2ull;
                state.lens02.resize(gh);
                state.lens13.resize(gh);
                for (uint32_t g = 0; g < gh; g++) {
                    state.lens02[g] = (l0_lens[g] + 1ull) >> 1;
                    state.lens13[g] = (l1_lens[g] + 1ull) >> 1;
                }
                state.offs02 = prefix_offsets_u64(state.lens02);
                state.offs13 = prefix_offsets_u64(state.lens13);
                state.total02 = state.offs02.back();
                state.total13 = state.offs13.back();

                if (int rc = alloc_flat_four(d_ping, state.total02, state.total13, ping_ptrs)) return rc;
                for (int m = 0; m < 4; m++) state.ptr[m] = ping_ptrs[m];
                active_buf = 0;

                bool fuse_r1 = (1u < k) && (state.rows >= 2ull) && (state.max_tot() > GKR_HOST_CUTOFF);
                if (fuse_r1) {
                    uint64_t pr_r1 = state.rows / 2ull;
                    size_t n_lo = 0;
                    F128 tail_mass{0, 0};
                    uint64_t total_pairs = 0;
                    prepare_msg_eq_and_tasks(
                        state.lens02, state.lens13, pr_r1,
                        (k > 2u) ? (r_pt.data() + 2) : nullptr, (k > 2u) ? (k - 2u) : 0u,
                        n_lo, tail_mass, total_pairs, tmp_tasks);

                    size_t off_o02 = 0, off_o13 = 0, off_eq_lo = 0, off_eq_hi = 0, off_tasks = 0;
                    meta.begin_pack();
                    if (int rc = meta.push_slice(state.offs02.data(), gh + 1, off_o02)) return rc;
                    if (int rc = meta.push_slice(state.offs13.data(), gh + 1, off_o13)) return rc;
                    if (int rc = meta.push_slice(eq_lo_h.data(), eq_lo_h.size(), off_eq_lo)) return rc;
                    if (int rc = meta.push_slice(eq_hi_h.data(), eq_hi_h.size(), off_eq_hi)) return rc;
                    if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
                    if (int rc = meta.upload(stream)) return rc;
                    UNION_CUDA_TRY(cudaMemsetAsync(meta.d_res4.ptr, 0, 4 * sizeof(F128), stream));

                    gkr_last_layer_r0_fold_and_r1_msg_kernel<true><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
                        d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, gh,
                        meta.dev_ptr<uint64_t>(off_o02), meta.dev_ptr<uint64_t>(off_o13),
                        meta.dev_ptr<GkrBlockTask>(off_tasks), alpha, beta, rho0,
                        ping_ptrs[0], ping_ptrs[1], ping_ptrs[2], ping_ptrs[3],
                        pr_r1, meta.dev_ptr<F128>(off_eq_lo), meta.dev_ptr<F128>(off_eq_hi),
                        (uint32_t)n_lo, meta.d_res4.ptr);
                    UNION_CUDA_TRY(cudaMemcpyAsync(meta.h_res4, meta.d_res4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));

                    F128 g1 = f128_add_hd(f128_add_hd(meta.h_res4[0], f128_mul_hd(lambda, meta.h_res4[2])),
                                          f128_mul_hd(one_plus_lam, tail_mass));
                    F128 gi = f128_add_hd(meta.h_res4[1], f128_mul_hd(lambda, meta.h_res4[3]));
                    prefetched_msg = {g1, gi};
                    have_prefetched_msg = true;
                } else {
                    if (state.max_tot() > 0) {
                        std::vector<uint64_t> max_cnts(gh);
                        uint64_t tot_max = 0;
                        for (uint32_t g = 0; g < gh; g++) {
                            max_cnts[g] = std::max(state.lens02[g], state.lens13[g]);
                            tot_max += max_cnts[g];
                        }
                        build_gkr_block_schedule(max_cnts.data(), gh, tot_max, 4096ull, tmp_tasks);
                        size_t off_o02 = 0, off_o13 = 0, off_tasks = 0;
                        meta.begin_pack();
                        if (int rc = meta.push_slice(state.offs02.data(), gh + 1, off_o02)) return rc;
                        if (int rc = meta.push_slice(state.offs13.data(), gh + 1, off_o13)) return rc;
                        if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
                        if (int rc = meta.upload(stream)) return rc;
                        gkr_last_layer_r0_fold_and_r1_msg_kernel<false><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
                            d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, gh,
                            meta.dev_ptr<uint64_t>(off_o02), meta.dev_ptr<uint64_t>(off_o13),
                            meta.dev_ptr<GkrBlockTask>(off_tasks), alpha, beta, rho0,
                            ping_ptrs[0], ping_ptrs[1], ping_ptrs[2], ping_ptrs[3],
                            0ull, nullptr, nullptr, 0u, nullptr);
                    }
                    if (1u < k) {
                        if (int rc = pull_four_to_host(state, hcur)) return rc;
                        d_ping.reset();
                        on_host = true;
                    } else if (state.max_tot() > 0) {
                        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                    }
                }
            }
            start_round = 1;
        }

        // Unified GPU-fused-ping-pong -> Host fast-path loop for rounds i = start_round .. k - 1
        for (uint32_t i = start_round; i < k; i++) {
            if (!on_host) {
                if (!have_prefetched_msg) {
                    if (state.rows < 2ull || state.max_tot() <= GKR_HOST_CUTOFF) {
                        if (int rc = pull_four_to_host(state, hcur)) return rc;
                        d_ping.reset();
                        d_pong.reset();
                        layer_l.reset();
                        layer_r.reset();
                        on_host = true;
                    } else {
                        uint64_t pr = state.rows / 2ull;
                        uint32_t cur_ng = (uint32_t)state.lens02.size();
                        const F128* eq_pt_ptr = (i + 1u < k) ? (r_pt.data() + i + 1u) : nullptr;
                        size_t eq_pt_len = (i + 1u < k) ? (k - i - 1u) : 0u;
                        F128 tail_mass{0, 0};
                        F128 res4[4]{};

                        uint64_t sg_lp = (cur_ng == 1u)
                            ? std::min<uint64_t>((std::max(state.lens02[0], state.lens13[0]) + 1ull) >> 1, pr)
                            : 0ull;
                        if (cur_ng == 1u && eq_pt_len <= 16u && sg_lp <= GKR_SINGLE_BLOCK_MAX_PAIRS) {
                            tail_mass = f128_add_hd(f128_one(), gkr_eq_prefix_sum_hd(eq_pt_ptr, eq_pt_len, sg_lp));
                            if (sg_lp > 0ull) {
                                GkrSmallEqPt eq_small{};
                                for (size_t j = 0; j < eq_pt_len; ++j) eq_small.pt[j] = eq_pt_ptr[j];
                                uint32_t n_lo_s = (uint32_t)(eq_pt_len >> 1);
                                uint32_t n_hi_s = (uint32_t)(eq_pt_len - n_lo_s);
                                gkr_gv_msg_single_group_small_kernel<0><<<1, 256, 0, stream>>>(
                                    state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                    state.lens02[0], state.lens13[0], sg_lp,
                                    eq_small, n_lo_s, n_hi_s, meta.d_res4.ptr);
                                UNION_CUDA_TRY(cudaMemcpyAsync(meta.h_res4, meta.d_res4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                                for (int m = 0; m < 4; m++) res4[m] = meta.h_res4[m];
                            }
                        } else {
                            size_t n_lo = 0;
                            uint64_t total_pairs = 0;
                            prepare_msg_eq_and_tasks(
                                state.lens02, state.lens13, pr, eq_pt_ptr, eq_pt_len,
                                n_lo, tail_mass, total_pairs, tmp_tasks);
                            if (total_pairs > 0) {
                                size_t off_l02 = 0, off_o02 = 0, off_l13 = 0, off_o13 = 0;
                                size_t off_eq_lo = 0, off_eq_hi = 0;
                                meta.begin_pack();
                                if (int rc = meta.push_slice(state.lens02.data(), cur_ng, off_l02)) return rc;
                                if (int rc = meta.push_slice(state.offs02.data(), cur_ng + 1, off_o02)) return rc;
                                if (int rc = meta.push_slice(state.lens13.data(), cur_ng, off_l13)) return rc;
                                if (int rc = meta.push_slice(state.offs13.data(), cur_ng + 1, off_o13)) return rc;
                                if (int rc = meta.push_slice(eq_lo_h.data(), eq_lo_h.size(), off_eq_lo)) return rc;
                                if (int rc = meta.push_slice(eq_hi_h.data(), eq_hi_h.size(), off_eq_hi)) return rc;
                                if (cur_ng > 1u && total_pairs <= GKR_SINGLE_BLOCK_MAX_PAIRS) {
                                    auto work_offs = prefix_offsets_u64(pair_cnts_h);
                                    size_t off_wo = 0;
                                    if (int rc = meta.push_slice(work_offs.data(), cur_ng + 1, off_wo)) return rc;
                                    if (int rc = meta.upload(stream)) return rc;
                                    gkr_gv_msg_coop_single_block_kernel<0><<<1, 256, 0, stream>>>(
                                        state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                        meta.dev_ptr<uint64_t>(off_l02), meta.dev_ptr<uint64_t>(off_o02),
                                        meta.dev_ptr<uint64_t>(off_l13), meta.dev_ptr<uint64_t>(off_o13),
                                        meta.dev_ptr<uint64_t>(off_wo), cur_ng, total_pairs, pr,
                                        meta.dev_ptr<F128>(off_eq_lo), meta.dev_ptr<F128>(off_eq_hi),
                                        (uint32_t)n_lo, meta.d_res4.ptr);
                                } else {
                                    size_t off_tasks = 0;
                                    if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
                                    if (int rc = meta.upload(stream)) return rc;
                                    UNION_CUDA_TRY(cudaMemsetAsync(meta.d_res4.ptr, 0, 4 * sizeof(F128), stream));
                                    gkr_gv_message_rows_kernel<0><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
                                        state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                        meta.dev_ptr<uint64_t>(off_l02), meta.dev_ptr<uint64_t>(off_o02),
                                        meta.dev_ptr<uint64_t>(off_l13), meta.dev_ptr<uint64_t>(off_o13),
                                        meta.dev_ptr<GkrBlockTask>(off_tasks), pr,
                                        meta.dev_ptr<F128>(off_eq_lo), meta.dev_ptr<F128>(off_eq_hi),
                                        (uint32_t)n_lo, meta.d_res4.ptr);
                                }
                                UNION_CUDA_TRY(cudaMemcpyAsync(meta.h_res4, meta.d_res4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                                for (int m = 0; m < 4; m++) res4[m] = meta.h_res4[m];
                            }
                        }
                        prefetched_msg.first = f128_add_hd(f128_add_hd(res4[0], fast_affine::fa_mul_host(lambda, res4[2])),
                                                           fast_affine::fa_mul_host(one_plus_lam, tail_mass));
                        prefetched_msg.second = f128_add_hd(res4[1], fast_affine::fa_mul_host(lambda, res4[3]));
                        have_prefetched_msg = true;
                    }
                }

                if (!on_host) {
                    std::pair<F128, F128> msg = prefetched_msg;
                    have_prefetched_msg = false;
                    ch.observe_f128(blake3_ch::ChF128{msg.first.lo, msg.first.hi});
                    ch.observe_f128(blake3_ch::ChF128{msg.second.lo, msg.second.hi});
                    F128 rho{};
                    if (int rc = grind_sample_bits(grinding.round_bits, rho)) return rc;
                    lp.rounds.push_back(msg);
                    r_prime.push_back(rho);

                    // Compute folded metadata (state.rows >= 2 guaranteed on GPU path)
                    uint32_t cur_ng = (uint32_t)state.lens02.size();
                    GkrFourState nxt;
                    nxt.rows = state.rows / 2ull;
                    nxt.lens02.resize(cur_ng);
                    nxt.lens13.resize(cur_ng);
                    for (uint32_t g = 0; g < cur_ng; g++) {
                        nxt.lens02[g] = (state.lens02[g] + 1ull) >> 1;
                        nxt.lens13[g] = (state.lens13[g] + 1ull) >> 1;
                    }
                    nxt.offs02 = prefix_offsets_u64(nxt.lens02);
                    nxt.offs13 = prefix_offsets_u64(nxt.lens13);
                    nxt.total02 = nxt.offs02.back();
                    nxt.total13 = nxt.offs13.back();

                    int dst_buf = (active_buf == 0) ? 1 : 0;
                    F128** dst_ptrs = (dst_buf == 0) ? ping_ptrs : pong_ptrs;
                    DevBuf<F128>& dst_flat = (dst_buf == 0) ? d_ping : d_pong;
                    if (dst_flat.ptr == nullptr && nxt.max_tot() > 0) {
                        if (int rc = alloc_flat_four(dst_flat, nxt.total02, nxt.total13, dst_ptrs)) return rc;
                    }
                    for (int m = 0; m < 4; m++) nxt.ptr[m] = dst_ptrs[m];

                    bool fuse_next = (i + 1u < k) && (nxt.rows >= 2ull) && (nxt.max_tot() > GKR_HOST_CUTOFF);
                    if (fuse_next) {
                        uint64_t pr_next = nxt.rows / 2ull;
                        const F128* eq_pt_nxt = (i + 2u < k) ? (r_pt.data() + i + 2u) : nullptr;
                        size_t eq_pt_len_nxt = (i + 2u < k) ? (k - i - 2u) : 0u;
                        F128 tail_mass_nxt{0, 0};

                        uint64_t sg_lp_nxt = (cur_ng == 1u)
                            ? std::min<uint64_t>((std::max(nxt.lens02[0], nxt.lens13[0]) + 1ull) >> 1, pr_next)
                            : 0ull;
                        if (cur_ng == 1u && eq_pt_len_nxt <= 16u && sg_lp_nxt <= GKR_SINGLE_BLOCK_MAX_PAIRS) {
                            tail_mass_nxt = f128_add_hd(f128_one(), gkr_eq_prefix_sum_hd(eq_pt_nxt, eq_pt_len_nxt, sg_lp_nxt));
                            GkrSmallEqPt eq_small{};
                            for (size_t j = 0; j < eq_pt_len_nxt; ++j) eq_small.pt[j] = eq_pt_nxt[j];
                            uint32_t n_lo_s = (uint32_t)(eq_pt_len_nxt >> 1);
                            uint32_t n_hi_s = (uint32_t)(eq_pt_len_nxt - n_lo_s);
                            gkr_gv_fold4_single_group_small_kernel<true><<<1, 256, 0, stream>>>(
                                state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                state.lens02[0], state.lens13[0], rho,
                                dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3],
                                sg_lp_nxt, eq_small, n_lo_s, n_hi_s, meta.d_res4.ptr);
                        } else {
                            size_t n_lo = 0;
                            uint64_t total_pairs_nxt = 0;
                            prepare_msg_eq_and_tasks(
                                nxt.lens02, nxt.lens13, pr_next, eq_pt_nxt, eq_pt_len_nxt,
                                n_lo, tail_mass_nxt, total_pairs_nxt, tmp_tasks);

                            size_t off_il02 = 0, off_io02 = 0, off_il13 = 0, off_io13 = 0;
                            size_t off_oo02 = 0, off_oo13 = 0, off_eq_lo = 0, off_eq_hi = 0;
                            meta.begin_pack();
                            if (int rc = meta.push_slice(state.lens02.data(), cur_ng, off_il02)) return rc;
                            if (int rc = meta.push_slice(state.offs02.data(), cur_ng + 1, off_io02)) return rc;
                            if (int rc = meta.push_slice(state.lens13.data(), cur_ng, off_il13)) return rc;
                            if (int rc = meta.push_slice(state.offs13.data(), cur_ng + 1, off_io13)) return rc;
                            if (int rc = meta.push_slice(nxt.offs02.data(), cur_ng + 1, off_oo02)) return rc;
                            if (int rc = meta.push_slice(nxt.offs13.data(), cur_ng + 1, off_oo13)) return rc;
                            if (int rc = meta.push_slice(eq_lo_h.data(), eq_lo_h.size(), off_eq_lo)) return rc;
                            if (int rc = meta.push_slice(eq_hi_h.data(), eq_hi_h.size(), off_eq_hi)) return rc;
                            if (cur_ng > 1u && total_pairs_nxt <= GKR_SINGLE_BLOCK_MAX_PAIRS) {
                                auto work_offs = prefix_offsets_u64(pair_cnts_h);
                                size_t off_wo = 0;
                                if (int rc = meta.push_slice(work_offs.data(), cur_ng + 1, off_wo)) return rc;
                                if (int rc = meta.upload(stream)) return rc;
                                gkr_gv_fold4_coop_single_block_kernel<true><<<1, 256, 0, stream>>>(
                                    state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                    meta.dev_ptr<uint64_t>(off_il02), meta.dev_ptr<uint64_t>(off_io02),
                                    meta.dev_ptr<uint64_t>(off_il13), meta.dev_ptr<uint64_t>(off_io13),
                                    meta.dev_ptr<uint64_t>(off_oo02), meta.dev_ptr<uint64_t>(off_oo13),
                                    meta.dev_ptr<uint64_t>(off_wo), cur_ng, total_pairs_nxt, rho,
                                    dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3],
                                    pr_next, meta.dev_ptr<F128>(off_eq_lo), meta.dev_ptr<F128>(off_eq_hi),
                                    (uint32_t)n_lo, meta.d_res4.ptr);
                            } else {
                                size_t off_tasks = 0;
                                if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
                                if (int rc = meta.upload(stream)) return rc;
                                UNION_CUDA_TRY(cudaMemsetAsync(meta.d_res4.ptr, 0, 4 * sizeof(F128), stream));
                                gkr_gv_fold4_and_next_msg_kernel<true><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
                                    state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                    meta.dev_ptr<uint64_t>(off_il02), meta.dev_ptr<uint64_t>(off_io02),
                                    meta.dev_ptr<uint64_t>(off_il13), meta.dev_ptr<uint64_t>(off_io13),
                                    meta.dev_ptr<uint64_t>(off_oo02), meta.dev_ptr<uint64_t>(off_oo13),
                                    meta.dev_ptr<GkrBlockTask>(off_tasks), rho,
                                    dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3],
                                    pr_next, meta.dev_ptr<F128>(off_eq_lo), meta.dev_ptr<F128>(off_eq_hi),
                                    (uint32_t)n_lo, meta.d_res4.ptr);
                            }
                        }
                        UNION_CUDA_TRY(cudaMemcpyAsync(meta.h_res4, meta.d_res4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

                        prefetched_msg.first = f128_add_hd(f128_add_hd(meta.h_res4[0], fast_affine::fa_mul_host(lambda, meta.h_res4[2])),
                                                           fast_affine::fa_mul_host(one_plus_lam, tail_mass_nxt));
                        prefetched_msg.second = f128_add_hd(meta.h_res4[1], fast_affine::fa_mul_host(lambda, meta.h_res4[3]));
                        have_prefetched_msg = true;

                        if (active_buf == -1) {
                            layer_l.reset();
                            layer_r.reset();
                        }
                        state = std::move(nxt);
                        active_buf = dst_buf;
                    } else {
                        if (nxt.max_tot() > 0) {
                            if (cur_ng == 1u && nxt.max_tot() <= GKR_SINGLE_BLOCK_MAX_PAIRS) {
                                GkrSmallEqPt unused_eq{};
                                gkr_gv_fold4_single_group_small_kernel<false><<<1, 256, 0, stream>>>(
                                    state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                    state.lens02[0], state.lens13[0], rho,
                                    dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3],
                                    0ull, unused_eq, 0u, 0u, nullptr);
                            } else {
                                std::vector<uint64_t> max_cnts(cur_ng);
                                uint64_t tot_max = 0;
                                for (uint32_t g = 0; g < cur_ng; g++) {
                                    max_cnts[g] = std::max(nxt.lens02[g], nxt.lens13[g]);
                                    tot_max += max_cnts[g];
                                }
                                size_t off_il02 = 0, off_io02 = 0, off_il13 = 0, off_io13 = 0;
                                size_t off_oo02 = 0, off_oo13 = 0;
                                meta.begin_pack();
                                if (int rc = meta.push_slice(state.lens02.data(), cur_ng, off_il02)) return rc;
                                if (int rc = meta.push_slice(state.offs02.data(), cur_ng + 1, off_io02)) return rc;
                                if (int rc = meta.push_slice(state.lens13.data(), cur_ng, off_il13)) return rc;
                                if (int rc = meta.push_slice(state.offs13.data(), cur_ng + 1, off_io13)) return rc;
                                if (int rc = meta.push_slice(nxt.offs02.data(), cur_ng + 1, off_oo02)) return rc;
                                if (int rc = meta.push_slice(nxt.offs13.data(), cur_ng + 1, off_oo13)) return rc;
                                if (cur_ng > 1u && tot_max <= GKR_SINGLE_BLOCK_MAX_PAIRS) {
                                    auto work_offs = prefix_offsets_u64(max_cnts);
                                    size_t off_wo = 0;
                                    if (int rc = meta.push_slice(work_offs.data(), cur_ng + 1, off_wo)) return rc;
                                    if (int rc = meta.upload(stream)) return rc;
                                    gkr_gv_fold4_coop_single_block_kernel<false><<<1, 256, 0, stream>>>(
                                        state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                        meta.dev_ptr<uint64_t>(off_il02), meta.dev_ptr<uint64_t>(off_io02),
                                        meta.dev_ptr<uint64_t>(off_il13), meta.dev_ptr<uint64_t>(off_io13),
                                        meta.dev_ptr<uint64_t>(off_oo02), meta.dev_ptr<uint64_t>(off_oo13),
                                        meta.dev_ptr<uint64_t>(off_wo), cur_ng, tot_max, rho,
                                        dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3],
                                        0ull, nullptr, nullptr, 0u, nullptr);
                                } else {
                                    build_gkr_block_schedule(max_cnts.data(), cur_ng, tot_max, 4096ull, tmp_tasks);
                                    size_t off_tasks = 0;
                                    if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
                                    if (int rc = meta.upload(stream)) return rc;
                                    gkr_gv_fold4_and_next_msg_kernel<false><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
                                        state.ptr[0], state.ptr[1], state.ptr[2], state.ptr[3],
                                        meta.dev_ptr<uint64_t>(off_il02), meta.dev_ptr<uint64_t>(off_io02),
                                        meta.dev_ptr<uint64_t>(off_il13), meta.dev_ptr<uint64_t>(off_io13),
                                        meta.dev_ptr<uint64_t>(off_oo02), meta.dev_ptr<uint64_t>(off_oo13),
                                        meta.dev_ptr<GkrBlockTask>(off_tasks), rho,
                                        dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3],
                                        0ull, nullptr, nullptr, 0u, nullptr);
                                }
                            }
                        }
                        state = std::move(nxt);
                        active_buf = dst_buf;
                        if (i + 1u < k) {
                            if (int rc = pull_four_to_host(state, hcur)) return rc;
                            d_ping.reset();
                            d_pong.reset();
                            layer_l.reset();
                            layer_r.reset();
                            on_host = true;
                        } else if (state.max_tot() > 0) {
                            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                            layer_l.reset();
                            layer_r.reset();
                        }
                    }
                    continue;
                }
            }
            // Host fast-path for all remaining small rounds of layer k!
            std::vector<F128> eq_pt(r_pt.begin() + i + 1, r_pt.begin() + k);
            std::pair<F128, F128> msg = compute_gvec_message_host(hcur, lambda, eq_pt);
            ch.observe_f128(blake3_ch::ChF128{msg.first.lo, msg.first.hi});
            ch.observe_f128(blake3_ch::ChF128{msg.second.lo, msg.second.hi});
            F128 rho{};
            if (int rc = grind_sample_bits(grinding.round_bits, rho)) return rc;
            lp.rounds.push_back(msg);
            r_prime.push_back(rho);
            for (int m = 0; m < 4; m++) hcur[m] = fold_gvec_host(hcur[m], rho);
        }

        if (on_host) {
            lp.vl0 = hcur[0].val0(0);
            lp.vl1 = hcur[1].val0(0);
            lp.vr0 = hcur[2].val0(0);
            lp.vr1 = hcur[3].val0(0);
        } else {
            if (int rc = read_four_val0(state, lp)) return rc;
        }
        d_ping.reset();
        d_pong.reset();
        layer_l.reset();
        layer_r.reset();

        ch.observe_f128(blake3_ch::ChF128{lp.vl0.lo, lp.vl0.hi});
        ch.observe_f128(blake3_ch::ChF128{lp.vl1.lo, lp.vl1.hi});
        ch.observe_f128(blake3_ch::ChF128{lp.vr0.lo, lp.vr0.hi});
        ch.observe_f128(blake3_ch::ChF128{lp.vr1.lo, lp.vr1.hi});

        F128 c_k{};
        if (int rc = grind_sample_bits(grinding.close_bits, c_k)) return rc;
        claim_l = f128_add_hd(lp.vl0, f128_mul_hd(f128_add_hd(lp.vl0, lp.vl1), c_k));
        claim_r = f128_add_hd(lp.vr0, f128_mul_hd(f128_add_hd(lp.vr0, lp.vr1), c_k));
        r_prime.push_back(c_k);
        r_pt = std::move(r_prime);
    }

    // Build shared d_eq_row = eq(r_pt[0..nu]) ONCE and reuse across BOTH Step 6 & Step 7!
    uint32_t total_gather_slots = wiring.num_gathered_slots + wiring.num_public_col_slots;
    DevBuf<F128> d_eq_row(alloc);
    if (live_total > 0 || total_gather_slots > 0) {
        if (int rc = d_eq_row.allocate(alloc, rows_per_slot)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_row.ptr, r_pt.data(), (int)nu, stream)) return rc;
    }

    // 6. Final masked evals (f_eval, g_eval, s_sigma_eval) at `rho = r_pt`
    auto eq_hi_pt = build_eq_table_hd(r_pt.data() + nu, mu - nu);
    F128 s_sigma_eval{0, 0};
    if (live_total > 0) {
        build_gkr_block_schedule(mask_counts.data(), ng, live_total, 8192ull, tmp_tasks);
        size_t off_eq_hi = 0, off_tasks = 0;
        meta.begin_pack();
        if (int rc = meta.push_slice(eq_hi_pt.data(), eq_hi_pt.size(), off_eq_hi)) return rc;
        if (int rc = meta.push_slice(tmp_tasks.data(), tmp_tasks.size(), off_tasks)) return rc;
        if (int rc = meta.upload(stream)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(meta.d_res4.ptr, 0, sizeof(F128), stream));
        gkr_sparse_sigma_eval_kernel<0><<<(unsigned)tmp_tasks.size(), 256, 0, stream>>>(
            d_sigma, meta.dev_ptr<GkrBlockTask>(off_tasks), nu,
            d_eq_row.ptr, meta.dev_ptr<F128>(off_eq_hi), meta.d_res4.ptr);
        UNION_CUDA_TRY(cudaMemcpyAsync(&meta.h_res4[0], meta.d_res4.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        s_sigma_eval = meta.h_res4[0];
    }

    // live_eval & masked_id_eval on host (O(ng * nu) = trivial!)
    std::vector<F128> basis(mu);
    for (uint32_t j = 0; j < mu; j++) basis[j] = F128{1ull << j, 0ull};
    F128 lv{0, 0}, masked_id{0, 0};
    for (uint32_t q = 0; q < ng; q++) {
        uint64_t cnt = mask_counts[q];
        F128 eh = eq_hi_pt[q];
        F128 eps = gkr_eq_prefix_sum_hd(r_pt.data(), nu, cnt);
        lv = f128_add_hd(lv, f128_mul_hd(eh, eps));
        F128 tag_hi{0, 0};
        for (uint32_t j = nu; j < mu; j++) {
            if ((q >> (j - nu)) & 1u) tag_hi = f128_add_hd(tag_hi, basis[j]);
        }
        F128 id_lo = gkr_eq_prefix_id_sum_hd(r_pt.data(), nu, cnt, basis.data());
        masked_id = f128_add_hd(
            masked_id, f128_mul_hd(eh, f128_add_hd(f128_mul_hd(tag_hi, eps), id_lo)));
    }

    F128 tail = f128_add_hd(f128_mul_hd(f128_add_hd(beta, f128_one()), lv), f128_one());
    F128 f_eval = f128_add_hd(f128_add_hd(claim_l, f128_mul_hd(alpha, masked_id)), tail);
    F128 g_eval = f128_add_hd(f128_add_hd(claim_r, f128_mul_hd(alpha, s_sigma_eval)), tail);

    out_proof.gkr.f_eval = f_eval;
    out_proof.gkr.g_eval = g_eval;
    out_proof.gkr.s_sigma_eval = s_sigma_eval;
    ch.observe_f128(blake3_ch::ChF128{f_eval.lo, f_eval.hi});
    ch.observe_f128(blake3_ch::ChF128{g_eval.lo, g_eval.hi});
    ch.observe_f128(blake3_ch::ChF128{s_sigma_eval.lo, s_sigma_eval.hi});

    // Free sigma & gkr_slots right away before gather
    d_sigma_owned.reset();
    d_gkr_slots.reset();

    // 7. Gather + public_columns dot products over reused d_eq_row in ONE batched GPU launch!
    if (total_gather_slots > 0) {
        DevBuf<F128> d_dots(alloc);
        if (int rc = d_dots.allocate(alloc, total_gather_slots)) return rc;

        std::vector<uint64_t> h_qbases(total_gather_slots), h_lives(total_gather_slots);
        std::vector<uint32_t> h_iotas(total_gather_slots);
        uint64_t max_live = 0;
        for (uint32_t i = 0; i < wiring.num_gathered_slots; i++) {
            uint32_t iota = wiring.gathered_slots[i];
            h_iotas[i] = iota;
            h_qbases[i] = wiring.cell_slots[iota].dense_q_base;
            h_lives[i] = std::min<uint64_t>(wiring.cell_slots[iota].live_count, rows_per_slot);
            if (h_lives[i] > max_live) max_live = h_lives[i];
        }
        for (uint32_t i = 0; i < wiring.num_public_col_slots; i++) {
            uint32_t idx = wiring.num_gathered_slots + i;
            uint32_t iota = wiring.public_col_slots[i];
            h_iotas[idx] = iota;
            h_qbases[idx] = wiring.cell_slots[iota].dense_q_base;
            h_lives[idx] = std::min<uint64_t>(wiring.cell_slots[iota].live_count, rows_per_slot);
            if (h_lives[idx] > max_live) max_live = h_lives[idx];
        }

        size_t off_qbases = 0, off_lives = 0;
        meta.begin_pack();
        if (int rc = meta.push_slice(h_qbases.data(), total_gather_slots, off_qbases)) return rc;
        if (int rc = meta.push_slice(h_lives.data(), total_gather_slots, off_lives)) return rc;
        if (int rc = meta.upload(stream)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(d_dots.ptr, 0, total_gather_slots * sizeof(F128), stream));

        if (max_live > 0) {
            unsigned b_per_slot = (unsigned)std::min<uint64_t>(std::max<uint64_t>(1ull, (max_live + 4095ull) / 4096ull), 64ull);
            dim3 grid(b_per_slot, total_gather_slots);
            gkr_batched_dot_product_kernel<0><<<grid, 256, 0, stream>>>(
                d_q, d_eq_row.ptr, meta.dev_ptr<uint64_t>(off_qbases),
                meta.dev_ptr<uint64_t>(off_lives), total_gather_slots, d_dots.ptr);
        }

        std::vector<F128> h_dots(total_gather_slots, F128{0, 0});
        UNION_CUDA_TRY(cudaMemcpyAsync(h_dots.data(), d_dots.ptr, total_gather_slots * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));

        out_proof.gather.reserve(wiring.num_gathered_slots);
        out_claims.reserve(total_gather_slots);
        for (uint32_t idx = 0; idx < total_gather_slots; idx++) {
            F128 val = h_dots[idx];
            if (idx < wiring.num_gathered_slots) out_proof.gather.push_back(val);
            const auto& cs = wiring.cell_slots[h_iotas[idx]];
            PackedDirectClaimOut pd;
            pd.value = val;
            pd.point.resize(nu + col_bits_total);
            for (uint32_t j = 0; j < nu; j++) pd.point[j] = r_pt[j];
            uint64_t col_addr = cs.padded_word_base >> nu;
            for (uint32_t j = 0; j < col_bits_total; j++) {
                pd.point[nu + j] = ((col_addr >> j) & 1ull) ? f128_one() : F128{0, 0};
            }
            out_claims.push_back(std::move(pd));
        }
    }

    return 0;
}

} // namespace flock_union
