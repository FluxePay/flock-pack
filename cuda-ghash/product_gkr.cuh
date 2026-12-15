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
    if (r >= sl.live_count) {
        out_l = F128{1, 0};
        out_r = F128{1, 0};
        return;
    }
    F128 w{0, 0};
    if (sl.kind == FLOCK_CELL_GATE) w = d_q[sl.dense_q_base + r];
    else if (sl.kind == FLOCK_CELL_PUBLIC) w = d_public[((uint64_t)sl.ty_or_pub_idx << nu) + r];

    uint64_t x = ((uint64_t)gkr_slot << nu) + r;
    uint64_t sig = (uint64_t)d_sigma[x];
    F128 wb = f128_add(w, beta);
    out_l = f128_add(wb, ghash_mul_karatsuba(alpha, F128{x, 0ull}));
    out_r = f128_add(wb, ghash_mul_karatsuba(alpha, F128{sig, 0ull}));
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

// Fused leaf-to-V_{mu-1} kernel (high-bit group pairing: g in 0..ng/2 combines q=g and q=g+ng/2).
template <int Tag = 0>
__global__ void gkr_build_v_mu_minus_1_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t ng_half,
    const uint64_t* __restrict__ d_offsets_out,
    uint64_t total_out,
    F128 alpha,
    F128 beta,
    F128* __restrict__ d_l_out,
    F128* __restrict__ d_r_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < total_out; pos += stride) {
        // Binary search group g in 0..ng_half-1
        uint32_t lo = 0, hi = ng_half;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_offsets_out[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t r = pos - d_offsets_out[lo];
        F128 l0, r0, l1, r1;
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, lo, r, alpha, beta, l0, r0);
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, lo + ng_half, r, alpha, beta, l1, r1);
        d_l_out[pos] = ghash_mul_karatsuba(l0, l1);
        d_r_out[pos] = ghash_mul_karatsuba(r0, r1);
    }
}

// Build V_{k} from V_{k+1} (high-bit group pairing when ng >= 2, else single-group high-bit split).
template <int Tag = 0>
__global__ void gkr_build_prev_pair_multi_kernel(
    const F128* __restrict__ d_l_in,
    const F128* __restrict__ d_r_in,
    const uint64_t* __restrict__ d_lens_in,
    const uint64_t* __restrict__ d_offs_in,
    uint32_t gh,
    const uint64_t* __restrict__ d_offs_out,
    uint64_t total_out,
    F128* __restrict__ d_l_out,
    F128* __restrict__ d_r_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < total_out; pos += stride) {
        uint32_t lo = 0, hi = gh;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_offs_out[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t r = pos - d_offs_out[lo];
        F128 l0 = (r < d_lens_in[lo]) ? d_l_in[d_offs_in[lo] + r] : F128{1, 0};
        F128 r0 = (r < d_lens_in[lo]) ? d_r_in[d_offs_in[lo] + r] : F128{1, 0};
        F128 l1 = (r < d_lens_in[lo + gh]) ? d_l_in[d_offs_in[lo + gh] + r] : F128{1, 0};
        F128 r1 = (r < d_lens_in[lo + gh]) ? d_r_in[d_offs_in[lo + gh] + r] : F128{1, 0};
        d_l_out[pos] = ghash_mul_karatsuba(l0, l1);
        d_r_out[pos] = ghash_mul_karatsuba(r0, r1);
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
        F128 l0 = d_l_in[x];
        F128 r0 = d_r_in[x];
        F128 l1 = (x + h < len_in) ? d_l_in[x + h] : F128{1, 0};
        F128 r1 = (x + h < len_in) ? d_r_in[x + h] : F128{1, 0};
        d_l_out[x] = ghash_mul_karatsuba(l0, l1);
        d_r_out[x] = ghash_mul_karatsuba(r0, r1);
    }
}

// Compute sumcheck message over active pairs across groups (rows >= 2)
template <int Tag = 0>
__global__ void gkr_gv_message_rows_kernel(
    const F128* __restrict__ v0_buf, const uint64_t* __restrict__ v0_lens, const uint64_t* __restrict__ v0_offs,
    const F128* __restrict__ v1_buf, const uint64_t* __restrict__ v1_lens, const uint64_t* __restrict__ v1_offs,
    const F128* __restrict__ v2_buf, const uint64_t* __restrict__ v2_lens, const uint64_t* __restrict__ v2_offs,
    const F128* __restrict__ v3_buf, const uint64_t* __restrict__ v3_lens, const uint64_t* __restrict__ v3_offs,
    const uint64_t* __restrict__ d_pair_offs,
    uint32_t ng,
    uint64_t pr, // rows / 2
    uint64_t total_pairs,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_one_l,
    F128* __restrict__ d_inf_l,
    F128* __restrict__ d_one_r,
    F128* __restrict__ d_inf_r)
{
    __shared__ F128 s_ol[256], s_il[256], s_or[256], s_ir[256];
    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 ol{}, il{}, oor{}, ir{};

    auto load = [&](const F128* buf, const uint64_t* lens, const uint64_t* offs, uint32_t g, uint64_t row) -> F128 {
        return (row < lens[g]) ? buf[offs[g] + row] : F128{1, 0};
    };

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < total_pairs; pos += stride) {
        uint32_t lo = 0, hi = ng;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_pair_offs[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t p = pos - d_pair_offs[lo];
        uint64_t r0 = 2ull * p, r1 = r0 + 1ull;
        uint64_t x = (uint64_t)lo * pr + p;
        F128 ew = ghash_mul_karatsuba(d_eq_lo[x & lo_mask], d_eq_hi[x >> n_lo_bits]);

        F128 a0 = load(v0_buf, v0_lens, v0_offs, lo, r0), a1 = load(v0_buf, v0_lens, v0_offs, lo, r1);
        F128 b0 = load(v1_buf, v1_lens, v1_offs, lo, r0), b1 = load(v1_buf, v1_lens, v1_offs, lo, r1);
        F128 c0 = load(v2_buf, v2_lens, v2_offs, lo, r0), c1 = load(v2_buf, v2_lens, v2_offs, lo, r1);
        F128 d0 = load(v3_buf, v3_lens, v3_offs, lo, r0), d1 = load(v3_buf, v3_lens, v3_offs, lo, r1);

        f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
        f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
        f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
    }

    int tx = threadIdx.x;
    s_ol[tx] = f256_reduce(ol);
    s_il[tx] = f256_reduce(il);
    s_or[tx] = f256_reduce(oor);
    s_ir[tx] = f256_reduce(ir);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) {
            s_ol[tx] = f128_add(s_ol[tx], s_ol[tx + s]);
            s_il[tx] = f128_add(s_il[tx], s_il[tx + s]);
            s_or[tx] = f128_add(s_or[tx], s_or[tx + s]);
            s_ir[tx] = f128_add(s_ir[tx], s_ir[tx + s]);
        }
        __syncthreads();
    }
    if (tx == 0) {
        atomicXor((unsigned long long*)&d_one_l->lo, s_ol[0].lo);
        atomicXor((unsigned long long*)&d_one_l->hi, s_ol[0].hi);
        atomicXor((unsigned long long*)&d_inf_l->lo, s_il[0].lo);
        atomicXor((unsigned long long*)&d_inf_l->hi, s_il[0].hi);
        atomicXor((unsigned long long*)&d_one_r->lo, s_or[0].lo);
        atomicXor((unsigned long long*)&d_one_r->hi, s_or[0].hi);
        atomicXor((unsigned long long*)&d_inf_r->lo, s_ir[0].lo);
        atomicXor((unsigned long long*)&d_inf_r->hi, s_ir[0].hi);
    }
}

// Fold one GView (rows >= 2) into compacted output GVec
template <int Tag = 0>
__global__ void gkr_gv_fold_rows_kernel(
    const F128* __restrict__ in_buf,
    const uint64_t* __restrict__ in_lens,
    const uint64_t* __restrict__ in_offs,
    const uint64_t* __restrict__ out_offs,
    uint32_t ng,
    uint64_t total_out,
    F128 rho,
    F128* __restrict__ out_buf)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < total_out; pos += stride) {
        uint32_t lo = 0, hi = ng;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (out_offs[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t p = pos - out_offs[lo];
        uint64_t len = in_lens[lo];
        uint64_t off = in_offs[lo];
        F128 a = in_buf[off + 2ull * p];
        F128 b = (2ull * p + 1ull < len) ? in_buf[off + 2ull * p + 1ull] : F128{1, 0};
        out_buf[pos] = f128_add(a, ghash_mul_karatsuba(rho, f128_add(a, b)));
    }
}

// Streaming Round 0 message for last layer k = mu - 1 (computed directly from d_q + d_sigma!)
template <int Tag = 0>
__global__ void gkr_last_layer_r0_msg_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t ng_half,
    const uint64_t* __restrict__ d_pair_offs,
    uint64_t pr,
    uint64_t total_pairs,
    F128 alpha,
    F128 beta,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    uint32_t n_lo_bits,
    F128* __restrict__ d_one_l,
    F128* __restrict__ d_inf_l,
    F128* __restrict__ d_one_r,
    F128* __restrict__ d_inf_r)
{
    __shared__ F128 s_ol[256], s_il[256], s_or[256], s_ir[256];
    uint64_t lo_mask = (1ull << n_lo_bits) - 1ull;
    F256 ol{}, il{}, oor{}, ir{};

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < total_pairs; pos += stride) {
        uint32_t lo = 0, hi = ng_half;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_pair_offs[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t p = pos - d_pair_offs[lo];
        uint64_t r0 = 2ull * p, r1 = r0 + 1ull;
        uint64_t x = (uint64_t)lo * pr + p;
        F128 ew = ghash_mul_karatsuba(d_eq_lo[x & lo_mask], d_eq_hi[x >> n_lo_bits]);

        F128 a0, c0, a1, c1, b0, d0, b1, d1;
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, lo, r0, alpha, beta, a0, c0);
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, lo, r1, alpha, beta, a1, c1);
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, lo + ng_half, r0, alpha, beta, b0, d0);
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, lo + ng_half, r1, alpha, beta, b1, d1);

        f256_xor(ol, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(a1, b1)));
        f256_xor(il, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(a0, a1), f128_add(b0, b1))));
        f256_xor(oor, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(c1, d1)));
        f256_xor(ir, mul_unreduced_karatsuba(ew, ghash_mul_karatsuba(f128_add(c0, c1), f128_add(d0, d1))));
    }

    int tx = threadIdx.x;
    s_ol[tx] = f256_reduce(ol);
    s_il[tx] = f256_reduce(il);
    s_or[tx] = f256_reduce(oor);
    s_ir[tx] = f256_reduce(ir);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) {
            s_ol[tx] = f128_add(s_ol[tx], s_ol[tx + s]);
            s_il[tx] = f128_add(s_il[tx], s_il[tx + s]);
            s_or[tx] = f128_add(s_or[tx], s_or[tx + s]);
            s_ir[tx] = f128_add(s_ir[tx], s_ir[tx + s]);
        }
        __syncthreads();
    }
    if (tx == 0) {
        atomicXor((unsigned long long*)&d_one_l->lo, s_ol[0].lo);
        atomicXor((unsigned long long*)&d_one_l->hi, s_ol[0].hi);
        atomicXor((unsigned long long*)&d_inf_l->lo, s_il[0].lo);
        atomicXor((unsigned long long*)&d_inf_l->hi, s_il[0].hi);
        atomicXor((unsigned long long*)&d_one_r->lo, s_or[0].lo);
        atomicXor((unsigned long long*)&d_one_r->hi, s_or[0].hi);
        atomicXor((unsigned long long*)&d_inf_r->lo, s_ir[0].lo);
        atomicXor((unsigned long long*)&d_inf_r->hi, s_ir[0].hi);
    }
}

// Streaming Round 0 fold for last layer k = mu - 1: folds leaves directly into `cur[0..3]`
template <int Side> // Side=0 -> l0v & r0v; Side=1 -> l1v & r1v
__global__ void gkr_last_layer_r0_fold_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_public,
    const uint32_t* __restrict__ d_sigma,
    const GkrSlotDevice* __restrict__ d_gkr_slots,
    uint32_t nu,
    uint32_t gkr_slot_off,
    uint32_t ng_half,
    const uint64_t* __restrict__ out_offs,
    uint64_t total_out,
    F128 alpha,
    F128 beta,
    F128 rho,
    F128* __restrict__ d_l_out,
    F128* __restrict__ d_r_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < total_out; pos += stride) {
        uint32_t lo = 0, hi = ng_half;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (out_offs[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t p = pos - out_offs[lo];
        uint32_t gslot = lo + gkr_slot_off;
        F128 l0, r0, l1, r1;
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, gslot, 2ull * p, alpha, beta, l0, r0);
        gkr_eval_leaf_pair(d_q, d_public, d_sigma, d_gkr_slots, nu, gslot, 2ull * p + 1ull, alpha, beta, l1, r1);
        d_l_out[pos] = f128_add(l0, ghash_mul_karatsuba(rho, f128_add(l0, l1)));
        d_r_out[pos] = f128_add(r0, ghash_mul_karatsuba(rho, f128_add(r0, r1)));
    }
}

// Sparse masked sigma eval at `rho`: Sum_{live (g, r)} eq_hi[g] * eq_lo[r] * F128(sigma[(g<<nu)+r], 0)
template <int Tag = 0>
__global__ void gkr_sparse_sigma_eval_kernel(
    const uint32_t* __restrict__ d_sigma,
    const uint64_t* __restrict__ d_offs,
    uint32_t ng,
    uint32_t nu,
    uint64_t live_total,
    const F128* __restrict__ d_eq_lo,
    const F128* __restrict__ d_eq_hi,
    F128* __restrict__ d_out)
{
    __shared__ F128 s_acc[256];
    F256 acc{};
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t pos = tid; pos < live_total; pos += stride) {
        uint32_t lo = 0, hi = ng;
        while (lo + 1u < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_offs[mid] <= pos) lo = mid;
            else hi = mid;
        }
        uint64_t r = pos - d_offs[lo];
        uint64_t x = ((uint64_t)lo << nu) + r;
        uint32_t s = d_sigma[x];
        F128 ew = ghash_mul_karatsuba(d_eq_hi[lo], d_eq_lo[r]);
        f256_xor(acc, mul_unreduced_karatsuba(ew, F128{(uint64_t)s, 0ull}));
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
        return f128_mul_hd(hi[ba], f128_add_hd(plo[rb], plo[ra]));
    }
    F128 acc = f128_mul_hd(hi[ba], f128_add_hd(lo_tot, plo[ra]));
    acc = f128_add_hd(acc, f128_mul_hd(f128_add_hd(phi[bb], phi[ba + 1]), lo_tot));
    if (rb > 0) {
        acc = f128_add_hd(acc, f128_mul_hd(hi[bb], plo[rb]));
    }
    return acc;
}

inline F128 gkr_eq_prefix_sum_hd(const F128* p, size_t len, uint64_t n) {
    if (len < 64 && n >= (1ull << len)) return f128_one();
    F128 acc{0, 0};
    F128 run = f128_one();
    for (int j = (int)len - 1; j >= 0; j--) {
        if ((n >> j) & 1ull) {
            acc = f128_add_hd(acc, f128_mul_hd(run, f128_add_hd(f128_one(), p[j])));
            run = f128_mul_hd(run, p[j]);
        } else {
            run = f128_mul_hd(run, f128_add_hd(f128_one(), p[j]));
        }
    }
    return acc;
}

inline F128 gkr_eq_prefix_id_sum_hd(const F128* p, size_t nv, uint64_t n, const F128* basis) {
    if (nv < 64 && n >= (1ull << nv)) {
        F128 acc{0, 0};
        for (size_t j = 0; j < nv; j++) acc = f128_add_hd(acc, f128_mul_hd(basis[j], p[j]));
        return acc;
    }
    F128 acc{0, 0};
    F128 run = f128_one();
    for (int t = (int)nv - 1; t >= 0; t--) {
        if ((n >> t) & 1ull) {
            F128 cube = f128_mul_hd(run, f128_add_hd(f128_one(), p[t]));
            F128 idsum{0, 0};
            for (int j = 0; j < (int)nv; j++) {
                if (j > t) {
                    if ((n >> j) & 1ull) idsum = f128_add_hd(idsum, basis[j]);
                } else if (j < t) {
                    idsum = f128_add_hd(idsum, f128_mul_hd(basis[j], p[j]));
                }
            }
            acc = f128_add_hd(acc, f128_mul_hd(cube, idsum));
            run = f128_mul_hd(run, p[t]);
        } else {
            run = f128_mul_hd(run, f128_add_hd(f128_one(), p[t]));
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
        F128 tail_mass{0, 0}, ol{0, 0}, il{0, 0}, oor{0, 0}, ir{0, 0};
        for (size_t g = 0; g < ng; g++) {
            uint64_t lmax = std::max<uint64_t>(std::max<uint64_t>(vs[0].lens[g], vs[1].lens[g]),
                                               std::max<uint64_t>(vs[2].lens[g], vs[3].lens[g]));
            uint64_t lp = std::min<uint64_t>((lmax + 1ull) / 2ull, pr);
            tail_mass = f128_add_hd(tail_mass, range_eq_sum_hd(eq_lo, eq_hi, plo, phi, g * pr + lp, (g + 1) * pr));
            for (uint64_t p = 0; p < lp; p++) {
                uint64_t x = g * pr + p;
                F128 ew = f128_mul_hd(eq_lo[x % eq_lo.size()], eq_hi[x / eq_lo.size()]);
                F128 a0 = vs[0].load(g, 2 * p), a1 = vs[0].load(g, 2 * p + 1);
                F128 b0 = vs[1].load(g, 2 * p), b1 = vs[1].load(g, 2 * p + 1);
                F128 c0 = vs[2].load(g, 2 * p), c1 = vs[2].load(g, 2 * p + 1);
                F128 d0 = vs[3].load(g, 2 * p), d1 = vs[3].load(g, 2 * p + 1);
                ol = f128_add_hd(ol, f128_mul_hd(ew, f128_mul_hd(a1, b1)));
                il = f128_add_hd(il, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(a0, a1), f128_add_hd(b0, b1))));
                oor = f128_add_hd(oor, f128_mul_hd(ew, f128_mul_hd(c1, d1)));
                ir = f128_add_hd(ir, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(c0, c1), f128_add_hd(d0, d1))));
            }
        }
        return {f128_add_hd(f128_add_hd(ol, f128_mul_hd(lambda, oor)), f128_mul_hd(one_plus_lam, tail_mass)),
                f128_add_hd(il, f128_mul_hd(lambda, ir))};
    } else {
        F128 ol{0, 0}, il{0, 0}, oor{0, 0}, ir{0, 0};
        for (size_t x = 0; x < ng / 2; x++) {
            F128 a0 = vs[0].val0(2 * x), a1 = vs[0].val0(2 * x + 1);
            F128 b0 = vs[1].val0(2 * x), b1 = vs[1].val0(2 * x + 1);
            F128 c0 = vs[2].val0(2 * x), c1 = vs[2].val0(2 * x + 1);
            F128 d0 = vs[3].val0(2 * x), d1 = vs[3].val0(2 * x + 1);
            F128 ew = f128_mul_hd(eq_lo[x % eq_lo.size()], eq_hi[x / eq_lo.size()]);
            ol = f128_add_hd(ol, f128_mul_hd(ew, f128_mul_hd(a1, b1)));
            il = f128_add_hd(il, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(a0, a1), f128_add_hd(b0, b1))));
            oor = f128_add_hd(oor, f128_mul_hd(ew, f128_mul_hd(c1, d1)));
            ir = f128_add_hd(ir, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(c0, c1), f128_add_hd(d0, d1))));
        }
        return {f128_add_hd(ol, f128_mul_hd(lambda, oor)),
                f128_add_hd(il, f128_mul_hd(lambda, ir))};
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
                out.buf[ooff + p] = f128_add_hd(a, f128_mul_hd(rho, f128_add_hd(a, b)));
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
                out.buf.push_back(f128_add_hd(a, f128_mul_hd(rho, f128_add_hd(a, b))));
                out.lens[j] = 1;
            }
        }
        out.offsets = prefix_offsets_u64(out.lens);
        out.total = out.offsets.back();
    }
    return out;
}

// ---- Helper to compute gv_message on GPU or host for small arrays ----------

inline int compute_gview_message(
    const GViewGpu* vs[4],
    F128 lambda,
    const std::vector<F128>& pt,
    std::pair<F128, F128>& out_msg,
    const fast_affine::FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    uint64_t rows = vs[0]->rows;
    size_t ng = vs[0]->lens.size();
    F128 one_plus_lam = f128_add_hd(f128_one(), lambda);

    size_t n_hi = 0, n_lo = 0;
    split_eq_lengths(pt.size(), 16, n_hi, n_lo);
    auto eq_lo = build_eq_table_hd(pt.data(), n_lo);
    auto eq_hi = build_eq_table_hd(pt.data() + n_lo, n_hi);

    if (rows >= 2) {
        std::vector<F128> plo(eq_lo.size() + 1, F128{0, 0});
        for (size_t i = 0; i < eq_lo.size(); i++) plo[i + 1] = f128_add_hd(plo[i], eq_lo[i]);
        std::vector<F128> phi(eq_hi.size() + 1, F128{0, 0});
        for (size_t i = 0; i < eq_hi.size(); i++) phi[i + 1] = f128_add_hd(phi[i], eq_hi[i]);

        uint64_t pr = rows / 2ull;
        std::vector<uint64_t> pair_offs(ng + 1, 0ull);
        F128 tail_mass{0, 0};
        for (size_t g = 0; g < ng; g++) {
            uint64_t lmax = std::max<uint64_t>(std::max<uint64_t>(vs[0]->lens[g], vs[1]->lens[g]),
                                               std::max<uint64_t>(vs[2]->lens[g], vs[3]->lens[g]));
            uint64_t lp = std::min<uint64_t>((lmax + 1ull) / 2ull, pr);
            pair_offs[g + 1] = pair_offs[g] + lp;
            tail_mass = f128_add_hd(
                tail_mass, range_eq_sum_hd(eq_lo, eq_hi, plo, phi, g * pr + lp, (g + 1) * pr));
        }
        uint64_t total_pairs = pair_offs.back();
        F128 ol{0, 0}, il{0, 0}, oor{0, 0}, ir{0, 0};

        if (total_pairs > 0) {
            if (total_pairs >= 4096ull) {
                DevBuf<uint64_t> dv_l[4] = {DevBuf<uint64_t>(alloc), DevBuf<uint64_t>(alloc), DevBuf<uint64_t>(alloc), DevBuf<uint64_t>(alloc)};
                DevBuf<uint64_t> dv_o[4] = {DevBuf<uint64_t>(alloc), DevBuf<uint64_t>(alloc), DevBuf<uint64_t>(alloc), DevBuf<uint64_t>(alloc)};
                for (int k = 0; k < 4; k++) {
                    if (int rc = dv_l[k].allocate(alloc, ng)) return rc;
                    if (int rc = dv_o[k].allocate(alloc, ng + 1)) return rc;
                    UNION_CUDA_TRY(cudaMemcpyAsync(dv_l[k].ptr, vs[k]->lens.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                    UNION_CUDA_TRY(cudaMemcpyAsync(dv_o[k].ptr, vs[k]->offsets.data(), (ng + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                }
                DevBuf<uint64_t> dpo(alloc);
                DevBuf<F128> dlo(alloc), dhi(alloc), d4(alloc);
                if (int rc = dpo.allocate(alloc, ng + 1)) return rc;
                if (int rc = dlo.allocate(alloc, eq_lo.size())) return rc;
                if (int rc = dhi.allocate(alloc, eq_hi.size())) return rc;
                if (int rc = d4.allocate(alloc, 4)) return rc;
                UNION_CUDA_TRY(cudaMemcpyAsync(dpo.ptr, pair_offs.data(), (ng + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(dlo.ptr, eq_lo.data(), eq_lo.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(dhi.ptr, eq_hi.data(), eq_hi.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemsetAsync(d4.ptr, 0, 4 * sizeof(F128), stream));

                unsigned grid = (unsigned)std::min<uint64_t>((total_pairs + 255) / 256, 2048);
                gkr_gv_message_rows_kernel<0><<<grid, 256, 0, stream>>>(
                    vs[0]->d_buf, dv_l[0].ptr, dv_o[0].ptr,
                    vs[1]->d_buf, dv_l[1].ptr, dv_o[1].ptr,
                    vs[2]->d_buf, dv_l[2].ptr, dv_o[2].ptr,
                    vs[3]->d_buf, dv_l[3].ptr, dv_o[3].ptr,
                    dpo.ptr, (uint32_t)ng, pr, total_pairs,
                    dlo.ptr, dhi.ptr, (uint32_t)n_lo,
                    &d4.ptr[0], &d4.ptr[1], &d4.ptr[2], &d4.ptr[3]);
                F128 res4[4]{};
                UNION_CUDA_TRY(cudaMemcpyAsync(res4, d4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                ol = res4[0]; il = res4[1]; oor = res4[2]; ir = res4[3];
            } else {
                std::vector<F128> hbufs[4];
                for (int k = 0; k < 4; k++) {
                    hbufs[k].resize(vs[k]->total);
                    if (vs[k]->total > 0) {
                        UNION_CUDA_TRY(cudaMemcpyAsync(hbufs[k].data(), vs[k]->d_buf, vs[k]->total * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    }
                }
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                auto hload = [&](int k, size_t g, uint64_t r) -> F128 {
                    return (r < vs[k]->lens[g]) ? hbufs[k][vs[k]->offsets[g] + r] : f128_one();
                };
                for (size_t g = 0; g < ng; g++) {
                    uint64_t lp = pair_offs[g + 1] - pair_offs[g];
                    for (uint64_t p = 0; p < lp; p++) {
                        uint64_t x = g * pr + p;
                        F128 ew = f128_mul_hd(eq_lo[x % eq_lo.size()], eq_hi[x / eq_lo.size()]);
                        F128 a0 = hload(0, g, 2 * p), a1 = hload(0, g, 2 * p + 1);
                        F128 b0 = hload(1, g, 2 * p), b1 = hload(1, g, 2 * p + 1);
                        F128 c0 = hload(2, g, 2 * p), c1 = hload(2, g, 2 * p + 1);
                        F128 d0 = hload(3, g, 2 * p), d1 = hload(3, g, 2 * p + 1);
                        ol = f128_add_hd(ol, f128_mul_hd(ew, f128_mul_hd(a1, b1)));
                        il = f128_add_hd(il, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(a0, a1), f128_add_hd(b0, b1))));
                        oor = f128_add_hd(oor, f128_mul_hd(ew, f128_mul_hd(c1, d1)));
                        ir = f128_add_hd(ir, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(c0, c1), f128_add_hd(d0, d1))));
                    }
                }
            }
        }
        out_msg.first = f128_add_hd(f128_add_hd(ol, f128_mul_hd(lambda, oor)),
                                    f128_mul_hd(one_plus_lam, tail_mass));
        out_msg.second = f128_add_hd(il, f128_mul_hd(lambda, ir));
    } else {
        // rows == 1: group-pair space
        std::vector<F128> hbufs[4];
        for (int k = 0; k < 4; k++) {
            hbufs[k].resize(vs[k]->total);
            if (vs[k]->total > 0) {
                UNION_CUDA_TRY(cudaMemcpyAsync(hbufs[k].data(), vs[k]->d_buf, vs[k]->total * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            }
        }
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        auto hval = [&](int k, size_t g) -> F128 {
            return (vs[k]->lens[g] > 0) ? hbufs[k][vs[k]->offsets[g]] : f128_one();
        };
        F128 ol{0, 0}, il{0, 0}, oor{0, 0}, ir{0, 0};
        for (size_t x = 0; x < ng / 2; x++) {
            F128 a0 = hval(0, 2 * x), a1 = hval(0, 2 * x + 1);
            F128 b0 = hval(1, 2 * x), b1 = hval(1, 2 * x + 1);
            F128 c0 = hval(2, 2 * x), c1 = hval(2, 2 * x + 1);
            F128 d0 = hval(3, 2 * x), d1 = hval(3, 2 * x + 1);
            F128 ew = f128_mul_hd(eq_lo[x % eq_lo.size()], eq_hi[x / eq_lo.size()]);
            ol = f128_add_hd(ol, f128_mul_hd(ew, f128_mul_hd(a1, b1)));
            il = f128_add_hd(il, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(a0, a1), f128_add_hd(b0, b1))));
            oor = f128_add_hd(oor, f128_mul_hd(ew, f128_mul_hd(c1, d1)));
            ir = f128_add_hd(ir, f128_mul_hd(ew, f128_mul_hd(f128_add_hd(c0, c1), f128_add_hd(d0, d1))));
        }
        out_msg.first = f128_add_hd(ol, f128_mul_hd(lambda, oor));
        out_msg.second = f128_add_hd(il, f128_mul_hd(lambda, ir));
    }
    return 0;
}

inline int fold_gview_gpu(
    const GViewGpu& v,
    F128 rho,
    GVecGpu& out,
    const fast_affine::FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    out.reset();
    size_t ng = v.lens.size();
    if (v.rows >= 2) {
        out.rows = v.rows / 2ull;
        out.lens.resize(ng);
        for (size_t g = 0; g < ng; g++) out.lens[g] = (v.lens[g] + 1ull) / 2ull;
        out.offsets = prefix_offsets_u64(out.lens);
        out.total = out.offsets.back();
        if (out.total == 0) return 0;

        if (int rc = out.d_buf.allocate(alloc, out.total)) return rc;
        DevBuf<uint64_t> dil(alloc), dio(alloc), doo(alloc);
        if (int rc = dil.allocate(alloc, ng)) return rc;
        if (int rc = dio.allocate(alloc, ng + 1)) return rc;
        if (int rc = doo.allocate(alloc, ng + 1)) return rc;
        UNION_CUDA_TRY(cudaMemcpyAsync(dil.ptr, v.lens.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(dio.ptr, v.offsets.data(), (ng + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(doo.ptr, out.offsets.data(), (ng + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

        unsigned grid = (unsigned)std::min<uint64_t>((out.total + 255) / 256, 2048);
        if (grid == 0) grid = 1;
        gkr_gv_fold_rows_kernel<0><<<grid, 256, 0, stream>>>(
            v.d_buf, dil.ptr, dio.ptr, doo.ptr, (uint32_t)ng, out.total, rho, out.d_buf.ptr);
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
    } else {
        size_t gh = ng / 2;
        std::vector<F128> hbuf(v.total);
        if (v.total > 0) {
            UNION_CUDA_TRY(cudaMemcpyAsync(hbuf.data(), v.d_buf, v.total * sizeof(F128), cudaMemcpyDeviceToHost, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }
        auto hval = [&](size_t g) -> F128 {
            return (v.lens[g] > 0) ? hbuf[v.offsets[g]] : f128_one();
        };
        out.rows = 1;
        out.lens.resize(gh);
        std::vector<F128> host_out;
        host_out.reserve(gh);
        for (size_t j = 0; j < gh; j++) {
            if (v.lens[2 * j] == 0 && v.lens[2 * j + 1] == 0) {
                out.lens[j] = 0;
            } else {
                F128 a = hval(2 * j), b = hval(2 * j + 1);
                host_out.push_back(f128_add_hd(a, f128_mul_hd(rho, f128_add_hd(a, b))));
                out.lens[j] = 1;
            }
        }
        out.offsets = prefix_offsets_u64(out.lens);
        out.total = out.offsets.back();
        if (out.total > 0) {
            if (int rc = out.d_buf.allocate(alloc, out.total)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(out.d_buf.ptr, host_out.data(), out.total * sizeof(F128), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        }
    }
    return 0;
}

inline F128 read_gview_val0(const GViewGpu& v, cudaStream_t stream) {
    if (v.lens[0] == 0) return f128_one();
    F128 val{};
    cudaMemcpyAsync(&val, v.d_buf + v.offsets[0], sizeof(F128), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return val;
}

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

    // 1. Ensure device `sigma` is ready (`pre_d_sigma` or upload / reconstruct from copy_classes)
    DevBuf<uint32_t> d_sigma_owned(alloc);
    const uint32_t* d_sigma = pre_d_sigma;
    if (!d_sigma) {
        if (int rc = d_sigma_owned.allocate(alloc, n_cells)) return rc;
        if (wiring.sigma && wiring.sigma_len == n_cells) {
            UNION_CUDA_TRY(cudaMemcpyAsync(d_sigma_owned.ptr, wiring.sigma, n_cells * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            UNION_CUDA_TRY(cudaStreamSynchronize(stream));
        } else if (wiring.copy_class_ptr && wiring.copy_class_cells) {
            unsigned g_init = (unsigned)std::min<uint64_t>((n_cells + 255) / 256, 4096);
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
    // Stack indexing: layers_l[d] = layer `mu - d`, for d = 1 .. mu (skip d=0 V_mu!)
    // Keep layer metadata DevBufs alive until the single sync at top_lhs/top_rhs so
    // all mu-1 tree-build kernels execute back-to-back without per-layer host syncs.
    std::vector<GVecGpu> layers_l(mu + 1);
    std::vector<GVecGpu> layers_r(mu + 1);
    std::vector<DevBuf<uint64_t>> tree_meta_bufs;
    tree_meta_bufs.reserve(mu * 3 + 2);
    {
        uint32_t gh = ng / 2;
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

        if (layers_l[1].total > 0) {
            if (int rc = layers_l[1].d_buf.allocate(alloc, layers_l[1].total)) return rc;
            if (int rc = layers_r[1].d_buf.allocate(alloc, layers_r[1].total)) return rc;
            tree_meta_bufs.emplace_back(alloc);
            auto& d_offs1 = tree_meta_bufs.back();
            if (int rc = d_offs1.allocate(alloc, gh + 1)) return rc;
            UNION_CUDA_TRY(cudaMemcpyAsync(d_offs1.ptr, layers_l[1].offsets.data(), (gh + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            unsigned grid = (unsigned)std::min<uint64_t>((layers_l[1].total + 255) / 256, 2048);
            if (grid == 0) grid = 1;
            gkr_build_v_mu_minus_1_kernel<0><<<grid, 256, 0, stream>>>(
                d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, gh,
                d_offs1.ptr, layers_l[1].total, alpha, beta,
                layers_l[1].d_buf.ptr, layers_r[1].d_buf.ptr);
        }
    }

    for (uint32_t d = 1; d < mu; d++) {
        const auto& pl = layers_l[d];
        const auto& pr_v = layers_r[d];
        auto& nl = layers_l[d + 1];
        auto& nr = layers_r[d + 1];
        if (pl.lens.size() >= 2) {
            uint32_t gh = (uint32_t)(pl.lens.size() / 2);
            nl.rows = pl.rows;
            nl.lens.resize(gh);
            for (uint32_t g = 0; g < gh; g++) nl.lens[g] = std::max(pl.lens[g], pl.lens[g + gh]);
            nl.offsets = prefix_offsets_u64(nl.lens);
            nl.total = nl.offsets.back();
            nr.rows = nl.rows; nr.lens = nl.lens; nr.offsets = nl.offsets; nr.total = nl.total;
            if (nl.total > 0) {
                if (int rc = nl.d_buf.allocate(alloc, nl.total)) return rc;
                if (int rc = nr.d_buf.allocate(alloc, nr.total)) return rc;
                tree_meta_bufs.emplace_back(alloc);
                tree_meta_bufs.emplace_back(alloc);
                tree_meta_bufs.emplace_back(alloc);
                size_t nb = tree_meta_bufs.size();
                auto& dli = tree_meta_bufs[nb - 3];
                auto& doi = tree_meta_bufs[nb - 2];
                auto& doo = tree_meta_bufs[nb - 1];
                if (int rc = dli.allocate(alloc, pl.lens.size())) return rc;
                if (int rc = doi.allocate(alloc, pl.offsets.size())) return rc;
                if (int rc = doo.allocate(alloc, nl.offsets.size())) return rc;
                UNION_CUDA_TRY(cudaMemcpyAsync(dli.ptr, pl.lens.data(), pl.lens.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(doi.ptr, pl.offsets.data(), pl.offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                UNION_CUDA_TRY(cudaMemcpyAsync(doo.ptr, nl.offsets.data(), nl.offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                unsigned grid = (unsigned)std::min<uint64_t>((nl.total + 255) / 256, 2048);
                if (grid == 0) grid = 1;
                gkr_build_prev_pair_multi_kernel<0><<<grid, 256, 0, stream>>>(
                    pl.d_buf.ptr, pr_v.d_buf.ptr, dli.ptr, doi.ptr, gh,
                    doo.ptr, nl.total, nl.d_buf.ptr, nr.d_buf.ptr);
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
            if (lp > 0) {
                if (int rc = nl.d_buf.allocate(alloc, lp)) return rc;
                if (int rc = nr.d_buf.allocate(alloc, lp)) return rc;
                unsigned grid = (unsigned)std::min<uint64_t>((lp + 255) / 256, 2048);
                if (grid == 0) grid = 1;
                gkr_build_prev_pair_single_kernel<0><<<grid, 256, 0, stream>>>(
                    pl.d_buf.ptr, pr_v.d_buf.ptr, h, len, lp, nl.d_buf.ptr, nr.d_buf.ptr);
            }
        }
    }

    F128 top_lhs = f128_one();
    F128 top_rhs = f128_one();
    if (layers_l[mu].lens[0] > 0) {
        UNION_CUDA_TRY(cudaMemcpyAsync(&top_lhs, layers_l[mu].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
    }
    if (layers_r[mu].lens[0] > 0) {
        UNION_CUDA_TRY(cudaMemcpyAsync(&top_rhs, layers_r[mu].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
    }
    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
    tree_meta_bufs.clear();
    layers_l[mu].reset();
    layers_r[mu].reset();

    out_proof.gkr.top_lhs = top_lhs;
    out_proof.gkr.top_rhs = top_rhs;
    ch.observe_f128(blake3_ch::ChF128{top_lhs.lo, top_lhs.hi});
    ch.observe_f128(blake3_ch::ChF128{top_rhs.lo, top_rhs.hi});

    // 5. Run k = 0 .. mu - 1 layer reductions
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

        if (k + 1 < mu) {
            // Layers k = 0 .. mu - 2 read materialized V_{k+1} = layers[mu - 1 - k]
            uint32_t stack_idx = mu - 1 - k;
            GVecGpu layer_l = std::move(layers_l[stack_idx]);
            GVecGpu layer_r = std::move(layers_r[stack_idx]);
            GViewGpu l0v, l1v, r0v, r1v;
            gvec_split_views(layer_l, l0v, l1v);
            gvec_split_views(layer_r, r0v, r1v);

            GVecGpu cur[4];
            bool has_cur = false;
            bool on_host = false;
            GVecHost hcur[4];

            for (uint32_t i = 0; i < k; i++) {
                if (!on_host) {
                    const GViewGpu* vs[4];
                    GViewGpu cv[4];
                    if (!has_cur) {
                        vs[0] = &l0v; vs[1] = &l1v; vs[2] = &r0v; vs[3] = &r1v;
                    } else {
                        for (int m = 0; m < 4; m++) {
                            cv[m].d_buf = cur[m].d_buf.ptr;
                            cv[m].lens = cur[m].lens;
                            cv[m].offsets = cur[m].offsets;
                            cv[m].rows = cur[m].rows;
                            cv[m].total = cur[m].total;
                            vs[m] = &cv[m];
                        }
                    }
                    uint64_t max_tot = std::max(std::max(vs[0]->total, vs[1]->total),
                                                std::max(vs[2]->total, vs[3]->total));
                    if (max_tot <= 32768ull) {
                        for (int m = 0; m < 4; m++) {
                            hcur[m].rows = vs[m]->rows;
                            hcur[m].lens = vs[m]->lens;
                            hcur[m].offsets = vs[m]->offsets;
                            hcur[m].total = vs[m]->total;
                            hcur[m].buf.resize(vs[m]->total);
                            if (vs[m]->total > 0) {
                                UNION_CUDA_TRY(cudaMemcpyAsync(hcur[m].buf.data(), vs[m]->d_buf,
                                    vs[m]->total * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                            }
                        }
                        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                        for (int m = 0; m < 4; m++) cur[m].reset();
                        on_host = true;
                    } else {
                        std::vector<F128> eq_pt(r_pt.begin() + i + 1, r_pt.begin() + k);
                        std::pair<F128, F128> msg{};
                        if (int rc = compute_gview_message(vs, lambda, eq_pt, msg, alloc, stream)) return rc;
                        ch.observe_f128(blake3_ch::ChF128{msg.first.lo, msg.first.hi});
                        ch.observe_f128(blake3_ch::ChF128{msg.second.lo, msg.second.hi});
                        F128 rho{};
                        if (int rc = grind_sample_bits(grinding.round_bits, rho)) return rc;
                        lp.rounds.push_back(msg);
                        r_prime.push_back(rho);

                        GVecGpu nxt[4];
                        for (int m = 0; m < 4; m++) {
                            if (int rc = fold_gview_gpu(*vs[m], rho, nxt[m], alloc, stream)) return rc;
                        }
                        for (int m = 0; m < 4; m++) cur[m] = std::move(nxt[m]);
                        has_cur = true;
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
            } else if (!has_cur) {
                lp.vl0 = read_gview_val0(l0v, stream);
                lp.vl1 = read_gview_val0(l1v, stream);
                lp.vr0 = read_gview_val0(r0v, stream);
                lp.vr1 = read_gview_val0(r1v, stream);
            } else {
                lp.vl0 = (cur[0].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[0].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                lp.vl1 = (cur[1].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[1].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                lp.vr0 = (cur[2].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[2].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                lp.vr1 = (cur[3].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[3].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
            }
            for (int m = 0; m < 4; m++) cur[m].reset();
            layer_l.reset();
            layer_r.reset();
        } else {
            // Last layer k = mu - 1: all layers V_{0..mu-1} have been freed!
            // Stream V_mu on the fly for Round 0 message + Round 0 fold into `cur[0..3]`.
            uint32_t gh = ng / 2u;
            std::vector<uint64_t> l0_lens(mask_counts.begin(), mask_counts.begin() + gh);
            std::vector<uint64_t> l1_lens(mask_counts.begin() + gh, mask_counts.end());

            // Compute Round 0 message on V_mu directly from d_q + d_sigma
            {
                std::vector<F128> eq_pt(r_pt.begin() + 1, r_pt.begin() + k);
                size_t n_hi = 0, n_lo = 0;
                split_eq_lengths(eq_pt.size(), 16, n_hi, n_lo);
                auto eq_lo = build_eq_table_hd(eq_pt.data(), n_lo);
                auto eq_hi = build_eq_table_hd(eq_pt.data() + n_lo, n_hi);
                std::vector<F128> plo(eq_lo.size() + 1, F128{0, 0}), phi(eq_hi.size() + 1, F128{0, 0});
                for (size_t i = 0; i < eq_lo.size(); i++) plo[i + 1] = f128_add_hd(plo[i], eq_lo[i]);
                for (size_t i = 0; i < eq_hi.size(); i++) phi[i + 1] = f128_add_hd(phi[i], eq_hi[i]);

                uint64_t pr = rows_per_slot / 2ull;
                std::vector<uint64_t> pair_offs(gh + 1, 0ull);
                F128 tail_mass{0, 0};
                for (uint32_t g = 0; g < gh; g++) {
                    uint64_t lmax = std::max<uint64_t>(l0_lens[g], l1_lens[g]);
                    uint64_t lp_g = std::min<uint64_t>((lmax + 1ull) / 2ull, pr);
                    pair_offs[g + 1] = pair_offs[g] + lp_g;
                    tail_mass = f128_add_hd(
                        tail_mass, range_eq_sum_hd(eq_lo, eq_hi, plo, phi, (uint64_t)g * pr + lp_g, (uint64_t)(g + 1) * pr));
                }
                uint64_t total_pairs = pair_offs.back();
                F128 res4[4]{};
                if (total_pairs > 0) {
                    DevBuf<uint64_t> dpo(alloc);
                    DevBuf<F128> dlo(alloc), dhi(alloc), d4(alloc);
                    if (int rc = dpo.allocate(alloc, gh + 1)) return rc;
                    if (int rc = dlo.allocate(alloc, eq_lo.size())) return rc;
                    if (int rc = dhi.allocate(alloc, eq_hi.size())) return rc;
                    if (int rc = d4.allocate(alloc, 4)) return rc;
                    UNION_CUDA_TRY(cudaMemcpyAsync(dpo.ptr, pair_offs.data(), (gh + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                    UNION_CUDA_TRY(cudaMemcpyAsync(dlo.ptr, eq_lo.data(), eq_lo.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
                    UNION_CUDA_TRY(cudaMemcpyAsync(dhi.ptr, eq_hi.data(), eq_hi.size() * sizeof(F128), cudaMemcpyHostToDevice, stream));
                    UNION_CUDA_TRY(cudaMemsetAsync(d4.ptr, 0, 4 * sizeof(F128), stream));

                    unsigned grid = (unsigned)std::min<uint64_t>((total_pairs + 255) / 256, 2048);
                    gkr_last_layer_r0_msg_kernel<0><<<grid, 256, 0, stream>>>(
                        d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, gh,
                        dpo.ptr, pr, total_pairs, alpha, beta,
                        dlo.ptr, dhi.ptr, (uint32_t)n_lo,
                        &d4.ptr[0], &d4.ptr[1], &d4.ptr[2], &d4.ptr[3]);
                    UNION_CUDA_TRY(cudaMemcpyAsync(res4, d4.ptr, 4 * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                    UNION_CUDA_TRY(cudaStreamSynchronize(stream));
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

            // Round 0 fold directly from d_q + d_sigma into cur[0..3]
            GVecGpu cur[4];
            {
                F128 rho0 = r_prime[0];
                cur[0].rows = rows_per_slot / 2ull;
                cur[1].rows = rows_per_slot / 2ull;
                cur[0].lens.resize(gh);
                cur[1].lens.resize(gh);
                for (uint32_t g = 0; g < gh; g++) {
                    cur[0].lens[g] = (l0_lens[g] + 1ull) / 2ull;
                    cur[1].lens[g] = (l1_lens[g] + 1ull) / 2ull;
                }
                cur[0].offsets = prefix_offsets_u64(cur[0].lens);
                cur[1].offsets = prefix_offsets_u64(cur[1].lens);
                cur[0].total = cur[0].offsets.back();
                cur[1].total = cur[1].offsets.back();
                cur[2].rows = cur[0].rows; cur[2].lens = cur[0].lens; cur[2].offsets = cur[0].offsets; cur[2].total = cur[0].total;
                cur[3].rows = cur[1].rows; cur[3].lens = cur[1].lens; cur[3].offsets = cur[1].offsets; cur[3].total = cur[1].total;

                if (cur[0].total > 0) {
                    if (int rc = cur[0].d_buf.allocate(alloc, cur[0].total)) return rc;
                    if (int rc = cur[2].d_buf.allocate(alloc, cur[2].total)) return rc;
                    DevBuf<uint64_t> do0(alloc);
                    if (int rc = do0.allocate(alloc, gh + 1)) return rc;
                    UNION_CUDA_TRY(cudaMemcpyAsync(do0.ptr, cur[0].offsets.data(), (gh + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                    unsigned grid = (unsigned)std::min<uint64_t>((cur[0].total + 255) / 256, 2048);
                    gkr_last_layer_r0_fold_kernel<0><<<grid, 256, 0, stream>>>(
                        d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, 0u, gh,
                        do0.ptr, cur[0].total, alpha, beta, rho0, cur[0].d_buf.ptr, cur[2].d_buf.ptr);
                }
                if (cur[1].total > 0) {
                    if (int rc = cur[1].d_buf.allocate(alloc, cur[1].total)) return rc;
                    if (int rc = cur[3].d_buf.allocate(alloc, cur[3].total)) return rc;
                    DevBuf<uint64_t> do1(alloc);
                    if (int rc = do1.allocate(alloc, gh + 1)) return rc;
                    UNION_CUDA_TRY(cudaMemcpyAsync(do1.ptr, cur[1].offsets.data(), (gh + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                    unsigned grid = (unsigned)std::min<uint64_t>((cur[1].total + 255) / 256, 2048);
                    gkr_last_layer_r0_fold_kernel<1><<<grid, 256, 0, stream>>>(
                        d_q, d_public, d_sigma, d_gkr_slots.ptr, nu, gh, gh,
                        do1.ptr, cur[1].total, alpha, beta, rho0, cur[1].d_buf.ptr, cur[3].d_buf.ptr);
                }
                UNION_CUDA_TRY(cudaStreamSynchronize(stream));
            }

            // Remaining rounds i = 1 .. k - 1 of layer k = mu - 1 (pull to host once max_tot <= 8192)
            bool on_host_last = false;
            GVecHost hcur_last[4];
            for (uint32_t i = 1; i < k; i++) {
                if (!on_host_last) {
                    uint64_t max_tot = std::max(std::max(cur[0].total, cur[1].total),
                                                std::max(cur[2].total, cur[3].total));
                    if (max_tot <= 32768ull) {
                        for (int m = 0; m < 4; m++) {
                            hcur_last[m].rows = cur[m].rows;
                            hcur_last[m].lens = cur[m].lens;
                            hcur_last[m].offsets = cur[m].offsets;
                            hcur_last[m].total = cur[m].total;
                            hcur_last[m].buf.resize(cur[m].total);
                            if (cur[m].total > 0) {
                                UNION_CUDA_TRY(cudaMemcpyAsync(hcur_last[m].buf.data(), cur[m].d_buf.ptr,
                                    cur[m].total * sizeof(F128), cudaMemcpyDeviceToHost, stream));
                            }
                        }
                        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
                        for (int m = 0; m < 4; m++) cur[m].reset();
                        on_host_last = true;
                    } else {
                        GViewGpu cv[4];
                        const GViewGpu* vs[4];
                        for (int m = 0; m < 4; m++) {
                            cv[m].d_buf = cur[m].d_buf.ptr;
                            cv[m].lens = cur[m].lens;
                            cv[m].offsets = cur[m].offsets;
                            cv[m].rows = cur[m].rows;
                            cv[m].total = cur[m].total;
                            vs[m] = &cv[m];
                        }
                        std::vector<F128> eq_pt(r_pt.begin() + i + 1, r_pt.begin() + k);
                        std::pair<F128, F128> msg{};
                        if (int rc = compute_gview_message(vs, lambda, eq_pt, msg, alloc, stream)) return rc;
                        ch.observe_f128(blake3_ch::ChF128{msg.first.lo, msg.first.hi});
                        ch.observe_f128(blake3_ch::ChF128{msg.second.lo, msg.second.hi});
                        F128 rho{};
                        if (int rc = grind_sample_bits(grinding.round_bits, rho)) return rc;
                        lp.rounds.push_back(msg);
                        r_prime.push_back(rho);

                        GVecGpu nxt[4];
                        for (int m = 0; m < 4; m++) {
                            if (int rc = fold_gview_gpu(*vs[m], rho, nxt[m], alloc, stream)) return rc;
                        }
                        for (int m = 0; m < 4; m++) cur[m] = std::move(nxt[m]);
                        continue;
                    }
                }
                std::vector<F128> eq_pt(r_pt.begin() + i + 1, r_pt.begin() + k);
                std::pair<F128, F128> msg = compute_gvec_message_host(hcur_last, lambda, eq_pt);
                ch.observe_f128(blake3_ch::ChF128{msg.first.lo, msg.first.hi});
                ch.observe_f128(blake3_ch::ChF128{msg.second.lo, msg.second.hi});
                F128 rho{};
                if (int rc = grind_sample_bits(grinding.round_bits, rho)) return rc;
                lp.rounds.push_back(msg);
                r_prime.push_back(rho);
                for (int m = 0; m < 4; m++) hcur_last[m] = fold_gvec_host(hcur_last[m], rho);
            }
            if (on_host_last) {
                lp.vl0 = hcur_last[0].val0(0);
                lp.vl1 = hcur_last[1].val0(0);
                lp.vr0 = hcur_last[2].val0(0);
                lp.vr1 = hcur_last[3].val0(0);
            } else {
                lp.vl0 = (cur[0].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[0].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                lp.vl1 = (cur[1].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[1].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                lp.vr0 = (cur[2].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[2].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                lp.vr1 = (cur[3].lens[0] > 0) ? ([&](){ F128 v{}; cudaMemcpyAsync(&v, cur[3].d_buf.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream); cudaStreamSynchronize(stream); return v; })() : f128_one();
                for (int m = 0; m < 4; m++) cur[m].reset();
            }
        }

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

    // 6. Final masked evals (f_eval, g_eval, s_sigma_eval) at `rho = r_pt`
    F128 s_sigma_eval{0, 0};
    if (live_total > 0) {
        auto g_offs = prefix_offsets_u64(mask_counts);
        DevBuf<uint64_t> dgo(alloc);
        DevBuf<F128> dlo(alloc), dhi(alloc), d_res(alloc);
        if (int rc = dgo.allocate(alloc, ng + 1)) return rc;
        if (int rc = dlo.allocate(alloc, 1ull << nu)) return rc;
        if (int rc = dhi.allocate(alloc, ng)) return rc;
        if (int rc = d_res.allocate(alloc, 1)) return rc;
        UNION_CUDA_TRY(cudaMemcpyAsync(dgo.ptr, g_offs.data(), (ng + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        if (int rc = fast_affine::fa_build_eq_device(dlo.ptr, r_pt.data(), (int)nu, stream)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(dhi.ptr, r_pt.data() + nu, (int)(mu - nu), stream)) return rc;
        UNION_CUDA_TRY(cudaMemsetAsync(d_res.ptr, 0, sizeof(F128), stream));
        unsigned grid = (unsigned)std::min<uint64_t>((live_total + 255) / 256, 2048);
        gkr_sparse_sigma_eval_kernel<0><<<grid, 256, 0, stream>>>(
            d_sigma, dgo.ptr, ng, nu, live_total, dlo.ptr, dhi.ptr, d_res.ptr);
        UNION_CUDA_TRY(cudaMemcpyAsync(&s_sigma_eval, d_res.ptr, sizeof(F128), cudaMemcpyDeviceToHost, stream));
        UNION_CUDA_TRY(cudaStreamSynchronize(stream));
    }

    // live_eval & masked_id_eval on host (O(ng * nu) = trivial!)
    std::vector<F128> basis(mu);
    for (uint32_t j = 0; j < mu; j++) basis[j] = F128{1ull << j, 0ull};
    auto eq_hi_pt = build_eq_table_hd(r_pt.data() + nu, mu - nu);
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

    // 7. Gather + public_columns dot products over eq(r_pt[0..nu]) in ONE batched GPU launch!
    uint32_t total_gather_slots = wiring.num_gathered_slots + wiring.num_public_col_slots;
    if (total_gather_slots > 0) {
        DevBuf<F128> d_eq_row(alloc), d_dots(alloc);
        DevBuf<uint64_t> d_qbases(alloc), d_lives(alloc);
        if (int rc = d_eq_row.allocate(alloc, rows_per_slot)) return rc;
        if (int rc = d_dots.allocate(alloc, total_gather_slots)) return rc;
        if (int rc = d_qbases.allocate(alloc, total_gather_slots)) return rc;
        if (int rc = d_lives.allocate(alloc, total_gather_slots)) return rc;
        if (int rc = fast_affine::fa_build_eq_device(d_eq_row.ptr, r_pt.data(), (int)nu, stream)) return rc;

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

        UNION_CUDA_TRY(cudaMemsetAsync(d_dots.ptr, 0, total_gather_slots * sizeof(F128), stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_qbases.ptr, h_qbases.data(), total_gather_slots * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        UNION_CUDA_TRY(cudaMemcpyAsync(d_lives.ptr, h_lives.data(), total_gather_slots * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));

        if (max_live > 0) {
            unsigned b_per_slot = (unsigned)std::min<uint64_t>(std::max<uint64_t>(1ull, (max_live + 4095ull) / 4096ull), 64ull);
            dim3 grid(b_per_slot, total_gather_slots);
            gkr_batched_dot_product_kernel<0><<<grid, 256, 0, stream>>>(
                d_q, d_eq_row.ptr, d_qbases.ptr, d_lives.ptr, total_gather_slots, d_dots.ptr);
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
