// Blackwell (sm_120) CUDA implementation of BN254 MSM, GLV scaling/folding,
// batched multi-Miller loops, and GPU-resident GIPA prover sessions matching
// `cuda-ghash/bn254_ffi.h`.
//
// Design highlights:
//   * 2-slot non-blocking CUDA stream pool (`g_slots[2]`) with reusable device
//     workspaces and pinned host staging buffers (`cudaMallocHost`) for true
//     multi-stream overlap (`kzg_v || kzg_w`, `miller || msm`, `g2 || g1`).
//   * Zero global single-SRS caching: all device allocations are released via
//     `bn254_cuda_release_workspace()` or `bn254_cuda_session_destroy()`.
//   * 2-pair 4D-JSF G2 scaling/folding with psi^2 endomorphism 3-point SoA
//     tables, single block batch-inversion, and warp-uniform `g2_add_mixed`.
//   * 87-line minimal NAF Miller loop with coalesced SoA `uint4` line storage,
//     exact power-of-2 accumulator plans, and 2-stage SM-saturating reduction.
//   * `MSM_C = 13` (4096 buckets, 10 G1 / 5 G2 windows), sign-baked digits
//     (zero GLV in expand), fused pair bucket accumulation, 2-stage reduce.
#include "bn254_ffi.h"
#include "bn254_field.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

using namespace bn254;

namespace {

// ---- Cached Device Properties ----------------------------------------------

struct DeviceCaps {
    size_t vram_total = 0;
    int sm_count = 0;
};

static const DeviceCaps& get_device_caps() {
    static std::once_flag once;
    static DeviceCaps caps;
    std::call_once(once, []() {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            caps.vram_total = total_b;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&caps.sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
    });
    return caps;
}

// ---- Reusable Device & Pinned Host Buffers ---------------------------------

struct BufSlot {
    void* ptr = nullptr;
    size_t cap = 0;

    cudaError_t ensure(size_t bytes) {
        if (bytes == 0) return cudaSuccess;
        if (bytes <= cap) return cudaSuccess;
        if (ptr != nullptr) {
            cudaError_t err = cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
            if (err != cudaSuccess) return err;
        }
        cudaError_t err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            return err;
        }
        cap = bytes;
        return cudaSuccess;
    }

    void release() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

struct PinnedBuf {
    void* ptr = nullptr;
    size_t cap = 0;

    cudaError_t ensure(size_t bytes) {
        if (bytes == 0) return cudaSuccess;
        if (bytes <= cap) return cudaSuccess;
        if (ptr != nullptr) {
            cudaError_t err = cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
            if (err != cudaSuccess) return err;
        }
        cudaError_t err = cudaMallocHost(&ptr, bytes);
        if (err != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            return err;
        }
        cap = bytes;
        return cudaSuccess;
    }

    void release() {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

struct Bn254Workspace {
    BufSlot bases_a;
    BufSlot bases_b;
    BufSlot scalars;
    BufSlot expanded;
    BufSlot expanded_b;
    BufSlot digits;
    BufSlot counts;
    BufSlot offsets;
    BufSlot cursors;
    BufSlot block_sums;
    BufSlot sorted;
    BufSlot buckets;
    BufSlot buckets_b;
    BufSlot chunk_sum;
    BufSlot chunk_w;
    BufSlot chunk_sum_b;
    BufSlot chunk_w_b;
    BufSlot win_sums;
    BufSlot win_sums_b;
    BufSlot out_pt;
    BufSlot out_pt_b;

    BufSlot g2_decomps;
    BufSlot g2_table_u4;
    BufSlot g2_inf_flags;

    BufSlot fold_left;
    BufSlot fold_right;
    BufSlot fold_out;

    BufSlot miller_g1;
    BufSlot miller_g2;
    BufSlot miller_g1_ptrs;
    BufSlot miller_g2_ptrs;
    BufSlot miller_g2_inf;
    BufSlot miller_lines;
    BufSlot miller_prods;
    BufSlot miller_terms;
    BufSlot miller_plan;
    BufSlot miller_partials;
    BufSlot miller_stage1;
    BufSlot miller_acc;
    BufSlot val_c;
    BufSlot val_first_bad;

    void release_all() {
        bases_a.release();
        bases_b.release();
        scalars.release();
        expanded.release();
        expanded_b.release();
        digits.release();
        counts.release();
        offsets.release();
        cursors.release();
        block_sums.release();
        sorted.release();
        buckets.release();
        buckets_b.release();
        chunk_sum.release();
        chunk_w.release();
        chunk_sum_b.release();
        chunk_w_b.release();
        win_sums.release();
        win_sums_b.release();
        out_pt.release();
        out_pt_b.release();

        g2_decomps.release();
        g2_table_u4.release();
        g2_inf_flags.release();

        fold_left.release();
        fold_right.release();
        fold_out.release();

        miller_g1.release();
        miller_g2.release();
        miller_g1_ptrs.release();
        miller_g2_ptrs.release();
        miller_g2_inf.release();
        miller_lines.release();
        miller_prods.release();
        miller_terms.release();
        miller_plan.release();
        miller_partials.release();
        miller_stage1.release();
        miller_acc.release();
        val_c.release();
        val_first_bad.release();
    }
};

struct StreamSlot {
    std::mutex mu;
    cudaStream_t stream = nullptr;
    Bn254Workspace ws;
    PinnedBuf stage_h2d;
    PinnedBuf stage_d2h;

    cudaError_t ensure_stream() {
        if (stream != nullptr) return cudaSuccess;
        return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }

    void release_all() {
        ws.release_all();
        stage_h2d.release();
        stage_d2h.release();
    }
};

static StreamSlot g_slots[2];

struct SlotLease {
    StreamSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;

    static SlotLease acquire() {
        SlotLease lease;
        if (g_slots[0].mu.try_lock()) {
            lease.slot = &g_slots[0];
            lease.lock = std::unique_lock<std::mutex>(g_slots[0].mu, std::adopt_lock);
        } else if (g_slots[1].mu.try_lock()) {
            lease.slot = &g_slots[1];
            lease.lock = std::unique_lock<std::mutex>(g_slots[1].mu, std::adopt_lock);
        } else {
            lease.slot = &g_slots[0];
            lease.lock = std::unique_lock<std::mutex>(g_slots[0].mu);
        }
        return lease;
    }
};

inline int32_t map_cuda_err(cudaError_t err, StreamSlot* slot = nullptr) {
    if (err == cudaSuccess) return BN254_CUDA_OK;
    if (err == cudaErrorMemoryAllocation) {
        if (slot) slot->release_all();
        return BN254_CUDA_ERR_OOM;
    }
    return BN254_CUDA_ERR_CUDA;
}

#define CHECK_CUDA_SLOT(slot_ptr, expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) return map_cuda_err(_e, (slot_ptr)); \
} while (0)

// Helper: copy from host buffer to device via pinned staging if small enough.
static constexpr size_t MAX_PINNED_STAGE = 64ULL << 20;

inline cudaError_t copy_h2d_staged(
    void* dst_dev,
    const void* src_host,
    size_t bytes,
    PinnedBuf& stage,
    cudaStream_t stream)
{
    if (bytes == 0) return cudaSuccess;
    if (bytes <= MAX_PINNED_STAGE && stage.ensure(bytes) == cudaSuccess) {
        std::memcpy(stage.ptr, src_host, bytes);
        cudaError_t err = cudaMemcpyAsync(dst_dev, stage.ptr, bytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;
        return cudaSuccess;
    }
    return cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream);
}

// ---- Coalesced uint4 SoA Load/Store Helpers --------------------------------

BN254_HD uint4 fp_to_u4_lo(const Fp& a) {
    return make_uint4(
        (u32)a.limbs[0], (u32)(a.limbs[0] >> 32),
        (u32)a.limbs[1], (u32)(a.limbs[1] >> 32));
}

BN254_HD uint4 fp_to_u4_hi(const Fp& a) {
    return make_uint4(
        (u32)a.limbs[2], (u32)(a.limbs[2] >> 32),
        (u32)a.limbs[3], (u32)(a.limbs[3] >> 32));
}

BN254_HD Fp fp_from_u4(uint4 lo, uint4 hi) {
    return Fp{{
        (u64)lo.x | ((u64)lo.y << 32),
        (u64)lo.z | ((u64)lo.w << 32),
        (u64)hi.x | ((u64)hi.y << 32),
        (u64)hi.z | ((u64)hi.w << 32)
    }};
}

__device__ __forceinline__ uint4 ldg_u4(const uint4* ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void store_g2_soa(
    uint4* __restrict__ base,
    uint64_t stride,
    uint64_t idx,
    const G2Affine& p)
{
    base[0ULL * stride + idx] = fp_to_u4_lo(p.x.c0);
    base[1ULL * stride + idx] = fp_to_u4_hi(p.x.c0);
    base[2ULL * stride + idx] = fp_to_u4_lo(p.x.c1);
    base[3ULL * stride + idx] = fp_to_u4_hi(p.x.c1);
    base[4ULL * stride + idx] = fp_to_u4_lo(p.y.c0);
    base[5ULL * stride + idx] = fp_to_u4_hi(p.y.c0);
    base[6ULL * stride + idx] = fp_to_u4_lo(p.y.c1);
    base[7ULL * stride + idx] = fp_to_u4_hi(p.y.c1);
}

__device__ __forceinline__ G2Affine load_g2_soa(
    const uint4* __restrict__ base,
    uint64_t stride,
    uint64_t idx,
    bool inf)
{
    if (inf) return g2_aff_zero();
    uint4 u0 = ldg_u4(base + 0ULL * stride + idx);
    uint4 u1 = ldg_u4(base + 1ULL * stride + idx);
    uint4 u2 = ldg_u4(base + 2ULL * stride + idx);
    uint4 u3 = ldg_u4(base + 3ULL * stride + idx);
    uint4 u4 = ldg_u4(base + 4ULL * stride + idx);
    uint4 u5 = ldg_u4(base + 5ULL * stride + idx);
    uint4 u6 = ldg_u4(base + 6ULL * stride + idx);
    uint4 u7 = ldg_u4(base + 7ULL * stride + idx);
    return G2Affine{
        Fp2{fp_from_u4(u0, u1), fp_from_u4(u2, u3)},
        Fp2{fp_from_u4(u4, u5), fp_from_u4(u6, u7)},
        0U, 0U};
}

__device__ __forceinline__ void store_ell_soa(
    uint4* __restrict__ step_base,
    uint64_t total_g2,
    uint64_t slot,
    const EllCoeff& c)
{
    step_base[0ULL  * total_g2 + slot] = fp_to_u4_lo(c.c0.c0);
    step_base[1ULL  * total_g2 + slot] = fp_to_u4_hi(c.c0.c0);
    step_base[2ULL  * total_g2 + slot] = fp_to_u4_lo(c.c0.c1);
    step_base[3ULL  * total_g2 + slot] = fp_to_u4_hi(c.c0.c1);
    step_base[4ULL  * total_g2 + slot] = fp_to_u4_lo(c.c1.c0);
    step_base[5ULL  * total_g2 + slot] = fp_to_u4_hi(c.c1.c0);
    step_base[6ULL  * total_g2 + slot] = fp_to_u4_lo(c.c1.c1);
    step_base[7ULL  * total_g2 + slot] = fp_to_u4_hi(c.c1.c1);
    step_base[8ULL  * total_g2 + slot] = fp_to_u4_lo(c.c2.c0);
    step_base[9ULL  * total_g2 + slot] = fp_to_u4_hi(c.c2.c0);
    step_base[10ULL * total_g2 + slot] = fp_to_u4_lo(c.c2.c1);
    step_base[11ULL * total_g2 + slot] = fp_to_u4_hi(c.c2.c1);
}

__device__ __forceinline__ EllCoeff load_ell_soa(
    const uint4* __restrict__ step_base,
    uint64_t total_g2,
    uint64_t slot)
{
    uint4 u0  = ldg_u4(step_base + 0ULL  * total_g2 + slot);
    uint4 u1  = ldg_u4(step_base + 1ULL  * total_g2 + slot);
    uint4 u2  = ldg_u4(step_base + 2ULL  * total_g2 + slot);
    uint4 u3  = ldg_u4(step_base + 3ULL  * total_g2 + slot);
    uint4 u4  = ldg_u4(step_base + 4ULL  * total_g2 + slot);
    uint4 u5  = ldg_u4(step_base + 5ULL  * total_g2 + slot);
    uint4 u6  = ldg_u4(step_base + 6ULL  * total_g2 + slot);
    uint4 u7  = ldg_u4(step_base + 7ULL  * total_g2 + slot);
    uint4 u8  = ldg_u4(step_base + 8ULL  * total_g2 + slot);
    uint4 u9  = ldg_u4(step_base + 9ULL  * total_g2 + slot);
    uint4 u10 = ldg_u4(step_base + 10ULL * total_g2 + slot);
    uint4 u11 = ldg_u4(step_base + 11ULL * total_g2 + slot);
    return EllCoeff{
        Fp2{fp_from_u4(u0, u1), fp_from_u4(u2, u3)},
        Fp2{fp_from_u4(u4, u5), fp_from_u4(u6, u7)},
        Fp2{fp_from_u4(u8, u9), fp_from_u4(u10, u11)}};
}

// ---- Block-Wide Montgomery Batch Inversion (Shared Memory) -----------------

template <int B>
struct SharedBatchInvFp {
    Fp prefix[B];
    Fp suffix[B];
    Fp total_inv;
};

template <int B>
__device__ Fp block_batch_inv_fp(Fp val, bool active, SharedBatchInvFp<B>& sh) {
    int tid = threadIdx.x;
    Fp v = (active && !fp_is_zero(val)) ? val : fp_one();
    sh.prefix[tid] = v;
    sh.suffix[tid] = v;
    __syncthreads();
    for (int offset = 1; offset < B; offset <<= 1) {
        Fp left = (tid >= offset) ? sh.prefix[tid - offset] : fp_one();
        Fp right = (tid + offset < B) ? sh.suffix[tid + offset] : fp_one();
        __syncthreads();
        if (tid >= offset) sh.prefix[tid] = fp_mul(left, sh.prefix[tid]);
        if (tid + offset < B) sh.suffix[tid] = fp_mul(sh.suffix[tid], right);
        __syncthreads();
    }
    if (tid == 0) {
        sh.total_inv = fp_inv(sh.prefix[B - 1]);
    }
    __syncthreads();
    if (!active || fp_is_zero(val)) return fp_zero();
    Fp l = (tid > 0) ? sh.prefix[tid - 1] : fp_one();
    Fp r = (tid + 1 < B) ? sh.suffix[tid + 1] : fp_one();
    return fp_mul(fp_mul(l, r), sh.total_inv);
}

template <int B>
struct SharedBatchInvFp2 {
    Fp2 prefix[B];
    Fp2 suffix[B];
    Fp2 total_inv;
};

template <int B>
__device__ Fp2 block_batch_inv_fp2(Fp2 val, bool active, SharedBatchInvFp2<B>& sh) {
    int tid = threadIdx.x;
    Fp2 v = (active && !fp2_is_zero(val)) ? val : fp2_one();
    sh.prefix[tid] = v;
    sh.suffix[tid] = v;
    __syncthreads();
    for (int offset = 1; offset < B; offset <<= 1) {
        Fp2 left = (tid >= offset) ? sh.prefix[tid - offset] : fp2_one();
        Fp2 right = (tid + offset < B) ? sh.suffix[tid + offset] : fp2_one();
        __syncthreads();
        if (tid >= offset) sh.prefix[tid] = fp2_mul(left, sh.prefix[tid]);
        if (tid + offset < B) sh.suffix[tid] = fp2_mul(sh.suffix[tid], right);
        __syncthreads();
    }
    if (tid == 0) {
        sh.total_inv = fp2_inv(sh.prefix[B - 1]);
    }
    __syncthreads();
    if (!active || fp2_is_zero(val)) return fp2_zero();
    Fp2 l = (tid > 0) ? sh.prefix[tid - 1] : fp2_one();
    Fp2 r = (tid + 1 < B) ? sh.suffix[tid + 1] : fp2_one();
    return fp2_mul(fp2_mul(l, r), sh.total_inv);
}

// ---- G1 2D GLV Evaluation & Scaling / Folding Kernels ----------------------

__device__ G1Affine compute_p_minus_phi(const G1Affine& p, const Fp& inv_x) {
    if (p.infinity || fp_is_zero(p.x)) return g1_aff_zero();
    Fp neg_two_y = fp_neg(fp_dbl(p.y));
    Fp slope = fp_mul(fp_mul(neg_two_y, fp_beta_m1_inv()), inv_x);
    Fp x3 = fp_add(fp_sqr(slope), fp_mul(fp_beta_sq(), p.x));
    Fp y3 = fp_sub(fp_mul(slope, fp_sub(p.x, x3)), p.y);
    return G1Affine{x3, y3, 0U, 0U};
}

__device__ __forceinline__ G1Affine g1_jsf_entry(
    uint8_t code,
    const G1Affine& p,
    const G1Affine& p_minus_phi,
    const Fp& bx,
    const Fp& b2x,
    const Fp& neg_y)
{
    switch (code) {
        case 0: return G1Affine{b2x, p.y, 0U, 0U};
        case 1: return G1Affine{p.x, neg_y, 0U, 0U};
        case 2: return G1Affine{p_minus_phi.x, fp_neg(p_minus_phi.y), 0U, 0U};
        case 3: return G1Affine{bx, neg_y, 0U, 0U};
        case 5: return G1Affine{bx, p.y, 0U, 0U};
        case 6: return p_minus_phi;
        case 7: return p;
        case 8: return G1Affine{b2x, neg_y, 0U, 0U};
        default: return g1_aff_zero();
    }
}

__device__ G1Jac g1_eval_jsf(const G1Affine& p, const G1Affine& p_minus_phi, const G1Jsf& jsf) {
    if (p.infinity || (!jsf.is_one && jsf.len == 0)) return g1_jac_zero();
    if (jsf.is_one) return g1_aff_to_jac(p);

    Fp bx = fp_mul(fp_beta(), p.x);
    Fp b2x = fp_mul(fp_beta_sq(), p.x);
    Fp neg_y = fp_neg(p.y);

    G1Jac acc = g1_aff_to_jac(
        g1_jsf_entry(g1_jsf_get(jsf, jsf.len - 1), p, p_minus_phi, bx, b2x, neg_y));
    for (int k = jsf.len - 2; k >= 0; k--) {
        g1_dbl_in_place(acc);
        uint8_t code = g1_jsf_get(jsf, k);
        if (code != 4) {
            G1Affine pt = g1_jsf_entry(code, p, p_minus_phi, bx, b2x, neg_y);
            g1_add_mixed_in_place(acc, pt);
        }
    }
    return acc;
}

__device__ __forceinline__ G1Affine g1_norm_with_inv(const G1Jac& p, const Fp& z_inv) {
    if (fp_is_zero(p.z)) return g1_aff_zero();
    Fp z_inv2 = fp_sqr(z_inv);
    return G1Affine{fp_mul(p.x, z_inv2), fp_mul(p.y, fp_mul(z_inv2, z_inv)), 0U, 0U};
}

__global__ void g1_scale_pair_kernel(
    const G1Affine* __restrict__ in_a,
    const G1Affine* __restrict__ in_b,
    const Fr* __restrict__ scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    G1Affine* __restrict__ out_a,
    G1Affine* __restrict__ out_b)
{
    __shared__ SharedBatchInvFp<128> sh;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < len;

    G1Affine pa = active ? in_a[idx] : g1_aff_zero();
    G1Affine pb = active ? in_b[idx] : g1_aff_zero();

    Fp inv_xa = block_batch_inv_fp<128>(pa.x, active && !pa.infinity, sh);
    Fp inv_xb = block_batch_inv_fp<128>(pb.x, active && !pb.infinity, sh);

    G1Jac jac_a = g1_jac_zero();
    G1Jac jac_b = g1_jac_zero();
    if (active) {
        G1Affine diff_a = compute_p_minus_phi(pa, inv_xa);
        G1Affine diff_b = compute_p_minus_phi(pb, inv_xb);
        Fr s = scalars[idx];
        if (scalars_are_mont) s = fr_from_mont(s);
        G1Jsf jsf = g1_glv_jsf(s);
        jac_a = g1_eval_jsf(pa, diff_a, jsf);
        jac_b = g1_eval_jsf(pb, diff_b, jsf);
    }

    Fp za_inv = block_batch_inv_fp<128>(jac_a.z, active && !fp_is_zero(jac_a.z), sh);
    Fp zb_inv = block_batch_inv_fp<128>(jac_b.z, active && !fp_is_zero(jac_b.z), sh);

    if (active) {
        out_a[idx] = g1_norm_with_inv(jac_a, za_inv);
        out_b[idx] = g1_norm_with_inv(jac_b, zb_inv);
    }
}

__global__ void g1_fold_batch_kernel(
    const G1Affine* __restrict__ left,
    const G1Affine* __restrict__ right,
    uint64_t total,
    G1Jsf jsf,
    G1Affine* __restrict__ out)
{
    __shared__ SharedBatchInvFp<128> sh;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < total;

    G1Affine pr = active ? right[idx] : g1_aff_zero();
    Fp inv_xr = block_batch_inv_fp<128>(pr.x, active && !pr.infinity, sh);

    G1Jac acc = g1_jac_zero();
    if (active) {
        G1Affine pl = left[idx];
        G1Affine diff = compute_p_minus_phi(pr, inv_xr);
        acc = g1_eval_jsf(pr, diff, jsf);
        g1_add_mixed_in_place(acc, pl);
    }

    Fp z_inv = block_batch_inv_fp<128>(acc.z, active && !fp_is_zero(acc.z), sh);
    if (active) {
        out[idx] = g1_norm_with_inv(acc, z_inv);
    }
}

struct G1Fold4Ptrs {
    const G1Affine* left[4];
    const G1Affine* right[4];
    G1Affine* out[4];
};

__global__ void g1_fold_session_kernel(
    G1Fold4Ptrs ptrs,
    uint64_t split,
    G1Jsf jsf)
{
    __shared__ SharedBatchInvFp<128> sh;
    uint32_t v = blockIdx.y;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < split;

    G1Affine pr = active ? ptrs.right[v][idx] : g1_aff_zero();
    Fp inv_xr = block_batch_inv_fp<128>(pr.x, active && !pr.infinity, sh);

    G1Jac acc = g1_jac_zero();
    if (active) {
        G1Affine pl = ptrs.left[v][idx];
        G1Affine diff = compute_p_minus_phi(pr, inv_xr);
        acc = g1_eval_jsf(pr, diff, jsf);
        g1_add_mixed_in_place(acc, pl);
    }

    Fp z_inv = block_batch_inv_fp<128>(acc.z, active && !fp_is_zero(acc.z), sh);
    if (active) {
        ptrs.out[v][idx] = g1_norm_with_inv(acc, z_inv);
    }
}

// ---- G2 2-Pair 4D-JSF Scaling & Folding Kernels (psi^2 3-point SoA) --------

__device__ __forceinline__ G2Affine g2_norm_with_inv(const G2Jac& p, const Fp2& z_inv) {
    if (fp2_is_zero(p.z)) return g2_aff_zero();
    Fp2 z_inv2 = fp2_sqr(z_inv);
    return G2Affine{fp2_mul(p.x, z_inv2), fp2_mul(p.y, fp2_mul(z_inv2, z_inv)), 0U, 0U};
}

// Table layout in `table_u4` (stride = total):
//   plane  0.. 7: q1    = psi(q0)
//   plane  8..15: s_add = q0 + q1
//   plane 16..23: s_sub = q0 - q1
// `inf_flags[idx]`: bit 0 = q1.inf, bit 1 = s_add.inf, bit 2 = s_sub.inf.
__device__ __forceinline__ G2Affine g2_select_jsf_pt(
    int code,
    const G2Affine& q0,
    const uint4* __restrict__ table_u4,
    uint64_t stride,
    uint64_t idx,
    uint8_t inf_flags,
    bool is_pair23)
{
    G2Affine pt;
    if (code == 1 || code == 7) {
        pt = q0;
    } else if (code == 3 || code == 5) {
        pt = load_g2_soa(table_u4 + 0ULL * stride, stride, idx, (inf_flags & 1U) != 0);
    } else if (code == 0 || code == 8) {
        pt = load_g2_soa(table_u4 + 8ULL * stride, stride, idx, (inf_flags & 2U) != 0);
    } else {
        pt = load_g2_soa(table_u4 + 16ULL * stride, stride, idx, (inf_flags & 4U) != 0);
    }
    if (!pt.infinity) {
        bool neg = (code < 4);
        if (is_pair23) {
            neg = !neg;
            pt.x = fp2_mul_fp(pt.x, fp_beta());
        }
        if (neg) pt.y = fp2_neg(pt.y);
    }
    return pt;
}

__device__ void g2_prep_3pt_store(
    const G2Affine& q0,
    bool active,
    bool need_eval,
    uint64_t idx,
    uint64_t stride,
    SharedBatchInvFp2<128>& sh,
    uint4* __restrict__ table_u4,
    uint8_t* __restrict__ inf_flags)
{
    G2Affine q1 = g2_aff_zero();
    Fp2 dx = fp2_zero();
    bool fast_ok = false;
    if (active && need_eval && !q0.infinity) {
        q1 = psi_g2(q0);
        dx = fp2_sub(q1.x, q0.x);
        fast_ok = !fp2_is_zero(dx);
    }
    Fp2 inv_dx = block_batch_inv_fp2<128>(dx, fast_ok, sh);

    if (active) {
        if (!need_eval || q0.infinity) {
            inf_flags[idx] = 7U;
            return;
        }
        G2Affine s_add, s_sub;
        if (fast_ok) {
            Fp2 x_sum = fp2_add(q0.x, q1.x);
            Fp2 lam_add = fp2_mul(fp2_sub(q1.y, q0.y), inv_dx);
            Fp2 xa = fp2_sub(fp2_sqr(lam_add), x_sum);
            Fp2 ya = fp2_sub(fp2_mul(lam_add, fp2_sub(q0.x, xa)), q0.y);
            s_add = G2Affine{xa, ya, 0U, 0U};

            Fp2 lam_sub = fp2_mul(fp2_neg(fp2_add(q1.y, q0.y)), inv_dx);
            Fp2 xs = fp2_sub(fp2_sqr(lam_sub), x_sum);
            Fp2 ys = fp2_sub(fp2_mul(lam_sub, fp2_sub(q0.x, xs)), q0.y);
            s_sub = G2Affine{xs, ys, 0U, 0U};
        } else {
            G2Jac ja = g2_aff_to_jac(q0);
            g2_add_mixed_in_place(ja, q1);
            s_add = g2_jac_to_aff(ja);

            G2Jac js = g2_aff_to_jac(q0);
            g2_add_mixed_in_place(js, g2_aff_neg(q1));
            s_sub = g2_jac_to_aff(js);
        }
        uint8_t flags = (uint8_t)((q1.infinity ? 1U : 0U) |
                                  (s_add.infinity ? 2U : 0U) |
                                  (s_sub.infinity ? 4U : 0U));
        inf_flags[idx] = flags;
        store_g2_soa(table_u4 + 0ULL * stride, stride, idx, q1);
        store_g2_soa(table_u4 + 8ULL * stride, stride, idx, s_add);
        store_g2_soa(table_u4 + 16ULL * stride, stride, idx, s_sub);
    }
}

__global__ void g2_scale_prep_kernel(
    const G2Affine* __restrict__ in,
    const Fr* __restrict__ scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    G2Jsf4* __restrict__ jsfs,
    uint4* __restrict__ table_u4,
    uint8_t* __restrict__ inf_flags)
{
    __shared__ SharedBatchInvFp2<128> sh;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < len;

    G2Affine q0 = g2_aff_zero();
    bool need_eval = false;
    if (active) {
        Fr s = scalars[idx];
        if (scalars_are_mont) s = fr_from_mont(s);
        G2Jsf4 jsf = g2_glv_jsf4(s);
        jsfs[idx] = jsf;
        q0 = in[idx];
        need_eval = !q0.infinity && !jsf.is_one && jsf.max_bits > 0;
    }
    g2_prep_3pt_store(q0, active, need_eval, idx, len, sh, table_u4, inf_flags);
}

__global__ void g2_scale_eval_kernel(
    const G2Affine* __restrict__ in,
    const G2Jsf4* __restrict__ jsfs,
    const uint4* __restrict__ table_u4,
    const uint8_t* __restrict__ inf_flags,
    uint64_t len,
    G2Affine* __restrict__ out)
{
    __shared__ SharedBatchInvFp2<128> sh;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < len;

    G2Affine q0 = active ? in[idx] : g2_aff_zero();
    G2Jsf4 jsf{};
    int my_bits = 0;
    uint8_t flags = 7U;
    bool run_loop = false;
    if (active) {
        jsf = jsfs[idx];
        flags = inf_flags[idx];
        if (!q0.infinity && !jsf.is_one && jsf.max_bits > 0) {
            my_bits = (int)jsf.max_bits;
            run_loop = true;
        }
    }

    // Warp-uniform loop bound + single g2_add_mixed_in_place per pair (zero 3-way divergence).
    int warp_bits = my_bits;
    BN254_UNROLL
    for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_xor_sync(0xffffffffU, warp_bits, off);
        if (other > warp_bits) warp_bits = other;
    }

    G2Jac acc = g2_jac_zero();
    for (int b = warp_bits - 1; b >= 0; b--) {
        if (run_loop && !g2_jac_is_zero(acc)) {
            g2_dbl_in_place(acc);
        }
        G2Affine pt01 = g2_aff_zero();
        bool has01 = false;
        if (run_loop && b < my_bits) {
            int d0 = g2_jsf4_digit(jsf, 0, b);
            int d1 = g2_jsf4_digit(jsf, 1, b);
            if (d0 != 0 || d1 != 0) {
                int code = (d0 + 1) * 3 + (d1 + 1);
                pt01 = g2_select_jsf_pt(code, q0, table_u4, len, idx, flags, false);
                has01 = true;
            }
        }
        if (has01) {
            g2_add_mixed_in_place(acc, pt01);
        }

        G2Affine pt23 = g2_aff_zero();
        bool has23 = false;
        if (run_loop && b < my_bits) {
            int d2 = g2_jsf4_digit(jsf, 2, b);
            int d3 = g2_jsf4_digit(jsf, 3, b);
            if (d2 != 0 || d3 != 0) {
                int code = (d2 + 1) * 3 + (d3 + 1);
                pt23 = g2_select_jsf_pt(code, q0, table_u4, len, idx, flags, true);
                has23 = true;
            }
        }
        if (has23) {
            g2_add_mixed_in_place(acc, pt23);
        }
    }
    if (active && !q0.infinity && jsf.is_one) {
        acc = g2_aff_to_jac(q0);
    }

    Fp2 z_inv = block_batch_inv_fp2<128>(acc.z, active && !fp2_is_zero(acc.z), sh);
    if (active) {
        out[idx] = g2_norm_with_inv(acc, z_inv);
    }
}

__global__ void g2_fold_prep_kernel(
    const G2Affine* __restrict__ right,
    uint64_t total,
    G2Jsf4 jsf,
    uint4* __restrict__ table_u4,
    uint8_t* __restrict__ inf_flags)
{
    __shared__ SharedBatchInvFp2<128> sh;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < total;
    bool need_eval = !jsf.is_one && jsf.max_bits > 0;
    G2Affine q0 = (active && need_eval) ? right[idx] : g2_aff_zero();
    g2_prep_3pt_store(q0, active, need_eval, idx, total, sh, table_u4, inf_flags);
}

__global__ void g2_fold_eval_kernel(
    const G2Affine* __restrict__ left,
    const G2Affine* __restrict__ right,
    const uint4* __restrict__ table_u4,
    const uint8_t* __restrict__ inf_flags,
    uint64_t total,
    G2Jsf4 jsf,
    G2Affine* __restrict__ out)
{
    __shared__ SharedBatchInvFp2<128> sh;
    uint64_t idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = idx < total;

    G2Jac acc = g2_jac_zero();
    if (active) {
        G2Affine qr = right[idx];
        if (!qr.infinity) {
            if (jsf.is_one) {
                acc = g2_aff_to_jac(qr);
            } else if (jsf.max_bits > 0) {
                uint8_t flags = inf_flags[idx];
                int nbits = (int)jsf.max_bits;
                for (int b = nbits - 1; b >= 0; b--) {
                    if (!g2_jac_is_zero(acc)) g2_dbl_in_place(acc);
                    int d0 = g2_jsf4_digit(jsf, 0, b);
                    int d1 = g2_jsf4_digit(jsf, 1, b);
                    if (d0 != 0 || d1 != 0) {
                        int code = (d0 + 1) * 3 + (d1 + 1);
                        G2Affine pt = g2_select_jsf_pt(code, qr, table_u4, total, idx, flags, false);
                        g2_add_mixed_in_place(acc, pt);
                    }
                    int d2 = g2_jsf4_digit(jsf, 2, b);
                    int d3 = g2_jsf4_digit(jsf, 3, b);
                    if (d2 != 0 || d3 != 0) {
                        int code = (d2 + 1) * 3 + (d3 + 1);
                        G2Affine pt = g2_select_jsf_pt(code, qr, table_u4, total, idx, flags, true);
                        g2_add_mixed_in_place(acc, pt);
                    }
                }
            }
        }
        g2_add_mixed_in_place(acc, left[idx]);
    }

    Fp2 z_inv = block_batch_inv_fp2<128>(acc.z, active && !fp2_is_zero(acc.z), sh);
    if (active) {
        out[idx] = g2_norm_with_inv(acc, z_inv);
    }
}

struct G2Fold3Ptrs {
    const G2Affine* left[3];
    const G2Affine* right[3];
    G2Affine* out[3];
};

__global__ void g2_fold_session_prep_kernel(
    G2Fold3Ptrs ptrs,
    uint64_t split,
    G2Jsf4 jsf,
    uint4* __restrict__ table_u4,
    uint8_t* __restrict__ inf_flags)
{
    __shared__ SharedBatchInvFp2<128> sh;
    uint32_t v = blockIdx.y;
    uint64_t local_idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = local_idx < split;
    uint64_t total = 3ULL * split;
    uint64_t global_idx = (uint64_t)v * split + local_idx;
    bool need_eval = !jsf.is_one && jsf.max_bits > 0;
    G2Affine q0 = (active && need_eval) ? ptrs.right[v][local_idx] : g2_aff_zero();
    g2_prep_3pt_store(q0, active, need_eval, global_idx, total, sh, table_u4, inf_flags);
}

__global__ void g2_fold_session_eval_kernel(
    G2Fold3Ptrs ptrs,
    const uint4* __restrict__ table_u4,
    const uint8_t* __restrict__ inf_flags,
    uint64_t split,
    G2Jsf4 jsf)
{
    __shared__ SharedBatchInvFp2<128> sh;
    uint32_t v = blockIdx.y;
    uint64_t local_idx = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    bool active = local_idx < split;
    uint64_t total = 3ULL * split;
    uint64_t global_idx = (uint64_t)v * split + local_idx;

    G2Jac acc = g2_jac_zero();
    if (active) {
        G2Affine qr = ptrs.right[v][local_idx];
        if (!qr.infinity) {
            if (jsf.is_one) {
                acc = g2_aff_to_jac(qr);
            } else if (jsf.max_bits > 0) {
                uint8_t flags = inf_flags[global_idx];
                int nbits = (int)jsf.max_bits;
                for (int b = nbits - 1; b >= 0; b--) {
                    if (!g2_jac_is_zero(acc)) g2_dbl_in_place(acc);
                    int d0 = g2_jsf4_digit(jsf, 0, b);
                    int d1 = g2_jsf4_digit(jsf, 1, b);
                    if (d0 != 0 || d1 != 0) {
                        int code = (d0 + 1) * 3 + (d1 + 1);
                        G2Affine pt = g2_select_jsf_pt(code, qr, table_u4, total, global_idx, flags, false);
                        g2_add_mixed_in_place(acc, pt);
                    }
                    int d2 = g2_jsf4_digit(jsf, 2, b);
                    int d3 = g2_jsf4_digit(jsf, 3, b);
                    if (d2 != 0 || d3 != 0) {
                        int code = (d2 + 1) * 3 + (d3 + 1);
                        G2Affine pt = g2_select_jsf_pt(code, qr, table_u4, total, global_idx, flags, true);
                        g2_add_mixed_in_place(acc, pt);
                    }
                }
            }
        }
        g2_add_mixed_in_place(acc, ptrs.left[v][local_idx]);
    }

    Fp2 z_inv = block_batch_inv_fp2<128>(acc.z, active && !fp2_is_zero(acc.z), sh);
    if (active) {
        ptrs.out[v][local_idx] = g2_norm_with_inv(acc, z_inv);
    }
}

// ---- Pippenger MSM Kernels (G1 2D GLV + G2 4D GLV, C = 13) ----------------

enum : uint32_t {
    MSM_C = 13U,
    MSM_RADIX = 1U << MSM_C,       // 8192
    MSM_HALF = 1U << (MSM_C - 1U), // 4096
    MSM_BUCKETS = MSM_HALF,        // 4096
    MSM_REDUCE_CHUNKS = 16U,       // 16 chunks of 256 buckets per window
    G1_MSM_WINDOWS = 10U,          // 10 * 13 = 130 bits (> 128-bit G1 GLV)
    G2_MSM_WINDOWS = 5U,           // 5 * 13 = 65 bits (> 64-bit G2 GLV; max top = 4096)
};

// Extracts signed base-2^13 digits and bakes `neg` directly into `d_digits`
// so `*_msm_expand_kernel` needs ZERO scalar reads and ZERO GLV decompositions.
__device__ void extract_signed_digits_u128(
    u128 val,
    bool neg,
    uint64_t term_idx,
    uint64_t stride_m,
    int num_windows,
    int16_t* __restrict__ d_digits,
    uint32_t* __restrict__ d_counts)
{
    uint32_t carry = 0;
    for (int w = 0; w < num_windows; w++) {
        uint32_t raw = (uint32_t)(val & (u128)(MSM_RADIX - 1U)) + carry;
        val >>= MSM_C;
        int16_t digit;
        if (w + 1 == num_windows) {
            carry = 0;
            digit = (int16_t)raw;
        } else if (raw >= MSM_RADIX) {
            carry = 1;
            digit = 0;
        } else if (raw >= MSM_HALF) {
            carry = 1;
            digit = (int16_t)((int32_t)raw - (int32_t)MSM_RADIX);
        } else {
            carry = 0;
            digit = (int16_t)raw;
        }
        int16_t signed_digit = neg ? (int16_t)(-digit) : digit;
        d_digits[(uint64_t)w * stride_m + term_idx] = signed_digit;
        if (signed_digit != 0) {
            uint32_t b = (uint32_t)((signed_digit > 0 ? signed_digit : -signed_digit) - 1);
            atomicAdd(&d_counts[(uint32_t)w * MSM_BUCKETS + b], 1U);
        }
    }
}

__global__ void g1_msm_digits_kernel(
    const Fr* __restrict__ scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    int16_t* __restrict__ d_digits,
    uint32_t* __restrict__ d_counts)
{
    uint64_t i = (uint64_t)blockIdx.x * 256ULL + threadIdx.x;
    if (i >= len) return;

    Fr s = scalars[i];
    if (scalars_are_mont) s = fr_from_mont(s);
    G1GlvDecomp d = g1_glv_decompose(s);
    uint64_t m = 2ULL * len;
    extract_signed_digits_u128(d.m0, d.neg0, 2ULL * i + 0ULL, m, G1_MSM_WINDOWS, d_digits, d_counts);
    extract_signed_digits_u128(d.m1, d.neg1, 2ULL * i + 1ULL, m, G1_MSM_WINDOWS, d_digits, d_counts);
}

// Zero GLV decomposition: sign bits are already baked into d_sorted!
__global__ void g1_msm_expand_kernel(
    const G1Affine* __restrict__ bases,
    uint64_t len,
    G1Affine* __restrict__ d_expanded)
{
    uint64_t i = (uint64_t)blockIdx.x * 256ULL + threadIdx.x;
    if (i >= len) return;

    G1Affine p = bases[i];
    if (p.infinity) {
        d_expanded[2ULL * i + 0ULL] = g1_aff_zero();
        d_expanded[2ULL * i + 1ULL] = g1_aff_zero();
        return;
    }
    G1Affine phi_p{fp_mul(fp_beta(), p.x), p.y, 0U, 0U};
    d_expanded[2ULL * i + 0ULL] = p;
    d_expanded[2ULL * i + 1ULL] = phi_p;
}

__global__ void g2_msm_digits_kernel(
    const Fr* __restrict__ scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    int16_t* __restrict__ d_digits,
    uint32_t* __restrict__ d_counts)
{
    uint64_t i = (uint64_t)blockIdx.x * 256ULL + threadIdx.x;
    if (i >= len) return;

    Fr s = scalars[i];
    if (scalars_are_mont) s = fr_from_mont(s);
    G2GlvDecomp d = g2_glv_decompose(s);
    uint64_t m = 4ULL * len;
    BN254_UNROLL
    for (int j = 0; j < 4; j++) {
        extract_signed_digits_u128((u128)d.mags[j], d.neg[j], 4ULL * i + (uint64_t)j, m, G2_MSM_WINDOWS, d_digits, d_counts);
    }
}

__global__ void g2_msm_expand_kernel(
    const G2Affine* __restrict__ bases,
    uint64_t len,
    G2Affine* __restrict__ d_expanded)
{
    uint64_t i = (uint64_t)blockIdx.x * 256ULL + threadIdx.x;
    if (i >= len) return;

    G2Affine q = bases[i];
    if (q.infinity) {
        BN254_UNROLL
        for (int j = 0; j < 4; j++) d_expanded[4ULL * i + (uint64_t)j] = g2_aff_zero();
        return;
    }
    G2Affine q1 = psi_g2(q);
    G2Affine q2 = psi2_g2(q);
    G2Affine q3 = psi2_g2(q1);
    d_expanded[4ULL * i + 0ULL] = q;
    d_expanded[4ULL * i + 1ULL] = q1;
    d_expanded[4ULL * i + 2ULL] = q2;
    d_expanded[4ULL * i + 3ULL] = q3;
}

// Exclusive scan over 4096 uint32_t per window using 512 threads (8 elements/thread).
__global__ void scan_4096_per_window_kernel(
    const uint32_t* __restrict__ counts,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ block_sums)
{
    __shared__ uint32_t temp[512];
    int w = blockIdx.x;
    int tid = threadIdx.x;
    uint32_t base = (uint32_t)w * MSM_BUCKETS + (uint32_t)tid * 8U;

    uint32_t v[8];
    uint32_t run = 0;
    BN254_UNROLL
    for (int k = 0; k < 8; k++) {
        uint32_t c = counts[base + k];
        v[k] = run;
        run += c;
    }
    temp[tid] = run;

    uint32_t offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = (int)offset * (2 * tid + 1) - 1;
            int bi = (int)offset * (2 * tid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset <<= 1;
    }
    if (tid == 0) {
        block_sums[w] = temp[511];
        temp[511] = 0;
    }
    for (int d = 1; d < 512; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = (int)offset * (2 * tid + 1) - 1;
            int bi = (int)offset * (2 * tid + 2) - 1;
            uint32_t t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();
    uint32_t prefix = temp[tid];
    BN254_UNROLL
    for (int k = 0; k < 8; k++) {
        offsets[base + k] = v[k] + prefix;
    }
}

__global__ void scan_window_sums_kernel(uint32_t* block_sums, int num_windows, uint32_t* total_out) {
    if (threadIdx.x != 0) return;
    uint32_t run = 0;
    for (int w = 0; w < num_windows; w++) {
        uint32_t v = block_sums[w];
        block_sums[w] = run;
        run += v;
    }
    *total_out = run;
}

__global__ void add_window_offsets_4096_kernel(
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ cursors,
    const uint32_t* __restrict__ block_sums)
{
    uint32_t idx = blockIdx.x * 1024U + threadIdx.x;
    uint32_t w = idx >> 12; // idx / 4096
    uint32_t v = offsets[idx] + block_sums[w];
    offsets[idx] = v;
    cursors[idx] = v;
}

__global__ void msm_scatter_kernel(
    const int16_t* __restrict__ d_digits,
    uint32_t* __restrict__ d_cursors,
    uint32_t* __restrict__ d_sorted,
    int num_windows,
    uint64_t stride_m)
{
    uint64_t idx = (uint64_t)blockIdx.x * 256ULL + threadIdx.x;
    if (idx >= stride_m) return;

    for (int w = 0; w < num_windows; w++) {
        int16_t d = d_digits[(uint64_t)w * stride_m + idx];
        if (d != 0) {
            uint32_t b = (uint32_t)((d > 0 ? d : -d) - 1);
            uint32_t pos = atomicAdd(&d_cursors[(uint32_t)w * MSM_BUCKETS + b], 1U);
            d_sorted[pos] = ((uint32_t)idx << 1) | (d < 0 ? 1U : 0U);
        }
    }
}

// 32 buckets per block of 128 threads (4 threads per bucket).
__global__ void g1_accumulate_buckets_kernel(
    const G1Affine* __restrict__ d_expanded,
    const uint32_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_sorted,
    uint32_t total_buckets,
    G1Jac* __restrict__ d_buckets)
{
    __shared__ G1Jac s_part[32][4];
    uint32_t local_b = threadIdx.x >> 2;
    uint32_t lane = threadIdx.x & 3U;
    uint32_t wb = blockIdx.x * 32U + local_b;

    G1Jac acc = g1_jac_zero();
    if (wb < total_buckets) {
        uint32_t start = d_offsets[wb];
        uint32_t end = d_offsets[wb + 1];
        for (uint32_t p = start + lane; p < end; p += 4U) {
            uint32_t entry = d_sorted[p];
            G1Affine pt = d_expanded[entry >> 1];
            if (entry & 1U) pt = g1_aff_neg(pt);
            g1_add_mixed_in_place(acc, pt);
        }
    }
    s_part[local_b][lane] = acc;
    __syncthreads();

    if (lane < 2U) g1_add_in_place(s_part[local_b][lane], s_part[local_b][lane + 2U]);
    __syncthreads();
    if (lane == 0U && wb < total_buckets) {
        g1_add_in_place(s_part[local_b][0], s_part[local_b][1]);
        d_buckets[wb] = s_part[local_b][0];
    }
}

// Fused pair bucket accumulation: reads d_offsets & d_sorted ONCE for both A and B.
__global__ void g1_accumulate_buckets_pair_kernel(
    const G1Affine* __restrict__ d_expanded_a,
    const G1Affine* __restrict__ d_expanded_b,
    const uint32_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_sorted,
    uint32_t total_buckets,
    G1Jac* __restrict__ d_buckets_a,
    G1Jac* __restrict__ d_buckets_b)
{
    __shared__ G1Jac s_a[32][4];
    __shared__ G1Jac s_b[32][4];
    uint32_t local_b = threadIdx.x >> 2;
    uint32_t lane = threadIdx.x & 3U;
    uint32_t wb = blockIdx.x * 32U + local_b;

    G1Jac acc_a = g1_jac_zero();
    G1Jac acc_b = g1_jac_zero();
    if (wb < total_buckets) {
        uint32_t start = d_offsets[wb];
        uint32_t end = d_offsets[wb + 1];
        for (uint32_t p = start + lane; p < end; p += 4U) {
            uint32_t entry = d_sorted[p];
            uint32_t idx = entry >> 1;
            bool neg = (entry & 1U) != 0U;
            G1Affine pa = d_expanded_a[idx];
            G1Affine pb = d_expanded_b[idx];
            if (neg) {
                pa = g1_aff_neg(pa);
                pb = g1_aff_neg(pb);
            }
            g1_add_mixed_in_place(acc_a, pa);
            g1_add_mixed_in_place(acc_b, pb);
        }
    }
    s_a[local_b][lane] = acc_a;
    s_b[local_b][lane] = acc_b;
    __syncthreads();

    if (lane < 2U) {
        g1_add_in_place(s_a[local_b][lane], s_a[local_b][lane + 2U]);
        g1_add_in_place(s_b[local_b][lane], s_b[local_b][lane + 2U]);
    }
    __syncthreads();
    if (lane == 0U && wb < total_buckets) {
        g1_add_in_place(s_a[local_b][0], s_a[local_b][1]);
        g1_add_in_place(s_b[local_b][0], s_b[local_b][1]);
        d_buckets_a[wb] = s_a[local_b][0];
        d_buckets_b[wb] = s_b[local_b][0];
    }
}

// 16 buckets per block of 64 threads (4 threads per bucket).
__global__ void g2_accumulate_buckets_kernel(
    const G2Affine* __restrict__ d_expanded,
    const uint32_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_sorted,
    uint32_t total_buckets,
    G2Jac* __restrict__ d_buckets)
{
    __shared__ G2Jac s_part[16][4];
    uint32_t local_b = threadIdx.x >> 2;
    uint32_t lane = threadIdx.x & 3U;
    uint32_t wb = blockIdx.x * 16U + local_b;

    G2Jac acc = g2_jac_zero();
    if (wb < total_buckets) {
        uint32_t start = d_offsets[wb];
        uint32_t end = d_offsets[wb + 1];
        for (uint32_t p = start + lane; p < end; p += 4U) {
            uint32_t entry = d_sorted[p];
            G2Affine pt = d_expanded[entry >> 1];
            if (entry & 1U) pt = g2_aff_neg(pt);
            g2_add_mixed_in_place(acc, pt);
        }
    }
    s_part[local_b][lane] = acc;
    __syncthreads();

    if (lane < 2U) g2_add_in_place(s_part[local_b][lane], s_part[local_b][lane + 2U]);
    __syncthreads();
    if (lane == 0U && wb < total_buckets) {
        g2_add_in_place(s_part[local_b][0], s_part[local_b][1]);
        d_buckets[wb] = s_part[local_b][0];
    }
}

__global__ void g2_accumulate_buckets_pair_kernel(
    const G2Affine* __restrict__ d_expanded_a,
    const G2Affine* __restrict__ d_expanded_b,
    const uint32_t* __restrict__ d_offsets,
    const uint32_t* __restrict__ d_sorted,
    uint32_t total_buckets,
    G2Jac* __restrict__ d_buckets_a,
    G2Jac* __restrict__ d_buckets_b)
{
    __shared__ G2Jac s_a[16][4];
    __shared__ G2Jac s_b[16][4];
    uint32_t local_b = threadIdx.x >> 2;
    uint32_t lane = threadIdx.x & 3U;
    uint32_t wb = blockIdx.x * 16U + local_b;

    G2Jac acc_a = g2_jac_zero();
    G2Jac acc_b = g2_jac_zero();
    if (wb < total_buckets) {
        uint32_t start = d_offsets[wb];
        uint32_t end = d_offsets[wb + 1];
        for (uint32_t p = start + lane; p < end; p += 4U) {
            uint32_t entry = d_sorted[p];
            uint32_t idx = entry >> 1;
            bool neg = (entry & 1U) != 0U;
            G2Affine pa = d_expanded_a[idx];
            G2Affine pb = d_expanded_b[idx];
            if (neg) {
                pa = g2_aff_neg(pa);
                pb = g2_aff_neg(pb);
            }
            g2_add_mixed_in_place(acc_a, pa);
            g2_add_mixed_in_place(acc_b, pb);
        }
    }
    s_a[local_b][lane] = acc_a;
    s_b[local_b][lane] = acc_b;
    __syncthreads();

    if (lane < 2U) {
        g2_add_in_place(s_a[local_b][lane], s_a[local_b][lane + 2U]);
        g2_add_in_place(s_b[local_b][lane], s_b[local_b][lane + 2U]);
    }
    __syncthreads();
    if (lane == 0U && wb < total_buckets) {
        g2_add_in_place(s_a[local_b][0], s_a[local_b][1]);
        g2_add_in_place(s_b[local_b][0], s_b[local_b][1]);
        d_buckets_a[wb] = s_a[local_b][0];
        d_buckets_b[wb] = s_b[local_b][0];
    }
}

// 2-stage parallel window reduction for 4096 buckets:
// Stage 1: `num_windows * 16` blocks of 32 threads (256 buckets/block, 8 buckets/thread).
__global__ void g1_reduce_stage1_kernel(
    const G1Jac* __restrict__ d_buckets,
    G1Jac* __restrict__ d_chunk_sum,
    G1Jac* __restrict__ d_chunk_w)
{
    __shared__ G1Jac s_sum[32];
    __shared__ G1Jac s_w[32];
    uint32_t w = blockIdx.x / MSM_REDUCE_CHUNKS;
    uint32_t c = blockIdx.x % MSM_REDUCE_CHUNKS;
    uint32_t g = threadIdx.x;
    const G1Jac* b_ptr = d_buckets + w * MSM_BUCKETS + c * 256U;

    G1Jac seg_sum = g1_jac_zero();
    G1Jac seg_w = g1_jac_zero();
    for (int k = (int)(8U * g) + 7; k >= (int)(8U * g); k--) {
        g1_add_in_place(seg_sum, b_ptr[k]);
        g1_add_in_place(seg_w, seg_sum);
    }
    s_sum[g] = seg_sum;
    s_w[g] = seg_w;
    __syncthreads();

    if (g == 0U) {
        G1Jac chunk_w = g1_jac_zero();
        G1Jac run_sum = g1_jac_zero();
        for (int s = 31; s >= 0; s--) {
            g1_add_in_place(chunk_w, s_w[s]);
            if (s > 0) {
                g1_add_in_place(run_sum, s_sum[s]);
                G1Jac t = run_sum;
                g1_dbl_in_place(t);
                g1_dbl_in_place(t);
                g1_dbl_in_place(t);
                g1_add_in_place(chunk_w, t);
            }
        }
        g1_add_in_place(run_sum, s_sum[0]);
        d_chunk_sum[blockIdx.x] = run_sum;
        d_chunk_w[blockIdx.x] = chunk_w;
    }
}

__global__ void g1_reduce_stage2_kernel(
    const G1Jac* __restrict__ d_chunk_sum,
    const G1Jac* __restrict__ d_chunk_w,
    G1Jac* __restrict__ d_win_sums)
{
    uint32_t w = blockIdx.x;
    const G1Jac* c_sum = d_chunk_sum + w * MSM_REDUCE_CHUNKS;
    const G1Jac* c_w = d_chunk_w + w * MSM_REDUCE_CHUNKS;
    G1Jac win_res = g1_jac_zero();
    G1Jac run_sum = g1_jac_zero();
    for (int c = (int)MSM_REDUCE_CHUNKS - 1; c >= 0; c--) {
        g1_add_in_place(win_res, c_w[c]);
        if (c > 0) {
            g1_add_in_place(run_sum, c_sum[c]);
            G1Jac t = run_sum;
            for (int d = 0; d < 8; d++) g1_dbl_in_place(t);
            g1_add_in_place(win_res, t);
        }
    }
    d_win_sums[w] = win_res;
}

__global__ void g2_reduce_stage1_kernel(
    const G2Jac* __restrict__ d_buckets,
    G2Jac* __restrict__ d_chunk_sum,
    G2Jac* __restrict__ d_chunk_w)
{
    __shared__ G2Jac s_sum[32];
    __shared__ G2Jac s_w[32];
    uint32_t w = blockIdx.x / MSM_REDUCE_CHUNKS;
    uint32_t c = blockIdx.x % MSM_REDUCE_CHUNKS;
    uint32_t g = threadIdx.x;
    const G2Jac* b_ptr = d_buckets + w * MSM_BUCKETS + c * 256U;

    G2Jac seg_sum = g2_jac_zero();
    G2Jac seg_w = g2_jac_zero();
    for (int k = (int)(8U * g) + 7; k >= (int)(8U * g); k--) {
        g2_add_in_place(seg_sum, b_ptr[k]);
        g2_add_in_place(seg_w, seg_sum);
    }
    s_sum[g] = seg_sum;
    s_w[g] = seg_w;
    __syncthreads();

    if (g == 0U) {
        G2Jac chunk_w = g2_jac_zero();
        G2Jac run_sum = g2_jac_zero();
        for (int s = 31; s >= 0; s--) {
            g2_add_in_place(chunk_w, s_w[s]);
            if (s > 0) {
                g2_add_in_place(run_sum, s_sum[s]);
                G2Jac t = run_sum;
                g2_dbl_in_place(t);
                g2_dbl_in_place(t);
                g2_dbl_in_place(t);
                g2_add_in_place(chunk_w, t);
            }
        }
        g2_add_in_place(run_sum, s_sum[0]);
        d_chunk_sum[blockIdx.x] = run_sum;
        d_chunk_w[blockIdx.x] = chunk_w;
    }
}

__global__ void g2_reduce_stage2_kernel(
    const G2Jac* __restrict__ d_chunk_sum,
    const G2Jac* __restrict__ d_chunk_w,
    G2Jac* __restrict__ d_win_sums)
{
    uint32_t w = blockIdx.x;
    const G2Jac* c_sum = d_chunk_sum + w * MSM_REDUCE_CHUNKS;
    const G2Jac* c_w = d_chunk_w + w * MSM_REDUCE_CHUNKS;
    G2Jac win_res = g2_jac_zero();
    G2Jac run_sum = g2_jac_zero();
    for (int c = (int)MSM_REDUCE_CHUNKS - 1; c >= 0; c--) {
        g2_add_in_place(win_res, c_w[c]);
        if (c > 0) {
            g2_add_in_place(run_sum, c_sum[c]);
            G2Jac t = run_sum;
            for (int d = 0; d < 8; d++) g2_dbl_in_place(t);
            g2_add_in_place(win_res, t);
        }
    }
    d_win_sums[w] = win_res;
}

__global__ void g1_combine_windows_kernel(const G1Jac* __restrict__ d_win_sums, int num_windows, G1Jac* __restrict__ out) {
    if (threadIdx.x != 0) return;
    G1Jac total = d_win_sums[num_windows - 1];
    for (int w = num_windows - 2; w >= 0; w--) {
        for (int d = 0; d < (int)MSM_C; d++) g1_dbl_in_place(total);
        g1_add_in_place(total, d_win_sums[w]);
    }
    *out = total;
}

__global__ void g2_combine_windows_kernel(const G2Jac* __restrict__ d_win_sums, int num_windows, G2Jac* __restrict__ out) {
    if (threadIdx.x != 0) return;
    G2Jac total = d_win_sums[num_windows - 1];
    for (int w = num_windows - 2; w >= 0; w--) {
        for (int d = 0; d < (int)MSM_C; d++) g2_dbl_in_place(total);
        g2_add_in_place(total, d_win_sums[w]);
    }
    *out = total;
}

// ---- Batched 87-Line NAF Multi-Miller Loop Kernels (SoA uint4) -------------

// Coalesced SoA line layout: `d_lines_u4[((step * 12 + plane) * total_g2) + slot]`
// where `total_g2 = num_g2 * m`, `slot = g2_j * m + idx`, `step in 0..86`.
__global__ void prepare_g2_lines_kernel(
    const G2Affine* const* __restrict__ d_g2_ptrs,
    uint64_t base_offset,
    uint32_t num_g2,
    uint64_t m,
    uint8_t* __restrict__ d_g2_inf,
    uint4* __restrict__ d_lines_u4)
{
    uint64_t gid = (uint64_t)blockIdx.x * 128ULL + threadIdx.x;
    uint64_t total_g2 = (uint64_t)num_g2 * m;
    if (gid >= total_g2) return;

    uint32_t g2_j = (uint32_t)(gid / m);
    uint64_t idx = gid - (uint64_t)g2_j * m;
    G2Affine q = d_g2_ptrs[g2_j][base_offset + idx];
    d_g2_inf[gid] = q.infinity ? 1U : 0U;
    if (q.infinity) return;

    const Fp two_inv = fp_two_inv();
    G2HomProj r{q.x, q.y, fp2_one()};
    G2Affine neg_q = g2_aff_neg(q);

    uint64_t step_stride_u4 = 12ULL * total_g2;
    uint64_t step = 0;
#pragma unroll 1
    for (int i = 63; i >= 0; i--) {
        EllCoeff cd = g2_hom_double(r, two_inv);
        store_ell_soa(d_lines_u4 + step * step_stride_u4, total_g2, gid, cd);
        step++;
        int8_t bit = ate_loop_bit(i);
        if (bit != 0) {
            bool skip = false;
            EllCoeff ca = g2_hom_add(r, (bit > 0) ? q : neg_q, two_inv, skip);
            store_ell_soa(d_lines_u4 + step * step_stride_u4, total_g2, gid, ca);
            step++;
        }
    }

    G2Affine q1 = psi_g2(q);
    G2Affine q2 = psi2_g2(q);
    q2.y = fp2_neg(q2.y);

    bool skip1 = false;
    EllCoeff c1 = g2_hom_add(r, q1, two_inv, skip1);
    store_ell_soa(d_lines_u4 + step * step_stride_u4, total_g2, gid, c1);
    step++;
    bool skip2 = false;
    EllCoeff c2 = g2_hom_add(r, q2, two_inv, skip2);
    store_ell_soa(d_lines_u4 + step * step_stride_u4, total_g2, gid, c2);
}

__device__ __noinline__ void miller_eval_step(
    uint64_t step,
    uint64_t total_g2,
    uint64_t base_offset,
    uint64_t m,
    uint32_t acc_id,
    uint32_t num_acc_per_prod,
    const G1Affine* const* __restrict__ d_g1_ptrs,
    const uint8_t* __restrict__ d_g2_inf,
    const uint4* __restrict__ d_lines_u4,
    const Bn254MillerProductDesc& pdesc,
    const Bn254MillerTermDesc* __restrict__ d_terms,
    Fp12& f)
{
    const uint4* step_base = d_lines_u4 + step * (12ULL * total_g2);
    for (uint64_t idx = acc_id; idx < m; idx += num_acc_per_prod) {
        for (uint32_t t = 0; t < pdesc.term_count; t++) {
            Bn254MillerTermDesc term = d_terms[pdesc.term_offset + t];
            uint64_t slot = (uint64_t)term.g2_idx * m + idx;
            if (d_g2_inf[slot]) continue;
            G1Affine p = d_g1_ptrs[term.g1_idx][base_offset + idx];
            if (p.infinity) continue;
            EllCoeff coeff = load_ell_soa(step_base, total_g2, slot);
            if (fp2_is_zero(coeff.c0) && fp2_is_zero(coeff.c1) && fp2_is_zero(coeff.c2)) continue;
            ell_d_type(f, coeff, p);
        }
    }
}

struct MillerAccumPlan {
    uint32_t acc_offset;
    uint32_t acc_count;
};

__global__ void miller_accumulate_kernel(
    const G1Affine* const* __restrict__ d_g1_ptrs,
    uint64_t base_offset,
    const uint8_t* __restrict__ d_g2_inf,
    const uint4* __restrict__ d_lines_u4,
    uint32_t num_g2,
    uint64_t m,
    const Bn254MillerProductDesc* __restrict__ d_prods,
    const MillerAccumPlan* __restrict__ d_plan,
    uint32_t num_prods,
    uint32_t total_threads,
    const Bn254MillerTermDesc* __restrict__ d_terms,
    Fp12* __restrict__ d_partials)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_threads) return;

    uint32_t prod_id = 0;
    for (uint32_t p = 0; p < num_prods; p++) {
        MillerAccumPlan pl = d_plan[p];
        if (tid >= pl.acc_offset && tid < pl.acc_offset + pl.acc_count) {
            prod_id = p;
            break;
        }
    }
    MillerAccumPlan pl = d_plan[prod_id];
    uint32_t acc_id = tid - pl.acc_offset;
    uint32_t acc_count = pl.acc_count;
    Bn254MillerProductDesc pdesc = d_prods[prod_id];

    if (pdesc.term_count == 0 || acc_id >= m) {
        d_partials[tid] = fp12_one();
        return;
    }

    Fp12 f = fp12_one();
    uint64_t total_g2 = (uint64_t)num_g2 * m;

    uint64_t step = 0;
#pragma unroll 1
    for (int i = 63; i >= 0; i--) {
        if (i != 63) f = fp12_sqr(f);
        miller_eval_step(step++, total_g2, base_offset, m, acc_id, acc_count,
                         d_g1_ptrs, d_g2_inf, d_lines_u4, pdesc, d_terms, f);
        if (ate_loop_bit(i) != 0) {
            miller_eval_step(step++, total_g2, base_offset, m, acc_id, acc_count,
                             d_g1_ptrs, d_g2_inf, d_lines_u4, pdesc, d_terms, f);
        }
    }
    miller_eval_step(step++, total_g2, base_offset, m, acc_id, acc_count,
                     d_g1_ptrs, d_g2_inf, d_lines_u4, pdesc, d_terms, f);
    miller_eval_step(step++, total_g2, base_offset, m, acc_id, acc_count,
                     d_g1_ptrs, d_g2_inf, d_lines_u4, pdesc, d_terms, f);

    d_partials[tid] = f;
}

// 2-stage Miller reduction saturating all SMs (Stage 1: num_prods * S blocks of 64 threads).
__global__ void miller_reduce_stage1_kernel(
    const Fp12* __restrict__ d_partials,
    const MillerAccumPlan* __restrict__ d_plan,
    uint32_t num_prods,
    uint32_t slices_per_prod,
    Fp12* __restrict__ d_stage1)
{
    __shared__ Fp12 s_red[64];
    uint32_t prod_id = blockIdx.x / slices_per_prod;
    uint32_t slice_id = blockIdx.x % slices_per_prod;
    if (prod_id >= num_prods) return;
    uint32_t tx = threadIdx.x;
    MillerAccumPlan pl = d_plan[prod_id];

    uint32_t chunk = (pl.acc_count + slices_per_prod - 1U) / slices_per_prod;
    uint32_t start = slice_id * chunk;
    uint32_t end = start + chunk;
    if (end > pl.acc_count) end = pl.acc_count;

    Fp12 local = fp12_one();
    const Fp12* base = d_partials + pl.acc_offset;
    for (uint32_t i = start + tx; i < end; i += 64U) {
        local = fp12_mul(local, base[i]);
    }
    s_red[tx] = local;
    __syncthreads();

#pragma unroll 1
    for (uint32_t s = 32U; s > 0U; s >>= 1U) {
        if (tx < s) s_red[tx] = fp12_mul(s_red[tx], s_red[tx + s]);
        __syncthreads();
    }
    if (tx == 0U) {
        d_stage1[prod_id * slices_per_prod + slice_id] = s_red[0];
    }
}

__global__ void miller_reduce_stage2_kernel(
    const Fp12* __restrict__ d_stage1,
    uint32_t num_prods,
    uint32_t slices_per_prod,
    Fp12* __restrict__ d_acc)
{
    __shared__ Fp12 s_red[32];
    uint32_t prod_id = blockIdx.x;
    if (prod_id >= num_prods) return;
    uint32_t tx = threadIdx.x;

    Fp12 local = (tx < slices_per_prod) ? d_stage1[prod_id * slices_per_prod + tx] : fp12_one();
    s_red[tx] = local;
    __syncthreads();

#pragma unroll 1
    for (uint32_t s = 16U; s > 0U; s >>= 1U) {
        if (tx < s) s_red[tx] = fp12_mul(s_red[tx], s_red[tx + s]);
        __syncthreads();
    }
    if (tx == 0U) {
        d_acc[prod_id] = fp12_mul(d_acc[prod_id], s_red[0]);
    }
}

__global__ void miller_reduce_single_kernel(
    const Fp12* __restrict__ d_partials,
    const MillerAccumPlan* __restrict__ d_plan,
    uint32_t num_prods,
    Fp12* __restrict__ d_acc)
{
    __shared__ Fp12 s_red[64];
    uint32_t prod_id = blockIdx.x;
    if (prod_id >= num_prods) return;
    uint32_t tx = threadIdx.x;
    MillerAccumPlan pl = d_plan[prod_id];

    Fp12 local = fp12_one();
    const Fp12* base = d_partials + pl.acc_offset;
    for (uint32_t i = tx; i < pl.acc_count; i += 64U) {
        local = fp12_mul(local, base[i]);
    }
    s_red[tx] = local;
    __syncthreads();

#pragma unroll 1
    for (uint32_t s = 32U; s > 0U; s >>= 1U) {
        if (tx < s) s_red[tx] = fp12_mul(s_red[tx], s_red[tx + s]);
        __syncthreads();
    }
    if (tx == 0U) {
        d_acc[prod_id] = fp12_mul(d_acc[prod_id], s_red[0]);
    }
}

__global__ void validate_groth16_proofs_kernel(
    const G1Affine* __restrict__ d_a,
    const G2Affine* __restrict__ d_b,
    const G1Affine* __restrict__ d_c,
    uint64_t len,
    unsigned long long* __restrict__ d_first_bad)
{
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    if (!g1_is_valid_point(d_a[idx]) ||
        !g2_is_valid_point(d_b[idx]) ||
        !g1_is_valid_point(d_c[idx])) {
        atomicMin(d_first_bad, (unsigned long long)idx);
    }
}

__global__ void miller_init_acc_kernel(Fp12* d_acc, uint32_t num_prods) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_prods) d_acc[i] = fp12_one();
}

// ---- Device-Resident Execution Helpers (async on slot->stream) -------------

inline uint64_t floor_pow2_u64(uint64_t x) {
    if (x == 0) return 0;
    uint64_t p = 1ULL;
    while ((p << 1) != 0 && (p << 1) <= x) p <<= 1;
    return p;
}

inline uint64_t nearest_pow2_clamped(uint64_t x, uint64_t cap) {
    if (cap == 0) return 0;
    if (x <= 1) return 1;
    uint64_t p = floor_pow2_u64(x);
    if (p < x && (p << 1) <= cap && (x - p) > ((p << 1) - x)) {
        p <<= 1;
    }
    if (p > cap) p = floor_pow2_u64(cap);
    return p == 0 ? 1 : p;
}

int32_t launch_g1_msm_digits(
    StreamSlot* slot,
    const Fr* d_scalars,
    uint64_t len,
    uint32_t scalars_are_mont)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;
    uint64_t m = 2ULL * len;
    uint32_t total_buckets = (uint32_t)G1_MSM_WINDOWS * MSM_BUCKETS;

    CHECK_CUDA_SLOT(slot, ws.digits.ensure((size_t)G1_MSM_WINDOWS * m * sizeof(int16_t)));
    CHECK_CUDA_SLOT(slot, ws.counts.ensure(total_buckets * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.offsets.ensure((total_buckets + 1U) * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.cursors.ensure(total_buckets * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.block_sums.ensure((size_t)G1_MSM_WINDOWS * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.sorted.ensure((size_t)G1_MSM_WINDOWS * m * sizeof(uint32_t)));

    CHECK_CUDA_SLOT(slot, cudaMemsetAsync(ws.counts.ptr, 0, total_buckets * sizeof(uint32_t), st));

    uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
    g1_msm_digits_kernel<<<grid_n, 256, 0, st>>>(
        d_scalars, len, scalars_are_mont,
        (int16_t*)ws.digits.ptr, (uint32_t*)ws.counts.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    scan_4096_per_window_kernel<<<G1_MSM_WINDOWS, 512, 0, st>>>(
        (const uint32_t*)ws.counts.ptr,
        (uint32_t*)ws.offsets.ptr,
        (uint32_t*)ws.block_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    scan_window_sums_kernel<<<1, 1, 0, st>>>(
        (uint32_t*)ws.block_sums.ptr,
        G1_MSM_WINDOWS,
        (uint32_t*)ws.offsets.ptr + total_buckets);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    add_window_offsets_4096_kernel<<<G1_MSM_WINDOWS * 4U, 1024, 0, st>>>(
        (uint32_t*)ws.offsets.ptr,
        (uint32_t*)ws.cursors.ptr,
        (const uint32_t*)ws.block_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    uint32_t grid_m = (uint32_t)((m + 255ULL) / 256ULL);
    msm_scatter_kernel<<<grid_m, 256, 0, st>>>(
        (const int16_t*)ws.digits.ptr,
        (uint32_t*)ws.cursors.ptr,
        (uint32_t*)ws.sorted.ptr,
        G1_MSM_WINDOWS, m);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    return BN254_CUDA_OK;
}

int32_t launch_g2_msm_digits(
    StreamSlot* slot,
    const Fr* d_scalars,
    uint64_t len,
    uint32_t scalars_are_mont)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;
    uint64_t m = 4ULL * len;
    uint32_t total_buckets = (uint32_t)G2_MSM_WINDOWS * MSM_BUCKETS;

    CHECK_CUDA_SLOT(slot, ws.digits.ensure((size_t)G2_MSM_WINDOWS * m * sizeof(int16_t)));
    CHECK_CUDA_SLOT(slot, ws.counts.ensure(total_buckets * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.offsets.ensure((total_buckets + 1U) * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.cursors.ensure(total_buckets * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.block_sums.ensure((size_t)G2_MSM_WINDOWS * sizeof(uint32_t)));
    CHECK_CUDA_SLOT(slot, ws.sorted.ensure((size_t)G2_MSM_WINDOWS * m * sizeof(uint32_t)));

    CHECK_CUDA_SLOT(slot, cudaMemsetAsync(ws.counts.ptr, 0, total_buckets * sizeof(uint32_t), st));

    uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
    g2_msm_digits_kernel<<<grid_n, 256, 0, st>>>(
        d_scalars, len, scalars_are_mont,
        (int16_t*)ws.digits.ptr, (uint32_t*)ws.counts.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    scan_4096_per_window_kernel<<<G2_MSM_WINDOWS, 512, 0, st>>>(
        (const uint32_t*)ws.counts.ptr,
        (uint32_t*)ws.offsets.ptr,
        (uint32_t*)ws.block_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    scan_window_sums_kernel<<<1, 1, 0, st>>>(
        (uint32_t*)ws.block_sums.ptr,
        G2_MSM_WINDOWS,
        (uint32_t*)ws.offsets.ptr + total_buckets);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    add_window_offsets_4096_kernel<<<G2_MSM_WINDOWS * 4U, 1024, 0, st>>>(
        (uint32_t*)ws.offsets.ptr,
        (uint32_t*)ws.cursors.ptr,
        (const uint32_t*)ws.block_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    uint32_t grid_m = (uint32_t)((m + 255ULL) / 256ULL);
    msm_scatter_kernel<<<grid_m, 256, 0, st>>>(
        (const int16_t*)ws.digits.ptr,
        (uint32_t*)ws.cursors.ptr,
        (uint32_t*)ws.sorted.ptr,
        G2_MSM_WINDOWS, m);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    return BN254_CUDA_OK;
}

int32_t launch_g1_msm_single_dev(
    StreamSlot* slot,
    const G1Affine* d_bases,
    const Fr* d_scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    G1Jac* d_out_dst)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;
    uint64_t m = 2ULL * len;
    uint32_t total_buckets = (uint32_t)G1_MSM_WINDOWS * MSM_BUCKETS;

    CHECK_CUDA_SLOT(slot, ws.expanded.ensure(m * sizeof(G1Affine)));
    CHECK_CUDA_SLOT(slot, ws.buckets.ensure(total_buckets * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_sum.ensure((size_t)G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_w.ensure((size_t)G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.win_sums.ensure((size_t)G1_MSM_WINDOWS * sizeof(G1Jac)));

    int32_t rc = launch_g1_msm_digits(slot, d_scalars, len, scalars_are_mont);
    if (rc != BN254_CUDA_OK) return rc;

    uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
    g1_msm_expand_kernel<<<grid_n, 256, 0, st>>>(d_bases, len, (G1Affine*)ws.expanded.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    uint32_t grid_b = (total_buckets + 31U) / 32U;
    g1_accumulate_buckets_kernel<<<grid_b, 128, 0, st>>>(
        (const G1Affine*)ws.expanded.ptr,
        (const uint32_t*)ws.offsets.ptr,
        (const uint32_t*)ws.sorted.ptr,
        total_buckets,
        (G1Jac*)ws.buckets.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g1_reduce_stage1_kernel<<<G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS, 32, 0, st>>>(
        (const G1Jac*)ws.buckets.ptr,
        (G1Jac*)ws.chunk_sum.ptr,
        (G1Jac*)ws.chunk_w.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g1_reduce_stage2_kernel<<<G1_MSM_WINDOWS, 1, 0, st>>>(
        (const G1Jac*)ws.chunk_sum.ptr,
        (const G1Jac*)ws.chunk_w.ptr,
        (G1Jac*)ws.win_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g1_combine_windows_kernel<<<1, 1, 0, st>>>(
        (const G1Jac*)ws.win_sums.ptr,
        G1_MSM_WINDOWS,
        d_out_dst);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    return BN254_CUDA_OK;
}

int32_t launch_g1_msm_pair_dev(
    StreamSlot* slot,
    const G1Affine* d_bases_a,
    const G1Affine* d_bases_b,
    const Fr* d_scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    G1Jac* d_out_a,
    G1Jac* d_out_b,
    bool bases_already_expanded = false)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;
    uint64_t m = 2ULL * len;
    uint32_t total_buckets = (uint32_t)G1_MSM_WINDOWS * MSM_BUCKETS;

    if (!bases_already_expanded) {
        CHECK_CUDA_SLOT(slot, ws.expanded.ensure(m * sizeof(G1Affine)));
        CHECK_CUDA_SLOT(slot, ws.expanded_b.ensure(m * sizeof(G1Affine)));
    }
    CHECK_CUDA_SLOT(slot, ws.buckets.ensure(total_buckets * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.buckets_b.ensure(total_buckets * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_sum.ensure((size_t)G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_w.ensure((size_t)G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_sum_b.ensure((size_t)G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_w_b.ensure((size_t)G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.win_sums.ensure((size_t)G1_MSM_WINDOWS * sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.win_sums_b.ensure((size_t)G1_MSM_WINDOWS * sizeof(G1Jac)));

    int32_t rc = launch_g1_msm_digits(slot, d_scalars, len, scalars_are_mont);
    if (rc != BN254_CUDA_OK) return rc;

    const G1Affine* exp_a = d_bases_a;
    const G1Affine* exp_b = d_bases_b;
    if (!bases_already_expanded) {
        uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
        g1_msm_expand_kernel<<<grid_n, 256, 0, st>>>(d_bases_a, len, (G1Affine*)ws.expanded.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());
        g1_msm_expand_kernel<<<grid_n, 256, 0, st>>>(d_bases_b, len, (G1Affine*)ws.expanded_b.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());
        exp_a = (const G1Affine*)ws.expanded.ptr;
        exp_b = (const G1Affine*)ws.expanded_b.ptr;
    }

    uint32_t grid_b = (total_buckets + 31U) / 32U;
    g1_accumulate_buckets_pair_kernel<<<grid_b, 128, 0, st>>>(
        exp_a,
        exp_b,
        (const uint32_t*)ws.offsets.ptr,
        (const uint32_t*)ws.sorted.ptr,
        total_buckets,
        (G1Jac*)ws.buckets.ptr,
        (G1Jac*)ws.buckets_b.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g1_reduce_stage1_kernel<<<G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS, 32, 0, st>>>(
        (const G1Jac*)ws.buckets.ptr,
        (G1Jac*)ws.chunk_sum.ptr,
        (G1Jac*)ws.chunk_w.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    g1_reduce_stage1_kernel<<<G1_MSM_WINDOWS * MSM_REDUCE_CHUNKS, 32, 0, st>>>(
        (const G1Jac*)ws.buckets_b.ptr,
        (G1Jac*)ws.chunk_sum_b.ptr,
        (G1Jac*)ws.chunk_w_b.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g1_reduce_stage2_kernel<<<G1_MSM_WINDOWS, 1, 0, st>>>(
        (const G1Jac*)ws.chunk_sum.ptr,
        (const G1Jac*)ws.chunk_w.ptr,
        (G1Jac*)ws.win_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    g1_reduce_stage2_kernel<<<G1_MSM_WINDOWS, 1, 0, st>>>(
        (const G1Jac*)ws.chunk_sum_b.ptr,
        (const G1Jac*)ws.chunk_w_b.ptr,
        (G1Jac*)ws.win_sums_b.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g1_combine_windows_kernel<<<1, 1, 0, st>>>(
        (const G1Jac*)ws.win_sums.ptr, G1_MSM_WINDOWS, d_out_a);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    g1_combine_windows_kernel<<<1, 1, 0, st>>>(
        (const G1Jac*)ws.win_sums_b.ptr, G1_MSM_WINDOWS, d_out_b);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    return BN254_CUDA_OK;
}

int32_t launch_g2_msm_single_dev(
    StreamSlot* slot,
    const G2Affine* d_bases,
    const Fr* d_scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    G2Jac* d_out_dst)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;
    uint64_t m = 4ULL * len;
    uint32_t total_buckets = (uint32_t)G2_MSM_WINDOWS * MSM_BUCKETS;

    CHECK_CUDA_SLOT(slot, ws.expanded.ensure(m * sizeof(G2Affine)));
    CHECK_CUDA_SLOT(slot, ws.buckets.ensure(total_buckets * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_sum.ensure((size_t)G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_w.ensure((size_t)G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.win_sums.ensure((size_t)G2_MSM_WINDOWS * sizeof(G2Jac)));

    int32_t rc = launch_g2_msm_digits(slot, d_scalars, len, scalars_are_mont);
    if (rc != BN254_CUDA_OK) return rc;

    uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
    g2_msm_expand_kernel<<<grid_n, 256, 0, st>>>(d_bases, len, (G2Affine*)ws.expanded.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    uint32_t grid_b = (total_buckets + 15U) / 16U;
    g2_accumulate_buckets_kernel<<<grid_b, 64, 0, st>>>(
        (const G2Affine*)ws.expanded.ptr,
        (const uint32_t*)ws.offsets.ptr,
        (const uint32_t*)ws.sorted.ptr,
        total_buckets,
        (G2Jac*)ws.buckets.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_reduce_stage1_kernel<<<G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS, 32, 0, st>>>(
        (const G2Jac*)ws.buckets.ptr,
        (G2Jac*)ws.chunk_sum.ptr,
        (G2Jac*)ws.chunk_w.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_reduce_stage2_kernel<<<G2_MSM_WINDOWS, 1, 0, st>>>(
        (const G2Jac*)ws.chunk_sum.ptr,
        (const G2Jac*)ws.chunk_w.ptr,
        (G2Jac*)ws.win_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_combine_windows_kernel<<<1, 1, 0, st>>>(
        (const G2Jac*)ws.win_sums.ptr,
        G2_MSM_WINDOWS,
        d_out_dst);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    return BN254_CUDA_OK;
}

int32_t launch_g2_msm_pair_dev(
    StreamSlot* slot,
    const G2Affine* d_bases_a,
    const G2Affine* d_bases_b,
    const Fr* d_scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    G2Jac* d_out_a,
    G2Jac* d_out_b,
    bool bases_already_expanded = false)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;
    uint64_t m = 4ULL * len;
    uint32_t total_buckets = (uint32_t)G2_MSM_WINDOWS * MSM_BUCKETS;

    if (!bases_already_expanded) {
        CHECK_CUDA_SLOT(slot, ws.expanded.ensure(m * sizeof(G2Affine)));
        CHECK_CUDA_SLOT(slot, ws.expanded_b.ensure(m * sizeof(G2Affine)));
    }
    CHECK_CUDA_SLOT(slot, ws.buckets.ensure(total_buckets * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.buckets_b.ensure(total_buckets * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_sum.ensure((size_t)G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_w.ensure((size_t)G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_sum_b.ensure((size_t)G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.chunk_w_b.ensure((size_t)G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.win_sums.ensure((size_t)G2_MSM_WINDOWS * sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.win_sums_b.ensure((size_t)G2_MSM_WINDOWS * sizeof(G2Jac)));

    int32_t rc = launch_g2_msm_digits(slot, d_scalars, len, scalars_are_mont);
    if (rc != BN254_CUDA_OK) return rc;

    const G2Affine* exp_a = d_bases_a;
    const G2Affine* exp_b = d_bases_b;
    if (!bases_already_expanded) {
        uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
        g2_msm_expand_kernel<<<grid_n, 256, 0, st>>>(d_bases_a, len, (G2Affine*)ws.expanded.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());
        g2_msm_expand_kernel<<<grid_n, 256, 0, st>>>(d_bases_b, len, (G2Affine*)ws.expanded_b.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());
        exp_a = (const G2Affine*)ws.expanded.ptr;
        exp_b = (const G2Affine*)ws.expanded_b.ptr;
    }

    uint32_t grid_b = (total_buckets + 15U) / 16U;
    g2_accumulate_buckets_pair_kernel<<<grid_b, 64, 0, st>>>(
        exp_a,
        exp_b,
        (const uint32_t*)ws.offsets.ptr,
        (const uint32_t*)ws.sorted.ptr,
        total_buckets,
        (G2Jac*)ws.buckets.ptr,
        (G2Jac*)ws.buckets_b.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_reduce_stage1_kernel<<<G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS, 32, 0, st>>>(
        (const G2Jac*)ws.buckets.ptr,
        (G2Jac*)ws.chunk_sum.ptr,
        (G2Jac*)ws.chunk_w.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    g2_reduce_stage1_kernel<<<G2_MSM_WINDOWS * MSM_REDUCE_CHUNKS, 32, 0, st>>>(
        (const G2Jac*)ws.buckets_b.ptr,
        (G2Jac*)ws.chunk_sum_b.ptr,
        (G2Jac*)ws.chunk_w_b.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_reduce_stage2_kernel<<<G2_MSM_WINDOWS, 1, 0, st>>>(
        (const G2Jac*)ws.chunk_sum.ptr,
        (const G2Jac*)ws.chunk_w.ptr,
        (G2Jac*)ws.win_sums.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    g2_reduce_stage2_kernel<<<G2_MSM_WINDOWS, 1, 0, st>>>(
        (const G2Jac*)ws.chunk_sum_b.ptr,
        (const G2Jac*)ws.chunk_w_b.ptr,
        (G2Jac*)ws.win_sums_b.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_combine_windows_kernel<<<1, 1, 0, st>>>(
        (const G2Jac*)ws.win_sums.ptr, G2_MSM_WINDOWS, d_out_a);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    g2_combine_windows_kernel<<<1, 1, 0, st>>>(
        (const G2Jac*)ws.win_sums_b.ptr, G2_MSM_WINDOWS, d_out_b);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());
    return BN254_CUDA_OK;
}

// Unified Miller planner & launcher for device-resident G1/G2 pointer arrays.
int32_t launch_miller_products_device(
    StreamSlot* slot,
    const G1Affine* const* h_dev_g1_ptrs,
    uint32_t num_g1_vecs,
    const G2Affine* const* h_dev_g2_ptrs,
    uint32_t num_g2_vecs,
    uint64_t len,
    const Bn254MillerProductDesc* products,
    uint32_t num_products,
    const Bn254MillerTermDesc* terms,
    uint32_t total_terms)
{
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    const size_t bytes_per_g2_elem = (size_t)NUM_MILLER_LINES * sizeof(EllCoeff); // 87 * 192 = 16,704 B
    const DeviceCaps& caps = get_device_caps();
    // 1.25 GiB line buffer on <=32 GiB GPUs (Pass 2 fits in 1 shot, Pass 1 in 4 chunks of 8192);
    // 3.5 GiB on >=40 GiB GPUs (1-shot Pass 1 at N=65536).
    size_t target_line_bytes = (caps.vram_total >= (40ULL << 30))
        ? (3584ULL << 20)
        : (1280ULL << 20);
    uint64_t batch_cap = (uint64_t)(target_line_bytes / ((size_t)num_g2_vecs * bytes_per_g2_elem));
    if (batch_cap == 0) batch_cap = 1;
    uint64_t max_m = std::min(len, batch_cap);
    if (max_m < len && max_m >= 64ULL) {
        max_m = floor_pow2_u64(max_m);
    }

    // Balanced power-of-2 accumulator plan: exact divisors of `max_m` when power of 2,
    // eliminating tail imbalance and capping acc_cnt <= max_m at small sizes.
    uint64_t active_terms = 0;
    for (uint32_t p = 0; p < num_products; p++) active_terms += products[p].term_count;
    uint64_t target_threads = (caps.sm_count > 0)
        ? (uint64_t)caps.sm_count * 256ULL
        : 49152ULL;
    uint64_t base_acc = 256ULL;
    if (active_terms > 0) {
        base_acc = (target_threads + active_terms - 1ULL) / active_terms;
        if (base_acc < 64ULL) base_acc = 64ULL;
    }

    // Cap accumulators so each thread amortizes the 63 Fp12 squarings across >= 4 pairs
    // whenever `max_m >= 16` (eliminating 1-pair/thread squaring bloat in mid-size GIPA rounds).
    uint64_t max_acc_cap = (max_m >= 64ULL) ? (max_m >> 3) : ((max_m >= 16ULL) ? (max_m >> 2) : max_m);
    if (max_acc_cap < 1ULL) max_acc_cap = 1ULL;
    // Keep enough threads on huge GPUs when max_m is large.
    if (max_m >= 1024ULL && active_terms > 0 && active_terms * max_acc_cap < target_threads / 2ULL) {
        max_acc_cap = std::min<uint64_t>(max_m >> 2, (target_threads / 2ULL + active_terms - 1ULL) / active_terms);
    }

    bool max_m_pow2 = (max_m & (max_m - 1ULL)) == 0ULL;
    std::vector<MillerAccumPlan> h_plan(num_products);
    uint32_t total_acc_threads = 0;
    uint32_t max_acc_cnt = 0;
    for (uint32_t p = 0; p < num_products; p++) {
        uint32_t tc = products[p].term_count;
        uint32_t acc_cnt = 0;
        if (tc > 0) {
            uint64_t desired = base_acc * (uint64_t)tc;
            if (desired > max_acc_cap) desired = max_acc_cap;
            if (max_m_pow2) {
                desired = nearest_pow2_clamped(desired, max_acc_cap);
            } else {
                if (desired > max_acc_cap) desired = max_acc_cap;
                if (desired == 0) desired = 1;
            }
            acc_cnt = (uint32_t)desired;
        }
        h_plan[p] = MillerAccumPlan{total_acc_threads, acc_cnt};
        total_acc_threads += acc_cnt;
        if (acc_cnt > max_acc_cnt) max_acc_cnt = acc_cnt;
    }

    uint32_t slices_per_prod = 1U;
    if (max_acc_cnt >= 256U) {
        slices_per_prod = max_acc_cnt / 128U;
        if (slices_per_prod > 32U) slices_per_prod = 32U;
        if (slices_per_prod < 2U) slices_per_prod = 2U;
    }

    if (num_g1_vecs > 0) {
        CHECK_CUDA_SLOT(slot, ws.miller_g1_ptrs.ensure((size_t)num_g1_vecs * sizeof(const G1Affine*)));
    }
    CHECK_CUDA_SLOT(slot, ws.miller_g2_ptrs.ensure((size_t)num_g2_vecs * sizeof(const G2Affine*)));
    CHECK_CUDA_SLOT(slot, ws.miller_g2_inf.ensure((size_t)num_g2_vecs * max_m * sizeof(uint8_t)));
    CHECK_CUDA_SLOT(slot, ws.miller_lines.ensure((size_t)num_g2_vecs * max_m * bytes_per_g2_elem));
    CHECK_CUDA_SLOT(slot, ws.miller_prods.ensure((size_t)num_products * sizeof(Bn254MillerProductDesc)));
    CHECK_CUDA_SLOT(slot, ws.miller_plan.ensure((size_t)num_products * sizeof(MillerAccumPlan)));
    if (total_terms > 0) {
        CHECK_CUDA_SLOT(slot, ws.miller_terms.ensure((size_t)total_terms * sizeof(Bn254MillerTermDesc)));
    }
    CHECK_CUDA_SLOT(slot, ws.miller_partials.ensure((size_t)total_acc_threads * sizeof(Fp12)));
    if (slices_per_prod > 1U) {
        CHECK_CUDA_SLOT(slot, ws.miller_stage1.ensure((size_t)num_products * slices_per_prod * sizeof(Fp12)));
    }
    CHECK_CUDA_SLOT(slot, ws.miller_acc.ensure((size_t)num_products * sizeof(Fp12)));

    // Pack all tiny metadata arrays into a single pinned H2D staging buffer (zero overwrite).
    size_t sz_g1p = (size_t)num_g1_vecs * sizeof(const G1Affine*);
    size_t sz_g2p = (size_t)num_g2_vecs * sizeof(const G2Affine*);
    size_t sz_prods = (size_t)num_products * sizeof(Bn254MillerProductDesc);
    size_t sz_plan = (size_t)num_products * sizeof(MillerAccumPlan);
    size_t sz_terms = (size_t)total_terms * sizeof(Bn254MillerTermDesc);
    size_t meta_total = sz_g1p + sz_g2p + sz_prods + sz_plan + sz_terms;
    CHECK_CUDA_SLOT(slot, slot->stage_h2d.ensure(meta_total));
    uint8_t* p_stage = (uint8_t*)slot->stage_h2d.ptr;
    size_t off = 0;
    if (sz_g1p > 0) {
        std::memcpy(p_stage + off, h_dev_g1_ptrs, sz_g1p);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.miller_g1_ptrs.ptr, p_stage + off, sz_g1p, cudaMemcpyHostToDevice, st));
        off += sz_g1p;
    }
    std::memcpy(p_stage + off, h_dev_g2_ptrs, sz_g2p);
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.miller_g2_ptrs.ptr, p_stage + off, sz_g2p, cudaMemcpyHostToDevice, st));
    off += sz_g2p;

    std::memcpy(p_stage + off, products, sz_prods);
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.miller_prods.ptr, p_stage + off, sz_prods, cudaMemcpyHostToDevice, st));
    off += sz_prods;

    std::memcpy(p_stage + off, h_plan.data(), sz_plan);
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.miller_plan.ptr, p_stage + off, sz_plan, cudaMemcpyHostToDevice, st));
    off += sz_plan;

    if (sz_terms > 0) {
        std::memcpy(p_stage + off, terms, sz_terms);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.miller_terms.ptr, p_stage + off, sz_terms, cudaMemcpyHostToDevice, st));
    }

    miller_init_acc_kernel<<<(num_products + 127U) / 128U, 128, 0, st>>>((Fp12*)ws.miller_acc.ptr, num_products);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    for (uint64_t start = 0; start < len; start += max_m) {
        uint64_t m = std::min(max_m, len - start);
        uint64_t total_g2 = (uint64_t)num_g2_vecs * m;
        uint32_t prep_grid = (uint32_t)((total_g2 + 127ULL) / 128ULL);
        prepare_g2_lines_kernel<<<prep_grid, 128, 0, st>>>(
            (const G2Affine* const*)ws.miller_g2_ptrs.ptr,
            start, num_g2_vecs, m,
            (uint8_t*)ws.miller_g2_inf.ptr,
            (uint4*)ws.miller_lines.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());

        uint32_t miller_grid = (total_acc_threads + 127U) / 128U;
        miller_accumulate_kernel<<<miller_grid, 128, 0, st>>>(
            (const G1Affine* const*)ws.miller_g1_ptrs.ptr,
            start,
            (const uint8_t*)ws.miller_g2_inf.ptr,
            (const uint4*)ws.miller_lines.ptr,
            num_g2_vecs, m,
            (const Bn254MillerProductDesc*)ws.miller_prods.ptr,
            (const MillerAccumPlan*)ws.miller_plan.ptr,
            num_products,
            total_acc_threads,
            (const Bn254MillerTermDesc*)ws.miller_terms.ptr,
            (Fp12*)ws.miller_partials.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());

        if (slices_per_prod > 1U) {
            miller_reduce_stage1_kernel<<<num_products * slices_per_prod, 64, 0, st>>>(
                (const Fp12*)ws.miller_partials.ptr,
                (const MillerAccumPlan*)ws.miller_plan.ptr,
                num_products,
                slices_per_prod,
                (Fp12*)ws.miller_stage1.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());

            miller_reduce_stage2_kernel<<<num_products, 32, 0, st>>>(
                (const Fp12*)ws.miller_stage1.ptr,
                num_products,
                slices_per_prod,
                (Fp12*)ws.miller_acc.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());
        } else {
            miller_reduce_single_kernel<<<num_products, 64, 0, st>>>(
                (const Fp12*)ws.miller_partials.ptr,
                (const MillerAccumPlan*)ws.miller_plan.ptr,
                num_products,
                (Fp12*)ws.miller_acc.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());
        }
    }
    return BN254_CUDA_OK;
}

} // namespace

// ---- GPU-Resident GIPA Session State ---------------------------------------

struct Bn254GipaSession {
    uint64_t n = 0;
    uint64_t cur_len = 0;
    uint32_t r_scalars_are_mont = 1;

    BufSlot a, a_alt;
    BufSlot b, b_alt;
    BufSlot c, c_alt;
    BufSlot v1, v1_alt;
    BufSlot v2, v2_alt;
    BufSlot w1, w1_alt;
    BufSlot w2, w2_alt;
    BufSlot r_vec;
    BufSlot r_inv;

    void release_all() {
        a.release(); a_alt.release();
        b.release(); b_alt.release();
        c.release(); c_alt.release();
        v1.release(); v1_alt.release();
        v2.release(); v2_alt.release();
        w1.release(); w1_alt.release();
        w2.release(); w2_alt.release();
        r_vec.release();
        r_inv.release();
    }
};

// ---- Static SRS & Reusable Session Caches ----------------------------------
namespace {

static constexpr uint64_t SRS_CACHE_MIN_LEN = 1024ULL;

template <typename T>
static void fill_sample8(const T* p, uint64_t len, T out[8]) {
    for (int k = 0; k < 8; ++k) {
        out[k] = p[(uint64_t)k * (len - 1ULL) / 7ULL];
    }
}

template <typename T>
static bool eq_sample8(const T a[8], const T b[8]) {
    return std::memcmp(a, b, 8 * sizeof(T)) == 0;
}

struct GipaSrsCache {
    uint64_t n = 0;
    const void* ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    G2Affine s_v1[8]{}, s_v2[8]{};
    G1Affine s_w1[8]{}, s_w2[8]{};
    BufSlot v1, v2, w1, w2;
    bool valid = false;
};

struct KzgG1PairCache {
    std::mutex mu;
    uint64_t len = 0;
    const void* ptr_a = nullptr;
    const void* ptr_b = nullptr;
    G1Affine sa[8]{}, sb[8]{};
    BufSlot exp_a, exp_b;
    bool valid = false;
};

struct KzgG2PairCache {
    std::mutex mu;
    uint64_t len = 0;
    const void* ptr_a = nullptr;
    const void* ptr_b = nullptr;
    G2Affine sa[8]{}, sb[8]{};
    BufSlot exp_a, exp_b;
    bool valid = false;
};

static Bn254GipaSession* g_recycled_session = nullptr;
static GipaSrsCache g_gipa_srs_cache;
static KzgG1PairCache g_kzg_g1_cache;
static KzgG2PairCache g_kzg_g2_cache;

} // namespace

// ============================================================================
// Extern "C" FFI Implementation
// ============================================================================

extern "C" {

uint32_t bn254_cuda_abi_version(void) { return BN254_FFI_ABI_VERSION; }

int32_t bn254_cuda_g1_msm(
    const Bn254G1Affine* bases,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G1Projective* out)
{
    if (!out) return BN254_CUDA_ERR_NULL_PTR;
    if (len == 0) {
        *out = g1_jac_zero();
        return BN254_CUDA_OK;
    }
    if (!bases || !scalars) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_b = (size_t)len * sizeof(G1Affine);
    size_t sz_s = (size_t)len * sizeof(Fr);
    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_b));
    CHECK_CUDA_SLOT(slot, ws.scalars.ensure(sz_s));
    CHECK_CUDA_SLOT(slot, ws.out_pt.ensure(sizeof(G1Jac)));

    if (sz_b + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(sz_b + sz_s) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, bases, sz_b);
        std::memcpy(p + sz_b, scalars, sz_s);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + sz_b, sz_s, cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, bases, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
    }

    int32_t rc = launch_g1_msm_single_dev(
        slot, (const G1Affine*)ws.bases_a.ptr, (const Fr*)ws.scalars.ptr,
        len, scalars_are_mont, (G1Jac*)ws.out_pt.ptr);
    if (rc != BN254_CUDA_OK) return rc;

    CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(slot->stage_d2h.ptr, ws.out_pt.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    std::memcpy(out, slot->stage_d2h.ptr, sizeof(G1Jac));
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g1_msm_pair(
    const Bn254G1Affine* bases_a,
    const Bn254G1Affine* bases_b,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G1Projective* out_a,
    Bn254G1Projective* out_b)
{
    if (!out_a || !out_b) return BN254_CUDA_ERR_NULL_PTR;
    if (len == 0) {
        *out_a = g1_jac_zero();
        *out_b = g1_jac_zero();
        return BN254_CUDA_OK;
    }
    if (!bases_a || !bases_b || !scalars) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_b = (size_t)len * sizeof(G1Affine);
    size_t sz_s = (size_t)len * sizeof(Fr);
    CHECK_CUDA_SLOT(slot, ws.scalars.ensure(sz_s));
    CHECK_CUDA_SLOT(slot, ws.out_pt.ensure(sizeof(G1Jac)));
    CHECK_CUDA_SLOT(slot, ws.out_pt_b.ensure(sizeof(G1Jac)));

    int32_t rc = BN254_CUDA_OK;
    if (len >= SRS_CACHE_MIN_LEN) {
        std::lock_guard<std::mutex> cache_lock(g_kzg_g1_cache.mu);
        G1Affine sa[8], sb[8];
        fill_sample8(bases_a, len, sa);
        fill_sample8(bases_b, len, sb);
        bool hit = g_kzg_g1_cache.valid && g_kzg_g1_cache.len == len &&
                   g_kzg_g1_cache.ptr_a == bases_a && g_kzg_g1_cache.ptr_b == bases_b &&
                   eq_sample8(g_kzg_g1_cache.sa, sa) && eq_sample8(g_kzg_g1_cache.sb, sb);
        if (!hit) {
            CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_b));
            CHECK_CUDA_SLOT(slot, ws.bases_b.ensure(sz_b));
            CHECK_CUDA_SLOT(slot, g_kzg_g1_cache.exp_a.ensure(2ULL * sz_b));
            CHECK_CUDA_SLOT(slot, g_kzg_g1_cache.exp_b.ensure(2ULL * sz_b));
            if (2 * sz_b + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_b + sz_s) == cudaSuccess) {
                uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
                std::memcpy(p, bases_a, sz_b);
                std::memcpy(p + sz_b, bases_b, sz_b);
                std::memcpy(p + 2 * sz_b, scalars, sz_s);
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, p + sz_b, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + 2 * sz_b, sz_s, cudaMemcpyHostToDevice, st));
            } else {
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, bases_a, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, bases_b, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
            }
            uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
            g1_msm_expand_kernel<<<grid_n, 256, 0, st>>>((const G1Affine*)ws.bases_a.ptr, len, (G1Affine*)g_kzg_g1_cache.exp_a.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());
            g1_msm_expand_kernel<<<grid_n, 256, 0, st>>>((const G1Affine*)ws.bases_b.ptr, len, (G1Affine*)g_kzg_g1_cache.exp_b.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());
            g_kzg_g1_cache.len = len;
            g_kzg_g1_cache.ptr_a = bases_a;
            g_kzg_g1_cache.ptr_b = bases_b;
            std::memcpy(g_kzg_g1_cache.sa, sa, sizeof(sa));
            std::memcpy(g_kzg_g1_cache.sb, sb, sizeof(sb));
            g_kzg_g1_cache.valid = true;
        } else {
            CHECK_CUDA_SLOT(slot, copy_h2d_staged(ws.scalars.ptr, scalars, sz_s, slot->stage_h2d, st));
        }
        rc = launch_g1_msm_pair_dev(
            slot, (const G1Affine*)g_kzg_g1_cache.exp_a.ptr, (const G1Affine*)g_kzg_g1_cache.exp_b.ptr,
            (const Fr*)ws.scalars.ptr, len, scalars_are_mont,
            (G1Jac*)ws.out_pt.ptr, (G1Jac*)ws.out_pt_b.ptr, true);
        if (rc != BN254_CUDA_OK) return rc;
        CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(2 * sizeof(G1Jac)));
        uint8_t* d2h = (uint8_t*)slot->stage_d2h.ptr;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h, ws.out_pt.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h + sizeof(G1Jac), ws.out_pt_b.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
        std::memcpy(out_a, d2h, sizeof(G1Jac));
        std::memcpy(out_b, d2h + sizeof(G1Jac), sizeof(G1Jac));
        return BN254_CUDA_OK;
    }

    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_b));
    CHECK_CUDA_SLOT(slot, ws.bases_b.ensure(sz_b));
    if (2 * sz_b + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_b + sz_s) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, bases_a, sz_b);
        std::memcpy(p + sz_b, bases_b, sz_b);
        std::memcpy(p + 2 * sz_b, scalars, sz_s);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, p + sz_b, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + 2 * sz_b, sz_s, cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, bases_a, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, bases_b, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
    }

    rc = launch_g1_msm_pair_dev(
        slot, (const G1Affine*)ws.bases_a.ptr, (const G1Affine*)ws.bases_b.ptr,
        (const Fr*)ws.scalars.ptr, len, scalars_are_mont,
        (G1Jac*)ws.out_pt.ptr, (G1Jac*)ws.out_pt_b.ptr);
    if (rc != BN254_CUDA_OK) return rc;

    CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(2 * sizeof(G1Jac)));
    uint8_t* d2h = (uint8_t*)slot->stage_d2h.ptr;
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h, ws.out_pt.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h + sizeof(G1Jac), ws.out_pt_b.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    std::memcpy(out_a, d2h, sizeof(G1Jac));
    std::memcpy(out_b, d2h + sizeof(G1Jac), sizeof(G1Jac));
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g2_msm(
    const Bn254G2Affine* bases,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G2Projective* out)
{
    if (!out) return BN254_CUDA_ERR_NULL_PTR;
    if (len == 0) {
        *out = g2_jac_zero();
        return BN254_CUDA_OK;
    }
    if (!bases || !scalars) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_b = (size_t)len * sizeof(G2Affine);
    size_t sz_s = (size_t)len * sizeof(Fr);
    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_b));
    CHECK_CUDA_SLOT(slot, ws.scalars.ensure(sz_s));
    CHECK_CUDA_SLOT(slot, ws.out_pt.ensure(sizeof(G2Jac)));

    if (sz_b + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(sz_b + sz_s) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, bases, sz_b);
        std::memcpy(p + sz_b, scalars, sz_s);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + sz_b, sz_s, cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, bases, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
    }

    int32_t rc = launch_g2_msm_single_dev(
        slot, (const G2Affine*)ws.bases_a.ptr, (const Fr*)ws.scalars.ptr,
        len, scalars_are_mont, (G2Jac*)ws.out_pt.ptr);
    if (rc != BN254_CUDA_OK) return rc;

    CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(slot->stage_d2h.ptr, ws.out_pt.ptr, sizeof(G2Jac), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    std::memcpy(out, slot->stage_d2h.ptr, sizeof(G2Jac));
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g2_msm_pair(
    const Bn254G2Affine* bases_a,
    const Bn254G2Affine* bases_b,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G2Projective* out_a,
    Bn254G2Projective* out_b)
{
    if (!out_a || !out_b) return BN254_CUDA_ERR_NULL_PTR;
    if (len == 0) {
        *out_a = g2_jac_zero();
        *out_b = g2_jac_zero();
        return BN254_CUDA_OK;
    }
    if (!bases_a || !bases_b || !scalars) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_b = (size_t)len * sizeof(G2Affine);
    size_t sz_s = (size_t)len * sizeof(Fr);
    CHECK_CUDA_SLOT(slot, ws.scalars.ensure(sz_s));
    CHECK_CUDA_SLOT(slot, ws.out_pt.ensure(sizeof(G2Jac)));
    CHECK_CUDA_SLOT(slot, ws.out_pt_b.ensure(sizeof(G2Jac)));

    int32_t rc = BN254_CUDA_OK;
    if (len >= SRS_CACHE_MIN_LEN) {
        std::lock_guard<std::mutex> cache_lock(g_kzg_g2_cache.mu);
        G2Affine sa[8], sb[8];
        fill_sample8(bases_a, len, sa);
        fill_sample8(bases_b, len, sb);
        bool hit = g_kzg_g2_cache.valid && g_kzg_g2_cache.len == len &&
                   g_kzg_g2_cache.ptr_a == bases_a && g_kzg_g2_cache.ptr_b == bases_b &&
                   eq_sample8(g_kzg_g2_cache.sa, sa) && eq_sample8(g_kzg_g2_cache.sb, sb);
        if (!hit) {
            CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_b));
            CHECK_CUDA_SLOT(slot, ws.bases_b.ensure(sz_b));
            CHECK_CUDA_SLOT(slot, g_kzg_g2_cache.exp_a.ensure(4ULL * sz_b));
            CHECK_CUDA_SLOT(slot, g_kzg_g2_cache.exp_b.ensure(4ULL * sz_b));
            if (2 * sz_b + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_b + sz_s) == cudaSuccess) {
                uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
                std::memcpy(p, bases_a, sz_b);
                std::memcpy(p + sz_b, bases_b, sz_b);
                std::memcpy(p + 2 * sz_b, scalars, sz_s);
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, p + sz_b, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + 2 * sz_b, sz_s, cudaMemcpyHostToDevice, st));
            } else {
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, bases_a, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, bases_b, sz_b, cudaMemcpyHostToDevice, st));
                CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
            }
            uint32_t grid_n = (uint32_t)((len + 255ULL) / 256ULL);
            g2_msm_expand_kernel<<<grid_n, 256, 0, st>>>((const G2Affine*)ws.bases_a.ptr, len, (G2Affine*)g_kzg_g2_cache.exp_a.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());
            g2_msm_expand_kernel<<<grid_n, 256, 0, st>>>((const G2Affine*)ws.bases_b.ptr, len, (G2Affine*)g_kzg_g2_cache.exp_b.ptr);
            CHECK_CUDA_SLOT(slot, cudaGetLastError());
            g_kzg_g2_cache.len = len;
            g_kzg_g2_cache.ptr_a = bases_a;
            g_kzg_g2_cache.ptr_b = bases_b;
            std::memcpy(g_kzg_g2_cache.sa, sa, sizeof(sa));
            std::memcpy(g_kzg_g2_cache.sb, sb, sizeof(sb));
            g_kzg_g2_cache.valid = true;
        } else {
            CHECK_CUDA_SLOT(slot, copy_h2d_staged(ws.scalars.ptr, scalars, sz_s, slot->stage_h2d, st));
        }
        rc = launch_g2_msm_pair_dev(
            slot, (const G2Affine*)g_kzg_g2_cache.exp_a.ptr, (const G2Affine*)g_kzg_g2_cache.exp_b.ptr,
            (const Fr*)ws.scalars.ptr, len, scalars_are_mont,
            (G2Jac*)ws.out_pt.ptr, (G2Jac*)ws.out_pt_b.ptr, true);
        if (rc != BN254_CUDA_OK) return rc;
        CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(2 * sizeof(G2Jac)));
        uint8_t* d2h = (uint8_t*)slot->stage_d2h.ptr;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h, ws.out_pt.ptr, sizeof(G2Jac), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h + sizeof(G2Jac), ws.out_pt_b.ptr, sizeof(G2Jac), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
        std::memcpy(out_a, d2h, sizeof(G2Jac));
        std::memcpy(out_b, d2h + sizeof(G2Jac), sizeof(G2Jac));
        return BN254_CUDA_OK;
    }

    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_b));
    CHECK_CUDA_SLOT(slot, ws.bases_b.ensure(sz_b));
    if (2 * sz_b + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_b + sz_s) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, bases_a, sz_b);
        std::memcpy(p + sz_b, bases_b, sz_b);
        std::memcpy(p + 2 * sz_b, scalars, sz_s);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, p + sz_b, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + 2 * sz_b, sz_s, cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, bases_a, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, bases_b, sz_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
    }

    rc = launch_g2_msm_pair_dev(
        slot, (const G2Affine*)ws.bases_a.ptr, (const G2Affine*)ws.bases_b.ptr,
        (const Fr*)ws.scalars.ptr, len, scalars_are_mont,
        (G2Jac*)ws.out_pt.ptr, (G2Jac*)ws.out_pt_b.ptr);
    if (rc != BN254_CUDA_OK) return rc;

    CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(2 * sizeof(G2Jac)));
    uint8_t* d2h = (uint8_t*)slot->stage_d2h.ptr;
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h, ws.out_pt.ptr, sizeof(G2Jac), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(d2h + sizeof(G2Jac), ws.out_pt_b.ptr, sizeof(G2Jac), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    std::memcpy(out_a, d2h, sizeof(G2Jac));
    std::memcpy(out_b, d2h + sizeof(G2Jac), sizeof(G2Jac));
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g1_scale_pair(
    const Bn254G1Affine* in_a,
    const Bn254G1Affine* in_b,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G1Affine* out_a,
    Bn254G1Affine* out_b)
{
    if (len == 0) return BN254_CUDA_OK;
    if (!in_a || !in_b || !scalars || !out_a || !out_b) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_g1 = (size_t)len * sizeof(G1Affine);
    size_t sz_s = (size_t)len * sizeof(Fr);
    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_g1));
    CHECK_CUDA_SLOT(slot, ws.bases_b.ensure(sz_g1));
    CHECK_CUDA_SLOT(slot, ws.scalars.ensure(sz_s));
    CHECK_CUDA_SLOT(slot, ws.fold_left.ensure(sz_g1));
    CHECK_CUDA_SLOT(slot, ws.fold_right.ensure(sz_g1));

    if (2 * sz_g1 + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_g1 + sz_s) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, in_a, sz_g1);
        std::memcpy(p + sz_g1, in_b, sz_g1);
        std::memcpy(p + 2 * sz_g1, scalars, sz_s);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, p + sz_g1, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + 2 * sz_g1, sz_s, cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, in_a, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, in_b, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
    }

    uint32_t grid = (uint32_t)((len + 127ULL) / 128ULL);
    g1_scale_pair_kernel<<<grid, 128, 0, st>>>(
        (const G1Affine*)ws.bases_a.ptr,
        (const G1Affine*)ws.bases_b.ptr,
        (const Fr*)ws.scalars.ptr,
        len, scalars_are_mont,
        (G1Affine*)ws.fold_left.ptr,
        (G1Affine*)ws.fold_right.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    if (2 * sz_g1 <= MAX_PINNED_STAGE && slot->stage_d2h.ensure(2 * sz_g1) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_d2h.ptr;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(p, ws.fold_left.ptr, sz_g1, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(p + sz_g1, ws.fold_right.ptr, sz_g1, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
        std::memcpy(out_a, p, sz_g1);
        std::memcpy(out_b, p + sz_g1, sz_g1);
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(out_a, ws.fold_left.ptr, sz_g1, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(out_b, ws.fold_right.ptr, sz_g1, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    }
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g2_scale(
    const Bn254G2Affine* in,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G2Affine* out)
{
    if (len == 0) return BN254_CUDA_OK;
    if (!in || !scalars || !out) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_g2 = (size_t)len * sizeof(G2Affine);
    size_t sz_s = (size_t)len * sizeof(Fr);
    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_g2));
    CHECK_CUDA_SLOT(slot, ws.scalars.ensure(sz_s));
    CHECK_CUDA_SLOT(slot, ws.g2_decomps.ensure((size_t)len * sizeof(G2Jsf4)));
    CHECK_CUDA_SLOT(slot, ws.g2_table_u4.ensure(24ULL * (size_t)len * sizeof(uint4)));
    CHECK_CUDA_SLOT(slot, ws.g2_inf_flags.ensure((size_t)len * sizeof(uint8_t)));
    CHECK_CUDA_SLOT(slot, ws.fold_out.ensure(sz_g2));

    if (sz_g2 + sz_s <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(sz_g2 + sz_s) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, in, sz_g2);
        std::memcpy(p + sz_g2, scalars, sz_s);
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_g2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, p + sz_g2, sz_s, cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, in, sz_g2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.scalars.ptr, scalars, sz_s, cudaMemcpyHostToDevice, st));
    }

    uint32_t grid = (uint32_t)((len + 127ULL) / 128ULL);
    g2_scale_prep_kernel<<<grid, 128, 0, st>>>(
        (const G2Affine*)ws.bases_a.ptr,
        (const Fr*)ws.scalars.ptr,
        len, scalars_are_mont,
        (G2Jsf4*)ws.g2_decomps.ptr,
        (uint4*)ws.g2_table_u4.ptr,
        (uint8_t*)ws.g2_inf_flags.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    g2_scale_eval_kernel<<<grid, 128, 0, st>>>(
        (const G2Affine*)ws.bases_a.ptr,
        (const G2Jsf4*)ws.g2_decomps.ptr,
        (const uint4*)ws.g2_table_u4.ptr,
        (const uint8_t*)ws.g2_inf_flags.ptr,
        len,
        (G2Affine*)ws.fold_out.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    if (sz_g2 <= MAX_PINNED_STAGE && slot->stage_d2h.ensure(sz_g2) == cudaSuccess) {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(slot->stage_d2h.ptr, ws.fold_out.ptr, sz_g2, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
        std::memcpy(out, slot->stage_d2h.ptr, sz_g2);
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(out, ws.fold_out.ptr, sz_g2, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    }
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g1_fold_batch(
    const Bn254G1Affine* const* lefts,
    const Bn254G1Affine* const* rights,
    uint32_t num_vecs,
    uint64_t len,
    const Bn254Fr* scalar,
    uint32_t scalar_is_mont,
    Bn254G1Affine* const* outs)
{
    if (num_vecs == 0 || len == 0) return BN254_CUDA_OK;
    if (!lefts || !rights || !scalar || !outs) return BN254_CUDA_ERR_NULL_PTR;
    for (uint32_t v = 0; v < num_vecs; v++) {
        if (!lefts[v] || !rights[v] || !outs[v]) return BN254_CUDA_ERR_NULL_PTR;
    }

    Fr canon = scalar_is_mont ? fr_from_mont(*scalar) : *scalar;
    G1Jsf jsf = g1_glv_jsf(canon);
    uint64_t total = (uint64_t)num_vecs * len;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_total = (size_t)total * sizeof(G1Affine);
    size_t sz_vec = (size_t)len * sizeof(G1Affine);
    CHECK_CUDA_SLOT(slot, ws.fold_left.ensure(sz_total));
    CHECK_CUDA_SLOT(slot, ws.fold_right.ensure(sz_total));
    CHECK_CUDA_SLOT(slot, ws.fold_out.ensure(sz_total));

    if (2 * sz_total <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_total) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        for (uint32_t v = 0; v < num_vecs; v++) {
            std::memcpy(p + (size_t)v * sz_vec, lefts[v], sz_vec);
            std::memcpy(p + sz_total + (size_t)v * sz_vec, rights[v], sz_vec);
        }
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.fold_left.ptr, p, sz_total, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.fold_right.ptr, p + sz_total, sz_total, cudaMemcpyHostToDevice, st));
    } else {
        for (uint32_t v = 0; v < num_vecs; v++) {
            CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(
                (G1Affine*)ws.fold_left.ptr + (uint64_t)v * len,
                lefts[v], sz_vec, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(
                (G1Affine*)ws.fold_right.ptr + (uint64_t)v * len,
                rights[v], sz_vec, cudaMemcpyHostToDevice, st));
        }
    }

    uint32_t grid = (uint32_t)((total + 127ULL) / 128ULL);
    g1_fold_batch_kernel<<<grid, 128, 0, st>>>(
        (const G1Affine*)ws.fold_left.ptr,
        (const G1Affine*)ws.fold_right.ptr,
        total, jsf,
        (G1Affine*)ws.fold_out.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    if (sz_total <= MAX_PINNED_STAGE && slot->stage_d2h.ensure(sz_total) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_d2h.ptr;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(p, ws.fold_out.ptr, sz_total, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
        for (uint32_t v = 0; v < num_vecs; v++) {
            std::memcpy(outs[v], p + (size_t)v * sz_vec, sz_vec);
        }
    } else {
        for (uint32_t v = 0; v < num_vecs; v++) {
            CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(
                outs[v], (const G1Affine*)ws.fold_out.ptr + (uint64_t)v * len,
                sz_vec, cudaMemcpyDeviceToHost, st));
        }
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    }
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_g2_fold_batch(
    const Bn254G2Affine* const* lefts,
    const Bn254G2Affine* const* rights,
    uint32_t num_vecs,
    uint64_t len,
    const Bn254Fr* scalar,
    uint32_t scalar_is_mont,
    Bn254G2Affine* const* outs)
{
    if (num_vecs == 0 || len == 0) return BN254_CUDA_OK;
    if (!lefts || !rights || !scalar || !outs) return BN254_CUDA_ERR_NULL_PTR;
    for (uint32_t v = 0; v < num_vecs; v++) {
        if (!lefts[v] || !rights[v] || !outs[v]) return BN254_CUDA_ERR_NULL_PTR;
    }

    Fr canon = scalar_is_mont ? fr_from_mont(*scalar) : *scalar;
    G2Jsf4 jsf = g2_glv_jsf4(canon);
    uint64_t total = (uint64_t)num_vecs * len;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_total = (size_t)total * sizeof(G2Affine);
    size_t sz_vec = (size_t)len * sizeof(G2Affine);
    CHECK_CUDA_SLOT(slot, ws.fold_left.ensure(sz_total));
    CHECK_CUDA_SLOT(slot, ws.fold_right.ensure(sz_total));
    CHECK_CUDA_SLOT(slot, ws.fold_out.ensure(sz_total));
    if (!jsf.is_one && jsf.max_bits > 0) {
        CHECK_CUDA_SLOT(slot, ws.g2_table_u4.ensure(24ULL * (size_t)total * sizeof(uint4)));
        CHECK_CUDA_SLOT(slot, ws.g2_inf_flags.ensure((size_t)total * sizeof(uint8_t)));
    }

    if (2 * sz_total <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(2 * sz_total) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        for (uint32_t v = 0; v < num_vecs; v++) {
            std::memcpy(p + (size_t)v * sz_vec, lefts[v], sz_vec);
            std::memcpy(p + sz_total + (size_t)v * sz_vec, rights[v], sz_vec);
        }
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.fold_left.ptr, p, sz_total, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.fold_right.ptr, p + sz_total, sz_total, cudaMemcpyHostToDevice, st));
    } else {
        for (uint32_t v = 0; v < num_vecs; v++) {
            CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(
                (G2Affine*)ws.fold_left.ptr + (uint64_t)v * len,
                lefts[v], sz_vec, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(
                (G2Affine*)ws.fold_right.ptr + (uint64_t)v * len,
                rights[v], sz_vec, cudaMemcpyHostToDevice, st));
        }
    }

    uint32_t grid = (uint32_t)((total + 127ULL) / 128ULL);
    if (!jsf.is_one && jsf.max_bits > 0) {
        g2_fold_prep_kernel<<<grid, 128, 0, st>>>(
            (const G2Affine*)ws.fold_right.ptr,
            total, jsf,
            (uint4*)ws.g2_table_u4.ptr,
            (uint8_t*)ws.g2_inf_flags.ptr);
        CHECK_CUDA_SLOT(slot, cudaGetLastError());
    }

    g2_fold_eval_kernel<<<grid, 128, 0, st>>>(
        (const G2Affine*)ws.fold_left.ptr,
        (const G2Affine*)ws.fold_right.ptr,
        (const uint4*)ws.g2_table_u4.ptr,
        (const uint8_t*)ws.g2_inf_flags.ptr,
        total, jsf,
        (G2Affine*)ws.fold_out.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    if (sz_total <= MAX_PINNED_STAGE && slot->stage_d2h.ensure(sz_total) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_d2h.ptr;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(p, ws.fold_out.ptr, sz_total, cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
        for (uint32_t v = 0; v < num_vecs; v++) {
            std::memcpy(outs[v], p + (size_t)v * sz_vec, sz_vec);
        }
    } else {
        for (uint32_t v = 0; v < num_vecs; v++) {
            CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(
                outs[v], (const G2Affine*)ws.fold_out.ptr + (uint64_t)v * len,
                sz_vec, cudaMemcpyDeviceToHost, st));
        }
        CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    }
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_miller_products(
    const Bn254G1Affine* const* g1_vecs,
    uint32_t num_g1_vecs,
    const Bn254G2Affine* const* g2_vecs,
    uint32_t num_g2_vecs,
    uint64_t len,
    const Bn254MillerProductDesc* products,
    uint32_t num_products,
    const Bn254MillerTermDesc* terms,
    uint32_t total_terms,
    Bn254Fp12* out_products)
{
    if (num_products == 0) return BN254_CUDA_OK;
    if (!out_products || !products) return BN254_CUDA_ERR_NULL_PTR;
    if (len == 0) {
        for (uint32_t i = 0; i < num_products; i++) out_products[i] = fp12_one();
        return BN254_CUDA_OK;
    }
    if (num_g2_vecs == 0) {
        for (uint32_t i = 0; i < num_products; i++) {
            if (products[i].term_count != 0) return BN254_CUDA_ERR_INVALID_ARG;
        }
        for (uint32_t i = 0; i < num_products; i++) out_products[i] = fp12_one();
        return BN254_CUDA_OK;
    }
    if (!g2_vecs) return BN254_CUDA_ERR_NULL_PTR;
    for (uint32_t j = 0; j < num_g2_vecs; j++) {
        if (!g2_vecs[j]) return BN254_CUDA_ERR_NULL_PTR;
    }
    if (num_g1_vecs > 0) {
        if (!g1_vecs) return BN254_CUDA_ERR_NULL_PTR;
        for (uint32_t u = 0; u < num_g1_vecs; u++) {
            if (!g1_vecs[u]) return BN254_CUDA_ERR_NULL_PTR;
        }
    }
    if (total_terms > 0 && !terms) return BN254_CUDA_ERR_NULL_PTR;
    uint64_t active_terms = 0;
    for (uint32_t p = 0; p < num_products; p++) {
        uint64_t end = (uint64_t)products[p].term_offset + (uint64_t)products[p].term_count;
        if (end > total_terms) return BN254_CUDA_ERR_INVALID_ARG;
        active_terms += products[p].term_count;
        for (uint32_t t = products[p].term_offset; t < end; t++) {
            if (terms[t].g1_idx >= num_g1_vecs || terms[t].g2_idx >= num_g2_vecs) {
                return BN254_CUDA_ERR_INVALID_ARG;
            }
        }
    }
    if (active_terms == 0) {
        for (uint32_t i = 0; i < num_products; i++) out_products[i] = fp12_one();
        return BN254_CUDA_OK;
    }

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    // Upload all G1 and G2 vectors to device workspace and delegate to unified device launcher.
    size_t sz_g1_all = (size_t)num_g1_vecs * (size_t)len * sizeof(G1Affine);
    size_t sz_g2_all = (size_t)num_g2_vecs * (size_t)len * sizeof(G2Affine);
    if (num_g1_vecs > 0) {
        CHECK_CUDA_SLOT(slot, ws.miller_g1.ensure(sz_g1_all));
    }
    CHECK_CUDA_SLOT(slot, ws.miller_g2.ensure(sz_g2_all));

    std::vector<const G1Affine*> dev_g1_ptrs(num_g1_vecs);
    std::vector<const G2Affine*> dev_g2_ptrs(num_g2_vecs);
    for (uint32_t u = 0; u < num_g1_vecs; u++) {
        G1Affine* dst = (G1Affine*)ws.miller_g1.ptr + (uint64_t)u * len;
        dev_g1_ptrs[u] = dst;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(dst, g1_vecs[u], (size_t)len * sizeof(G1Affine), cudaMemcpyHostToDevice, st));
    }
    for (uint32_t j = 0; j < num_g2_vecs; j++) {
        G2Affine* dst = (G2Affine*)ws.miller_g2.ptr + (uint64_t)j * len;
        dev_g2_ptrs[j] = dst;
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(dst, g2_vecs[j], (size_t)len * sizeof(G2Affine), cudaMemcpyHostToDevice, st));
    }

    int32_t rc = launch_miller_products_device(
        slot,
        dev_g1_ptrs.data(), num_g1_vecs,
        dev_g2_ptrs.data(), num_g2_vecs,
        len, products, num_products, terms, total_terms);
    if (rc != BN254_CUDA_OK) return rc;

    size_t sz_out = (size_t)num_products * sizeof(Fp12);
    CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(sz_out));
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(slot->stage_d2h.ptr, ws.miller_acc.ptr, sz_out, cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    std::memcpy(out_products, slot->stage_d2h.ptr, sz_out);
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_validate_groth16_proofs(
    const Bn254G1Affine* a,
    const Bn254G2Affine* b,
    const Bn254G1Affine* c,
    uint64_t len,
    uint64_t* first_bad_idx)
{
    if (!first_bad_idx) return BN254_CUDA_ERR_NULL_PTR;
    *first_bad_idx = len;
    if (len == 0) return BN254_CUDA_OK;
    if (!a || !b || !c) return BN254_CUDA_ERR_NULL_PTR;

    SlotLease lease = SlotLease::acquire();
    StreamSlot* slot = lease.slot;
    CHECK_CUDA_SLOT(slot, slot->ensure_stream());
    Bn254Workspace& ws = slot->ws;
    cudaStream_t st = slot->stream;

    size_t sz_g1 = (size_t)len * sizeof(G1Affine);
    size_t sz_g2 = (size_t)len * sizeof(G2Affine);
    CHECK_CUDA_SLOT(slot, ws.bases_a.ensure(sz_g1));
    CHECK_CUDA_SLOT(slot, ws.bases_b.ensure(sz_g2));
    CHECK_CUDA_SLOT(slot, ws.val_c.ensure(sz_g1));
    CHECK_CUDA_SLOT(slot, ws.val_first_bad.ensure(sizeof(unsigned long long)));

    unsigned long long init_val = (unsigned long long)len;
    size_t total_h2d = 2 * sz_g1 + sz_g2 + sizeof(unsigned long long);
    if (total_h2d <= MAX_PINNED_STAGE && slot->stage_h2d.ensure(total_h2d) == cudaSuccess) {
        uint8_t* p = (uint8_t*)slot->stage_h2d.ptr;
        std::memcpy(p, a, sz_g1);
        std::memcpy(p + sz_g1, b, sz_g2);
        std::memcpy(p + sz_g1 + sz_g2, c, sz_g1);
        std::memcpy(p + 2 * sz_g1 + sz_g2, &init_val, sizeof(unsigned long long));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, p, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, p + sz_g1, sz_g2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.val_c.ptr, p + sz_g1 + sz_g2, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.val_first_bad.ptr, p + 2 * sz_g1 + sz_g2, sizeof(unsigned long long), cudaMemcpyHostToDevice, st));
    } else {
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_a.ptr, a, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.bases_b.ptr, b, sz_g2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.val_c.ptr, c, sz_g1, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(ws.val_first_bad.ptr, &init_val, sizeof(unsigned long long), cudaMemcpyHostToDevice, st));
    }

    uint32_t grid = (uint32_t)((len + 127ULL) / 128ULL);
    validate_groth16_proofs_kernel<<<grid, 128, 0, st>>>(
        (const G1Affine*)ws.bases_a.ptr,
        (const G2Affine*)ws.bases_b.ptr,
        (const G1Affine*)ws.val_c.ptr,
        len,
        (unsigned long long*)ws.val_first_bad.ptr);
    CHECK_CUDA_SLOT(slot, cudaGetLastError());

    CHECK_CUDA_SLOT(slot, slot->stage_d2h.ensure(sizeof(unsigned long long)));
    CHECK_CUDA_SLOT(slot, cudaMemcpyAsync(slot->stage_d2h.ptr, ws.val_first_bad.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_SLOT(slot, cudaStreamSynchronize(st));
    unsigned long long result = init_val;
    std::memcpy(&result, slot->stage_d2h.ptr, sizeof(unsigned long long));
    *first_bad_idx = (uint64_t)result;
    return BN254_CUDA_OK;
}

// ============================================================================
// GPU-Resident GIPA Session C ABI
// ============================================================================

int32_t bn254_cuda_session_create(
    const Bn254G1Affine* a,
    const Bn254G2Affine* b,
    const Bn254G1Affine* c,
    const Bn254G2Affine* v1,
    const Bn254G2Affine* v2,
    const Bn254G1Affine* w1,
    const Bn254G1Affine* w2,
    uint64_t n,
    uint32_t validate_proofs,
    uint64_t* first_bad_idx,
    Bn254GipaSession** out_session)
{
    if (!out_session) return BN254_CUDA_ERR_NULL_PTR;
    *out_session = nullptr;
    if (first_bad_idx) *first_bad_idx = n;
    if (n < 2 || (n & (n - 1ULL)) != 0ULL) return BN254_CUDA_ERR_INVALID_ARG;
    if (!a || !b || !c || !v1 || !v2 || !w1 || !w2) return BN254_CUDA_ERR_NULL_PTR;

    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    StreamSlot* s1 = &g_slots[1];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());
    CHECK_CUDA_SLOT(s1, s1->ensure_stream());

    Bn254GipaSession* sess = nullptr;
    if (g_recycled_session != nullptr) {
        sess = g_recycled_session;
        g_recycled_session = nullptr;
    } else {
        sess = new Bn254GipaSession();
    }
    sess->n = n;
    sess->cur_len = n;
    uint64_t half = n / 2;

    size_t sz_g1_n = (size_t)n * sizeof(G1Affine);
    size_t sz_g2_n = (size_t)n * sizeof(G2Affine);
    size_t sz_g1_h = (size_t)half * sizeof(G1Affine);
    size_t sz_g2_h = (size_t)half * sizeof(G2Affine);

    auto cleanup_err = [&](cudaError_t err) -> int32_t {
        sess->release_all();
        delete sess;
        return map_cuda_err(err, s0);
    };

    cudaError_t err = cudaSuccess;
    if ((err = sess->a.ensure(sz_g1_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->a_alt.ensure(sz_g1_h)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->b.ensure(sz_g2_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->b_alt.ensure(sz_g2_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->c.ensure(sz_g1_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->c_alt.ensure(sz_g1_h)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->v1.ensure(sz_g2_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->v1_alt.ensure(sz_g2_h)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->v2.ensure(sz_g2_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->v2_alt.ensure(sz_g2_h)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->w1.ensure(sz_g1_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->w1_alt.ensure(sz_g1_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->w2.ensure(sz_g1_n)) != cudaSuccess) return cleanup_err(err);
    if ((err = sess->w2_alt.ensure(sz_g1_n)) != cudaSuccess) return cleanup_err(err);

    // Stream 0: upload proofs (a, b, c) and optionally validate in-place.
    size_t proofs_bytes = 2 * sz_g1_n + sz_g2_n + (validate_proofs ? sizeof(unsigned long long) : 0);
    unsigned long long init_bad = (unsigned long long)n;
    if (validate_proofs) {
        if ((err = s0->ws.val_first_bad.ensure(sizeof(unsigned long long))) != cudaSuccess) return cleanup_err(err);
    }
    if (proofs_bytes <= MAX_PINNED_STAGE && s0->stage_h2d.ensure(proofs_bytes) == cudaSuccess) {
        uint8_t* p = (uint8_t*)s0->stage_h2d.ptr;
        std::memcpy(p, a, sz_g1_n);
        std::memcpy(p + sz_g1_n, b, sz_g2_n);
        std::memcpy(p + sz_g1_n + sz_g2_n, c, sz_g1_n);
        if ((err = cudaMemcpyAsync(sess->a.ptr, p, sz_g1_n, cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->b.ptr, p + sz_g1_n, sz_g2_n, cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->c.ptr, p + sz_g1_n + sz_g2_n, sz_g1_n, cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        if (validate_proofs) {
            std::memcpy(p + 2 * sz_g1_n + sz_g2_n, &init_bad, sizeof(unsigned long long));
            if ((err = cudaMemcpyAsync(s0->ws.val_first_bad.ptr, p + 2 * sz_g1_n + sz_g2_n, sizeof(unsigned long long), cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        }
    } else {
        if ((err = cudaMemcpyAsync(sess->a.ptr, a, sz_g1_n, cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->b.ptr, b, sz_g2_n, cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->c.ptr, c, sz_g1_n, cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        if (validate_proofs) {
            if ((err = cudaMemcpyAsync(s0->ws.val_first_bad.ptr, &init_bad, sizeof(unsigned long long), cudaMemcpyHostToDevice, s0->stream)) != cudaSuccess) return cleanup_err(err);
        }
    }
    if (validate_proofs) {
        uint32_t grid = (uint32_t)((n + 127ULL) / 128ULL);
        validate_groth16_proofs_kernel<<<grid, 128, 0, s0->stream>>>(
            (const G1Affine*)sess->a.ptr,
            (const G2Affine*)sess->b.ptr,
            (const G1Affine*)sess->c.ptr,
            n,
            (unsigned long long*)s0->ws.val_first_bad.ptr);
        if ((err = cudaGetLastError()) != cudaSuccess) return cleanup_err(err);
        if ((err = s0->stage_d2h.ensure(sizeof(unsigned long long))) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(s0->stage_d2h.ptr, s0->ws.val_first_bad.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost, s0->stream)) != cudaSuccess) return cleanup_err(err);
    }

    // Stream 1: concurrently populate SRS (v1, v2, w1, w2) from device cache (D2D) or H2D.
    bool srs_hit = false;
    G2Affine sv1[8], sv2[8];
    G1Affine sw1[8], sw2[8];
    if (n >= SRS_CACHE_MIN_LEN) {
        fill_sample8(v1, n, sv1);
        fill_sample8(v2, n, sv2);
        fill_sample8(w1, n, sw1);
        fill_sample8(w2, n, sw2);
        srs_hit = g_gipa_srs_cache.valid && g_gipa_srs_cache.n == n &&
                  g_gipa_srs_cache.ptrs[0] == v1 && g_gipa_srs_cache.ptrs[1] == v2 &&
                  g_gipa_srs_cache.ptrs[2] == w1 && g_gipa_srs_cache.ptrs[3] == w2 &&
                  eq_sample8(g_gipa_srs_cache.s_v1, sv1) && eq_sample8(g_gipa_srs_cache.s_v2, sv2) &&
                  eq_sample8(g_gipa_srs_cache.s_w1, sw1) && eq_sample8(g_gipa_srs_cache.s_w2, sw2);
    }
    if (srs_hit) {
        if ((err = cudaMemcpyAsync(sess->v1.ptr, g_gipa_srs_cache.v1.ptr, sz_g2_n, cudaMemcpyDeviceToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->v2.ptr, g_gipa_srs_cache.v2.ptr, sz_g2_n, cudaMemcpyDeviceToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->w1.ptr, g_gipa_srs_cache.w1.ptr, sz_g1_n, cudaMemcpyDeviceToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
        if ((err = cudaMemcpyAsync(sess->w2.ptr, g_gipa_srs_cache.w2.ptr, sz_g1_n, cudaMemcpyDeviceToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
    } else {
        size_t srs_bytes = 2 * sz_g2_n + 2 * sz_g1_n;
        if (srs_bytes <= MAX_PINNED_STAGE && s1->stage_h2d.ensure(srs_bytes) == cudaSuccess) {
            uint8_t* p = (uint8_t*)s1->stage_h2d.ptr;
            size_t o = 0;
            std::memcpy(p + o, v1, sz_g2_n);
            if ((err = cudaMemcpyAsync(sess->v1.ptr, p + o, sz_g2_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
            o += sz_g2_n;
            std::memcpy(p + o, v2, sz_g2_n);
            if ((err = cudaMemcpyAsync(sess->v2.ptr, p + o, sz_g2_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
            o += sz_g2_n;
            std::memcpy(p + o, w1, sz_g1_n);
            if ((err = cudaMemcpyAsync(sess->w1.ptr, p + o, sz_g1_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
            o += sz_g1_n;
            std::memcpy(p + o, w2, sz_g1_n);
            if ((err = cudaMemcpyAsync(sess->w2.ptr, p + o, sz_g1_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
        } else {
            if ((err = cudaMemcpyAsync(sess->v1.ptr, v1, sz_g2_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
            if ((err = cudaMemcpyAsync(sess->v2.ptr, v2, sz_g2_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
            if ((err = cudaMemcpyAsync(sess->w1.ptr, w1, sz_g1_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
            if ((err = cudaMemcpyAsync(sess->w2.ptr, w2, sz_g1_n, cudaMemcpyHostToDevice, s1->stream)) != cudaSuccess) return cleanup_err(err);
        }
        if (n >= SRS_CACHE_MIN_LEN &&
            g_gipa_srs_cache.v1.ensure(sz_g2_n) == cudaSuccess &&
            g_gipa_srs_cache.v2.ensure(sz_g2_n) == cudaSuccess &&
            g_gipa_srs_cache.w1.ensure(sz_g1_n) == cudaSuccess &&
            g_gipa_srs_cache.w2.ensure(sz_g1_n) == cudaSuccess) {
            cudaMemcpyAsync(g_gipa_srs_cache.v1.ptr, sess->v1.ptr, sz_g2_n, cudaMemcpyDeviceToDevice, s1->stream);
            cudaMemcpyAsync(g_gipa_srs_cache.v2.ptr, sess->v2.ptr, sz_g2_n, cudaMemcpyDeviceToDevice, s1->stream);
            cudaMemcpyAsync(g_gipa_srs_cache.w1.ptr, sess->w1.ptr, sz_g1_n, cudaMemcpyDeviceToDevice, s1->stream);
            cudaMemcpyAsync(g_gipa_srs_cache.w2.ptr, sess->w2.ptr, sz_g1_n, cudaMemcpyDeviceToDevice, s1->stream);
            g_gipa_srs_cache.n = n;
            g_gipa_srs_cache.ptrs[0] = v1; g_gipa_srs_cache.ptrs[1] = v2;
            g_gipa_srs_cache.ptrs[2] = w1; g_gipa_srs_cache.ptrs[3] = w2;
            std::memcpy(g_gipa_srs_cache.s_v1, sv1, sizeof(sv1));
            std::memcpy(g_gipa_srs_cache.s_v2, sv2, sizeof(sv2));
            std::memcpy(g_gipa_srs_cache.s_w1, sw1, sizeof(sw1));
            std::memcpy(g_gipa_srs_cache.s_w2, sw2, sizeof(sw2));
            g_gipa_srs_cache.valid = true;
        }
    }

    if ((err = cudaStreamSynchronize(s0->stream)) != cudaSuccess) return cleanup_err(err);
    if ((err = cudaStreamSynchronize(s1->stream)) != cudaSuccess) return cleanup_err(err);

    if (validate_proofs) {
        unsigned long long bad_idx = init_bad;
        std::memcpy(&bad_idx, s0->stage_d2h.ptr, sizeof(unsigned long long));
        if (first_bad_idx) *first_bad_idx = (uint64_t)bad_idx;
        if ((uint64_t)bad_idx < n) {
            sess->release_all();
            delete sess;
            *out_session = nullptr;
            return BN254_CUDA_OK;
        }
    }

    *out_session = sess;
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_session_pass1(
    Bn254GipaSession* session,
    Bn254Fp12 out_pass1[12])
{
    if (!session || !out_pass1) return BN254_CUDA_ERR_NULL_PTR;
    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());

    uint64_t half = session->cur_len / 2;
    const G1Affine* a_ptr = (const G1Affine*)session->a.ptr;
    const G2Affine* b_ptr = (const G2Affine*)session->b.ptr;
    const G1Affine* c_ptr = (const G1Affine*)session->c.ptr;
    const G2Affine* v1_ptr = (const G2Affine*)session->v1.ptr;
    const G2Affine* v2_ptr = (const G2Affine*)session->v2.ptr;
    const G1Affine* w1_ptr = (const G1Affine*)session->w1.ptr;
    const G1Affine* w2_ptr = (const G1Affine*)session->w2.ptr;

    const G1Affine* g1_ptrs[8] = {
        a_ptr, a_ptr + half,
        c_ptr, c_ptr + half,
        w1_ptr, w1_ptr + half,
        w2_ptr, w2_ptr + half,
    };
    const G2Affine* g2_ptrs[6] = {
        v1_ptr, v2_ptr,
        v1_ptr + half, v2_ptr + half,
        b_ptr, b_ptr + half,
    };
    static const Bn254MillerTermDesc terms[20] = {
        {0, 0}, {1, 2}, {4, 4}, {5, 5}, // 0: com_ab.0
        {0, 1}, {1, 3}, {6, 4}, {7, 5}, // 1: com_ab.1
        {2, 0}, {3, 2},                 // 2: com_c.0
        {2, 1}, {3, 3},                 // 3: com_c.1
        {3, 0},                         // 4: r0_tuc_l.0
        {3, 1},                         // 5: r0_tuc_l.1
        {2, 2},                         // 6: r0_tuc_r.0
        {2, 3},                         // 7: r0_tuc_r.1
        {1, 0},                         // 8: r0_tab_l.0 v-side
        {1, 1},                         // 9: r0_tab_l.1 v-side
        {0, 2},                         // 10: r0_tab_r.0 v-side
        {0, 3},                         // 11: r0_tab_r.1 v-side
    };
    static const Bn254MillerProductDesc prods[12] = {
        {0, 4}, {4, 4}, {8, 2}, {10, 2},
        {12, 1}, {13, 1}, {14, 1}, {15, 1},
        {16, 1}, {17, 1}, {18, 1}, {19, 1},
    };

    int32_t rc = launch_miller_products_device(
        s0, g1_ptrs, 8, g2_ptrs, 6, half, prods, 12, terms, 20);
    if (rc != BN254_CUDA_OK) return rc;

    size_t sz_out = 12 * sizeof(Fp12);
    CHECK_CUDA_SLOT(s0, s0->stage_d2h.ensure(sz_out));
    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(s0->stage_d2h.ptr, s0->ws.miller_acc.ptr, sz_out, cudaMemcpyDeviceToHost, s0->stream));
    CHECK_CUDA_SLOT(s0, cudaStreamSynchronize(s0->stream));
    std::memcpy(out_pass1, s0->stage_d2h.ptr, sz_out);
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_session_scale(
    Bn254GipaSession* session,
    const Bn254Fr* r_vec,
    const Bn254Fr* r_inv,
    uint32_t scalars_are_mont)
{
    if (!session || !r_vec || !r_inv) return BN254_CUDA_ERR_NULL_PTR;
    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    StreamSlot* s1 = &g_slots[1];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());
    CHECK_CUDA_SLOT(s1, s1->ensure_stream());

    uint64_t n = session->cur_len;
    size_t sz_s = (size_t)n * sizeof(Fr);
    CHECK_CUDA_SLOT(s0, session->r_vec.ensure(sz_s));
    CHECK_CUDA_SLOT(s1, session->r_inv.ensure(sz_s));
    session->r_scalars_are_mont = scalars_are_mont;

    // Stream 0: upload r_vec + scale B -> B_alt.
    CHECK_CUDA_SLOT(s0, copy_h2d_staged(session->r_vec.ptr, r_vec, sz_s, s0->stage_h2d, s0->stream));
    CHECK_CUDA_SLOT(s0, s0->ws.g2_decomps.ensure((size_t)n * sizeof(G2Jsf4)));
    CHECK_CUDA_SLOT(s0, s0->ws.g2_table_u4.ensure(24ULL * (size_t)n * sizeof(uint4)));
    CHECK_CUDA_SLOT(s0, s0->ws.g2_inf_flags.ensure((size_t)n * sizeof(uint8_t)));

    uint32_t grid = (uint32_t)((n + 127ULL) / 128ULL);
    g2_scale_prep_kernel<<<grid, 128, 0, s0->stream>>>(
        (const G2Affine*)session->b.ptr,
        (const Fr*)session->r_vec.ptr,
        n, scalars_are_mont,
        (G2Jsf4*)s0->ws.g2_decomps.ptr,
        (uint4*)s0->ws.g2_table_u4.ptr,
        (uint8_t*)s0->ws.g2_inf_flags.ptr);
    CHECK_CUDA_SLOT(s0, cudaGetLastError());

    g2_scale_eval_kernel<<<grid, 128, 0, s0->stream>>>(
        (const G2Affine*)session->b.ptr,
        (const G2Jsf4*)s0->ws.g2_decomps.ptr,
        (const uint4*)s0->ws.g2_table_u4.ptr,
        (const uint8_t*)s0->ws.g2_inf_flags.ptr,
        n,
        (G2Affine*)session->b_alt.ptr);
    CHECK_CUDA_SLOT(s0, cudaGetLastError());

    // Stream 1: concurrently upload r_inv + scale (w1, w2) -> (w1_alt, w2_alt).
    CHECK_CUDA_SLOT(s1, copy_h2d_staged(session->r_inv.ptr, r_inv, sz_s, s1->stage_h2d, s1->stream));
    g1_scale_pair_kernel<<<grid, 128, 0, s1->stream>>>(
        (const G1Affine*)session->w1.ptr,
        (const G1Affine*)session->w2.ptr,
        (const Fr*)session->r_inv.ptr,
        n, scalars_are_mont,
        (G1Affine*)session->w1_alt.ptr,
        (G1Affine*)session->w2_alt.ptr);
    CHECK_CUDA_SLOT(s1, cudaGetLastError());

    CHECK_CUDA_SLOT(s0, cudaStreamSynchronize(s0->stream));
    CHECK_CUDA_SLOT(s1, cudaStreamSynchronize(s1->stream));

    std::swap(session->b, session->b_alt);
    std::swap(session->w1, session->w1_alt);
    std::swap(session->w2, session->w2_alt);
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_session_pass2(
    Bn254GipaSession* session,
    Bn254Fp12 out_miller[7],
    Bn254G1Projective* out_s_l,
    Bn254G1Projective* out_s_r)
{
    if (!session || !out_miller || !out_s_l || !out_s_r) return BN254_CUDA_ERR_NULL_PTR;
    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    StreamSlot* s1 = &g_slots[1];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());
    CHECK_CUDA_SLOT(s1, s1->ensure_stream());

    uint64_t half = session->cur_len / 2;
    const G1Affine* a_ptr = (const G1Affine*)session->a.ptr;
    const G2Affine* b_ptr = (const G2Affine*)session->b.ptr;
    const G1Affine* c_ptr = (const G1Affine*)session->c.ptr;
    const G1Affine* w1_ptr = (const G1Affine*)session->w1.ptr;
    const G1Affine* w2_ptr = (const G1Affine*)session->w2.ptr;

    const G1Affine* g1_ptrs[6] = {
        a_ptr, a_ptr + half,
        w1_ptr, w1_ptr + half,
        w2_ptr, w2_ptr + half,
    };
    const G2Affine* g2_ptrs[2] = {
        b_ptr, b_ptr + half,
    };
    static const Bn254MillerTermDesc terms[8] = {
        {0, 0}, {1, 1}, // 0: ip_ab
        {3, 0},         // 1: tab_l.0 w-side (w1_r, br_l)
        {5, 0},         // 2: tab_l.1 w-side (w2_r, br_l)
        {2, 1},         // 3: tab_r.0 w-side (w1_l, br_r)
        {4, 1},         // 4: tab_r.1 w-side (w2_l, br_r)
        {1, 0},         // 5: zab_l (a_r, br_l)
        {0, 1},         // 6: zab_r (a_l, br_r)
    };
    static const Bn254MillerProductDesc prods[7] = {
        {0, 2}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {6, 1}, {7, 1},
    };

    // Stream 0: 7 Miller products on (br_l, br_r).
    int32_t rc = launch_miller_products_device(
        s0, g1_ptrs, 6, g2_ptrs, 2, half, prods, 7, terms, 8);
    if (rc != BN254_CUDA_OK) return rc;
    size_t sz_out_m = 7 * sizeof(Fp12);
    CHECK_CUDA_SLOT(s0, s0->stage_d2h.ensure(sz_out_m));
    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(s0->stage_d2h.ptr, s0->ws.miller_acc.ptr, sz_out_m, cudaMemcpyDeviceToHost, s0->stream));

    // Stream 1: concurrently run paired G1 MSM (<c_l, r_l>, <c_r, r_l>).
    CHECK_CUDA_SLOT(s1, s1->ws.out_pt.ensure(sizeof(G1Jac)));
    CHECK_CUDA_SLOT(s1, s1->ws.out_pt_b.ensure(sizeof(G1Jac)));
    rc = launch_g1_msm_pair_dev(
        s1, c_ptr, c_ptr + half,
        (const Fr*)session->r_vec.ptr,
        half, session->r_scalars_are_mont,
        (G1Jac*)s1->ws.out_pt.ptr,
        (G1Jac*)s1->ws.out_pt_b.ptr);
    if (rc != BN254_CUDA_OK) return rc;
    CHECK_CUDA_SLOT(s1, s1->stage_d2h.ensure(2 * sizeof(G1Jac)));
    uint8_t* d2h1 = (uint8_t*)s1->stage_d2h.ptr;
    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(d2h1, s1->ws.out_pt.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, s1->stream));
    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(d2h1 + sizeof(G1Jac), s1->ws.out_pt_b.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, s1->stream));

    CHECK_CUDA_SLOT(s0, cudaStreamSynchronize(s0->stream));
    CHECK_CUDA_SLOT(s1, cudaStreamSynchronize(s1->stream));

    std::memcpy(out_miller, s0->stage_d2h.ptr, sz_out_m);
    std::memcpy(out_s_l, d2h1, sizeof(G1Jac));
    std::memcpy(out_s_r, d2h1 + sizeof(G1Jac), sizeof(G1Jac));
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_session_fold(
    Bn254GipaSession* session,
    const Bn254Fr* c_scalar,
    const Bn254Fr* c_inv_scalar,
    uint32_t scalars_are_mont)
{
    if (!session || !c_scalar || !c_inv_scalar) return BN254_CUDA_ERR_NULL_PTR;
    if (session->cur_len < 2) return BN254_CUDA_ERR_INVALID_ARG;

    Fr c_canon = scalars_are_mont ? fr_from_mont(*c_scalar) : *c_scalar;
    Fr c_inv_canon = scalars_are_mont ? fr_from_mont(*c_inv_scalar) : *c_inv_scalar;
    G1Jsf jsf1 = g1_glv_jsf(c_canon);
    G2Jsf4 jsf2 = g2_glv_jsf4(c_inv_canon);

    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    StreamSlot* s1 = &g_slots[1];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());
    CHECK_CUDA_SLOT(s1, s1->ensure_stream());

    uint64_t split = session->cur_len / 2;
    uint32_t grid_x = (uint32_t)((split + 127ULL) / 128ULL);

    // Stream 0: fold 4 G1 vectors (a, c, w1, w2) with `c`.
    G1Fold4Ptrs g1_ptrs{};
    g1_ptrs.left[0]  = (const G1Affine*)session->a.ptr;
    g1_ptrs.right[0] = g1_ptrs.left[0] + split;
    g1_ptrs.out[0]   = (G1Affine*)session->a_alt.ptr;
    g1_ptrs.left[1]  = (const G1Affine*)session->c.ptr;
    g1_ptrs.right[1] = g1_ptrs.left[1] + split;
    g1_ptrs.out[1]   = (G1Affine*)session->c_alt.ptr;
    g1_ptrs.left[2]  = (const G1Affine*)session->w1.ptr;
    g1_ptrs.right[2] = g1_ptrs.left[2] + split;
    g1_ptrs.out[2]   = (G1Affine*)session->w1_alt.ptr;
    g1_ptrs.left[3]  = (const G1Affine*)session->w2.ptr;
    g1_ptrs.right[3] = g1_ptrs.left[3] + split;
    g1_ptrs.out[3]   = (G1Affine*)session->w2_alt.ptr;

    g1_fold_session_kernel<<<dim3(grid_x, 4U), 128, 0, s0->stream>>>(g1_ptrs, split, jsf1);
    CHECK_CUDA_SLOT(s0, cudaGetLastError());

    // Stream 1: concurrently fold 3 G2 vectors (b, v1, v2) with `c_inv`.
    G2Fold3Ptrs g2_ptrs{};
    g2_ptrs.left[0]  = (const G2Affine*)session->b.ptr;
    g2_ptrs.right[0] = g2_ptrs.left[0] + split;
    g2_ptrs.out[0]   = (G2Affine*)session->b_alt.ptr;
    g2_ptrs.left[1]  = (const G2Affine*)session->v1.ptr;
    g2_ptrs.right[1] = g2_ptrs.left[1] + split;
    g2_ptrs.out[1]   = (G2Affine*)session->v1_alt.ptr;
    g2_ptrs.left[2]  = (const G2Affine*)session->v2.ptr;
    g2_ptrs.right[2] = g2_ptrs.left[2] + split;
    g2_ptrs.out[2]   = (G2Affine*)session->v2_alt.ptr;

    uint64_t total_g2 = 3ULL * split;
    if (!jsf2.is_one && jsf2.max_bits > 0) {
        CHECK_CUDA_SLOT(s1, s1->ws.g2_table_u4.ensure(24ULL * (size_t)total_g2 * sizeof(uint4)));
        CHECK_CUDA_SLOT(s1, s1->ws.g2_inf_flags.ensure((size_t)total_g2 * sizeof(uint8_t)));
        g2_fold_session_prep_kernel<<<dim3(grid_x, 3U), 128, 0, s1->stream>>>(
            g2_ptrs, split, jsf2,
            (uint4*)s1->ws.g2_table_u4.ptr,
            (uint8_t*)s1->ws.g2_inf_flags.ptr);
        CHECK_CUDA_SLOT(s1, cudaGetLastError());
    }
    g2_fold_session_eval_kernel<<<dim3(grid_x, 3U), 128, 0, s1->stream>>>(
        g2_ptrs,
        (const uint4*)s1->ws.g2_table_u4.ptr,
        (const uint8_t*)s1->ws.g2_inf_flags.ptr,
        split, jsf2);
    CHECK_CUDA_SLOT(s1, cudaGetLastError());

    CHECK_CUDA_SLOT(s0, cudaStreamSynchronize(s0->stream));
    CHECK_CUDA_SLOT(s1, cudaStreamSynchronize(s1->stream));

    std::swap(session->a, session->a_alt);
    std::swap(session->b, session->b_alt);
    std::swap(session->c, session->c_alt);
    std::swap(session->v1, session->v1_alt);
    std::swap(session->v2, session->v2_alt);
    std::swap(session->w1, session->w1_alt);
    std::swap(session->w2, session->w2_alt);
    session->cur_len = split;
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_session_gipa_round(
    Bn254GipaSession* session,
    Bn254Fp12 out_miller[10],
    Bn254G1Projective* out_raw_l,
    Bn254G1Projective* out_raw_r)
{
    if (!session || !out_miller || !out_raw_l || !out_raw_r) return BN254_CUDA_ERR_NULL_PTR;
    if (session->cur_len < 2) return BN254_CUDA_ERR_INVALID_ARG;

    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    StreamSlot* s1 = &g_slots[1];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());
    CHECK_CUDA_SLOT(s1, s1->ensure_stream());

    uint64_t split = session->cur_len / 2;
    const G1Affine* a_ptr = (const G1Affine*)session->a.ptr;
    const G2Affine* b_ptr = (const G2Affine*)session->b.ptr;
    const G1Affine* c_ptr = (const G1Affine*)session->c.ptr;
    const G2Affine* v1_ptr = (const G2Affine*)session->v1.ptr;
    const G2Affine* v2_ptr = (const G2Affine*)session->v2.ptr;
    const G1Affine* w1_ptr = (const G1Affine*)session->w1.ptr;
    const G1Affine* w2_ptr = (const G1Affine*)session->w2.ptr;

    const G1Affine* g1_ptrs[8] = {
        a_ptr, a_ptr + split,
        c_ptr, c_ptr + split,
        w1_ptr, w1_ptr + split,
        w2_ptr, w2_ptr + split,
    };
    const G2Affine* g2_ptrs[6] = {
        v1_ptr, v2_ptr,
        v1_ptr + split, v2_ptr + split,
        b_ptr, b_ptr + split,
    };
    static const Bn254MillerTermDesc terms[14] = {
        {1, 0}, {5, 4}, // 0: tab_l.0
        {1, 1}, {7, 4}, // 1: tab_l.1
        {0, 2}, {4, 5}, // 2: tab_r.0
        {0, 3}, {6, 5}, // 3: tab_r.1
        {1, 4},         // 4: zab_l
        {0, 5},         // 5: zab_r
        {3, 0},         // 6: tuc_l.0
        {3, 1},         // 7: tuc_l.1
        {2, 2},         // 8: tuc_r.0
        {2, 3},         // 9: tuc_r.1
    };
    static const Bn254MillerProductDesc prods[10] = {
        {0, 2}, {2, 2}, {4, 2}, {6, 2},
        {8, 1}, {9, 1}, {10, 1}, {11, 1}, {12, 1}, {13, 1},
    };

    // Stream 0: 10 Miller products.
    int32_t rc = launch_miller_products_device(
        s0, g1_ptrs, 8, g2_ptrs, 6, split, prods, 10, terms, 14);
    if (rc != BN254_CUDA_OK) return rc;
    size_t sz_out_m = 10 * sizeof(Fp12);
    CHECK_CUDA_SLOT(s0, s0->stage_d2h.ensure(sz_out_m));
    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(s0->stage_d2h.ptr, s0->ws.miller_acc.ptr, sz_out_m, cudaMemcpyDeviceToHost, s0->stream));

    // Stream 1: concurrently run paired G1 MSM (<c_l, r_orig[..split]>, <c_r, r_orig[..split]>).
    CHECK_CUDA_SLOT(s1, s1->ws.out_pt.ensure(sizeof(G1Jac)));
    CHECK_CUDA_SLOT(s1, s1->ws.out_pt_b.ensure(sizeof(G1Jac)));
    rc = launch_g1_msm_pair_dev(
        s1, c_ptr, c_ptr + split,
        (const Fr*)session->r_vec.ptr,
        split, session->r_scalars_are_mont,
        (G1Jac*)s1->ws.out_pt.ptr,
        (G1Jac*)s1->ws.out_pt_b.ptr);
    if (rc != BN254_CUDA_OK) return rc;
    CHECK_CUDA_SLOT(s1, s1->stage_d2h.ensure(2 * sizeof(G1Jac)));
    uint8_t* d2h1 = (uint8_t*)s1->stage_d2h.ptr;
    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(d2h1, s1->ws.out_pt.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, s1->stream));
    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(d2h1 + sizeof(G1Jac), s1->ws.out_pt_b.ptr, sizeof(G1Jac), cudaMemcpyDeviceToHost, s1->stream));

    CHECK_CUDA_SLOT(s0, cudaStreamSynchronize(s0->stream));
    CHECK_CUDA_SLOT(s1, cudaStreamSynchronize(s1->stream));

    std::memcpy(out_miller, s0->stage_d2h.ptr, sz_out_m);
    std::memcpy(out_raw_l, d2h1, sizeof(G1Jac));
    std::memcpy(out_raw_r, d2h1 + sizeof(G1Jac), sizeof(G1Jac));
    return BN254_CUDA_OK;
}

int32_t bn254_cuda_session_download(
    Bn254GipaSession* session,
    Bn254G1Affine* out_a,
    Bn254G2Affine* out_b,
    Bn254G1Affine* out_c,
    Bn254G2Affine* out_v1,
    Bn254G2Affine* out_v2,
    Bn254G1Affine* out_w1,
    Bn254G1Affine* out_w2)
{
    if (!session || !out_a || !out_b || !out_c || !out_v1 || !out_v2 || !out_w1 || !out_w2) {
        return BN254_CUDA_ERR_NULL_PTR;
    }
    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    StreamSlot* s0 = &g_slots[0];
    StreamSlot* s1 = &g_slots[1];
    CHECK_CUDA_SLOT(s0, s0->ensure_stream());
    CHECK_CUDA_SLOT(s1, s1->ensure_stream());

    uint64_t len = session->cur_len;
    size_t sz_g1 = (size_t)len * sizeof(G1Affine);
    size_t sz_g2 = (size_t)len * sizeof(G2Affine);

    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(out_a, session->a.ptr, sz_g1, cudaMemcpyDeviceToHost, s0->stream));
    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(out_c, session->c.ptr, sz_g1, cudaMemcpyDeviceToHost, s0->stream));
    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(out_w1, session->w1.ptr, sz_g1, cudaMemcpyDeviceToHost, s0->stream));
    CHECK_CUDA_SLOT(s0, cudaMemcpyAsync(out_w2, session->w2.ptr, sz_g1, cudaMemcpyDeviceToHost, s0->stream));

    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(out_b, session->b.ptr, sz_g2, cudaMemcpyDeviceToHost, s1->stream));
    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(out_v1, session->v1.ptr, sz_g2, cudaMemcpyDeviceToHost, s1->stream));
    CHECK_CUDA_SLOT(s1, cudaMemcpyAsync(out_v2, session->v2.ptr, sz_g2, cudaMemcpyDeviceToHost, s1->stream));

    CHECK_CUDA_SLOT(s0, cudaStreamSynchronize(s0->stream));
    CHECK_CUDA_SLOT(s1, cudaStreamSynchronize(s1->stream));
    return BN254_CUDA_OK;
}

void bn254_cuda_session_destroy(Bn254GipaSession* session) {
    if (!session) return;
    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    if (g_slots[0].stream) cudaStreamSynchronize(g_slots[0].stream);
    if (g_slots[1].stream) cudaStreamSynchronize(g_slots[1].stream);
    if (g_recycled_session == nullptr) {
        g_recycled_session = session;
    } else {
        session->release_all();
        delete session;
    }
}

void bn254_cuda_release_workspace(void) {
    std::scoped_lock<std::mutex, std::mutex> lock(g_slots[0].mu, g_slots[1].mu);
    cudaDeviceSynchronize();
    if (get_device_caps().vram_total >= (48ULL << 30)) {
        return;
    }
    if (g_recycled_session != nullptr) {
        g_recycled_session->release_all();
        delete g_recycled_session;
        g_recycled_session = nullptr;
    }
    g_slots[0].release_all();
    g_slots[1].release_all();
}

} // extern "C"
