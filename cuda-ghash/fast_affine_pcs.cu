// FastAffine PCS CUDA implementation for Blackwell (sm_120).
//
// Compiled into libflock_cuda_prover.a via crates/flock-cuda-ffi/build.rs
// (-rdc=true). Owns all FastAffine device kernels and delegates BLAKE3
// Merkle / PoW calls to M1's blake3_merkle.cuh & blake3_pow.cuh cleanly
// inside this single translation unit.
#include "fast_affine_pcs.cuh"
#include "fast_affine_ntt.cuh"
#include "blake3_merkle.cuh"
#include "blake3_pow.cuh"
#include "merkle_open.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

namespace fast_affine {

// ---- Helpers ---------------------------------------------------------------

#define FA_CK(expr)                                                            \
    do {                                                                       \
        cudaError_t fa_e_ = (expr);                                            \
        if (fa_e_ != cudaSuccess) {                                            \
            fprintf(stderr, "fast_affine CUDA error %s at %s:%d\n",            \
                    cudaGetErrorString(fa_e_), __FILE__, __LINE__);            \
            return (int)FLOCK_CUDA_ERR_CUDA;                                   \
        }                                                                      \
    } while (0)

#define FA_ALLOC(alloc_ref, ptr_addr, bytes)                                   \
    do {                                                                       \
        cudaError_t fa_e_ = (alloc_ref).allocate((void**)(ptr_addr), (bytes)); \
        if (fa_e_ != cudaSuccess) {                                            \
            fprintf(stderr, "fast_affine alloc(%zu B) failed: %s at %s:%d\n",  \
                    (size_t)(bytes), cudaGetErrorString(fa_e_),                \
                    __FILE__, __LINE__);                                       \
            return (fa_e_ == cudaErrorMemoryAllocation)                        \
                       ? (int)FLOCK_CUDA_ERR_OOM                               \
                       : (int)FLOCK_CUDA_ERR_CUDA;                             \
        }                                                                      \
    } while (0)

static TwiddleTable build_twiddle_table_fast(int L) {
    TwiddleTable tt;
    tt.L = L;
    if (L <= 0) return tt;
    std::vector<std::vector<F128>> evals;
    evals.reserve(L);
    {
        std::vector<F128> basis(L);
        for (int i = 0; i < L; i++) {
            basis[i] = (i < 64) ? F128{1ull << i, 0ull} : F128{0ull, 1ull << (i - 64)};
        }
        evals.push_back(std::move(basis));
    }
    for (int i = 1; i < L; i++) {
        const std::vector<F128>& prev = evals[i - 1];
        std::vector<F128> row;
        row.reserve(prev.size() - 1);
        for (size_t k = 1; k < prev.size(); k++) {
            row.push_back(fa_mul_host(prev[k], f128_add_hd(prev[k], prev[0])));
        }
        evals.push_back(std::move(row));
    }
    for (auto& row : evals) {
        F128 inv = fa_inv_host(row[0]);
        for (auto& v : row) v = fa_mul_host(v, inv);
    }
    tt.off.resize(L);
    int total = 0;
    for (int l = 0; l < L; l++) { tt.off[l] = total; total += l; }
    tt.data.resize(total);
    for (int l = 0; l < L; l++) {
        const std::vector<F128>& row = evals[L - l - 1];
        for (int j = 0; j < l; j++) tt.data[tt.off[l] + j] = row[1 + j];
    }
    return tt;
}

static const TwiddleTable& cached_twiddle_table(int k_code) {
    static std::mutex mu;
    static std::array<std::unique_ptr<TwiddleTable>, 49> cache;
    std::lock_guard<std::mutex> lk(mu);
    if (k_code < 0) k_code = 0;
    if (!cache[(size_t)k_code]) {
        cache[(size_t)k_code] = std::make_unique<TwiddleTable>(build_twiddle_table_fast(k_code));
    }
    return *cache[(size_t)k_code];
}

// Cached host TwiddleTable + per-call device buffer pair.
struct DevTwiddles {
    const TwiddleTable* host = nullptr;
    TwiddleTable owned_fallback;
    F128* d_tw = nullptr;

    int init(int k_code, const FastAffineAlloc& alloc, cudaStream_t stream) {
        host = (k_code <= 48) ? &cached_twiddle_table(k_code)
                              : &(owned_fallback = build_twiddle_table_fast(k_code));
        if (host->data.empty()) {
            d_tw = nullptr;
            return 0;
        }
        FA_ALLOC(alloc, &d_tw, host->data.size() * sizeof(F128));
        FA_CK(cudaMemcpyAsync(d_tw, host->data.data(),
                              host->data.size() * sizeof(F128),
                              cudaMemcpyHostToDevice, stream));
        return 0;
    }

    void free(const FastAffineAlloc& alloc) {
        if (d_tw) {
            alloc.free(d_tw);
            d_tw = nullptr;
        }
    }
};

// ---- FastAffinePowState ----------------------------------------------------

cudaError_t FastAffinePowState::init(const FastAffineAlloc& alloc) {
    if (d_state_words && d_best) return cudaSuccess;
    cudaError_t err = alloc.allocate((void**)&d_state_words, 8 * sizeof(uint32_t));
    if (err != cudaSuccess) {
        d_state_words = nullptr;
        return err;
    }
    err = alloc.allocate((void**)&d_best, sizeof(unsigned long long));
    if (err != cudaSuccess) {
        alloc.free(d_state_words);
        d_state_words = nullptr;
        d_best = nullptr;
        return err;
    }
    return cudaSuccess;
}

void FastAffinePowState::free(const FastAffineAlloc& alloc) {
    if (d_best) {
        alloc.free(d_best);
        d_best = nullptr;
    }
    if (d_state_words) {
        alloc.free(d_state_words);
        d_state_words = nullptr;
    }
}

// ---- Device Kernels --------------------------------------------------------

// Check which lanes in d_q[lane * d .. (lane+1)*d) have any non-zero word.
__global__ void fa_lane_nonzero_kernel(
    const uint4* __restrict__ d_q,
    uint64_t d,
    uint32_t num_lanes,
    int* __restrict__ d_flags)
{
    uint32_t lane = blockIdx.y;
    if (lane >= num_lanes) return;
    const uint4* row = d_q + (uint64_t)lane * d;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    int nz = 0;
    for (; i < d; i += stride) {
        uint4 v = row[i];
        if ((v.x | v.y | v.z | v.w) != 0u) {
            nz = 1;
            break;
        }
    }
    if (__syncthreads_or(nz)) {
        if (threadIdx.x == 0) atomicExch(&d_flags[lane], 1);
    }
}

// 4-lane-major (or up to 4 lanes) coalesced shared-memory additive NTT tile.
// Each block processes one (pos_tile, lane_in_batch) over K consecutive layers
// [L, L + K). If d_src != nullptr, reads from lane-major d_src[lane * D + (pos & mask)]
// (fusing replicate_fill with the first K-layer pass).
template <int K>
__global__ void fa_ntt_lm_smem_tile_kernel(
    F128* __restrict__ d_data,
    const F128* __restrict__ d_src,
    const F128* __restrict__ d_tw,
    int L,
    int log_d,
    uint64_t src_mask,
    uint32_t batch_live)
{
    constexpr int TILE = 1 << K;
    constexpr int NTW = TILE - 1;
    __shared__ F128 sm[TILE * 8];
    __shared__ F128 twid[NTW > 0 ? NTW : 1];
    __shared__ F128 sm_tw_base[K];
    __shared__ F128 sm_sub_basis[K][K];

    uint32_t lane_idx = blockIdx.y;
    if (lane_idx >= batch_live) return;

    int log_seg = log_d - L - K;
    uint64_t seg = 1ull << log_seg;
    int R_TILE = (seg >= 8ull) ? 8 : (int)seg;
    int log_r_tile = 31 - __clz(R_TILE);
    int log_n_r_tiles = log_seg - log_r_tile;
    uint64_t n_r_tiles = 1ull << log_n_r_tiles;

    uint64_t pos_tile = (uint64_t)blockIdx.x;
    uint64_t r_tile_idx = pos_tile & (n_r_tiles - 1ull);
    uint64_t block = pos_tile >> log_n_r_tiles;
    uint64_t r_base = r_tile_idx << log_r_tile;
    uint64_t block_size = 1ull << (log_d - L);
    uint64_t gbase = block * block_size + r_base;
    uint64_t n_leaves = 1ull << log_d;

    int tcount = TILE * R_TILE;
    int rmask = R_TILE - 1;
    if (d_src != nullptr) {
        const F128* src_lane = d_src + (uint64_t)lane_idx * (src_mask + 1ull);
        for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
            int i = e >> log_r_tile;
            int ro = e & rmask;
            uint64_t pos = gbase + ((uint64_t)i << log_seg) + (uint64_t)ro;
            sm[e] = src_lane[pos & src_mask];
        }
    } else {
        F128* data_lane = d_data + (uint64_t)lane_idx * n_leaves;
        for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
            int i = e >> log_r_tile;
            int ro = e & rmask;
            uint64_t pos = gbase + ((uint64_t)i << log_seg) + (uint64_t)ro;
            sm[e] = data_lane[pos];
        }
    }

    // Cache per-layer twiddle base (from `block` bits) and sub-basis in SMEM once,
    // then expand all NTW sub-twiddles in warp 0 without repeating the O(L) loop.
    if (threadIdx.x < 32) {
        if (threadIdx.x < K) {
            int j = threadIdx.x;
            const F128* basis = ntt_basis_for_layer_dev(d_tw, L + j);
            F128 base_tw{0ull, 0ull};
            for (int m = 0; m < L; m++) {
                if ((block >> m) & 1ull) base_tw = f128_add(base_tw, basis[j + m]);
            }
            sm_tw_base[j] = base_tw;
            for (int b = 0; b < j; b++) {
                sm_sub_basis[j][b] = basis[b];
            }
        }
        __syncwarp();
        for (int t = threadIdx.x; t < NTW; t += 32) {
            int j = 31 - __clz(t + 1);
            int sub = (t + 1) - (1 << j);
            F128 tw = sm_tw_base[j];
            for (int b = 0; b < j; b++) {
                if ((sub >> b) & 1) tw = f128_add(tw, sm_sub_basis[j][b]);
            }
            twid[t] = tw;
        }
    }
    __syncthreads();

    int bpl = (TILE >> 1) * R_TILE;
#pragma unroll
    for (int j = 0; j < K; j++) {
        int strj = 1 << (K - 1 - j);
        int twoff = (1 << j) - 1;
        for (int q = threadIdx.x; q < bpl; q += blockDim.x) {
            int ro = q & rmask;
            int bi = q >> log_r_tile;
            int sub = bi >> (K - 1 - j);
            int p_in = bi & (strj - 1);
            int ubase = (sub << (K - j)) + p_in;
            F128 tw = twid[twoff + sub];
            int ui = (ubase << log_r_tile) + ro;
            int vi = ((ubase + strj) << log_r_tile) + ro;
            apply_ntt_butterfly_dev(sm[ui], sm[vi], tw);
        }
        __syncthreads();
    }

    F128* dst_lane = d_data + (uint64_t)lane_idx * n_leaves;
    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_r_tile;
        int ro = e & rmask;
        uint64_t pos = gbase + ((uint64_t)i << log_seg) + (uint64_t)ro;
        dst_lane[pos] = sm[e];
    }
}

// Transpose lane-major batch into position-major SoA (for materialized L0 reference).
__global__ void fa_transpose_batch_to_soa_kernel(
    const F128* __restrict__ d_batch_lm,
    F128* __restrict__ d_out_soa,
    uint64_t n_leaves,
    uint32_t l0,
    uint32_t batch_live,
    uint32_t total_lanes)
{
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = n_leaves * (uint64_t)batch_live;
    if (idx >= total) return;
    uint32_t k = (uint32_t)(idx % batch_live);
    uint64_t pos = idx / batch_live;
    d_out_soa[pos * (uint64_t)total_lanes + (uint64_t)(l0 + k)] =
        d_batch_lm[(uint64_t)k * n_leaves + pos];
}

// Replicate lane-major d_q into replicated lane-major d_cw (only used when c0 == 0).
__global__ void fa_replicate_const_lanes_kernel(
    const F128* __restrict__ d_q_batch,
    F128* __restrict__ d_tile_cw,
    uint64_t n_leaves,
    uint32_t batch_live)
{
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = n_leaves * (uint64_t)batch_live;
    if (idx >= total) return;
    uint32_t k = (uint32_t)(idx / n_leaves);
    d_tile_cw[idx] = d_q_batch[k];
}

// Pruned top NTT pass: reads d_q[lane][i * sub_d + r_base + ro] once per
// (r_tile, lane) and runs top_k (1..8) layers in shared memory for every active
// top-level block b0, emitting only active leaves into d_leaf_buf.
template <int TOP_K>
__global__ void fa_pruned_top_ntt_kernel(
    const F128* __restrict__ d_q_batch,
    const F128* __restrict__ d_tw,
    const uint64_t* __restrict__ d_active_b0s,
    const int32_t* __restrict__ d_leaf_map,
    uint32_t num_active_b0s,
    uint32_t num_active_leaves,
    int start_layer,
    uint64_t D,
    uint64_t sub_d,
    uint32_t batch_live,
    F128* __restrict__ d_leaf_buf)
{
    constexpr int TILE = 1 << TOP_K;
    constexpr int NTW = TILE - 1;
    __shared__ F128 sm_src[TILE * 4];
    __shared__ F128 sm_work[TILE * 4];
    __shared__ F128 sm_tw[NTW > 0 ? NTW : 1];

    uint32_t lane_idx = blockIdx.y;
    if (lane_idx >= batch_live) return;

    int R_TILE = (sub_d >= 4ull) ? 4 : (int)sub_d;
    int log_r_tile = 31 - __clz(R_TILE);
    int rmask = R_TILE - 1;
    uint64_t r_base = (uint64_t)blockIdx.x << log_r_tile;

    const F128* q_lane = d_q_batch + (uint64_t)lane_idx * D;
    int tcount = TILE * R_TILE;
    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_r_tile;
        int ro = e & rmask;
        sm_src[e] = q_lane[(uint64_t)i * sub_d + r_base + (uint64_t)ro];
    }
    __syncthreads();

    int bpl = (TILE >> 1) * R_TILE;
    for (uint32_t bi = 0; bi < num_active_b0s; bi++) {
        uint64_t b0 = d_active_b0s[bi];
        for (int t = threadIdx.x; t < NTW; t += blockDim.x) {
            int j = 31 - __clz(t + 1);
            int sub = (t + 1) - (1 << j);
            sm_tw[t] = evaluate_ntt_twiddle_dev(
                ntt_basis_for_layer_dev(d_tw, start_layer + j),
                start_layer + j,
                (b0 << j) + (uint64_t)sub);
        }
        for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
            sm_work[e] = sm_src[e];
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < TOP_K; j++) {
            int strj = 1 << (TOP_K - 1 - j);
            int twoff = (1 << j) - 1;
            for (int q = threadIdx.x; q < bpl; q += blockDim.x) {
                int ro = q & rmask;
                int bidx = q >> log_r_tile;
                int sub = bidx >> (TOP_K - 1 - j);
                int p_in = bidx & (strj - 1);
                int ubase = (sub << (TOP_K - j)) + p_in;
                F128 tw = sm_tw[twoff + sub];
                int ui = (ubase << log_r_tile) + ro;
                int vi = ((ubase + strj) << log_r_tile) + ro;
                apply_ntt_butterfly_dev(sm_work[ui], sm_work[vi], tw);
            }
            __syncthreads();
        }

        const int32_t* lmap = d_leaf_map + (size_t)bi * TILE;
        for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
            int loc = e >> log_r_tile;
            int ro = e & rmask;
            int32_t leaf_idx = lmap[loc];
            if (leaf_idx >= 0) {
                uint64_t dst_off =
                    ((uint64_t)lane_idx * num_active_leaves + (uint64_t)leaf_idx) * sub_d +
                    r_base + (uint64_t)ro;
                d_leaf_buf[dst_off] = sm_work[e];
            }
        }
        __syncthreads();
    }
}

// Pruned bottom NTT pass over K layers [layer, layer + K) for active nodes.
template <int K>
__global__ void fa_pruned_bottom_ntt_kernel(
    const F128* __restrict__ d_cur,
    const F128* __restrict__ d_tw,
    const uint64_t* __restrict__ d_node_gbs,
    const int32_t* __restrict__ d_child_to_next,
    uint32_t num_nodes,
    uint32_t next_num_nodes,
    int layer,
    uint64_t cur_sub_d,
    uint64_t next_sub_d,
    uint32_t batch_live,
    F128* __restrict__ d_next)
{
    constexpr int TILE = 1 << K;
    constexpr int NTW = TILE - 1;
    __shared__ F128 sm[TILE * 8];
    __shared__ F128 sm_tw[NTW > 0 ? NTW : 1];

    uint32_t lane_idx = blockIdx.y;
    if (lane_idx >= batch_live) return;

    int R_TILE = (next_sub_d >= 8ull) ? 8 : (int)next_sub_d;
    int log_r_tile = 31 - __clz(R_TILE);
    int rmask = R_TILE - 1;
    uint64_t n_r_tiles = next_sub_d >> log_r_tile;

    uint64_t tile_id = (uint64_t)blockIdx.x;
    uint32_t node_idx = (uint32_t)(tile_id / n_r_tiles);
    uint64_t r_tile_idx = tile_id - (uint64_t)node_idx * n_r_tiles;
    if (node_idx >= num_nodes) return;

    uint64_t r_base = r_tile_idx << log_r_tile;
    uint64_t gb = d_node_gbs[node_idx];

    const F128* src_node = d_cur + ((uint64_t)lane_idx * num_nodes + node_idx) * cur_sub_d;
    int tcount = TILE * R_TILE;
    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_r_tile;
        int ro = e & rmask;
        sm[e] = src_node[(uint64_t)i * next_sub_d + r_base + (uint64_t)ro];
    }
    for (int t = threadIdx.x; t < NTW; t += blockDim.x) {
        int j = 31 - __clz(t + 1);
        int sub = (t + 1) - (1 << j);
        sm_tw[t] = evaluate_ntt_twiddle_dev(
            ntt_basis_for_layer_dev(d_tw, layer + j),
            layer + j,
            (gb << j) + (uint64_t)sub);
    }
    __syncthreads();

    int bpl = (TILE >> 1) * R_TILE;
#pragma unroll
    for (int j = 0; j < K; j++) {
        int strj = 1 << (K - 1 - j);
        int twoff = (1 << j) - 1;
        for (int q = threadIdx.x; q < bpl; q += blockDim.x) {
            int ro = q & rmask;
            int bidx = q >> log_r_tile;
            int sub = bidx >> (K - 1 - j);
            int p_in = bidx & (strj - 1);
            int ubase = (sub << (K - j)) + p_in;
            F128 tw = sm_tw[twoff + sub];
            int ui = (ubase << log_r_tile) + ro;
            int vi = ((ubase + strj) << log_r_tile) + ro;
            apply_ntt_butterfly_dev(sm[ui], sm[vi], tw);
        }
        __syncthreads();
    }

    const int32_t* cmap = d_child_to_next + (size_t)node_idx * TILE;
    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int c = e >> log_r_tile;
        int ro = e & rmask;
        int32_t dst_node = cmap[c];
        if (dst_node >= 0) {
            uint64_t dst_off =
                ((uint64_t)lane_idx * next_num_nodes + (uint64_t)dst_node) * next_sub_d +
                r_base + (uint64_t)ro;
            d_next[dst_off] = sm[e];
        }
    }
}

// Gather rows from materialized SoA codeword d_cw[pos * row_len + col].
__global__ void fa_gather_rows_kernel(
    const F128* __restrict__ d_cw,
    const uint64_t* __restrict__ d_queries,
    uint32_t num_queries,
    uint32_t row_len,
    F128* __restrict__ d_out)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)num_queries * (uint64_t)row_len;
    if (i >= total) return;
    uint32_t q = (uint32_t)(i / row_len);
    uint32_t c = (uint32_t)(i - (uint64_t)q * row_len);
    d_out[i] = d_cw[d_queries[q] * (uint64_t)row_len + c];
}

// Gather rows from retained lane-major L0 codeword d_cw[lane * n_leaves + pos],
// zero-filling trailing dead lanes [live_lanes, row_len).
__global__ void fa_gather_lane_major_rows_kernel(
    const F128* __restrict__ d_cw_lane_major,
    uint64_t n_leaves,
    uint32_t live_lanes,
    uint32_t row_len,
    const uint64_t* __restrict__ d_queries,
    uint32_t num_queries,
    F128* __restrict__ d_out)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)num_queries * (uint64_t)row_len;
    if (i >= total) return;
    uint32_t q = (uint32_t)(i / row_len);
    uint32_t lane = (uint32_t)(i - (uint64_t)q * row_len);
    if (lane < live_lanes) {
        uint64_t pos = d_queries[q];
        ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(
            d_cw_lane_major + (uint64_t)lane * n_leaves + pos));
        d_out[i] = F128{v.x, v.y};
    } else {
        d_out[i] = F128{0ull, 0ull};
    }
}

// Gather arbitrary node indices from flat 32-byte Merkle tree.
__global__ void fa_gather_tree_nodes_kernel(
    const uint8_t* __restrict__ d_tree,
    const uint64_t* __restrict__ d_idxs,
    uint64_t n,
    uint8_t* __restrict__ d_out)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint4* src = reinterpret_cast<const uint4*>(d_tree + d_idxs[i] * 32ull);
    uint4* dst = reinterpret_cast<uint4*>(d_out + i * 32ull);
    dst[0] = src[0];
    dst[1] = src[1];
}

// ---- GPU Eq Table & Inner Products -----------------------------------------

struct FaSmallChal12 {
    F128 c[12];
};

struct FaSmallChal24 {
    F128 c[24];
};

__global__ void fa_write_one_kernel(F128* __restrict__ out) {
    out[0] = F128{1ull, 0ull};
}

__global__ void fa_double_eq_kernel(F128* __restrict__ out, F128 r, F128 opr, uint64_t len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    F128 v = out[i];
    out[i + len] = ghash_mul_karatsuba(v, r);
    out[i] = ghash_mul_karatsuba(v, opr);
}

__global__ void fa_build_eq_direct_byval_kernel(
    FaSmallChal12 chal,
    int d,
    uint64_t n,
    F128* __restrict__ out)
{
    uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= n) return;
    F128 acc{1ull, 0ull};
    for (int j = 0; j < d; j++) {
        F128 c = chal.c[j];
        F128 f = ((x >> j) & 1ull) ? c : F128{c.lo ^ 1ull, c.hi};
        acc = ghash_mul_karatsuba(acc, f);
    }
    out[x] = acc;
}

// Single-pass split-eq builder for 9 <= d <= 24 (zero alloc, zero HtoD, zero sync).
// LSB-first bit ordering: bit j of x = (hi << 8) | lo corresponds to chal.c[j].
// Block has 256 threads (lo = threadIdx.x) and emits up to 8 consecutive hi slices.
__global__ void fa_build_eq_split_byval_kernel(
    FaSmallChal24 chal,
    int d_hi,
    uint64_t n_hi,
    F128* __restrict__ out)
{
    __shared__ F128 s_hi[8];
    uint32_t lo = threadIdx.x;
    F128 e_lo{1ull, 0ull};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        F128 c = chal.c[j];
        F128 f = ((lo >> j) & 1u) ? c : F128{c.lo ^ 1ull, c.hi};
        e_lo = ghash_mul_karatsuba(e_lo, f);
    }
    uint64_t hi_base = (uint64_t)blockIdx.x * 8ull;
    if (threadIdx.x < 8) {
        uint64_t hi = hi_base + (uint64_t)threadIdx.x;
        if (hi < n_hi) {
            F128 e_hi{1ull, 0ull};
            for (int j = 0; j < d_hi; j++) {
                F128 c = chal.c[8 + j];
                F128 f = ((hi >> j) & 1ull) ? c : F128{c.lo ^ 1ull, c.hi};
                e_hi = ghash_mul_karatsuba(e_hi, f);
            }
            s_hi[threadIdx.x] = e_hi;
        }
    }
    __syncthreads();
    uint64_t k_lim = (hi_base + 8ull <= n_hi) ? 8ull : (n_hi - hi_base);
    for (uint64_t k = 0; k < k_lim; k++) {
        out[((hi_base + k) << 8) | (uint64_t)lo] = ghash_mul_karatsuba(e_lo, s_hi[k]);
    }
}

__global__ void fa_build_eq_direct_kernel(
    const F128* __restrict__ d_chal,
    int d,
    uint64_t n,
    F128* __restrict__ out)
{
    uint64_t x = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= n) return;
    F128 acc{1ull, 0ull};
    for (int j = 0; j < d; j++) {
        F128 c = d_chal[j];
        F128 f = ((x >> j) & 1ull) ? c : F128{c.lo ^ 1ull, c.hi};
        acc = ghash_mul_karatsuba(acc, f);
    }
    out[x] = acc;
}

__global__ void fa_axpy_kernel(
    F128* __restrict__ dst,
    const F128* __restrict__ src,
    F128 scalar,
    uint64_t n)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f128_add(dst[i], ghash_mul_karatsuba(scalar, src[i]));
}

__global__ void fa_dot_partial_kernel(
    const F128* __restrict__ a,
    const F128* __restrict__ b,
    uint64_t n,
    F128* __restrict__ d_partial)
{
    __shared__ F128 sm[256];
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    F128 acc{0ull, 0ull};
    for (; i < n; i += stride) {
        acc = f128_add(acc, ghash_mul_karatsuba(a[i], b[i]));
    }
    int tx = threadIdx.x;
    sm[tx] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tx < s) sm[tx] = f128_add(sm[tx], sm[tx + s]);
        __syncthreads();
    }
    if (tx == 0) d_partial[blockIdx.x] = sm[0];
}

__global__ void fa_dot_reduce_kernel(
    const F128* __restrict__ d_partial,
    uint32_t count,
    F128* __restrict__ d_out)
{
    __shared__ F128 sm[256];
    F128 acc{0ull, 0ull};
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        acc = f128_add(acc, d_partial[i]);
    }
    int tx = threadIdx.x;
    sm[tx] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tx < s) sm[tx] = f128_add(sm[tx], sm[tx + s]);
        __syncthreads();
    }
    if (tx == 0) d_out[0] = sm[0];
}

// ---- Lane Statistics Fused Kernels -----------------------------------------

__device__ __forceinline__ void fa_atomic_xor_f128(F128* dst, F128 v) {
    if (v.lo) atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo),
                        static_cast<unsigned long long>(v.lo));
    if (v.hi) atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi),
                        static_cast<unsigned long long>(v.hi));
}

// Reduces top c - low bits of d_q[lane * d + h * blk + idx] against eq_top[h]
// into d_v[lane * blk + idx], parallelized across SMs via split-K on blockIdx.z.
// When gridDim.z > 1, d_v must be zero-initialized before launch.
__global__ void fa_lane_stats_fold_top_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_eq_top,
    uint64_t d,
    uint32_t blk,
    uint64_t n_h,
    uint32_t live_lanes,
    F128* __restrict__ d_v)
{
    uint32_t lane = blockIdx.y;
    if (lane >= live_lanes) return;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blk) return;

    uint64_t chunk = (n_h + (uint64_t)gridDim.z - 1ull) / (uint64_t)gridDim.z;
    uint64_t h0 = (uint64_t)blockIdx.z * chunk;
    if (h0 >= n_h) return;
    uint64_t h1 = (h0 + chunk < n_h) ? (h0 + chunk) : n_h;

    const F128* row = d_q + (uint64_t)lane * d;
    F256 acc{0ull, 0ull, 0ull, 0ull};
    for (uint64_t h = h0; h < h1; h++) {
        f256_xor(acc, mul_unreduced_karatsuba(d_eq_top[h], row[h * (uint64_t)blk + idx]));
    }
    F128 res = f256_reduce(acc);
    if (gridDim.z == 1u) {
        d_v[(uint64_t)lane * blk + idx] = res;
    } else {
        fa_atomic_xor_f128(&d_v[(uint64_t)lane * blk + idx], res);
    }
}

// Builds binary heap d_eq_levels[1 .. n_h - 1] from d_eq_top[0 .. n_h - 1] via pure XORs:
// Since (1 + z_b) + z_b = 1 in GF(2^128), summing consecutive pairs drops the LSB challenge.
// Heap slot idx = (1 << above_bits) + h holds eq(col_point[b+1 .. log_dim-1], h)
// for b = log_dim - 1 - above_bits (above_bits in 0 .. log_dim - low - 1).
__global__ void fa_build_eq_levels_1block_kernel(
    const F128* __restrict__ d_eq_top,
    F128* __restrict__ d_eq_levels,
    uint64_t n_h)
{
    uint64_t half = n_h >> 1;
    for (uint64_t h = threadIdx.x; h < half; h += blockDim.x) {
        d_eq_levels[half + h] = f128_add(d_eq_top[2ull * h], d_eq_top[2ull * h + 1ull]);
    }
    __syncthreads();
    for (uint64_t base = half >> 1; base >= 1ull; base >>= 1) {
        for (uint64_t h = threadIdx.x; h < base; h += blockDim.x) {
            uint64_t idx = base + h;
            d_eq_levels[idx] = f128_add(d_eq_levels[2ull * idx], d_eq_levels[2ull * idx + 1ull]);
        }
        __syncthreads();
    }
}

__global__ void fa_xor_pairs_kernel(
    const F128* __restrict__ src,
    F128* __restrict__ dst,
    uint64_t count)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = f128_add(src[2ull * i], src[2ull * i + 1ull]);
    }
}

// Fused split-correction window gather across ALL levels b in [low, log_dim - 1] in 1 launch.
// Grid: (n_chunks, live_lanes), blockDim.x = 256.
// chunk_items is a power of 2 (e.g., 128), so every chunk blockIdx.x >= 1 lies within
// a single level b (fast SMEM reduction -> 1 atomicXor per (block, j)).
// Chunk blockIdx.x == 0 covers idx in [1, min(chunk_items, n_h) - 1] across top levels.
__global__ void fa_lane_stats_split_win_fused_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_eq_levels,
    uint64_t d,
    uint32_t log_dim,
    uint32_t low,
    uint32_t max_s,
    uint32_t G,
    uint64_t n_h,
    uint64_t chunk_items,
    uint32_t live_lanes,
    F128* __restrict__ d_win_all)
{
    __shared__ F128 sm_red[256];

    uint32_t lane = blockIdx.y;
    if (lane >= live_lanes) return;

    uint64_t idx_start = (uint64_t)blockIdx.x * chunk_items;
    if (idx_start >= n_h) return;
    uint64_t idx_end = (idx_start + chunk_items < n_h) ? (idx_start + chunk_items) : n_h;

    uint32_t j_lane = threadIdx.x & (G - 1u);
    uint32_t g_id = threadIdx.x / G;
    uint32_t n_groups = blockDim.x / G;
    const F128* row = d_q + (uint64_t)lane * d;

    if (blockIdx.x == 0u) {
        // Mixed-level top chunk: idx in [1, idx_end - 1].
        for (uint64_t idx = 1ull + (uint64_t)g_id; idx < idx_end; idx += (uint64_t)n_groups) {
            uint32_t above_bits = 63u - (uint32_t)__clzll(idx);
            uint32_t b = log_dim - 1u - above_bits;
            uint32_t lvl = b - low;
            uint64_t h = idx - (1ull << above_bits);
            uint64_t half = 1ull << b;
            uint64_t lo = half - (uint64_t)max_s;
            uint64_t base = h << (b + 1u);
            F128 eq_val = d_eq_levels[idx];
            F128* dst_base = d_win_all + ((uint64_t)lvl * (uint64_t)live_lanes + (uint64_t)lane) * (uint64_t)max_s;
            for (uint32_t j = j_lane; j < max_s; j += G) {
                F128 sum = f128_add(row[base + lo + j], row[base + half + lo + j]);
                fa_atomic_xor_f128(&dst_base[j], ghash_mul_karatsuba(eq_val, sum));
            }
        }
        return;
    }

    // Single-level chunk (idx_start >= chunk_items is a non-zero multiple of power-of-2 chunk_items).
    uint32_t above_bits = 63u - (uint32_t)__clzll(idx_start);
    uint32_t b = log_dim - 1u - above_bits;
    uint32_t lvl = b - low;
    uint64_t lvl_base = 1ull << above_bits;
    uint64_t half = 1ull << b;
    uint64_t lo = half - (uint64_t)max_s;
    F128* dst_base = d_win_all + ((uint64_t)lvl * (uint64_t)live_lanes + (uint64_t)lane) * (uint64_t)max_s;

    for (uint32_t j_off = 0u; j_off < max_s; j_off += G) {
        uint32_t j = j_off + j_lane;
        F256 acc{0ull, 0ull, 0ull, 0ull};
        if (j < max_s) {
            for (uint64_t idx = idx_start + (uint64_t)g_id; idx < idx_end; idx += (uint64_t)n_groups) {
                uint64_t h = idx - lvl_base;
                uint64_t base = h << (b + 1u);
                F128 sum = f128_add(row[base + lo + j], row[base + half + lo + j]);
                f256_xor(acc, mul_unreduced_karatsuba(d_eq_levels[idx], sum));
            }
        }
        sm_red[threadIdx.x] = (j < max_s) ? f256_reduce(acc) : F128{0ull, 0ull};
        __syncthreads();
        for (uint32_t s = n_groups >> 1; s > 0u; s >>= 1) {
            if (g_id < s) {
                uint32_t a_i = g_id * G + j_lane;
                uint32_t b_i = (g_id + s) * G + j_lane;
                sm_red[a_i] = f128_add(sm_red[a_i], sm_red[b_i]);
            }
            __syncthreads();
        }
        if (g_id == 0u && j < max_s) {
            fa_atomic_xor_f128(&dst_base[j], sm_red[j_lane]);
        }
        if (j_off + G < max_s) __syncthreads();
    }
}

// Parallel split-correction window gather for level b in [low, c - 1]:
// win[lane, j] = sum_{h=0}^{2^(c-b-1)-1} eq_above[h] * (row[base + lo + j] + row[base + half + lo + j])
// where base = h << (b + 1), lo = half - max_s, j in 0..max_s-1.
__global__ void fa_lane_stats_split_win_kernel(
    const F128* __restrict__ d_q,
    const F128* __restrict__ d_eq_above,
    uint64_t d,
    uint32_t b,
    uint32_t max_s,
    uint64_t n_above,
    uint32_t live_lanes,
    F128* __restrict__ d_win)
{
    uint32_t lane = blockIdx.y;
    if (lane >= live_lanes) return;
    uint32_t j = threadIdx.x;
    if (j >= max_s) return;

    uint64_t half = 1ull << b;
    uint64_t lo = half - (uint64_t)max_s;
    const F128* row = d_q + (uint64_t)lane * d;
    F128 acc{0ull, 0ull};
    for (uint64_t h = 0; h < n_above; h++) {
        uint64_t base = h << (b + 1);
        F128 sum = f128_add(row[base + lo + j], row[base + half + lo + j]);
        acc = f128_add(acc, ghash_mul_karatsuba(d_eq_above[h], sum));
    }
    d_win[(uint64_t)lane * max_s + j] = acc;
}

// ---- Materialize Lanes Kernels (Pass 1 tails + Pass 2 chunks) --------------

struct DevRoundCoefs {
    F128 alpha;
    F128 beta;
    F128 alpha_beta;
    F128 beta_p[64];
};

// Device fold_lane_pair over COLS (power-of-2, >= 8, <= 64) columns at col0.
__device__ __forceinline__ void fa_fold_lane_pair_dev(
    const F128* __restrict__ x0,
    const F128* __restrict__ x1,
    F128* __restrict__ out,
    uint32_t n,
    uint64_t col0,
    const DevRoundCoefs& rc,
    F128 left,
    F128 far_val,
    uint32_t tid,
    uint32_t bdim)
{
    for (uint32_t col = tid; col < n; col += bdim) {
        F128 res;
        if (col == 0u) {
            F128 t0{0ull, 0ull};
            if (col0 != 0ull) {
                uint32_t tz = (uint32_t)__ffsll((long long)col0) - 1u;
                uint64_t fi = (1ull << tz) - 1ull;
                F128 fv = (fi < (uint64_t)n) ? x1[fi] : far_val;
                t0 = ghash_mul_karatsuba(rc.beta_p[tz], f128_add(left, fv));
            }
            res = f128_add(f128_add(x0[0], ghash_mul_karatsuba(rc.alpha, x1[0])), t0);
        } else if ((col & 1u) == 1u) {
            res = f128_add(
                f128_add(x0[col], ghash_mul_karatsuba(rc.alpha_beta, x1[col])),
                ghash_mul_karatsuba(rc.beta, x1[col - 1u]));
        } else {
            uint32_t tz = (uint32_t)__ffs((int)col) - 1u;
            uint32_t far_idx = col + (1u << tz) - 1u;
            F128 sum = f128_add(x1[col - 1u], x1[far_idx]);
            res = f128_add(
                f128_add(x0[col], ghash_mul_karatsuba(rc.alpha, x1[col])),
                ghash_mul_karatsuba(rc.beta_p[tz], sum));
        }
        out[col] = res;
    }
}

// Pass 1: 8-column tail window per COLS=32 chunk.
__global__ void fa_materialize_tails_kernel(
    const F128* __restrict__ d_q,
    uint64_t d,
    uint32_t cols,
    uint32_t num_lanes,
    uint32_t rounds,
    const DevRoundCoefs* __restrict__ d_rc,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_tail_offs,
    uint32_t total_tail_lanes,
    F128* __restrict__ d_tails)
{
    constexpr uint32_t TAIL_COLS = 8u;
    __shared__ F128 sm_a[64 * TAIL_COLS];
    __shared__ F128 sm_b[32 * TAIL_COLS];

    uint64_t c = (uint64_t)blockIdx.x;
    uint64_t w0 = (c + 1ull) * (uint64_t)cols - TAIL_COLS;

    uint32_t init_elems = num_lanes * TAIL_COLS;
    for (uint32_t e = threadIdx.x; e < init_elems; e += blockDim.x) {
        uint32_t lane = e >> 3;
        uint32_t col = e & 7u;
        ulonglong2 v = __ldg(reinterpret_cast<const ulonglong2*>(d_q + (uint64_t)lane * d + w0 + col));
        sm_a[e] = F128{v.x, v.y};
    }
    __syncthreads();

    F128* cur = sm_a;
    F128* nxt = sm_b;
    for (uint32_t j = 0; j < rounds; j++) {
        uint32_t n_in = d_counts[j];
        uint32_t toff = d_tail_offs[j];
        for (uint32_t i = threadIdx.x; i < n_in; i += blockDim.x) {
            d_tails[c * (uint64_t)total_tail_lanes + toff + i] =
                cur[i * TAIL_COLS + (TAIL_COLS - 1u)];
        }
        uint32_t n_out = (n_in + 1u) >> 1;
        uint32_t total_out = n_out * TAIL_COLS;
        for (uint32_t e = threadIdx.x; e < total_out; e += blockDim.x) {
            uint32_t m = e >> 3;
            uint32_t col = e & 7u;
            const F128* x0 = cur + (2u * m) * TAIL_COLS;
            if (2u * m + 1u >= n_in) {
                nxt[e] = x0[col];
            } else {
                const F128* x1 = cur + (2u * m + 1u) * TAIL_COLS;
                const DevRoundCoefs& rc = d_rc[j];
                F128 res;
                if (col == 0u) {
                    res = f128_add(x0[0], ghash_mul_karatsuba(rc.alpha, x1[0]));
                } else if ((col & 1u) == 1u) {
                    res = f128_add(
                        f128_add(x0[col], ghash_mul_karatsuba(rc.alpha_beta, x1[col])),
                        ghash_mul_karatsuba(rc.beta, x1[col - 1u]));
                } else {
                    uint32_t tz = (uint32_t)__ffs((int)col) - 1u;
                    uint32_t far_idx = col + (1u << tz) - 1u;
                    F128 sum = f128_add(x1[col - 1u], x1[far_idx]);
                    res = f128_add(
                        f128_add(x0[col], ghash_mul_karatsuba(rc.alpha, x1[col])),
                        ghash_mul_karatsuba(rc.beta_p[tz], sum));
                }
                nxt[e] = res;
            }
        }
        F128* tmp = cur; cur = nxt; nxt = tmp;
        __syncthreads();
    }
}

// Pass 2: COLS=32 chunks through all rounds using Pass 1 tails for col 0 edges.
__global__ void fa_materialize_chunks_kernel(
    const F128* __restrict__ d_q,
    uint64_t d,
    uint32_t rounds,
    const DevRoundCoefs* __restrict__ d_rc,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_tail_offs,
    uint32_t total_tail_lanes,
    const F128* __restrict__ d_tails,
    F128* __restrict__ d_f)
{
    constexpr uint32_t COLS = 32u;
    __shared__ F128 sm_a[32 * COLS];
    __shared__ F128 sm_b[16 * COLS];

    uint64_t c = (uint64_t)blockIdx.x;
    uint64_t col0 = c * (uint64_t)COLS;
    uint32_t tz0 = (col0 == 0ull) ? 0u : ((uint32_t)__ffsll((long long)col0) - 1u);

    F128* cur = sm_a;
    F128* nxt = sm_b;

    // Round 0 reads directly from d_q and writes into sm_a.
    {
        uint32_t n_in = d_counts[0];
        uint32_t n_out = (n_in + 1u) >> 1;
        uint32_t toff = d_tail_offs[0];
        const DevRoundCoefs& rc = d_rc[0];
        uint32_t total_out = n_out * COLS;
        for (uint32_t e = threadIdx.x; e < total_out; e += blockDim.x) {
            uint32_t m = e >> 5;
            uint32_t col = e & 31u;
            const F128* x0 = d_q + (uint64_t)(2u * m) * d + col0;
            ulonglong2 vx0 = __ldg(reinterpret_cast<const ulonglong2*>(x0 + col));
            F128 x0v{vx0.x, vx0.y};
            if (2u * m + 1u >= n_in) {
                sm_a[e] = x0v;
            } else {
                const F128* x1 = d_q + (uint64_t)(2u * m + 1u) * d + col0;
                ulonglong2 vx1 = __ldg(reinterpret_cast<const ulonglong2*>(x1 + col));
                F128 x1v{vx1.x, vx1.y};
                F128 res;
                if (col == 0u) {
                    F128 t0{0ull, 0ull};
                    if (col0 != 0ull) {
                        uint64_t c_left = c - 1ull;
                        ulonglong2 vl = __ldg(reinterpret_cast<const ulonglong2*>(
                            d_tails + c_left * total_tail_lanes + toff + (2u * m + 1u)));
                        F128 left{vl.x, vl.y};
                        uint64_t fi = (1ull << tz0) - 1ull;
                        F128 fv;
                        if (fi < (uint64_t)COLS) {
                            ulonglong2 vfi = __ldg(reinterpret_cast<const ulonglong2*>(x1 + fi));
                            fv = F128{vfi.x, vfi.y};
                        } else {
                            uint64_t c_far = ((col0 + fi) >> 5);
                            ulonglong2 vfar = __ldg(reinterpret_cast<const ulonglong2*>(
                                d_tails + c_far * total_tail_lanes + toff + (2u * m + 1u)));
                            fv = F128{vfar.x, vfar.y};
                        }
                        t0 = ghash_mul_karatsuba(rc.beta_p[tz0], f128_add(left, fv));
                    }
                    res = f128_add(f128_add(x0v, ghash_mul_karatsuba(rc.alpha, x1v)), t0);
                } else if ((col & 1u) == 1u) {
                    ulonglong2 vp = __ldg(reinterpret_cast<const ulonglong2*>(x1 + col - 1u));
                    F128 x1_prev{vp.x, vp.y};
                    res = f128_add(
                        f128_add(x0v, ghash_mul_karatsuba(rc.alpha_beta, x1v)),
                        ghash_mul_karatsuba(rc.beta, x1_prev));
                } else {
                    uint32_t tz = (uint32_t)__ffs((int)col) - 1u;
                    uint32_t far_idx = col + (1u << tz) - 1u;
                    ulonglong2 vp = __ldg(reinterpret_cast<const ulonglong2*>(x1 + col - 1u));
                    ulonglong2 vf = __ldg(reinterpret_cast<const ulonglong2*>(x1 + far_idx));
                    F128 sum = f128_add(F128{vp.x, vp.y}, F128{vf.x, vf.y});
                    res = f128_add(
                        f128_add(x0v, ghash_mul_karatsuba(rc.alpha, x1v)),
                        ghash_mul_karatsuba(rc.beta_p[tz], sum));
                }
                sm_a[e] = res;
            }
        }
        __syncthreads();
    }

    for (uint32_t j = 1; j < rounds; j++) {
        uint32_t n_in = d_counts[j];
        uint32_t n_out = (n_in + 1u) >> 1;
        uint32_t toff = d_tail_offs[j];
        const DevRoundCoefs& rc = d_rc[j];
        uint32_t total_out = n_out * COLS;
        for (uint32_t e = threadIdx.x; e < total_out; e += blockDim.x) {
            uint32_t m = e >> 5;
            uint32_t col = e & 31u;
            const F128* x0 = cur + (2u * m) * COLS;
            if (2u * m + 1u >= n_in) {
                nxt[e] = x0[col];
            } else {
                const F128* x1 = cur + (2u * m + 1u) * COLS;
                F128 res;
                if (col == 0u) {
                    F128 t0{0ull, 0ull};
                    if (col0 != 0ull) {
                        uint64_t c_left = c - 1ull;
                        F128 left = d_tails[c_left * total_tail_lanes + toff + (2u * m + 1u)];
                        uint64_t fi = (1ull << tz0) - 1ull;
                        F128 fv;
                        if (fi < (uint64_t)COLS) {
                            fv = x1[fi];
                        } else {
                            uint64_t c_far = ((col0 + fi) >> 5);
                            fv = d_tails[c_far * total_tail_lanes + toff + (2u * m + 1u)];
                        }
                        t0 = ghash_mul_karatsuba(rc.beta_p[tz0], f128_add(left, fv));
                    }
                    res = f128_add(f128_add(x0[0], ghash_mul_karatsuba(rc.alpha, x1[0])), t0);
                } else if ((col & 1u) == 1u) {
                    res = f128_add(
                        f128_add(x0[col], ghash_mul_karatsuba(rc.alpha_beta, x1[col])),
                        ghash_mul_karatsuba(rc.beta, x1[col - 1u]));
                } else {
                    uint32_t tz = (uint32_t)__ffs((int)col) - 1u;
                    uint32_t far_idx = col + (1u << tz) - 1u;
                    F128 sum = f128_add(x1[col - 1u], x1[far_idx]);
                    res = f128_add(
                        f128_add(x0[col], ghash_mul_karatsuba(rc.alpha, x1[col])),
                        ghash_mul_karatsuba(rc.beta_p[tz], sum));
                }
                nxt[e] = res;
            }
        }
        F128* tmp = cur; cur = nxt; nxt = tmp;
        __syncthreads();
    }

    for (uint32_t col = threadIdx.x; col < COLS; col += blockDim.x) {
        d_f[col0 + col] = cur[col];
    }
}

// ---- Recursive Level (L1..L4) Kernels --------------------------------------

// Level::shifted_odd_rows: xf1[m + half * col] = t_at(|j| f[2*(m + half*j) + 1], width, col, p)
__global__ void fa_shifted_odd_rows_kernel(
    const F128* __restrict__ d_f,
    const F128* __restrict__ d_p,
    uint32_t half,
    uint32_t log_half,
    uint64_t width,
    uint64_t total,
    F128* __restrict__ d_xf1)
{
    uint64_t q = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total) return;
    uint32_t hmask = half - 1u;
    uint32_t m = (uint32_t)q & hmask;
    uint64_t col = q >> log_half;
    if (col == 0ull) {
        d_xf1[q] = F128{0ull, 0ull};
        return;
    }
    uint32_t tz = (uint32_t)__ffsll((long long)col) - 1u;
    uint64_t j = col + (1ull << tz) - 1ull;
    F128 g_prev = d_f[2ull * ((uint64_t)m + ((col - 1ull) << log_half)) + 1ull];
    bool has_far = (j < width);
    F128 g_far = has_far ? d_f[2ull * ((uint64_t)m + (j << log_half)) + 1ull] : F128{0ull, 0ull};
    d_xf1[q] = t_at_step_dev(g_prev, g_far, has_far, tz, d_p);
}

// Level::grid partial reduction across q in 0..live-1.
__global__ void fa_grid_partial_kernel(
    const F128* __restrict__ d_f,
    const F128* __restrict__ d_w,
    const F128* __restrict__ d_xf1,
    uint64_t live,
    F128* __restrict__ d_partial6)
{
    __shared__ F128 sm[256 * 6];
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    F128 a0{0, 0}, a1{0, 0}, a2{0, 0}, a3{0, 0}, a4{0, 0}, a5{0, 0};
    for (; i < live; i += stride) {
        F128 f0 = d_f[2ull * i];
        F128 f1 = d_f[2ull * i + 1ull];
        F128 t  = d_xf1[i];
        F128 w0 = d_w[2ull * i];
        F128 w1 = d_w[2ull * i + 1ull];
        a0 = f128_add(a0, ghash_mul_karatsuba(f0, w0));
        a1 = f128_add(a1, ghash_mul_karatsuba(f0, w1));
        a2 = f128_add(a2, ghash_mul_karatsuba(f1, w0));
        a3 = f128_add(a3, ghash_mul_karatsuba(f1, w1));
        a4 = f128_add(a4, ghash_mul_karatsuba(t,  w0));
        a5 = f128_add(a5, ghash_mul_karatsuba(t,  w1));
    }
    int tx = threadIdx.x;
    sm[tx * 6 + 0] = a0; sm[tx * 6 + 1] = a1; sm[tx * 6 + 2] = a2;
    sm[tx * 6 + 3] = a3; sm[tx * 6 + 4] = a4; sm[tx * 6 + 5] = a5;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tx < s) {
            for (int k = 0; k < 6; k++) {
                sm[tx * 6 + k] = f128_add(sm[tx * 6 + k], sm[(tx + s) * 6 + k]);
            }
        }
        __syncthreads();
    }
    if (tx == 0) {
        for (int k = 0; k < 6; k++) d_partial6[blockIdx.x * 6 + k] = sm[k];
    }
}

__global__ void fa_grid_reduce_kernel(
    const F128* __restrict__ d_partial6,
    uint32_t blocks,
    F128* __restrict__ d_out6)
{
    __shared__ F128 sm[256 * 6];
    F128 acc[6];
    for (int k = 0; k < 6; k++) acc[k] = F128{0, 0};
    for (uint32_t b = threadIdx.x; b < blocks; b += blockDim.x) {
        for (int k = 0; k < 6; k++) {
            acc[k] = f128_add(acc[k], d_partial6[b * 6 + k]);
        }
    }
    int tx = threadIdx.x;
    for (int k = 0; k < 6; k++) sm[tx * 6 + k] = acc[k];
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tx < s) {
            for (int k = 0; k < 6; k++) {
                sm[tx * 6 + k] = f128_add(sm[tx * 6 + k], sm[(tx + s) * 6 + k]);
            }
        }
        __syncthreads();
    }
    if (tx == 0) {
        for (int k = 0; k < 6; k++) d_out6[k] = sm[k];
    }
}

// Level::fold:
//   xf1[q] = ((q < base_len) ? (f[2q] + alpha * f[2q+1]) : 0) + beta * xf1[q]
//   w_next[q] = w[2q] + r * (w[2q] + w[2q+1])  (for q < live_w)
__global__ void fa_level_fold_f_kernel(
    const F128* __restrict__ d_f,
    F128* __restrict__ d_xf1,
    uint64_t base_len,
    uint64_t total,
    F128 alpha,
    F128 beta)
{
    uint64_t q = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total) return;
    F128 base{0ull, 0ull};
    if (q < base_len) {
        base = f128_add(d_f[2ull * q], ghash_mul_karatsuba(alpha, d_f[2ull * q + 1ull]));
    }
    d_xf1[q] = f128_add(base, ghash_mul_karatsuba(beta, d_xf1[q]));
}

__global__ void fa_level_fold_w_kernel(
    const F128* __restrict__ d_w,
    F128* __restrict__ d_w_next,
    uint64_t half_w,
    F128 r)
{
    uint64_t q = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= half_w) return;
    F128 w0 = d_w[2ull * q];
    F128 w1 = d_w[2ull * q + 1ull];
    d_w_next[q] = f128_add(w0, ghash_mul_karatsuba(r, f128_add(w0, w1)));
}

// Replicate message of length msg_len into cw_len elements.
__global__ void fa_replicate_message_kernel(
    const F128* __restrict__ msg,
    F128* __restrict__ cw,
    uint64_t cw_len,
    uint64_t msg_len)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cw_len) return;
    cw[i] = msg[i & (msg_len - 1ull)];
}

// Interleaved SoA forward NTT (for L1..L4 recursive ligero_commit).
// 1-layer and shared-memory multi-layer kernels matching ntt_f128.cuh.
__global__ void fa_interleaved_ntt_layer_kernel(
    F128* __restrict__ data,
    const F128* __restrict__ tw_basis,
    int layer,
    int log_d,
    int num_ntts)
{
    uint64_t half = 1ull << (log_d - layer - 1);
    uint64_t pairs = half * (uint64_t)num_ntts;
    uint64_t total = (1ull << layer) * pairs;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    uint64_t block = tid / pairs;
    uint64_t rem = tid - block * pairs;
    uint64_t row = rem / (uint64_t)num_ntts;
    uint64_t lane = rem - row * (uint64_t)num_ntts;

    F128 tw = evaluate_ntt_twiddle_dev(tw_basis, layer, block);
    uint64_t block_size = half << 1;
    uint64_t off_top = (block * block_size + row) * (uint64_t)num_ntts + lane;
    uint64_t off_bot = off_top + half * (uint64_t)num_ntts;
    F128 v = data[off_bot];
    F128 u = f128_add(data[off_top], ghash_mul_karatsuba(v, tw));
    data[off_top] = u;
    data[off_bot] = f128_add(v, u);
}

template <int K>
__global__ void fa_interleaved_ntt_smem_kernel(
    F128* __restrict__ data,
    const F128* __restrict__ d_tw,
    int L,
    int log_d,
    int num_ntts,
    int log_lb)
{
    extern __shared__ F128 sm[];
    const int TILE = 1 << K;
    const int NTW = TILE - 1;
    const int lb = 1 << log_lb;
    const int lbm = lb - 1;
    int log_seg = log_d - L - K;
    uint64_t block_size = 1ull << (log_d - L);
    int log_nlt = 0;
    while ((lb << log_nlt) < num_ntts) log_nlt++;

    uint64_t pos_tile = (uint64_t)blockIdx.x >> log_nlt;
    uint64_t lane_tile = (uint64_t)blockIdx.x & ((1ull << log_nlt) - 1ull);
    uint64_t r = pos_tile & ((1ull << log_seg) - 1ull);
    uint64_t block = pos_tile >> log_seg;
    uint64_t lane_base = lane_tile * (uint64_t)lb;
    uint64_t gbase = block * block_size * (uint64_t)num_ntts + r * (uint64_t)num_ntts + lane_base;
    uint64_t stride = (uint64_t)num_ntts << log_seg;
    int tcount = TILE * lb;
    F128* twid = sm + tcount;

    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_lb;
        int lin = e & lbm;
        sm[e] = data[gbase + (uint64_t)i * stride + (uint64_t)lin];
    }
    for (int t = threadIdx.x; t < NTW; t += blockDim.x) {
        int j = 31 - __clz(t + 1);
        int sub = (t + 1) - (1 << j);
        twid[t] = evaluate_ntt_twiddle_dev(
            ntt_basis_for_layer_dev(d_tw, L + j),
            L + j,
            (block << j) + (uint64_t)sub);
    }
    __syncthreads();

    int bpl = (TILE >> 1) * lb;
#pragma unroll
    for (int j = 0; j < K; j++) {
        int strj = 1 << (K - 1 - j);
        int twoff = (1 << j) - 1;
        for (int q = threadIdx.x; q < bpl; q += blockDim.x) {
            int lin = q & lbm;
            int bi = q >> log_lb;
            int sub = bi >> (K - 1 - j);
            int p = bi & (strj - 1);
            int ubase = (sub << (K - j)) + p;
            F128 tw = twid[twoff + sub];
            int ui = (ubase << log_lb) + lin;
            int vi = ((ubase + strj) << log_lb) + lin;
            apply_ntt_butterfly_dev(sm[ui], sm[vi], tw);
        }
        __syncthreads();
    }

    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_lb;
        int lin = e & lbm;
        data[gbase + (uint64_t)i * stride + (uint64_t)lin] = sm[e];
    }
}

// Transposed forward NTT kernels (for induce_sumcheck_poly).
__global__ void fa_clear_f128_kernel(F128* __restrict__ d, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = F128{0ull, 0ull};
}

__global__ void fa_scatter_weights_kernel(
    F128* __restrict__ data,
    const uint64_t* __restrict__ positions,
    const F128* __restrict__ weights,
    uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[positions[i]] = weights[i];
}

__global__ void fa_transposed_ntt_layer_kernel(
    F128* __restrict__ data,
    const F128* __restrict__ tw_basis,
    int layer,
    int log_d)
{
    uint64_t bsh = 1ull << (log_d - layer - 1);
    uint64_t half_total = 1ull << (log_d - 1);
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= half_total) return;

    uint64_t block = idx / bsh;
    uint64_t j = idx - block * bsh;
    uint64_t base = block * (bsh << 1);
    F128 t = evaluate_ntt_twiddle_dev(tw_basis, layer, block);
    F128 a = data[base + j];
    F128 b = data[base + j + bsh];
    F128 s = f128_add(a, b);
    data[base + j] = s;
    data[base + j + bsh] = f128_add(ghash_mul_karatsuba(t, s), b);
}

// SMEM-tiled multi-layer transposed additive NTT covering K consecutive layers
// [L, L + K) in reverse order (layer = L + K - 1 down to L).
// Cuts 24 global-memory passes down to 4 passes at log_d = 24.
template <int K>
__global__ void fa_transposed_ntt_smem_tile_kernel(
    F128* __restrict__ d_data,
    const F128* __restrict__ d_tw,
    int L,
    int log_d)
{
    constexpr int TILE = 1 << K;
    constexpr int NTW = TILE - 1;
    __shared__ F128 sm[TILE * 8];
    __shared__ F128 twid[NTW > 0 ? NTW : 1];
    __shared__ F128 sm_tw_base[K];
    __shared__ F128 sm_sub_basis[K][K];

    int log_seg = log_d - L - K;
    uint64_t seg = 1ull << log_seg;
    int R_TILE = (seg >= 8ull) ? 8 : (int)seg;
    int log_r_tile = 31 - __clz(R_TILE);
    int log_n_r_tiles = log_seg - log_r_tile;
    uint64_t n_r_tiles = 1ull << log_n_r_tiles;

    uint64_t pos_tile = (uint64_t)blockIdx.x;
    uint64_t r_tile_idx = pos_tile & (n_r_tiles - 1ull);
    uint64_t block = pos_tile >> log_n_r_tiles;
    uint64_t r_base = r_tile_idx << log_r_tile;
    uint64_t block_size = 1ull << (log_d - L);
    uint64_t gbase = block * block_size + r_base;

    int tcount = TILE * R_TILE;
    int rmask = R_TILE - 1;
    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_r_tile;
        int ro = e & rmask;
        uint64_t pos = gbase + ((uint64_t)i << log_seg) + (uint64_t)ro;
        sm[e] = d_data[pos];
    }

    if (threadIdx.x < 32) {
        if (threadIdx.x < K) {
            int j = threadIdx.x;
            const F128* basis = ntt_basis_for_layer_dev(d_tw, L + j);
            F128 base_tw{0ull, 0ull};
            for (int m = 0; m < L; m++) {
                if ((block >> m) & 1ull) base_tw = f128_add(base_tw, basis[j + m]);
            }
            sm_tw_base[j] = base_tw;
            for (int b = 0; b < j; b++) {
                sm_sub_basis[j][b] = basis[b];
            }
        }
        __syncwarp();
        for (int t = threadIdx.x; t < NTW; t += 32) {
            int j = 31 - __clz(t + 1);
            int sub = (t + 1) - (1 << j);
            F128 tw = sm_tw_base[j];
            for (int b = 0; b < j; b++) {
                if ((sub >> b) & 1) tw = f128_add(tw, sm_sub_basis[j][b]);
            }
            twid[t] = tw;
        }
    }
    __syncthreads();

    int bpl = (TILE >> 1) * R_TILE;
#pragma unroll
    for (int j = K - 1; j >= 0; j--) {
        int strj = 1 << (K - 1 - j);
        int twoff = (1 << j) - 1;
        for (int q = threadIdx.x; q < bpl; q += blockDim.x) {
            int ro = q & rmask;
            int bi = q >> log_r_tile;
            int sub = bi >> (K - 1 - j);
            int p_in = bi & (strj - 1);
            int ubase = (sub << (K - j)) + p_in;
            F128 t = twid[twoff + sub];
            int ui = (ubase << log_r_tile) + ro;
            int vi = ((ubase + strj) << log_r_tile) + ro;
            F128 a = sm[ui];
            F128 b = sm[vi];
            F128 s = f128_add(a, b);
            sm[ui] = s;
            sm[vi] = f128_add(ghash_mul_karatsuba(t, s), b);
        }
        __syncthreads();
    }

    for (int e = threadIdx.x; e < tcount; e += blockDim.x) {
        int i = e >> log_r_tile;
        int ro = e & rmask;
        uint64_t pos = gbase + ((uint64_t)i << log_seg) + (uint64_t)ro;
        d_data[pos] = sm[e];
    }
}

template <int K>
static cudaError_t launch_transposed_ntt_pass(
    F128* d_data,
    const F128* d_tw,
    int L,
    int log_d,
    cudaStream_t stream)
{
    int log_seg = log_d - L - K;
    uint64_t seg = 1ull << log_seg;
    int R_TILE = (seg >= 8ull) ? 8 : (int)seg;
    int log_r_tile = 31 - __builtin_clz((unsigned)R_TILE);
    uint64_t n_pos_tiles = 1ull << (log_d - K - log_r_tile);
    int bpl = (1 << (K - 1)) * R_TILE;
    int tpb = std::min(256, std::max(32, bpl));
    fa_transposed_ntt_smem_tile_kernel<K><<<(unsigned)n_pos_tiles, tpb, 0, stream>>>(
        d_data, d_tw, L, log_d);
    return cudaGetLastError();
}

static int launch_transposed_ntt_inplace(
    F128* d_data,
    const F128* d_tw,
    int log_d,
    cudaStream_t stream)
{
    if (log_d <= 0) return 0;
    int npass = (log_d + 5) / 6;
    int base = log_d / npass;
    int extra = log_d % npass;
    int top = log_d;
    for (int p = 0; p < npass; p++) {
        int c = base + (p < extra ? 1 : 0);
        int L = top - c;
        cudaError_t err = cudaSuccess;
        switch (c) {
            case 6: err = launch_transposed_ntt_pass<6>(d_data, d_tw, L, log_d, stream); break;
            case 5: err = launch_transposed_ntt_pass<5>(d_data, d_tw, L, log_d, stream); break;
            case 4: err = launch_transposed_ntt_pass<4>(d_data, d_tw, L, log_d, stream); break;
            case 3: err = launch_transposed_ntt_pass<3>(d_data, d_tw, L, log_d, stream); break;
            case 2: err = launch_transposed_ntt_pass<2>(d_data, d_tw, L, log_d, stream); break;
            case 1: err = launch_transposed_ntt_pass<1>(d_data, d_tw, L, log_d, stream); break;
            default: return (int)FLOCK_CUDA_ERR_INTERNAL;
        }
        FA_CK(err);
        top = L;
    }
    return 0;
}

// ---- Internal Launch Helpers -----------------------------------------------

static int detect_live_lanes_impl(
    const F128* d_q,
    uint64_t d,
    uint32_t max_lanes,
    uint32_t& out_live,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    if (max_lanes == 0) {
        out_live = 0;
        return 0;
    }
    int* d_flags = nullptr;
    FA_ALLOC(alloc, &d_flags, max_lanes * sizeof(int));
    FA_CK(cudaMemsetAsync(d_flags, 0, max_lanes * sizeof(int), stream));
    uint64_t blocks_x = (d + 255ull) / 256ull;
    if (blocks_x > 2048ull) blocks_x = 2048ull;
    if (blocks_x < 1ull) blocks_x = 1ull;
    fa_lane_nonzero_kernel<<<dim3((unsigned)blocks_x, max_lanes), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(d_q), d, max_lanes, d_flags);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        alloc.free(d_flags);
        return (int)FLOCK_CUDA_ERR_CUDA;
    }
    std::vector<int> h_flags(max_lanes, 0);
    err = cudaMemcpyAsync(h_flags.data(), d_flags, max_lanes * sizeof(int),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) {
        alloc.free(d_flags);
        return (int)FLOCK_CUDA_ERR_CUDA;
    }
    err = cudaStreamSynchronize(stream);
    alloc.free(d_flags);
    if (err != cudaSuccess) return (int)FLOCK_CUDA_ERR_CUDA;

    uint32_t live = max_lanes;
    while (live > 0 && h_flags[live - 1] == 0) live--;
    out_live = live;
    return 0;
}

template <int K>
static cudaError_t launch_lm_ntt_pass(
    F128* d_data,
    const F128* d_src,
    const F128* d_tw,
    int L,
    int log_d,
    uint64_t src_mask,
    uint32_t batch_live,
    cudaStream_t stream)
{
    int log_seg = log_d - L - K;
    uint64_t seg = 1ull << log_seg;
    int R_TILE = (seg >= 8ull) ? 8 : (int)seg;
    int log_r_tile = 31 - __builtin_clz((unsigned)R_TILE);
    uint64_t n_pos_tiles = 1ull << (log_d - K - log_r_tile);
    dim3 grid((unsigned)n_pos_tiles, batch_live);
    fa_ntt_lm_smem_tile_kernel<K><<<grid, 256, 0, stream>>>(
        d_data, d_src, d_tw, L, log_d, src_mask, batch_live);
    return cudaGetLastError();
}

static int encode_lane_major_batch(
    const F128* d_q_batch,
    F128* d_tile_cw,
    const F128* d_tw,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t batch_live,
    cudaStream_t stream)
{
    if (batch_live == 0) return 0;
    int k_code = (int)(log_dim + log_inv_rate);
    uint64_t D = 1ull << log_dim;
    uint64_t n_leaves = 1ull << k_code;

    if (log_dim == 0) {
        uint64_t total = n_leaves * (uint64_t)batch_live;
        uint64_t blocks = (total + 255ull) / 256ull;
        fa_replicate_const_lanes_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
            d_q_batch, d_tile_cw, n_leaves, batch_live);
        FA_CK(cudaGetLastError());
        return 0;
    }

    int total_layers = (int)log_dim;
    int npass = (total_layers + 5) / 6;
    int base = total_layers / npass;
    int extra = total_layers % npass;
    int layer = (int)log_inv_rate;
    uint64_t src_mask = D - 1ull;

    for (int p = 0; p < npass; p++) {
        int c = base + (p < extra ? 1 : 0);
        const F128* src = (p == 0) ? d_q_batch : nullptr;
        cudaError_t err = cudaSuccess;
        switch (c) {
            case 6: err = launch_lm_ntt_pass<6>(d_tile_cw, src, d_tw, layer, k_code, src_mask, batch_live, stream); break;
            case 5: err = launch_lm_ntt_pass<5>(d_tile_cw, src, d_tw, layer, k_code, src_mask, batch_live, stream); break;
            case 4: err = launch_lm_ntt_pass<4>(d_tile_cw, src, d_tw, layer, k_code, src_mask, batch_live, stream); break;
            case 3: err = launch_lm_ntt_pass<3>(d_tile_cw, src, d_tw, layer, k_code, src_mask, batch_live, stream); break;
            case 2: err = launch_lm_ntt_pass<2>(d_tile_cw, src, d_tw, layer, k_code, src_mask, batch_live, stream); break;
            case 1: err = launch_lm_ntt_pass<1>(d_tile_cw, src, d_tw, layer, k_code, src_mask, batch_live, stream); break;
            default: return (int)FLOCK_CUDA_ERR_INTERNAL;
        }
        FA_CK(err);
        layer += c;
    }
    return 0;
}

template <int K>
static cudaError_t launch_interleaved_smem_chunk(
    F128* d_data,
    const F128* d_tw,
    int layer,
    int log_d,
    int num_ntts,
    cudaStream_t stream)
{
    int lb = num_ntts, log_lb = 0;
    while ((1 << log_lb) < num_ntts) log_lb++;
    while (((size_t)(1 << K) * (size_t)lb * sizeof(F128) > (32u * 1024u)) && lb > 1) {
        lb >>= 1;
        log_lb--;
    }
    size_t smem = ((size_t)(1 << K) * (size_t)lb + (size_t)((1 << K) - 1)) * sizeof(F128);
    if (smem > (48u * 1024u)) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            fa_interleaved_ntt_smem_kernel<K>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (attr_err != cudaSuccess) return attr_err;
    }
    uint64_t tiles = (1ull << (log_d - K)) * (uint64_t)(num_ntts / lb);
    fa_interleaved_ntt_smem_kernel<K><<<(unsigned)tiles, 256, smem, stream>>>(
        d_data, d_tw, layer, log_d, num_ntts, log_lb);
    return cudaGetLastError();
}

static int launch_interleaved_ntt_inplace(
    F128* d_data,
    const F128* d_tw,
    const TwiddleTable& tt,
    int start_layer,
    int log_d,
    int num_ntts,
    cudaStream_t stream)
{
    int total = log_d - start_layer;
    if (total <= 0) return 0;
    int npass = (total + 6) / 7;
    int base = total / npass;
    int extra = total % npass;
    int layer = start_layer;
    for (int p = 0; p < npass; p++) {
        int c = base + (p < extra ? 1 : 0);
        if (c == 7) { FA_CK(launch_interleaved_smem_chunk<7>(d_data, d_tw, layer, log_d, num_ntts, stream)); }
        else if (c == 6) { FA_CK(launch_interleaved_smem_chunk<6>(d_data, d_tw, layer, log_d, num_ntts, stream)); }
        else if (c == 5) { FA_CK(launch_interleaved_smem_chunk<5>(d_data, d_tw, layer, log_d, num_ntts, stream)); }
        else if (c == 4) { FA_CK(launch_interleaved_smem_chunk<4>(d_data, d_tw, layer, log_d, num_ntts, stream)); }
        else if (c == 3) { FA_CK(launch_interleaved_smem_chunk<3>(d_data, d_tw, layer, log_d, num_ntts, stream)); }
        else {
            for (int j = 0; j < c; j++) {
                uint64_t half = 1ull << (log_d - (layer + j) - 1);
                uint64_t total_bf = (1ull << (layer + j)) * half * (uint64_t)num_ntts;
                uint64_t blocks = (total_bf + 255ull) / 256ull;
                fa_interleaved_ntt_layer_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
                    d_data, d_tw + tt.off[layer + j], layer + j, log_d, num_ntts);
                FA_CK(cudaGetLastError());
            }
        }
        layer += c;
    }
    return 0;
}

// ---- Public API Implementations --------------------------------------------

int fa_build_eq_device(
    F128* d_out,
    const F128* h_challenges,
    int d,
    cudaStream_t stream)
{
    if (d <= 0) {
        fa_write_one_kernel<<<1, 1, 0, stream>>>(d_out);
        FA_CK(cudaGetLastError());
        return 0;
    }
    if (d <= 8) {
        FaSmallChal12 sc{};
        for (int j = 0; j < d; j++) sc.c[j] = h_challenges[j];
        uint64_t n = 1ull << d;
        fa_build_eq_direct_byval_kernel<<<1, (unsigned)n, 0, stream>>>(sc, d, n, d_out);
        FA_CK(cudaGetLastError());
        return 0;
    }
    int d_init = (d <= 24) ? d : 24;
    FaSmallChal24 sc{};
    for (int j = 0; j < d_init; j++) sc.c[j] = h_challenges[j];
    int d_hi = d_init - 8;
    uint64_t n_hi = 1ull << d_hi;
    uint64_t grid = (n_hi + 7ull) / 8ull;
    fa_build_eq_split_byval_kernel<<<(unsigned)grid, 256, 0, stream>>>(sc, d_hi, n_hi, d_out);
    FA_CK(cudaGetLastError());
    for (int j = 24; j < d; j++) {
        F128 r = h_challenges[j];
        F128 opr{r.lo ^ 1ull, r.hi};
        uint64_t len = 1ull << j;
        uint64_t blocks = (len + 255ull) / 256ull;
        fa_double_eq_kernel<<<(unsigned)blocks, 256, 0, stream>>>(d_out, r, opr, len);
        FA_CK(cudaGetLastError());
    }
    return 0;
}

static int fa_build_eq_device_alloc(
    F128* d_out,
    const F128* h_challenges,
    int d,
    const FastAffineAlloc& /*alloc*/,
    cudaStream_t stream)
{
    return fa_build_eq_device(d_out, h_challenges, d, stream);
}

static int fa_dot_device(
    const F128* d_a,
    const F128* d_b,
    uint64_t n,
    F128& out,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    if (n == 0) {
        out = f128_zero();
        return 0;
    }
    uint64_t blocks = (n + 255ull) / 256ull;
    if (blocks > 2048ull) blocks = 2048ull;
    F128* d_partial = nullptr;
    F128* d_out = nullptr;
    FA_ALLOC(alloc, &d_partial, blocks * sizeof(F128));
    cudaError_t err = alloc.allocate((void**)&d_out, sizeof(F128));
    if (err != cudaSuccess) {
        alloc.free(d_partial);
        return (int)FLOCK_CUDA_ERR_OOM;
    }
    fa_dot_partial_kernel<<<(unsigned)blocks, 256, 0, stream>>>(d_a, d_b, n, d_partial);
    err = cudaGetLastError();
    if (err == cudaSuccess) {
        fa_dot_reduce_kernel<<<1, 256, 0, stream>>>(d_partial, (uint32_t)blocks, d_out);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(&out, d_out, sizeof(F128), cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    alloc.free(d_partial);
    alloc.free(d_out);
    FA_CK(err);
    FA_CK(sync_err);
    return 0;
}

int fa_blake3_merkle_tree(
    const uint8_t* d_data,
    uint8_t* d_tree,
    uint64_t num_leaves,
    size_t leaf_size,
    cudaStream_t stream)
{
    FA_CK(blake3_merkle::launch_merkle(d_data, d_tree, num_leaves, leaf_size, stream));
    return 0;
}

int fa_blake3_pow_grind(
    Blake3Challenger& ch,
    uint32_t bits,
    uint64_t& nonce_out,
    FastAffinePowState* pow_state,
    cudaStream_t stream)
{
    FastAffinePowState local_state;
    FastAffinePowState* ps = pow_state;
    if (!ps) ps = &local_state;
    // union_prove_ffi.cu pre-initializes ctx->pow_state once at context creation;
    // when pow_state == nullptr, local_state allocates 40 B transiently and frees before FA_CK(err).
    if (bits > 10u) {
        FA_CK(ps->init());
    }
    blake3_pow::Scratch sc{ps->d_state_words, ps->d_best};
    cudaError_t err = blake3_pow::grind_pow_device(ch, bits, nonce_out, sc, stream);
    if (!pow_state) local_state.free();
    FA_CK(err);
    return 0;
}

int fa_blake3_pow_grind_below(
    Blake3Challenger& ch,
    uint64_t target,
    uint64_t& nonce_out,
    FastAffinePowState* pow_state,
    cudaStream_t stream)
{
    FastAffinePowState local_state;
    FastAffinePowState* ps = pow_state;
    if (!ps) ps = &local_state;
    uint64_t expected = (target == 0) ? 0 : (UINT64_MAX / target);
    if (expected > 1024ull) {
        FA_CK(ps->init());
    }
    blake3_pow::Scratch sc{ps->d_state_words, ps->d_best};
    cudaError_t err = blake3_pow::grind_pow_below_device(ch, target, nonce_out, sc, stream);
    if (!pow_state) local_state.free();
    FA_CK(err);
    return 0;
}

int fa_blake3_pow_grind_and_sample_f128(
    Blake3Challenger& ch,
    uint32_t bits,
    uint64_t& nonce_out,
    F128& sample_out,
    FastAffinePowState* pow_state,
    cudaStream_t stream)
{
    int rc = fa_blake3_pow_grind(ch, bits, nonce_out, pow_state, stream);
    if (rc != 0) return rc;
    blake3_ch::ChF128 s = ch.sample_f128();
    sample_out = F128{s.lo, s.hi};
    return 0;
}

int fa_blake3_pow_grind_below_and_sample_f128(
    Blake3Challenger& ch,
    uint64_t target,
    uint64_t& nonce_out,
    F128& sample_out,
    FastAffinePowState* pow_state,
    cudaStream_t stream)
{
    int rc = fa_blake3_pow_grind_below(ch, target, nonce_out, pow_state, stream);
    if (rc != 0) return rc;
    blake3_ch::ChF128 s = ch.sample_f128();
    sample_out = F128{s.lo, s.hi};
    return 0;
}

int fa_blake3_pow_grind_and_sample_f128_vec(
    Blake3Challenger& ch,
    uint32_t bits,
    uint64_t& nonce_out,
    F128* out_vec,
    size_t n,
    FastAffinePowState* pow_state,
    cudaStream_t stream)
{
    int rc = fa_blake3_pow_grind(ch, bits, nonce_out, pow_state, stream);
    if (rc != 0) return rc;
    std::vector<blake3_ch::ChF128> tmp(n);
    ch.sample_f128_vec(tmp.data(), n);
    for (size_t i = 0; i < n; i++) out_vec[i] = F128{tmp[i].lo, tmp[i].hi};
    return 0;
}

int commit_lane_major_streaming(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t cap_depth,
    uint8_t* d_l0_tree,
    FastAffineL0CommitResult& out,
    const FastAffineAlloc& alloc,
    cudaStream_t stream,
    bool skip_dead_lanes,
    int live_lanes_hint,
    F128* d_out_lane_major_cw)
{
    if (!d_q || !d_l0_tree) return (int)FLOCK_CUDA_ERR_NULL_PTR;
    if (num_lanes == 0 || num_lanes > 64 || log_inv_rate < 1) {
        return (int)FLOCK_CUDA_ERR_INVALID_ARG;
    }
    uint32_t k_code = log_dim + log_inv_rate;
    if (cap_depth > k_code) return (int)FLOCK_CUDA_ERR_INVALID_ARG;

    uint64_t D = 1ull << log_dim;
    uint64_t n_leaves = 1ull << k_code;

    uint32_t live = num_lanes;
    if (live_lanes_hint > 0) {
        live = std::min<uint32_t>((uint32_t)live_lanes_hint, num_lanes);
    } else if (skip_dead_lanes) {
        int rc = detect_live_lanes_impl(d_q, D, num_lanes, live, alloc, stream);
        if (rc != 0) return rc;
    }

    // When `d_out_lane_major_cw` is provided, encode directly into the retained
    // lane-major buffer (zero transient tile allocation, always 8-lane absorb).
    // Otherwise size the transient tile dynamically from free VRAM.
    uint32_t tile_lanes = 8u;
    if (!d_out_lane_major_cw) {
        size_t vram_free = 0, vram_total = 0;
        if (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess) {
            size_t tile8_bytes = 8ull * (size_t)n_leaves * sizeof(F128);
            tile_lanes = (vram_free >= tile8_bytes + (4ull << 30)) ? 8u : 4u;
        } else {
            tile_lanes = 4u;
        }
    }

    uint32_t* d_cvs = reinterpret_cast<uint32_t*>(d_l0_tree);

    DevTwiddles tw;
    F128* d_tile_cw = nullptr;
    if (live > 0) {
        int rc = tw.init((int)k_code, alloc, stream);
        if (rc != 0) return rc;
        if (!d_out_lane_major_cw) {
            uint32_t max_batch = std::min<uint32_t>(live, tile_lanes);
            cudaError_t err = alloc.allocate(
                (void**)&d_tile_cw,
                (size_t)max_batch * (size_t)n_leaves * sizeof(F128));
            if (err != cudaSuccess) {
                tw.free(alloc);
                return (err == cudaErrorMemoryAllocation) ? (int)FLOCK_CUDA_ERR_OOM : (int)FLOCK_CUDA_ERR_CUDA;
            }
        }
    }

    uint32_t n_batches = (num_lanes + tile_lanes - 1u) / tile_lanes;
    int status = 0;
    for (uint32_t b = 0; b < n_batches; b++) {
        uint32_t l0 = b * tile_lanes;
        uint32_t l1 = std::min<uint32_t>(l0 + tile_lanes, num_lanes);
        uint32_t rem_lanes = l1 - l0;
        uint32_t batch_live = (live > l0) ? std::min<uint32_t>(live - l0, rem_lanes) : 0u;
        bool is_first = (b == 0);
        bool is_last = (b + 1 == n_batches);

        F128* batch_cw = d_out_lane_major_cw
                             ? (d_out_lane_major_cw + (uint64_t)l0 * n_leaves)
                             : d_tile_cw;
        if (batch_live > 0) {
            status = encode_lane_major_batch(
                d_q + (uint64_t)l0 * D, batch_cw, tw.d_tw,
                log_dim, log_inv_rate, batch_live, stream);
            if (status != 0) break;
        }

        const void* ptrs[8] = {nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr};
        for (uint32_t k = 0; k < batch_live; k++) {
            ptrs[k] = batch_cw + (uint64_t)k * n_leaves;
        }
        cudaError_t err = blake3_merkle::launch_absorb_lane_major_8(
            ptrs, (int)rem_lanes, is_first, is_last, d_cvs, n_leaves, stream);
        if (err != cudaSuccess) { status = (int)FLOCK_CUDA_ERR_CUDA; break; }
    }

    if (d_tile_cw) alloc.free(d_tile_cw);
    tw.free(alloc);
    if (status != 0) return status;

    FA_CK(blake3_merkle::launch_merkle_from_leaves(d_l0_tree, n_leaves, stream));

    uint64_t cap_nodes = 1ull << cap_depth;
    uint64_t cap_offset = (2ull * n_leaves - 2ull * cap_nodes) * 32ull;
    out.initial_cap.resize(cap_nodes * 32ull);
    out.n_leaves = n_leaves;
    out.cap_depth = cap_depth;
    out.live_lanes = live;
    FA_CK(cudaMemcpyAsync(out.initial_cap.data(), d_l0_tree + cap_offset,
                          cap_nodes * 32ull, cudaMemcpyDeviceToHost, stream));
    FA_CK(cudaStreamSynchronize(stream));
    return 0;
}

int commit_lane_major_streaming(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t cap_depth,
    uint8_t* d_l0_tree,
    FastAffineL0CommitResult& out,
    const FastAffineAlloc& alloc,
    cudaStream_t stream,
    bool skip_dead_lanes)
{
    return commit_lane_major_streaming(
        d_q, log_dim, log_inv_rate, num_lanes, cap_depth,
        d_l0_tree, out, alloc, stream, skip_dead_lanes, 0, nullptr);
}

int commit_lane_major_materialized(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t cap_depth,
    F128* d_out_codeword,
    uint8_t* d_l0_tree,
    FastAffineL0CommitResult& out,
    const FastAffineAlloc& alloc,
    cudaStream_t stream,
    bool skip_dead_lanes)
{
    if (!d_q || !d_out_codeword || !d_l0_tree) return (int)FLOCK_CUDA_ERR_NULL_PTR;
    if (num_lanes == 0 || log_inv_rate < 1) return (int)FLOCK_CUDA_ERR_INVALID_ARG;
    uint32_t k_code = log_dim + log_inv_rate;
    if (cap_depth > k_code) return (int)FLOCK_CUDA_ERR_INVALID_ARG;

    uint64_t D = 1ull << log_dim;
    uint64_t n_leaves = 1ull << k_code;

    uint32_t live = num_lanes;
    if (skip_dead_lanes) {
        int rc = detect_live_lanes_impl(d_q, D, num_lanes, live, alloc, stream);
        if (rc != 0) return rc;
    }

    FA_CK(cudaMemsetAsync(d_out_codeword, 0,
                          (size_t)n_leaves * (size_t)num_lanes * sizeof(F128), stream));
    if (live > 0) {
        DevTwiddles tw;
        int rc = tw.init((int)k_code, alloc, stream);
        if (rc != 0) return rc;
        uint32_t max_batch = std::min<uint32_t>(live, 4u);
        F128* d_tile_cw = nullptr;
        cudaError_t err = alloc.allocate(
            (void**)&d_tile_cw, (size_t)max_batch * (size_t)n_leaves * sizeof(F128));
        if (err != cudaSuccess) {
            tw.free(alloc);
            return (int)FLOCK_CUDA_ERR_OOM;
        }
        int status = 0;
        for (uint32_t l0 = 0; l0 < live; l0 += max_batch) {
            uint32_t batch_live = std::min<uint32_t>(live - l0, max_batch);
            status = encode_lane_major_batch(
                d_q + (uint64_t)l0 * D, d_tile_cw, tw.d_tw,
                log_dim, log_inv_rate, batch_live, stream);
            if (status != 0) break;
            uint64_t total = n_leaves * (uint64_t)batch_live;
            uint64_t blocks = (total + 255ull) / 256ull;
            fa_transpose_batch_to_soa_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
                d_tile_cw, d_out_codeword, n_leaves, l0, batch_live, num_lanes);
            err = cudaGetLastError();
            if (err != cudaSuccess) { status = (int)FLOCK_CUDA_ERR_CUDA; break; }
        }
        alloc.free(d_tile_cw);
        tw.free(alloc);
        if (status != 0) return status;
    }

    FA_CK(blake3_merkle::launch_merkle(
        reinterpret_cast<const uint8_t*>(d_out_codeword),
        d_l0_tree, n_leaves, (size_t)num_lanes * 16ull, stream));

    uint64_t cap_nodes = 1ull << cap_depth;
    uint64_t cap_offset = (2ull * n_leaves - 2ull * cap_nodes) * 32ull;
    out.initial_cap.resize(cap_nodes * 32ull);
    out.n_leaves = n_leaves;
    out.cap_depth = cap_depth;
    out.live_lanes = live;
    FA_CK(cudaMemcpyAsync(out.initial_cap.data(), d_l0_tree + cap_offset,
                          cap_nodes * 32ull, cudaMemcpyDeviceToHost, stream));
    FA_CK(cudaStreamSynchronize(stream));
    return 0;
}

template <int TOP_K>
static cudaError_t launch_pruned_top_dispatch(
    const F128* d_q_batch,
    const F128* d_tw,
    const uint64_t* d_active_b0s,
    const int32_t* d_leaf_map,
    uint32_t num_active_b0s,
    uint32_t num_active_leaves,
    int start_layer,
    uint64_t D,
    uint64_t sub_d,
    uint32_t batch_live,
    F128* d_leaf_buf,
    cudaStream_t stream)
{
    uint32_t R_TILE = (sub_d >= 4ull) ? 4u : (uint32_t)sub_d;
    uint64_t n_r_tiles = sub_d / (uint64_t)R_TILE;
    dim3 grid((unsigned)n_r_tiles, batch_live);
    fa_pruned_top_ntt_kernel<TOP_K><<<grid, 256, 0, stream>>>(
        d_q_batch, d_tw, d_active_b0s, d_leaf_map,
        num_active_b0s, num_active_leaves, start_layer, D, sub_d,
        batch_live, d_leaf_buf);
    return cudaGetLastError();
}

template <int K>
static cudaError_t launch_pruned_bottom_dispatch(
    const F128* d_cur,
    const F128* d_tw,
    const uint64_t* d_node_gbs,
    const int32_t* d_child_to_next,
    uint32_t num_nodes,
    uint32_t next_num_nodes,
    int layer,
    uint64_t cur_sub_d,
    uint64_t next_sub_d,
    uint32_t batch_live,
    F128* d_next,
    cudaStream_t stream)
{
    uint32_t R_TILE = (next_sub_d >= 8ull) ? 8u : (uint32_t)next_sub_d;
    uint64_t n_r_tiles = next_sub_d / (uint64_t)R_TILE;
    dim3 grid((unsigned)((uint64_t)num_nodes * n_r_tiles), batch_live);
    fa_pruned_bottom_ntt_kernel<K><<<grid, 256, 0, stream>>>(
        d_cur, d_tw, d_node_gbs, d_child_to_next,
        num_nodes, next_num_nodes, layer, cur_sub_d, next_sub_d,
        batch_live, d_next);
    return cudaGetLastError();
}

int eval_positions_from_lane_major_device(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t live_lanes,
    const uint64_t* queries,
    size_t num_queries,
    std::vector<F128>& out_rows_flat,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    out_rows_flat.assign(num_queries * (size_t)num_lanes, f128_zero());
    if (num_queries == 0 || num_lanes == 0) return 0;
    if (!d_q || !queries) return (int)FLOCK_CUDA_ERR_NULL_PTR;

    uint32_t k_code = log_dim + log_inv_rate;
    uint64_t D = 1ull << log_dim;
    uint64_t n_positions = 1ull << k_code;
    for (size_t i = 0; i < num_queries; i++) {
        if (queries[i] >= n_positions) return (int)FLOCK_CUDA_ERR_INVALID_ARG;
    }

    uint32_t live = (live_lanes == 0) ? num_lanes : std::min(live_lanes, num_lanes);
    if (live_lanes == 0) {
        int rc = detect_live_lanes_impl(d_q, D, num_lanes, live, alloc, stream);
        if (rc != 0) return rc;
    }
    if (live == 0) return 0;

    if (log_dim == 0) {
        std::vector<F128> vals(live);
        FA_CK(cudaMemcpyAsync(vals.data(), d_q, live * sizeof(F128), cudaMemcpyDeviceToHost, stream));
        FA_CK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < num_queries; i++) {
            for (uint32_t l = 0; l < live; l++) {
                out_rows_flat[i * num_lanes + l] = vals[l];
            }
        }
        return 0;
    }

    // Deduplicate & sort query positions while preserving original sample order.
    std::vector<std::pair<uint64_t, size_t>> order(num_queries);
    for (size_t i = 0; i < num_queries; i++) order[i] = {queries[i], i};
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    std::vector<uint64_t> unique_qs;
    std::vector<size_t> q_to_unique(num_queries);
    for (const auto& kv : order) {
        if (unique_qs.empty() || unique_qs.back() != kv.first) {
            unique_qs.push_back(kv.first);
        }
        q_to_unique[kv.second] = unique_qs.size() - 1;
    }
    size_t U = unique_qs.size();

    uint32_t top_k = std::min<uint32_t>(log_dim, 8u);
    uint64_t sub_d = 1ull << (log_dim - top_k);

    struct PrunedNodeMeta {
        uint64_t global_block;
        size_t u_lo;
        size_t u_hi;
    };
    std::vector<PrunedNodeMeta> leaves;
    {
        size_t cur = 0;
        while (cur < U) {
            uint64_t g = unique_qs[cur] / sub_d;
            uint64_t end_pos = (g + 1ull) * sub_d;
            size_t cnt = 0;
            while (cur + cnt < U && unique_qs[cur + cnt] < end_pos) cnt++;
            leaves.push_back(PrunedNodeMeta{g, cur, cur + cnt});
            cur += cnt;
        }
    }
    uint32_t U_leaves = (uint32_t)leaves.size();

    // Group active leaves by top-level replica b0 = global_block >> top_k.
    std::vector<uint64_t> active_b0s;
    uint32_t top_tile = 1u << top_k;
    std::vector<int32_t> leaf_map;
    {
        uint64_t cur_b0 = UINT64_MAX;
        for (uint32_t li = 0; li < U_leaves; li++) {
            uint64_t g = leaves[li].global_block;
            uint64_t b0 = g >> top_k;
            uint32_t loc = (uint32_t)(g & (uint64_t)(top_tile - 1u));
            if (b0 != cur_b0) {
                cur_b0 = b0;
                active_b0s.push_back(b0);
                leaf_map.resize(leaf_map.size() + top_tile, -1);
            }
            leaf_map[(active_b0s.size() - 1) * top_tile + loc] = (int32_t)li;
        }
    }

    // Precompute bottom pruned schedule & metadata once across all lane batches.
    struct BottomPassMeta {
        int layer;
        int K;
        uint32_t num_nodes;
        uint32_t next_num_nodes;
        uint64_t cur_sub_d;
        uint64_t next_sub_d;
        std::vector<uint64_t> node_gbs;
        std::vector<int32_t> child_to_next;
    };
    std::vector<BottomPassMeta> bottom_passes;
    {
        std::vector<PrunedNodeMeta> cur_nodes = leaves;
        int layer = (int)(log_inv_rate + top_k);
        int rem = (int)log_dim - (int)top_k;
        uint64_t cur_sd = sub_d;
        if (rem > 0) {
            int npass = (rem + 5) / 6;
            int base = rem / npass;
            int extra = rem % npass;
            for (int p = 0; p < npass; p++) {
                int K = base + (p < extra ? 1 : 0);
                int child_cnt = 1 << K;
                uint64_t next_sd = cur_sd >> K;
                BottomPassMeta pm;
                pm.layer = layer;
                pm.K = K;
                pm.num_nodes = (uint32_t)cur_nodes.size();
                pm.cur_sub_d = cur_sd;
                pm.next_sub_d = next_sd;
                pm.node_gbs.resize(cur_nodes.size());
                pm.child_to_next.assign(cur_nodes.size() * (size_t)child_cnt, -1);

                std::vector<PrunedNodeMeta> next_nodes;
                for (size_t ni = 0; ni < cur_nodes.size(); ni++) {
                    const auto& nd = cur_nodes[ni];
                    pm.node_gbs[ni] = nd.global_block;
                    uint64_t base_pos = nd.global_block * cur_sd;
                    size_t pos_cur = nd.u_lo;
                    for (int c = 0; c < child_cnt && pos_cur < nd.u_hi; c++) {
                        uint64_t c_end = base_pos + (uint64_t)(c + 1) * next_sd;
                        size_t cnt = 0;
                        while (pos_cur + cnt < nd.u_hi && unique_qs[pos_cur + cnt] < c_end) cnt++;
                        if (cnt > 0) {
                            pm.child_to_next[ni * (size_t)child_cnt + (size_t)c] = (int32_t)next_nodes.size();
                            next_nodes.push_back(PrunedNodeMeta{
                                (nd.global_block << K) + (uint64_t)c, pos_cur, pos_cur + cnt});
                            pos_cur += cnt;
                        }
                    }
                }
                pm.next_num_nodes = (uint32_t)next_nodes.size();
                bottom_passes.push_back(std::move(pm));
                cur_nodes = std::move(next_nodes);
                layer += K;
                cur_sd = next_sd;
            }
        }
    }

    DevTwiddles tw;
    int rc = tw.init((int)k_code, alloc, stream);
    if (rc != 0) return rc;

    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    size_t per_lane_elems = (size_t)U_leaves * (size_t)sub_d +
        (bottom_passes.empty()
             ? 0
             : (size_t)bottom_passes[0].next_num_nodes * (size_t)bottom_passes[0].next_sub_d);
    size_t per_lane_bytes = per_lane_elems * sizeof(F128);
    size_t tier_cap = (vram_total >= (48ull << 30)) ? (16ull << 30) : (8ull << 30);
    size_t budget = (vram_free > 0) ? std::min<size_t>(tier_cap, (vram_free * 3u) / 5u) : tier_cap;
    uint32_t fit_lanes = (per_lane_bytes > 0)
                             ? (uint32_t)std::max<size_t>(4u, budget / per_lane_bytes)
                             : 64u;
    uint32_t batch_cap = std::min<uint32_t>(live, std::min<uint32_t>(64u, fit_lanes));
    size_t buf_a_elems = (size_t)batch_cap * (size_t)U_leaves * (size_t)sub_d;
    size_t buf_b_elems = bottom_passes.empty()
                             ? 0
                             : (size_t)batch_cap * (size_t)bottom_passes[0].next_num_nodes *
                                   (size_t)bottom_passes[0].next_sub_d;

    F128 *d_buf_a = nullptr, *d_buf_b = nullptr;
    uint64_t* d_active_b0s = nullptr;
    int32_t* d_leaf_map = nullptr;
    uint64_t* d_bot_gbs = nullptr;
    int32_t* d_bot_cmap = nullptr;

    auto cleanup = [&]() {
        if (d_bot_cmap) alloc.free(d_bot_cmap);
        if (d_bot_gbs) alloc.free(d_bot_gbs);
        if (d_leaf_map) alloc.free(d_leaf_map);
        if (d_active_b0s) alloc.free(d_active_b0s);
        if (d_buf_b) alloc.free(d_buf_b);
        if (d_buf_a) alloc.free(d_buf_a);
        tw.free(alloc);
    };

    if (alloc.allocate((void**)&d_buf_a, buf_a_elems * sizeof(F128)) != cudaSuccess ||
        (buf_b_elems > 0 && alloc.allocate((void**)&d_buf_b, buf_b_elems * sizeof(F128)) != cudaSuccess) ||
        alloc.allocate((void**)&d_active_b0s, active_b0s.size() * sizeof(uint64_t)) != cudaSuccess ||
        alloc.allocate((void**)&d_leaf_map, leaf_map.size() * sizeof(int32_t)) != cudaSuccess) {
        cleanup();
        return (int)FLOCK_CUDA_ERR_OOM;
    }

    size_t max_gbs = 0, max_cmap = 0;
    for (const auto& pm : bottom_passes) {
        max_gbs = std::max(max_gbs, pm.node_gbs.size());
        max_cmap = std::max(max_cmap, pm.child_to_next.size());
    }
    if (max_gbs > 0) {
        if (alloc.allocate((void**)&d_bot_gbs, max_gbs * sizeof(uint64_t)) != cudaSuccess ||
            alloc.allocate((void**)&d_bot_cmap, max_cmap * sizeof(int32_t)) != cudaSuccess) {
            cleanup();
            return (int)FLOCK_CUDA_ERR_OOM;
        }
    }

    if (cudaMemcpyAsync(d_active_b0s, active_b0s.data(),
                        active_b0s.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_leaf_map, leaf_map.data(),
                        leaf_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup();
        return (int)FLOCK_CUDA_ERR_CUDA;
    }

    std::vector<F128> unique_rows(U * (size_t)num_lanes, f128_zero());
    std::vector<F128> h_batch_rows((size_t)batch_cap * U);

    for (uint32_t l0 = 0; l0 < live; l0 += batch_cap) {
        uint32_t batch_live = std::min<uint32_t>(live - l0, batch_cap);
        const F128* d_q_batch = d_q + (uint64_t)l0 * D;
        cudaError_t err = cudaSuccess;
        switch (top_k) {
            case 8: err = launch_pruned_top_dispatch<8>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 7: err = launch_pruned_top_dispatch<7>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 6: err = launch_pruned_top_dispatch<6>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 5: err = launch_pruned_top_dispatch<5>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 4: err = launch_pruned_top_dispatch<4>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 3: err = launch_pruned_top_dispatch<3>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 2: err = launch_pruned_top_dispatch<2>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            case 1: err = launch_pruned_top_dispatch<1>(d_q_batch, tw.d_tw, d_active_b0s, d_leaf_map, (uint32_t)active_b0s.size(), U_leaves, (int)log_inv_rate, D, sub_d, batch_live, d_buf_a, stream); break;
            default: cleanup(); return (int)FLOCK_CUDA_ERR_INTERNAL;
        }
        if (err != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }

        F128* d_cur = d_buf_a;
        F128* d_nxt = d_buf_b;
        for (const auto& pm : bottom_passes) {
            if (cudaMemcpyAsync(d_bot_gbs, pm.node_gbs.data(),
                                pm.node_gbs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(d_bot_cmap, pm.child_to_next.data(),
                                pm.child_to_next.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                cleanup();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
            switch (pm.K) {
                case 6: err = launch_pruned_bottom_dispatch<6>(d_cur, tw.d_tw, d_bot_gbs, d_bot_cmap, pm.num_nodes, pm.next_num_nodes, pm.layer, pm.cur_sub_d, pm.next_sub_d, batch_live, d_nxt, stream); break;
                case 5: err = launch_pruned_bottom_dispatch<5>(d_cur, tw.d_tw, d_bot_gbs, d_bot_cmap, pm.num_nodes, pm.next_num_nodes, pm.layer, pm.cur_sub_d, pm.next_sub_d, batch_live, d_nxt, stream); break;
                case 4: err = launch_pruned_bottom_dispatch<4>(d_cur, tw.d_tw, d_bot_gbs, d_bot_cmap, pm.num_nodes, pm.next_num_nodes, pm.layer, pm.cur_sub_d, pm.next_sub_d, batch_live, d_nxt, stream); break;
                case 3: err = launch_pruned_bottom_dispatch<3>(d_cur, tw.d_tw, d_bot_gbs, d_bot_cmap, pm.num_nodes, pm.next_num_nodes, pm.layer, pm.cur_sub_d, pm.next_sub_d, batch_live, d_nxt, stream); break;
                case 2: err = launch_pruned_bottom_dispatch<2>(d_cur, tw.d_tw, d_bot_gbs, d_bot_cmap, pm.num_nodes, pm.next_num_nodes, pm.layer, pm.cur_sub_d, pm.next_sub_d, batch_live, d_nxt, stream); break;
                case 1: err = launch_pruned_bottom_dispatch<1>(d_cur, tw.d_tw, d_bot_gbs, d_bot_cmap, pm.num_nodes, pm.next_num_nodes, pm.layer, pm.cur_sub_d, pm.next_sub_d, batch_live, d_nxt, stream); break;
                default: cleanup(); return (int)FLOCK_CUDA_ERR_INTERNAL;
            }
            if (err != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }
            std::swap(d_cur, d_nxt);
        }

        if (cudaMemcpyAsync(h_batch_rows.data(), d_cur,
                            (size_t)batch_live * U * sizeof(F128),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            cleanup();
            return (int)FLOCK_CUDA_ERR_CUDA;
        }
        for (uint32_t k = 0; k < batch_live; k++) {
            for (size_t ui = 0; ui < U; ui++) {
                unique_rows[ui * (size_t)num_lanes + (size_t)(l0 + k)] =
                    h_batch_rows[(size_t)k * U + ui];
            }
        }
    }

    cleanup();

    for (size_t qi = 0; qi < num_queries; qi++) {
        size_t ui = q_to_unique[qi];
        memcpy(&out_rows_flat[qi * (size_t)num_lanes],
               &unique_rows[ui * (size_t)num_lanes],
               (size_t)num_lanes * sizeof(F128));
    }
    return 0;
}

int gather_codeword_rows_device(
    const F128* d_codeword,
    uint32_t row_len,
    const uint64_t* queries,
    size_t num_queries,
    std::vector<F128>& out_rows_flat,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    out_rows_flat.resize(num_queries * (size_t)row_len);
    if (num_queries == 0 || row_len == 0) return 0;
    uint64_t* d_q = nullptr;
    F128* d_out = nullptr;
    FA_ALLOC(alloc, &d_q, num_queries * sizeof(uint64_t));
    if (alloc.allocate((void**)&d_out, out_rows_flat.size() * sizeof(F128)) != cudaSuccess) {
        alloc.free(d_q);
        return (int)FLOCK_CUDA_ERR_OOM;
    }
    cudaError_t err = cudaMemcpyAsync(d_q, queries, num_queries * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        uint64_t total = (uint64_t)num_queries * (uint64_t)row_len;
        uint64_t blocks = (total + 255ull) / 256ull;
        fa_gather_rows_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
            d_codeword, d_q, (uint32_t)num_queries, row_len, d_out);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(out_rows_flat.data(), d_out,
                              out_rows_flat.size() * sizeof(F128),
                              cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    alloc.free(d_q);
    alloc.free(d_out);
    FA_CK(err);
    FA_CK(sync_err);
    return 0;
}

int gather_lane_major_codeword_rows_device(
    const F128* d_codeword_lane_major,
    uint64_t n_leaves,
    uint32_t live_lanes,
    uint32_t row_len,
    const uint64_t* queries,
    size_t num_queries,
    std::vector<F128>& out_rows_flat,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    out_rows_flat.resize(num_queries * (size_t)row_len);
    if (num_queries == 0 || row_len == 0) return 0;
    if (live_lanes == 0) {
        std::fill(out_rows_flat.begin(), out_rows_flat.end(), f128_zero());
        return 0;
    }
    uint64_t* d_q = nullptr;
    F128* d_out = nullptr;
    FA_ALLOC(alloc, &d_q, num_queries * sizeof(uint64_t));
    if (alloc.allocate((void**)&d_out, out_rows_flat.size() * sizeof(F128)) != cudaSuccess) {
        alloc.free(d_q);
        return (int)FLOCK_CUDA_ERR_OOM;
    }
    cudaError_t err = cudaMemcpyAsync(d_q, queries, num_queries * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        uint64_t total = (uint64_t)num_queries * (uint64_t)row_len;
        uint64_t blocks = (total + 255ull) / 256ull;
        fa_gather_lane_major_rows_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
            d_codeword_lane_major, n_leaves, live_lanes, row_len, d_q, (uint32_t)num_queries, d_out);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(out_rows_flat.data(), d_out,
                              out_rows_flat.size() * sizeof(F128),
                              cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    alloc.free(d_q);
    alloc.free(d_out);
    FA_CK(err);
    FA_CK(sync_err);
    return 0;
}

int extract_capped_merkle_paths_device(
    const uint8_t* d_tree,
    uint64_t num_leaves,
    const uint64_t* queries,
    size_t num_queries,
    uint32_t cap_depth,
    std::vector<uint8_t>& out_paths_flat,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    std::vector<size_t> q_sz(queries, queries + num_queries);
    std::vector<size_t> idxs = merkle_capped_path_indices((size_t)num_leaves, q_sz, cap_depth);
    out_paths_flat.resize(idxs.size() * 32ull);
    if (idxs.empty()) return 0;

    std::vector<uint64_t> h_idx(idxs.begin(), idxs.end());
    uint64_t* d_idx = nullptr;
    uint8_t* d_out = nullptr;
    FA_ALLOC(alloc, &d_idx, h_idx.size() * sizeof(uint64_t));
    if (alloc.allocate((void**)&d_out, out_paths_flat.size()) != cudaSuccess) {
        alloc.free(d_idx);
        return (int)FLOCK_CUDA_ERR_OOM;
    }
    cudaError_t err = cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        uint64_t blocks = (h_idx.size() + 127ull) / 128ull;
        fa_gather_tree_nodes_kernel<<<(unsigned)blocks, 128, 0, stream>>>(
            d_tree, d_idx, h_idx.size(), d_out);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(out_paths_flat.data(), d_out, out_paths_flat.size(),
                              cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    alloc.free(d_idx);
    alloc.free(d_out);
    FA_CK(err);
    FA_CK(sync_err);
    return 0;
}

int compute_lane_statistics_device(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t num_lanes,
    uint32_t live_lanes,
    const F128* col_point,
    uint32_t max_s,
    std::vector<F128>& out_stats,
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    uint32_t stride_s = max_s + 1u;
    out_stats.assign((size_t)num_lanes * (size_t)stride_s, f128_zero());
    if (num_lanes == 0) return 0;
    uint32_t live = (live_lanes == 0) ? num_lanes : std::min(live_lanes, num_lanes);
    uint64_t D = 1ull << log_dim;
    if (live_lanes == 0) {
        int rc = detect_live_lanes_impl(d_q, D, num_lanes, live, alloc, stream);
        if (rc != 0) return rc;
    }
    if (live == 0) return 0;

    std::vector<F128> p = carry_products_host(log_dim + max_s + 2);
    uint32_t min_low = std::max<uint32_t>(10u, ceil_log2_u64(std::max<uint32_t>(max_s, 1u)) + 1u);
    uint32_t low = std::min(log_dim, min_low);
    uint32_t blk = 1u << low;
    uint64_t n_h = 1ull << (log_dim - low);

    // 1. Fold top (log_dim - low) bits on GPU: d_v[lane * blk + idx].
    uint32_t n_levels = (low < log_dim) ? (log_dim - low) : 0u;
    F128* d_v = nullptr;
    F128* d_eq_top = nullptr;
    F128* d_eq_levels = nullptr;
    F128* d_win_all = nullptr;
    FA_ALLOC(alloc, &d_v, (size_t)live * (size_t)blk * sizeof(F128));
    if (alloc.allocate((void**)&d_eq_top, (size_t)n_h * sizeof(F128)) != cudaSuccess) {
        alloc.free(d_v);
        return (int)FLOCK_CUDA_ERR_OOM;
    }
    if (max_s > 0 && n_levels > 0) {
        if (alloc.allocate((void**)&d_eq_levels, (size_t)n_h * sizeof(F128)) != cudaSuccess ||
            alloc.allocate((void**)&d_win_all,
                           (size_t)n_levels * (size_t)live * (size_t)max_s * sizeof(F128)) != cudaSuccess) {
            if (d_eq_levels) alloc.free(d_eq_levels);
            alloc.free(d_eq_top);
            alloc.free(d_v);
            return (int)FLOCK_CUDA_ERR_OOM;
        }
    }

    auto cleanup = [&]() {
        if (d_win_all) alloc.free(d_win_all);
        if (d_eq_levels) alloc.free(d_eq_levels);
        if (d_eq_top) alloc.free(d_eq_top);
        if (d_v) alloc.free(d_v);
    };

    int rc = fa_build_eq_device_alloc(
        d_eq_top, col_point + low, (int)(log_dim - low), alloc, stream);
    if (rc != 0) { cleanup(); return rc; }

    {
        uint32_t tpb = std::min(blk, 256u);
        uint32_t bx = (blk + tpb - 1u) / tpb;
        uint32_t base_blocks = std::max(1u, bx * live);
        uint32_t split_h = 1u;
        if (n_h >= 64ull) {
            uint32_t want = (4096u + base_blocks - 1u) / base_blocks;
            uint32_t max_by_nh = (uint32_t)std::min<uint64_t>(64ull, n_h / 32ull);
            split_h = std::max(1u, std::min(want, max_by_nh));
        }
        if (split_h > 1u) {
            if (cudaMemsetAsync(d_v, 0, (size_t)live * (size_t)blk * sizeof(F128), stream) != cudaSuccess) {
                cleanup();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
        }
        fa_lane_stats_fold_top_kernel<<<dim3(bx, live, split_h), tpb, 0, stream>>>(
            d_q, d_eq_top, D, blk, n_h, live, d_v);
        if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }
    }

    std::vector<F128> h_v((size_t)live * (size_t)blk);
    if (cudaMemcpyAsync(h_v.data(), d_v, h_v.size() * sizeof(F128),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        cleanup();
        return (int)FLOCK_CUDA_ERR_CUDA;
    }

    // 2. Collect ALL split_correction windows for b in [low, log_dim - 1] in 1 fused launch.
    std::vector<F128> h_win_all;
    if (max_s > 0 && n_levels > 0) {
        if (n_h <= 16384ull) {
            fa_build_eq_levels_1block_kernel<<<1, 256, 0, stream>>>(d_eq_top, d_eq_levels, n_h);
            if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }
        } else {
            uint64_t half = n_h >> 1;
            fa_xor_pairs_kernel<<<(unsigned)((half + 255ull) / 256ull), 256, 0, stream>>>(
                d_eq_top, d_eq_levels + half, half);
            if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }
            for (uint64_t base = half >> 1; base >= 1ull; base >>= 1) {
                fa_xor_pairs_kernel<<<(unsigned)((base + 255ull) / 256ull), 256, 0, stream>>>(
                    d_eq_levels + (base << 1), d_eq_levels + base, base);
                if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }
            }
        }

        size_t win_elems = (size_t)n_levels * (size_t)live * (size_t)max_s;
        if (cudaMemsetAsync(d_win_all, 0, win_elems * sizeof(F128), stream) != cudaSuccess) {
            cleanup();
            return (int)FLOCK_CUDA_ERR_CUDA;
        }
        uint32_t G = 1u;
        while (G < max_s && G < 32u) G <<= 1;
        uint64_t chunk_items = (n_h >= 2048ull) ? 128ull : 64ull;
        uint64_t n_chunks = (n_h + chunk_items - 1ull) / chunk_items;
        fa_lane_stats_split_win_fused_kernel<<<dim3((unsigned)n_chunks, live), 256, 0, stream>>>(
            d_q, d_eq_levels, D, log_dim, low, max_s, G, n_h, chunk_items, live, d_win_all);
        if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }

        h_win_all.resize(win_elems);
        if (cudaMemcpyAsync(h_win_all.data(), d_win_all, win_elems * sizeof(F128),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            cleanup();
            return (int)FLOCK_CUDA_ERR_CUDA;
        }

        for (int b = (int)log_dim - 1; b >= (int)low; b--) {
            size_t lvl = (size_t)(b - (int)low);
            const F128* lvl_base = h_win_all.data() + lvl * (size_t)live * (size_t)max_s;
            for (uint32_t lane = 0; lane < live; lane++) {
                std::vector<F128> lane_out(max_s + 1, f128_zero());
                std::vector<F128> win_vec(
                    lvl_base + (size_t)lane * max_s,
                    lvl_base + (size_t)(lane + 1) * max_s);
                split_correction_host(std::move(win_vec), (size_t)b, col_point, p, lane_out);
                for (uint32_t s = 0; s <= max_s; s++) {
                    out_stats[(size_t)lane * stride_s + s] =
                        f128_add_hd(out_stats[(size_t)lane * stride_s + s], lane_out[s]);
                }
            }
        }
    } else {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cleanup();
            return (int)FLOCK_CUDA_ERR_CUDA;
        }
    }

    cleanup();

    // 3. Finish low-bit tail on host for each live lane.
    for (uint32_t lane = 0; lane < live; lane++) {
        std::vector<F128> tail = shifted_eq_functionals_host(
            h_v.data() + (size_t)lane * blk, low, col_point, max_s, p);
        for (uint32_t s = 0; s <= max_s; s++) {
            out_stats[(size_t)lane * stride_s + s] =
                f128_add_hd(out_stats[(size_t)lane * stride_s + s], tail[s]);
        }
    }
    return 0;
}

// ---- Materialize Folded L0 Lanes on GPU ------------------------------------

static int materialize_lanes_device(
    const F128* d_q,
    uint64_t d,
    uint32_t log_dim,
    uint32_t num_lanes,
    uint32_t k0,
    const std::vector<std::pair<F128, F128>>& gammas,
    const std::vector<F128>& p,
    F128* d_f_out, // length d + k0
    const FastAffineAlloc& alloc,
    cudaStream_t stream)
{
    uint32_t rounds = (uint32_t)gammas.size();
    assert(rounds == k0);

    // Small-dimension fallback (d < 64) on host: exact sequential folds.
    if (d < 64ull || num_lanes > 64u || rounds >= 8u) {
        std::vector<F128> h_q((size_t)num_lanes * (size_t)d);
        FA_CK(cudaMemcpyAsync(h_q.data(), d_q, h_q.size() * sizeof(F128),
                              cudaMemcpyDeviceToHost, stream));
        FA_CK(cudaStreamSynchronize(stream));
        uint32_t full_lanes = 1u << k0;
        std::vector<std::vector<F128>> rows(full_lanes, std::vector<F128>((size_t)d, f128_zero()));
        for (uint32_t i = 0; i < num_lanes; i++) {
            memcpy(rows[i].data(), h_q.data() + (size_t)i * (size_t)d, (size_t)d * sizeof(F128));
        }
        for (const auto& ab : gammas) {
            std::vector<std::vector<F128>> next_rows;
            next_rows.reserve(rows.size() / 2);
            for (size_t m = 0; m < rows.size() / 2; m++) {
                const auto& a = rows[2 * m];
                const auto& b = rows[2 * m + 1];
                size_t len = a.size();
                std::vector<F128> r(len + 1);
                for (size_t q = 0; q <= len; q++) {
                    F128 base = (q < len) ? f128_add_hd(a[q], fa_mul_host(ab.first, b[q])) : f128_zero();
                    F128 tv = t_at_host([&](size_t idx) { return b[idx]; }, len, q, p);
                    r[q] = f128_add_hd(base, fa_mul_host(ab.second, tv));
                }
                next_rows.push_back(std::move(r));
            }
            rows = std::move(next_rows);
        }
        rows[0].resize((size_t)d + k0, f128_zero());
        FA_CK(cudaMemcpyAsync(d_f_out, rows[0].data(), ((size_t)d + k0) * sizeof(F128),
                              cudaMemcpyHostToDevice, stream));
        FA_CK(cudaStreamSynchronize(stream));
        return 0;
    }

    constexpr uint32_t COLS = 32u;
    uint64_t chunks = d / (uint64_t)COLS;

    std::vector<DevRoundCoefs> h_rc(rounds);
    for (uint32_t j = 0; j < rounds; j++) {
        h_rc[j].alpha = gammas[j].first;
        h_rc[j].beta = gammas[j].second;
        h_rc[j].alpha_beta = f128_add_hd(gammas[j].first, gammas[j].second);
        for (size_t z = 0; z < 64 && z < p.size(); z++) {
            h_rc[j].beta_p[z] = fa_mul_host(gammas[j].second, p[z]);
        }
    }

    std::vector<uint32_t> counts(rounds + 1);
    std::vector<uint32_t> tail_offs(rounds);
    uint32_t cur_n = num_lanes;
    uint32_t total_tail_lanes = 0;
    for (uint32_t j = 0; j < rounds; j++) {
        counts[j] = cur_n;
        tail_offs[j] = total_tail_lanes;
        total_tail_lanes += cur_n;
        cur_n = (cur_n + 1u) >> 1;
    }
    counts[rounds] = cur_n;

    DevRoundCoefs* d_rc = nullptr;
    uint32_t *d_counts = nullptr, *d_tail_offs = nullptr;
    F128* d_tails = nullptr;

    auto cleanup = [&]() {
        if (d_tails) alloc.free(d_tails);
        if (d_tail_offs) alloc.free(d_tail_offs);
        if (d_counts) alloc.free(d_counts);
        if (d_rc) alloc.free(d_rc);
    };

    if (alloc.allocate((void**)&d_rc, rounds * sizeof(DevRoundCoefs)) != cudaSuccess ||
        alloc.allocate((void**)&d_counts, (rounds + 1) * sizeof(uint32_t)) != cudaSuccess ||
        alloc.allocate((void**)&d_tail_offs, rounds * sizeof(uint32_t)) != cudaSuccess ||
        alloc.allocate((void**)&d_tails, (size_t)chunks * (size_t)total_tail_lanes * sizeof(F128)) != cudaSuccess) {
        cleanup();
        return (int)FLOCK_CUDA_ERR_OOM;
    }

    if (cudaMemcpyAsync(d_rc, h_rc.data(), rounds * sizeof(DevRoundCoefs), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_counts, counts.data(), (rounds + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_tail_offs, tail_offs.data(), rounds * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup();
        return (int)FLOCK_CUDA_ERR_CUDA;
    }

    fa_materialize_tails_kernel<<<(unsigned)chunks, 256, 0, stream>>>(
        d_q, d, COLS, num_lanes, rounds, d_rc, d_counts, d_tail_offs, total_tail_lanes, d_tails);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }

    fa_materialize_chunks_kernel<<<(unsigned)chunks, 256, 0, stream>>>(
        d_q, d, rounds, d_rc, d_counts, d_tail_offs, total_tail_lanes, d_tails, d_f_out);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return (int)FLOCK_CUDA_ERR_CUDA; }

    // Fetch last chunk's tails to compute the k0 overflow coefficients on host.
    std::vector<F128> last_tails(total_tail_lanes);
    if (cudaMemcpyAsync(last_tails.data(),
                        d_tails + (chunks - 1ull) * (uint64_t)total_tail_lanes,
                        (size_t)total_tail_lanes * sizeof(F128),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        cleanup();
        return (int)FLOCK_CUDA_ERR_CUDA;
    }
    cleanup();

    std::vector<std::vector<F128>> ov(num_lanes);
    for (uint32_t j = 0; j < rounds; j++) {
        uint64_t len = d + (uint64_t)j;
        uint32_t next_cnt = (counts[j] + 1u) >> 1;
        std::vector<std::vector<F128>> next_ov(next_cnt);
        auto at = [&](uint32_t lane_i, uint64_t q) -> F128 {
            if (q == d - 1ull) return last_tails[tail_offs[j] + lane_i];
            size_t idx = (size_t)(q - d);
            return (idx < ov[lane_i].size()) ? ov[lane_i][idx] : f128_zero();
        };
        for (uint32_t m = 0; m < next_cnt; m++) {
            uint32_t x0 = 2u * m;
            uint32_t x1 = 2u * m + 1u;
            std::vector<F128> row_ov;
            row_ov.reserve((size_t)(len - d + 1ull));
            for (uint64_t pos = d; pos <= len; pos++) {
                F128 v0 = (pos < len) ? at(x0, pos) : f128_zero();
                if (x1 >= counts[j]) {
                    row_ov.push_back(v0);
                } else {
                    F128 v1 = (pos < len) ? at(x1, pos) : f128_zero();
                    F128 tv = t_at_host([&](size_t q) { return at(x1, (uint64_t)q); }, (size_t)len, (size_t)pos, p);
                    F128 val = f128_add_hd(v0, f128_add_hd(fa_mul_host(gammas[j].first, v1), fa_mul_host(gammas[j].second, tv)));
                    row_ov.push_back(val);
                }
            }
            next_ov[m] = std::move(row_ov);
        }
        ov = std::move(next_ov);
    }
    ov[0].resize(k0, f128_zero());
    FA_CK(cudaMemcpyAsync(d_f_out + d, ov[0].data(), (size_t)k0 * sizeof(F128),
                          cudaMemcpyHostToDevice, stream));
    FA_CK(cudaStreamSynchronize(stream));
    return 0;
}

// ---- Recursive prove_affine_l0 Implementation ------------------------------

int prove_affine_l0(
    const FlockPcsConfig& cfg,
    Blake3Challenger& challenger,
    const F128* d_q,
    const uint8_t* d_l0_tree,
    const F128* point,
    F128 gamma,
    F128 target,
    const F128* seeded_stats,
    FastAffineProof& out_proof,
    const FastAffineAlloc& alloc,
    FastAffinePowState* pow_state,
    cudaStream_t stream,
    const F128* d_l0_codeword,
    uint32_t live_lanes_hint,
    bool l0_codeword_lane_major)
{
    if (!d_q || !d_l0_tree || !point) return (int)FLOCK_CUDA_ERR_NULL_PTR;

    uint32_t k0 = cfg.initial_k;
    uint32_t c0 = cfg.initial_log_msg_cols;
    uint32_t log_n = k0 + c0;
    uint32_t r = cfg.recursive_steps;
    if (r == 0 || r + 1 > FLOCK_MAX_LADDERS || cfg.merkle_hash != FLOCK_HASH_BLAKE3) {
        return (int)FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
    }

    uint32_t lanes_0 = (cfg.num_lanes == 0) ? (1u << k0) : cfg.num_lanes;
    if (lanes_0 == 0 || lanes_0 > (1u << k0)) return (int)FLOCK_CUDA_ERR_INVALID_ARG;

    std::vector<std::pair<uint32_t, uint32_t>> shapes(r + 1);
    shapes[0] = {k0, c0};
    for (uint32_t i = 0; i < r; i++) {
        uint32_t k_i = cfg.recursive_ks[i];
        uint32_t c_prev = shapes[i].second;
        if (k_i == 0 || c_prev <= k_i || k_i > (1u << (c_prev - k_i))) {
            return (int)FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
        }
        shapes[i + 1] = {k_i, c_prev - k_i};
        if (cfg.recursive_log_msg_cols[i] != shapes[i + 1].second) {
            return (int)FLOCK_CUDA_ERR_INVALID_ARG;
        }
    }

    // Extract stratified depths & cap depths per level.
    std::vector<std::vector<uint32_t>> strat_depths(r + 1);
    std::vector<uint32_t> cap_depths(r + 1);
    for (uint32_t li = 0; li <= r; li++) {
        uint32_t blk_log = shapes[li].second + cfg.log_inv_rates[li];
        if (cfg.stratified[li].num_summands > 0 && cfg.stratified[li].log_block_len == blk_log) {
            strat_depths[li].assign(
                cfg.stratified[li].summand_depths,
                cfg.stratified[li].summand_depths + cfg.stratified[li].num_summands);
        } else {
            strat_depths[li] = level_schedule_decompose(cfg.queries[li], blk_log);
        }
        cap_depths[li] = blake3_ch::stratified_cap_depth(strat_depths[li]);
    }

    FastAffinePowState local_pow;
    FastAffinePowState* ps = pow_state ? pow_state : &local_pow;

    // 1. Transcript binding: label, target, initial_cap.
    static const char LABEL[] = "flock-ligerito-affine-f128-v0";
    challenger.observe_label(LABEL);
    challenger.observe_f128(blake3_ch::ChF128{target.lo, target.hi});

    uint64_t block_len_0 = 1ull << (c0 + cfg.log_inv_rates[0]);
    uint64_t cap0_nodes = 1ull << cap_depths[0];
    uint64_t cap0_off = (2ull * block_len_0 - 2ull * cap0_nodes) * 32ull;
    out_proof = FastAffineProof{};
    out_proof.initial_cap.resize(cap0_nodes * 32ull);
    FA_CK(cudaMemcpyAsync(out_proof.initial_cap.data(), d_l0_tree + cap0_off,
                          cap0_nodes * 32ull, cudaMemcpyDeviceToHost, stream));
    FA_CK(cudaStreamSynchronize(stream));
    challenger.observe_bytes(out_proof.initial_cap.data(), out_proof.initial_cap.size());

    if (!pow_state) {
        cudaError_t pow_err = local_pow.init(alloc);
        if (pow_err != cudaSuccess) {
            return (pow_err == cudaErrorMemoryAllocation)
                       ? (int)FLOCK_CUDA_ERR_OOM
                       : (int)FLOCK_CUDA_ERR_CUDA;
        }
    }

    std::vector<F128> p = carry_products_host(log_n + 1);
    uint64_t d0 = 1ull << c0;
    uint32_t live = (live_lanes_hint == 0) ? lanes_0 : std::min(live_lanes_hint, lanes_0);
    if (live_lanes_hint == 0) {
        int rc = detect_live_lanes_impl(d_q, d0, lanes_0, live, alloc, stream);
        if (rc != 0) { if (!pow_state) local_pow.free(alloc); return rc; }
    }

    // 2. L0 lane_rounds: compute per-lane shifted eq statistics.
    std::vector<F128> flat_stats;
    {
        int rc = compute_lane_statistics_device(
            d_q, c0, lanes_0, live, point, k0, flat_stats, alloc, stream);
        if (rc != 0) { if (!pow_state) local_pow.free(alloc); return rc; }
    }
    uint32_t full_lanes = 1u << k0;
    uint32_t stride_s = k0 + 1u;
    std::vector<std::vector<F128>> stats(full_lanes, std::vector<F128>(stride_s, f128_zero()));
    for (uint32_t l = 0; l < lanes_0; l++) {
        memcpy(stats[l].data(), flat_stats.data() + (size_t)l * stride_s, stride_s * sizeof(F128));
    }
    if (seeded_stats) {
        for (uint32_t l = 0; l < lanes_0; l++) {
            assert(f128_eq(stats[l][0], seeded_stats[l]) && "seeded_stats disagree with witness");
        }
    }

    std::vector<F128> rows = build_eq_table_host(point + c0, k0);
    for (F128& w : rows) w = fa_mul_host(w, gamma);
    F128 claim = target;

    for (uint32_t o = 0; o < cfg.ood_samples[0]; o++) {
        std::vector<blake3_ch::ChF128> ch_pt(k0);
        challenger.sample_f128_vec(ch_pt.data(), k0);
        std::vector<F128> pt(k0);
        for (uint32_t i = 0; i < k0; i++) pt[i] = F128{ch_pt[i].lo, ch_pt[i].hi};
        std::vector<F128> ood_rows = build_eq_table_host(pt.data(), k0);
        F128 y = f128_zero();
        for (uint32_t m = 0; m < full_lanes; m++) {
            y = f128_add_hd(y, fa_mul_host(ood_rows[m], stats[m][0]));
        }
        challenger.observe_f128(blake3_ch::ChF128{y.lo, y.hi});
        out_proof.ood_values.push_back(y);

        uint64_t nonce = 0;
        F128 beta{};
        int rc = fa_blake3_pow_grind_and_sample_f128(
            challenger, cfg.claim_batch_grinding_bits[0], nonce, beta, ps, stream);
        if (rc != 0) { if (!pow_state) local_pow.free(alloc); return rc; }
        out_proof.claim_batch_grinding_nonces.push_back(nonce);

        claim = f128_add_hd(claim, fa_mul_host(beta, y));
        for (uint32_t m = 0; m < full_lanes; m++) {
            rows[m] = f128_add_hd(rows[m], fa_mul_host(beta, ood_rows[m]));
        }
    }

    std::vector<std::pair<F128, F128>> l0_gammas;
    l0_gammas.reserve(k0);
    for (uint32_t round = 0; round < k0; round++) {
        F128 g[6] = {};
        uint32_t half = (uint32_t)(rows.size() / 2);
        for (uint32_t m = 0; m < half; m++) {
            F128 w0 = rows[2 * m], w1 = rows[2 * m + 1];
            F128 u0 = stats[2 * m][0], u1 = stats[2 * m + 1][0], u2 = stats[2 * m + 1][1];
            g[0] = f128_add_hd(g[0], fa_mul_host(w0, u0));
            g[1] = f128_add_hd(g[1], fa_mul_host(w1, u0));
            g[2] = f128_add_hd(g[2], fa_mul_host(w0, u1));
            g[3] = f128_add_hd(g[3], fa_mul_host(w1, u1));
            g[4] = f128_add_hd(g[4], fa_mul_host(w0, u2));
            g[5] = f128_add_hd(g[5], fa_mul_host(w1, u2));
        }
        assert(f128_eq(f128_add_hd(g[0], g[3]), claim) && "L0 grid must split claim");
        std::array<F128, 5> sent = {g[0], g[1], g[2], g[4], g[5]};
        blake3_ch::ChF128 sent_ch[5];
        for (int i = 0; i < 5; i++) sent_ch[i] = blake3_ch::ChF128{sent[i].lo, sent[i].hi};
        challenger.observe_f128_slice(sent_ch, 5);
        out_proof.grids.push_back(sent);

        uint64_t nonce = 0;
        F128 ch3[3];
        int rc = fa_blake3_pow_grind_and_sample_f128_vec(
            challenger, cfg.fold_grinding_bits[0], nonce, ch3, 3, ps, stream);
        if (rc != 0) { if (!pow_state) local_pow.free(alloc); return rc; }
        out_proof.fold_grinding_nonces.push_back(nonce);

        F128 alpha = ch3[0], beta = ch3[1], rr = ch3[2];
        std::vector<std::vector<F128>> next_stats(half);
        std::vector<F128> next_rows(half);
        for (uint32_t m = 0; m < half; m++) {
            const auto& s0 = stats[2 * m];
            const auto& s1 = stats[2 * m + 1];
            next_stats[m].resize(s0.size() - 1);
            for (size_t s = 0; s + 1 < s0.size(); s++) {
                next_stats[m][s] = f128_add_hd(
                    s0[s],
                    f128_add_hd(fa_mul_host(alpha, s1[s]), fa_mul_host(beta, s1[s + 1])));
            }
            next_rows[m] = f128_add_hd(
                rows[2 * m],
                fa_mul_host(rr, f128_add_hd(rows[2 * m], rows[2 * m + 1])));
        }
        stats = std::move(next_stats);
        rows = std::move(next_rows);
        claim = fold_claim_host(g, alpha, beta, rr);
        l0_gammas.emplace_back(alpha, beta);
    }

    // Allocate device Level buffers (d_f, d_f_alt, d_w, d_w_alt, d_p, scratch).
    F128 *d_f = nullptr, *d_f_alt = nullptr, *d_w = nullptr, *d_w_alt = nullptr;
    F128 *d_p = nullptr, *d_partial6 = nullptr, *d_out6 = nullptr, *d_eq = nullptr;
    F128 *d_ind_basis = nullptr, *d_ind_wts = nullptr;
    uint64_t* d_ind_pos = nullptr;
    F128* d_prev_cw = nullptr;
    uint8_t* d_prev_tree = nullptr;
    bool prev_owned = false;

    uint64_t max_block = block_len_0;
    uint32_t max_q = cfg.queries[0];
    for (uint32_t li = 1; li <= r; li++) {
        uint64_t bl = 1ull << (shapes[li].second + cfg.log_inv_rates[li]);
        max_block = std::max(max_block, bl);
        max_q = std::max(max_q, cfg.queries[li]);
    }
    uint32_t grid_red_blocks = (uint32_t)std::min<uint64_t>((d0 + 255ull) / 256ull, 2048ull);
    if (grid_red_blocks < 1) grid_red_blocks = 1;

    auto free_all = [&]() {
        if (prev_owned) {
            if (d_prev_cw) alloc.free(d_prev_cw);
            if (d_prev_tree) alloc.free(d_prev_tree);
        }
        if (d_ind_pos) alloc.free(d_ind_pos);
        if (d_ind_wts) alloc.free(d_ind_wts);
        if (d_ind_basis) alloc.free(d_ind_basis);
        if (d_eq) alloc.free(d_eq);
        if (d_out6) alloc.free(d_out6);
        if (d_partial6) alloc.free(d_partial6);
        if (d_p) alloc.free(d_p);
        if (d_w_alt) alloc.free(d_w_alt);
        if (d_w) alloc.free(d_w);
        if (d_f_alt) alloc.free(d_f_alt);
        if (d_f) alloc.free(d_f);
        if (!pow_state) local_pow.free(alloc);
    };

    if (alloc.allocate((void**)&d_f, (size_t)(d0 + k0) * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_f_alt, (size_t)(d0 + k0) * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_w, (size_t)d0 * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_w_alt, (size_t)d0 * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_p, p.size() * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_partial6, (size_t)grid_red_blocks * 6 * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_out6, 6 * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_eq, (size_t)d0 * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_ind_basis, (size_t)max_block * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_ind_wts, (size_t)max_q * sizeof(F128)) != cudaSuccess ||
        alloc.allocate((void**)&d_ind_pos, (size_t)max_q * sizeof(uint64_t)) != cudaSuccess) {
        free_all();
        return (int)FLOCK_CUDA_ERR_OOM;
    }
    if (cudaMemcpyAsync(d_p, p.data(), p.size() * sizeof(F128), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        free_all();
        return (int)FLOCK_CUDA_ERR_CUDA;
    }

    // Materialize folded L0 message d_f (d0 + k0) and L0 weight d_w (d0).
    // Skipping trailing dead lanes `[live, lanes_0)` is bit-exact because zero odd lanes fold as x0.
    {
        int rc = 0;
        if (live == 0u) {
            if (cudaMemsetAsync(d_f, 0, (size_t)(d0 + k0) * sizeof(F128), stream) != cudaSuccess) {
                free_all();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
        } else {
            rc = materialize_lanes_device(
                d_q, d0, c0, live, k0, l0_gammas, p, d_f, alloc, stream);
            if (rc != 0) { free_all(); return rc; }
        }

        rc = fa_build_eq_device_alloc(d_w, point, (int)c0, alloc, stream);
        if (rc != 0) { free_all(); return rc; }
        if (!f128_eq(rows[0], f128_one())) {
            // Scale d_w by rows[0]: d_w = rows[0] * eq(point[..c0]).
            F128 row0 = rows[0];
            // Put scaled zeros into d_w_alt, swap, or scale in place via kernel.
            if (cudaMemsetAsync(d_w_alt, 0, (size_t)d0 * sizeof(F128), stream) != cudaSuccess) {
                free_all();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
            fa_axpy_kernel<<<(unsigned)((d0 + 255ull) / 256ull), 256, 0, stream>>>(
                d_w_alt, d_w, row0, d0);
            if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }
            std::swap(d_w, d_w_alt);
        }
    }

    uint32_t level_rows = 1u;
    uint64_t level_width = d0 + k0;
    uint64_t level_w_len = d0;
    uint64_t prev_bl = block_len_0;
    uint32_t prev_lanes = lanes_0;
    const uint8_t* active_prev_tree = d_l0_tree;

    // 3. Main recursive level loop li = 0..=r.
    for (uint32_t li = 0; li <= r; li++) {
        uint32_t k = shapes[li].first;
        uint32_t c = shapes[li].second;
        std::vector<std::pair<F128, F128>> gammas;
        if (li == 0) {
            gammas = l0_gammas;
        } else {
            gammas.reserve(k);
            for (uint32_t round = 0; round < k; round++) {
                uint32_t half = level_rows >> 1;
                uint32_t log_half = 31u - (uint32_t)__builtin_clz(half);
                uint64_t xf1_total = (uint64_t)half * (level_width + 1ull);
                fa_shifted_odd_rows_kernel<<<(unsigned)((xf1_total + 255ull) / 256ull), 256, 0, stream>>>(
                    d_f, d_p, half, log_half, level_width, xf1_total, d_f_alt);
                if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }

                uint64_t live_w = level_w_len >> 1;
                uint32_t gblocks = (uint32_t)std::min<uint64_t>((live_w + 255ull) / 256ull, 2048ull);
                if (gblocks < 1) gblocks = 1;
                fa_grid_partial_kernel<<<gblocks, 256, 0, stream>>>(
                    d_f, d_w, d_f_alt, live_w, d_partial6);
                if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }
                fa_grid_reduce_kernel<<<1, 256, 0, stream>>>(d_partial6, gblocks, d_out6);
                if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }
                F128 g[6];
                if (cudaMemcpyAsync(g, d_out6, 6 * sizeof(F128), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    free_all();
                    return (int)FLOCK_CUDA_ERR_CUDA;
                }
                assert(f128_eq(f128_add_hd(g[0], g[3]), claim) && "grid must split claim");

                std::array<F128, 5> sent = {g[0], g[1], g[2], g[4], g[5]};
                blake3_ch::ChF128 sent_ch[5];
                for (int i = 0; i < 5; i++) sent_ch[i] = blake3_ch::ChF128{sent[i].lo, sent[i].hi};
                challenger.observe_f128_slice(sent_ch, 5);
                out_proof.grids.push_back(sent);

                uint64_t nonce = 0;
                F128 ch3[3];
                int rc = fa_blake3_pow_grind_and_sample_f128_vec(
                    challenger, cfg.fold_grinding_bits[li], nonce, ch3, 3, ps, stream);
                if (rc != 0) { free_all(); return rc; }
                out_proof.fold_grinding_nonces.push_back(nonce);

                F128 alpha = ch3[0], beta = ch3[1], rr = ch3[2];
                uint64_t base_len = (uint64_t)half * level_width;
                fa_level_fold_f_kernel<<<(unsigned)((xf1_total + 255ull) / 256ull), 256, 0, stream>>>(
                    d_f, d_f_alt, base_len, xf1_total, alpha, beta);
                if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }
                fa_level_fold_w_kernel<<<(unsigned)((live_w + 255ull) / 256ull), 256, 0, stream>>>(
                    d_w, d_w_alt, live_w, rr);
                if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }

                std::swap(d_f, d_f_alt);
                std::swap(d_w, d_w_alt);
                claim = fold_claim_host(g, alpha, beta, rr);
                level_rows = half;
                level_width += 1ull;
                level_w_len = live_w;
                gammas.emplace_back(alpha, beta);
            }
        }

        if (li == r) {
            uint64_t yr_len = (1ull << c) + (uint64_t)k;
            out_proof.yr.resize(yr_len);
            if (cudaMemcpyAsync(out_proof.yr.data(), d_f, yr_len * sizeof(F128),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                free_all();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
            std::vector<blake3_ch::ChF128> yr_ch(yr_len);
            for (uint64_t i = 0; i < yr_len; i++) {
                yr_ch[i] = blake3_ch::ChF128{out_proof.yr[i].lo, out_proof.yr[i].hi};
            }
            challenger.observe_f128_slice(yr_ch.data(), yr_len);

            uint64_t q_nonce = 0;
            std::vector<F128> q_words(cfg.queries[li]);
            int rc = fa_blake3_pow_grind_and_sample_f128_vec(
                challenger, cfg.grinding_bits[li], q_nonce, q_words.data(), cfg.queries[li], ps, stream);
            if (rc != 0) { free_all(); return rc; }
            out_proof.grinding_nonces.push_back(q_nonce);

            std::vector<blake3_ch::ChF128> q_words_ch(cfg.queries[li]);
            for (uint32_t i = 0; i < cfg.queries[li]; i++) {
                q_words_ch[i] = blake3_ch::ChF128{q_words[i].lo, q_words[i].hi};
            }
            uint32_t prev_log_bl = ceil_log2_u64(prev_bl);
            std::vector<size_t> q_sz = blake3_ch::stratified_queries_from_words(
                prev_log_bl, strat_depths[li], q_words_ch.data(), cfg.queries[li]);
            std::vector<uint64_t> queries(q_sz.begin(), q_sz.end());

            FastAffineOpening op;
            op.num_rows = queries.size();
            op.row_len = prev_lanes;
            if (li == 0 && !d_l0_codeword) {
                rc = eval_positions_from_lane_major_device(
                    d_q, c0, cfg.log_inv_rates[0], lanes_0, live,
                    queries.data(), queries.size(), op.opened_rows_flat, alloc, stream);
            } else if (li == 0 && l0_codeword_lane_major) {
                rc = gather_lane_major_codeword_rows_device(
                    d_l0_codeword, block_len_0, live, lanes_0,
                    queries.data(), queries.size(), op.opened_rows_flat, alloc, stream);
            } else {
                const F128* src_cw = (li == 0) ? d_l0_codeword : d_prev_cw;
                rc = gather_codeword_rows_device(
                    src_cw, prev_lanes, queries.data(), queries.size(),
                    op.opened_rows_flat, alloc, stream);
            }
            if (rc != 0) { free_all(); return rc; }
            rc = extract_capped_merkle_paths_device(
                active_prev_tree, prev_bl, queries.data(), queries.size(),
                cap_depths[li], op.merkle_proof_flat, alloc, stream);
            if (rc != 0) { free_all(); return rc; }
            out_proof.openings.push_back(std::move(op));
            break;
        }

        // Code switch: split overflow[0..k) at msg_len = 2^c.
        uint64_t msg_len = 1ull << c;
        std::vector<F128> overflow(k);
        if (cudaMemcpyAsync(overflow.data(), d_f + msg_len, (size_t)k * sizeof(F128),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            free_all();
            return (int)FLOCK_CUDA_ERR_CUDA;
        }
        {
            std::vector<blake3_ch::ChF128> ov_ch(k);
            for (uint32_t i = 0; i < k; i++) ov_ch[i] = blake3_ch::ChF128{overflow[i].lo, overflow[i].hi};
            challenger.observe_f128_slice(ov_ch.data(), k);
        }

        // Commit f[0..msg_len) at level li + 1.
        uint32_t k_next = shapes[li + 1].first;
        uint32_t c_next = shapes[li + 1].second;
        uint32_t rate_next = cfg.log_inv_rates[li + 1];
        uint32_t k_code_next = c_next + rate_next;
        uint32_t lanes_next = 1u << k_next;
        uint64_t bl_next = 1ull << k_code_next;
        uint64_t cw_elems_next = bl_next * (uint64_t)lanes_next;

        F128* d_cw_next = nullptr;
        uint8_t* d_tree_next = nullptr;
        if (alloc.allocate((void**)&d_cw_next, cw_elems_next * sizeof(F128)) != cudaSuccess ||
            alloc.allocate((void**)&d_tree_next, (2ull * bl_next - 1ull) * 32ull) != cudaSuccess) {
            if (d_cw_next) alloc.free(d_cw_next);
            if (d_tree_next) alloc.free(d_tree_next);
            free_all();
            return (int)FLOCK_CUDA_ERR_OOM;
        }

        {
            DevTwiddles tw_next;
            int rc = tw_next.init((int)k_code_next, alloc, stream);
            if (rc != 0) {
                alloc.free(d_cw_next);
                alloc.free(d_tree_next);
                free_all();
                return rc;
            }
            fa_replicate_message_kernel<<<(unsigned)((cw_elems_next + 255ull) / 256ull), 256, 0, stream>>>(
                d_f, d_cw_next, cw_elems_next, msg_len);
            if (cudaGetLastError() != cudaSuccess) {
                tw_next.free(alloc);
                alloc.free(d_cw_next);
                alloc.free(d_tree_next);
                free_all();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
            rc = launch_interleaved_ntt_inplace(
                d_cw_next, tw_next.d_tw, *tw_next.host,
                (int)rate_next, (int)k_code_next, (int)lanes_next, stream);
            tw_next.free(alloc);
            if (rc != 0) {
                alloc.free(d_cw_next);
                alloc.free(d_tree_next);
                free_all();
                return rc;
            }
            if (blake3_merkle::launch_merkle(
                    reinterpret_cast<const uint8_t*>(d_cw_next),
                    d_tree_next, bl_next, (size_t)lanes_next * 16ull, stream) != cudaSuccess) {
                alloc.free(d_cw_next);
                alloc.free(d_tree_next);
                free_all();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }
        }

        uint64_t cap_nodes_next = 1ull << cap_depths[li + 1];
        uint64_t cap_off_next = (2ull * bl_next - 2ull * cap_nodes_next) * 32ull;
        std::vector<uint8_t> cap_next(cap_nodes_next * 32ull);
        if (cudaMemcpyAsync(cap_next.data(), d_tree_next + cap_off_next,
                            cap_next.size(), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            alloc.free(d_cw_next);
            alloc.free(d_tree_next);
            free_all();
            return (int)FLOCK_CUDA_ERR_CUDA;
        }
        challenger.observe_bytes(cap_next.data(), cap_next.size());
        out_proof.recursive_caps.push_back(std::move(cap_next));

        level_rows = lanes_next;
        level_width = 1ull << c_next;
        assert(level_w_len == msg_len);

        // OOD samples at level li + 1.
        for (uint32_t o = 0; o < cfg.ood_samples[li + 1]; o++) {
            std::vector<blake3_ch::ChF128> z_ch(c);
            challenger.sample_f128_vec(z_ch.data(), c);
            std::vector<F128> z(c);
            for (uint32_t i = 0; i < c; i++) z[i] = F128{z_ch[i].lo, z_ch[i].hi};
            int rc = fa_build_eq_device_alloc(d_eq, z.data(), (int)c, alloc, stream);
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
            F128 y{};
            rc = fa_dot_device(d_f, d_eq, msg_len, y, alloc, stream);
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
            challenger.observe_f128(blake3_ch::ChF128{y.lo, y.hi});
            out_proof.ood_values.push_back(y);

            uint64_t nonce = 0;
            F128 beta{};
            rc = fa_blake3_pow_grind_and_sample_f128(
                challenger, cfg.claim_batch_grinding_bits[li + 1], nonce, beta, ps, stream);
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
            out_proof.claim_batch_grinding_nonces.push_back(nonce);

            fa_axpy_kernel<<<(unsigned)((msg_len + 255ull) / 256ull), 256, 0, stream>>>(
                d_w, d_eq, beta, msg_len);
            if (cudaGetLastError() != cudaSuccess) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return (int)FLOCK_CUDA_ERR_CUDA;
            }
            claim = f128_add_hd(claim, fa_mul_host(beta, y));
        }

        // Queries & consistency challenge on prev.
        uint64_t q_nonce = 0;
        std::vector<F128> q_words(cfg.queries[li]);
        {
            int rc = fa_blake3_pow_grind_and_sample_f128_vec(
                challenger, cfg.grinding_bits[li], q_nonce, q_words.data(), cfg.queries[li], ps, stream);
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
        }
        out_proof.grinding_nonces.push_back(q_nonce);

        std::vector<blake3_ch::ChF128> q_words_ch(cfg.queries[li]);
        for (uint32_t i = 0; i < cfg.queries[li]; i++) {
            q_words_ch[i] = blake3_ch::ChF128{q_words[i].lo, q_words[i].hi};
        }
        uint32_t prev_log_bl = ceil_log2_u64(prev_bl);
        std::vector<size_t> q_sz = blake3_ch::stratified_queries_from_words(
            prev_log_bl, strat_depths[li], q_words_ch.data(), cfg.queries[li]);
        std::vector<uint64_t> queries(q_sz.begin(), q_sz.end());

        uint32_t al_len = ceil_log2_u64(cfg.queries[li]);
        uint64_t c_nonce = 0;
        std::vector<F128> alpha(al_len);
        {
            int rc = fa_blake3_pow_grind_and_sample_f128_vec(
                challenger, cfg.consistency_batch_grinding_bits[li], c_nonce,
                alpha.data(), al_len, ps, stream);
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
        }
        out_proof.consistency_batch_grinding_nonces.push_back(c_nonce);

        // Open prev at queries.
        FastAffineOpening op;
        op.num_rows = queries.size();
        op.row_len = prev_lanes;
        {
            int rc = 0;
            if (li == 0 && !d_l0_codeword) {
                rc = eval_positions_from_lane_major_device(
                    d_q, c0, cfg.log_inv_rates[0], lanes_0, live,
                    queries.data(), queries.size(), op.opened_rows_flat, alloc, stream);
            } else if (li == 0 && l0_codeword_lane_major) {
                rc = gather_lane_major_codeword_rows_device(
                    d_l0_codeword, block_len_0, live, lanes_0,
                    queries.data(), queries.size(), op.opened_rows_flat, alloc, stream);
            } else {
                const F128* src_cw = (li == 0) ? d_l0_codeword : d_prev_cw;
                rc = gather_codeword_rows_device(
                    src_cw, prev_lanes, queries.data(), queries.size(),
                    op.opened_rows_flat, alloc, stream);
            }
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
            rc = extract_capped_merkle_paths_device(
                active_prev_tree, prev_bl, queries.data(), queries.size(),
                cap_depths[li], op.merkle_proof_flat, alloc, stream);
            if (rc != 0) {
                alloc.free(d_cw_next); alloc.free(d_tree_next); free_all(); return rc;
            }
        }

        // Release prev owned commitment, promote next -> prev.
        if (prev_owned) {
            alloc.free(d_prev_cw);
            alloc.free(d_prev_tree);
        }
        d_prev_cw = d_cw_next;
        d_prev_tree = d_tree_next;
        active_prev_tree = d_tree_next;
        prev_owned = true;
        uint64_t opened_bl = prev_bl;
        prev_bl = bl_next;
        prev_lanes = lanes_next;

        // Induce consistency basis via transposed NTT + glue.
        F128 enforced = batched_consistency_host(
            op.opened_rows_flat.data(), queries.size(), (size_t)op.row_len,
            queries.data(), gammas, overflow.data(), overflow.size(), c, alpha);
        out_proof.openings.push_back(std::move(op));

        {
            std::vector<F128> wts = build_eq_table_host(alpha.data(), alpha.size());
            std::vector<std::pair<uint64_t, F128>> qw(queries.size());
            for (size_t i = 0; i < queries.size(); i++) {
                qw[i] = {queries[i], wts[i]};
            }
            std::sort(qw.begin(), qw.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            std::vector<uint64_t> u_pos;
            std::vector<F128> u_wts;
            u_pos.reserve(qw.size());
            u_wts.reserve(qw.size());
            for (const auto& kv : qw) {
                if (!u_pos.empty() && u_pos.back() == kv.first) {
                    u_wts.back() = f128_add_hd(u_wts.back(), kv.second);
                } else {
                    u_pos.push_back(kv.first);
                    u_wts.push_back(kv.second);
                }
            }
            if (cudaMemcpyAsync(d_ind_pos, u_pos.data(), u_pos.size() * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(d_ind_wts, u_wts.data(), u_wts.size() * sizeof(F128),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                free_all();
                return (int)FLOCK_CUDA_ERR_CUDA;
            }

            int log_blk = (int)ceil_log2_u64(opened_bl);
            DevTwiddles tw_ind;
            int rc = tw_ind.init(log_blk, alloc, stream);
            if (rc != 0) { free_all(); return rc; }

            fa_clear_f128_kernel<<<(unsigned)((opened_bl + 255ull) / 256ull), 256, 0, stream>>>(
                d_ind_basis, opened_bl);
            if (cudaGetLastError() != cudaSuccess) { tw_ind.free(alloc); free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }

            fa_scatter_weights_kernel<<<(unsigned)((u_pos.size() + 255ull) / 256ull), 256, 0, stream>>>(
                d_ind_basis, d_ind_pos, d_ind_wts, (uint32_t)u_pos.size());
            if (cudaGetLastError() != cudaSuccess) { tw_ind.free(alloc); free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }

            rc = launch_transposed_ntt_inplace(d_ind_basis, tw_ind.d_tw, log_blk, stream);
            if (rc != 0) {
                tw_ind.free(alloc); free_all(); return rc;
            }
            tw_ind.free(alloc);
        }

        uint64_t g_nonce = 0;
        F128 beta{};
        int rc = fa_blake3_pow_grind_and_sample_f128(
            challenger, cfg.claim_batch_grinding_bits[li + 1], g_nonce, beta, ps, stream);
        if (rc != 0) { free_all(); return rc; }
        out_proof.claim_batch_grinding_nonces.push_back(g_nonce);

        fa_axpy_kernel<<<(unsigned)((msg_len + 255ull) / 256ull), 256, 0, stream>>>(
            d_w, d_ind_basis, beta, msg_len);
        if (cudaGetLastError() != cudaSuccess) { free_all(); return (int)FLOCK_CUDA_ERR_CUDA; }
        claim = f128_add_hd(claim, fa_mul_host(beta, enforced));

        out_proof.overflows.push_back(std::move(overflow));
    }

    free_all();
    return 0;
}

// ---- Bincode v1 Serialization Helpers --------------------------------------

namespace {

struct BincodeWriter {
    std::vector<uint8_t>& buf;

    void u8(uint8_t v) { buf.push_back(v); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; i++) buf.push_back((uint8_t)(v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; i++) buf.push_back((uint8_t)(v >> (8 * i)));
    }
    void f128(F128 v) { u64(v.lo); u64(v.hi); }
    void bytes_raw(const uint8_t* p, size_t n) { buf.insert(buf.end(), p, p + n); }

    void hashes(const std::vector<uint8_t>& flat) {
        assert(flat.size() % 32 == 0);
        u64(flat.size() / 32);
        bytes_raw(flat.data(), flat.size());
    }
    void f128_vec(const std::vector<F128>& v) {
        u64(v.size());
        for (const F128& x : v) f128(x);
    }
    void u64_vec(const std::vector<uint64_t>& v) {
        u64(v.size());
        for (uint64_t x : v) u64(x);
    }
    void recursive_proof(const FastAffineOpening& op) {
        // opened_rows: Vec<Vec<F128>>
        u64(op.num_rows);
        for (uint64_t r = 0; r < op.num_rows; r++) {
            u64(op.row_len);
            for (uint64_t c = 0; c < op.row_len; c++) {
                f128(op.opened_rows_flat[(size_t)(r * op.row_len + c)]);
            }
        }
        // merkle_proof: Vec<Hash>
        hashes(op.merkle_proof_flat);
    }
};

// Map union_ffi.h FlockPcsProfileKind -> Rust flock_core::pcs::ligerito::LigeritoProfile variant index.
inline uint32_t rust_profile_variant(uint32_t ffi_profile) {
    switch (ffi_profile) {
        case FLOCK_PROFILE_FAST:        return 0u;
        case FLOCK_PROFILE_FAST_100:    return 1u;
        case FLOCK_PROFILE_SLIM:        return 2u;
        case FLOCK_PROFILE_SLIM_100:    return 3u;
        case FLOCK_PROFILE_SECURE:      return 4u;
        case FLOCK_PROFILE_FAST_AFFINE: return 5u;
        case FLOCK_PROFILE_SLIM_AFFINE: return 6u;
        default:                        return 5u;
    }
}

// Map union_ffi.h FlockHashKind -> Rust flock_hash::HashKind variant index.
inline uint32_t rust_hash_kind_variant(uint32_t ffi_hash) {
    return (ffi_hash == FLOCK_HASH_SHA256) ? 0u : 1u;
}

} // namespace

void serialize_ligerito_proof_from_affine(
    const FastAffineProof& proof,
    std::vector<uint8_t>& out_bytes)
{
    assert(proof.openings.size() >= 2);
    BincodeWriter W{out_bytes};

    // initial_cap: Vec<Hash>
    W.hashes(proof.initial_cap);
    // initial_proof: RecursiveProof
    W.recursive_proof(proof.openings[0]);
    // recursive_caps: Vec<Vec<Hash>>
    W.u64(proof.recursive_caps.size());
    for (const auto& cap : proof.recursive_caps) W.hashes(cap);
    // recursive_proofs: Vec<RecursiveProof>
    size_t n_rec = proof.openings.size() - 2;
    W.u64(n_rec);
    for (size_t i = 1; i <= n_rec; i++) W.recursive_proof(proof.openings[i]);
    // final_proof: FinalProof { yr, opened_rows, merkle_proof }
    W.f128_vec(proof.yr);
    W.recursive_proof(proof.openings.back());

    // sumcheck_transcript: Vec<SumcheckMessage> (tail = grids[i][4] followed by overflows)
    std::vector<F128> tail;
    size_t n_ov = 0;
    for (const auto& ov : proof.overflows) n_ov += ov.size();
    tail.reserve(proof.grids.size() + n_ov);
    for (const auto& g : proof.grids) tail.push_back(g[4]);
    for (const auto& ov : proof.overflows) tail.insert(tail.end(), ov.begin(), ov.end());
    size_t n_sc = (tail.size() + 1) / 2;
    W.u64(n_sc);
    for (size_t i = 0; i < n_sc; i++) {
        F128 u0 = tail[2 * i];
        F128 u2 = (2 * i + 1 < tail.size()) ? tail[2 * i + 1] : f128_zero();
        W.f128(u0);
        W.f128(u2);
    }

    // sumcheck_transcript_f256: Vec<SumcheckMessage256>
    W.u64(proof.grids.size());
    for (const auto& g : proof.grids) {
        W.f128(g[0]); W.f128(g[1]);
        W.f128(g[2]); W.f128(g[3]);
    }

    W.u64_vec(proof.grinding_nonces);
    W.f128_vec(proof.ood_values);
    W.u64_vec(proof.fold_grinding_nonces);
    W.u64_vec(proof.claim_batch_grinding_nonces);
    W.u64_vec(proof.consistency_batch_grinding_nonces);
}

void serialize_batch_opening_proof_from_affine(
    const FastAffineProof& proof,
    std::vector<uint8_t>& out_bytes)
{
    BincodeWriter W{out_bytes};
    W.u64(0ull); // ring_switches: Vec<RingSwitchProof> (empty)
    W.u64(0ull); // batching_nonces: Vec<u64> (empty)
    serialize_ligerito_proof_from_affine(proof, out_bytes);
}

void serialize_pcs_commitment(
    const FlockPcsConfig& cfg,
    const std::vector<uint8_t>& initial_cap,
    std::vector<uint8_t>& out_bytes)
{
    BincodeWriter W{out_bytes};
    W.hashes(initial_cap);
    W.u64((uint64_t)cfg.m);
    W.u64((uint64_t)cfg.log_inv_rate);
    W.u64((uint64_t)cfg.log_batch_size);
    W.u32(rust_profile_variant(cfg.profile));
    if (cfg.num_lanes == 0 || cfg.num_lanes == (1u << cfg.log_batch_size)) {
        W.u8(0u);
    } else {
        W.u8(1u);
        W.u64((uint64_t)cfg.num_lanes);
    }
    W.u32(rust_hash_kind_variant(cfg.merkle_hash));
}

// ---- Host Reference Verifier (exact match to affine.rs::verify_affine_l0) --

static bool verify_level_opens_host(
    const std::vector<uint8_t>& cap,
    uint64_t block_len,
    const std::vector<size_t>& queries,
    const FastAffineOpening& op,
    uint32_t expected_row_len,
    uint32_t cap_depth)
{
    if (op.num_rows != queries.size() || op.row_len != expected_row_len) return false;
    uint32_t d = ceil_log2_u64(block_len);
    if (cap.size() != ((size_t)1 << cap_depth) * 32ull) return false;
    size_t path_len = (size_t)(d - cap_depth);
    if (op.merkle_proof_flat.size() != queries.size() * path_len * 32ull) return false;

    for (size_t qi = 0; qi < queries.size(); qi++) {
        size_t idx = queries[qi];
        if (idx >= block_len) return false;
        const uint8_t* row_bytes = reinterpret_cast<const uint8_t*>(
            op.opened_rows_flat.data() + qi * (size_t)op.row_len);
        uint8_t acc[32];
        blake3_merkle::hash_leaf_non_root(row_bytes, (size_t)op.row_len * 16ull, acc);
        const uint8_t* path = op.merkle_proof_flat.data() + qi * path_len * 32ull;
        for (size_t s = 0; s < path_len; s++) {
            const uint8_t* sib = path + s * 32ull;
            uint8_t next[32];
            if ((idx & 1ull) == 0ull) {
                blake3_merkle::hash_pair_non_root(acc, sib, next);
            } else {
                blake3_merkle::hash_pair_non_root(sib, acc, next);
            }
            memcpy(acc, next, 32);
            idx >>= 1;
        }
        if (memcmp(acc, cap.data() + idx * 32ull, 32) != 0) return false;
    }
    return true;
}

bool verify_affine_l0_host(
    const FlockPcsConfig& cfg,
    const FastAffineProof& proof,
    const F128* point,
    F128 gamma,
    F128 target,
    const std::vector<uint8_t>& expected_initial_cap,
    Blake3Challenger& challenger)
{
    uint32_t k0 = cfg.initial_k;
    uint32_t c0 = cfg.initial_log_msg_cols;
    uint32_t log_n = k0 + c0;
    uint32_t r = cfg.recursive_steps;
    if (r == 0 || r + 1 > FLOCK_MAX_LADDERS || proof.initial_cap != expected_initial_cap) return false;
    uint32_t lanes_0 = (cfg.num_lanes == 0) ? (1u << k0) : cfg.num_lanes;
    if (lanes_0 == 0 || lanes_0 > (1u << k0)) return false;

    std::vector<std::pair<uint32_t, uint32_t>> shapes(r + 1);
    shapes[0] = {k0, c0};
    for (uint32_t i = 0; i < r; i++) {
        uint32_t k_i = cfg.recursive_ks[i];
        uint32_t c_prev = shapes[i].second;
        if (k_i == 0 || c_prev <= k_i ||
            ((c_prev - k_i) < 32u && k_i > (1u << (c_prev - k_i))) ||
            cfg.recursive_log_msg_cols[i] != c_prev - k_i) {
            return false;
        }
        shapes[i + 1] = {k_i, c_prev - k_i};
    }

    std::vector<std::vector<uint32_t>> strat_depths(r + 1);
    std::vector<uint32_t> cap_depths(r + 1);
    for (uint32_t li = 0; li <= r; li++) {
        uint32_t blk_log = shapes[li].second + cfg.log_inv_rates[li];
        if (cfg.stratified[li].num_summands > 0 && cfg.stratified[li].log_block_len == blk_log) {
            strat_depths[li].assign(
                cfg.stratified[li].summand_depths,
                cfg.stratified[li].summand_depths + cfg.stratified[li].num_summands);
        } else {
            strat_depths[li] = level_schedule_decompose(cfg.queries[li], blk_log);
        }
        cap_depths[li] = blake3_ch::stratified_cap_depth(strat_depths[li]);
    }

    challenger.observe_label("flock-ligerito-affine-f128-v0");
    challenger.observe_f128(blake3_ch::ChF128{target.lo, target.hi});
    challenger.observe_bytes(proof.initial_cap.data(), proof.initial_cap.size());

    F128 claim = target;
    struct Ctx {
        bool is_ood;
        size_t dim;
        std::vector<F128> point;
        size_t log_cols;
        std::vector<uint64_t> queries;
        std::vector<F128> alpha;
        F128 beta;
    };
    std::vector<Ctx> contexts;
    std::vector<F128> all_rs;
    size_t ood_i = 0, claim_i = 0, grid_i = 0;

    for (uint32_t o = 0; o < cfg.ood_samples[0]; o++) {
        std::vector<blake3_ch::ChF128> pt_hi(k0);
        challenger.sample_f128_vec(pt_hi.data(), k0);
        std::vector<F128> full_pt;
        full_pt.reserve(log_n);
        for (uint32_t i = 0; i < k0; i++) full_pt.push_back(F128{pt_hi[i].lo, pt_hi[i].hi});
        for (uint32_t i = 0; i < c0; i++) full_pt.push_back(point[i]);
        if (ood_i >= proof.ood_values.size() || claim_i >= proof.claim_batch_grinding_nonces.size()) return false;
        F128 y = proof.ood_values[ood_i++];
        challenger.observe_f128(blake3_ch::ChF128{y.lo, y.hi});
        blake3_ch::ChF128 beta_ch{};
        if (!challenger.verify_pow_and_sample_f128(
                proof.claim_batch_grinding_nonces[claim_i++], cfg.claim_batch_grinding_bits[0], &beta_ch)) {
            return false;
        }
        F128 beta{beta_ch.lo, beta_ch.hi};
        claim = f128_add_hd(claim, fa_mul_host(beta, y));
        contexts.push_back(Ctx{true, log_n, std::move(full_pt), 0, {}, {}, beta});
    }

    const std::vector<uint8_t>* prev_cap = &proof.initial_cap;
    for (uint32_t li = 0; li <= r; li++) {
        uint32_t k = shapes[li].first;
        uint32_t c = shapes[li].second;
        std::vector<std::pair<F128, F128>> gammas;
        for (uint32_t round = 0; round < k; round++) {
            if (grid_i >= proof.grids.size() || grid_i >= proof.fold_grinding_nonces.size()) return false;
            const auto& sent = proof.grids[grid_i];
            uint64_t fnonce = proof.fold_grinding_nonces[grid_i];
            grid_i++;
            blake3_ch::ChF128 sent_ch[5];
            for (int i = 0; i < 5; i++) sent_ch[i] = blake3_ch::ChF128{sent[i].lo, sent[i].hi};
            challenger.observe_f128_slice(sent_ch, 5);
            F128 g[6] = {sent[0], sent[1], sent[2], f128_add_hd(claim, sent[0]), sent[3], sent[4]};
            blake3_ch::ChF128 ch3[3];
            if (!challenger.verify_pow_and_sample_f128_vec(fnonce, cfg.fold_grinding_bits[li], ch3, 3)) {
                return false;
            }
            F128 c0f{ch3[0].lo, ch3[0].hi}, c1f{ch3[1].lo, ch3[1].hi}, c2f{ch3[2].lo, ch3[2].hi};
            claim = fold_claim_host(g, c0f, c1f, c2f);
            gammas.emplace_back(c0f, c1f);
            all_rs.push_back(c2f);
        }

        uint64_t block_len = 1ull << (c + cfg.log_inv_rates[li]);
        if (li >= proof.openings.size() || li >= proof.grinding_nonces.size()) return false;
        const auto& op = proof.openings[li];
        uint64_t q_nonce = proof.grinding_nonces[li];
        uint32_t expected_row_len = (li == 0) ? lanes_0 : (1u << k);

        if (li == r) {
            if (proof.yr.size() != ((size_t)1 << c) + k) return false;
            std::vector<blake3_ch::ChF128> yr_ch(proof.yr.size());
            for (size_t i = 0; i < proof.yr.size(); i++) {
                yr_ch[i] = blake3_ch::ChF128{proof.yr[i].lo, proof.yr[i].hi};
            }
            challenger.observe_f128_slice(yr_ch.data(), yr_ch.size());

            std::vector<blake3_ch::ChF128> q_words(cfg.queries[li]);
            if (!challenger.verify_pow_and_sample_f128_vec(
                    q_nonce, cfg.grinding_bits[li], q_words.data(), cfg.queries[li])) {
                return false;
            }
            std::vector<size_t> queries = blake3_ch::stratified_queries_from_words(
                c + cfg.log_inv_rates[li], strat_depths[li], q_words.data(), cfg.queries[li]);
            if (!verify_level_opens_host(*prev_cap, block_len, queries, op, expected_row_len, cap_depths[li])) {
                return false;
            }
            for (size_t qi = 0; qi < queries.size(); qi++) {
                F128 x{queries[qi], 0ull};
                std::vector<F128> nb = novel_basis_evals_host(x, proof.yr.size());
                F128 enc = f128_zero();
                for (size_t i = 0; i < proof.yr.size(); i++) {
                    enc = f128_add_hd(enc, fa_mul_host(proof.yr[i], nb[i]));
                }
                F128 cv = consistency_value_host(
                    op.opened_rows_flat.data() + qi * (size_t)op.row_len,
                    (size_t)op.row_len, queries[qi], gammas, nullptr, 0, c);
                if (!f128_eq(enc, cv)) return false;
            }
            // Final residual check against rotated eq(point) + OOD + Consistency contexts.
            if (all_rs.size() + c != log_n) return false;
            std::vector<F128> rotated(point, point + log_n);
            std::rotate(rotated.begin(), rotated.begin() + c0, rotated.end());
            F128 prefix = gamma;
            for (size_t i = 0; i < all_rs.size(); i++) {
                prefix = fa_mul_host(prefix, f128_add_hd(f128_one(), f128_add_hd(rotated[i], all_rs[i])));
            }
            std::vector<F128> w = build_eq_table_host(rotated.data() + all_rs.size(), c);
            for (F128& val : w) val = fa_mul_host(val, prefix);

            for (const auto& ctx : contexts) {
                size_t fixed_off = log_n - ctx.dim;
                if (ctx.is_ood) {
                    F128 pfx = ctx.beta;
                    for (size_t i = 0; i < all_rs.size() - fixed_off; i++) {
                        pfx = fa_mul_host(
                            pfx, f128_add_hd(f128_one(), f128_add_hd(ctx.point[i], all_rs[fixed_off + i])));
                    }
                    std::vector<F128> eq_r = build_eq_table_host(ctx.point.data() + (all_rs.size() - fixed_off), c);
                    for (size_t i = 0; i < w.size(); i++) {
                        w[i] = f128_add_hd(w[i], fa_mul_host(pfx, eq_r[i]));
                    }
                } else {
                    std::vector<F128> wts = build_eq_table_host(ctx.alpha.data(), ctx.alpha.size());
                    size_t n_fixed = all_rs.size() - fixed_off;
                    F128 wk_stack[64];
                    std::vector<F128> wk_heap;
                    F128* wk = wk_stack;
                    if (ctx.log_cols > 64) {
                        wk_heap.resize(ctx.log_cols);
                        wk = wk_heap.data();
                    }
                    std::vector<F128> tab((size_t)1 << c);
                    for (size_t qi = 0; qi < ctx.queries.size(); qi++) {
                        subspace_evals_into_host(F128{ctx.queries[qi], 0ull}, ctx.log_cols, wk);
                        F128 pfx = fa_mul_host(ctx.beta, wts[qi]);
                        for (size_t i = 0; i < n_fixed; i++) {
                            F128 fac = f128_add_hd(
                                f128_one(),
                                fa_mul_host(all_rs[fixed_off + i], f128_add_hd(f128_one(), wk[i])));
                            pfx = fa_mul_host(pfx, fac);
                        }
                        novel_basis_evals_from_w_into_host(wk + n_fixed, c, tab.data());
                        for (size_t i = 0; i < w.size(); i++) {
                            w[i] = f128_add_hd(w[i], fa_mul_host(pfx, tab[i]));
                        }
                    }
                }
            }
            F128 residual_claim = f128_zero();
            for (size_t i = 0; i < ((size_t)1 << c); i++) {
                residual_claim = f128_add_hd(residual_claim, fa_mul_host(proof.yr[i], w[i]));
            }
            return f128_eq(residual_claim, claim)
                && ood_i == proof.ood_values.size()
                && claim_i == proof.claim_batch_grinding_nonces.size()
                && grid_i == proof.grids.size()
                && grid_i == proof.fold_grinding_nonces.size()
                && li + 1 == proof.openings.size()
                && li + 1 == proof.grinding_nonces.size()
                && li == proof.overflows.size()
                && li == proof.recursive_caps.size()
                && li == proof.consistency_batch_grinding_nonces.size();
        }

        if (li >= proof.overflows.size() || li >= proof.recursive_caps.size()) return false;
        const auto& overflow = proof.overflows[li];
        if (overflow.size() != k) return false;
        {
            std::vector<blake3_ch::ChF128> ov_ch(k);
            for (size_t i = 0; i < k; i++) ov_ch[i] = blake3_ch::ChF128{overflow[i].lo, overflow[i].hi};
            challenger.observe_f128_slice(ov_ch.data(), k);
        }
        const auto& cap = proof.recursive_caps[li];
        challenger.observe_bytes(cap.data(), cap.size());

        for (uint32_t o = 0; o < cfg.ood_samples[li + 1]; o++) {
            std::vector<blake3_ch::ChF128> pt_ch(c);
            challenger.sample_f128_vec(pt_ch.data(), c);
            std::vector<F128> pt(c);
            for (uint32_t i = 0; i < c; i++) pt[i] = F128{pt_ch[i].lo, pt_ch[i].hi};
            if (ood_i >= proof.ood_values.size() || claim_i >= proof.claim_batch_grinding_nonces.size()) return false;
            F128 y = proof.ood_values[ood_i++];
            challenger.observe_f128(blake3_ch::ChF128{y.lo, y.hi});
            blake3_ch::ChF128 beta_ch{};
            if (!challenger.verify_pow_and_sample_f128(
                    proof.claim_batch_grinding_nonces[claim_i++], cfg.claim_batch_grinding_bits[li + 1], &beta_ch)) {
                return false;
            }
            F128 beta{beta_ch.lo, beta_ch.hi};
            claim = f128_add_hd(claim, fa_mul_host(beta, y));
            contexts.push_back(Ctx{true, c, std::move(pt), 0, {}, {}, beta});
        }

        std::vector<blake3_ch::ChF128> q_words(cfg.queries[li]);
        if (!challenger.verify_pow_and_sample_f128_vec(
                q_nonce, cfg.grinding_bits[li], q_words.data(), cfg.queries[li])) {
            return false;
        }
        std::vector<size_t> q_sz = blake3_ch::stratified_queries_from_words(
            c + cfg.log_inv_rates[li], strat_depths[li], q_words.data(), cfg.queries[li]);
        std::vector<uint64_t> queries(q_sz.begin(), q_sz.end());

        uint32_t al_len = ceil_log2_u64(cfg.queries[li]);
        if (li >= proof.consistency_batch_grinding_nonces.size()) return false;
        std::vector<blake3_ch::ChF128> alpha_ch(al_len);
        if (!challenger.verify_pow_and_sample_f128_vec(
                proof.consistency_batch_grinding_nonces[li],
                cfg.consistency_batch_grinding_bits[li],
                alpha_ch.data(), al_len)) {
            return false;
        }
        std::vector<F128> alpha(al_len);
        for (uint32_t i = 0; i < al_len; i++) alpha[i] = F128{alpha_ch[i].lo, alpha_ch[i].hi};

        if (!verify_level_opens_host(*prev_cap, block_len, q_sz, op, expected_row_len, cap_depths[li])) {
            return false;
        }
        F128 enforced = batched_consistency_host(
            op.opened_rows_flat.data(), queries.size(), (size_t)op.row_len,
            queries.data(), gammas, overflow.data(), overflow.size(), c, alpha);
        if (claim_i >= proof.claim_batch_grinding_nonces.size()) return false;
        blake3_ch::ChF128 beta_ch{};
        if (!challenger.verify_pow_and_sample_f128(
                proof.claim_batch_grinding_nonces[claim_i++], cfg.claim_batch_grinding_bits[li + 1], &beta_ch)) {
            return false;
        }
        F128 beta{beta_ch.lo, beta_ch.hi};
        claim = f128_add_hd(claim, fa_mul_host(beta, enforced));
        contexts.push_back(Ctx{false, c, {}, c, std::move(queries), std::move(alpha), beta});
        prev_cap = &cap;
    }
    return false;
}

} // namespace fast_affine
