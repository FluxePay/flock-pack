// GPU BLAKE3 Merkle tree & incremental CV leaf hashing for Blackwell (sm_120).
//
// Mirrors crates/flock-merkle/src/hashing.rs (Blake3MerkleHash) and
// crates/flock-merkle/src/lib.rs bit-for-bit:
//   * Flat layout: tree[0..num_leaves] = leaf CVs, then each parent level up
//     to root at tree[2*num_leaves - 2]; total 2*num_leaves - 1 32-byte nodes.
//   * Leaf hash: Hasher::new().update(leaf_bytes).finalize_non_root()
//     (CHUNK_START / CHUNK_END on single-chunk leaves; PARENT merges for
//     multi-chunk leaves > 1024 B; NEVER sets ROOT!).
//   * Parent hash: merge_subtrees_non_root(left_cv, right_cv, Mode::Hash)
//     = compress(IV, left_cv || right_cv, counter=0, block_len=64, flags=PARENT).
//   * Incremental 4-lane CV streaming: matches blake3_iv_hash(),
//     blake3_absorb_leaf_blocks(), and blake3_absorb_zero_leaf_blocks() for
//     single-chunk leaves <= 1024 B (e.g. 60 lanes * 16 B = 960 B at m=36).
#pragma once

#include <cstddef>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#ifndef B3M_HD
#ifdef __CUDACC__
#define B3M_HD __host__ __device__ __forceinline__
#define B3M_UNROLL _Pragma("unroll")
#else
#define B3M_HD inline
#define B3M_UNROLL
#endif
#endif

namespace blake3_merkle {

enum : uint32_t {
    IV0 = 0x6a09e667u,
    IV1 = 0xbb67ae85u,
    IV2 = 0x3c6ef372u,
    IV3 = 0xa54ff53au,
    IV4 = 0x510e527fu,
    IV5 = 0x9b05688cu,
    IV6 = 0x1f83d9abu,
    IV7 = 0x5be0cd19u,
};

enum : uint32_t {
    FLAG_CHUNK_START = 1u << 0,
    FLAG_CHUNK_END   = 1u << 1,
    FLAG_PARENT      = 1u << 2,
    FLAG_ROOT        = 1u << 3,
};

B3M_HD void load_iv(uint32_t out[8]) {
    out[0] = IV0; out[1] = IV1; out[2] = IV2; out[3] = IV3;
    out[4] = IV4; out[5] = IV5; out[6] = IV6; out[7] = IV7;
}

B3M_HD uint32_t rotr32(uint32_t x, int n) {
#ifdef __CUDA_ARCH__
    return __funnelshift_r(x, x, n);
#else
    return (x >> n) | (x << (32 - n));
#endif
}

B3M_HD void g_fn(uint32_t v[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    v[a] = v[a] + v[b] + mx;
    v[d] = rotr32(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + my;
    v[d] = rotr32(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 7);
}

B3M_HD void round_fn(uint32_t v[16], const uint32_t m[16]) {
    g_fn(v, 0, 4,  8, 12, m[0],  m[1]);
    g_fn(v, 1, 5,  9, 13, m[2],  m[3]);
    g_fn(v, 2, 6, 10, 14, m[4],  m[5]);
    g_fn(v, 3, 7, 11, 15, m[6],  m[7]);
    g_fn(v, 0, 5, 10, 15, m[8],  m[9]);
    g_fn(v, 1, 6, 11, 12, m[10], m[11]);
    g_fn(v, 2, 7,  8, 13, m[12], m[13]);
    g_fn(v, 3, 4,  9, 14, m[14], m[15]);
}

B3M_HD void permute_msg(uint32_t m[16]) {
    const uint32_t t[16] = {
        m[2],  m[6],  m[3],  m[10], m[7],  m[0],  m[4],  m[13],
        m[1],  m[11], m[12], m[5],  m[9],  m[14], m[15], m[8],
    };
B3M_UNROLL
    for (int i = 0; i < 16; i++) m[i] = t[i];
}

// Core BLAKE3 compression writing only the 8-word chaining value (v[0..7] ^ v[8..15]).
B3M_HD void compress8(const uint32_t cv[8], const uint32_t block_words[16],
                      uint32_t counter_lo, uint32_t counter_hi,
                      uint32_t block_len, uint32_t flags, uint32_t out_cv[8]) {
    uint32_t v[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        IV0, IV1, IV2, IV3, counter_lo, counter_hi, block_len, flags,
    };
    uint32_t m[16];
B3M_UNROLL
    for (int i = 0; i < 16; i++) m[i] = block_words[i];

B3M_UNROLL
    for (int r = 0; r < 7; r++) {
        round_fn(v, m);
        if (r + 1 < 7) permute_msg(m);
    }
B3M_UNROLL
    for (int i = 0; i < 8; i++) out_cv[i] = v[i] ^ v[i + 8];
}

// Core BLAKE3 compression returning the full 16-word output state.
B3M_HD void compress16(const uint32_t cv[8], const uint32_t block_words[16],
                       uint32_t counter_lo, uint32_t counter_hi,
                       uint32_t block_len, uint32_t flags, uint32_t out[16]) {
    uint32_t v[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        IV0, IV1, IV2, IV3, counter_lo, counter_hi, block_len, flags,
    };
    uint32_t m[16];
B3M_UNROLL
    for (int i = 0; i < 16; i++) m[i] = block_words[i];

B3M_UNROLL
    for (int r = 0; r < 7; r++) {
        round_fn(v, m);
        if (r + 1 < 7) permute_msg(m);
    }
B3M_UNROLL
    for (int i = 0; i < 8; i++) {
        out[i]     = v[i] ^ v[i + 8];
        out[i + 8] = v[i + 8] ^ cv[i];
    }
}

B3M_HD void load_block_words(const uint8_t* data, uint32_t valid_bytes, uint32_t m[16]) {
B3M_UNROLL
    for (int i = 0; i < 16; i++) m[i] = 0;
    uint32_t full_words = valid_bytes >> 2;
    for (uint32_t i = 0; i < full_words; i++) {
        const uint8_t* p = data + 4 * i;
        m[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    uint32_t rem = valid_bytes & 3u;
    if (rem > 0) {
        const uint8_t* p = data + 4 * full_words;
        uint32_t w = 0;
        for (uint32_t k = 0; k < rem; k++) w |= ((uint32_t)p[k]) << (8 * k);
        m[full_words] = w;
    }
}

B3M_HD void store_cv_bytes(const uint32_t cv[8], uint8_t* out) {
B3M_UNROLL
    for (int i = 0; i < 8; i++) {
        uint32_t w = cv[i];
        out[4 * i + 0] = (uint8_t)(w);
        out[4 * i + 1] = (uint8_t)(w >> 8);
        out[4 * i + 2] = (uint8_t)(w >> 16);
        out[4 * i + 3] = (uint8_t)(w >> 24);
    }
}

B3M_HD void load_cv_bytes(const uint8_t* in, uint32_t cv[8]) {
B3M_UNROLL
    for (int i = 0; i < 8; i++) {
        const uint8_t* p = in + 4 * i;
        cv[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
}

// Non-root parent merge: merge_subtrees_non_root(left, right, Mode::Hash).
B3M_HD void parent_cv(const uint32_t left[8], const uint32_t right[8], uint32_t out[8]) {
    uint32_t m[16];
B3M_UNROLL
    for (int i = 0; i < 8; i++) {
        m[i]     = left[i];
        m[i + 8] = right[i];
    }
    uint32_t iv[8];
    load_iv(iv);
    compress8(iv, m, 0u, 0u, 64u, FLAG_PARENT, out);
}

// Non-root leaf CV of arbitrary length: Hasher::new().update(data).finalize_non_root().
B3M_HD void hash_leaf_non_root(const uint8_t* data, size_t len, uint8_t out[32]) {
    if (len == 0) {
        uint32_t m[16] = {0};
        uint32_t iv[8], cv[8];
        load_iv(iv);
        compress8(iv, m, 0u, 0u, 0u, FLAG_CHUNK_START | FLAG_CHUNK_END, cv);
        store_cv_bytes(cv, out);
        return;
    }

    if (len <= 1024) {
        uint32_t cv[8];
        load_iv(cv);
        size_t num_blocks = (len + 63) / 64;
        for (size_t b = 0; b < num_blocks; b++) {
            size_t off = b * 64;
            uint32_t blen = (uint32_t)((len - off < 64) ? (len - off) : 64);
            uint32_t m[16];
            load_block_words(data + off, blen, m);
            uint32_t flags = (b == 0 ? FLAG_CHUNK_START : 0u) |
                             (b + 1 == num_blocks ? FLAG_CHUNK_END : 0u);
            compress8(cv, m, 0u, 0u, blen, flags, cv);
        }
        store_cv_bytes(cv, out);
        return;
    }

    uint32_t cv_stack[54][8];
    int stack_len = 0;
    uint64_t num_chunks = ((uint64_t)len + 1023ull) / 1024ull;

    for (uint64_t c = 0; c < num_chunks; c++) {
        size_t chunk_start = (size_t)(c * 1024ull);
        size_t chunk_len = len - chunk_start;
        if (chunk_len > 1024) chunk_len = 1024;
        size_t num_blocks = (chunk_len + 63) / 64;

        uint32_t cv[8];
        load_iv(cv);

        uint32_t c_lo = (uint32_t)c;
        uint32_t c_hi = (uint32_t)(c >> 32);
        for (size_t b = 0; b < num_blocks; b++) {
            size_t off = chunk_start + b * 64;
            uint32_t blen = (uint32_t)((len - off < 64) ? (len - off) : 64);
            uint32_t m[16];
            load_block_words(data + off, blen, m);
            uint32_t flags = (b == 0 ? FLAG_CHUNK_START : 0u) |
                             (b + 1 == num_blocks ? FLAG_CHUNK_END : 0u);
            compress8(cv, m, c_lo, c_hi, blen, flags, cv);
        }

        if (c + 1 < num_chunks) {
            uint64_t total_chunks = c + 1;
            while ((total_chunks & 1ull) == 0ull) {
                stack_len--;
                parent_cv(cv_stack[stack_len], cv, cv);
                total_chunks >>= 1;
            }
B3M_UNROLL
            for (int i = 0; i < 8; i++) cv_stack[stack_len][i] = cv[i];
            stack_len++;
        } else {
            while (stack_len > 0) {
                stack_len--;
                parent_cv(cv_stack[stack_len], cv, cv);
            }
            store_cv_bytes(cv, out);
        }
    }
}

B3M_HD void hash_pair_non_root(const uint8_t left[32], const uint8_t right[32], uint8_t out[32]) {
    uint32_t l[8], r[8], p[8];
    load_cv_bytes(left, l);
    load_cv_bytes(right, r);
    parent_cv(l, r, p);
    store_cv_bytes(p, out);
}

#ifdef __CUDACC__

// Initialize num_leaves chaining values to BLAKE3_IV (blake3_iv_hash).
static __global__ void init_cvs_kernel(uint32_t* __restrict__ d_cvs, uint64_t num_leaves) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves) return;
    uint32_t* dst = d_cvs + i * 8;
    dst[0] = IV0; dst[1] = IV1; dst[2] = IV2; dst[3] = IV3;
    dst[4] = IV4; dst[5] = IV5; dst[6] = IV6; dst[7] = IV7;
}

// Absorb one streaming block (1 <= valid_bytes <= 64) per leaf from contiguous
// `valid_bytes`-byte slices into pre-initialized leaf CVs (matches
// blake3_absorb_leaf_blocks).
static __global__ void absorb_contiguous_blocks_kernel(
    const uint8_t* __restrict__ d_data,
    uint32_t valid_bytes,
    uint32_t flags,
    uint32_t* __restrict__ d_cvs,
    uint64_t num_leaves)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves) return;
    uint32_t cv[8];
    uint32_t* cv_ptr = d_cvs + i * 8;
#pragma unroll
    for (int k = 0; k < 8; k++) cv[k] = cv_ptr[k];
    uint32_t m[16];
    load_block_words(d_data + i * (size_t)valid_bytes, valid_bytes, m);
    compress8(cv, m, 0u, 0u, valid_bytes, flags, cv);
#pragma unroll
    for (int k = 0; k < 8; k++) cv_ptr[k] = cv[k];
}

// Absorb up to 4 lane-major F128 lanes (active_lanes in 1..4) directly into
// leaf CVs with coalesced 128-bit loads and zero intermediate transpose buffer.
// Each lane array has length num_leaves (16 bytes per element).
static __global__ void absorb_lane_major_4_kernel(
    const uint4* __restrict__ lane0,
    const uint4* __restrict__ lane1,
    const uint4* __restrict__ lane2,
    const uint4* __restrict__ lane3,
    int active_lanes,
    uint32_t flags,
    uint32_t* __restrict__ d_cvs,
    uint64_t num_leaves)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves) return;

    uint32_t m[16] = {0};
    if (active_lanes >= 1) {
        uint4 v = lane0[i];
        m[0] = v.x; m[1] = v.y; m[2] = v.z; m[3] = v.w;
    }
    if (active_lanes >= 2) {
        uint4 v = lane1[i];
        m[4] = v.x; m[5] = v.y; m[6] = v.z; m[7] = v.w;
    }
    if (active_lanes >= 3) {
        uint4 v = lane2[i];
        m[8] = v.x; m[9] = v.y; m[10] = v.z; m[11] = v.w;
    }
    if (active_lanes >= 4) {
        uint4 v = lane3[i];
        m[12] = v.x; m[13] = v.y; m[14] = v.z; m[15] = v.w;
    }

    uint32_t cv[8];
    uint32_t* cv_ptr = d_cvs + i * 8;
#pragma unroll
    for (int k = 0; k < 8; k++) cv[k] = cv_ptr[k];

    compress8(cv, m, 0u, 0u, (uint32_t)(active_lanes * 16), flags, cv);

#pragma unroll
    for (int k = 0; k < 8; k++) cv_ptr[k] = cv[k];
}

struct LanePtrs8 {
    const uint4* p[8];
};

// Absorb up to 8 lane-major F128 lanes (total_lanes in 1..8) directly into
// leaf CVs in one kernel launch (1 or 2 BLAKE3 compressions per leaf), cutting
// d_cvs R/W traffic in half relative to 4-lane absorption.
// Any null lane pointer is treated as all-zero (avoids memset on dead lanes).
// When is_first is true, CVs are initialized from IV in registers (no d_cvs read).
static __global__ void absorb_lane_major_8_kernel(
    LanePtrs8 lanes,
    int total_lanes,
    bool is_first,
    bool is_last,
    uint32_t* __restrict__ d_cvs,
    uint64_t num_leaves)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves) return;

    uint32_t cv[8];
    uint4* cv4 = reinterpret_cast<uint4*>(d_cvs + i * 8);
    if (is_first) {
        load_iv(cv);
    } else {
        uint4 c0 = cv4[0];
        uint4 c1 = cv4[1];
        cv[0] = c0.x; cv[1] = c0.y; cv[2] = c0.z; cv[3] = c0.w;
        cv[4] = c1.x; cv[5] = c1.y; cv[6] = c1.z; cv[7] = c1.w;
    }

    auto load_block4 = [&](int base, int count, uint32_t m[16]) {
#pragma unroll
        for (int w = 0; w < 16; w++) m[w] = 0u;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (k < count && lanes.p[base + k] != nullptr) {
                uint4 v = lanes.p[base + k][i];
                m[k * 4 + 0] = v.x;
                m[k * 4 + 1] = v.y;
                m[k * 4 + 2] = v.z;
                m[k * 4 + 3] = v.w;
            }
        }
    };

    uint32_t m[16];
    if (total_lanes <= 4) {
        load_block4(0, total_lanes, m);
        uint32_t flags = (is_first ? FLAG_CHUNK_START : 0u) | (is_last ? FLAG_CHUNK_END : 0u);
        compress8(cv, m, 0u, 0u, (uint32_t)(total_lanes * 16), flags, cv);
    } else {
        load_block4(0, 4, m);
        uint32_t flags1 = is_first ? FLAG_CHUNK_START : 0u;
        compress8(cv, m, 0u, 0u, 64u, flags1, cv);

        int rem = total_lanes - 4;
        load_block4(4, rem, m);
        uint32_t flags2 = is_last ? FLAG_CHUNK_END : 0u;
        compress8(cv, m, 0u, 0u, (uint32_t)(rem * 16), flags2, cv);
    }

    cv4[0] = make_uint4(cv[0], cv[1], cv[2], cv[3]);
    cv4[1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
}

// Absorb an all-zero block of valid_bytes (1..64) into every leaf CV (matches
// blake3_absorb_zero_leaf_blocks).
static __global__ void absorb_zero_blocks_kernel(
    uint32_t valid_bytes,
    uint32_t flags,
    uint32_t* __restrict__ d_cvs,
    uint64_t num_leaves)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves) return;
    uint32_t cv[8];
    uint32_t* cv_ptr = d_cvs + i * 8;
#pragma unroll
    for (int k = 0; k < 8; k++) cv[k] = cv_ptr[k];
    uint32_t m[16] = {0};
    compress8(cv, m, 0u, 0u, valid_bytes, flags, cv);
#pragma unroll
    for (int k = 0; k < 8; k++) cv_ptr[k] = cv[k];
}

// General one-thread-per-leaf non-root BLAKE3 kernel for arbitrary leaf_size.
static __global__ void hash_merkle_leaves_kernel(
    const uint8_t* __restrict__ d_data,
    uint8_t* __restrict__ d_tree,
    uint64_t num_leaves,
    size_t leaf_size)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves) return;
    hash_leaf_non_root(d_data + i * leaf_size, leaf_size, d_tree + i * 32);
}

// Warp-staged leaf hashing for single-chunk leaves with leaf_size % 64 == 0
// and 64 <= leaf_size <= 1024 (including 960 B at m=36, 512 B, 1024 B).
// A warp owns 32 consecutive leaves and stages 64-byte blocks via coalesced
// uint4 loads into 32 * 17 shared u32 words (gcd(17, 32) = 1 -> bank-conflict-free).
static __global__ void hash_staged_merkle_leaves_64_kernel(
    const uint8_t* __restrict__ d_data,
    uint8_t* __restrict__ d_tree,
    uint64_t num_leaves,
    int leaf_size)
{
    extern __shared__ uint32_t sw[]; // (tpb/32) * 32 * 17 words
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t* s = sw + wid * (32 * 17);
    uint64_t warp0 = ((uint64_t)blockIdx.x * (blockDim.x >> 5) + wid) * 32ull;
    if (warp0 >= num_leaves) return;
    uint64_t myleaf = warp0 + (uint64_t)lane;

    uint32_t cv[8];
    load_iv(cv);

    int nblocks = leaf_size >> 6;
    for (int b = 0; b < nblocks; b++) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            int idx = it * 32 + lane; // 0..127: uint4s across 32 leaves
            int piece = idx >> 2;
            int off = idx & 3;
            uint64_t leaf = warp0 + (uint64_t)piece;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (leaf < num_leaves) {
                v = *reinterpret_cast<const uint4*>(
                    d_data + leaf * (size_t)leaf_size + (size_t)b * 64 + off * 16);
            }
            uint32_t* d = s + piece * 17 + off * 4;
            d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
        }
        __syncwarp();
        if (myleaf < num_leaves) {
            uint32_t m[16];
            const uint32_t* src = s + lane * 17;
#pragma unroll
            for (int j = 0; j < 16; j++) m[j] = src[j];
            uint32_t flags = (b == 0 ? FLAG_CHUNK_START : 0u) |
                             (b + 1 == nblocks ? FLAG_CHUNK_END : 0u);
            compress8(cv, m, 0u, 0u, 64u, flags, cv);
        }
        __syncwarp();
    }

    if (myleaf < num_leaves) {
        uint4* o = reinterpret_cast<uint4*>(d_tree + myleaf * 32);
        o[0] = make_uint4(cv[0], cv[1], cv[2], cv[3]);
        o[1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
    }
}

// One thread per parent node: non-root BLAKE3 parent merge (PARENT flag, 64 B).
static __global__ void hash_merkle_level_kernel(
    uint8_t* __restrict__ d_tree,
    uint64_t read_start,
    uint64_t write_start,
    uint64_t num_parents)
{
    uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_parents) return;
    const uint32_t* children = reinterpret_cast<const uint32_t*>(d_tree + (read_start + 2 * j) * 32);
    uint32_t* dst = reinterpret_cast<uint32_t*>(d_tree + (write_start + j) * 32);
    uint32_t m[16];
#pragma unroll
    for (int i = 0; i < 16; i++) m[i] = children[i];
    uint32_t iv[8], out[8];
    load_iv(iv);
    compress8(iv, m, 0u, 0u, 64u, FLAG_PARENT, out);
#pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = out[i];
}

// Build internal Merkle levels in d_tree assuming d_tree[0..num_leaves*32] is
// already populated with leaf CVs.
inline cudaError_t launch_merkle_from_leaves(
    uint8_t* d_tree,
    uint64_t num_leaves,
    cudaStream_t stream = 0,
    int tpb = 256)
{
    if (num_leaves == 0 || (num_leaves & (num_leaves - 1)) != 0) {
        return cudaErrorInvalidValue;
    }
    uint64_t read_start = 0;
    uint64_t read_len = num_leaves;
    while (read_len > 1) {
        uint64_t next = read_len >> 1;
        uint64_t write_start = read_start + read_len;
        uint64_t blocks = (next + (uint64_t)tpb - 1) / (uint64_t)tpb;
        hash_merkle_level_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(
            d_tree, read_start, write_start, next);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        read_start += read_len;
        read_len = next;
    }
    return cudaSuccess;
}

// Build full BLAKE3 Merkle tree in d_tree (2*num_leaves - 1 nodes) from
// contiguous leaf payload d_data (num_leaves * leaf_size bytes).
inline cudaError_t launch_merkle(
    const uint8_t* d_data,
    uint8_t* d_tree,
    uint64_t num_leaves,
    size_t leaf_size,
    cudaStream_t stream = 0,
    int tpb = 256)
{
    if (num_leaves == 0 || (num_leaves & (num_leaves - 1)) != 0) {
        return cudaErrorInvalidValue;
    }
    bool aligned16 = (reinterpret_cast<uintptr_t>(d_data) & 15u) == 0 &&
                     (reinterpret_cast<uintptr_t>(d_tree) & 15u) == 0;
    if (aligned16 && leaf_size >= 64 && leaf_size <= 1024 && (leaf_size % 64 == 0)) {
        int wpb = tpb >> 5;
        uint64_t warps = (num_leaves + 31ull) / 32ull;
        uint64_t blocks = (warps + (uint64_t)wpb - 1) / (uint64_t)wpb;
        size_t smem = (size_t)wpb * 32 * 17 * sizeof(uint32_t);
        hash_staged_merkle_leaves_64_kernel<<<(unsigned)blocks, tpb, smem, stream>>>(
            d_data, d_tree, num_leaves, (int)leaf_size);
    } else {
        uint64_t blocks = (num_leaves + (uint64_t)tpb - 1) / (uint64_t)tpb;
        hash_merkle_leaves_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(
            d_data, d_tree, num_leaves, leaf_size);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    return launch_merkle_from_leaves(d_tree, num_leaves, stream, tpb);
}

inline cudaError_t launch_init_cvs(uint32_t* d_cvs, uint64_t num_leaves, cudaStream_t stream = 0, int tpb = 256) {
    uint64_t blocks = (num_leaves + (uint64_t)tpb - 1) / (uint64_t)tpb;
    init_cvs_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(d_cvs, num_leaves);
    return cudaGetLastError();
}

inline cudaError_t launch_absorb_contiguous_blocks(
    const uint8_t* d_data,
    uint32_t valid_bytes,
    bool is_first,
    bool is_last,
    uint32_t* d_cvs,
    uint64_t num_leaves,
    cudaStream_t stream = 0,
    int tpb = 256)
{
    if (valid_bytes < 1 || valid_bytes > 64) return cudaErrorInvalidValue;
    uint32_t flags = (is_first ? FLAG_CHUNK_START : 0u) | (is_last ? FLAG_CHUNK_END : 0u);
    uint64_t blocks = (num_leaves + (uint64_t)tpb - 1) / (uint64_t)tpb;
    absorb_contiguous_blocks_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(
        d_data, valid_bytes, flags, d_cvs, num_leaves);
    return cudaGetLastError();
}

inline cudaError_t launch_absorb_lane_major_4(
    const void* lane0,
    const void* lane1,
    const void* lane2,
    const void* lane3,
    int active_lanes,
    bool is_first,
    bool is_last,
    uint32_t* d_cvs,
    uint64_t num_leaves,
    cudaStream_t stream = 0,
    int tpb = 256)
{
    if (active_lanes < 1 || active_lanes > 4) return cudaErrorInvalidValue;
    uint32_t flags = (is_first ? FLAG_CHUNK_START : 0u) | (is_last ? FLAG_CHUNK_END : 0u);
    uint64_t blocks = (num_leaves + (uint64_t)tpb - 1) / (uint64_t)tpb;
    absorb_lane_major_4_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(
        static_cast<const uint4*>(lane0),
        static_cast<const uint4*>(lane1),
        static_cast<const uint4*>(lane2),
        static_cast<const uint4*>(lane3),
        active_lanes, flags, d_cvs, num_leaves);
    return cudaGetLastError();
}

inline cudaError_t launch_absorb_lane_major_8(
    const void* const lane_ptrs[8],
    int total_lanes,
    bool is_first,
    bool is_last,
    uint32_t* d_cvs,
    uint64_t num_leaves,
    cudaStream_t stream = 0,
    int tpb = 256)
{
    if (total_lanes < 1 || total_lanes > 8) return cudaErrorInvalidValue;
    LanePtrs8 lp;
    for (int k = 0; k < 8; k++) {
        lp.p[k] = (k < total_lanes && lane_ptrs) ? static_cast<const uint4*>(lane_ptrs[k]) : nullptr;
    }
    uint64_t blocks = (num_leaves + (uint64_t)tpb - 1) / (uint64_t)tpb;
    absorb_lane_major_8_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(
        lp, total_lanes, is_first, is_last, d_cvs, num_leaves);
    return cudaGetLastError();
}

inline cudaError_t launch_absorb_zero_blocks(
    uint32_t valid_bytes,
    bool is_first,
    bool is_last,
    uint32_t* d_cvs,
    uint64_t num_leaves,
    cudaStream_t stream = 0,
    int tpb = 256)
{
    if (valid_bytes < 1 || valid_bytes > 64) return cudaErrorInvalidValue;
    uint32_t flags = (is_first ? FLAG_CHUNK_START : 0u) | (is_last ? FLAG_CHUNK_END : 0u);
    uint64_t blocks = (num_leaves + (uint64_t)tpb - 1) / (uint64_t)tpb;
    absorb_zero_blocks_kernel<<<(unsigned)blocks, tpb, 0, stream>>>(
        valid_bytes, flags, d_cvs, num_leaves);
    return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace blake3_merkle
