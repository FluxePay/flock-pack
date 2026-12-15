// GPU BLAKE3 Proof-of-Work grinding kernel for Blackwell (sm_120).
//
// Exact match to crates/flock-transcript/src/challenger.rs (HashKind::Blake3):
//   * Pre-image: 64-byte single-chunk block = state_digest[0..32] || nonce_le[32..40] || 0[40..64].
//   * Digest: blake3::hash(&pre) = compress8(IV, m, counter=0, block_len=64,
//                                          CHUNK_START | CHUNK_END | ROOT).
//   * Returns the globally smallest satisfying nonce (deterministic proof).
//   * Supports both leading-zero-bits (`bits` in 0..=256) and 64-bit target
//     (`u64::from_be_bytes(h[..8]) < target`, used by product_gkr fingerprint).
//   * Zero global static device buffers: callers pass a Blake3PowScratch (e.g.
//     owned by FlockUnionGpuContext) or use the RAII helper.
#pragma once

#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#include "blake3_merkle.cuh"
#include "blake3_challenger.hpp"

namespace blake3_pow {

__device__ __forceinline__ uint64_t digest_head_be64(const uint32_t out[8]) {
    uint32_t hi = __byte_perm(out[0], 0u, 0x0123u);
    uint32_t lo = __byte_perm(out[1], 0u, 0x0123u);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

__device__ __forceinline__ bool digest_has_leading_zero_bits(const uint32_t out[8], uint32_t bits) {
    if (bits == 0u) return true;
    if (bits <= 64u) {
        uint64_t head = digest_head_be64(out);
        return __clzll((long long)head) >= (int)bits;
    }
    uint32_t full_words = bits / 32u;
    uint32_t extra = bits % 32u;
    if (full_words > 8u || (full_words == 8u && extra > 0u)) return false;
    for (uint32_t i = 0; i < full_words; i++) {
        if (out[i] != 0u) return false;
    }
    if (extra > 0u) {
        uint32_t w_be = __byte_perm(out[full_words], 0u, 0x0123u);
        if ((w_be >> (32u - extra)) != 0u) return false;
    }
    return true;
}

__device__ __forceinline__ bool digest_is_below_target(const uint32_t out[8], uint64_t target) {
    return digest_head_be64(out) < target;
}

__global__ void search_blake3_pow_bits_kernel(
    const uint32_t* __restrict__ d_state_words,
    uint64_t start,
    uint64_t count,
    uint32_t bits,
    unsigned long long* __restrict__ d_best)
{
    uint32_t sw[8];
#pragma unroll
    for (int i = 0; i < 8; i++) sw[i] = d_state_words[i];

    uint64_t offset = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    constexpr uint32_t ROOT_FLAGS =
        blake3_merkle::FLAG_CHUNK_START | blake3_merkle::FLAG_CHUNK_END | blake3_merkle::FLAG_ROOT;

    uint32_t iv[8];
    blake3_merkle::load_iv(iv);
    for (; offset < count; offset += stride) {
        uint64_t nonce = start + offset;
        uint32_t m[16] = {
            sw[0], sw[1], sw[2], sw[3], sw[4], sw[5], sw[6], sw[7],
            (uint32_t)nonce, (uint32_t)(nonce >> 32), 0u, 0u, 0u, 0u, 0u, 0u
        };
        uint32_t out[8];
        blake3_merkle::compress8(iv, m, 0u, 0u, 64u, ROOT_FLAGS, out);
        if (digest_has_leading_zero_bits(out, bits)) {
            atomicMin(d_best, (unsigned long long)nonce);
        }
    }
}

__global__ void search_blake3_pow_below_kernel(
    const uint32_t* __restrict__ d_state_words,
    uint64_t start,
    uint64_t count,
    uint64_t target,
    unsigned long long* __restrict__ d_best)
{
    uint32_t sw[8];
#pragma unroll
    for (int i = 0; i < 8; i++) sw[i] = d_state_words[i];

    uint64_t offset = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    constexpr uint32_t ROOT_FLAGS =
        blake3_merkle::FLAG_CHUNK_START | blake3_merkle::FLAG_CHUNK_END | blake3_merkle::FLAG_ROOT;

    uint32_t iv[8];
    blake3_merkle::load_iv(iv);
    for (; offset < count; offset += stride) {
        uint64_t nonce = start + offset;
        uint32_t m[16] = {
            sw[0], sw[1], sw[2], sw[3], sw[4], sw[5], sw[6], sw[7],
            (uint32_t)nonce, (uint32_t)(nonce >> 32), 0u, 0u, 0u, 0u, 0u, 0u
        };
        uint32_t out[8];
        blake3_merkle::compress8(iv, m, 0u, 0u, 64u, ROOT_FLAGS, out);
        if (digest_is_below_target(out, target)) {
            atomicMin(d_best, (unsigned long long)nonce);
        }
    }
}

struct Scratch {
    uint32_t* d_state_words = nullptr;
    unsigned long long* d_best = nullptr;

    cudaError_t init() {
        if (d_state_words && d_best) return cudaSuccess;
        cudaError_t err = cudaMalloc(&d_state_words, 8 * sizeof(uint32_t));
        if (err != cudaSuccess) {
            d_state_words = nullptr;
            return err;
        }
        err = cudaMalloc(&d_best, sizeof(unsigned long long));
        if (err != cudaSuccess) {
            cudaFree(d_state_words);
            d_state_words = nullptr;
            d_best = nullptr;
            return err;
        }
        return cudaSuccess;
    }

    void free() {
        if (d_best) {
            cudaFree(d_best);
            d_best = nullptr;
        }
        if (d_state_words) {
            cudaFree(d_state_words);
            d_state_words = nullptr;
        }
    }
};

namespace detail {

inline cudaError_t upload_state_digest(
    const uint8_t state_digest[32],
    Scratch& scratch,
    cudaStream_t stream)
{
    cudaError_t err = scratch.init();
    if (err != cudaSuccess) return err;
    uint32_t sw[8];
    for (int i = 0; i < 8; i++) sw[i] = blake3_ch::rd_le32(state_digest + 4 * i);
    return cudaMemcpyAsync(scratch.d_state_words, sw, 8 * sizeof(uint32_t),
                           cudaMemcpyHostToDevice, stream);
}

inline uint64_t chunk_for_expected(uint64_t expected_hashes) {
    if (expected_hashes <= (1ull << 14)) return 1ull << 16;
    if (expected_hashes <= (1ull << 20)) return 1ull << 20;
    return 1ull << 22;
}

} // namespace detail

// Device-accelerated search for the globally smallest nonce with >= bits
// leading zeros, using the provided Scratch and stream. Does NOT touch
// challenger; see grind_pow_device() below for transcript-absorbing entry.
inline cudaError_t search_nonce_bits_device(
    const uint8_t state_digest[32],
    uint32_t bits,
    uint64_t& nonce_out,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    if (bits > 256u) return cudaErrorInvalidValue;
    if (bits == 0u) {
        nonce_out = 0ull;
        return cudaSuccess;
    }
    cudaError_t err = detail::upload_state_digest(state_digest, scratch, stream);
    if (err != cudaSuccess) return err;

    uint64_t expected = 1ull << (bits < 63u ? bits : 63u);
    uint64_t chunk = detail::chunk_for_expected(expected);
    uint64_t start = 0;

    for (;;) {
        unsigned long long init_best = ULLONG_MAX;
        err = cudaMemcpyAsync(scratch.d_best, &init_best, sizeof(init_best),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;

        uint64_t remain = UINT64_MAX - start;
        uint64_t count = (remain >= chunk) ? chunk : (remain + 1ull);
        int tpb = 256;
        uint64_t grid = (count + (uint64_t)tpb - 1ull) / (uint64_t)tpb;
        if (grid > 2048ull) grid = 2048ull;
        search_blake3_pow_bits_kernel<<<(unsigned)grid, tpb, 0, stream>>>(
            scratch.d_state_words, start, count, bits, scratch.d_best);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        unsigned long long best = ULLONG_MAX;
        err = cudaMemcpyAsync(&best, scratch.d_best, sizeof(best),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;

        if (best != ULLONG_MAX) {
            nonce_out = (uint64_t)best;
            return cudaSuccess;
        }
        if (remain < chunk) return cudaErrorInvalidValue;
        start += count;
    }
}

inline cudaError_t search_nonce_below_device(
    const uint8_t state_digest[32],
    uint64_t target,
    uint64_t& nonce_out,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    if (target == 0ull) return cudaErrorInvalidValue;
    if (target == UINT64_MAX) {
        nonce_out = 0ull;
        return cudaSuccess;
    }
    cudaError_t err = detail::upload_state_digest(state_digest, scratch, stream);
    if (err != cudaSuccess) return err;

    uint64_t expected = UINT64_MAX / target;
    uint64_t chunk = detail::chunk_for_expected(expected);
    uint64_t start = 0;

    for (;;) {
        unsigned long long init_best = ULLONG_MAX;
        err = cudaMemcpyAsync(scratch.d_best, &init_best, sizeof(init_best),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;

        uint64_t remain = UINT64_MAX - start;
        uint64_t count = (remain >= chunk) ? chunk : (remain + 1ull);
        int tpb = 256;
        uint64_t grid = (count + (uint64_t)tpb - 1ull) / (uint64_t)tpb;
        if (grid > 2048ull) grid = 2048ull;
        search_blake3_pow_below_kernel<<<(unsigned)grid, tpb, 0, stream>>>(
            scratch.d_state_words, start, count, target, scratch.d_best);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        unsigned long long best = ULLONG_MAX;
        err = cudaMemcpyAsync(&best, scratch.d_best, sizeof(best),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;

        if (best != ULLONG_MAX) {
            nonce_out = (uint64_t)best;
            return cudaSuccess;
        }
        if (remain < chunk) return cudaErrorInvalidValue;
        start += count;
    }
}

// Transcript-integrated GPU PoW grind (leading-zero bits).
// Uses host scan for tiny bit counts (<= 10 bits, <= 1024 expected hashes)
// to avoid kernel launch overhead, and GPU kernel for >= 11 bits.
inline cudaError_t grind_pow_device(
    Blake3Challenger& challenger,
    uint32_t bits,
    uint64_t& nonce_out,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    if (bits > 256u) return cudaErrorInvalidValue;
    if (bits == 0u) {
        nonce_out = 0ull;
    } else if (bits <= 10u) {
        nonce_out = challenger.grind_pow(bits);
        return cudaSuccess;
    } else {
        uint8_t sd[32];
        challenger.state_digest(sd);
        cudaError_t err = search_nonce_bits_device(sd, bits, nonce_out, scratch, stream);
        if (err != cudaSuccess) return err;
    }
    uint8_t nb[8];
    blake3_ch::le64(nb, nonce_out);
    challenger.observe_bytes(nb, 8);
    return cudaSuccess;
}

inline cudaError_t grind_pow_below_device(
    Blake3Challenger& challenger,
    uint64_t target,
    uint64_t& nonce_out,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    if (target == 0ull) return cudaErrorInvalidValue;
    uint64_t expected = UINT64_MAX / target;
    if (expected <= 1024ull) {
        uint8_t sd[32];
        challenger.state_digest(sd);
        uint64_t n = 0;
        if (target < UINT64_MAX) {
            while (!blake3_ch::pow_is_below_target(sd, n, target)) n++;
        }
        nonce_out = n;
    } else {
        uint8_t sd[32];
        challenger.state_digest(sd);
        cudaError_t err = search_nonce_below_device(sd, target, nonce_out, scratch, stream);
        if (err != cudaSuccess) return err;
    }
    uint8_t nb[8];
    blake3_ch::le64(nb, nonce_out);
    challenger.observe_bytes(nb, 8);
    return cudaSuccess;
}

inline cudaError_t grind_pow_and_sample_f128_device(
    Blake3Challenger& challenger,
    uint32_t bits,
    uint64_t& nonce_out,
    blake3_ch::ChF128& sample_out,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    cudaError_t err = grind_pow_device(challenger, bits, nonce_out, scratch, stream);
    if (err != cudaSuccess) return err;
    sample_out = challenger.sample_f128();
    return cudaSuccess;
}

inline cudaError_t grind_pow_below_and_sample_f128_device(
    Blake3Challenger& challenger,
    uint64_t target,
    uint64_t& nonce_out,
    blake3_ch::ChF128& sample_out,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    cudaError_t err = grind_pow_below_device(challenger, target, nonce_out, scratch, stream);
    if (err != cudaSuccess) return err;
    sample_out = challenger.sample_f128();
    return cudaSuccess;
}

inline cudaError_t grind_pow_and_sample_f128_vec_device(
    Blake3Challenger& challenger,
    uint32_t bits,
    uint64_t& nonce_out,
    blake3_ch::ChF128* out_vec,
    size_t n,
    Scratch& scratch,
    cudaStream_t stream = 0)
{
    cudaError_t err = grind_pow_device(challenger, bits, nonce_out, scratch, stream);
    if (err != cudaSuccess) return err;
    challenger.sample_f128_vec(out_vec, n);
    return cudaSuccess;
}

} // namespace blake3_pow
