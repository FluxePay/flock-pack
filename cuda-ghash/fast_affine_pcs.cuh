// FastAffine PCS host/device API for Blackwell (sm_120).
//
// Exposes:
//   * 4-lane streaming L0 commit (commit_lane_major_streaming) fused with
//     blake3_merkle incremental CV hashing (zero 15 GiB codeword materialization)
//   * Pruned L0 query recomputation (eval_positions_from_lane_major_device)
//   * GPU lane statistics (compute_lane_statistics_device)
//   * Full recursive L1..L4 affine Ligerito prover (prove_affine_l0)
//   * Bincode v1 serialization matching LigeritoProof::from_affine /
//     BatchOpeningProofLigerito / Commitment in R1csProofCircuitMerged
//   * Clean wrappers for BLAKE3 Merkle, BLAKE3 PoW, and eq-table build so M3
//     (union_prove_ffi.cu / open_merged_union.cuh) shares one TU without
//     -rdc=true duplicate __global__ symbol collisions.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif

#include "blake3_challenger.hpp"
#include "f128.cuh"
#include "union_ffi.h"

namespace fast_affine {

// Optional device allocator hook (e.g. backed by M3's DeviceArena).
// When alloc == nullptr, falls back to cudaMalloc / cudaFree.
struct FastAffineAlloc {
    void* user_data = nullptr;
    cudaError_t (*alloc)(void* user_data, void** ptr, size_t bytes) = nullptr;
    cudaError_t (*release)(void* user_data, void* ptr) = nullptr;

    cudaError_t allocate(void** ptr, size_t bytes) const {
        if (bytes == 0) {
            *ptr = nullptr;
            return cudaSuccess;
        }
        if (alloc) return alloc(user_data, ptr, bytes);
        return cudaMalloc(ptr, bytes);
    }

    cudaError_t free(void* ptr) const {
        if (!ptr) return cudaSuccess;
        if (release) return release(user_data, ptr);
        return cudaFree(ptr);
    }
};

// Reusable device scratch for BLAKE3 PoW grinding (owned by caller / context).
struct FastAffinePowState {
    uint32_t* d_state_words = nullptr;
    unsigned long long* d_best = nullptr;

    cudaError_t init(const FastAffineAlloc& alloc = {});
    void free(const FastAffineAlloc& alloc = {});
};

struct FastAffineL0CommitResult {
    std::vector<uint8_t> initial_cap; // 2^cap_depth * 32 bytes
    uint64_t n_leaves = 0;
    uint32_t cap_depth = 0;
    uint32_t live_lanes = 0;
};

struct FastAffineOpening {
    std::vector<F128> opened_rows_flat; // num_rows * row_len
    uint64_t num_rows = 0;
    uint64_t row_len = 0;
    std::vector<uint8_t> merkle_proof_flat; // flat 32-byte sibling hashes
};

// Exact mirror of crates/flock-core/src/pcs/ligerito/affine.rs::AffineProof.
struct FastAffineProof {
    std::vector<uint8_t> initial_cap;
    std::vector<std::vector<uint8_t>> recursive_caps;
    std::vector<FastAffineOpening> openings;
    std::vector<std::array<F128, 5>> grids;
    std::vector<std::vector<F128>> overflows;
    std::vector<F128> yr;
    std::vector<F128> ood_values;
    std::vector<uint64_t> fold_grinding_nonces;
    std::vector<uint64_t> claim_batch_grinding_nonces;
    std::vector<uint64_t> consistency_batch_grinding_nonces;
    std::vector<uint64_t> grinding_nonces;
};

// ---- 4-Lane Streaming L0 Commit --------------------------------------------
//
// Encodes d_q[lane * 2^log_dim + col] (0 <= lane < num_lanes <= 64) 4 lanes
// at a time inside a transient 4 * 2^(log_dim + log_inv_rate) * 16 B tile
// (1.00 GiB at m=36) and incrementally absorbs into d_l0_tree (2*n_leaves - 1
// * 32 B = 1.00 GiB at m=36) using BLAKE3 non-root Merkle CVs.
// Returns 0 on success, non-zero status on error.
int commit_lane_major_streaming(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t cap_depth,
    uint8_t* d_l0_tree,
    FastAffineL0CommitResult& out,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0,
    bool skip_dead_lanes = true);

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
    F128* d_out_lane_major_cw = nullptr);

// Materializes full interleaved L0 codeword d_out_codeword (n_leaves * num_lanes)
// and builds d_l0_tree (reference / test helper; NOT used in m=36 production).
int commit_lane_major_materialized(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t cap_depth,
    F128* d_out_codeword,
    uint8_t* d_l0_tree,
    FastAffineL0CommitResult& out,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0,
    bool skip_dead_lanes = true);

// ---- Pruned L0 Query Recomputation & Merkle Extraction ---------------------
//
// Evaluates only `queries[0..num_queries]` directly from resident lane-major
// d_q without materializing the full L0 codeword.
// Output layout: out_rows_flat[qi * num_lanes + lane], trailing lanes
// [live_lanes, num_lanes) zeroed. If live_lanes == 0, auto-detects live prefix.
int eval_positions_from_lane_major_device(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t log_inv_rate,
    uint32_t num_lanes,
    uint32_t live_lanes,
    const uint64_t* queries,
    size_t num_queries,
    std::vector<F128>& out_rows_flat,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0);

// Extracts rows from a materialized position-major SoA codeword.
int gather_codeword_rows_device(
    const F128* d_codeword,
    uint32_t row_len,
    const uint64_t* queries,
    size_t num_queries,
    std::vector<F128>& out_rows_flat,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0);

// Extracts rows from a retained lane-major L0 codeword d_cw[lane * n_leaves + pos]
// for lanes 0..live_lanes, zero-filling trailing lanes [live_lanes, row_len).
int gather_lane_major_codeword_rows_device(
    const F128* d_codeword_lane_major,
    uint64_t n_leaves,
    uint32_t live_lanes,
    uint32_t row_len,
    const uint64_t* queries,
    size_t num_queries,
    std::vector<F128>& out_rows_flat,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0);

// Extracts capped per-query Merkle paths (d - cap_depth siblings per query,
// in sample order) from a device-resident flat Merkle tree.
int extract_capped_merkle_paths_device(
    const uint8_t* d_tree,
    uint64_t num_leaves,
    const uint64_t* queries,
    size_t num_queries,
    uint32_t cap_depth,
    std::vector<uint8_t>& out_paths_flat,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0);

// ---- L0 Lane Statistics (for open_batch_merged & prove_affine_l0) --------
//
// Computes stats[lane * (max_s + 1) + s] = <(X^s q_lane)_{<2^log_dim}, eq(col_point)>
// for lane in 0..num_lanes, s in 0..max_s on GPU from resident d_q.
int compute_lane_statistics_device(
    const F128* d_q,
    uint32_t log_dim,
    uint32_t num_lanes,
    uint32_t live_lanes,
    const F128* col_point,
    uint32_t max_s,
    std::vector<F128>& out_stats,
    const FastAffineAlloc& alloc = {},
    cudaStream_t stream = 0);

// ---- Recursive L1..L4 Affine Ligerito Prover (prove_affine_l0) ------------
//
// Matches crates/flock-core/src/pcs/ligerito/affine.rs::prove_affine_l0 for
// AffineL0::Lanes bit-for-bit.
//   * cfg: FlockPcsConfig (from PcsParams::ligerito_prover_config())
//   * challenger: Blake3Challenger positioned right before LABEL observation
//   * d_q: resident lane-major witness (num_lanes * 2^initial_log_msg_cols)
//   * d_l0_tree: resident L0 BLAKE3 Merkle tree
//   * point: evaluation point of length log_n = initial_k + initial_log_msg_cols
//   * gamma: scaling factor (F128{1, 0} in open_batch_merged)
//   * target: claimed value <q, gamma * eq(point)>
//   * seeded_stats: optional length-num_lanes vector <q_lane, eq(point[..c0])>
//   * d_l0_codeword: optional materialized L0 codeword (pass nullptr for streaming)
//   * live_lanes_hint: 0 to auto-detect live prefix, else upper bound on live lanes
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
    const FastAffineAlloc& alloc = {},
    FastAffinePowState* pow_state = nullptr,
    cudaStream_t stream = 0,
    const F128* d_l0_codeword = nullptr,
    uint32_t live_lanes_hint = 0,
    bool l0_codeword_lane_major = false);

// ---- Bincode v1 Serialization (R1csProofCircuitMerged compatible) ---------
void serialize_ligerito_proof_from_affine(
    const FastAffineProof& proof,
    std::vector<uint8_t>& out_bytes);

void serialize_batch_opening_proof_from_affine(
    const FastAffineProof& proof,
    std::vector<uint8_t>& out_bytes);

void serialize_pcs_commitment(
    const FlockPcsConfig& cfg,
    const std::vector<uint8_t>& initial_cap,
    std::vector<uint8_t>& out_bytes);

// ---- Shared Device Utility Wrappers (for M3 TU isolation) ------------------
int fa_blake3_merkle_tree(
    const uint8_t* d_data,
    uint8_t* d_tree,
    uint64_t num_leaves,
    size_t leaf_size,
    cudaStream_t stream = 0);

int fa_blake3_pow_grind(
    Blake3Challenger& ch,
    uint32_t bits,
    uint64_t& nonce_out,
    FastAffinePowState* pow_state = nullptr,
    cudaStream_t stream = 0);

int fa_blake3_pow_grind_below(
    Blake3Challenger& ch,
    uint64_t target,
    uint64_t& nonce_out,
    FastAffinePowState* pow_state = nullptr,
    cudaStream_t stream = 0);

int fa_blake3_pow_grind_and_sample_f128(
    Blake3Challenger& ch,
    uint32_t bits,
    uint64_t& nonce_out,
    F128& sample_out,
    FastAffinePowState* pow_state = nullptr,
    cudaStream_t stream = 0);

int fa_blake3_pow_grind_below_and_sample_f128(
    Blake3Challenger& ch,
    uint64_t target,
    uint64_t& nonce_out,
    F128& sample_out,
    FastAffinePowState* pow_state = nullptr,
    cudaStream_t stream = 0);

int fa_blake3_pow_grind_and_sample_f128_vec(
    Blake3Challenger& ch,
    uint32_t bits,
    uint64_t& nonce_out,
    F128* out_vec,
    size_t n,
    FastAffinePowState* pow_state = nullptr,
    cudaStream_t stream = 0);

int fa_build_eq_device(
    F128* d_out,
    const F128* h_challenges,
    int d,
    cudaStream_t stream = 0);

// ---- Host Reference Verifier (exact match to affine.rs::verify_affine_l0) --
bool verify_affine_l0_host(
    const FlockPcsConfig& cfg,
    const FastAffineProof& proof,
    const F128* point,
    F128 gamma,
    F128 target,
    const std::vector<uint8_t>& expected_initial_cap,
    Blake3Challenger& challenger);

} // namespace fast_affine
