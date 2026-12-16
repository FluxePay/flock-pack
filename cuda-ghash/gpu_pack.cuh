#pragma once
// ============================================================================
// Direct-to-d_q 32-Row Bit-Sliced GPU GateProgram Witness Packer (`gpu_pack.cuh`)
//
// Evaluates compact straight-line boolean GatePrograms directly on the GPU
// using 32-row bit-sliced `uint32_t` planes per thread (1,024 rows per warp),
// 16-byte aligned PackedGate16 descriptors, 4-way unrolled source XORs, and
// warp-ballot input/output bit-matrix transposes for 100% coalesced `F128`
// writes into `d_q` (and optionally `(d_a, d_b)` in the same pass when
// `WRITE_AB == true` so zerocheck skips `eval_ab` completely).
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

#include "f128.cuh"
#include "union_ffi.h"

namespace flock_union {

static constexpr uint8_t GPACK_TAG_INPUT   = 0u;
static constexpr uint8_t GPACK_TAG_LINEAR  = 1u;
static constexpr uint8_t GPACK_TAG_PRODUCT = 2u;
static constexpr uint8_t GPACK_TAG_ZERO    = 3u;

// 16-byte aligned device gate descriptor with precomputed source offset.
// Loaded in a single 128-bit `LDG.E.128` (`uint4`).
struct alignas(16) PackedGate16 {
    uint32_t tag_lens;   // tag | (len0 << 8) | (len1 << 16)
    uint32_t expr_dsts;  // expr0_dst | (expr1_dst << 16)
    uint32_t gate_dst;   // gate_dst
    uint32_t src_off;    // starting index in d_sources
};

struct GpuPackProgramDev {
    PackedGate16* d_gates = nullptr;
    uint16_t*     d_sources = nullptr;
    uint64_t      dense_word_start = 0;
    uint32_t      n_t = 0;
    uint32_t      real_used_words = 0;
    uint32_t      gates_len = 0;
    uint32_t      num_regs = 0;
    uint32_t      input_u32s = 0;
    bool          enabled = false;
};

// Dynamic SMEM base sizes (excluding optional `s_regs[num_regs][32]`):
//   WRITE_AB == false: s_planes_z[32][33] + s_q_z[3][32][32] = 16,512 B (q==3 written directly)
//   WRITE_AB == true : 3 * s_planes[32][33] + 3 * s_q[3][32][32] = 49,536 B (2 blocks/SM on Blackwell 101 KiB)
static constexpr uint32_t GPACK_SMEM_U32S    = 32u * 33u + 3u * 32u * 32u;          // 4,128 u32s
static constexpr uint32_t GPACK_SMEM_BYTES   = GPACK_SMEM_U32S * sizeof(uint32_t);  // 16,512 B
static constexpr uint32_t GPACK_AB_SMEM_U32S = 3u * GPACK_SMEM_U32S;                // 12,384 u32s
static constexpr uint32_t GPACK_AB_SMEM_BYTES = GPACK_AB_SMEM_U32S * sizeof(uint32_t); // 49,536 B

template <bool USE_SMEM_REGS, bool WRITE_AB>
__global__ void __launch_bounds__(32, WRITE_AB ? 2 : 4) gpu_pack_bitslice_warp_kernel(
    const PackedGate16* __restrict__ d_gates,
    const uint16_t* __restrict__ d_sources,
    const uint32_t* __restrict__ d_inputs,
    uint32_t* __restrict__ d_reg_scratch,
    F128* __restrict__ d_q_slot,
    F128* __restrict__ d_a_slot,
    F128* __restrict__ d_b_slot,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t gates_len,
    uint32_t num_regs,
    uint32_t input_u32s)
{
    extern __shared__ uint32_t smem[];
    uint32_t (*s_planes_z)[33] = reinterpret_cast<uint32_t (*)[33]>(smem);
    uint32_t (*s_q_z)[32][32]  = reinterpret_cast<uint32_t (*)[32][32]>(smem + 32u * 33u);

    uint32_t (*s_planes_a)[33] = nullptr;
    uint32_t (*s_q_a)[32][32]  = nullptr;
    uint32_t (*s_planes_b)[33] = nullptr;
    uint32_t (*s_q_b)[32][32]  = nullptr;
    if constexpr (WRITE_AB) {
        s_planes_a = reinterpret_cast<uint32_t (*)[33]>(smem + GPACK_SMEM_U32S);
        s_q_a      = reinterpret_cast<uint32_t (*)[32][32]>(smem + GPACK_SMEM_U32S + 32u * 33u);
        s_planes_b = reinterpret_cast<uint32_t (*)[33]>(smem + 2u * GPACK_SMEM_U32S);
        s_q_b      = reinterpret_cast<uint32_t (*)[32][32]>(smem + 2u * GPACK_SMEM_U32S + 32u * 33u);
    }

    uint32_t* __restrict__ regs = USE_SMEM_REGS
        ? (smem + (WRITE_AB ? GPACK_AB_SMEM_U32S : GPACK_SMEM_U32S))
        : (d_reg_scratch + (uint64_t)blockIdx.x * (uint64_t)num_regs * 32ull);

    const uint32_t lane = threadIdx.x; // 0..31
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t total_tiles = (n_t + 1023u) >> 10;
    const uint32_t num_input_regs = input_u32s * 32u;
    const uint32_t init_input_regs = (num_input_regs < num_regs) ? num_input_regs : num_regs;

    auto eval_xor = [&](uint32_t src_off, uint32_t len) __attribute__((always_inline)) -> uint32_t {
        uint32_t x = 0u;
        uint32_t k = 0u;
        for (; k + 4u <= len; k += 4u) {
            const uint32_t s0 = (uint32_t)__ldg(d_sources + src_off + k);
            const uint32_t s1 = (uint32_t)__ldg(d_sources + src_off + k + 1u);
            const uint32_t s2 = (uint32_t)__ldg(d_sources + src_off + k + 2u);
            const uint32_t s3 = (uint32_t)__ldg(d_sources + src_off + k + 3u);
            const uint32_t v0 = regs[(s0 << 5) | lane];
            const uint32_t v1 = regs[(s1 << 5) | lane];
            const uint32_t v2 = regs[(s2 << 5) | lane];
            const uint32_t v3 = regs[(s3 << 5) | lane];
            x ^= v0 ^ v1 ^ v2 ^ v3;
        }
        for (; k < len; ++k) {
            const uint32_t s0 = (uint32_t)__ldg(d_sources + src_off + k);
            x ^= regs[(s0 << 5) | lane];
        }
        return x;
    };

    auto transpose_plane32 = [&](uint32_t v) __attribute__((always_inline)) -> uint32_t {
        uint32_t my_word = 0u;
        #pragma unroll
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t b = __ballot_sync(0xFFFFFFFFu, (v >> r) & 1u);
            if (lane == r) {
                my_word = b;
            }
        }
        return my_word;
    };

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t tile_row_base = tile << 10;
        const uint32_t rows_rem = n_t - tile_row_base;
        const uint32_t active_lanes = (rows_rem >= 1024u) ? 32u : ((rows_rem + 31u) >> 5);
        const uint32_t lane_row_base = tile_row_base + (lane << 5);
        const uint32_t one_plane = (lane_row_base >= n_t)
            ? 0u
            : ((n_t - lane_row_base >= 32u) ? 0xFFFFFFFFu : ((1u << (n_t - lane_row_base)) - 1u));

        // 1. Transpose 32-row input chunks into bit-sliced `regs[r * 32 + lane]`.
        for (uint32_t w = 0u; w < input_u32s; ++w) {
            const uint32_t r_base = w << 5;
            const uint32_t r_cnt = (r_base + 32u <= init_input_regs) ? 32u : (init_input_regs - r_base);
            for (uint32_t k = 0u; k < active_lanes; ++k) {
                const uint32_t row = tile_row_base + (k << 5) + lane;
                const uint32_t in_word = (row < n_t)
                    ? __ldg(d_inputs + (uint64_t)row * (uint64_t)input_u32s + w)
                    : 0u;
                #pragma unroll
                for (uint32_t b = 0u; b < 32u; ++b) {
                    const uint32_t plane = __ballot_sync(0xFFFFFFFFu, (in_word >> b) & 1u);
                    if (lane == k) {
                        s_planes_z[b][k] = plane;
                    }
                }
            }
            __syncwarp();
            for (uint32_t b = 0u; b < r_cnt; ++b) {
                regs[((r_base + b) << 5) | lane] =
                    (lane < active_lanes) ? s_planes_z[b][lane] : 0u;
            }
        }
        for (uint32_t r = init_input_regs; r < num_regs; ++r) {
            regs[(r << 5) | lane] = 0u;
        }

        // 2. Evaluate straight-line GateProgram in 128-gate (= 1 F128 word) blocks.
        for (uint32_t word = 0u; word < real_used_words; ++word) {
            const uint32_t w_gate_base = word << 7;
            const uint64_t word_off = (uint64_t)word * (uint64_t)n_t + tile_row_base;
            F128* __restrict__ word_dst_q = d_q_slot + word_off;
            F128* __restrict__ word_dst_a = WRITE_AB ? (d_a_slot + word_off) : nullptr;
            F128* __restrict__ word_dst_b = WRITE_AB ? (d_b_slot + word_off) : nullptr;

            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t q_gate_base = w_gate_base + (q << 5);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint32_t i = q_gate_base + j;
                    uint32_t z_plane = 0u;
                    uint32_t a_plane = 0u;
                    uint32_t b_plane = 0u;
                    if (i < gates_len) {
                        const uint4 g4 = __ldg(reinterpret_cast<const uint4*>(d_gates + i));
                        const uint32_t tag = g4.x & 0xFFu;
                        const uint32_t len0 = (g4.x >> 8) & 0xFFu;
                        const uint32_t len1 = (g4.x >> 16) & 0xFFu;
                        const uint32_t expr0_dst = g4.y & 0xFFFFu;
                        const uint32_t expr1_dst = g4.y >> 16;
                        const uint32_t gate_dst = g4.z;
                        const uint32_t src_off = g4.w;

                        if (tag == GPACK_TAG_INPUT) {
                            z_plane = regs[(gate_dst << 5) | lane];
                            if constexpr (WRITE_AB) {
                                a_plane = z_plane;
                                b_plane = z_plane;
                            }
                        } else if (tag == GPACK_TAG_LINEAR) {
                            const uint32_t x = eval_xor(src_off, len0);
                            if (expr0_dst != sink_reg) {
                                regs[(expr0_dst << 5) | lane] = x;
                            }
                            z_plane = x & one_plane;
                            if (gate_dst != sink_reg && gate_dst != expr0_dst) {
                                regs[(gate_dst << 5) | lane] = z_plane;
                            }
                            if constexpr (WRITE_AB) {
                                a_plane = x;
                                b_plane = one_plane;
                            }
                        } else if (tag == GPACK_TAG_PRODUCT) {
                            const uint32_t x = eval_xor(src_off, len0);
                            if (expr0_dst != sink_reg) {
                                regs[(expr0_dst << 5) | lane] = x;
                            }
                            const uint32_t y = eval_xor(src_off + len0, len1);
                            if (expr1_dst != sink_reg) {
                                regs[(expr1_dst << 5) | lane] = y;
                            }
                            z_plane = x & y;
                            if (gate_dst != sink_reg) {
                                regs[(gate_dst << 5) | lane] = z_plane;
                            }
                            if constexpr (WRITE_AB) {
                                a_plane = x;
                                b_plane = y;
                            }
                        } else {
                            const uint32_t x = eval_xor(src_off, len0);
                            if (expr0_dst != sink_reg) {
                                regs[(expr0_dst << 5) | lane] = x;
                            }
                            z_plane = 0u;
                            if constexpr (WRITE_AB) {
                                a_plane = one_plane;
                                b_plane = x;
                            }
                        }
                    }
                    s_planes_z[j][lane] = z_plane;
                    if constexpr (WRITE_AB) {
                        s_planes_a[j][lane] = a_plane;
                        s_planes_b[j][lane] = b_plane;
                    }
                }
                __syncwarp();

                // Transpose 32 gates x 32 rows per active lane via warp ballot.
                // Store q=0..2 in SMEM and write coalesced F128s directly on q==3.
                if (q < 3u) {
                    for (uint32_t k = 0u; k < active_lanes; ++k) {
                        s_q_z[q][k][lane] = transpose_plane32(s_planes_z[lane][k]);
                        if constexpr (WRITE_AB) {
                            s_q_a[q][k][lane] = transpose_plane32(s_planes_a[lane][k]);
                            s_q_b[q][k][lane] = transpose_plane32(s_planes_b[lane][k]);
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < active_lanes; ++k) {
                        const uint32_t my_z = transpose_plane32(s_planes_z[lane][k]);
                        const uint32_t my_a = WRITE_AB ? transpose_plane32(s_planes_a[lane][k]) : 0u;
                        const uint32_t my_b = WRITE_AB ? transpose_plane32(s_planes_b[lane][k]) : 0u;
                        const uint32_t local_row = (k << 5) + lane;
                        if (tile_row_base + local_row < n_t) {
                            const uint64_t lo_z =
                                ((uint64_t)s_q_z[1][k][lane] << 32) | (uint64_t)s_q_z[0][k][lane];
                            const uint64_t hi_z =
                                ((uint64_t)my_z << 32) | (uint64_t)s_q_z[2][k][lane];
                            word_dst_q[local_row] = F128{lo_z, hi_z};
                            if constexpr (WRITE_AB) {
                                const uint64_t lo_a =
                                    ((uint64_t)s_q_a[1][k][lane] << 32) | (uint64_t)s_q_a[0][k][lane];
                                const uint64_t hi_a =
                                    ((uint64_t)my_a << 32) | (uint64_t)s_q_a[2][k][lane];
                                word_dst_a[local_row] = F128{lo_a, hi_a};
                                const uint64_t lo_b =
                                    ((uint64_t)s_q_b[1][k][lane] << 32) | (uint64_t)s_q_b[0][k][lane];
                                const uint64_t hi_b =
                                    ((uint64_t)my_b << 32) | (uint64_t)s_q_b[2][k][lane];
                                word_dst_b[local_row] = F128{lo_b, hi_b};
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}

inline uint64_t compute_gpu_pack_scratch_u32s(
    uint32_t n_t,
    uint32_t num_regs,
    int max_smem_optin,
    int sm_count,
    int l2_bytes,
    bool write_ab = false,
    uint64_t max_bytes = (128ull << 20))
{
    if (n_t == 0 || num_regs == 0) return 0ull;
    const size_t max_smem = (max_smem_optin > 49152) ? (size_t)max_smem_optin : 49152ull;
    const size_t base_smem = write_ab ? (size_t)GPACK_AB_SMEM_BYTES : (size_t)GPACK_SMEM_BYTES;
    const size_t smem_need = base_smem + (size_t)num_regs * 32ull * sizeof(uint32_t);
    if (smem_need <= max_smem) {
        return 0ull; // Fits entirely in shared memory
    }
    const uint32_t total_tiles = (n_t + 1023u) >> 10;
    const uint64_t u32s_per_warp = (uint64_t)num_regs * 32ull;
    const uint64_t bytes_per_warp = u32s_per_warp * sizeof(uint32_t);
    const uint32_t by_mem = (uint32_t)std::max<uint64_t>(1ull, max_bytes / bytes_per_warp);
    const uint32_t target_warps = std::max<uint32_t>(
        (uint32_t)std::max(sm_count, 32) * 2u,
        (l2_bytes > 0) ? (uint32_t)std::max<uint64_t>(1ull, (uint64_t)l2_bytes / bytes_per_warp) : 64u);
    const uint32_t grid = std::min<uint32_t>(total_tiles, std::min<uint32_t>(by_mem, target_warps));
    return (uint64_t)grid * u32s_per_warp;
}

inline cudaError_t launch_gpu_pack_gate_program(
    const GpuPackProgramDev& prog,
    const uint32_t* d_inputs,
    F128* d_q,
    F128* d_a,
    F128* d_b,
    uint32_t* d_global_reg_scratch,
    uint64_t global_reg_scratch_u32s,
    int max_smem_optin,
    int sm_count,
    cudaStream_t stream)
{
    if (!prog.enabled || prog.n_t == 0 || prog.real_used_words == 0) {
        return cudaSuccess;
    }
    const bool write_ab = (d_a != nullptr && d_b != nullptr);
    F128* d_q_slot = d_q + prog.dense_word_start;
    F128* d_a_slot = write_ab ? (d_a + prog.dense_word_start) : nullptr;
    F128* d_b_slot = write_ab ? (d_b + prog.dense_word_start) : nullptr;
    const uint32_t total_tiles = (prog.n_t + 1023u) >> 10;
    const size_t max_smem = (max_smem_optin > 49152) ? (size_t)max_smem_optin : 49152ull;
    const size_t base_smem = write_ab ? (size_t)GPACK_AB_SMEM_BYTES : (size_t)GPACK_SMEM_BYTES;
    const size_t smem_need = base_smem + (size_t)prog.num_regs * 32ull * sizeof(uint32_t);

    if (smem_need <= max_smem) {
        if (write_ab) {
            gpu_pack_bitslice_warp_kernel<true, true><<<total_tiles, 32, smem_need, stream>>>(
                prog.d_gates, prog.d_sources, d_inputs, nullptr,
                d_q_slot, d_a_slot, d_b_slot,
                prog.n_t, prog.real_used_words, prog.gates_len,
                prog.num_regs, prog.input_u32s);
        } else {
            gpu_pack_bitslice_warp_kernel<true, false><<<total_tiles, 32, smem_need, stream>>>(
                prog.d_gates, prog.d_sources, d_inputs, nullptr,
                d_q_slot, nullptr, nullptr,
                prog.n_t, prog.real_used_words, prog.gates_len,
                prog.num_regs, prog.input_u32s);
        }
        return cudaGetLastError();
    }

    if (base_smem > max_smem) {
        return cudaErrorInvalidConfiguration;
    }
    const uint64_t u32s_per_warp = (uint64_t)prog.num_regs * 32ull;
    uint32_t max_warps = (uint32_t)(global_reg_scratch_u32s / u32s_per_warp);
    if (max_warps == 0) return cudaErrorMemoryAllocation;
    const uint32_t cap = std::min<uint32_t>(max_warps, (uint32_t)std::max(sm_count, 32) * 4u);
    const unsigned grid = (total_tiles < cap) ? total_tiles : cap;
    if (write_ab) {
        gpu_pack_bitslice_warp_kernel<false, true><<<grid, 32, base_smem, stream>>>(
            prog.d_gates, prog.d_sources, d_inputs, d_global_reg_scratch,
            d_q_slot, d_a_slot, d_b_slot,
            prog.n_t, prog.real_used_words, prog.gates_len,
            prog.num_regs, prog.input_u32s);
    } else {
        gpu_pack_bitslice_warp_kernel<false, false><<<grid, 32, base_smem, stream>>>(
            prog.d_gates, prog.d_sources, d_inputs, d_global_reg_scratch,
            d_q_slot, nullptr, nullptr,
            prog.n_t, prog.real_used_words, prog.gates_len,
            prog.num_regs, prog.input_u32s);
    }
    return cudaGetLastError();
}

} // namespace flock_union
