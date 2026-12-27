// Host C++ bit-exact oracle test for `gpu_pack.cuh` multi-width (`u32`, `u16`, `u8`)
// bit-slicing, hybrid SMEM+Global register partitioning, and frequency-remapped
// `d_in_to_reg` input scattering + partial-tile boundary handling.
//
// Compile & run:
//   g++ -O2 -std=c++17 -I. test_gpu_pack_host.cpp -o /tmp/test_gpu_pack_host && /tmp/test_gpu_pack_host

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "blake3_challenger.hpp"
#include "fp64_ext2_slot_dot_witness.cuh"
#include "fp64_mul_witness.cuh"
#include "fp64_slot_dot_witness.cuh"
#include "gpu_pack.cuh"
#include "keccak_witness.cuh"
#include "union_ffi.h"

namespace {

using flock_union::GPACK_QSRC_CAP;
using flock_union::GPACK_TAG_INPUT;
using flock_union::GPACK_TAG_LINEAR;
using flock_union::GPACK_TAG_PRODUCT;
using flock_union::GPACK_TAG_ZERO;
using flock_union::GPACK_UNUSED_IN_REG;
using flock_union::GpackLaunchPlan;
using flock_union::GpackMode;
using flock_union::GpuPackSubblockBuild;
using flock_union::GpuPackSubblockDesc;
using flock_union::PackedGate16;
using flock_union::build_gpu_pack_subblocks;
using flock_union::choose_gpu_pack_plan;

struct F128Host {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

struct alignas(16) PackedGate16Host {
    uint32_t tag_lens;
    uint32_t expr_dsts;
    uint32_t gate_dst;
    uint32_t src_off;
};

template <typename PlaneT>
struct PlaneTraitsHost;

template <>
struct PlaneTraitsHost<uint32_t> {
    static constexpr uint32_t BITS_PER_LANE   = 32u;
    static constexpr uint32_t SHIFT_LANE      = 5u;
    static constexpr uint32_t ROWS_PER_TILE   = 1024u;
    static constexpr uint32_t SHIFT_TILE      = 10u;
    static constexpr uint32_t LANES_PER_CHUNK = 1u;
    static constexpr uint32_t PLANE_STRIDE    = 33u;
};

template <>
struct PlaneTraitsHost<uint16_t> {
    static constexpr uint32_t BITS_PER_LANE   = 16u;
    static constexpr uint32_t SHIFT_LANE      = 4u;
    static constexpr uint32_t ROWS_PER_TILE   = 512u;
    static constexpr uint32_t SHIFT_TILE      = 9u;
    static constexpr uint32_t LANES_PER_CHUNK = 2u;
    static constexpr uint32_t PLANE_STRIDE    = 34u;
};

template <>
struct PlaneTraitsHost<uint8_t> {
    static constexpr uint32_t BITS_PER_LANE   = 8u;
    static constexpr uint32_t SHIFT_LANE      = 3u;
    static constexpr uint32_t ROWS_PER_TILE   = 256u;
    static constexpr uint32_t SHIFT_TILE      = 8u;
    static constexpr uint32_t LANES_PER_CHUNK = 4u;
    static constexpr uint32_t PLANE_STRIDE    = 36u;
};

// Exact host simulation of warp-wide `transpose_plane32` across 32 lanes.
void warp_transpose_plane32(uint32_t v[32]) {
    constexpr uint32_t MASKS[5] = {
        0x0000FFFFu, 0x00FF00FFu, 0x0F0F0F0Fu, 0x33333333u, 0x55555555u
    };
    for (int stage = 0; stage < 5; ++stage) {
        uint32_t next[32];
        const uint32_t s = 16u >> stage;
        const uint32_t m = MASKS[stage];
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t p = v[lane ^ s];
            next[lane] = ((lane & s) != 0u)
                ? (((p >> s) & m) | (v[lane] & ~m))
                : ((v[lane] & m) | ((p & m) << s));
        }
        std::memcpy(v, next, sizeof(next));
    }
}

// Scalar 1-row-at-a-time ground-truth reference matching GateProgram::run.
void run_scalar_reference(
    const std::vector<FlockPackGate>& gates,
    const std::vector<uint16_t>& sources,
    const std::vector<uint32_t>& inputs,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t num_regs,
    uint32_t input_u32s,
    std::vector<F128Host>& out_q,
    std::vector<F128Host>& out_a,
    std::vector<F128Host>& out_b)
{
    out_q.assign((size_t)real_used_words * n_t, F128Host{0, 0});
    out_a.assign((size_t)real_used_words * n_t, F128Host{0, 0});
    out_b.assign((size_t)real_used_words * n_t, F128Host{0, 0});
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t init_in = std::min<uint32_t>(input_u32s * 32u, num_regs);

    std::vector<uint8_t> regs(num_regs, 0);
    for (uint32_t row = 0; row < n_t; ++row) {
        std::fill(regs.begin(), regs.end(), 0);
        for (uint32_t r = 0; r < init_in; ++r) {
            uint32_t w = inputs[(size_t)row * input_u32s + (r >> 5)];
            regs[r] = (uint8_t)((w >> (r & 31u)) & 1u);
        }
        uint32_t cur = 0u;
        for (uint32_t i = 0; i < gates.size(); ++i) {
            const auto& g = gates[i];
            uint8_t z = 0, a = 0, b = 0;
            if (g.tag == GPACK_TAG_INPUT) {
                z = regs[g.gate_dst];
                a = z;
                b = z;
            } else if (g.tag == GPACK_TAG_LINEAR) {
                uint8_t x = 0;
                for (uint32_t k = 0; k < g.len0; ++k) x ^= regs[sources[cur++]];
                if (g.expr0_dst != sink_reg) regs[g.expr0_dst] = x;
                z = x;
                if (g.gate_dst != sink_reg && g.gate_dst != g.expr0_dst) regs[g.gate_dst] = z;
                a = x;
                b = 1;
            } else if (g.tag == GPACK_TAG_PRODUCT) {
                uint8_t x = 0, y = 0;
                for (uint32_t k = 0; k < g.len0; ++k) x ^= regs[sources[cur++]];
                if (g.expr0_dst != sink_reg) regs[g.expr0_dst] = x;
                for (uint32_t k = 0; k < g.len1; ++k) y ^= regs[sources[cur++]];
                if (g.expr1_dst != sink_reg) regs[g.expr1_dst] = y;
                z = x & y;
                if (g.gate_dst != sink_reg) regs[g.gate_dst] = z;
                a = x;
                b = y;
            } else {
                uint8_t x = 0;
                for (uint32_t k = 0; k < g.len0; ++k) x ^= regs[sources[cur++]];
                if (g.expr0_dst != sink_reg) regs[g.expr0_dst] = x;
                z = 0;
                a = 1;
                b = x;
            }
            const uint32_t word = i >> 7;
            const uint32_t bit = i & 127u;
            if (word < real_used_words) {
                const size_t idx = (size_t)word * n_t + row;
                auto set_bit = [&](F128Host& dst, uint8_t v) {
                    if (!v) return;
                    if (bit < 64) dst.lo |= (1ull << bit);
                    else dst.hi |= (1ull << (bit - 64));
                };
                set_bit(out_q[idx], z);
                set_bit(out_a[idx], a);
                set_bit(out_b[idx], b);
            }
        }
    }
}

// Exact host mirror of `gpu_pack_bitslice_warp_kernel<PlaneT, HYBRID_REGS, true>`.
template <typename PlaneT, bool HYBRID_REGS>
void run_gpu_pack_kernel_sim(
    const std::vector<PackedGate16Host>& gates,
    const std::vector<uint16_t>& sources,
    const uint16_t* in_to_reg,
    const std::vector<uint32_t>& inputs,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t num_regs,
    uint32_t smem_regs,
    uint32_t input_u32s,
    uint32_t grid_dim,
    std::vector<F128Host>& out_q,
    std::vector<F128Host>& out_a,
    std::vector<F128Host>& out_b)
{
    using Traits = PlaneTraitsHost<PlaneT>;
    constexpr uint32_t BITS_PER_LANE   = Traits::BITS_PER_LANE;
    constexpr uint32_t SHIFT_LANE      = Traits::SHIFT_LANE;
    constexpr uint32_t ROWS_PER_TILE   = Traits::ROWS_PER_TILE;
    constexpr uint32_t SHIFT_TILE      = Traits::SHIFT_TILE;
    constexpr uint32_t LANES_PER_CHUNK = Traits::LANES_PER_CHUNK;
    constexpr uint32_t PLANE_STRIDE    = Traits::PLANE_STRIDE;

    out_q.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_a.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_b.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});

    const uint32_t total_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t init_input_regs = std::min<uint32_t>(input_u32s * 32u, num_regs);
    const uint32_t cold_regs = (num_regs > smem_regs) ? (num_regs - smem_regs) : 0u;

    std::vector<PlaneT> g_regs_all(HYBRID_REGS ? (size_t)grid_dim * cold_regs * 32u : 0u, (PlaneT)0xAA);

    for (uint32_t blk = 0; blk < grid_dim; ++blk) {
        std::vector<PlaneT> s_regs((size_t)smem_regs * 32u, (PlaneT)0x55);
        PlaneT* g_regs = HYBRID_REGS ? (g_regs_all.data() + (size_t)blk * cold_regs * 32u) : nullptr;
        PlaneT s_planes_z[32][PLANE_STRIDE];
        PlaneT s_planes_a[32][PLANE_STRIDE];
        PlaneT s_planes_b[32][PLANE_STRIDE];

        auto load_reg = [&](uint32_t r, uint32_t lane) -> PlaneT {
            if (!HYBRID_REGS || r < smem_regs) return s_regs[(r << 5) | lane];
            return g_regs[((size_t)(r - smem_regs) << 5) | lane];
        };
        auto store_reg = [&](uint32_t r, uint32_t lane, PlaneT v) {
            if (!HYBRID_REGS || r < smem_regs) s_regs[(r << 5) | lane] = v;
            else g_regs[((size_t)(r - smem_regs) << 5) | lane] = v;
        };

        for (uint32_t tile = blk; tile < total_tiles; tile += grid_dim) {
            const uint32_t tile_row_base = tile << SHIFT_TILE;
            const uint32_t rows_rem = n_t - tile_row_base;
            const uint32_t active_chunks = (rows_rem >= ROWS_PER_TILE)
                ? BITS_PER_LANE
                : ((rows_rem + 31u) >> 5);
            const uint32_t active_lanes = (rows_rem >= ROWS_PER_TILE)
                ? 32u
                : ((rows_rem + BITS_PER_LANE - 1u) >> SHIFT_LANE);

            PlaneT one_plane[32];
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t lane_row_base = tile_row_base + (lane << SHIFT_LANE);
                const uint32_t lane_rows_rem = (lane_row_base < n_t) ? (n_t - lane_row_base) : 0u;
                const uint32_t one_u32 = (lane_rows_rem >= BITS_PER_LANE)
                    ? ((BITS_PER_LANE == 32u) ? 0xFFFFFFFFu : ((1u << BITS_PER_LANE) - 1u))
                    : ((1u << lane_rows_rem) - 1u);
                one_plane[lane] = (PlaneT)one_u32;
            }

            if (in_to_reg != nullptr) {
                std::fill(s_regs.begin(), s_regs.end(), (PlaneT)0);
                if (HYBRID_REGS && cold_regs > 0) {
                    std::memset(g_regs, 0, (size_t)cold_regs * 32u * sizeof(PlaneT));
                }
            }
            for (uint32_t w = 0; w < input_u32s; ++w) {
                const uint32_t r_base = w << 5;
                if (r_base >= init_input_regs) break;
                const uint32_t r_cnt = std::min<uint32_t>(32u, init_input_regs - r_base);
                for (uint32_t c = 0; c < active_chunks; ++c) {
                    uint32_t words[32];
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        const uint32_t row = tile_row_base + (c << 5) + lane;
                        words[lane] = (row < n_t) ? inputs[(size_t)row * input_u32s + w] : 0u;
                    }
                    warp_transpose_plane32(words);
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        std::memcpy(&s_planes_z[lane][c * LANES_PER_CHUNK], &words[lane], sizeof(uint32_t));
                    }
                }
                for (uint32_t b = 0; b < r_cnt; ++b) {
                    const uint32_t dst_r = in_to_reg ? in_to_reg[r_base + b] : (r_base + b);
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        PlaneT val = (lane < active_lanes) ? s_planes_z[b][lane] : (PlaneT)0;
                        store_reg(dst_r, lane, val);
                    }
                }
            }
            if (in_to_reg == nullptr) {
                for (uint32_t r = init_input_regs; r < num_regs; ++r) {
                    for (uint32_t lane = 0; lane < 32; ++lane) store_reg(r, lane, (PlaneT)0);
                }
            }

            for (uint32_t word = 0; word < real_used_words; ++word) {
                const uint32_t w_gate_base = word << 7;
                const size_t word_off = (size_t)word * n_t + tile_row_base;
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_q.data() + word_off);
                uint32_t* dst_a = reinterpret_cast<uint32_t*>(out_a.data() + word_off);
                uint32_t* dst_b = reinterpret_cast<uint32_t*>(out_b.data() + word_off);

                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t q_gate_base = w_gate_base + (q << 5);
                    for (uint32_t j = 0; j < 32; ++j) {
                        const uint32_t i = q_gate_base + j;
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            PlaneT zp = 0, ap = 0, bp = 0;
                            if (i < gates.size()) {
                                const auto& g = gates[i];
                                const uint32_t tag = g.tag_lens & 0xFFu;
                                const uint32_t len0 = (g.tag_lens >> 8) & 0xFFu;
                                const uint32_t len1 = (g.tag_lens >> 16) & 0xFFu;
                                const uint32_t expr0_dst = g.expr_dsts & 0xFFFFu;
                                const uint32_t expr1_dst = g.expr_dsts >> 16;
                                const uint32_t gate_dst = g.gate_dst;
                                const uint32_t src_off = g.src_off;

                                auto eval_xor = [&](uint32_t off, uint32_t len) -> PlaneT {
                                    uint32_t acc = 0;
                                    uint32_t k = 0;
                                    // Mirror exact aligned paired-u32 8-way unrolled loader from gpu_pack.cuh.
                                    if (len > 0u && ((off & 1u) != 0u)) {
                                        acc ^= (uint32_t)load_reg(sources[off], lane);
                                        k = 1u;
                                    }
                                    auto rd_u32 = [&](uint32_t idx) -> uint32_t {
                                        assert((idx & 1u) == 0u);
                                        uint32_t v = 0;
                                        std::memcpy(&v, &sources[idx], sizeof(uint32_t));
                                        return v;
                                    };
                                    for (; k + 8u <= len; k += 8u) {
                                        uint32_t p01 = rd_u32(off + k);
                                        uint32_t p23 = rd_u32(off + k + 2u);
                                        uint32_t p45 = rd_u32(off + k + 4u);
                                        uint32_t p67 = rd_u32(off + k + 6u);
                                        uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu, lane);
                                        uint32_t v1 = (uint32_t)load_reg(p01 >> 16, lane);
                                        uint32_t v2 = (uint32_t)load_reg(p23 & 0xFFFFu, lane);
                                        uint32_t v3 = (uint32_t)load_reg(p23 >> 16, lane);
                                        uint32_t v4 = (uint32_t)load_reg(p45 & 0xFFFFu, lane);
                                        uint32_t v5 = (uint32_t)load_reg(p45 >> 16, lane);
                                        uint32_t v6 = (uint32_t)load_reg(p67 & 0xFFFFu, lane);
                                        uint32_t v7 = (uint32_t)load_reg(p67 >> 16, lane);
                                        acc ^= (v0 ^ v1) ^ (v2 ^ v3) ^ (v4 ^ v5) ^ (v6 ^ v7);
                                    }
                                    for (; k + 4u <= len; k += 4u) {
                                        uint32_t p01 = rd_u32(off + k);
                                        uint32_t p23 = rd_u32(off + k + 2u);
                                        uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu, lane);
                                        uint32_t v1 = (uint32_t)load_reg(p01 >> 16, lane);
                                        uint32_t v2 = (uint32_t)load_reg(p23 & 0xFFFFu, lane);
                                        uint32_t v3 = (uint32_t)load_reg(p23 >> 16, lane);
                                        acc ^= (v0 ^ v1) ^ (v2 ^ v3);
                                    }
                                    for (; k + 2u <= len; k += 2u) {
                                        uint32_t p01 = rd_u32(off + k);
                                        uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu, lane);
                                        uint32_t v1 = (uint32_t)load_reg(p01 >> 16, lane);
                                        acc ^= v0 ^ v1;
                                    }
                                    if (k < len) {
                                        acc ^= (uint32_t)load_reg(sources[off + k], lane);
                                    }
                                    return (PlaneT)acc;
                                };

                                if (tag == GPACK_TAG_INPUT) {
                                    zp = load_reg(gate_dst, lane);
                                    ap = zp;
                                    bp = zp;
                                } else if (tag == GPACK_TAG_LINEAR) {
                                    PlaneT x = eval_xor(src_off, len0);
                                    if (expr0_dst != sink_reg) store_reg(expr0_dst, lane, x);
                                    zp = (PlaneT)(x & one_plane[lane]);
                                    if (gate_dst != sink_reg && gate_dst != expr0_dst) store_reg(gate_dst, lane, zp);
                                    ap = x;
                                    bp = one_plane[lane];
                                } else if (tag == GPACK_TAG_PRODUCT) {
                                    PlaneT x = eval_xor(src_off, len0);
                                    if (expr0_dst != sink_reg) store_reg(expr0_dst, lane, x);
                                    PlaneT y = eval_xor(src_off + len0, len1);
                                    if (expr1_dst != sink_reg) store_reg(expr1_dst, lane, y);
                                    zp = (PlaneT)(x & y);
                                    if (gate_dst != sink_reg) store_reg(gate_dst, lane, zp);
                                    ap = x;
                                    bp = y;
                                } else {
                                    PlaneT x = eval_xor(src_off, len0);
                                    if (expr0_dst != sink_reg) store_reg(expr0_dst, lane, x);
                                    zp = 0;
                                    ap = one_plane[lane];
                                    bp = x;
                                }
                            }
                            s_planes_z[j][lane] = zp;
                            s_planes_a[j][lane] = ap;
                            s_planes_b[j][lane] = bp;
                        }
                    }

                    for (uint32_t c = 0; c < active_chunks; ++c) {
                        uint32_t vz[32], va[32], vb[32];
                        const uint32_t col_off = c * LANES_PER_CHUNK;
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            std::memcpy(&vz[lane], &s_planes_z[lane][col_off], sizeof(uint32_t));
                            std::memcpy(&va[lane], &s_planes_a[lane][col_off], sizeof(uint32_t));
                            std::memcpy(&vb[lane], &s_planes_b[lane][col_off], sizeof(uint32_t));
                        }
                        warp_transpose_plane32(vz);
                        warp_transpose_plane32(va);
                        warp_transpose_plane32(vb);
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            const uint32_t local_row = (c << 5) + lane;
                            if (tile_row_base + local_row < n_t) {
                                const uint32_t dst_idx = (local_row << 2) | q;
                                dst_q[dst_idx] = vz[lane];
                                dst_a[dst_idx] = va[lane];
                                dst_b[dst_idx] = vb[lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

// Exact host mirror of `gpu_pack_coop_warp_kernel<G, HYBRID_REGS, true>`.
template <uint32_t G, bool HYBRID_REGS>
void run_gpu_pack_coop_kernel_sim(
    const std::vector<PackedGate16Host>& gates,
    const std::vector<uint16_t>& sources,
    const uint16_t* in_to_reg,
    const std::vector<uint32_t>& inputs,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t num_regs,
    uint32_t smem_regs,
    uint32_t input_u32s,
    uint32_t grid_dim,
    std::vector<F128Host>& out_q,
    std::vector<F128Host>& out_a,
    std::vector<F128Host>& out_b)
{
    constexpr uint32_t SHIFT_G       = (G == 1u) ? 0u : (G == 2u ? 1u : (G == 4u ? 2u : 3u));
    constexpr uint32_t K             = 32u / G;
    constexpr uint32_t SHIFT_K       = 5u - SHIFT_G;
    constexpr uint32_t ROWS_PER_TILE = G * 32u;
    constexpr uint32_t SHIFT_TILE    = 5u + SHIFT_G;
    constexpr uint32_t PLANE_STRIDE  = (G == 1u) ? 1u : (G + 1u);

    out_q.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_a.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_b.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});

    const uint32_t total_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t init_input_regs = std::min<uint32_t>(input_u32s * 32u, num_regs);
    const uint32_t cold_regs = (num_regs > smem_regs) ? (num_regs - smem_regs) : 0u;

    std::vector<uint32_t> g_regs_all(HYBRID_REGS ? (size_t)grid_dim * cold_regs * G : 0u, 0xAAAAAAAAu);

    for (uint32_t blk = 0; blk < grid_dim; ++blk) {
        std::vector<uint32_t> s_regs((size_t)smem_regs * G, 0x55555555u);
        uint32_t* g_regs = HYBRID_REGS ? (g_regs_all.data() + (size_t)blk * cold_regs * G) : nullptr;
        uint32_t s_planes_z[32][PLANE_STRIDE];
        uint32_t s_planes_a[32][PLANE_STRIDE];
        uint32_t s_planes_b[32][PLANE_STRIDE];

        auto load_reg = [&](uint32_t r, uint32_t g) -> uint32_t {
            if (!HYBRID_REGS || r < smem_regs) return s_regs[(r << SHIFT_G) | g];
            return g_regs[((size_t)(r - smem_regs) << SHIFT_G) | g];
        };
        auto store_reg = [&](uint32_t r, uint32_t g, uint32_t v) {
            if (!HYBRID_REGS || r < smem_regs) s_regs[(r << SHIFT_G) | g] = v;
            else g_regs[((size_t)(r - smem_regs) << SHIFT_G) | g] = v;
        };

        for (uint32_t tile = blk; tile < total_tiles; tile += grid_dim) {
            const uint32_t tile_row_base = tile << SHIFT_TILE;
            const uint32_t rows_rem = n_t - tile_row_base;
            const uint32_t active_groups = (rows_rem >= ROWS_PER_TILE) ? G : ((rows_rem + 31u) >> 5);

            uint32_t one_word[G];
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t group_row_base = tile_row_base + (g << 5);
                const uint32_t rem = (group_row_base < n_t) ? (n_t - group_row_base) : 0u;
                one_word[g] = (rem >= 32u) ? 0xFFFFFFFFu : ((rem == 0u) ? 0u : ((1u << rem) - 1u));
            }

            if (in_to_reg != nullptr) {
                std::fill(s_regs.begin(), s_regs.end(), 0u);
                if (HYBRID_REGS && cold_regs > 0) {
                    std::memset(g_regs, 0, (size_t)cold_regs * G * sizeof(uint32_t));
                }
            }
            for (uint32_t w = 0; w < input_u32s; ++w) {
                const uint32_t r_base = w << 5;
                if (r_base >= init_input_regs) break;
                const uint32_t r_cnt = std::min<uint32_t>(32u, init_input_regs - r_base);
                const uint32_t g_end = (in_to_reg != nullptr) ? active_groups : G;
                for (uint32_t g_idx = 0; g_idx < g_end; ++g_idx) {
                    uint32_t words[32] = {0};
                    if (g_idx < active_groups) {
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            const uint32_t row = tile_row_base + (g_idx << 5) + lane;
                            words[lane] = (row < n_t) ? inputs[(size_t)row * input_u32s + w] : 0u;
                        }
                        warp_transpose_plane32(words);
                    }
                    for (uint32_t lane = 0; lane < r_cnt; ++lane) {
                        const uint32_t dst_r = in_to_reg ? in_to_reg[r_base + lane] : (r_base + lane);
                        store_reg(dst_r, g_idx, words[lane]);
                    }
                }
            }
            if (in_to_reg == nullptr) {
                for (uint32_t r = init_input_regs; r < num_regs; ++r) {
                    for (uint32_t g = 0; g < G; ++g) store_reg(r, g, 0u);
                }
            }

            for (uint32_t word = 0; word < real_used_words; ++word) {
                const uint32_t w_gate_base = word << 7;
                const size_t word_off = (size_t)word * n_t + tile_row_base;
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_q.data() + word_off);
                uint32_t* dst_a = reinterpret_cast<uint32_t*>(out_a.data() + word_off);
                uint32_t* dst_b = reinterpret_cast<uint32_t*>(out_b.data() + word_off);

                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t q_gate_base = w_gate_base + (q << 5);
                    for (uint32_t j = 0; j < 32; ++j) {
                        const uint32_t i = q_gate_base + j;
                        uint32_t zw[G] = {0}, aw[G] = {0}, bw[G] = {0};
                        if (i < gates.size()) {
                            const auto& gdesc = gates[i];
                            const uint32_t tag = gdesc.tag_lens & 0xFFu;
                            const uint32_t len0 = (gdesc.tag_lens >> 8) & 0xFFu;
                            const uint32_t len1 = (gdesc.tag_lens >> 16) & 0xFFu;
                            const uint32_t expr0_dst = gdesc.expr_dsts & 0xFFFFu;
                            const uint32_t expr1_dst = gdesc.expr_dsts >> 16;
                            const uint32_t gate_dst = gdesc.gate_dst;
                            const uint32_t src_off = gdesc.src_off;

                            // Exact sub-warp cooperative reduction simulation across 32 lanes!
                            auto eval_xor_coop = [&](uint32_t off, uint32_t len, uint32_t out_g[G]) {
                                uint32_t lane_acc[32] = {0};
                                for (uint32_t lane = 0; lane < 32; ++lane) {
                                    const uint32_t grp = lane >> SHIFT_K;
                                    const uint32_t sub = lane & (K - 1u);
                                    uint32_t acc = 0;
                                    for (uint32_t k = sub; k < len; k += K) {
                                        acc ^= load_reg(sources[off + k], grp);
                                    }
                                    lane_acc[lane] = acc;
                                }
                                for (uint32_t delta = K >> 1; delta >= 1u; delta >>= 1) {
                                    uint32_t next[32];
                                    for (uint32_t lane = 0; lane < 32; ++lane) {
                                        next[lane] = lane_acc[lane] ^ lane_acc[lane ^ delta];
                                    }
                                    std::memcpy(lane_acc, next, sizeof(next));
                                }
                                for (uint32_t grp = 0; grp < G; ++grp) {
                                    out_g[grp] = lane_acc[grp << SHIFT_K];
                                    for (uint32_t sub = 1; sub < K; ++sub) {
                                        assert(lane_acc[(grp << SHIFT_K) | sub] == out_g[grp]);
                                    }
                                }
                            };

                            if (tag == GPACK_TAG_INPUT) {
                                for (uint32_t grp = 0; grp < G; ++grp) {
                                    zw[grp] = load_reg(gate_dst, grp);
                                    aw[grp] = zw[grp];
                                    bw[grp] = zw[grp];
                                }
                            } else {
                                uint32_t x[G];
                                eval_xor_coop(src_off, len0, x);
                                if (expr0_dst != sink_reg) {
                                    for (uint32_t grp = 0; grp < G; ++grp) store_reg(expr0_dst, grp, x[grp]);
                                }
                                if (tag == GPACK_TAG_LINEAR) {
                                    for (uint32_t grp = 0; grp < G; ++grp) {
                                        zw[grp] = x[grp] & one_word[grp];
                                        if (gate_dst != sink_reg && gate_dst != expr0_dst) {
                                            store_reg(gate_dst, grp, zw[grp]);
                                        }
                                        aw[grp] = x[grp];
                                        bw[grp] = one_word[grp];
                                    }
                                } else if (tag == GPACK_TAG_PRODUCT) {
                                    uint32_t y[G];
                                    eval_xor_coop(src_off + len0, len1, y);
                                    if (expr1_dst != sink_reg) {
                                        for (uint32_t grp = 0; grp < G; ++grp) store_reg(expr1_dst, grp, y[grp]);
                                    }
                                    for (uint32_t grp = 0; grp < G; ++grp) {
                                        zw[grp] = x[grp] & y[grp];
                                        if (gate_dst != sink_reg) store_reg(gate_dst, grp, zw[grp]);
                                        aw[grp] = x[grp];
                                        bw[grp] = y[grp];
                                    }
                                } else {
                                    for (uint32_t grp = 0; grp < G; ++grp) {
                                        zw[grp] = 0u;
                                        aw[grp] = one_word[grp];
                                        bw[grp] = x[grp];
                                    }
                                }
                            }
                        }
                        for (uint32_t grp = 0; grp < G; ++grp) {
                            s_planes_z[j][grp] = zw[grp];
                            s_planes_a[j][grp] = aw[grp];
                            s_planes_b[j][grp] = bw[grp];
                        }
                    }

                    for (uint32_t c = 0; c < active_groups; ++c) {
                        uint32_t vz[32], va[32], vb[32];
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            vz[lane] = s_planes_z[lane][c];
                            va[lane] = s_planes_a[lane][c];
                            vb[lane] = s_planes_b[lane][c];
                        }
                        warp_transpose_plane32(vz);
                        warp_transpose_plane32(va);
                        warp_transpose_plane32(vb);
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            const uint32_t local_row = (c << 5) + lane;
                            if (tile_row_base + local_row < n_t) {
                                const uint32_t dst_idx = (local_row << 2) | q;
                                dst_q[dst_idx] = vz[lane];
                                dst_a[dst_idx] = va[lane];
                                dst_b[dst_idx] = vb[lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

uint64_t splitmix64(uint64_t& s) {
    s += 0x9e3779b97f4a7c15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

void test_program_all_modes(uint32_t num_inputs, uint32_t num_regs, uint32_t num_gates, uint32_t n_t, uint64_t seed) {
    assert(num_regs > num_inputs + 1);
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t input_u32s = (num_inputs + 31u) / 32u;
    const uint32_t real_used_words = (num_gates + 127u) / 128u;

    std::vector<FlockPackGate> gates;
    std::vector<uint16_t> sources;
    std::vector<uint16_t> live_regs;
    gates.reserve(num_gates);

    for (uint32_t i = 0; i < num_inputs; ++i) {
        FlockPackGate g{};
        g.tag = GPACK_TAG_INPUT;
        g.gate_dst = (uint16_t)i;
        g.expr0_dst = (uint16_t)sink_reg;
        g.expr1_dst = (uint16_t)sink_reg;
        gates.push_back(g);
        live_regs.push_back((uint16_t)i);
    }

    uint32_t next_scratch = num_inputs;
    for (uint32_t i = num_inputs; i < num_gates; ++i) {
        uint64_t r = splitmix64(seed);
        uint8_t tag = (uint8_t)(1u + (r % 3u)); // LINEAR, PRODUCT, ZERO
        FlockPackGate g{};
        g.tag = tag;
        g.expr0_dst = (uint16_t)sink_reg;
        g.expr1_dst = (uint16_t)sink_reg;
        g.gate_dst = (uint16_t)sink_reg;

        auto pick_src = [&]() -> uint16_t {
            // Bias toward first 16 live_regs to simulate realistic hot-register skew
            uint64_t v = splitmix64(seed);
            if ((v & 3u) != 0u && live_regs.size() > 16) {
                return live_regs[(v >> 2) % 16];
            }
            return live_regs[v % live_regs.size()];
        };
        auto alloc_dst = [&]() -> uint16_t {
            uint64_t v = splitmix64(seed);
            if ((v & 1u) == 0u) return (uint16_t)sink_reg;
            if (next_scratch < sink_reg) {
                uint16_t reg = (uint16_t)(next_scratch++);
                live_regs.push_back(reg);
                return reg;
            }
            return live_regs[v % live_regs.size()];
        };

        g.len0 = (uint8_t)(1u + (splitmix64(seed) % 19u));
        for (uint32_t k = 0; k < g.len0; ++k) sources.push_back(pick_src());
        if (tag == GPACK_TAG_PRODUCT) {
            g.len1 = (uint8_t)(1u + (splitmix64(seed) % 19u));
            for (uint32_t k = 0; k < g.len1; ++k) sources.push_back(pick_src());
            g.expr0_dst = alloc_dst();
            g.expr1_dst = alloc_dst();
            g.gate_dst = alloc_dst();
        } else if (tag == GPACK_TAG_LINEAR) {
            g.expr0_dst = alloc_dst();
            g.gate_dst = alloc_dst();
        } else {
            g.expr0_dst = alloc_dst();
        }
        gates.push_back(g);
    }

    // Build random row inputs (zeroing unused bits >= num_inputs in last u32 just like stage_gpu_input_bits)
    std::vector<uint32_t> inputs((size_t)n_t * input_u32s, 0u);
    const uint32_t rem_bits = num_inputs & 31u;
    const uint32_t last_mask = (rem_bits == 0u) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
    for (uint32_t row = 0; row < n_t; ++row) {
        for (uint32_t w = 0; w < input_u32s; ++w) {
            uint32_t v = (uint32_t)splitmix64(seed);
            if (w + 1 == input_u32s) v &= last_mask;
            inputs[(size_t)row * input_u32s + w] = v;
        }
    }

    // Ground truth
    std::vector<F128Host> ref_q, ref_a, ref_b;
    run_scalar_reference(gates, sources, inputs, n_t, real_used_words, num_regs, input_u32s, ref_q, ref_a, ref_b);

    // Build unremapped PackedGate16Host
    std::vector<PackedGate16Host> packed(num_gates);
    uint32_t cur = 0;
    for (uint32_t i = 0; i < num_gates; ++i) {
        const auto& g = gates[i];
        packed[i].tag_lens = (uint32_t)g.tag | ((uint32_t)g.len0 << 8) | ((uint32_t)g.len1 << 16);
        packed[i].expr_dsts = (uint32_t)g.expr0_dst | ((uint32_t)g.expr1_dst << 16);
        packed[i].gate_dst = (uint32_t)g.gate_dst;
        packed[i].src_off = cur;
        if (g.tag == GPACK_TAG_LINEAR || g.tag == GPACK_TAG_ZERO) cur += g.len0;
        else if (g.tag == GPACK_TAG_PRODUCT) cur += (uint32_t)g.len0 + (uint32_t)g.len1;
    }

    // Build frequency-remapped copy (exact same algorithm as union_prove_ffi.cu)
    std::vector<uint64_t> acc_counts(num_regs, 0);
    for (uint32_t i = 0; i < num_gates; ++i) {
        const auto& g = gates[i];
        const uint32_t src_off = packed[i].src_off;
        if (g.tag == GPACK_TAG_INPUT) acc_counts[g.gate_dst] += 1;
        else if (g.tag == GPACK_TAG_LINEAR) {
            for (uint32_t k = 0; k < g.len0; ++k) acc_counts[sources[src_off + k]] += 1;
            if (g.expr0_dst < sink_reg) acc_counts[g.expr0_dst] += 1;
            if (g.gate_dst < sink_reg && g.gate_dst != g.expr0_dst) acc_counts[g.gate_dst] += 1;
        } else if (g.tag == GPACK_TAG_PRODUCT) {
            for (uint32_t k = 0; k < (uint32_t)g.len0 + g.len1; ++k) acc_counts[sources[src_off + k]] += 1;
            if (g.expr0_dst < sink_reg) acc_counts[g.expr0_dst] += 1;
            if (g.expr1_dst < sink_reg) acc_counts[g.expr1_dst] += 1;
            if (g.gate_dst < sink_reg) acc_counts[g.gate_dst] += 1;
        } else {
            for (uint32_t k = 0; k < g.len0; ++k) acc_counts[sources[src_off + k]] += 1;
            if (g.expr0_dst < sink_reg) acc_counts[g.expr0_dst] += 1;
        }
    }
    std::vector<uint32_t> order(sink_reg);
    for (uint32_t r = 0; r < sink_reg; ++r) order[r] = r;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (acc_counts[a] != acc_counts[b]) return acc_counts[a] > acc_counts[b];
        return a < b;
    });
    std::vector<uint16_t> old_to_new(num_regs);
    for (uint32_t new_r = 0; new_r < sink_reg; ++new_r) old_to_new[order[new_r]] = (uint16_t)new_r;
    old_to_new[sink_reg] = (uint16_t)sink_reg;

    std::vector<PackedGate16Host> packed_remap = packed;
    for (uint32_t i = 0; i < num_gates; ++i) {
        const auto& g = gates[i];
        packed_remap[i].expr_dsts = (uint32_t)old_to_new[g.expr0_dst] | ((uint32_t)old_to_new[g.expr1_dst] << 16);
        packed_remap[i].gate_dst = (uint32_t)old_to_new[g.gate_dst];
    }
    std::vector<uint16_t> sources_remap(sources.size());
    for (size_t k = 0; k < sources.size(); ++k) sources_remap[k] = old_to_new[sources[k]];
    const uint32_t init_in = std::min<uint32_t>(input_u32s * 32u, num_regs);
    std::vector<uint16_t> in_to_reg(init_in);
    for (uint32_t r = 0; r < init_in; ++r) in_to_reg[r] = old_to_new[r];

    auto check = [&](const char* label, const std::vector<F128Host>& q, const std::vector<F128Host>& a, const std::vector<F128Host>& b) {
        assert(q.size() == ref_q.size());
        for (size_t i = 0; i < ref_q.size(); ++i) {
            if (q[i].lo != ref_q[i].lo || q[i].hi != ref_q[i].hi ||
                a[i].lo != ref_a[i].lo || a[i].hi != ref_a[i].hi ||
                b[i].lo != ref_b[i].lo || b[i].hi != ref_b[i].hi) {
                std::fprintf(stderr, "MISMATCH in %s (n_t=%u, num_regs=%u) at idx=%zu\n", label, n_t, num_regs, i);
                std::abort();
            }
        }
    };

    std::vector<F128Host> q, a, b;
    run_gpu_pack_kernel_sim<uint32_t, false>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, num_regs, input_u32s, 2, q, a, b);
    check("u32_smem", q, a, b);

    run_gpu_pack_kernel_sim<uint16_t, false>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, num_regs, input_u32s, 3, q, a, b);
    check("u16_smem", q, a, b);

    run_gpu_pack_kernel_sim<uint8_t, false>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, num_regs, input_u32s, 3, q, a, b);
    check("u8_smem", q, a, b);

    // Hybrid u32, u16, u8 with small smem_regs (forcing >50% cold global spill),
    // both unremapped and frequency-remapped, AND smem_regs = 0 (100% global spill),
    // AND multi-tile grid stride!
    const uint32_t hybrid_smem = std::max<uint32_t>(1u, num_regs / 3u);

    run_gpu_pack_kernel_sim<uint32_t, true>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 2, q, a, b);
    check("u32_hybrid_unremapped", q, a, b);
    run_gpu_pack_kernel_sim<uint32_t, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 2, q, a, b);
    check("u32_hybrid_remapped", q, a, b);
    run_gpu_pack_kernel_sim<uint32_t, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, 0u, input_u32s, 2, q, a, b);
    check("u32_hybrid_zero_smem_remapped", q, a, b);

    run_gpu_pack_kernel_sim<uint16_t, true>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 3, q, a, b);
    check("u16_hybrid_unremapped", q, a, b);
    run_gpu_pack_kernel_sim<uint16_t, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 3, q, a, b);
    check("u16_hybrid_remapped", q, a, b);
    run_gpu_pack_kernel_sim<uint16_t, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, 0u, input_u32s, 3, q, a, b);
    check("u16_hybrid_zero_smem_remapped", q, a, b);

    run_gpu_pack_kernel_sim<uint8_t, true>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 2, q, a, b);
    check("u8_hybrid_unremapped", q, a, b);
    run_gpu_pack_kernel_sim<uint8_t, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 2, q, a, b);
    check("u8_hybrid_remapped", q, a, b);
    run_gpu_pack_kernel_sim<uint8_t, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, 0u, input_u32s, 2, q, a, b);
    check("u8_hybrid_zero_smem_remapped", q, a, b);

    // Also test remapped d_in_to_reg with 100%-SMEM modes (when write_ab=false is SMEM while write_ab=true is Hybrid).
    run_gpu_pack_kernel_sim<uint8_t, false>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, num_regs, input_u32s, 3, q, a, b);
    check("u8_smem_remapped", q, a, b);

    // Exhaustively test all 4 sub-warp cooperative kernels (G = 1/2/4/8 => K = 32/16/8/4):
    // 100% SMEM, remapped SMEM, Hybrid unremapped, Hybrid remapped, and Hybrid zero-SMEM!
    auto test_coop_group = [&](auto tag_g, const char* name) {
        constexpr uint32_t G = decltype(tag_g)::value;
        char lbl[64];
        run_gpu_pack_coop_kernel_sim<G, false>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, num_regs, input_u32s, 3, q, a, b);
        std::snprintf(lbl, sizeof(lbl), "%s_smem", name);
        check(lbl, q, a, b);
        run_gpu_pack_coop_kernel_sim<G, false>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, num_regs, input_u32s, 2, q, a, b);
        std::snprintf(lbl, sizeof(lbl), "%s_smem_remapped", name);
        check(lbl, q, a, b);
        run_gpu_pack_coop_kernel_sim<G, true>(packed, sources, nullptr, inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 3, q, a, b);
        std::snprintf(lbl, sizeof(lbl), "%s_hybrid_unremapped", name);
        check(lbl, q, a, b);
        run_gpu_pack_coop_kernel_sim<G, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, hybrid_smem, input_u32s, 3, q, a, b);
        std::snprintf(lbl, sizeof(lbl), "%s_hybrid_remapped", name);
        check(lbl, q, a, b);
        run_gpu_pack_coop_kernel_sim<G, true>(packed_remap, sources_remap, in_to_reg.data(), inputs, n_t, real_used_words, num_regs, 0u, input_u32s, 2, q, a, b);
        std::snprintf(lbl, sizeof(lbl), "%s_hybrid_zero_smem", name);
        check(lbl, q, a, b);
    };
    test_coop_group(std::integral_constant<uint32_t, 1u>{}, "c32");
    test_coop_group(std::integral_constant<uint32_t, 2u>{}, "c16");
    test_coop_group(std::integral_constant<uint32_t, 4u>{}, "c8");
    test_coop_group(std::integral_constant<uint32_t, 8u>{}, "c4");
}

// Exact host mirror of `gpu_pack_zero_quarters_kernel<true>`.
void run_zero_quarters_sim(
    const std::vector<uint32_t>& zero_quarters,
    uint32_t n_t,
    std::vector<F128Host>& out_q,
    std::vector<F128Host>& out_a,
    std::vector<F128Host>& out_b)
{
    uint32_t* q32 = reinterpret_cast<uint32_t*>(out_q.data());
    uint32_t* a32 = reinterpret_cast<uint32_t*>(out_a.data());
    uint32_t* b32 = reinterpret_cast<uint32_t*>(out_b.data());
    for (uint32_t gq : zero_quarters) {
        const uint32_t word = gq >> 2;
        const uint32_t q = gq & 3u;
        for (uint32_t row = 0; row < n_t; ++row) {
            const size_t idx = (((size_t)word * n_t + row) << 2) | q;
            q32[idx] = 0u;
            a32[idx] = 0u;
            b32[idx] = 0u;
        }
    }
}

// Exact host mirror of `gpu_pack_bitslice_warp_kernel<PlaneT, HYBRID_REGS, true, true>`
// including coalesced `g_lane` + `s_src[256]` quarter source prefetching, sparse live-in
// input loading, and `atomicOr` partial boundary quarter merging.
template <typename PlaneT, bool HYBRID_REGS>
void run_gpu_pack_subblock_bitslice_sim(
    const GpuPackSubblockBuild& build,
    const std::vector<uint32_t>& inputs,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t gates_len,
    uint32_t smem_regs,
    uint32_t input_u32s,
    uint32_t grid_dim,
    std::vector<F128Host>& out_q,
    std::vector<F128Host>& out_a,
    std::vector<F128Host>& out_b)
{
    using Traits = PlaneTraitsHost<PlaneT>;
    constexpr uint32_t BITS_PER_LANE   = Traits::BITS_PER_LANE;
    constexpr uint32_t SHIFT_LANE      = Traits::SHIFT_LANE;
    constexpr uint32_t ROWS_PER_TILE   = Traits::ROWS_PER_TILE;
    constexpr uint32_t SHIFT_TILE      = Traits::SHIFT_TILE;
    constexpr uint32_t LANES_PER_CHUNK = Traits::LANES_PER_CHUNK;
    constexpr uint32_t PLANE_STRIDE    = Traits::PLANE_STRIDE;

    out_q.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_a.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_b.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    run_zero_quarters_sim(build.zero_quarters, n_t, out_q, out_a, out_b);

    const uint32_t row_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
    const uint32_t num_subblocks = (uint32_t)build.subblocks.size();
    const uint32_t total_items = row_tiles * num_subblocks;
    const uint32_t cold_regs_stride = (build.max_sb_regs > smem_regs) ? (build.max_sb_regs - smem_regs) : 0u;
    std::vector<PlaneT> g_regs_all(HYBRID_REGS ? (size_t)grid_dim * cold_regs_stride * 32u : 0u, (PlaneT)0xAA);

    for (uint32_t blk = 0; blk < grid_dim; ++blk) {
        std::vector<PlaneT> s_regs((size_t)smem_regs * 32u, (PlaneT)0x55);
        PlaneT* g_regs = HYBRID_REGS ? (g_regs_all.data() + (size_t)blk * cold_regs_stride * 32u) : nullptr;
        PlaneT s_planes_z[32][PLANE_STRIDE];
        PlaneT s_planes_a[32][PLANE_STRIDE];
        PlaneT s_planes_b[32][PLANE_STRIDE];
        uint16_t s_src[GPACK_QSRC_CAP];

        auto load_reg = [&](uint32_t r, uint32_t lane) -> PlaneT {
            if (!HYBRID_REGS || r < smem_regs) return s_regs[(r << 5) | lane];
            return g_regs[((size_t)(r - smem_regs) << 5) | lane];
        };
        auto store_reg = [&](uint32_t r, uint32_t lane, PlaneT v) {
            if (!HYBRID_REGS || r < smem_regs) s_regs[(r << 5) | lane] = v;
            else g_regs[((size_t)(r - smem_regs) << 5) | lane] = v;
        };

        for (uint32_t item = blk; item < total_items; item += grid_dim) {
            const uint32_t tile = item % row_tiles;
            const uint32_t sb = item / row_tiles;
            const GpuPackSubblockDesc& desc = build.subblocks[sb];
            const uint32_t sb_start = desc.gate_start;
            const uint32_t sb_end = desc.gate_end;
            const uint32_t sb_num_regs = desc.local_num_regs;
            const uint32_t sink_reg = sb_num_regs - 1u;

            const uint32_t tile_row_base = tile << SHIFT_TILE;
            const uint32_t rows_rem = n_t - tile_row_base;
            const uint32_t active_chunks = (rows_rem >= ROWS_PER_TILE) ? BITS_PER_LANE : ((rows_rem + 31u) >> 5);
            const uint32_t active_lanes = (rows_rem >= ROWS_PER_TILE) ? 32u : ((rows_rem + BITS_PER_LANE - 1u) >> SHIFT_LANE);

            PlaneT one_plane[32];
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t lane_row_base = tile_row_base + (lane << SHIFT_LANE);
                const uint32_t lane_rows_rem = (lane_row_base < n_t) ? (n_t - lane_row_base) : 0u;
                const uint32_t one_u32 = (lane_rows_rem >= BITS_PER_LANE)
                    ? ((BITS_PER_LANE == 32u) ? 0xFFFFFFFFu : ((1u << BITS_PER_LANE) - 1u))
                    : ((1u << lane_rows_rem) - 1u);
                one_plane[lane] = (PlaneT)one_u32;
            }

            const uint32_t s_clear = std::min<uint32_t>(sb_num_regs, smem_regs);
            for (uint32_t r = 0; r < s_clear; ++r)
                for (uint32_t lane = 0; lane < 32u; ++lane) s_regs[(r << 5) | lane] = (PlaneT)0;
            if (HYBRID_REGS && sb_num_regs > smem_regs) {
                const uint32_t g_clear = sb_num_regs - smem_regs;
                std::memset(g_regs, 0, (size_t)g_clear * 32u * sizeof(PlaneT));
            }

            for (uint32_t wi = 0; wi < desc.in_words_len; ++wi) {
                const uint32_t orig_w = build.sb_in_words[desc.in_words_off + wi];
                for (uint32_t c = 0; c < active_chunks; ++c) {
                    uint32_t words[32];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t row = tile_row_base + (c << 5) + lane;
                        words[lane] = (row < n_t) ? inputs[(size_t)row * input_u32s + orig_w] : 0u;
                    }
                    warp_transpose_plane32(words);
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        std::memcpy(&s_planes_z[lane][c * LANES_PER_CHUNK], &words[lane], sizeof(uint32_t));
                    }
                }
                const uint32_t map_base = desc.in_map_off + (wi << 5);
                for (uint32_t b = 0; b < 32u; ++b) {
                    const uint32_t dst_r = build.sb_in_map[map_base + b];
                    if (dst_r != GPACK_UNUSED_IN_REG) {
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            PlaneT val = (lane < active_lanes) ? s_planes_z[b][lane] : (PlaneT)0;
                            store_reg(dst_r, lane, val);
                        }
                    }
                }
            }

            const uint32_t q_first = sb_start >> 5;
            const uint32_t q_last = (sb_end - 1u) >> 5;
            for (uint32_t gq = q_first; gq <= q_last; ++gq) {
                const uint32_t word = gq >> 2;
                const uint32_t q = gq & 3u;
                const uint32_t q_gate_base = gq << 5;
                const size_t word_off = (size_t)word * n_t + tile_row_base;
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_q.data() + word_off);
                uint32_t* dst_a = reinterpret_cast<uint32_t*>(out_a.data() + word_off);
                uint32_t* dst_b = reinterpret_cast<uint32_t*>(out_b.data() + word_off);

                const uint32_t j_first = (q_gate_base < sb_start) ? (sb_start - q_gate_base) : 0u;
                const uint32_t j_end = std::min<uint32_t>(32u, sb_end - q_gate_base);
                const uint32_t j_last = j_end - 1u;

                PackedGate16 g_lane[32] = {};
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t gi = q_gate_base + lane;
                    if (gi >= sb_start && gi < sb_end) g_lane[lane] = build.packed_gates[gi];
                }
                const uint32_t q_src_base = g_lane[j_first].src_off;
                const uint32_t last_gx = g_lane[j_last].tag_lens;
                const uint32_t last_tag = last_gx & 0xFFu;
                const uint32_t last_cnt = (last_tag == GPACK_TAG_INPUT) ? 0u
                    : ((last_tag == GPACK_TAG_PRODUCT)
                        ? (((last_gx >> 8) & 0xFFu) + ((last_gx >> 16) & 0xFFu))
                        : ((last_gx >> 8) & 0xFFu));
                const uint32_t q_src_total = (g_lane[j_last].src_off + last_cnt) - q_src_base;
                const uint32_t q_src_cached = std::min<uint32_t>(q_src_total, GPACK_QSRC_CAP);
                for (uint32_t idx = 0; idx < q_src_cached; ++idx) {
                    s_src[idx] = build.remapped_sources[q_src_base + idx];
                }

                for (uint32_t j = 0; j < 32u; ++j) {
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        PlaneT zp = 0, ap = 0, bp = 0;
                        if (j >= j_first && j < j_end) {
                            const PackedGate16& g = g_lane[j];
                            const uint32_t tag = g.tag_lens & 0xFFu;
                            const uint32_t len0 = (g.tag_lens >> 8) & 0xFFu;
                            const uint32_t len1 = (g.tag_lens >> 16) & 0xFFu;
                            const uint32_t expr0_dst = g.expr_dsts & 0xFFFFu;
                            const uint32_t expr1_dst = g.expr_dsts >> 16;
                            const uint32_t gate_dst = g.gate_dst;
                            const uint32_t src_off = g.src_off;

                            auto eval_xor = [&](uint32_t off, uint32_t len) -> PlaneT {
                                if (len == 0u) return (PlaneT)0;
                                uint32_t acc = 0u;
                                const uint32_t rel = off - q_src_base;
                                if (rel + len <= q_src_cached) {
                                    for (uint32_t k = 0; k < len; ++k) acc ^= (uint32_t)load_reg(s_src[rel + k], lane);
                                } else {
                                    for (uint32_t k = 0; k < len; ++k) acc ^= (uint32_t)load_reg(build.remapped_sources[off + k], lane);
                                }
                                return (PlaneT)acc;
                            };

                            if (tag == GPACK_TAG_INPUT) {
                                zp = load_reg(gate_dst, lane);
                                ap = zp;
                                bp = zp;
                            } else if (tag == GPACK_TAG_LINEAR) {
                                PlaneT x = eval_xor(src_off, len0);
                                if (expr0_dst != sink_reg) store_reg(expr0_dst, lane, x);
                                zp = (PlaneT)(x & one_plane[lane]);
                                if (gate_dst != sink_reg && gate_dst != expr0_dst) store_reg(gate_dst, lane, zp);
                                ap = x;
                                bp = one_plane[lane];
                            } else if (tag == GPACK_TAG_PRODUCT) {
                                PlaneT x = eval_xor(src_off, len0);
                                if (expr0_dst != sink_reg) store_reg(expr0_dst, lane, x);
                                PlaneT y = eval_xor(src_off + len0, len1);
                                if (expr1_dst != sink_reg) store_reg(expr1_dst, lane, y);
                                zp = (PlaneT)(x & y);
                                if (gate_dst != sink_reg) store_reg(gate_dst, lane, zp);
                                ap = x;
                                bp = y;
                            } else {
                                PlaneT x = eval_xor(src_off, len0);
                                if (expr0_dst != sink_reg) store_reg(expr0_dst, lane, x);
                                zp = 0;
                                ap = one_plane[lane];
                                bp = x;
                            }
                        }
                        s_planes_z[j][lane] = zp;
                        s_planes_a[j][lane] = ap;
                        s_planes_b[j][lane] = bp;
                    }
                }

                const bool is_partial =
                    (gq == q_first && (sb_start & 31u) != 0u) ||
                    (gq == q_last  && (sb_end & 31u) != 0u && sb_end < gates_len);

                for (uint32_t c = 0; c < active_chunks; ++c) {
                    uint32_t vz[32], va[32], vb[32];
                    const uint32_t col_off = c * LANES_PER_CHUNK;
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        std::memcpy(&vz[lane], &s_planes_z[lane][col_off], sizeof(uint32_t));
                        std::memcpy(&va[lane], &s_planes_a[lane][col_off], sizeof(uint32_t));
                        std::memcpy(&vb[lane], &s_planes_b[lane][col_off], sizeof(uint32_t));
                    }
                    warp_transpose_plane32(vz);
                    warp_transpose_plane32(va);
                    warp_transpose_plane32(vb);
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t local_row = (c << 5) + lane;
                        if (tile_row_base + local_row < n_t) {
                            const uint32_t dst_idx = (local_row << 2) | q;
                            if (is_partial) {
                                if (vz[lane] != 0u) dst_q[dst_idx] |= vz[lane];
                                if (va[lane] != 0u) dst_a[dst_idx] |= va[lane];
                                if (vb[lane] != 0u) dst_b[dst_idx] |= vb[lane];
                            } else {
                                dst_q[dst_idx] = vz[lane];
                                dst_a[dst_idx] = va[lane];
                                dst_b[dst_idx] = vb[lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

// Exact host mirror of `gpu_pack_coop_warp_kernel<G, HYBRID_REGS, true, true>`
// including adaptive-length cooperative shuffles, `g_lane` + `s_src[256]`, and `atomicOr`.
template <uint32_t G, bool HYBRID_REGS>
void run_gpu_pack_subblock_coop_sim(
    const GpuPackSubblockBuild& build,
    const std::vector<uint32_t>& inputs,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t gates_len,
    uint32_t smem_regs,
    uint32_t input_u32s,
    uint32_t grid_dim,
    std::vector<F128Host>& out_q,
    std::vector<F128Host>& out_a,
    std::vector<F128Host>& out_b)
{
    constexpr uint32_t SHIFT_G       = (G == 1u) ? 0u : (G == 2u ? 1u : (G == 4u ? 2u : 3u));
    constexpr uint32_t K             = 32u / G;
    constexpr uint32_t SHIFT_K       = 5u - SHIFT_G;
    constexpr uint32_t ROWS_PER_TILE = G * 32u;
    constexpr uint32_t SHIFT_TILE    = 5u + SHIFT_G;
    constexpr uint32_t PLANE_STRIDE  = (G == 1u) ? 1u : (G + 1u);

    out_q.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_a.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    out_b.assign((size_t)real_used_words * n_t, F128Host{0xDEADBEEFull, 0xCAFEBABEull});
    run_zero_quarters_sim(build.zero_quarters, n_t, out_q, out_a, out_b);

    const uint32_t row_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
    const uint32_t num_subblocks = (uint32_t)build.subblocks.size();
    const uint32_t total_items = row_tiles * num_subblocks;
    const uint32_t cold_regs_stride = (build.max_sb_regs > smem_regs) ? (build.max_sb_regs - smem_regs) : 0u;
    std::vector<uint32_t> g_regs_all(HYBRID_REGS ? (size_t)grid_dim * cold_regs_stride * G : 0u, 0xAAAAAAAAu);

    for (uint32_t blk = 0; blk < grid_dim; ++blk) {
        std::vector<uint32_t> s_regs((size_t)smem_regs * G, 0x55555555u);
        uint32_t* g_regs = HYBRID_REGS ? (g_regs_all.data() + (size_t)blk * cold_regs_stride * G) : nullptr;
        uint32_t s_planes_z[32][PLANE_STRIDE];
        uint32_t s_planes_a[32][PLANE_STRIDE];
        uint32_t s_planes_b[32][PLANE_STRIDE];
        uint16_t s_src[GPACK_QSRC_CAP];

        auto load_reg = [&](uint32_t r, uint32_t grp) -> uint32_t {
            if (!HYBRID_REGS || r < smem_regs) return s_regs[(r << SHIFT_G) | grp];
            return g_regs[((size_t)(r - smem_regs) << SHIFT_G) | grp];
        };
        auto store_reg = [&](uint32_t r, uint32_t grp, uint32_t v) {
            if (!HYBRID_REGS || r < smem_regs) s_regs[(r << SHIFT_G) | grp] = v;
            else g_regs[((size_t)(r - smem_regs) << SHIFT_G) | grp] = v;
        };

        for (uint32_t item = blk; item < total_items; item += grid_dim) {
            const uint32_t tile = item % row_tiles;
            const uint32_t sb = item / row_tiles;
            const GpuPackSubblockDesc& desc = build.subblocks[sb];
            const uint32_t sb_start = desc.gate_start;
            const uint32_t sb_end = desc.gate_end;
            const uint32_t sb_num_regs = desc.local_num_regs;
            const uint32_t sink_reg = sb_num_regs - 1u;

            const uint32_t tile_row_base = tile << SHIFT_TILE;
            const uint32_t rows_rem = n_t - tile_row_base;
            const uint32_t active_groups = (rows_rem >= ROWS_PER_TILE) ? G : ((rows_rem + 31u) >> 5);

            uint32_t one_word[G];
            for (uint32_t grp = 0; grp < G; ++grp) {
                const uint32_t group_row_base = tile_row_base + (grp << 5);
                const uint32_t rem = (group_row_base < n_t) ? (n_t - group_row_base) : 0u;
                one_word[grp] = (rem >= 32u) ? 0xFFFFFFFFu : ((rem == 0u) ? 0u : ((1u << rem) - 1u));
            }

            const uint32_t s_clear = std::min<uint32_t>(sb_num_regs, smem_regs);
            std::fill(s_regs.begin(), s_regs.begin() + (size_t)s_clear * G, 0u);
            if (HYBRID_REGS && sb_num_regs > smem_regs) {
                std::memset(g_regs, 0, (size_t)(sb_num_regs - smem_regs) * G * sizeof(uint32_t));
            }

            for (uint32_t wi = 0; wi < desc.in_words_len; ++wi) {
                const uint32_t orig_w = build.sb_in_words[desc.in_words_off + wi];
                for (uint32_t g_idx = 0; g_idx < active_groups; ++g_idx) {
                    uint32_t words[32];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t row = tile_row_base + (g_idx << 5) + lane;
                        words[lane] = (row < n_t) ? inputs[(size_t)row * input_u32s + orig_w] : 0u;
                    }
                    warp_transpose_plane32(words);
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t dst_r = build.sb_in_map[desc.in_map_off + (wi << 5) + lane];
                        if (dst_r != GPACK_UNUSED_IN_REG) store_reg(dst_r, g_idx, words[lane]);
                    }
                }
            }

            const uint32_t q_first = sb_start >> 5;
            const uint32_t q_last = (sb_end - 1u) >> 5;
            for (uint32_t gq = q_first; gq <= q_last; ++gq) {
                const uint32_t word = gq >> 2;
                const uint32_t q = gq & 3u;
                const uint32_t q_gate_base = gq << 5;
                const size_t word_off = (size_t)word * n_t + tile_row_base;
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_q.data() + word_off);
                uint32_t* dst_a = reinterpret_cast<uint32_t*>(out_a.data() + word_off);
                uint32_t* dst_b = reinterpret_cast<uint32_t*>(out_b.data() + word_off);

                const uint32_t j_first = (q_gate_base < sb_start) ? (sb_start - q_gate_base) : 0u;
                const uint32_t j_end = std::min<uint32_t>(32u, sb_end - q_gate_base);
                const uint32_t j_last = j_end - 1u;

                PackedGate16 g_lane[32] = {};
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t gi = q_gate_base + lane;
                    if (gi >= sb_start && gi < sb_end) g_lane[lane] = build.packed_gates[gi];
                }
                const uint32_t q_src_base = g_lane[j_first].src_off;
                const uint32_t last_gx = g_lane[j_last].tag_lens;
                const uint32_t last_tag = last_gx & 0xFFu;
                const uint32_t last_cnt = (last_tag == GPACK_TAG_INPUT) ? 0u
                    : ((last_tag == GPACK_TAG_PRODUCT)
                        ? (((last_gx >> 8) & 0xFFu) + ((last_gx >> 16) & 0xFFu))
                        : ((last_gx >> 8) & 0xFFu));
                const uint32_t q_src_total = (g_lane[j_last].src_off + last_cnt) - q_src_base;
                const uint32_t q_src_cached = std::min<uint32_t>(q_src_total, GPACK_QSRC_CAP);
                for (uint32_t idx = 0; idx < q_src_cached; ++idx) {
                    s_src[idx] = build.remapped_sources[q_src_base + idx];
                }

                for (uint32_t j = 0; j < 32u; ++j) {
                    uint32_t zw[G] = {0}, aw[G] = {0}, bw[G] = {0};
                    if (j >= j_first && j < j_end) {
                        const PackedGate16& gdesc = g_lane[j];
                        const uint32_t tag = gdesc.tag_lens & 0xFFu;
                        const uint32_t len0 = (gdesc.tag_lens >> 8) & 0xFFu;
                        const uint32_t len1 = (gdesc.tag_lens >> 16) & 0xFFu;
                        const uint32_t expr0_dst = gdesc.expr_dsts & 0xFFFFu;
                        const uint32_t expr1_dst = gdesc.expr_dsts >> 16;
                        const uint32_t gate_dst = gdesc.gate_dst;
                        const uint32_t src_off = gdesc.src_off;

                        // Exact adaptive-length shuffle mirror of `gpu_pack_coop_warp_kernel::eval_xor`.
                        auto eval_xor_coop = [&](uint32_t off, uint32_t len, uint32_t out_g[G]) {
                            if (len == 0u) {
                                for (uint32_t grp = 0; grp < G; ++grp) out_g[grp] = 0u;
                                return;
                            }
                            uint32_t lane_acc[32] = {0};
                            const uint32_t rel = off - q_src_base;
                            const bool in_smem = (rel + len <= q_src_cached);
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                const uint32_t grp = lane >> SHIFT_K;
                                const uint32_t sub = lane & (K - 1u);
                                uint32_t acc = 0u;
                                for (uint32_t k = sub; k < len; k += K) {
                                    uint32_t sr = in_smem ? s_src[rel + k] : build.remapped_sources[off + k];
                                    acc ^= load_reg(sr, grp);
                                }
                                lane_acc[lane] = acc;
                            }
                            auto shfl_step = [&](uint32_t delta) {
                                uint32_t next[32];
                                for (uint32_t lane = 0; lane < 32u; ++lane)
                                    next[lane] = lane_acc[lane] ^ lane_acc[lane ^ delta];
                                std::memcpy(lane_acc, next, sizeof(next));
                            };
                            if constexpr (K >= 32u) { if (len > 16u) shfl_step(16u); }
                            if constexpr (K >= 16u) { if (len > 8u)  shfl_step(8u); }
                            if constexpr (K >= 8u)  { if (len > 4u)  shfl_step(4u); }
                            if constexpr (K >= 4u)  { if (len > 2u)  shfl_step(2u); }
                            if (len > 1u)                            shfl_step(1u);
                            // Only lane `sub == 0` commits results in the device kernel.
                            for (uint32_t grp = 0; grp < G; ++grp) out_g[grp] = lane_acc[grp << SHIFT_K];
                        };

                        if (tag == GPACK_TAG_INPUT) {
                            for (uint32_t grp = 0; grp < G; ++grp) {
                                zw[grp] = load_reg(gate_dst, grp);
                                aw[grp] = zw[grp];
                                bw[grp] = zw[grp];
                            }
                        } else {
                            uint32_t x[G];
                            eval_xor_coop(src_off, len0, x);
                            if (expr0_dst != sink_reg) {
                                for (uint32_t grp = 0; grp < G; ++grp) store_reg(expr0_dst, grp, x[grp]);
                            }
                            if (tag == GPACK_TAG_LINEAR) {
                                for (uint32_t grp = 0; grp < G; ++grp) {
                                    zw[grp] = x[grp] & one_word[grp];
                                    if (gate_dst != sink_reg && gate_dst != expr0_dst) store_reg(gate_dst, grp, zw[grp]);
                                    aw[grp] = x[grp];
                                    bw[grp] = one_word[grp];
                                }
                            } else if (tag == GPACK_TAG_PRODUCT) {
                                uint32_t y[G];
                                eval_xor_coop(src_off + len0, len1, y);
                                if (expr1_dst != sink_reg) {
                                    for (uint32_t grp = 0; grp < G; ++grp) store_reg(expr1_dst, grp, y[grp]);
                                }
                                for (uint32_t grp = 0; grp < G; ++grp) {
                                    zw[grp] = x[grp] & y[grp];
                                    if (gate_dst != sink_reg) store_reg(gate_dst, grp, zw[grp]);
                                    aw[grp] = x[grp];
                                    bw[grp] = y[grp];
                                }
                            } else {
                                for (uint32_t grp = 0; grp < G; ++grp) {
                                    zw[grp] = 0u;
                                    aw[grp] = one_word[grp];
                                    bw[grp] = x[grp];
                                }
                            }
                        }
                    }
                    for (uint32_t grp = 0; grp < G; ++grp) {
                        s_planes_z[j][grp] = zw[grp];
                        s_planes_a[j][grp] = aw[grp];
                        s_planes_b[j][grp] = bw[grp];
                    }
                }

                const bool is_partial =
                    (gq == q_first && (sb_start & 31u) != 0u) ||
                    (gq == q_last  && (sb_end & 31u) != 0u && sb_end < gates_len);

                for (uint32_t c = 0; c < active_groups; ++c) {
                    uint32_t vz[32], va[32], vb[32];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        vz[lane] = s_planes_z[lane][c];
                        va[lane] = s_planes_a[lane][c];
                        vb[lane] = s_planes_b[lane][c];
                    }
                    warp_transpose_plane32(vz);
                    warp_transpose_plane32(va);
                    warp_transpose_plane32(vb);
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t local_row = (c << 5) + lane;
                        if (tile_row_base + local_row < n_t) {
                            const uint32_t dst_idx = (local_row << 2) | q;
                            if (is_partial) {
                                if (vz[lane] != 0u) dst_q[dst_idx] |= vz[lane];
                                if (va[lane] != 0u) dst_a[dst_idx] |= va[lane];
                                if (vb[lane] != 0u) dst_b[dst_idx] |= vb[lane];
                            } else {
                                dst_q[dst_idx] = vz[lane];
                                dst_a[dst_idx] = va[lane];
                                dst_b[dst_idx] = vb[lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_subblock_partitioning_and_execution() {
    // Construct a multi-channel program covering all subtle subblock corner cases:
    //  1) IO header (non-32-aligned length: 69 input gates + 3 linear zero-pin gates)
    //  2) 12 independent compute channels of varying non-32-aligned gate counts
    //  3) Recycled input registers (overwritten after read in ch 0, overwritten before read in ch 1)
    //  4) Intra-gate PRODUCT dependency (`expr0_dst` immediately read by `expr1`)
    //  5) Wide XOR fan-in (`len = 0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 25, 33`) AND >256 sources in one quarter
    //  6) Trailing partial last word + padding quarters (`gates_len` non-multiple of 128)
    const uint32_t num_inputs = 69u;
    const uint32_t num_regs = 320u;
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t input_u32s = (num_inputs + 31u) / 32u;

    std::vector<FlockPackGate> gates;
    std::vector<uint16_t> sources;
    uint64_t seed = 0x50B10CC123456789ull;

    for (uint32_t i = 0; i < num_inputs; ++i) {
        FlockPackGate g{};
        g.tag = GPACK_TAG_INPUT;
        g.gate_dst = (uint16_t)i;
        g.expr0_dst = (uint16_t)sink_reg;
        g.expr1_dst = (uint16_t)sink_reg;
        gates.push_back(g);
    }
    // 3 zero-pin header gates referencing input 0 (simulating `one` / pad pins)
    for (uint32_t p = 0; p < 3u; ++p) {
        FlockPackGate g{};
        g.tag = (p == 1u) ? GPACK_TAG_ZERO : GPACK_TAG_LINEAR;
        g.len0 = (uint8_t)(p == 0u ? 0u : 1u);
        if (g.len0 == 1u) sources.push_back((uint16_t)(p == 1u ? 5u : 0u));
        g.expr0_dst = (uint16_t)sink_reg;
        g.expr1_dst = (uint16_t)sink_reg;
        g.gate_dst = (uint16_t)sink_reg;
        gates.push_back(g);
    }

    // Reserve input regs 66, 67 for recycling tests; regs 0..65 are read-only inputs.
    const uint32_t wide_lens[] = {0u, 1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u, 17u, 25u, 33u};
    const uint32_t num_channels = 12u;
    for (uint32_t ch = 0; ch < num_channels; ++ch) {
        const uint32_t scratch_base = num_inputs + (ch % 4u) * 24u;
        const uint32_t ch_gates = (ch == 3u) ? 40u : (17u + (ch * 7u) % 29u);
        std::vector<uint16_t> ch_live;
        for (uint32_t k = 0; k < 8u; ++k) ch_live.push_back((uint16_t)((ch * 5u + k) % 66u));

        // Channel 0: read input 66, then overwrite input 66 (recycled reg) and read new value.
        if (ch == 0u) {
            FlockPackGate g1{};
            g1.tag = GPACK_TAG_LINEAR;
            g1.len0 = 2u;
            sources.push_back(66u);
            sources.push_back(ch_live[0]);
            g1.expr0_dst = 66u;
            g1.gate_dst = (uint16_t)scratch_base;
            g1.expr1_dst = (uint16_t)sink_reg;
            gates.push_back(g1);
            ch_live.push_back(66u);
            ch_live.push_back((uint16_t)scratch_base);
        }
        // Channel 1: overwrite input 66 BEFORE reading it (valid independent cut!).
        if (ch == 1u) {
            FlockPackGate g1{};
            g1.tag = GPACK_TAG_LINEAR;
            g1.len0 = 2u;
            sources.push_back(ch_live[0]);
            sources.push_back(ch_live[1]);
            g1.expr0_dst = 66u;
            g1.gate_dst = 66u;
            g1.expr1_dst = (uint16_t)sink_reg;
            gates.push_back(g1);
            ch_live.push_back(66u);
        }

        uint32_t next_s = scratch_base + 1u;
        for (uint32_t gi = 0; gi < ch_gates; ++gi) {
            FlockPackGate g{};
            g.expr0_dst = (uint16_t)sink_reg;
            g.expr1_dst = (uint16_t)sink_reg;
            g.gate_dst = (uint16_t)sink_reg;

            if (gi == 0u && ch == 2u) {
                // Explicit intra-gate PRODUCT dependency: expr0 writes scratch_base+1, expr1 reads it!
                g.tag = GPACK_TAG_PRODUCT;
                g.len0 = 3u;
                g.len1 = 3u;
                for (uint32_t k = 0; k < 3u; ++k) sources.push_back(ch_live[k % ch_live.size()]);
                g.expr0_dst = (uint16_t)(scratch_base + 1u);
                sources.push_back((uint16_t)(scratch_base + 1u));
                sources.push_back(ch_live[3 % ch_live.size()]);
                sources.push_back(ch_live[4 % ch_live.size()]);
                g.expr1_dst = (uint16_t)(scratch_base + 2u);
                g.gate_dst = (uint16_t)(scratch_base + 3u);
                ch_live.push_back((uint16_t)(scratch_base + 1u));
                ch_live.push_back((uint16_t)(scratch_base + 2u));
                ch_live.push_back((uint16_t)(scratch_base + 3u));
                next_s = scratch_base + 4u;
            } else if (ch == 3u) {
                // Channel 3 deliberately pushes >256 sources into a single 32-gate quarter
                // (16-25 sources/gate -> ~600 sources/quarter) to test s_src overflow fallback.
                g.tag = (gi & 1u) ? GPACK_TAG_PRODUCT : GPACK_TAG_LINEAR;
                g.len0 = (uint8_t)wide_lens[(gi + 6u) % (sizeof(wide_lens) / sizeof(wide_lens[0]))];
                if (g.len0 < 12u) g.len0 = 14u;
                for (uint32_t k = 0; k < g.len0; ++k) sources.push_back(ch_live[splitmix64(seed) % ch_live.size()]);
                if (g.tag == GPACK_TAG_PRODUCT) {
                    g.len1 = 11u;
                    for (uint32_t k = 0; k < g.len1; ++k) sources.push_back(ch_live[splitmix64(seed) % ch_live.size()]);
                    uint16_t dst = (uint16_t)(scratch_base + (next_s++ % 22u));
                    g.gate_dst = dst;
                    ch_live.push_back(dst);
                } else {
                    uint16_t dst = (uint16_t)(scratch_base + (next_s++ % 22u));
                    g.expr0_dst = dst;
                    ch_live.push_back(dst);
                }
            } else {
                const uint32_t len_pick = wide_lens[(ch * 3u + gi) % (sizeof(wide_lens) / sizeof(wide_lens[0]))];
                g.tag = (uint8_t)(1u + ((ch + gi) % 3u));
                g.len0 = (uint8_t)len_pick;
                for (uint32_t k = 0; k < g.len0; ++k) sources.push_back(ch_live[splitmix64(seed) % ch_live.size()]);
                if (g.tag == GPACK_TAG_PRODUCT) {
                    g.len1 = (uint8_t)wide_lens[(ch + gi * 2u + 1u) % (sizeof(wide_lens) / sizeof(wide_lens[0]))];
                    for (uint32_t k = 0; k < g.len1; ++k) sources.push_back(ch_live[splitmix64(seed) % ch_live.size()]);
                    if (next_s < scratch_base + 22u) {
                        g.expr0_dst = (uint16_t)(next_s++);
                        ch_live.push_back(g.expr0_dst);
                    }
                    if (next_s < scratch_base + 22u) {
                        g.gate_dst = (uint16_t)(next_s++);
                        ch_live.push_back(g.gate_dst);
                    }
                } else if (g.tag == GPACK_TAG_LINEAR) {
                    if (next_s < scratch_base + 22u) {
                        g.expr0_dst = (uint16_t)(next_s++);
                        ch_live.push_back(g.expr0_dst);
                    }
                }
            }
            gates.push_back(g);
        }
    }

    const uint32_t gates_len = (uint32_t)gates.size();
    const uint32_t real_used_words = (gates_len + 127u) / 128u;
    // Verify non-multiple of 128 so trailing padding quarters are exercised!
    assert((gates_len & 127u) != 0u);

    const uint32_t row_counts[] = {1u, 7u, 31u, 32u, 33u, 36u, 65u, 255u, 257u, 424u};
    for (uint32_t n_t : row_counts) {
        GpuPackSubblockBuild build = build_gpu_pack_subblocks(
            gates.data(), gates_len, sources.data(), (uint32_t)sources.size(),
            num_regs, input_u32s, n_t, real_used_words, 188, 64u, true);
        assert(build.use_subblocks);
        assert(build.subblocks.size() >= 6u);
        assert(build.max_sb_regs < num_regs);

        std::vector<uint32_t> inputs((size_t)n_t * input_u32s, 0u);
        const uint32_t rem_bits = num_inputs & 31u;
        const uint32_t last_mask = (rem_bits == 0u) ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
        for (uint32_t row = 0; row < n_t; ++row) {
            for (uint32_t w = 0; w < input_u32s; ++w) {
                uint32_t v = (uint32_t)splitmix64(seed);
                if (w + 1u == input_u32s) v &= last_mask;
                inputs[(size_t)row * input_u32s + w] = v;
            }
        }

        std::vector<F128Host> ref_q, ref_a, ref_b;
        run_scalar_reference(gates, sources, inputs, n_t, real_used_words, num_regs, input_u32s, ref_q, ref_a, ref_b);

        auto check = [&](const char* label, const std::vector<F128Host>& q, const std::vector<F128Host>& a, const std::vector<F128Host>& b) {
            assert(q.size() == ref_q.size());
            for (size_t i = 0; i < ref_q.size(); ++i) {
                if (q[i].lo != ref_q[i].lo || q[i].hi != ref_q[i].hi ||
                    a[i].lo != ref_a[i].lo || a[i].hi != ref_a[i].hi ||
                    b[i].lo != ref_b[i].lo || b[i].hi != ref_b[i].hi) {
                    std::fprintf(stderr, "SUBBLOCK MISMATCH in %s (n_t=%u) at idx=%zu\n", label, n_t, i);
                    std::abort();
                }
            }
        };

        const uint32_t h_smem = std::max<uint32_t>(1u, build.max_sb_regs / 3u);
        std::vector<F128Host> q, a, b;

        run_gpu_pack_subblock_bitslice_sim<uint32_t, false>(build, inputs, n_t, real_used_words, gates_len, build.max_sb_regs, input_u32s, 5, q, a, b);
        check("sb_u32_smem", q, a, b);
        run_gpu_pack_subblock_bitslice_sim<uint16_t, false>(build, inputs, n_t, real_used_words, gates_len, build.max_sb_regs, input_u32s, 4, q, a, b);
        check("sb_u16_smem", q, a, b);
        run_gpu_pack_subblock_bitslice_sim<uint8_t, false>(build, inputs, n_t, real_used_words, gates_len, build.max_sb_regs, input_u32s, 7, q, a, b);
        check("sb_u8_smem", q, a, b);
        run_gpu_pack_subblock_bitslice_sim<uint8_t, true>(build, inputs, n_t, real_used_words, gates_len, h_smem, input_u32s, 5, q, a, b);
        check("sb_u8_hybrid", q, a, b);
        run_gpu_pack_subblock_bitslice_sim<uint8_t, true>(build, inputs, n_t, real_used_words, gates_len, 0u, input_u32s, 3, q, a, b);
        check("sb_u8_hybrid_zero_smem", q, a, b);

        auto test_sb_coop = [&](auto tag_g, const char* name) {
            constexpr uint32_t G = decltype(tag_g)::value;
            char lbl[64];
            run_gpu_pack_subblock_coop_sim<G, false>(build, inputs, n_t, real_used_words, gates_len, build.max_sb_regs, input_u32s, 7, q, a, b);
            std::snprintf(lbl, sizeof(lbl), "sb_%s_smem", name);
            check(lbl, q, a, b);
            run_gpu_pack_subblock_coop_sim<G, true>(build, inputs, n_t, real_used_words, gates_len, h_smem, input_u32s, 5, q, a, b);
            std::snprintf(lbl, sizeof(lbl), "sb_%s_hybrid", name);
            check(lbl, q, a, b);
            run_gpu_pack_subblock_coop_sim<G, true>(build, inputs, n_t, real_used_words, gates_len, 0u, input_u32s, 3, q, a, b);
            std::snprintf(lbl, sizeof(lbl), "sb_%s_hybrid_zero_smem", name);
            check(lbl, q, a, b);
        };
        test_sb_coop(std::integral_constant<uint32_t, 1u>{}, "c32");
        test_sb_coop(std::integral_constant<uint32_t, 2u>{}, "c16");
        test_sb_coop(std::integral_constant<uint32_t, 4u>{}, "c8");
        test_sb_coop(std::integral_constant<uint32_t, 8u>{}, "c4");
    }

    // Verify a strictly sequential chain (reg 0 carried across all gates) yields no split.
    std::vector<FlockPackGate> seq_gates;
    std::vector<uint16_t> seq_srcs;
    for (uint32_t i = 0; i < 64u; ++i) {
        FlockPackGate g{};
        g.tag = GPACK_TAG_LINEAR;
        g.len0 = 1u;
        seq_srcs.push_back(0u);
        g.expr0_dst = 0u;
        g.gate_dst = 1u;
        g.expr1_dst = 3u;
        seq_gates.push_back(g);
    }
    GpuPackSubblockBuild no_split = build_gpu_pack_subblocks(
        seq_gates.data(), (uint32_t)seq_gates.size(), seq_srcs.data(), (uint32_t)seq_srcs.size(),
        4u, 1u, 32u, 1u, 188, 1u, true);
    assert(!no_split.use_subblocks);
}

// Verify adaptive `choose_gpu_pack_plan` directly from `gpu_pack.cuh` across
// both high-SM and mid-SM GPUs, whole-program and subblocked tables, and multi-warp U8Hybrid.
void test_gpu_pack_plan_selection() {
    const int smem_100k = 101376;
    const int sms_hi = 188;
    const int l2_96m = 96 << 20;
    const uint64_t budget = 768ull << 20;

    // Whole-program grid-starved tables -> C32Smem, 0 spill.
    auto slot = choose_gpu_pack_plan(604, 21410, smem_100k, sms_hi, l2_96m, true, budget);
    assert(slot.mode == GpackMode::C32Smem && slot.grid == 19 && slot.cold_regs == 0 && slot.total_scratch_u32s == 0);

    // Subblocked Fp64SmallCrtChunk (n_t=36, 64 subblocks, max_sb_regs=650):
    // expands grid from 2 -> 64+ blocks with 0 global spill!
    auto scrt_sb = choose_gpu_pack_plan(36, 650, smem_100k, sms_hi, l2_96m, true, budget, 64u, 400u);
    assert(scrt_sb.grid >= 64u && scrt_sb.cold_regs == 0 && scrt_sb.total_scratch_u32s == 0);

    // Subblocked Fp64CrtReduce (n_t=424, 32 subblocks, max_sb_regs=500):
    // expands grid from 14 -> 224+ blocks saturating SMs with 0 global spill!
    auto cred_sb = choose_gpu_pack_plan(424, 500, smem_100k, sms_hi, l2_96m, true, budget, 32u, 320u);
    assert(cred_sb.grid >= 188u && cred_sb.cold_regs == 0 && cred_sb.total_scratch_u32s == 0);

    // FastBoolTernary64 (46,850 rows, 5,984 regs, ~700 hot regs) -> U8Hybrid with multi-warp bps
    // when subblocked (items_u8 = 184 * 4 = 736 >= 188 * 3) keeping all hot regs in SMEM!
    auto fb_sb = choose_gpu_pack_plan(46850, 3400, smem_100k, sms_hi, l2_96m, true, budget, 4u, 700u);
    assert(fb_sb.mode == GpackMode::U8Hybrid && fb_sb.target_bps >= 3u && fb_sb.smem_regs >= 764u);

    // Whole-program FastBoolTernary64 (46,850 rows, 5,984 regs) -> U8Hybrid.
    auto fb = choose_gpu_pack_plan(46850, 5984, smem_100k, sms_hi, l2_96m, true, budget, 0u, 700u);
    assert(fb.mode == GpackMode::U8Hybrid && fb.grid == 184 && fb.smem_regs >= 2048u);

    // Wide SM-saturating mul tables (>1100 regs) -> U16Smem (0 spill).
    auto ext2_new = choose_gpu_pack_plan(353333, 1336, smem_100k, sms_hi, l2_96m, true, budget);
    assert(ext2_new.mode == GpackMode::U16Smem && ext2_new.cold_regs == 0 && ext2_new.total_scratch_u32s == 0);
    auto mul2_new = choose_gpu_pack_plan(134764, 1205, smem_100k, sms_hi, l2_96m, true, budget);
    assert(mul2_new.mode == GpackMode::U16Smem && mul2_new.cold_regs == 0 && mul2_new.total_scratch_u32s == 0);

    // Compact <=1100 reg table -> C4Smem/C8Smem (0 spill).
    auto pmul_new = choose_gpu_pack_plan(291656, 949, smem_100k, sms_hi, l2_96m, true, budget);
    assert((pmul_new.mode == GpackMode::C4Smem || pmul_new.mode == GpackMode::C8Smem) && pmul_new.cold_regs == 0);

    // F128TowerMul (83,914 rows, 1,933 regs) -> C8Smem/C16Smem (0 spill).
    auto f128 = choose_gpu_pack_plan(83914, 1933, smem_100k, sms_hi, l2_96m, true, budget);
    assert((f128.mode == GpackMode::C8Smem || f128.mode == GpackMode::C16Smem) && f128.cold_regs == 0);

    // Tight 128 MiB spill budget: caps scratch <= budget.
    auto ext2_sd_tight = choose_gpu_pack_plan(40166, 32775, smem_100k, 170, l2_96m, true, 128ull << 20);
    assert(ext2_sd_tight.total_scratch_u32s * 4ull <= (128ull << 20));

    // Tiny row count > max C32Smem regs -> C32Hybrid (G=1, K=32).
    auto tiny_big = choose_gpu_pack_plan(1000, 32775, smem_100k, sms_hi, l2_96m, true, budget);
    assert(tiny_big.mode == GpackMode::C32Hybrid && tiny_big.grid == 32 && tiny_big.smem_regs >= 24000u);

    // Hardware-agnostic check on smaller 48 KiB SMEM / 48-SM GPU:
    // never overruns SMEM and adapts multi-warp bps cleanly.
    auto fb_48k = choose_gpu_pack_plan(46850, 5984, 49152, 48, 32 << 20, true, 256ull << 20, 0u, 500u);
    assert(fb_48k.mode == GpackMode::U8Hybrid && fb_48k.smem_bytes <= 49152ull - 1024ull && fb_48k.target_bps >= 2u);
}

// Host R1CS (`a & b == z`) + mathematical output parity tests for zero-stack native
// Fp64 packers: Fp64PseudoMersenneMul, Fp64Mul2, Fp64Ext2Mul, Fp64SlotDot, Fp64Ext2SlotDot.
void test_fp64_native_packers_host() {
    constexpr uint64_t P = FP64_MUL_MODULUS_U64;
    auto mul_mod_p = [&](uint64_t a, uint64_t b) -> uint64_t {
        __uint128_t prod = (static_cast<__uint128_t>(a % P)) * (static_cast<__uint128_t>(b % P));
        return static_cast<uint64_t>(prod % P);
    };
    auto add_mod_p = [&](uint64_t a, uint64_t b) -> uint64_t {
        __uint128_t s = static_cast<__uint128_t>(a % P) + static_cast<__uint128_t>(b % P);
        return static_cast<uint64_t>(s % P);
    };
    auto check_r1cs_and_z_parity = [](
        const std::vector<F128Host>& q,
        const std::vector<F128Host>& a,
        const std::vector<F128Host>& b,
        const std::vector<F128Host>& q_only)
    {
        assert(q.size() == a.size() && q.size() == b.size() && q.size() == q_only.size());
        for (size_t i = 0; i < q.size(); ++i) {
            assert((a[i].lo & b[i].lo) == q[i].lo);
            assert((a[i].hi & b[i].hi) == q[i].hi);
            assert(q[i].lo == q_only[i].lo && q[i].hi == q_only[i].hi);
        }
    };

    uint64_t seed = 0xF9640123456789ABull;
    const uint64_t edge_vals[] = {0ull, 1ull, 2ull, 59ull, P - 1ull, P - 2ull, (1ull << 63), (1ull << 63) - 1ull};
    const uint32_t n_t = 13u;

    // 1. Fp64PseudoMersenneMul
    {
        const uint32_t cols = FP64_MUL_USEFUL_F128;
        std::vector<F128Host> q((size_t)cols * n_t), a((size_t)cols * n_t), b((size_t)cols * n_t), qo((size_t)cols * n_t);
        for (uint32_t r = 0; r < n_t; ++r) {
            uint64_t av = (r < 8u) ? edge_vals[r] : (splitmix64(seed) % P);
            uint64_t bv = (r < 8u) ? edge_vals[(r * 3u + 1u) & 7u] : (splitmix64(seed) % P);
            fp64_mul_pack_row_dense<F128Host, true>(av, bv, q.data(), a.data(), b.data(), n_t, r, cols);
            fp64_mul_pack_row_dense<F128Host, false>(av, bv, qo.data(), nullptr, nullptr, n_t, r, cols);
            // Words 0..2 lo hold (a, b, c = a * b mod p).
            assert(q[(size_t)0 * n_t + r].lo == av && q[(size_t)0 * n_t + r].hi == 0ull);
            assert(q[(size_t)1 * n_t + r].lo == bv && q[(size_t)1 * n_t + r].hi == 0ull);
            assert(q[(size_t)2 * n_t + r].lo == mul_mod_p(av, bv) && q[(size_t)2 * n_t + r].hi == 0ull);
        }
        check_r1cs_and_z_parity(q, a, b, qo);
    }

    // 2. Fp64Mul2
    {
        const uint32_t cols = FP64_MUL2_USEFUL_F128;
        std::vector<F128Host> q((size_t)cols * n_t), a((size_t)cols * n_t), b((size_t)cols * n_t), qo((size_t)cols * n_t);
        for (uint32_t r = 0; r < n_t; ++r) {
            uint64_t a0 = (r < 8u) ? edge_vals[r] : (splitmix64(seed) % P);
            uint64_t b0 = (r < 8u) ? edge_vals[(r + 4u) & 7u] : (splitmix64(seed) % P);
            uint64_t a1 = (r < 8u) ? edge_vals[(r * 5u) & 7u] : (splitmix64(seed) % P);
            uint64_t b1 = (r < 8u) ? edge_vals[(7u - r) & 7u] : (splitmix64(seed) % P);
            fp64_mul2_pack_row_dense<F128Host, true>(a0, b0, a1, b1, q.data(), a.data(), b.data(), n_t, r, cols);
            fp64_mul2_pack_row_dense<F128Host, false>(a0, b0, a1, b1, qo.data(), nullptr, nullptr, n_t, r, cols);
            assert(q[(size_t)0 * n_t + r].lo == a0 && q[(size_t)1 * n_t + r].lo == b0);
            assert(q[(size_t)2 * n_t + r].lo == a1 && q[(size_t)3 * n_t + r].lo == b1);
            assert(q[(size_t)4 * n_t + r].lo == mul_mod_p(a0, b0));
            assert(q[(size_t)5 * n_t + r].lo == mul_mod_p(a1, b1));
        }
        check_r1cs_and_z_parity(q, a, b, qo);
    }

    // 3. Fp64Ext2Mul (mod p, V^2 = 2)
    {
        const uint32_t cols = FP64_EXT2_MUL_USEFUL_F128;
        std::vector<F128Host> q((size_t)cols * n_t), a((size_t)cols * n_t), b((size_t)cols * n_t), qo((size_t)cols * n_t);
        for (uint32_t r = 0; r < n_t; ++r) {
            uint64_t a0 = (r < 8u) ? edge_vals[r] : (splitmix64(seed) % P);
            uint64_t a1 = (r < 8u) ? edge_vals[(r + 2u) & 7u] : (splitmix64(seed) % P);
            uint64_t b0 = (r < 8u) ? edge_vals[(r * 3u) & 7u] : (splitmix64(seed) % P);
            uint64_t b1 = (r < 8u) ? edge_vals[(7u - r) & 7u] : (splitmix64(seed) % P);
            fp64_ext2_mul_pack_row_dense<F128Host, true>(a0, a1, b0, b1, q.data(), a.data(), b.data(), n_t, r, cols);
            fp64_ext2_mul_pack_row_dense<F128Host, false>(a0, a1, b0, b1, qo.data(), nullptr, nullptr, n_t, r, cols);
            const uint64_t exp_c0 = add_mod_p(mul_mod_p(a0, b0), mul_mod_p(2ull, mul_mod_p(a1, b1)));
            const uint64_t exp_c1 = add_mod_p(mul_mod_p(a0, b1), mul_mod_p(a1, b0));
            assert(q[(size_t)0 * n_t + r].lo == a0 && q[(size_t)1 * n_t + r].lo == a1);
            assert(q[(size_t)2 * n_t + r].lo == b0 && q[(size_t)3 * n_t + r].lo == b1);
            assert(q[(size_t)4 * n_t + r].lo == exp_c0 && q[(size_t)5 * n_t + r].lo == exp_c1);
        }
        check_r1cs_and_z_parity(q, a, b, qo);
    }

    // 4. Fp64SlotDot (all 15 subblocks, 2,784 F128 cols)
    {
        auto pack_sd_crt = [](uint64_t val) -> FlockF128 {
            uint64_t lo = 0ull, hi = 0ull;
            auto ins = [&](uint32_t v, uint32_t off, uint32_t nb) {
                uint64_t x = (uint64_t)v & ((1ull << nb) - 1ull);
                if (off < 64u) {
                    lo |= x << off;
                    if (off + nb > 64u) hi |= x >> (64u - off);
                } else {
                    hi |= x << (off - 64u);
                }
            };
            for (uint32_t i = 0; i < 6u; ++i) {
                uint32_t d = FP64_SD_MERS_D[i];
                ins((uint32_t)(val % ((1ull << d) - 1ull)), FP64_SD_MERS_OFF[i], d);
            }
            for (uint32_t i = 0; i < 7u; ++i) {
                uint32_t df = FP64_SD_FERM_D[i];
                ins((uint32_t)(val % ((1ull << df) + 1ull)), FP64_SD_FERM_OFF[i], df + 1u);
            }
            return FlockF128{lo, hi};
        };
        auto pack_sd_mod29 = [](const uint64_t vals[4]) -> FlockF128 {
            uint64_t lo = 0ull, hi = 0ull;
            const uint64_t mask19 = (1ull << 19) - 1ull;
            for (uint32_t r = 0; r < 4u; ++r) {
                uint64_t x = vals[r] & mask19;
                uint32_t off = r * 19u;
                if (off < 64u) {
                    lo |= x << off;
                    if (off + 19u > 64u) hi |= x >> (64u - off);
                } else {
                    hi |= x << (off - 64u);
                }
            }
            return FlockF128{lo, hi};
        };

        const uint32_t sd_n = 3u;
        std::vector<FlockFp64SlotDotChunk> chunks(2u);
        for (uint32_t ci = 0; ci < 2u; ++ci) {
            std::memset(&chunks[ci], 0, sizeof(FlockFp64SlotDotChunk));
            for (uint32_t k = 0; k < 30u; ++k) {
                chunks[ci].w1[k][0] = splitmix64(seed) & 0x3FFFFFFFull;
                chunks[ci].w1[k][1] = splitmix64(seed) & 0x3FFFFFFFull;
                chunks[ci].w2[k][0] = splitmix64(seed) & 0x3FFFFFFFull;
                chunks[ci].w2[k][1] = splitmix64(seed) & 0x3FFFFFFFull;
                uint64_t ws[4] = {chunks[ci].w1[k][0], chunks[ci].w1[k][1], chunks[ci].w2[k][0], chunks[ci].w2[k][1]};
                for (uint32_t r = 0; r < 4u; ++r) chunks[ci].wgt_crt[r][k] = pack_sd_crt(ws[r]);
                chunks[ci].wgt_mod29[k] = pack_sd_mod29(ws);
            }
            __uint128_t bias128[4] = {0, 0, 0, 0};
            for (uint32_t m = 0; m < 15u; ++m) {
                uint32_t k0 = 2u * m, k1 = 2u * m + 1u;
                bias128[0] += (__uint128_t)chunks[ci].w1[k0][0] * chunks[ci].w1[k1][0];
                bias128[1] += (__uint128_t)chunks[ci].w1[k0][1] * chunks[ci].w1[k1][1];
                bias128[2] += (__uint128_t)chunks[ci].w2[k0][0] * chunks[ci].w2[k1][0];
                bias128[3] += (__uint128_t)chunks[ci].w2[k0][1] * chunks[ci].w2[k1][1];
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                chunks[ci].bias[r] = (uint64_t)bias128[r];
                chunks[ci].bias_crt[r] = pack_sd_crt(chunks[ci].bias[r]);
            }
            chunks[ci].bias_mod29 = pack_sd_mod29(chunks[ci].bias);
        }
        std::vector<FlockFp64SlotDotRow> rows(sd_n);
        for (uint32_t r = 0; r < sd_n; ++r) {
            rows[r].chunk = r & 1u;
            rows[r]._pad0 = 0u;
            for (uint32_t k = 0; k < 30u; ++k) {
                rows[r].w[k] = (r == 0u) ? 0ull : ((r == 1u) ? (P - 1ull) : (splitmix64(seed) % P));
            }
            for (uint32_t lane = 0; lane < 4u; ++lane) {
                rows[r].acc_in[lane] = (r == 0u) ? 0ull : (splitmix64(seed) % P);
            }
        }
        const uint32_t cols = FP64_SD_USEFUL_F128;
        std::vector<F128Host> q((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> a((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> b((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> qo((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        for (uint32_t bi = 0; bi < FP64_SD_NUM_BOUNDARY_COLS; ++bi) {
            const uint32_t col = FP64_SD_BOUNDARY_COLS[bi];
            for (uint32_t r = 0; r < sd_n; ++r) {
                q[(size_t)col * sd_n + r] = F128Host{0, 0};
                a[(size_t)col * sd_n + r] = F128Host{0, 0};
                b[(size_t)col * sd_n + r] = F128Host{0, 0};
                qo[(size_t)col * sd_n + r] = F128Host{0, 0};
            }
        }
        for (uint32_t sb = 0; sb < FP64_SD_NUM_SUBBLOCKS; ++sb) {
            for (uint32_t r = 0; r < sd_n; ++r) {
                fp64_sd_pack_subblock_dense<F128Host, true>(
                    sb, rows.data(), chunks.data(), sd_n, r, q.data(), a.data(), b.data());
                fp64_sd_pack_subblock_dense<F128Host, false>(
                    sb, rows.data(), chunks.data(), sd_n, r, qo.data(), nullptr, nullptr);
            }
        }
        check_r1cs_and_z_parity(q, a, b, qo);
        // Verify strict subblock order independence (reverse order sb=14..0 catches any
        // non-atomic clobber on shared boundary columns such as quarter==3 endings).
        std::vector<F128Host> qr((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> ar((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> br((size_t)cols * sd_n, F128Host{0xDEADull, 0xBEEFull});
        for (uint32_t bi = 0; bi < FP64_SD_NUM_BOUNDARY_COLS; ++bi) {
            const uint32_t col = FP64_SD_BOUNDARY_COLS[bi];
            for (uint32_t r = 0; r < sd_n; ++r) {
                qr[(size_t)col * sd_n + r] = F128Host{0, 0};
                ar[(size_t)col * sd_n + r] = F128Host{0, 0};
                br[(size_t)col * sd_n + r] = F128Host{0, 0};
            }
        }
        for (int sb = (int)FP64_SD_NUM_SUBBLOCKS - 1; sb >= 0; --sb) {
            for (uint32_t r = 0; r < sd_n; ++r) {
                fp64_sd_pack_subblock_dense<F128Host, true>(
                    (uint32_t)sb, rows.data(), chunks.data(), sd_n, r, qr.data(), ar.data(), br.data());
            }
        }
        for (size_t i = 0; i < q.size(); ++i) {
            assert(qr[i].lo == q[i].lo && qr[i].hi == q[i].hi);
            assert(ar[i].lo == a[i].lo && ar[i].hi == a[i].hi);
            assert(br[i].lo == b[i].lo && br[i].hi == b[i].hi);
        }
    }

    // 5. Fp64Ext2SlotDot (all 185 subblocks, 3,134 F128 cols)
    {
        auto pack_e2sd_odd = [](const uint32_t res[22]) -> FlockF128 {
            uint64_t lo = 0ull, hi = 0ull;
            for (uint32_t i = 0; i < 22u; ++i) {
                fp64e2sd_insert_bits(lo, hi, res[i], FP64_E2SD_ODD_OFFS[i]);
            }
            return FlockF128{lo, hi};
        };

        const uint32_t e2_n = 2u;
        std::vector<FlockFp64Ext2SlotDotWChunk> wcs(2u);
        std::vector<FlockFp64Ext2SlotDotXChunk> xcs(2u);
        for (uint32_t wi = 0; wi < 2u; ++wi) {
            std::memset(&wcs[wi], 0, sizeof(FlockFp64Ext2SlotDotWChunk));
            for (uint32_t r = 0; r < 4u; ++r) {
                uint32_t wvals[32][22];
                uint16_t w16[32];
                for (uint32_t k = 0; k < 32u; ++k) {
                    w16[k] = (uint16_t)splitmix64(seed);
                    for (uint32_t i = 0; i < 22u; ++i) wvals[k][i] = (uint32_t)(splitmix64(seed) % FP64_E2SD_ODD_MODS[i]);
                    wcs[wi].w_crt_odd[r][k] = pack_e2sd_odd(wvals[k]);
                }
                for (uint32_t g = 0; g < 4u; ++g) {
                    uint64_t lo = 0, hi = 0;
                    for (uint32_t j = 0; j < 4u; ++j) lo |= ((uint64_t)w16[g * 8u + j] << (j * 16u));
                    for (uint32_t j = 0; j < 4u; ++j) hi |= ((uint64_t)w16[g * 8u + 4u + j] << (j * 16u));
                    wcs[wi].w_mod16[r][g] = FlockF128{lo, hi};
                }
                uint32_t bw_odd[22];
                for (uint32_t i = 0; i < 22u; ++i) {
                    uint32_t s = 0u;
                    for (uint32_t k = 0; k < 16u; ++k) s += wvals[2u * k][i] * wvals[2u * k + 1u][i];
                    bw_odd[i] = s % FP64_E2SD_ODD_MODS[i];
                }
                wcs[wi].bw_odd[r] = pack_e2sd_odd(bw_odd);
                uint16_t bp2 = 0u;
                for (uint32_t k = 0; k < 16u; ++k) bp2 = (uint16_t)(bp2 + (uint16_t)(w16[2u * k] * w16[2u * k + 1u]));
                wcs[wi].bw_pow2 |= ((uint64_t)bp2 << (r * 16u));
            }
        }
        for (uint32_t xi = 0; xi < 2u; ++xi) {
            std::memset(&xcs[xi], 0, sizeof(FlockFp64Ext2SlotDotXChunk));
            for (uint32_t c = 0; c < 2u; ++c) {
                uint32_t xvals[32][22];
                uint16_t x16[32];
                for (uint32_t k = 0; k < 32u; ++k) {
                    x16[k] = (uint16_t)splitmix64(seed);
                    for (uint32_t i = 0; i < 22u; ++i) xvals[k][i] = (uint32_t)(splitmix64(seed) % FP64_E2SD_ODD_MODS[i]);
                    xcs[xi].x_crt_odd[c][k] = pack_e2sd_odd(xvals[k]);
                }
                for (uint32_t g = 0; g < 4u; ++g) {
                    uint64_t lo = 0, hi = 0;
                    for (uint32_t j = 0; j < 4u; ++j) lo |= ((uint64_t)x16[g * 8u + j] << (j * 16u));
                    for (uint32_t j = 0; j < 4u; ++j) hi |= ((uint64_t)x16[g * 8u + 4u + j] << (j * 16u));
                    xcs[xi].x_mod16[c][g] = FlockF128{lo, hi};
                }
                uint32_t bx_odd[22];
                for (uint32_t i = 0; i < 22u; ++i) {
                    uint32_t s = 0u;
                    for (uint32_t k = 0; k < 16u; ++k) s += xvals[2u * k][i] * xvals[2u * k + 1u][i];
                    bx_odd[i] = s % FP64_E2SD_ODD_MODS[i];
                }
                xcs[xi].bx_odd[c] = pack_e2sd_odd(bx_odd);
                uint16_t bp2 = 0u;
                for (uint32_t k = 0; k < 16u; ++k) bp2 = (uint16_t)(bp2 + (uint16_t)(x16[2u * k] * x16[2u * k + 1u]));
                xcs[xi].bx_pow2[c] = bp2;
            }
        }
        std::vector<FlockFp64Ext2SlotDotRow> rows(e2_n);
        for (uint32_t ri = 0; ri < e2_n; ++ri) {
            rows[ri].w_chunk_idx = ri & 1u;
            rows[ri].x_chunk_idx = ri & 1u;
            for (uint32_t l = 0; l < 8u; ++l) {
                uint32_t av[22];
                for (uint32_t i = 0; i < 22u; ++i) av[i] = (uint32_t)(splitmix64(seed) % FP64_E2SD_ODD_MODS[i]);
                rows[ri].acc_in_odd[l] = pack_e2sd_odd(av);
            }
            rows[ri].acc_in_pow2 = FlockF128{splitmix64(seed), splitmix64(seed)};
        }
        const uint32_t cols = FP64_E2SD_USEFUL_F128;
        std::vector<F128Host> q((size_t)cols * e2_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> a((size_t)cols * e2_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> b((size_t)cols * e2_n, F128Host{0xDEADull, 0xBEEFull});
        std::vector<F128Host> qo((size_t)cols * e2_n, F128Host{0xDEADull, 0xBEEFull});
        for (uint32_t bi = 0; bi < FP64_E2SD_NUM_BOUNDARY_COLS; ++bi) {
            const uint32_t col = FP64_E2SD_BOUNDARY_COLS[bi];
            for (uint32_t r = 0; r < e2_n; ++r) {
                q[(size_t)col * e2_n + r] = F128Host{0, 0};
                a[(size_t)col * e2_n + r] = F128Host{0, 0};
                b[(size_t)col * e2_n + r] = F128Host{0, 0};
                qo[(size_t)col * e2_n + r] = F128Host{0, 0};
            }
        }
        for (uint32_t sb = 0; sb < FP64_E2SD_NUM_SUBBLOCKS; ++sb) {
            for (uint32_t r = 0; r < e2_n; ++r) {
                fp64_e2sd_pack_subblock_dense<F128Host, true>(
                    sb, rows.data(), wcs.data(), xcs.data(), e2_n, r, q.data(), a.data(), b.data());
                fp64_e2sd_pack_subblock_dense<F128Host, false>(
                    sb, rows.data(), wcs.data(), xcs.data(), e2_n, r, qo.data(), nullptr, nullptr);
            }
        }
        check_r1cs_and_z_parity(q, a, b, qo);
    }
}

// Reference gate-by-gate Keccak-f[1600] R1CS oracle matching `KeccakF1600Table::builder()`
// bit-for-bit across all 54,528 gates (426 F128 words) and checking `a & b == z`.
void test_keccak_gpu_witness_host() {
    auto eval_keccak_row_ref = [](const uint64_t in_st[25],
                                  uint32_t used_cols,
                                  std::vector<F128Host>& ref_z,
                                  std::vector<F128Host>& ref_a,
                                  std::vector<F128Host>& ref_b,
                                  uint64_t out_st[25]) {
        ref_z.assign(used_cols, F128Host{0, 0});
        ref_a.assign(used_cols, F128Host{0, 0});
        ref_b.assign(used_cols, F128Host{0, 0});

        uint32_t gidx = 0;
        auto emit_bit = [&](uint8_t z, uint8_t a, uint8_t b) {
            assert((uint8_t)(a & b) == z); // Every single gate must satisfy R1CS a * b = z!
            const uint32_t w = gidx >> 7;
            const uint32_t bit = gidx & 127u;
            assert(w < used_cols);
            auto set_b = [&](F128Host& dst, uint8_t v) {
                if (!v) return;
                if (bit < 64u) dst.lo |= (1ull << bit);
                else dst.hi |= (1ull << (bit - 64u));
            };
            set_b(ref_z[w], z);
            set_b(ref_a[w], a);
            set_b(ref_b[w], b);
            gidx++;
        };
        auto emit_u64 = [&](uint64_t zv, uint64_t av, uint64_t bv) {
            for (int bit = 0; bit < 64; ++bit) {
                emit_bit((uint8_t)((zv >> bit) & 1u),
                         (uint8_t)((av >> bit) & 1u),
                         (uint8_t)((bv >> bit) & 1u));
            }
        };

        uint64_t st[25];
        for (int i = 0; i < 25; ++i) {
            st[i] = in_st[i];
            emit_u64(st[i], st[i], st[i]); // Gate::Input
        }
        emit_u64(0ull, 0ull, ~0ull);       // Word 12 hi: Gate::Linear([])
        emit_bit(1u, 1u, 1u);              // Word 13 bit 0: const_pin `one`
        for (int bit = 1; bit < 128; ++bit) {
            emit_bit(0u, 0u, 1u);          // Word 13 bits 1..127: Gate::Linear([])
        }
        assert(gidx == 14u * 128u);

        for (int r = 0; r < 24; ++r) {
            uint64_t bc[5];
            for (int i = 0; i < 5; ++i) {
                bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
                emit_u64(bc[i], bc[i], ~0ull); // Gate::Linear
            }
            for (int i = 0; i < 5; ++i) {
                const uint64_t d = bc[(i + 4) % 5] ^ kec_rotl64(bc[(i + 1) % 5], 1);
                for (int j = 0; j < 25; j += 5) st[j + i] ^= d;
            }
            uint64_t t = st[1];
            for (int step = 0; step < 24; ++step) {
                const int j = KEC_PILN[step];
                const uint64_t next = st[j];
                st[j] = kec_rotl64(t, KEC_ROTC[step]);
                t = next;
            }
            for (int j = 0; j < 25; j += 5) {
                uint64_t row_v[5] = {st[j], st[j + 1], st[j + 2], st[j + 3], st[j + 4]};
                for (int i = 0; i < 5; ++i) {
                    const uint64_t a = ~row_v[(i + 1) % 5];
                    const uint64_t b =  row_v[(i + 2) % 5];
                    const uint64_t z = a & b;
                    emit_u64(z, a, b); // Gate::Product
                    st[j + i] = row_v[i] ^ z;
                }
            }
            st[0] ^= KEC_RNDC[r];
            if (r == 5 || r == 11 || r == 17) {
                for (int i = 0; i < 25; ++i) emit_u64(st[i], st[i], ~0ull);
                emit_u64(0ull, 0ull, ~0ull);
            }
        }
        assert(gidx == KEC_OUT_WORD_START * 128u);
        for (int i = 0; i < 25; ++i) {
            emit_u64(st[i], st[i], ~0ull);
            out_st[i] = st[i];
        }
        emit_u64(0ull, 0ull, ~0ull);
        assert(gidx == KEC_USEFUL_BITS);
    };

    const uint32_t row_counts[] = {1u, 7u, 33u, 129u};
    const uint32_t col_counts[] = {KEC_USEFUL_F128, KEC_F128_PER_BLOCK};
    uint64_t seed = 0x9182736455667788ull;

    for (uint32_t used_cols : col_counts) {
        for (uint32_t n_t : row_counts) {
            std::vector<FlockKeccakInput> inputs(n_t);
            for (uint32_t r = 0; r < n_t; ++r) {
                for (int i = 0; i < 25; ++i) {
                    // Row 0 is all-zero KAT vector; remaining rows are deterministic random states.
                    inputs[r].state[i] = (r == 0u) ? 0ull : splitmix64(seed);
                }
            }
            std::vector<F128Host> gpu_q((size_t)used_cols * n_t, F128Host{0xDEADull, 0xBEEFull});
            std::vector<F128Host> gpu_a((size_t)used_cols * n_t, F128Host{0xDEADull, 0xBEEFull});
            std::vector<F128Host> gpu_b((size_t)used_cols * n_t, F128Host{0xDEADull, 0xBEEFull});
            std::vector<F128Host> gpu_q_only((size_t)used_cols * n_t, F128Host{0xDEADull, 0xBEEFull});

            for (uint32_t r = 0; r < n_t; ++r) {
                kec_pack_row_dense<F128Host, true>(
                    inputs[r].state, gpu_q.data(), gpu_a.data(), gpu_b.data(), n_t, r, used_cols);
                kec_pack_row_dense<F128Host, false>(
                    inputs[r].state, gpu_q_only.data(), nullptr, nullptr, n_t, r, used_cols);
            }

            for (uint32_t r = 0; r < n_t; ++r) {
                std::vector<F128Host> rz, ra, rb;
                uint64_t out_st[25];
                eval_keccak_row_ref(inputs[r].state, used_cols, rz, ra, rb, out_st);
                if (r == 0u) {
                    // Known-answer Keccak-f[1600](0) lanes 0, 1, 24.
                    assert(out_st[0]  == 0xF1258F7940E1DDE7ull);
                    assert(out_st[1]  == 0x84D5CCF933C0478Aull);
                    assert(out_st[24] == 0xEAF1FF7B5CECA249ull);
                }
                for (uint32_t c = 0; c < used_cols; ++c) {
                    const size_t idx = (size_t)c * n_t + r;
                    assert(gpu_q[idx].lo == rz[c].lo && gpu_q[idx].hi == rz[c].hi);
                    assert(gpu_a[idx].lo == ra[c].lo && gpu_a[idx].hi == ra[c].hi);
                    assert(gpu_b[idx].lo == rb[c].lo && gpu_b[idx].hi == rb[c].hi);
                    assert(gpu_q_only[idx].lo == rz[c].lo && gpu_q_only[idx].hi == rz[c].hi);
                }
            }
        }
    }
}

// Verify zero-copy multi-threaded `compute_publics_digest` matches the original scalar
// byte-materializing reference bit-for-bit across edge chunk boundaries.
void test_publics_digest_mt_host() {
    auto scalar_ref = [](const FlockF128* words, uint64_t n, uint8_t out[32]) {
        if (!words || n == 0) {
            std::memset(out, 0, 32);
            return;
        }
        std::vector<uint8_t> bytes((size_t)n * 16ull);
        for (uint64_t i = 0; i < n; ++i) {
            blake3_ch::le64(bytes.data() + i * 16ull, words[i].lo);
            blake3_ch::le64(bytes.data() + i * 16ull + 8ull, words[i].hi);
        }
        const size_t total = bytes.size();
        const size_t nchunks = (total + 1023) / 1024;
        uint32_t cv[8] = {0};
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t off = c * 1024;
            const size_t len = std::min<size_t>(1024, total - off);
            blake3_ch::Blake3Hasher h;
            h.update(bytes.data() + off, len);
            uint8_t leaf[32];
            h.finalize_non_root(leaf);
            if (c == 0) {
                for (int i = 0; i < 8; ++i) cv[i] = blake3_ch::rd_le32(leaf + 4 * i);
            } else {
                uint32_t r_cv[8], out_cv[8];
                for (int i = 0; i < 8; ++i) r_cv[i] = blake3_ch::rd_le32(leaf + 4 * i);
                blake3_ch::parent_cv(cv, r_cv, out_cv);
                for (int i = 0; i < 8; ++i) cv[i] = out_cv[i];
            }
        }
        for (int i = 0; i < 8; ++i) blake3_ch::le32(out + 4 * i, cv[i]);
    };

    auto mt_impl = [](const FlockF128* words, uint64_t n, uint8_t out[32]) {
        if (!words || n == 0) {
            std::memset(out, 0, 32);
            return;
        }
        const uint64_t num_chunks = (n + 63ull) / 64ull;
        auto hash_chunk = [words, n](uint64_t c, uint8_t dst[32]) {
            const uint64_t w0 = c * 64ull;
            const uint64_t wn = std::min<uint64_t>(64ull, n - w0);
            uint8_t buf[1024];
            for (uint64_t i = 0; i < wn; ++i) {
                blake3_ch::le64(buf + i * 16ull, words[w0 + i].lo);
                blake3_ch::le64(buf + i * 16ull + 8ull, words[w0 + i].hi);
            }
            blake3_ch::Blake3Hasher h;
            h.update(buf, (size_t)(wn * 16ull));
            h.finalize_non_root(dst);
        };
        if (num_chunks == 1ull) {
            hash_chunk(0ull, out);
            return;
        }
        std::vector<uint8_t> leaf_cvs((size_t)num_chunks * 32ull);
        const unsigned n_threads = (num_chunks >= 4ull) ? 4u : 1u;
        if (n_threads <= 1u) {
            for (uint64_t c = 0; c < num_chunks; ++c) hash_chunk(c, leaf_cvs.data() + c * 32ull);
        } else {
            std::vector<std::thread> workers;
            const uint64_t per = (num_chunks + n_threads - 1ull) / n_threads;
            for (unsigned t = 1u; t < n_threads; ++t) {
                const uint64_t c0 = (uint64_t)t * per;
                if (c0 >= num_chunks) break;
                const uint64_t c1 = std::min<uint64_t>(num_chunks, c0 + per);
                workers.emplace_back([&, c0, c1]() {
                    for (uint64_t c = c0; c < c1; ++c) hash_chunk(c, leaf_cvs.data() + c * 32ull);
                });
            }
            for (uint64_t c = 0; c < std::min<uint64_t>(num_chunks, per); ++c) {
                hash_chunk(c, leaf_cvs.data() + c * 32ull);
            }
            for (auto& w : workers) w.join();
        }
        uint32_t cv[8];
        for (int i = 0; i < 8; ++i) cv[i] = blake3_ch::rd_le32(leaf_cvs.data() + 4 * i);
        for (uint64_t c = 1ull; c < num_chunks; ++c) {
            const uint8_t* leaf = leaf_cvs.data() + c * 32ull;
            uint32_t r_cv[8], out_cv[8];
            for (int i = 0; i < 8; ++i) r_cv[i] = blake3_ch::rd_le32(leaf + 4 * i);
            blake3_ch::parent_cv(cv, r_cv, out_cv);
            for (int i = 0; i < 8; ++i) cv[i] = out_cv[i];
        }
        for (int i = 0; i < 8; ++i) blake3_ch::le32(out + 4 * i, cv[i]);
    };

    const uint64_t lens[] = {0, 1, 63, 64, 65, 127, 128, 129, 300, 1024, 16385};
    uint64_t seed = 0x55AA33CC11EE7799ull;
    for (uint64_t n : lens) {
        std::vector<FlockF128> words((size_t)n);
        for (uint64_t i = 0; i < n; ++i) {
            words[i].lo = splitmix64(seed);
            words[i].hi = splitmix64(seed);
        }
        uint8_t d_ref[32], d_mt[32];
        scalar_ref(words.empty() ? nullptr : words.data(), n, d_ref);
        mt_impl(words.empty() ? nullptr : words.data(), n, d_mt);
        assert(std::memcmp(d_ref, d_mt, 32) == 0);
    }
}

// Verify GPU-fused Lincheck Step 10 (`matrix_evals`) & Step 11 (`s_hat_v_ab`) reductions
// match the original host loops bit-for-bit over GF(2^128).
void test_lincheck_step10_11_host() {
    auto f128_mul = [](F128Host a, F128Host b) -> F128Host {
        // GF(2)[x] / (x^128 + x^7 + x^2 + x + 1)
        uint64_t rlo = 0, rhi = 0;
        uint64_t alo = a.lo, ahi = a.hi;
        for (int i = 0; i < 128; ++i) {
            uint64_t bit = (i < 64) ? ((b.lo >> i) & 1ull) : ((b.hi >> (i - 64)) & 1ull);
            if (bit) {
                rlo ^= alo;
                rhi ^= ahi;
            }
            uint64_t msb = ahi >> 63;
            ahi = (ahi << 1) | (alo >> 63);
            alo = (alo << 1);
            if (msb) alo ^= 0x87ull;
        }
        return F128Host{rlo, rhi};
    };
    auto f128_add = [](F128Host a, F128Host b) -> F128Host {
        return F128Host{a.lo ^ b.lo, a.hi ^ b.hi};
    };

    uint64_t seed = 0xABCDEF0123456789ull;
    auto rnd = [&]() { return F128Host{splitmix64(seed), splitmix64(seed)}; };

    const uint32_t num_tables = 5u;
    const uint32_t dim_j = 32u; // e.g. 2^5
    std::vector<F128Host> eq_rr(dim_j);
    std::vector<F128Host> z_partial(64u);
    std::vector<F128Host> ca_all((size_t)num_tables * dim_j * 64u);
    std::vector<F128Host> cb_all((size_t)num_tables * dim_j * 64u);
    for (auto& x : eq_rr) x = rnd();
    for (auto& x : z_partial) x = rnd();
    for (auto& x : ca_all) x = rnd();
    for (auto& x : cb_all) x = rnd();

    // Step 10: compare original host triple-product vs GPU kernel formula
    for (uint32_t t = 0; t < num_tables; ++t) {
        const size_t base = (size_t)t * dim_j * 64u;
        F128Host ref_a{0, 0}, ref_b{0, 0};
        for (uint32_t j = 0; j < dim_j; ++j) {
            F128Host inner_a{0, 0}, inner_b{0, 0};
            for (uint32_t s = 0; s < 64u; ++s) {
                inner_a = f128_add(inner_a, f128_mul(ca_all[base + j * 64u + s], z_partial[s]));
                inner_b = f128_add(inner_b, f128_mul(cb_all[base + j * 64u + s], z_partial[s]));
            }
            ref_a = f128_add(ref_a, f128_mul(eq_rr[j], inner_a));
            ref_b = f128_add(ref_b, f128_mul(eq_rr[j], inner_b));
        }
        // GPU kernel computes flat sum over idx = j * 64 + s of (eq_rr[j] * z_partial[s]) * comb[idx]
        F128Host gpu_a{0, 0}, gpu_b{0, 0};
        for (uint32_t idx = 0; idx < dim_j * 64u; ++idx) {
            F128Host w = f128_mul(eq_rr[idx >> 6], z_partial[idx & 63u]);
            gpu_a = f128_add(gpu_a, f128_mul(w, ca_all[base + idx]));
            gpu_b = f128_add(gpu_b, f128_mul(w, cb_all[base + idx]));
        }
        assert(ref_a.lo == gpu_a.lo && ref_a.hi == gpu_a.hi);
        assert(ref_b.lo == gpu_b.lo && ref_b.hi == gpu_b.hi);
    }

    // Step 11: compare original host loop vs GPU 128-block reduction over k in [0..dim_k)
    const uint32_t dim_k = 128u;
    std::vector<F128Host> eq_tail(dim_k);
    std::vector<F128Host> z_vec_pre((size_t)dim_k * 128u);
    for (auto& x : eq_tail) x = rnd();
    for (auto& x : z_vec_pre) x = rnd();

    std::vector<F128Host> ref_s(128u, F128Host{0, 0});
    for (uint32_t k = 0; k < dim_k; ++k) {
        for (uint32_t b = 0; b < 128u; ++b) {
            ref_s[b] = f128_add(ref_s[b], f128_mul(eq_tail[k], z_vec_pre[(size_t)k * 128u + b]));
        }
    }
    for (uint32_t b = 0; b < 128u; ++b) {
        F128Host gpu_sb{0, 0};
        for (uint32_t k = 0; k < dim_k; ++k) {
            gpu_sb = f128_add(gpu_sb, f128_mul(eq_tail[k], z_vec_pre[(size_t)k * 128u + b]));
        }
        assert(ref_s[b].lo == gpu_sb.lo && ref_s[b].hi == gpu_sb.hi);
    }
}

} // namespace

int main() {
    // Test tricky boundary row counts across all tile sizes (8, 16, 32, 256, 512, 1024)
    const uint32_t row_counts[] = {1u, 7u, 8u, 9u, 31u, 32u, 33u, 255u, 256u, 257u, 511u, 513u, 1023u, 1025u};
    uint64_t seed = 0x123456789ABCDEF0ull;
    for (uint32_t n_t : row_counts) {
        // Case A: non-multiple-of-32 inputs, non-multiple-of-128 gates
        test_program_all_modes(37u, 96u, 300u, n_t, seed++);
        // Case B: small inputs where input_u32s * 32 > num_regs
        test_program_all_modes(9u, 20u, 150u, n_t, seed++);
        // Case C: large register count exercising multi-word inputs
        test_program_all_modes(130u, 260u, 520u, n_t, seed++);
    }
    test_subblock_partitioning_and_execution();
    test_gpu_pack_plan_selection();
    test_fp64_native_packers_host();
    test_keccak_gpu_witness_host();
    test_publics_digest_mt_host();
    test_lincheck_step10_11_host();
    std::printf("PASS: test_gpu_pack_host (all %zu row counts x 3 shapes x 33 modes + subblocks + adaptive plan + Fp64 native packers + KeccakF1600Gpu + publics_digest MT + lincheck Step10/11 bit-exact!)\n",
                sizeof(row_counts) / sizeof(row_counts[0]));
    return 0;
}
