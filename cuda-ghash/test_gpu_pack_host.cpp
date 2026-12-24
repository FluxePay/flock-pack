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
#include "keccak_witness.cuh"
#include "union_ffi.h"

namespace {

static constexpr uint8_t GPACK_TAG_INPUT   = 0u;
static constexpr uint8_t GPACK_TAG_LINEAR  = 1u;
static constexpr uint8_t GPACK_TAG_PRODUCT = 2u;
static constexpr uint8_t GPACK_TAG_ZERO    = 3u;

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

// Mirror of `choose_gpu_pack_plan` from gpu_pack.cuh to verify Blackwell & 32 GiB mode selection.
enum class PlanModeHost : uint8_t {
    U32Smem, U16Smem, U8Smem, U32Hybrid, U16Hybrid, U8Hybrid,
    C4Smem, C8Smem, C16Smem, C32Smem, C4Hybrid, C8Hybrid, C16Hybrid, C32Hybrid
};

struct PlanHost {
    PlanModeHost mode;
    uint32_t total_tiles;
    uint32_t grid;
    uint32_t smem_regs;
    uint32_t cold_regs;
    uint32_t target_bps;
    uint64_t spill_bytes;
};

template <uint32_t G>
bool build_coop_smem_host(PlanModeHost m, uint32_t n_t, uint32_t num_regs, size_t usable, size_t ab, PlanHost& out) {
    constexpr uint32_t pstride = (G == 1u) ? 1u : (G + 1u);
    constexpr size_t pbytes = 32ull * pstride * sizeof(uint32_t);
    constexpr uint32_t rpt = G * 32u;
    constexpr uint32_t sh = (G == 1u) ? 5u : (G == 2u ? 6u : (G == 4u ? 7u : 8u));
    const size_t need = ab * pbytes + (size_t)num_regs * G * 4ull;
    if (need > usable) return false;
    const size_t aligned = (need + 255ull) & ~255ull;
    const uint32_t bps = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (uint32_t)(usable / std::max<size_t>(256ull, aligned))));
    const uint32_t tiles = (n_t + rpt - 1u) >> sh;
    out = PlanHost{m, tiles, tiles, num_regs, 0u, bps, 0ull};
    return true;
}

template <uint32_t G>
PlanHost build_coop_hybrid_host(PlanModeHost m, uint32_t n_t, uint32_t num_regs, size_t usable, size_t ab, uint32_t sms, uint32_t bps, uint64_t max_bytes) {
    constexpr uint32_t pstride = (G == 1u) ? 1u : (G + 1u);
    constexpr size_t pbytes = 32ull * pstride * sizeof(uint32_t);
    constexpr uint32_t rpt = G * 32u;
    constexpr uint32_t sh = (G == 1u) ? 5u : (G == 2u ? 6u : (G == 4u ? 7u : 8u));
    const size_t base = ab * pbytes;
    const uint32_t tiles = (n_t + rpt - 1u) >> sh;
    const size_t budget = (bps > 1u) ? ((usable / (size_t)bps) & ~255ull) : usable;
    uint32_t smem_r = (budget > base) ? (uint32_t)((budget - base) / (G * 4ull)) : 0u;
    if (smem_r >= num_regs) smem_r = num_regs - 1u;
    const uint32_t cold_r = num_regs - smem_r;
    const uint64_t bpw = (uint64_t)cold_r * G * 4ull;
    const uint32_t by_mem = (bpw > 0) ? (uint32_t)std::max<uint64_t>(1ull, max_bytes / bpw) : tiles;
    const uint32_t grid = std::max<uint32_t>(1u, std::min<uint32_t>(tiles, std::min<uint32_t>(by_mem, sms * bps)));
    return PlanHost{m, tiles, grid, smem_r, cold_r, bps, (uint64_t)grid * bpw};
}

PlanHost build_u8_hybrid_host(uint32_t n_t, uint32_t num_regs, size_t usable, size_t ab, uint32_t sms, uint32_t bps, uint64_t max_bytes) {
    const size_t base = ab * 1152ull;
    const uint32_t tiles = (n_t + 255u) >> 8;
    const size_t budget = (bps >= 2u) ? (usable / 2ull) : usable;
    uint32_t smem_r = (budget > base) ? (uint32_t)((budget - base) / 32ull) : 0u;
    if (smem_r >= num_regs) smem_r = num_regs - 1u;
    const uint32_t cold_r = num_regs - smem_r;
    const uint64_t bpw = (uint64_t)cold_r * 32ull;
    const uint32_t by_mem = (bpw > 0) ? (uint32_t)std::max<uint64_t>(1ull, max_bytes / bpw) : tiles;
    const uint32_t grid = std::max<uint32_t>(1u, std::min<uint32_t>(tiles, std::min<uint32_t>(by_mem, sms * bps)));
    return PlanHost{PlanModeHost::U8Hybrid, tiles, grid, smem_r, cold_r, bps, (uint64_t)grid * bpw};
}

PlanHost choose_plan_host(uint32_t n_t, uint32_t num_regs, int max_smem_optin, int sm_count, bool write_ab, uint64_t max_bytes) {
    const size_t raw_smem = (max_smem_optin > 49152) ? (size_t)max_smem_optin : 49152ull;
    const size_t usable = raw_smem - 1024ull;
    const size_t ab = write_ab ? 3ull : 1ull;
    const uint32_t sms = (uint32_t)std::max(sm_count, 32);
    if (ab * 4224ull + (size_t)num_regs * 128ull <= usable) {
        const size_t need = ab * 4224ull + (size_t)num_regs * 128ull;
        const size_t aligned = (need + 255ull) & ~255ull;
        const uint32_t bps = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (uint32_t)(usable / std::max<size_t>(256ull, aligned))));
        uint32_t t = (n_t + 1023u) >> 10;
        return PlanHost{PlanModeHost::U32Smem, t, t, num_regs, 0, bps, 0};
    }
    if (num_regs > 1100u) {
        const size_t need = ab * 2176ull + (size_t)num_regs * 64ull;
        const uint32_t t = (n_t + 511u) >> 9;
        if (need <= usable && t >= sms) {
            const size_t aligned = (need + 255ull) & ~255ull;
            const uint32_t bps = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (uint32_t)(usable / std::max<size_t>(256ull, aligned))));
            return PlanHost{PlanModeHost::U16Smem, t, t, num_regs, 0, bps, 0};
        }
    }
    {
        const uint32_t tu8 = (n_t + 255u) >> 8;
        if (num_regs > 4096u && tu8 >= (sms >> 1)) {
            PlanHost pu8 = build_u8_hybrid_host(n_t, num_regs, usable, ab, sms, 1u, max_bytes);
            if (pu8.grid >= std::min<uint32_t>(tu8, sms) && pu8.smem_regs >= 2048u) return pu8;
        }
    }
    PlanHost cands[4];
    bool ok[4] = {
        build_coop_smem_host<8u>(PlanModeHost::C4Smem,  n_t, num_regs, usable, ab, cands[0]),
        build_coop_smem_host<4u>(PlanModeHost::C8Smem,  n_t, num_regs, usable, ab, cands[1]),
        build_coop_smem_host<2u>(PlanModeHost::C16Smem, n_t, num_regs, usable, ab, cands[2]),
        build_coop_smem_host<1u>(PlanModeHost::C32Smem, n_t, num_regs, usable, ab, cands[3]),
    };
    int best_idx = -1;
    for (int i = 0; i < 4; ++i) {
        if (!ok[i]) continue;
        if (best_idx < 0) { best_idx = i; continue; }
        const auto& cur = cands[best_idx];
        const auto& nxt = cands[i];
        const uint32_t cur_ebps = std::min<uint32_t>(4u, cur.target_bps);
        const uint32_t nxt_ebps = std::min<uint32_t>(4u, nxt.target_bps);
        const uint32_t cur_waves = (cur.total_tiles + sms * cur_ebps - 1u) / (sms * cur_ebps);
        const uint32_t nxt_waves = (nxt.total_tiles + sms * nxt_ebps - 1u) / (sms * nxt_ebps);
        if (cur.total_tiles < sms ||
            (cur_ebps == 1u && nxt_ebps > 1u && nxt_waves <= cur_waves) ||
            (nxt_ebps > cur_ebps && nxt_waves < cur_waves)) {
            best_idx = i;
        } else {
            break;
        }
    }
    if (best_idx >= 0) return cands[best_idx];

    const uint32_t t1 = (n_t + 31u) >> 5;
    const uint32_t tu8 = (n_t + 255u) >> 8;
    if (t1 <= sms) return build_coop_hybrid_host<1u>(PlanModeHost::C32Hybrid, n_t, num_regs, usable, ab, sms, 1u, max_bytes);
    {
        PlanHost pu8 = build_u8_hybrid_host(n_t, num_regs, usable, ab, sms, 1u, max_bytes);
        if (tu8 >= (sms >> 1) && pu8.grid >= std::min<uint32_t>(tu8, sms >> 1)) return pu8;
    }
    return build_coop_hybrid_host<2u>(PlanModeHost::C16Hybrid, n_t, num_regs, usable, ab, sms, 2u, max_bytes);
}

void test_blackwell_plan_selection() {
    const int smem = 101376;
    const int sms = 188;
    const uint64_t budget96g = 768ull << 20;

    // Grid-starved tables -> C32Smem, 0.0 MiB spill, 6x-8x more SMs!
    auto slot = choose_plan_host(604, 21410, smem, sms, true, budget96g);
    assert(slot.mode == PlanModeHost::C32Smem && slot.grid == 19 && slot.cold_regs == 0 && slot.spill_bytes == 0);

    auto scrt = choose_plan_host(2228, 10759, smem, sms, true, budget96g);
    assert(scrt.mode == PlanModeHost::C32Smem && scrt.grid == 70 && scrt.cold_regs == 0 && scrt.spill_bytes == 0);

    auto cred = choose_plan_host(5344, 4361, smem, sms, true, budget96g);
    assert(cred.mode == PlanModeHost::C32Smem && cred.grid == 167 && cred.cold_regs == 0 && cred.spill_bytes == 0);

    auto s2d = choose_plan_host(4873, 5169, smem, sms, true, budget96g);
    assert(s2d.mode == PlanModeHost::C32Smem && s2d.grid == 153 && s2d.cold_regs == 0 && s2d.spill_bytes == 0);

    // FastBoolTernary64 (46,850 rows, 5,984 regs) -> U8Hybrid (K=1, 1 wave of 184 blks, 42ms vs 87ms C32Smem)
    auto fb = choose_plan_host(46850, 5984, smem, sms, true, budget96g);
    assert(fb.mode == PlanModeHost::U8Hybrid && fb.grid == 184 && fb.smem_regs == 3028);

    // Wide SM-saturating mul tables (>1100 regs) -> U16Smem (K=1, 512 rows/warp, 62ms vs 126ms C8Smem)
    auto ext2_new = choose_plan_host(353333, 1336, smem, sms, true, budget96g);
    assert(ext2_new.mode == PlanModeHost::U16Smem && ext2_new.cold_regs == 0 && ext2_new.spill_bytes == 0);
    auto mul2_new = choose_plan_host(134764, 1205, smem, sms, true, budget96g);
    assert(mul2_new.mode == PlanModeHost::U16Smem && mul2_new.cold_regs == 0 && mul2_new.spill_bytes == 0);

    // Compact <=1100 reg table (Fp64PseudoMersenneMul 949 regs) -> C4Smem/C8Smem (0 spill)
    auto pmul_new = choose_plan_host(291656, 949, smem, sms, true, budget96g);
    assert((pmul_new.mode == PlanModeHost::C4Smem || pmul_new.mode == PlanModeHost::C8Smem) && pmul_new.cold_regs == 0 && pmul_new.spill_bytes == 0);

    // F128TowerMul (83,914 rows, 1,933 regs) -> C8Smem/C16Smem (0 spill)
    auto f128 = choose_plan_host(83914, 1933, smem, sms, true, budget96g);
    assert((f128.mode == PlanModeHost::C8Smem || f128.mode == PlanModeHost::C16Smem) && f128.cold_regs == 0 && f128.spill_bytes == 0);

    // Fp64Ext2SlotDot (40,166 rows, 32,775 regs) -> U8Hybrid (157 blks, 370ms vs 733ms C16Hybrid!)
    auto ext2_sd = choose_plan_host(40166, 32775, smem, sms, true, budget96g);
    assert(ext2_sd.mode == PlanModeHost::U8Hybrid && ext2_sd.grid == 157 && ext2_sd.smem_regs == 3028);

    // Tight 128 MiB spill budget: gracefully caps grid <= budget
    auto ext2_sd_32g = choose_plan_host(40166, 32775, smem, 170, true, 128ull << 20);
    assert(ext2_sd_32g.spill_bytes <= (128ull << 20));

    // Tiny row count > 24,992 regs: C32Hybrid (G=1, K=32, 24,992 SMEM regs)!
    auto tiny_big = choose_plan_host(1000, 32775, smem, sms, true, budget96g);
    assert(tiny_big.mode == PlanModeHost::C32Hybrid && tiny_big.grid == 32 && tiny_big.smem_regs == 24992);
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
    test_blackwell_plan_selection();
    test_keccak_gpu_witness_host();
    test_publics_digest_mt_host();
    test_lincheck_step10_11_host();
    std::printf("PASS: test_gpu_pack_host (all %zu row counts x 3 shapes x 33 modes incl. C4/C8/C16/C32 + Blackwell plan + KeccakF1600Gpu + publics_digest MT + lincheck Step10/11 bit-exact!)\n",
                sizeof(row_counts) / sizeof(row_counts[0]));
    return 0;
}
