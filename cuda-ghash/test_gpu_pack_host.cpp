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
#include <vector>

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
}

// Mirror of `choose_gpu_pack_plan` from gpu_pack.cuh to verify Blackwell & 32 GiB mode selection.
enum class PlanModeHost : uint8_t { U32Smem, U16Smem, U8Smem, U32Hybrid, U16Hybrid, U8Hybrid };

struct PlanHost {
    PlanModeHost mode;
    uint32_t total_tiles;
    uint32_t grid;
    uint32_t smem_regs;
    uint32_t cold_regs;
    uint64_t spill_bytes;
};

template <typename PlaneT>
PlanHost build_hybrid_host(PlanModeHost m, uint32_t n_t, uint32_t num_regs, size_t usable_smem, size_t ab_mult, uint32_t sms, uint32_t bps, uint64_t max_bytes) {
    using T = PlaneTraitsHost<PlaneT>;
    const size_t base = ab_mult * 32ull * T::PLANE_STRIDE * sizeof(PlaneT);
    const uint32_t tiles = (n_t + T::ROWS_PER_TILE - 1u) >> T::SHIFT_TILE;
    const size_t budget = (bps >= 2u) ? (usable_smem / 2ull) : usable_smem;
    uint32_t smem_r = (budget > base) ? (uint32_t)((budget - base) / (32ull * sizeof(PlaneT))) : 0u;
    if (smem_r >= num_regs) smem_r = num_regs - 1u;
    const uint32_t cold_r = num_regs - smem_r;
    const uint64_t bpw = (uint64_t)cold_r * 32ull * sizeof(PlaneT);
    const uint32_t by_mem = (bpw > 0) ? (uint32_t)std::max<uint64_t>(1ull, max_bytes / bpw) : tiles;
    const uint32_t grid = std::max<uint32_t>(1u, std::min<uint32_t>(tiles, std::min<uint32_t>(by_mem, sms * bps)));
    return PlanHost{m, tiles, grid, smem_r, cold_r, (uint64_t)grid * bpw};
}

PlanHost choose_plan_host(uint32_t n_t, uint32_t num_regs, int max_smem_optin, int sm_count, bool write_ab, uint64_t max_bytes) {
    const size_t raw_smem = (max_smem_optin > 49152) ? (size_t)max_smem_optin : 49152ull;
    const size_t usable = raw_smem - 1024ull;
    const size_t ab = write_ab ? 3ull : 1ull;
    if (ab * 4224ull + (size_t)num_regs * 128ull <= usable) {
        uint32_t t = (n_t + 1023u) >> 10;
        return PlanHost{PlanModeHost::U32Smem, t, t, num_regs, 0, 0};
    }
    if (ab * 2176ull + (size_t)num_regs * 64ull <= usable) {
        uint32_t t = (n_t + 511u) >> 9;
        return PlanHost{PlanModeHost::U16Smem, t, t, num_regs, 0, 0};
    }
    if (ab * 1152ull + (size_t)num_regs * 32ull <= usable) {
        uint32_t t = (n_t + 255u) >> 8;
        return PlanHost{PlanModeHost::U8Smem, t, t, num_regs, 0, 0};
    }
    const uint32_t t8 = (n_t + 255u) >> 8;
    const uint32_t t16 = (n_t + 511u) >> 9;
    const uint32_t t32 = (n_t + 1023u) >> 10;
    const uint32_t sms = (uint32_t)std::max(sm_count, 32);
    const uint32_t half_sms = std::max<uint32_t>(1u, sms >> 1);
    if (t8 <= sms) return build_hybrid_host<uint8_t>(PlanModeHost::U8Hybrid, n_t, num_regs, usable, ab, sms, 1u, max_bytes);
    if (t16 <= sms) {
        PlanHost p16 = build_hybrid_host<uint16_t>(PlanModeHost::U16Hybrid, n_t, num_regs, usable, ab, sms, 1u, max_bytes);
        if (p16.grid >= std::min<uint32_t>(t16, half_sms)) return p16;
        return build_hybrid_host<uint8_t>(PlanModeHost::U8Hybrid, n_t, num_regs, usable, ab, sms, 2u, max_bytes);
    }
    if (t32 > sms && t32 <= sms + (sms >> 2)) {
        PlanHost p32_2 = build_hybrid_host<uint32_t>(PlanModeHost::U32Hybrid, n_t, num_regs, usable, ab, sms, 2u, max_bytes);
        if (p32_2.grid >= t32) return p32_2;
    }
    PlanHost p32 = build_hybrid_host<uint32_t>(PlanModeHost::U32Hybrid, n_t, num_regs, usable, ab, sms, 1u, max_bytes);
    if (p32.grid >= std::min<uint32_t>(t32, half_sms)) return p32;
    PlanHost p16 = build_hybrid_host<uint16_t>(PlanModeHost::U16Hybrid, n_t, num_regs, usable, ab, sms, 1u, max_bytes);
    if (p16.grid >= std::min<uint32_t>(t16, half_sms)) return p16;
    return build_hybrid_host<uint8_t>(PlanModeHost::U8Hybrid, n_t, num_regs, usable, ab, sms, 2u, max_bytes);
}

void test_blackwell_plan_selection() {
    const int smem = 101376;
    const int sms = 188;
    const uint64_t budget96g = 768ull << 20;

    // Fp64SlotDot: 82922 rows -> 162 u16 tiles <= 188 SMs -> U16Hybrid 1-wave!
    auto slot = choose_plan_host(82922, 37255, smem, sms, true, budget96g);
    assert(slot.mode == PlanModeHost::U16Hybrid && slot.grid == 162 && slot.total_tiles == 162 && slot.smem_regs == 1466);

    // Fp64Ext2Mul: 668439 rows -> 653 u32 tiles -> U32Hybrid 1 blk/SM!
    auto ext2 = choose_plan_host(668439, 12032, smem, sms, true, budget96g);
    assert(ext2.mode == PlanModeHost::U32Hybrid && ext2.grid == 188 && ext2.smem_regs == 685);

    // FastBoolTernary64: 206730 rows -> 202 u32 tiles (1.07x sms) -> U32Hybrid 2 blk/SM 1-wave!
    auto fb = choose_plan_host(206730, 8880, smem, sms, true, budget96g);
    assert(fb.mode == PlanModeHost::U32Hybrid && fb.grid == 202 && fb.total_tiles == 202 && fb.smem_regs == 293);

    // Fp64Mul2 & Fp64PseudoMersenneMul: U32Hybrid 1 blk/SM fitting in 96 MiB L2!
    auto mul2 = choose_plan_host(255698, 4742, smem, sms, true, budget96g);
    assert(mul2.mode == PlanModeHost::U32Hybrid && mul2.grid == 188 && mul2.spill_bytes <= (96ull << 20));
    auto pmul = choose_plan_host(409417, 4486, smem, sms, true, budget96g);
    assert(pmul.mode == PlanModeHost::U32Hybrid && pmul.grid == 188 && pmul.spill_bytes <= (96ull << 20));

    // KeccakF1600: 8465 rows -> 34 u8 tiles <= 188 SMs -> U8Hybrid 1 blk/SM (3028 SMEM regs)!
    auto kec = choose_plan_host(8465, 33992, smem, sms, true, budget96g);
    assert(kec.mode == PlanModeHost::U8Hybrid && kec.grid == 34 && kec.smem_regs == 3028);

    // 32 GiB GPU tight spill budget (128 MiB): Fp64SlotDot gracefully stays within 128 MiB!
    auto slot32g = choose_plan_host(82922, 37255, smem, 170, true, 128ull << 20);
    assert(slot32g.spill_bytes <= (128ull << 20));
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
    std::printf("PASS: test_gpu_pack_host (all %zu row counts x 3 shapes x 13 modes + Blackwell plan selection bit-exact!)\n",
                sizeof(row_counts) / sizeof(row_counts[0]));
    return 0;
}
