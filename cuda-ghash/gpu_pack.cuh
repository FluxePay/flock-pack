#pragma once
// ============================================================================
// Direct-to-d_q Multi-Width Bit-Sliced GPU GateProgram Witness Packer (`gpu_pack.cuh`)
//
// Evaluates compact straight-line boolean GatePrograms directly on the GPU
// using bit-sliced `PlaneT` (`uint32_t`, `uint16_t`, or `uint8_t`) planes per
// thread (1,024 / 512 / 256 rows per warp), 16-byte aligned PackedGate16
// descriptors, coalesced 32-gate quarter preloads (`g_lane` + `s_src[256]`),
// adaptive-length cooperative XOR reductions, frequency-remapped hybrid
// SMEM+Global register files, automatic exact static-liveness subblock
// partitioning with per-subblock local register compaction, and warp-shuffle
// input/output bit-matrix transposes writing directly into `d_q` (and
// optionally `(d_a, d_b)` in the same pass when `WRITE_AB == true`).
//
// Host-compilable section exposes planning & static-liveness subblock builder
// for both `union_prove_ffi.cu` and host C++ oracle tests (`test_gpu_pack_host.cpp`).
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "union_ffi.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include "f128.cuh"
#endif

namespace flock_union {

static constexpr uint8_t GPACK_TAG_INPUT   = 0u;
static constexpr uint8_t GPACK_TAG_LINEAR  = 1u;
static constexpr uint8_t GPACK_TAG_PRODUCT = 2u;
static constexpr uint8_t GPACK_TAG_ZERO    = 3u;

static constexpr uint16_t GPACK_UNUSED_IN_REG = 0xFFFFu;

// Coalesced per-quarter source cache in shared memory (`256 x u16 = 512 B`, 16B aligned).
static constexpr uint32_t GPACK_QSRC_CAP   = 256u;
static constexpr uint32_t GPACK_QSRC_BYTES = GPACK_QSRC_CAP * sizeof(uint16_t);

// 16-byte aligned device gate descriptor with precomputed source offset.
// Loaded in a single 128-bit `LDG.E.128` (`uint4`).
struct alignas(16) PackedGate16 {
    uint32_t tag_lens;   // tag | (len0 << 8) | (len1 << 16)
    uint32_t expr_dsts;  // expr0_dst | (expr1_dst << 16)
    uint32_t gate_dst;   // gate_dst
    uint32_t src_off;    // starting index in d_sources
};

// Descriptor for one independent static-liveness subblock `[gate_start, gate_end)`.
struct alignas(16) GpuPackSubblockDesc {
    uint32_t gate_start;      // first gate index in global GateProgram
    uint32_t gate_end;        // exclusive end gate index (`<= gates_len`)
    uint32_t local_num_regs;  // compact local register count (sink = local_num_regs - 1)
    uint32_t in_words_off;    // offset into d_sb_in_words
    uint32_t in_words_len;    // number of distinct input u32 words live-in to this subblock
    uint32_t in_map_off;      // offset into d_sb_in_map (len = in_words_len * 32)
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GpuPackProgramDev {
    PackedGate16*        d_gates = nullptr;
    uint16_t*            d_sources = nullptr;
    uint16_t*            d_in_to_reg = nullptr;     // optional len `min(input_u32s * 32, num_regs)` remap
    GpuPackSubblockDesc* d_subblocks = nullptr;     // non-null when `num_subblocks > 0`
    uint16_t*            d_sb_in_words = nullptr;   // per-subblock sparse input u32 indices
    uint16_t*            d_sb_in_map = nullptr;     // 32 local reg IDs (or GPACK_UNUSED_IN_REG) per input u32
    uint32_t*            d_zero_quarters = nullptr; // partial boundary + trailing padding quarters to pre-zero
    uint64_t             dense_word_start = 0;
    uint32_t             n_t = 0;
    uint32_t             real_used_words = 0;
    uint32_t             gates_len = 0;
    uint32_t             sources_len = 0;
    uint32_t             num_regs = 0;
    uint32_t             hot_regs = 0;              // regs accessed >= 2 times (whole program)
    uint32_t             input_u32s = 0;
    uint32_t             num_subblocks = 0;
    uint32_t             max_sb_regs = 0;
    uint32_t             max_sb_hot_regs = 0;
    uint32_t             max_sb_gates = 0;
    uint32_t             num_zero_quarters = 0;
    bool                 enabled = false;
};

template <typename PlaneT>
struct GpackPlaneTraits;

template <>
struct GpackPlaneTraits<uint32_t> {
    static constexpr uint32_t BITS_PER_LANE   = 32u;
    static constexpr uint32_t SHIFT_LANE      = 5u;
    static constexpr uint32_t ROWS_PER_TILE   = 1024u;
    static constexpr uint32_t SHIFT_TILE      = 10u;
    static constexpr uint32_t LANES_PER_CHUNK = 1u;
    static constexpr uint32_t PLANE_STRIDE    = 33u; // 132 B/row (odd u32 stride, 0 bank conflicts)
    static constexpr uint32_t PLANE_BYTES     = 32u * PLANE_STRIDE * sizeof(uint32_t); // 4,224 B (16B aligned)
};

template <>
struct GpackPlaneTraits<uint16_t> {
    static constexpr uint32_t BITS_PER_LANE   = 16u;
    static constexpr uint32_t SHIFT_LANE      = 4u;
    static constexpr uint32_t ROWS_PER_TILE   = 512u;
    static constexpr uint32_t SHIFT_TILE      = 9u;
    static constexpr uint32_t LANES_PER_CHUNK = 2u;
    static constexpr uint32_t PLANE_STRIDE    = 34u; // 68 B/row (17 u32 stride, 0 bank conflicts)
    static constexpr uint32_t PLANE_BYTES     = 32u * PLANE_STRIDE * sizeof(uint16_t); // 2,176 B (16B aligned)
};

template <>
struct GpackPlaneTraits<uint8_t> {
    static constexpr uint32_t BITS_PER_LANE   = 8u;
    static constexpr uint32_t SHIFT_LANE      = 3u;
    static constexpr uint32_t ROWS_PER_TILE   = 256u;
    static constexpr uint32_t SHIFT_TILE      = 8u;
    static constexpr uint32_t LANES_PER_CHUNK = 4u;
    static constexpr uint32_t PLANE_STRIDE    = 36u; // 36 B/row (9 u32 stride, 0 bank conflicts)
    static constexpr uint32_t PLANE_BYTES     = 32u * PLANE_STRIDE * sizeof(uint8_t); // 1,152 B (16B aligned)
};

template <uint32_t G>
struct GpackCoopTraits;

template <>
struct GpackCoopTraits<1u> {
    static constexpr uint32_t GROUPS        = 1u;
    static constexpr uint32_t SHIFT_G       = 0u;
    static constexpr uint32_t COOP_LANES    = 32u;
    static constexpr uint32_t SHIFT_K       = 5u;
    static constexpr uint32_t ROWS_PER_TILE = 32u;
    static constexpr uint32_t SHIFT_TILE    = 5u;
    static constexpr uint32_t PLANE_STRIDE  = 1u;  // 32 u32s = 128 B (0 bank conflicts)
    static constexpr uint32_t PLANE_BYTES   = 32u * PLANE_STRIDE * sizeof(uint32_t); // 128 B
    static constexpr uint32_t REG_BYTES     = GROUPS * sizeof(uint32_t);             // 4 B
};

template <>
struct GpackCoopTraits<2u> {
    static constexpr uint32_t GROUPS        = 2u;
    static constexpr uint32_t SHIFT_G       = 1u;
    static constexpr uint32_t COOP_LANES    = 16u;
    static constexpr uint32_t SHIFT_K       = 4u;
    static constexpr uint32_t ROWS_PER_TILE = 64u;
    static constexpr uint32_t SHIFT_TILE    = 6u;
    static constexpr uint32_t PLANE_STRIDE  = 3u;  // odd u32 stride, 0 bank conflicts
    static constexpr uint32_t PLANE_BYTES   = 32u * PLANE_STRIDE * sizeof(uint32_t); // 384 B
    static constexpr uint32_t REG_BYTES     = GROUPS * sizeof(uint32_t);             // 8 B
};

template <>
struct GpackCoopTraits<4u> {
    static constexpr uint32_t GROUPS        = 4u;
    static constexpr uint32_t SHIFT_G       = 2u;
    static constexpr uint32_t COOP_LANES    = 8u;
    static constexpr uint32_t SHIFT_K       = 3u;
    static constexpr uint32_t ROWS_PER_TILE = 128u;
    static constexpr uint32_t SHIFT_TILE    = 7u;
    static constexpr uint32_t PLANE_STRIDE  = 5u;  // odd u32 stride, 0 bank conflicts
    static constexpr uint32_t PLANE_BYTES   = 32u * PLANE_STRIDE * sizeof(uint32_t); // 640 B
    static constexpr uint32_t REG_BYTES     = GROUPS * sizeof(uint32_t);             // 16 B
};

template <>
struct GpackCoopTraits<8u> {
    static constexpr uint32_t GROUPS        = 8u;
    static constexpr uint32_t SHIFT_G       = 3u;
    static constexpr uint32_t COOP_LANES    = 4u;
    static constexpr uint32_t SHIFT_K       = 2u;
    static constexpr uint32_t ROWS_PER_TILE = 256u;
    static constexpr uint32_t SHIFT_TILE    = 8u;
    static constexpr uint32_t PLANE_STRIDE  = 9u;  // odd u32 stride, 0 bank conflicts
    static constexpr uint32_t PLANE_BYTES   = 32u * PLANE_STRIDE * sizeof(uint32_t); // 1,152 B
    static constexpr uint32_t REG_BYTES     = GROUPS * sizeof(uint32_t);             // 32 B
};

// Base dynamic SMEM sizes for `uint32_t` (including quarter source cache).
static constexpr uint32_t GPACK_SMEM_BYTES    = GpackPlaneTraits<uint32_t>::PLANE_BYTES + GPACK_QSRC_BYTES;
static constexpr uint32_t GPACK_AB_SMEM_BYTES = 3u * GpackPlaneTraits<uint32_t>::PLANE_BYTES + GPACK_QSRC_BYTES;

enum class GpackMode : uint8_t {
    U32Smem   = 0,
    U16Smem   = 1,
    U8Smem    = 2,
    U32Hybrid = 3,
    U16Hybrid = 4,
    U8Hybrid  = 5,
    C4Smem    = 6,
    C8Smem    = 7,
    C16Smem   = 8,
    C32Smem   = 9,
    C4Hybrid  = 10,
    C8Hybrid  = 11,
    C16Hybrid = 12,
    C32Hybrid = 13,
};

inline bool is_hybrid_gpack_mode(GpackMode m) {
    return m == GpackMode::U32Hybrid || m == GpackMode::U16Hybrid || m == GpackMode::U8Hybrid ||
           m == GpackMode::C4Hybrid  || m == GpackMode::C8Hybrid  ||
           m == GpackMode::C16Hybrid || m == GpackMode::C32Hybrid;
}

inline const char* gpack_mode_name(GpackMode m) {
    switch (m) {
        case GpackMode::U32Smem:   return "U32Smem";
        case GpackMode::U16Smem:   return "U16Smem";
        case GpackMode::U8Smem:    return "U8Smem";
        case GpackMode::U32Hybrid: return "U32Hybrid";
        case GpackMode::U16Hybrid: return "U16Hybrid";
        case GpackMode::U8Hybrid:  return "U8Hybrid";
        case GpackMode::C4Smem:    return "C4Smem";
        case GpackMode::C8Smem:    return "C8Smem";
        case GpackMode::C16Smem:   return "C16Smem";
        case GpackMode::C32Smem:   return "C32Smem";
        case GpackMode::C4Hybrid:  return "C4Hybrid";
        case GpackMode::C8Hybrid:  return "C8Hybrid";
        case GpackMode::C16Hybrid: return "C16Hybrid";
        case GpackMode::C32Hybrid: return "C32Hybrid";
    }
    return "Unknown";
}

struct GpackLaunchPlan {
    GpackMode mode = GpackMode::U32Smem;
    uint32_t  total_tiles = 0;   // total work items (`row_tiles * max(1, num_subblocks)`)
    uint32_t  grid = 0;
    uint32_t  smem_regs = 0;
    uint32_t  cold_regs = 0;
    uint32_t  rows_per_tile = 1024;
    uint32_t  coop_k = 1;
    uint32_t  target_bps = 1;
    uint32_t  num_subblocks = 0;
    size_t    smem_bytes = 0;
    uint64_t  scratch_u32s_per_warp = 0;
    uint64_t  total_scratch_u32s = 0;
};

// Host-built static-liveness subblock representation for a GateProgram.
struct GpuPackSubblockBuild {
    bool use_subblocks = false;
    std::vector<PackedGate16>        packed_gates;
    std::vector<uint16_t>            remapped_sources;
    std::vector<GpuPackSubblockDesc> subblocks;
    std::vector<uint16_t>            sb_in_words;
    std::vector<uint16_t>            sb_in_map;
    std::vector<uint32_t>            zero_quarters;
    uint32_t max_sb_regs = 0;
    uint32_t max_sb_hot_regs = 0;
    uint32_t max_sb_gates = 0;
};

// Exact static-liveness subblock partitioner and local register compactor.
//
// Proves every cut point `k` has zero cross-cut register dependencies (no gate
// `j >= k` reads a register last written at `w < k`), groups atomic segments
// into balanced subblocks targeting full SM occupancy for the given `(n_t, sm_count)`,
// compacts each subblock's registers by descending access frequency (so hot scratch
// registers occupy SMEM slots `0..smem_regs-1`), builds sparse live-in input word
// tables, and lists all shared partial boundary quarters + trailing padding quarters
// that must be pre-zeroed before `atomicOr` merging.
inline GpuPackSubblockBuild build_gpu_pack_subblocks(
    const FlockPackGate* gates,
    uint32_t gates_len,
    const uint16_t* sources,
    uint32_t sources_len,
    uint32_t num_regs,
    uint32_t input_u32s,
    uint32_t n_t,
    uint32_t real_used_words,
    int sm_count,
    uint32_t min_gates_to_split = 4096u,
    bool force_split_if_cuts = false)
{
    GpuPackSubblockBuild out{};
    if (!gates || gates_len == 0u || num_regs <= 2u || n_t == 0u || real_used_words == 0u) {
        return out;
    }
    if (!force_split_if_cuts && gates_len < min_gates_to_split) {
        return out;
    }

    const uint32_t sms = (uint32_t)std::max(sm_count, 32);
    const uint32_t min_tiles = std::max<uint32_t>(1u, (n_t + 31u) >> 5);
    if (!force_split_if_cuts && min_tiles >= 2u * sms && num_regs <= 1024u) {
        return out;
    }

    // 1. Precompute gate source offsets and verify cursor bounds.
    std::vector<uint32_t> src_offs(gates_len, 0u);
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < gates_len; ++i) {
        src_offs[i] = cur;
        const FlockPackGate& g = gates[i];
        if (g.tag == GPACK_TAG_LINEAR || g.tag == GPACK_TAG_ZERO) {
            cur += (uint32_t)g.len0;
        } else if (g.tag == GPACK_TAG_PRODUCT) {
            cur += (uint32_t)g.len0 + (uint32_t)g.len1;
        }
    }
    if (cur > sources_len || (cur > 0u && !sources)) {
        return out;
    }

    // 2. Exact static-liveness dependency interval sweep using a difference array.
    //    If gate `j` reads register `r` whose most recent write was at gate `w < j`,
    //    every cut point `k in (w, j]` is blocked (`blocked[w + 1]++`, `blocked[j + 1]--`).
    const uint32_t orig_sink = num_regs - 1u;
    std::vector<int32_t> last_write(num_regs, -1);
    std::vector<int32_t> blocked(gates_len + 1u, 0);

    auto mark_read = [&](uint32_t r, uint32_t j) {
        if (r < num_regs) {
            const int32_t w = last_write[r];
            if (w >= 0 && (uint32_t)w < j) {
                blocked[(uint32_t)w + 1u] += 1;
                blocked[j + 1u] -= 1;
            }
        }
    };
    auto mark_write = [&](uint32_t r, uint32_t j) {
        if (r < orig_sink) {
            last_write[r] = (int32_t)j;
        }
    };

    for (uint32_t j = 0u; j < gates_len; ++j) {
        const FlockPackGate& g = gates[j];
        const uint32_t so = src_offs[j];
        if (g.tag == GPACK_TAG_INPUT) {
            mark_read(g.gate_dst, j);
        } else if (g.tag == GPACK_TAG_LINEAR) {
            for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) mark_read(sources[so + k], j);
            mark_write(g.expr0_dst, j);
            if (g.gate_dst != g.expr0_dst) mark_write(g.gate_dst, j);
        } else if (g.tag == GPACK_TAG_PRODUCT) {
            for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) mark_read(sources[so + k], j);
            mark_write(g.expr0_dst, j);
            for (uint32_t k = 0u; k < (uint32_t)g.len1; ++k) mark_read(sources[so + (uint32_t)g.len0 + k], j);
            mark_write(g.expr1_dst, j);
            mark_write(g.gate_dst, j);
        } else {
            for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) mark_read(sources[so + k], j);
            mark_write(g.expr0_dst, j);
        }
    }

    std::vector<uint32_t> cuts;
    cuts.reserve(256u);
    cuts.push_back(0u);
    int32_t live = 0;
    for (uint32_t k = 1u; k < gates_len; ++k) {
        live += blocked[k];
        if (live == 0) {
            cuts.push_back(k);
        }
    }
    cuts.push_back(gates_len);
    const size_t num_segs = cuts.size() - 1u;
    if (num_segs < 2u) {
        return out;
    }

    // 3. Merge atomic segments into balanced subblocks (preferring 32-gate-aligned
    //    splits inside IO headers and keeping header/compute segments cleanly separated).
    uint32_t target_gates = 0u;
    uint32_t max_header_gates = 1024u;
    if (force_split_if_cuts && gates_len < 4096u) {
        target_gates = std::max<uint32_t>(16u, gates_len / 8u);
        max_header_gates = std::max<uint32_t>(32u, (gates_len / 8u) & ~31u);
    } else if (min_tiles < 2u * sms) {
        const uint32_t desired_sb = std::min<uint32_t>(
            128u, std::max<uint32_t>(8u, (2u * sms + min_tiles - 1u) / min_tiles));
        target_gates = std::max<uint32_t>(512u, gates_len / desired_sb);
        max_header_gates = std::min<uint32_t>(1024u, std::max<uint32_t>(256u, target_gates));
    } else {
        target_gates = std::max<uint32_t>(2048u, gates_len / 16u);
        max_header_gates = 2048u;
    }
    max_header_gates = std::max<uint32_t>(32u, max_header_gates & ~31u);

    auto seg_is_header = [&](uint32_t a, uint32_t b) -> bool {
        if (b - a > 1u) return false;
        const FlockPackGate& g = gates[a];
        if (g.tag == GPACK_TAG_INPUT) return true;
        if ((g.tag == GPACK_TAG_LINEAR || g.tag == GPACK_TAG_ZERO) &&
            g.expr0_dst == orig_sink && g.gate_dst == orig_sink && g.len0 <= 1u) {
            return true;
        }
        return false;
    };

    struct GateRange {
        uint32_t start;
        uint32_t end;
    };
    std::vector<GateRange> ranges;
    ranges.reserve(128u);

    uint32_t cur_s = cuts[0];
    uint32_t cur_e = cuts[1];
    bool cur_hdr = seg_is_header(cur_s, cur_e);
    for (size_t s = 1u; s < num_segs; ++s) {
        const uint32_t a = cuts[s];
        const uint32_t b = cuts[s + 1u];
        const bool hdr = seg_is_header(a, b);
        bool split_here = false;
        if (cur_hdr != hdr) {
            split_here = true;
        } else if (cur_hdr) {
            const uint32_t cur_len = cur_e - cur_s;
            if ((cur_len >= max_header_gates && ((cur_e & 31u) == 0u)) ||
                (b - cur_s) > max_header_gates + 32u) {
                split_here = true;
            }
        } else {
            const uint32_t cur_len = cur_e - cur_s;
            if (cur_len >= target_gates || (b - cur_s) > target_gates + (target_gates >> 1)) {
                split_here = true;
            }
        }
        if (split_here) {
            ranges.push_back(GateRange{cur_s, cur_e});
            cur_s = a;
            cur_e = b;
            cur_hdr = hdr;
        } else {
            cur_e = b;
        }
    }
    ranges.push_back(GateRange{cur_s, cur_e});
    if (ranges.size() < 2u) {
        return out;
    }

    // Sort ranges by descending gate count (LPT order) so heaviest subblocks launch first.
    std::sort(ranges.begin(), ranges.end(), [](const GateRange& x, const GateRange& y) {
        const uint32_t lx = x.end - x.start;
        const uint32_t ly = y.end - y.start;
        if (lx != ly) return lx > ly;
        return x.start < y.start;
    });

    // 4. Per-subblock local register compaction (frequency-sorted) and sparse input maps.
    out.packed_gates.resize(gates_len);
    for (uint32_t i = 0u; i < gates_len; ++i) {
        const FlockPackGate& g = gates[i];
        PackedGate16 pg{};
        pg.tag_lens = (uint32_t)g.tag | ((uint32_t)g.len0 << 8) | ((uint32_t)g.len1 << 16);
        pg.expr_dsts = (uint32_t)g.expr0_dst | ((uint32_t)g.expr1_dst << 16);
        pg.gate_dst = (uint32_t)g.gate_dst;
        pg.src_off = src_offs[i];
        out.packed_gates[i] = pg;
    }
    if (sources_len > 0u) {
        out.remapped_sources.assign(sources, sources + sources_len);
    }

    const uint32_t init_in = std::min<uint32_t>(input_u32s * 32u, num_regs);
    std::vector<uint32_t> mark_stamp(num_regs, 0u);
    std::vector<uint32_t> write_stamp(num_regs, 0u);
    std::vector<uint32_t> livein_stamp(num_regs, 0u);
    std::vector<uint64_t> acc_cnt(num_regs, 0ull);
    std::vector<uint16_t> g2l(num_regs, GPACK_UNUSED_IN_REG);
    std::vector<uint32_t> touched;
    touched.reserve(2048u);
    std::vector<uint16_t> in_words_tmp;
    in_words_tmp.reserve(128u);

    out.subblocks.reserve(ranges.size());
    uint32_t stamp = 0u;

    for (const GateRange& rg : ranges) {
        stamp += 1u;
        touched.clear();
        in_words_tmp.clear();

        auto touch_read = [&](uint32_t r) {
            if (r >= num_regs) return;
            if (mark_stamp[r] != stamp) {
                mark_stamp[r] = stamp;
                acc_cnt[r] = 0ull;
                touched.push_back(r);
            }
            acc_cnt[r] += 1ull;
            if (write_stamp[r] != stamp) {
                livein_stamp[r] = stamp;
            }
        };
        auto touch_write = [&](uint32_t r) {
            if (r >= orig_sink) return;
            if (mark_stamp[r] != stamp) {
                mark_stamp[r] = stamp;
                acc_cnt[r] = 0ull;
                touched.push_back(r);
            }
            acc_cnt[r] += 1ull;
            write_stamp[r] = stamp;
        };

        for (uint32_t i = rg.start; i < rg.end; ++i) {
            const FlockPackGate& g = gates[i];
            const uint32_t so = src_offs[i];
            if (g.tag == GPACK_TAG_INPUT) {
                touch_read(g.gate_dst);
            } else if (g.tag == GPACK_TAG_LINEAR) {
                for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) touch_read(sources[so + k]);
                touch_write(g.expr0_dst);
                if (g.gate_dst != g.expr0_dst) touch_write(g.gate_dst);
            } else if (g.tag == GPACK_TAG_PRODUCT) {
                for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) touch_read(sources[so + k]);
                touch_write(g.expr0_dst);
                for (uint32_t k = 0u; k < (uint32_t)g.len1; ++k) touch_read(sources[so + (uint32_t)g.len0 + k]);
                touch_write(g.expr1_dst);
                touch_write(g.gate_dst);
            } else {
                for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) touch_read(sources[so + k]);
                touch_write(g.expr0_dst);
            }
        }

        const uint32_t local_sink = (uint32_t)touched.size();
        const uint32_t local_num_regs = local_sink + 1u;
        if (local_num_regs >= (uint32_t)GPACK_UNUSED_IN_REG) {
            out = GpuPackSubblockBuild{};
            return out;
        }

        std::sort(touched.begin(), touched.end(), [&](uint32_t a, uint32_t b) {
            if (acc_cnt[a] != acc_cnt[b]) return acc_cnt[a] > acc_cnt[b];
            return a < b;
        });

        uint32_t sb_hot = 0u;
        for (uint32_t lr = 0u; lr < local_sink; ++lr) {
            const uint32_t gr = touched[lr];
            g2l[gr] = (uint16_t)lr;
            if (acc_cnt[gr] >= 2ull || write_stamp[gr] == stamp) {
                sb_hot += 1u;
            }
            if (livein_stamp[gr] == stamp && gr < init_in) {
                in_words_tmp.push_back((uint16_t)(gr >> 5));
            }
        }

        std::sort(in_words_tmp.begin(), in_words_tmp.end());
        in_words_tmp.erase(std::unique(in_words_tmp.begin(), in_words_tmp.end()), in_words_tmp.end());

        const uint32_t in_words_off = (uint32_t)out.sb_in_words.size();
        const uint32_t in_words_len = (uint32_t)in_words_tmp.size();
        const uint32_t in_map_off = (uint32_t)out.sb_in_map.size();
        out.sb_in_words.insert(out.sb_in_words.end(), in_words_tmp.begin(), in_words_tmp.end());
        out.sb_in_map.resize((size_t)in_map_off + (size_t)in_words_len * 32u, GPACK_UNUSED_IN_REG);
        for (uint32_t wi = 0u; wi < in_words_len; ++wi) {
            const uint32_t r_base = (uint32_t)in_words_tmp[wi] << 5;
            for (uint32_t bit = 0u; bit < 32u; ++bit) {
                const uint32_t gr = r_base + bit;
                if (gr < init_in && livein_stamp[gr] == stamp) {
                    out.sb_in_map[(size_t)in_map_off + (size_t)wi * 32u + bit] = g2l[gr];
                }
            }
        }

        auto map_dst = [&](uint16_t r) -> uint32_t {
            if (r >= orig_sink) return local_sink;
            return (mark_stamp[r] == stamp) ? (uint32_t)g2l[r] : local_sink;
        };
        auto map_src = [&](uint16_t r) -> uint16_t {
            if (r < num_regs && mark_stamp[r] == stamp) return g2l[r];
            return (uint16_t)local_sink;
        };

        for (uint32_t i = rg.start; i < rg.end; ++i) {
            const FlockPackGate& g = gates[i];
            const uint32_t so = src_offs[i];
            if (g.tag == GPACK_TAG_INPUT) {
                out.packed_gates[i].expr_dsts = local_sink | (local_sink << 16);
                out.packed_gates[i].gate_dst = (uint32_t)map_src(g.gate_dst);
            } else if (g.tag == GPACK_TAG_LINEAR) {
                for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) {
                    out.remapped_sources[so + k] = map_src(sources[so + k]);
                }
                const uint32_t e0 = map_dst(g.expr0_dst);
                const uint32_t gd = map_dst(g.gate_dst);
                out.packed_gates[i].expr_dsts = e0 | (local_sink << 16);
                out.packed_gates[i].gate_dst = gd;
            } else if (g.tag == GPACK_TAG_PRODUCT) {
                const uint32_t tot = (uint32_t)g.len0 + (uint32_t)g.len1;
                for (uint32_t k = 0u; k < tot; ++k) {
                    out.remapped_sources[so + k] = map_src(sources[so + k]);
                }
                const uint32_t e0 = map_dst(g.expr0_dst);
                const uint32_t e1 = map_dst(g.expr1_dst);
                const uint32_t gd = map_dst(g.gate_dst);
                out.packed_gates[i].expr_dsts = e0 | (e1 << 16);
                out.packed_gates[i].gate_dst = gd;
            } else {
                for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) {
                    out.remapped_sources[so + k] = map_src(sources[so + k]);
                }
                const uint32_t e0 = map_dst(g.expr0_dst);
                out.packed_gates[i].expr_dsts = e0 | (local_sink << 16);
                out.packed_gates[i].gate_dst = local_sink;
            }
        }

        GpuPackSubblockDesc desc{};
        desc.gate_start = rg.start;
        desc.gate_end = rg.end;
        desc.local_num_regs = local_num_regs;
        desc.in_words_off = in_words_off;
        desc.in_words_len = in_words_len;
        desc.in_map_off = in_map_off;
        out.subblocks.push_back(desc);

        if (local_num_regs > out.max_sb_regs) out.max_sb_regs = local_num_regs;
        if (sb_hot > out.max_sb_hot_regs) out.max_sb_hot_regs = sb_hot;
        if (rg.end - rg.start > out.max_sb_gates) out.max_sb_gates = rg.end - rg.start;

        // Collect partial boundary quarters shared with adjacent subblocks.
        if ((rg.start & 31u) != 0u) {
            out.zero_quarters.push_back(rg.start >> 5);
        }
        if ((rg.end & 31u) != 0u && rg.end < gates_len) {
            out.zero_quarters.push_back((rg.end - 1u) >> 5);
        }
    }

    // Also pre-zero trailing padding quarters strictly past `gates_len`.
    const uint32_t total_quarters = real_used_words * 4u;
    const uint32_t first_pad_q = (gates_len + 31u) >> 5;
    for (uint32_t gq = first_pad_q; gq < total_quarters; ++gq) {
        out.zero_quarters.push_back(gq);
    }
    std::sort(out.zero_quarters.begin(), out.zero_quarters.end());
    out.zero_quarters.erase(
        std::unique(out.zero_quarters.begin(), out.zero_quarters.end()),
        out.zero_quarters.end());

    out.use_subblocks = true;
    return out;
}

template <typename PlaneT>
inline GpackLaunchPlan build_hybrid_gpack_plan(
    GpackMode mode,
    uint32_t n_t,
    uint32_t num_regs,
    size_t usable_smem,
    size_t ab_mult,
    uint32_t sms,
    uint32_t blocks_per_sm,
    uint64_t max_bytes,
    uint32_t num_subblocks = 0u)
{
    using Traits = GpackPlaneTraits<PlaneT>;
    const size_t base = ab_mult * (size_t)Traits::PLANE_BYTES + (size_t)GPACK_QSRC_BYTES;
    const uint32_t row_tiles = (n_t + Traits::ROWS_PER_TILE - 1u) >> Traits::SHIFT_TILE;
    const uint32_t sb_mult = (num_subblocks > 0u) ? num_subblocks : 1u;
    const uint32_t total_items = row_tiles * sb_mult;
    const size_t smem_budget = (blocks_per_sm > 1u)
        ? ((usable_smem / (size_t)blocks_per_sm) & ~255ull)
        : usable_smem;

    uint32_t smem_regs = 0u;
    if (smem_budget > base) {
        smem_regs = (uint32_t)((smem_budget - base) / (32ull * sizeof(PlaneT)));
    }
    if (smem_regs >= num_regs) {
        smem_regs = num_regs - 1u;
    }
    const uint32_t cold_regs = num_regs - smem_regs;
    const uint64_t bytes_per_warp = (uint64_t)cold_regs * 32ull * sizeof(PlaneT);
    const uint64_t u32s_per_warp = bytes_per_warp / sizeof(uint32_t); // exact for u32/u16/u8

    const uint32_t by_mem = (bytes_per_warp > 0)
        ? (uint32_t)std::max<uint64_t>(1ull, max_bytes / bytes_per_warp)
        : total_items;
    const uint32_t target_warps = sms * blocks_per_sm;
    const uint32_t grid = std::max<uint32_t>(
        1u, std::min<uint32_t>(total_items, std::min<uint32_t>(by_mem, target_warps)));

    GpackLaunchPlan plan{};
    plan.mode = mode;
    plan.total_tiles = total_items;
    plan.grid = grid;
    plan.smem_regs = smem_regs;
    plan.cold_regs = cold_regs;
    plan.rows_per_tile = Traits::ROWS_PER_TILE;
    plan.coop_k = 1u;
    plan.target_bps = blocks_per_sm;
    plan.num_subblocks = num_subblocks;
    plan.smem_bytes = base + (size_t)smem_regs * 32ull * sizeof(PlaneT);
    plan.scratch_u32s_per_warp = u32s_per_warp;
    plan.total_scratch_u32s = (uint64_t)grid * u32s_per_warp;
    return plan;
}

template <uint32_t G>
inline bool build_coop_smem_plan(
    GpackMode mode,
    uint32_t n_t,
    uint32_t num_regs,
    size_t usable_smem,
    size_t ab_mult,
    GpackLaunchPlan& out,
    uint32_t num_subblocks = 0u)
{
    using Traits = GpackCoopTraits<G>;
    const size_t base = ab_mult * (size_t)Traits::PLANE_BYTES + (size_t)GPACK_QSRC_BYTES;
    const size_t need = base + (size_t)num_regs * (size_t)Traits::REG_BYTES;
    if (need > usable_smem) return false;
    const size_t aligned_need = (need + 255ull) & ~255ull;
    const uint32_t bps = std::max<uint32_t>(
        1u, std::min<uint32_t>(8u, (uint32_t)(usable_smem / std::max<size_t>(256ull, aligned_need))));
    const uint32_t row_tiles = (n_t + Traits::ROWS_PER_TILE - 1u) >> Traits::SHIFT_TILE;
    const uint32_t total_items = row_tiles * ((num_subblocks > 0u) ? num_subblocks : 1u);
    out = GpackLaunchPlan{};
    out.mode = mode;
    out.total_tiles = total_items;
    out.grid = total_items;
    out.smem_regs = num_regs;
    out.cold_regs = 0u;
    out.rows_per_tile = Traits::ROWS_PER_TILE;
    out.coop_k = Traits::COOP_LANES;
    out.target_bps = bps;
    out.num_subblocks = num_subblocks;
    out.smem_bytes = need;
    return true;
}

template <uint32_t G>
inline GpackLaunchPlan build_coop_hybrid_plan(
    GpackMode mode,
    uint32_t n_t,
    uint32_t num_regs,
    size_t usable_smem,
    size_t ab_mult,
    uint32_t sms,
    uint32_t blocks_per_sm,
    uint64_t max_bytes,
    uint32_t num_subblocks = 0u)
{
    using Traits = GpackCoopTraits<G>;
    const size_t base = ab_mult * (size_t)Traits::PLANE_BYTES + (size_t)GPACK_QSRC_BYTES;
    const uint32_t row_tiles = (n_t + Traits::ROWS_PER_TILE - 1u) >> Traits::SHIFT_TILE;
    const uint32_t total_items = row_tiles * ((num_subblocks > 0u) ? num_subblocks : 1u);
    const size_t smem_budget = (blocks_per_sm > 1u)
        ? ((usable_smem / (size_t)blocks_per_sm) & ~255ull)
        : usable_smem;

    uint32_t smem_regs = 0u;
    if (smem_budget > base) {
        smem_regs = (uint32_t)((smem_budget - base) / (size_t)Traits::REG_BYTES);
    }
    if (smem_regs >= num_regs) {
        smem_regs = num_regs - 1u;
    }
    const uint32_t cold_regs = num_regs - smem_regs;
    const uint64_t u32s_per_warp = (uint64_t)cold_regs * (uint64_t)Traits::GROUPS;
    const uint64_t bytes_per_warp = u32s_per_warp * sizeof(uint32_t);

    const uint32_t by_mem = (bytes_per_warp > 0)
        ? (uint32_t)std::max<uint64_t>(1ull, max_bytes / bytes_per_warp)
        : total_items;
    const uint32_t target_warps = sms * blocks_per_sm;
    const uint32_t grid = std::max<uint32_t>(
        1u, std::min<uint32_t>(total_items, std::min<uint32_t>(by_mem, target_warps)));

    GpackLaunchPlan plan{};
    plan.mode = mode;
    plan.total_tiles = total_items;
    plan.grid = grid;
    plan.smem_regs = smem_regs;
    plan.cold_regs = cold_regs;
    plan.rows_per_tile = Traits::ROWS_PER_TILE;
    plan.coop_k = Traits::COOP_LANES;
    plan.target_bps = blocks_per_sm;
    plan.num_subblocks = num_subblocks;
    plan.smem_bytes = base + (size_t)smem_regs * (size_t)Traits::REG_BYTES;
    plan.scratch_u32s_per_warp = u32s_per_warp;
    plan.total_scratch_u32s = (uint64_t)grid * u32s_per_warp;
    return plan;
}

inline GpackLaunchPlan choose_gpu_pack_plan(
    uint32_t n_t,
    uint32_t num_regs,
    int max_smem_optin,
    int sm_count,
    int l2_bytes,
    bool write_ab,
    uint64_t max_bytes,
    uint32_t num_subblocks = 0u,
    uint32_t hot_regs = 0u)
{
    (void)l2_bytes;
    GpackLaunchPlan plan{};
    if (n_t == 0u || num_regs == 0u) return plan;

    const size_t raw_smem = (max_smem_optin > 49152) ? (size_t)max_smem_optin : 49152ull;
    const size_t usable_smem = (raw_smem > 1024ull) ? (raw_smem - 1024ull) : raw_smem;
    const size_t ab_mult = write_ab ? 3ull : 1ull;
    const uint32_t sms = (uint32_t)std::max(sm_count, 32);
    const uint32_t sb_mult = (num_subblocks > 0u) ? num_subblocks : 1u;

    // 1. Try 100%-SMEM uint32_t (1,024 rows/warp, K=1 zero shuffles) for compact low-register
    //    programs/subblocks, provided either `num_subblocks == 0` or `items >= sms` with `n_t >= 512`.
    {
        const size_t base = ab_mult * (size_t)GpackPlaneTraits<uint32_t>::PLANE_BYTES + (size_t)GPACK_QSRC_BYTES;
        const size_t need = base + (size_t)num_regs * 32ull * sizeof(uint32_t);
        const uint32_t row_tiles = (n_t + 1023u) >> 10;
        const uint32_t items = row_tiles * sb_mult;
        const bool ok_spread = (num_subblocks == 0u) || (n_t >= 512u && items >= sms);
        if (need <= usable_smem && ok_spread) {
            const size_t aligned_need = (need + 255ull) & ~255ull;
            plan.mode = GpackMode::U32Smem;
            plan.total_tiles = items;
            plan.grid = items;
            plan.smem_regs = num_regs;
            plan.cold_regs = 0u;
            plan.rows_per_tile = 1024u;
            plan.coop_k = 1u;
            plan.target_bps = std::max<uint32_t>(
                1u, std::min<uint32_t>(8u, (uint32_t)(usable_smem / std::max<size_t>(256ull, aligned_need))));
            plan.num_subblocks = num_subblocks;
            plan.smem_bytes = need;
            return plan;
        }
    }

    // 1b. Try 100%-SMEM uint16_t (512 rows/warp, K=1) when it saturates all SMs.
    if (num_regs > 1100u || (num_subblocks > 0u && n_t >= 256u)) {
        const size_t base = ab_mult * (size_t)GpackPlaneTraits<uint16_t>::PLANE_BYTES + (size_t)GPACK_QSRC_BYTES;
        const size_t need = base + (size_t)num_regs * 32ull * sizeof(uint16_t);
        const uint32_t row_tiles = (n_t + 511u) >> 9;
        const uint32_t items = row_tiles * sb_mult;
        if (need <= usable_smem && items >= sms && (num_subblocks == 0u || n_t >= 256u)) {
            const size_t aligned_need = (need + 255ull) & ~255ull;
            plan.mode = GpackMode::U16Smem;
            plan.total_tiles = items;
            plan.grid = items;
            plan.smem_regs = num_regs;
            plan.cold_regs = 0u;
            plan.rows_per_tile = 512u;
            plan.coop_k = 1u;
            plan.target_bps = std::max<uint32_t>(
                1u, std::min<uint32_t>(8u, (uint32_t)(usable_smem / std::max<size_t>(256ull, aligned_need))));
            plan.num_subblocks = num_subblocks;
            plan.smem_bytes = need;
            return plan;
        }
    }

    // 1c. Try 100%-SMEM uint8_t (256 rows/warp, K=1) for subblocked medium-reg tables with large n_t.
    if (num_subblocks > 0u && n_t >= 128u) {
        const size_t base = ab_mult * (size_t)GpackPlaneTraits<uint8_t>::PLANE_BYTES + (size_t)GPACK_QSRC_BYTES;
        const size_t need = base + (size_t)num_regs * 32ull * sizeof(uint8_t);
        const uint32_t row_tiles = (n_t + 255u) >> 8;
        const uint32_t items = row_tiles * sb_mult;
        if (need <= usable_smem && items >= sms) {
            const size_t aligned_need = (need + 255ull) & ~255ull;
            plan.mode = GpackMode::U8Smem;
            plan.total_tiles = items;
            plan.grid = items;
            plan.smem_regs = num_regs;
            plan.cold_regs = 0u;
            plan.rows_per_tile = 256u;
            plan.coop_k = 1u;
            plan.target_bps = std::max<uint32_t>(
                1u, std::min<uint32_t>(8u, (uint32_t)(usable_smem / std::max<size_t>(256ull, aligned_need))));
            plan.num_subblocks = num_subblocks;
            plan.smem_bytes = need;
            return plan;
        }
    }

    // 1d. For large row-count tables (`items_u8 >= sms / 2`) with many read-once cold regs
    //     (e.g. FastBoolTernary64), pick U8Hybrid (K=1, 256 rows/warp, zero shuffle overhead)
    //     with the highest multi-warp occupancy `bps in {4, 3, 2, 1}` whose SMEM budget still
    //     keeps all hot registers (`hot_regs`) resident in 0-latency SMEM.
    {
        const uint32_t row_tiles_u8 = (n_t + 255u) >> 8;
        const uint32_t items_u8 = row_tiles_u8 * sb_mult;
        if (num_regs > 3072u && items_u8 >= (sms >> 1)) {
            const uint32_t min_hot = (hot_regs > 0u)
                ? std::min<uint32_t>(num_regs - 1u, std::max<uint32_t>(512u, hot_regs + 64u))
                : 2048u;
            for (uint32_t bps = 4u; bps >= 1u; --bps) {
                if (bps > 1u && items_u8 < sms * bps) continue;
                GpackLaunchPlan pu8 = build_hybrid_gpack_plan<uint8_t>(
                    GpackMode::U8Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, bps, max_bytes, num_subblocks);
                if (pu8.grid >= std::min<uint32_t>(items_u8, sms) && pu8.smem_regs >= min_hot) {
                    return pu8;
                }
            }
            GpackLaunchPlan pu8 = build_hybrid_gpack_plan<uint8_t>(
                GpackMode::U8Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes, num_subblocks);
            if (pu8.grid >= std::min<uint32_t>(items_u8, sms) && pu8.smem_regs >= 1024u) {
                return pu8;
            }
        }
    }

    // 2. Try 100%-SMEM Cooperative Warp modes (`C4Smem`/`C8Smem`/`C16Smem`/`C32Smem`,
    //    ZERO global spill). Pick the largest G that fits, stepping down `G -> G/2`
    //    while SMs are underfilled (`total_tiles < sms`) or occupancy/waves strictly improves.
    {
        GpackLaunchPlan cands[4];
        bool ok[4] = {
            build_coop_smem_plan<8u>(GpackMode::C4Smem,  n_t, num_regs, usable_smem, ab_mult, cands[0], num_subblocks),
            build_coop_smem_plan<4u>(GpackMode::C8Smem,  n_t, num_regs, usable_smem, ab_mult, cands[1], num_subblocks),
            build_coop_smem_plan<2u>(GpackMode::C16Smem, n_t, num_regs, usable_smem, ab_mult, cands[2], num_subblocks),
            build_coop_smem_plan<1u>(GpackMode::C32Smem, n_t, num_regs, usable_smem, ab_mult, cands[3], num_subblocks),
        };
        int best_idx = -1;
        for (int i = 0; i < 4; ++i) {
            if (!ok[i]) continue;
            if (best_idx < 0) {
                best_idx = i;
                continue;
            }
            const auto& cur = cands[best_idx];
            const auto& nxt = cands[i];
            const uint32_t cur_ebps = std::min<uint32_t>(4u, cur.target_bps);
            const uint32_t nxt_ebps = std::min<uint32_t>(4u, nxt.target_bps);
            const uint32_t cur_cap  = sms * cur_ebps;
            const uint32_t nxt_cap  = sms * nxt_ebps;
            const uint32_t cur_waves = (cur.total_tiles + cur_cap - 1u) / cur_cap;
            const uint32_t nxt_waves = (nxt.total_tiles + nxt_cap - 1u) / nxt_cap;
            if (cur.total_tiles < sms ||
                (cur_ebps == 1u && nxt_ebps > 1u && nxt_waves <= cur_waves) ||
                (nxt_ebps > cur_ebps && nxt_waves < cur_waves)) {
                best_idx = i;
            } else {
                break;
            }
        }
        if (best_idx >= 0) {
            return cands[best_idx];
        }
    }

    // 3. Hybrid SMEM+Global fallback (`num_regs > max C32Smem`).
    const uint32_t items_g1 = ((n_t + 31u) >> 5) * sb_mult;
    const uint32_t items_u8 = ((n_t + 255u) >> 8) * sb_mult;
    if (items_g1 <= sms) {
        return build_coop_hybrid_plan<1u>(
            GpackMode::C32Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes, num_subblocks);
    }
    {
        GpackLaunchPlan pu8 = build_hybrid_gpack_plan<uint8_t>(
            GpackMode::U8Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes, num_subblocks);
        if (items_u8 >= (sms >> 1) && pu8.grid >= std::min<uint32_t>(items_u8, sms >> 1)) {
            return pu8;
        }
    }
    return build_coop_hybrid_plan<2u>(
        GpackMode::C16Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 2u, max_bytes, num_subblocks);
}

inline GpackLaunchPlan choose_gpu_pack_plan_for_prog(
    const GpuPackProgramDev& prog,
    int max_smem_optin,
    int sm_count,
    int l2_bytes,
    bool write_ab,
    uint64_t max_bytes)
{
    if (prog.num_subblocks > 0u) {
        return choose_gpu_pack_plan(
            prog.n_t, prog.max_sb_regs, max_smem_optin, sm_count, l2_bytes, write_ab, max_bytes,
            prog.num_subblocks, prog.max_sb_hot_regs);
    }
    return choose_gpu_pack_plan(
        prog.n_t, prog.num_regs, max_smem_optin, sm_count, l2_bytes, write_ab, max_bytes,
        0u, prog.hot_regs);
}

inline uint64_t compute_gpu_pack_scratch_u32s(
    uint32_t n_t,
    uint32_t num_regs,
    int max_smem_optin,
    int sm_count,
    int l2_bytes,
    bool write_ab = false,
    uint64_t max_bytes = (512ull << 20),
    uint32_t num_subblocks = 0u,
    uint32_t hot_regs = 0u)
{
    const GpackLaunchPlan plan = choose_gpu_pack_plan(
        n_t, num_regs, max_smem_optin, sm_count, l2_bytes, write_ab, max_bytes,
        num_subblocks, hot_regs);
    return plan.total_scratch_u32s;
}

#ifdef __CUDACC__

// Pre-zero only partial boundary quarters (shared by adjacent subblocks via `atomicOr`)
// and trailing padding quarters beyond `gates_len`.
template <bool WRITE_AB>
__global__ void gpu_pack_zero_quarters_kernel(
    const uint32_t* __restrict__ d_zero_quarters,
    uint32_t num_zero_quarters,
    F128* __restrict__ d_q_slot,
    F128* __restrict__ d_a_slot,
    F128* __restrict__ d_b_slot,
    uint32_t n_t)
{
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t zi = blockIdx.y;
    if (row >= n_t || zi >= num_zero_quarters) return;
    const uint32_t gq = __ldg(d_zero_quarters + zi);
    const uint32_t word = gq >> 2;
    const uint32_t q = gq & 3u;
    const uint64_t idx = (((uint64_t)word * (uint64_t)n_t + (uint64_t)row) << 2) | (uint64_t)q;
    reinterpret_cast<uint32_t*>(d_q_slot)[idx] = 0u;
    if constexpr (WRITE_AB) {
        reinterpret_cast<uint32_t*>(d_a_slot)[idx] = 0u;
        reinterpret_cast<uint32_t*>(d_b_slot)[idx] = 0u;
    }
}

// Multi-width (`uint32_t` / `uint16_t` / `uint8_t`) bit-sliced warp GateProgram packer.
// Supports whole-program (`SUBBLOCK == false`) and static-liveness subblock (`SUBBLOCK == true`)
// execution with coalesced 32-gate `g_lane` + `s_src[256]` quarter prefetching.
template <typename PlaneT, bool HYBRID_REGS, bool WRITE_AB, bool SUBBLOCK = false>
__global__ void __launch_bounds__(32, 8) gpu_pack_bitslice_warp_kernel(
    const PackedGate16* __restrict__ d_gates,
    const uint16_t* __restrict__ d_sources,
    const uint16_t* __restrict__ d_in_to_reg,
    const uint32_t* __restrict__ d_inputs,
    uint32_t* __restrict__ d_reg_scratch,
    F128* __restrict__ d_q_slot,
    F128* __restrict__ d_a_slot,
    F128* __restrict__ d_b_slot,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t gates_len,
    uint32_t num_regs,
    uint32_t smem_regs,
    uint32_t input_u32s,
    const GpuPackSubblockDesc* __restrict__ d_subblocks = nullptr,
    const uint16_t* __restrict__ d_sb_in_words = nullptr,
    const uint16_t* __restrict__ d_sb_in_map = nullptr,
    uint32_t num_subblocks = 0u)
{
    using Traits = GpackPlaneTraits<PlaneT>;
    constexpr uint32_t BITS_PER_LANE   = Traits::BITS_PER_LANE;
    constexpr uint32_t SHIFT_LANE      = Traits::SHIFT_LANE;
    constexpr uint32_t ROWS_PER_TILE   = Traits::ROWS_PER_TILE;
    constexpr uint32_t SHIFT_TILE      = Traits::SHIFT_TILE;
    constexpr uint32_t LANES_PER_CHUNK = Traits::LANES_PER_CHUNK;
    constexpr uint32_t PLANE_STRIDE    = Traits::PLANE_STRIDE;
    constexpr uint32_t PLANE_BYTES     = Traits::PLANE_BYTES;

    extern __shared__ uint8_t smem_raw[];
    PlaneT (*s_planes_z)[PLANE_STRIDE] = reinterpret_cast<PlaneT (*)[PLANE_STRIDE]>(smem_raw);
    PlaneT (*s_planes_a)[PLANE_STRIDE] = nullptr;
    PlaneT (*s_planes_b)[PLANE_STRIDE] = nullptr;
    if constexpr (WRITE_AB) {
        s_planes_a = reinterpret_cast<PlaneT (*)[PLANE_STRIDE]>(smem_raw + PLANE_BYTES);
        s_planes_b = reinterpret_cast<PlaneT (*)[PLANE_STRIDE]>(smem_raw + 2u * PLANE_BYTES);
    }

    const size_t qsrc_off = WRITE_AB ? (3u * PLANE_BYTES) : PLANE_BYTES;
    uint16_t* __restrict__ s_src = reinterpret_cast<uint16_t*>(smem_raw + qsrc_off);
    PlaneT* __restrict__ s_regs = reinterpret_cast<PlaneT*>(smem_raw + qsrc_off + GPACK_QSRC_BYTES);

    const uint32_t cold_regs_stride = (num_regs > smem_regs) ? (num_regs - smem_regs) : 0u;
    PlaneT* __restrict__ g_regs = HYBRID_REGS
        ? (reinterpret_cast<PlaneT*>(d_reg_scratch) + (uint64_t)blockIdx.x * (uint64_t)cold_regs_stride * 32ull)
        : nullptr;

    const uint32_t lane = threadIdx.x; // 0..31
    const uint32_t row_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
    const uint32_t total_items = SUBBLOCK ? (row_tiles * num_subblocks) : row_tiles;
    const uint32_t num_input_regs = input_u32s * 32u;
    const uint32_t init_input_regs = (num_input_regs < num_regs) ? num_input_regs : num_regs;

    auto load_reg = [&](uint32_t r) __attribute__((always_inline)) -> PlaneT {
        if constexpr (!HYBRID_REGS) {
            return s_regs[(r << 5) | lane];
        } else {
            return (r < smem_regs)
                ? s_regs[(r << 5) | lane]
                : g_regs[((r - smem_regs) << 5) | lane];
        }
    };

    auto store_reg = [&](uint32_t r, PlaneT v) __attribute__((always_inline)) {
        if constexpr (!HYBRID_REGS) {
            s_regs[(r << 5) | lane] = v;
        } else {
            if (r < smem_regs) {
                s_regs[(r << 5) | lane] = v;
            } else {
                g_regs[((r - smem_regs) << 5) | lane] = v;
            }
        }
    };

    auto eval_xor = [&](uint32_t src_off, uint32_t len, uint32_t q_src_base, uint32_t q_src_cached)
        __attribute__((always_inline)) -> PlaneT
    {
        if (len == 0u) return static_cast<PlaneT>(0);
        uint32_t x = 0u;
        uint32_t k = 0u;
        const uint32_t rel = src_off - q_src_base;
        if (rel + len <= q_src_cached) {
            // Fast 0-latency SMEM source path (paired 32-bit LDS when aligned).
            if ((rel & 1u) != 0u) {
                x ^= (uint32_t)load_reg((uint32_t)s_src[rel]);
                k = 1u;
            }
            for (; k + 4u <= len; k += 4u) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(s_src + rel + k);
                const uint32_t p01 = p[0];
                const uint32_t p23 = p[1];
                const uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu);
                const uint32_t v1 = (uint32_t)load_reg(p01 >> 16);
                const uint32_t v2 = (uint32_t)load_reg(p23 & 0xFFFFu);
                const uint32_t v3 = (uint32_t)load_reg(p23 >> 16);
                x ^= (v0 ^ v1) ^ (v2 ^ v3);
            }
            for (; k + 2u <= len; k += 2u) {
                const uint32_t p01 = *reinterpret_cast<const uint32_t*>(s_src + rel + k);
                const uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu);
                const uint32_t v1 = (uint32_t)load_reg(p01 >> 16);
                x ^= v0 ^ v1;
            }
            if (k < len) {
                x ^= (uint32_t)load_reg((uint32_t)s_src[rel + k]);
            }
            return static_cast<PlaneT>(x);
        }
        // Fallback when a single 32-gate quarter exceeds GPACK_QSRC_CAP sources.
        if ((src_off & 1u) != 0u) {
            x ^= (uint32_t)load_reg((uint32_t)__ldg(d_sources + src_off));
            k = 1u;
        }
        for (; k + 8u <= len; k += 8u) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(d_sources + src_off + k);
            const uint32_t p01 = __ldg(p);
            const uint32_t p23 = __ldg(p + 1u);
            const uint32_t p45 = __ldg(p + 2u);
            const uint32_t p67 = __ldg(p + 3u);
            x ^= ((uint32_t)load_reg(p01 & 0xFFFFu) ^ (uint32_t)load_reg(p01 >> 16)) ^
                 ((uint32_t)load_reg(p23 & 0xFFFFu) ^ (uint32_t)load_reg(p23 >> 16)) ^
                 ((uint32_t)load_reg(p45 & 0xFFFFu) ^ (uint32_t)load_reg(p45 >> 16)) ^
                 ((uint32_t)load_reg(p67 & 0xFFFFu) ^ (uint32_t)load_reg(p67 >> 16));
        }
        for (; k + 4u <= len; k += 4u) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(d_sources + src_off + k);
            const uint32_t p01 = __ldg(p);
            const uint32_t p23 = __ldg(p + 1u);
            x ^= ((uint32_t)load_reg(p01 & 0xFFFFu) ^ (uint32_t)load_reg(p01 >> 16)) ^
                 ((uint32_t)load_reg(p23 & 0xFFFFu) ^ (uint32_t)load_reg(p23 >> 16));
        }
        for (; k + 2u <= len; k += 2u) {
            const uint32_t p01 = __ldg(reinterpret_cast<const uint32_t*>(d_sources + src_off + k));
            x ^= (uint32_t)load_reg(p01 & 0xFFFFu) ^ (uint32_t)load_reg(p01 >> 16);
        }
        if (k < len) {
            x ^= (uint32_t)load_reg((uint32_t)__ldg(d_sources + src_off + k));
        }
        return static_cast<PlaneT>(x);
    };

    auto transpose_plane32 = [&](uint32_t v) __attribute__((always_inline)) -> uint32_t {
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            constexpr uint32_t MASKS[5] = {
                0x0000FFFFu, 0x00FF00FFu, 0x0F0F0F0Fu, 0x33333333u, 0x55555555u
            };
            const uint32_t s = 16u >> stage;
            const uint32_t m = MASKS[stage];
            const uint32_t p = __shfl_xor_sync(0xFFFFFFFFu, v, (int)s);
            v = ((lane & s) != 0u)
                ? (((p >> s) & m) | (v & ~m))
                : ((v & m) | ((p & m) << s));
        }
        return v;
    };

    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t tile = SUBBLOCK ? (item % row_tiles) : item;
        const uint32_t sb = SUBBLOCK ? (item / row_tiles) : 0u;

        uint32_t sb_start = 0u;
        uint32_t sb_end = gates_len;
        uint32_t sb_num_regs = num_regs;
        uint32_t sb_in_words_off = 0u;
        uint32_t sb_in_words_len = 0u;
        uint32_t sb_in_map_off = 0u;
        if constexpr (SUBBLOCK) {
            const GpuPackSubblockDesc desc = d_subblocks[sb];
            sb_start = desc.gate_start;
            sb_end = desc.gate_end;
            sb_num_regs = desc.local_num_regs;
            sb_in_words_off = desc.in_words_off;
            sb_in_words_len = desc.in_words_len;
            sb_in_map_off = desc.in_map_off;
        }
        const uint32_t sink_reg = sb_num_regs - 1u;

        const uint32_t tile_row_base = tile << SHIFT_TILE;
        const uint32_t rows_rem = n_t - tile_row_base;
        const uint32_t active_chunks = (rows_rem >= ROWS_PER_TILE)
            ? BITS_PER_LANE
            : ((rows_rem + 31u) >> 5);
        const uint32_t active_lanes = (rows_rem >= ROWS_PER_TILE)
            ? 32u
            : ((rows_rem + BITS_PER_LANE - 1u) >> SHIFT_LANE);
        const uint32_t lane_row_base = tile_row_base + (lane << SHIFT_LANE);
        const uint32_t lane_rows_rem = (lane_row_base < n_t) ? (n_t - lane_row_base) : 0u;
        const uint32_t one_u32 = (lane_rows_rem >= BITS_PER_LANE)
            ? ((BITS_PER_LANE == 32u) ? 0xFFFFFFFFu : ((1u << BITS_PER_LANE) - 1u))
            : ((1u << lane_rows_rem) - 1u);
        const PlaneT one_plane = static_cast<PlaneT>(one_u32);

        // 1. Initialize registers & transpose live-in input words.
        if constexpr (SUBBLOCK) {
            const uint32_t s_clear = (sb_num_regs < smem_regs) ? sb_num_regs : smem_regs;
            for (uint32_t r = 0u; r < s_clear; ++r) {
                s_regs[(r << 5) | lane] = static_cast<PlaneT>(0);
            }
            if constexpr (HYBRID_REGS) {
                const uint32_t g_clear = (sb_num_regs > smem_regs) ? (sb_num_regs - smem_regs) : 0u;
                for (uint32_t r = 0u; r < g_clear; ++r) {
                    g_regs[((uint64_t)r << 5) | lane] = static_cast<PlaneT>(0);
                }
            }
            for (uint32_t wi = 0u; wi < sb_in_words_len; ++wi) {
                const uint32_t orig_w = (uint32_t)__ldg(d_sb_in_words + sb_in_words_off + wi);
                for (uint32_t c = 0u; c < active_chunks; ++c) {
                    const uint32_t row = tile_row_base + (c << 5) + lane;
                    const uint32_t in_word = (row < n_t)
                        ? __ldg(d_inputs + (uint64_t)row * (uint64_t)input_u32s + orig_w)
                        : 0u;
                    const uint32_t tr = transpose_plane32(in_word);
                    *reinterpret_cast<uint32_t*>(&s_planes_z[lane][c * LANES_PER_CHUNK]) = tr;
                }
                __syncwarp();
                const uint32_t map_base = sb_in_map_off + (wi << 5);
                for (uint32_t b = 0u; b < 32u; ++b) {
                    const uint32_t dst_r = (uint32_t)__ldg(d_sb_in_map + map_base + b);
                    if (dst_r != (uint32_t)GPACK_UNUSED_IN_REG) {
                        const PlaneT val = (lane < active_lanes)
                            ? s_planes_z[b][lane]
                            : static_cast<PlaneT>(0);
                        store_reg(dst_r, val);
                    }
                }
                __syncwarp();
            }
        } else {
            if (d_in_to_reg != nullptr) {
                for (uint32_t r = 0u; r < smem_regs; ++r) {
                    s_regs[(r << 5) | lane] = static_cast<PlaneT>(0);
                }
                if constexpr (HYBRID_REGS) {
                    for (uint32_t r = 0u; r < cold_regs_stride; ++r) {
                        g_regs[((uint64_t)r << 5) | lane] = static_cast<PlaneT>(0);
                    }
                }
            }
            for (uint32_t w = 0u; w < input_u32s; ++w) {
                const uint32_t r_base = w << 5;
                if (r_base >= init_input_regs) break;
                const uint32_t r_cnt = (r_base + 32u <= init_input_regs) ? 32u : (init_input_regs - r_base);
                for (uint32_t c = 0u; c < active_chunks; ++c) {
                    const uint32_t row = tile_row_base + (c << 5) + lane;
                    const uint32_t in_word = (row < n_t)
                        ? __ldg(d_inputs + (uint64_t)row * (uint64_t)input_u32s + w)
                        : 0u;
                    const uint32_t tr = transpose_plane32(in_word);
                    *reinterpret_cast<uint32_t*>(&s_planes_z[lane][c * LANES_PER_CHUNK]) = tr;
                }
                __syncwarp();
                for (uint32_t b = 0u; b < r_cnt; ++b) {
                    const PlaneT val = (lane < active_lanes)
                        ? s_planes_z[b][lane]
                        : static_cast<PlaneT>(0);
                    const uint32_t dst_r = (d_in_to_reg != nullptr)
                        ? (uint32_t)__ldg(d_in_to_reg + r_base + b)
                        : (r_base + b);
                    store_reg(dst_r, val);
                }
                __syncwarp();
            }
            if (d_in_to_reg == nullptr) {
                for (uint32_t r = init_input_regs; r < num_regs; ++r) {
                    store_reg(r, static_cast<PlaneT>(0));
                }
            }
        }

        // 2. Evaluate gates quarter-by-quarter (32 gates = 1 u32 lane of an F128 word).
        const uint32_t q_first = SUBBLOCK ? (sb_start >> 5) : 0u;
        const uint32_t q_last  = SUBBLOCK ? ((sb_end - 1u) >> 5) : ((real_used_words << 2) - 1u);

        for (uint32_t gq = q_first; gq <= q_last; ++gq) {
            const uint32_t word = gq >> 2;
            const uint32_t q = gq & 3u;
            const uint32_t q_gate_base = gq << 5;
            const uint64_t word_off = (uint64_t)word * (uint64_t)n_t + tile_row_base;
            uint32_t* __restrict__ word_dst_q = reinterpret_cast<uint32_t*>(d_q_slot + word_off);
            uint32_t* __restrict__ word_dst_a = WRITE_AB ? reinterpret_cast<uint32_t*>(d_a_slot + word_off) : nullptr;
            uint32_t* __restrict__ word_dst_b = WRITE_AB ? reinterpret_cast<uint32_t*>(d_b_slot + word_off) : nullptr;

            if constexpr (!SUBBLOCK) {
                if (q_gate_base >= sb_end) {
                    for (uint32_t c = 0u; c < active_chunks; ++c) {
                        const uint32_t local_row = (c << 5) + lane;
                        if (tile_row_base + local_row < n_t) {
                            const uint32_t dst_idx = (local_row << 2) | q;
                            word_dst_q[dst_idx] = 0u;
                            if constexpr (WRITE_AB) {
                                word_dst_a[dst_idx] = 0u;
                                word_dst_b[dst_idx] = 0u;
                            }
                        }
                    }
                    continue;
                }
            }

            const uint32_t j_first = (q_gate_base < sb_start) ? (sb_start - q_gate_base) : 0u;
            const uint32_t j_end   = (sb_end - q_gate_base < 32u) ? (sb_end - q_gate_base) : 32u;
            const uint32_t j_last  = j_end - 1u;

            // Coalesced 32-gate preload + SMEM source prefetch for the entire quarter.
            const uint32_t gi = q_gate_base + lane;
            uint4 g_lane = make_uint4(0u, 0u, 0u, 0u);
            if (gi >= sb_start && gi < sb_end) {
                g_lane = __ldg(reinterpret_cast<const uint4*>(d_gates + gi));
            }
            const uint32_t q_src_base = __shfl_sync(0xFFFFFFFFu, g_lane.w, (int)j_first);
            const uint32_t last_gx    = __shfl_sync(0xFFFFFFFFu, g_lane.x, (int)j_last);
            const uint32_t last_off   = __shfl_sync(0xFFFFFFFFu, g_lane.w, (int)j_last);
            const uint32_t last_tag   = last_gx & 0xFFu;
            const uint32_t last_cnt   = (last_tag == GPACK_TAG_INPUT) ? 0u
                : ((last_tag == GPACK_TAG_PRODUCT)
                    ? (((last_gx >> 8) & 0xFFu) + ((last_gx >> 16) & 0xFFu))
                    : ((last_gx >> 8) & 0xFFu));
            const uint32_t q_src_total = (last_off + last_cnt) - q_src_base;
            const uint32_t q_src_cached = (q_src_total <= GPACK_QSRC_CAP) ? q_src_total : GPACK_QSRC_CAP;
            for (uint32_t idx = lane; idx < q_src_cached; idx += 32u) {
                s_src[idx] = __ldg(d_sources + q_src_base + idx);
            }
            __syncwarp();

            for (uint32_t j = 0u; j < 32u; ++j) {
                PlaneT z_plane = static_cast<PlaneT>(0);
                PlaneT a_plane = static_cast<PlaneT>(0);
                PlaneT b_plane = static_cast<PlaneT>(0);
                if (j >= j_first && j < j_end) {
                    const uint32_t gx = __shfl_sync(0xFFFFFFFFu, g_lane.x, (int)j);
                    const uint32_t gy = __shfl_sync(0xFFFFFFFFu, g_lane.y, (int)j);
                    const uint32_t gz = __shfl_sync(0xFFFFFFFFu, g_lane.z, (int)j);
                    const uint32_t gw = __shfl_sync(0xFFFFFFFFu, g_lane.w, (int)j);
                    const uint32_t tag = gx & 0xFFu;
                    const uint32_t len0 = (gx >> 8) & 0xFFu;
                    const uint32_t len1 = (gx >> 16) & 0xFFu;
                    const uint32_t expr0_dst = gy & 0xFFFFu;
                    const uint32_t expr1_dst = gy >> 16;
                    const uint32_t gate_dst = gz;
                    const uint32_t src_off = gw;

                    if (tag == GPACK_TAG_INPUT) {
                        z_plane = load_reg(gate_dst);
                        if constexpr (WRITE_AB) {
                            a_plane = z_plane;
                            b_plane = z_plane;
                        }
                    } else if (tag == GPACK_TAG_LINEAR) {
                        const PlaneT x = eval_xor(src_off, len0, q_src_base, q_src_cached);
                        if (expr0_dst != sink_reg) {
                            store_reg(expr0_dst, x);
                        }
                        z_plane = static_cast<PlaneT>(x & one_plane);
                        if (gate_dst != sink_reg && gate_dst != expr0_dst) {
                            store_reg(gate_dst, z_plane);
                        }
                        if constexpr (WRITE_AB) {
                            a_plane = x;
                            b_plane = one_plane;
                        }
                    } else if (tag == GPACK_TAG_PRODUCT) {
                        const PlaneT x = eval_xor(src_off, len0, q_src_base, q_src_cached);
                        if (expr0_dst != sink_reg) {
                            store_reg(expr0_dst, x);
                        }
                        const PlaneT y = eval_xor(src_off + len0, len1, q_src_base, q_src_cached);
                        if (expr1_dst != sink_reg) {
                            store_reg(expr1_dst, y);
                        }
                        z_plane = static_cast<PlaneT>(x & y);
                        if (gate_dst != sink_reg) {
                            store_reg(gate_dst, z_plane);
                        }
                        if constexpr (WRITE_AB) {
                            a_plane = x;
                            b_plane = y;
                        }
                    } else {
                        const PlaneT x = eval_xor(src_off, len0, q_src_base, q_src_cached);
                        if (expr0_dst != sink_reg) {
                            store_reg(expr0_dst, x);
                        }
                        z_plane = static_cast<PlaneT>(0);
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

            const bool is_partial = SUBBLOCK && (
                (gq == q_first && (sb_start & 31u) != 0u) ||
                (gq == q_last  && (sb_end & 31u) != 0u && sb_end < gates_len));

            for (uint32_t c = 0u; c < active_chunks; ++c) {
                const uint32_t col_off = c * LANES_PER_CHUNK;
                const uint32_t pz = *reinterpret_cast<const uint32_t*>(&s_planes_z[lane][col_off]);
                const uint32_t my_z = transpose_plane32(pz);
                uint32_t my_a = 0u;
                uint32_t my_b = 0u;
                if constexpr (WRITE_AB) {
                    const uint32_t pa = *reinterpret_cast<const uint32_t*>(&s_planes_a[lane][col_off]);
                    const uint32_t pb = *reinterpret_cast<const uint32_t*>(&s_planes_b[lane][col_off]);
                    my_a = transpose_plane32(pa);
                    my_b = transpose_plane32(pb);
                }
                const uint32_t local_row = (c << 5) + lane;
                if (tile_row_base + local_row < n_t) {
                    const uint32_t dst_idx = (local_row << 2) | q;
                    if (is_partial) {
                        if (my_z != 0u) atomicOr(&word_dst_q[dst_idx], my_z);
                        if constexpr (WRITE_AB) {
                            if (my_a != 0u) atomicOr(&word_dst_a[dst_idx], my_a);
                            if (my_b != 0u) atomicOr(&word_dst_b[dst_idx], my_b);
                        }
                    } else {
                        word_dst_q[dst_idx] = my_z;
                        if constexpr (WRITE_AB) {
                            word_dst_a[dst_idx] = my_a;
                            word_dst_b[dst_idx] = my_b;
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

// Sub-warp cooperative 32-bit bit-sliced GPU GateProgram witness packer.
// Partitions the 32 warp lanes into `G in {1, 2, 4, 8}` groups of `K = 32 / G`
// cooperating lanes with coalesced quarter prefetching (`g_lane` + `s_src[256]`),
// adaptive-length shuffle reductions, and optional static-liveness subblocking.
template <uint32_t G, bool HYBRID_REGS, bool WRITE_AB, bool SUBBLOCK = false>
__global__ void __launch_bounds__(32, 8) gpu_pack_coop_warp_kernel(
    const PackedGate16* __restrict__ d_gates,
    const uint16_t* __restrict__ d_sources,
    const uint16_t* __restrict__ d_in_to_reg,
    const uint32_t* __restrict__ d_inputs,
    uint32_t* __restrict__ d_reg_scratch,
    F128* __restrict__ d_q_slot,
    F128* __restrict__ d_a_slot,
    F128* __restrict__ d_b_slot,
    uint32_t n_t,
    uint32_t real_used_words,
    uint32_t gates_len,
    uint32_t num_regs,
    uint32_t smem_regs,
    uint32_t input_u32s,
    const GpuPackSubblockDesc* __restrict__ d_subblocks = nullptr,
    const uint16_t* __restrict__ d_sb_in_words = nullptr,
    const uint16_t* __restrict__ d_sb_in_map = nullptr,
    uint32_t num_subblocks = 0u)
{
    using Traits = GpackCoopTraits<G>;
    constexpr uint32_t SHIFT_G       = Traits::SHIFT_G;
    constexpr uint32_t K             = Traits::COOP_LANES;
    constexpr uint32_t SHIFT_K       = Traits::SHIFT_K;
    constexpr uint32_t ROWS_PER_TILE = Traits::ROWS_PER_TILE;
    constexpr uint32_t SHIFT_TILE    = Traits::SHIFT_TILE;
    constexpr uint32_t PLANE_STRIDE  = Traits::PLANE_STRIDE;
    constexpr uint32_t PLANE_BYTES   = Traits::PLANE_BYTES;

    extern __shared__ uint8_t smem_raw[];
    uint32_t (*s_planes_z)[PLANE_STRIDE] = reinterpret_cast<uint32_t (*)[PLANE_STRIDE]>(smem_raw);
    uint32_t (*s_planes_a)[PLANE_STRIDE] = nullptr;
    uint32_t (*s_planes_b)[PLANE_STRIDE] = nullptr;
    if constexpr (WRITE_AB) {
        s_planes_a = reinterpret_cast<uint32_t (*)[PLANE_STRIDE]>(smem_raw + PLANE_BYTES);
        s_planes_b = reinterpret_cast<uint32_t (*)[PLANE_STRIDE]>(smem_raw + 2u * PLANE_BYTES);
    }

    const size_t qsrc_off = WRITE_AB ? (3u * PLANE_BYTES) : PLANE_BYTES;
    uint16_t* __restrict__ s_src = reinterpret_cast<uint16_t*>(smem_raw + qsrc_off);
    uint32_t* __restrict__ s_regs = reinterpret_cast<uint32_t*>(smem_raw + qsrc_off + GPACK_QSRC_BYTES);

    const uint32_t cold_regs_stride = (num_regs > smem_regs) ? (num_regs - smem_regs) : 0u;
    uint32_t* __restrict__ g_regs = HYBRID_REGS
        ? (d_reg_scratch + (uint64_t)blockIdx.x * (uint64_t)cold_regs_stride * (uint64_t)G)
        : nullptr;

    const uint32_t lane = threadIdx.x;          // 0..31
    const uint32_t g    = lane >> SHIFT_K;      // 0..G-1
    const uint32_t sub  = lane & (K - 1u);      // 0..K-1
    const uint32_t row_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
    const uint32_t total_items = SUBBLOCK ? (row_tiles * num_subblocks) : row_tiles;
    const uint32_t num_input_regs = input_u32s * 32u;
    const uint32_t init_input_regs = (num_input_regs < num_regs) ? num_input_regs : num_regs;

    auto load_reg = [&](uint32_t r) __attribute__((always_inline)) -> uint32_t {
        if constexpr (!HYBRID_REGS) {
            return s_regs[(r << SHIFT_G) | g];
        } else {
            return (r < smem_regs)
                ? s_regs[(r << SHIFT_G) | g]
                : g_regs[((uint64_t)(r - smem_regs) << SHIFT_G) | g];
        }
    };

    auto store_reg_uniform = [&](uint32_t r, uint32_t v) __attribute__((always_inline)) {
        if constexpr (!HYBRID_REGS) {
            if (sub == 0u) s_regs[(r << SHIFT_G) | g] = v;
        } else {
            if (r < smem_regs) {
                if (sub == 0u) s_regs[(r << SHIFT_G) | g] = v;
            } else {
                if (sub == 0u) g_regs[((uint64_t)(r - smem_regs) << SHIFT_G) | g] = v;
                __threadfence_block();
            }
        }
        __syncwarp();
    };

    // Adaptive-length cooperative XOR reduction: lane `sub == 0` receives the exact XOR
    // across all `len` terms using only `ceil(log2(min(len, K)))` warp shuffles.
    auto eval_xor = [&](uint32_t src_off, uint32_t len, uint32_t q_src_base, uint32_t q_src_cached)
        __attribute__((always_inline)) -> uint32_t
    {
        if (len == 0u) return 0u;
        uint32_t acc = 0u;
        const uint32_t rel = src_off - q_src_base;
        if (rel + len <= q_src_cached) {
            for (uint32_t k = sub; k < len; k += K) {
                acc ^= load_reg((uint32_t)s_src[rel + k]);
            }
        } else {
            for (uint32_t k = sub; k < len; k += K) {
                acc ^= load_reg((uint32_t)__ldg(d_sources + src_off + k));
            }
        }
        if constexpr (K >= 32u) { if (len > 16u) acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, 16); }
        if constexpr (K >= 16u) { if (len > 8u)  acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, 8); }
        if constexpr (K >= 8u)  { if (len > 4u)  acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, 4); }
        if constexpr (K >= 4u)  { if (len > 2u)  acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, 2); }
        if (len > 1u)                            acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        return acc;
    };

    auto transpose_plane32 = [&](uint32_t v) __attribute__((always_inline)) -> uint32_t {
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            constexpr uint32_t MASKS[5] = {
                0x0000FFFFu, 0x00FF00FFu, 0x0F0F0F0Fu, 0x33333333u, 0x55555555u
            };
            const uint32_t s = 16u >> stage;
            const uint32_t m = MASKS[stage];
            const uint32_t p = __shfl_xor_sync(0xFFFFFFFFu, v, (int)s);
            v = ((lane & s) != 0u)
                ? (((p >> s) & m) | (v & ~m))
                : ((v & m) | ((p & m) << s));
        }
        return v;
    };

    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t tile = SUBBLOCK ? (item % row_tiles) : item;
        const uint32_t sb = SUBBLOCK ? (item / row_tiles) : 0u;

        uint32_t sb_start = 0u;
        uint32_t sb_end = gates_len;
        uint32_t sb_num_regs = num_regs;
        uint32_t sb_in_words_off = 0u;
        uint32_t sb_in_words_len = 0u;
        uint32_t sb_in_map_off = 0u;
        if constexpr (SUBBLOCK) {
            const GpuPackSubblockDesc desc = d_subblocks[sb];
            sb_start = desc.gate_start;
            sb_end = desc.gate_end;
            sb_num_regs = desc.local_num_regs;
            sb_in_words_off = desc.in_words_off;
            sb_in_words_len = desc.in_words_len;
            sb_in_map_off = desc.in_map_off;
        }
        const uint32_t sink_reg = sb_num_regs - 1u;

        const uint32_t tile_row_base = tile << SHIFT_TILE;
        const uint32_t rows_rem = n_t - tile_row_base;
        const uint32_t active_groups = (rows_rem >= ROWS_PER_TILE)
            ? G
            : ((rows_rem + 31u) >> 5);
        const uint32_t group_row_base = tile_row_base + (g << 5);
        const uint32_t group_rows_rem = (group_row_base < n_t) ? (n_t - group_row_base) : 0u;
        const uint32_t one_word = (group_rows_rem >= 32u)
            ? 0xFFFFFFFFu
            : ((group_rows_rem == 0u) ? 0u : ((1u << group_rows_rem) - 1u));

        // 1. Coalesced 32-lane zeroing + zero-SMEM-bounce direct-scatter input transpose.
        if constexpr (SUBBLOCK) {
            const uint32_t s_clear = (sb_num_regs < smem_regs) ? sb_num_regs : smem_regs;
            const uint32_t s_tot = s_clear << SHIFT_G;
            for (uint32_t idx = lane; idx < s_tot; idx += 32u) {
                s_regs[idx] = 0u;
            }
            if constexpr (HYBRID_REGS) {
                const uint32_t g_clear = (sb_num_regs > smem_regs) ? (sb_num_regs - smem_regs) : 0u;
                const uint64_t g_tot = (uint64_t)g_clear << SHIFT_G;
                for (uint64_t idx = lane; idx < g_tot; idx += 32ull) {
                    g_regs[idx] = 0u;
                }
            }
            __syncwarp();
            for (uint32_t wi = 0u; wi < sb_in_words_len; ++wi) {
                const uint32_t orig_w = (uint32_t)__ldg(d_sb_in_words + sb_in_words_off + wi);
                const uint32_t dst_r = (uint32_t)__ldg(d_sb_in_map + sb_in_map_off + (wi << 5) + lane);
                for (uint32_t g_idx = 0u; g_idx < active_groups; ++g_idx) {
                    const uint32_t row = tile_row_base + (g_idx << 5) + lane;
                    const uint32_t in_word = (row < n_t)
                        ? __ldg(d_inputs + (uint64_t)row * (uint64_t)input_u32s + orig_w)
                        : 0u;
                    const uint32_t tr = transpose_plane32(in_word);
                    if (dst_r != (uint32_t)GPACK_UNUSED_IN_REG) {
                        if constexpr (!HYBRID_REGS) {
                            s_regs[(dst_r << SHIFT_G) | g_idx] = tr;
                        } else if (dst_r < smem_regs) {
                            s_regs[(dst_r << SHIFT_G) | g_idx] = tr;
                        } else {
                            g_regs[((uint64_t)(dst_r - smem_regs) << SHIFT_G) | g_idx] = tr;
                        }
                    }
                }
            }
        } else {
            if (d_in_to_reg != nullptr) {
                const uint32_t s_tot = smem_regs << SHIFT_G;
                for (uint32_t idx = lane; idx < s_tot; idx += 32u) {
                    s_regs[idx] = 0u;
                }
                if constexpr (HYBRID_REGS) {
                    const uint64_t g_tot = (uint64_t)cold_regs_stride << SHIFT_G;
                    for (uint64_t idx = lane; idx < g_tot; idx += 32ull) {
                        g_regs[idx] = 0u;
                    }
                }
                __syncwarp();
            }
            for (uint32_t w = 0u; w < input_u32s; ++w) {
                const uint32_t r_base = w << 5;
                if (r_base >= init_input_regs) break;
                const uint32_t r_cnt = (r_base + 32u <= init_input_regs) ? 32u : (init_input_regs - r_base);
                const uint32_t dst_r = (lane < r_cnt)
                    ? ((d_in_to_reg != nullptr)
                        ? (uint32_t)__ldg(d_in_to_reg + r_base + lane)
                        : (r_base + lane))
                    : 0u;
                const uint32_t g_end = (d_in_to_reg != nullptr) ? active_groups : G;
                for (uint32_t g_idx = 0u; g_idx < g_end; ++g_idx) {
                    uint32_t tr = 0u;
                    if (g_idx < active_groups) {
                        const uint32_t row = tile_row_base + (g_idx << 5) + lane;
                        const uint32_t in_word = (row < n_t)
                            ? __ldg(d_inputs + (uint64_t)row * (uint64_t)input_u32s + w)
                            : 0u;
                        tr = transpose_plane32(in_word);
                    }
                    if (lane < r_cnt) {
                        if constexpr (!HYBRID_REGS) {
                            s_regs[(dst_r << SHIFT_G) | g_idx] = tr;
                        } else if (dst_r < smem_regs) {
                            s_regs[(dst_r << SHIFT_G) | g_idx] = tr;
                        } else {
                            g_regs[((uint64_t)(dst_r - smem_regs) << SHIFT_G) | g_idx] = tr;
                        }
                    }
                }
            }
            if (d_in_to_reg == nullptr) {
                if constexpr (!HYBRID_REGS) {
                    const uint32_t s_tot = num_regs << SHIFT_G;
                    for (uint32_t idx = (init_input_regs << SHIFT_G) + lane; idx < s_tot; idx += 32u) {
                        s_regs[idx] = 0u;
                    }
                } else {
                    const uint32_t s_start = (init_input_regs < smem_regs) ? init_input_regs : smem_regs;
                    const uint32_t s_tot = smem_regs << SHIFT_G;
                    for (uint32_t idx = (s_start << SHIFT_G) + lane; idx < s_tot; idx += 32u) {
                        s_regs[idx] = 0u;
                    }
                    const uint32_t g_start = (init_input_regs > smem_regs) ? (init_input_regs - smem_regs) : 0u;
                    const uint64_t g_tot = (uint64_t)cold_regs_stride << SHIFT_G;
                    for (uint64_t idx = ((uint64_t)g_start << SHIFT_G) + lane; idx < g_tot; idx += 32ull) {
                        g_regs[idx] = 0u;
                    }
                }
            }
        }
        if constexpr (HYBRID_REGS) {
            __threadfence_block();
        }
        __syncwarp();

        // 2. Evaluate straight-line GateProgram quarter-by-quarter.
        const uint32_t q_first = SUBBLOCK ? (sb_start >> 5) : 0u;
        const uint32_t q_last  = SUBBLOCK ? ((sb_end - 1u) >> 5) : ((real_used_words << 2) - 1u);

        for (uint32_t gq = q_first; gq <= q_last; ++gq) {
            const uint32_t word = gq >> 2;
            const uint32_t q = gq & 3u;
            const uint32_t q_gate_base = gq << 5;
            const uint64_t word_off = (uint64_t)word * (uint64_t)n_t + tile_row_base;
            uint32_t* __restrict__ word_dst_q = reinterpret_cast<uint32_t*>(d_q_slot + word_off);
            uint32_t* __restrict__ word_dst_a = WRITE_AB ? reinterpret_cast<uint32_t*>(d_a_slot + word_off) : nullptr;
            uint32_t* __restrict__ word_dst_b = WRITE_AB ? reinterpret_cast<uint32_t*>(d_b_slot + word_off) : nullptr;

            if constexpr (!SUBBLOCK) {
                if (q_gate_base >= sb_end) {
                    for (uint32_t c = 0u; c < active_groups; ++c) {
                        const uint32_t local_row = (c << 5) + lane;
                        if (tile_row_base + local_row < n_t) {
                            const uint32_t dst_idx = (local_row << 2) | q;
                            word_dst_q[dst_idx] = 0u;
                            if constexpr (WRITE_AB) {
                                word_dst_a[dst_idx] = 0u;
                                word_dst_b[dst_idx] = 0u;
                            }
                        }
                    }
                    continue;
                }
            }

            const uint32_t j_first = (q_gate_base < sb_start) ? (sb_start - q_gate_base) : 0u;
            const uint32_t j_end   = (sb_end - q_gate_base < 32u) ? (sb_end - q_gate_base) : 32u;
            const uint32_t j_last  = j_end - 1u;

            // Coalesced 32-gate preload + SMEM source prefetch for the entire quarter.
            const uint32_t gi = q_gate_base + lane;
            uint4 g_lane = make_uint4(0u, 0u, 0u, 0u);
            if (gi >= sb_start && gi < sb_end) {
                g_lane = __ldg(reinterpret_cast<const uint4*>(d_gates + gi));
            }
            const uint32_t q_src_base = __shfl_sync(0xFFFFFFFFu, g_lane.w, (int)j_first);
            const uint32_t last_gx    = __shfl_sync(0xFFFFFFFFu, g_lane.x, (int)j_last);
            const uint32_t last_off   = __shfl_sync(0xFFFFFFFFu, g_lane.w, (int)j_last);
            const uint32_t last_tag   = last_gx & 0xFFu;
            const uint32_t last_cnt   = (last_tag == GPACK_TAG_INPUT) ? 0u
                : ((last_tag == GPACK_TAG_PRODUCT)
                    ? (((last_gx >> 8) & 0xFFu) + ((last_gx >> 16) & 0xFFu))
                    : ((last_gx >> 8) & 0xFFu));
            const uint32_t q_src_total = (last_off + last_cnt) - q_src_base;
            const uint32_t q_src_cached = (q_src_total <= GPACK_QSRC_CAP) ? q_src_total : GPACK_QSRC_CAP;
            for (uint32_t idx = lane; idx < q_src_cached; idx += 32u) {
                s_src[idx] = __ldg(d_sources + q_src_base + idx);
            }
            __syncwarp();

            for (uint32_t j = 0u; j < 32u; ++j) {
                uint32_t z_word = 0u;
                uint32_t a_word = 0u;
                uint32_t b_word = 0u;
                if (j >= j_first && j < j_end) {
                    const uint32_t gx = __shfl_sync(0xFFFFFFFFu, g_lane.x, (int)j);
                    const uint32_t gy = __shfl_sync(0xFFFFFFFFu, g_lane.y, (int)j);
                    const uint32_t gz = __shfl_sync(0xFFFFFFFFu, g_lane.z, (int)j);
                    const uint32_t gw = __shfl_sync(0xFFFFFFFFu, g_lane.w, (int)j);
                    const uint32_t tag = gx & 0xFFu;
                    const uint32_t len0 = (gx >> 8) & 0xFFu;
                    const uint32_t len1 = (gx >> 16) & 0xFFu;
                    const uint32_t expr0_dst = gy & 0xFFFFu;
                    const uint32_t expr1_dst = gy >> 16;
                    const uint32_t gate_dst = gz;
                    const uint32_t src_off = gw;

                    if (tag == GPACK_TAG_INPUT) {
                        if (sub == 0u) {
                            z_word = load_reg(gate_dst);
                            if constexpr (WRITE_AB) {
                                a_word = z_word;
                                b_word = z_word;
                            }
                        }
                    } else {
                        const uint32_t x = eval_xor(src_off, len0, q_src_base, q_src_cached);
                        if (expr0_dst != sink_reg) {
                            store_reg_uniform(expr0_dst, x);
                        }
                        if (tag == GPACK_TAG_LINEAR) {
                            z_word = x & one_word;
                            if (gate_dst != sink_reg && gate_dst != expr0_dst) {
                                store_reg_uniform(gate_dst, z_word);
                            }
                            if constexpr (WRITE_AB) {
                                a_word = x;
                                b_word = one_word;
                            }
                        } else if (tag == GPACK_TAG_PRODUCT) {
                            const uint32_t y = eval_xor(src_off + len0, len1, q_src_base, q_src_cached);
                            if (expr1_dst != sink_reg) {
                                store_reg_uniform(expr1_dst, y);
                            }
                            z_word = x & y;
                            if (gate_dst != sink_reg) {
                                store_reg_uniform(gate_dst, z_word);
                            }
                            if constexpr (WRITE_AB) {
                                a_word = x;
                                b_word = y;
                            }
                        } else {
                            z_word = 0u;
                            if constexpr (WRITE_AB) {
                                a_word = one_word;
                                b_word = x;
                            }
                        }
                    }
                }
                if (sub == 0u) {
                    s_planes_z[j][g] = z_word;
                    if constexpr (WRITE_AB) {
                        s_planes_a[j][g] = a_word;
                        s_planes_b[j][g] = b_word;
                    }
                }
            }
            __syncwarp();

            const bool is_partial = SUBBLOCK && (
                (gq == q_first && (sb_start & 31u) != 0u) ||
                (gq == q_last  && (sb_end & 31u) != 0u && sb_end < gates_len));

            for (uint32_t c = 0u; c < active_groups; ++c) {
                const uint32_t pz = s_planes_z[lane][c];
                const uint32_t my_z = transpose_plane32(pz);
                uint32_t my_a = 0u;
                uint32_t my_b = 0u;
                if constexpr (WRITE_AB) {
                    const uint32_t pa = s_planes_a[lane][c];
                    const uint32_t pb = s_planes_b[lane][c];
                    my_a = transpose_plane32(pa);
                    my_b = transpose_plane32(pb);
                }
                const uint32_t local_row = (c << 5) + lane;
                if (tile_row_base + local_row < n_t) {
                    const uint32_t dst_idx = (local_row << 2) | q;
                    if (is_partial) {
                        if (my_z != 0u) atomicOr(&word_dst_q[dst_idx], my_z);
                        if constexpr (WRITE_AB) {
                            if (my_a != 0u) atomicOr(&word_dst_a[dst_idx], my_a);
                            if (my_b != 0u) atomicOr(&word_dst_b[dst_idx], my_b);
                        }
                    } else {
                        word_dst_q[dst_idx] = my_z;
                        if constexpr (WRITE_AB) {
                            word_dst_a[dst_idx] = my_a;
                            word_dst_b[dst_idx] = my_b;
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

template <bool SUBBLOCK>
inline cudaError_t dispatch_gpu_pack_kernel(
    const GpuPackProgramDev& prog,
    const GpackLaunchPlan& plan,
    const uint32_t* d_inputs,
    F128* d_q_slot,
    F128* d_a_slot,
    F128* d_b_slot,
    uint32_t* d_global_reg_scratch,
    uint64_t global_reg_scratch_u32s,
    bool write_ab,
    cudaStream_t stream)
{
    const uint32_t eff_num_regs = SUBBLOCK ? prog.max_sb_regs : prog.num_regs;
    const uint16_t* in_to_reg = SUBBLOCK ? nullptr : prog.d_in_to_reg;

    auto launch_bs = [&](auto tag_plane, auto tag_hybrid, unsigned grid, uint32_t* scratch) -> cudaError_t {
        using PlaneT = decltype(tag_plane);
        constexpr bool HYBRID = decltype(tag_hybrid)::value;
        if (write_ab) {
            gpu_pack_bitslice_warp_kernel<PlaneT, HYBRID, true, SUBBLOCK><<<grid, 32, plan.smem_bytes, stream>>>(
                prog.d_gates, prog.d_sources, in_to_reg, d_inputs, scratch,
                d_q_slot, d_a_slot, d_b_slot,
                prog.n_t, prog.real_used_words, prog.gates_len,
                eff_num_regs, plan.smem_regs, prog.input_u32s,
                prog.d_subblocks, prog.d_sb_in_words, prog.d_sb_in_map, prog.num_subblocks);
        } else {
            gpu_pack_bitslice_warp_kernel<PlaneT, HYBRID, false, SUBBLOCK><<<grid, 32, plan.smem_bytes, stream>>>(
                prog.d_gates, prog.d_sources, in_to_reg, d_inputs, scratch,
                d_q_slot, nullptr, nullptr,
                prog.n_t, prog.real_used_words, prog.gates_len,
                eff_num_regs, plan.smem_regs, prog.input_u32s,
                prog.d_subblocks, prog.d_sb_in_words, prog.d_sb_in_map, prog.num_subblocks);
        }
        return cudaGetLastError();
    };

    auto launch_coop = [&](auto tag_g, auto tag_hybrid, unsigned grid, uint32_t* scratch) -> cudaError_t {
        constexpr uint32_t G = decltype(tag_g)::value;
        constexpr bool HYBRID = decltype(tag_hybrid)::value;
        if (write_ab) {
            gpu_pack_coop_warp_kernel<G, HYBRID, true, SUBBLOCK><<<grid, 32, plan.smem_bytes, stream>>>(
                prog.d_gates, prog.d_sources, in_to_reg, d_inputs, scratch,
                d_q_slot, d_a_slot, d_b_slot,
                prog.n_t, prog.real_used_words, prog.gates_len,
                eff_num_regs, plan.smem_regs, prog.input_u32s,
                prog.d_subblocks, prog.d_sb_in_words, prog.d_sb_in_map, prog.num_subblocks);
        } else {
            gpu_pack_coop_warp_kernel<G, HYBRID, false, SUBBLOCK><<<grid, 32, plan.smem_bytes, stream>>>(
                prog.d_gates, prog.d_sources, in_to_reg, d_inputs, scratch,
                d_q_slot, nullptr, nullptr,
                prog.n_t, prog.real_used_words, prog.gates_len,
                eff_num_regs, plan.smem_regs, prog.input_u32s,
                prog.d_subblocks, prog.d_sb_in_words, prog.d_sb_in_map, prog.num_subblocks);
        }
        return cudaGetLastError();
    };

    using FalseT = std::integral_constant<bool, false>;
    using TrueT  = std::integral_constant<bool, true>;
    using G1     = std::integral_constant<uint32_t, 1u>;
    using G2     = std::integral_constant<uint32_t, 2u>;
    using G4     = std::integral_constant<uint32_t, 4u>;
    using G8     = std::integral_constant<uint32_t, 8u>;

    switch (plan.mode) {
        case GpackMode::U32Smem: return launch_bs(uint32_t{}, FalseT{}, plan.grid, nullptr);
        case GpackMode::U16Smem: return launch_bs(uint16_t{}, FalseT{}, plan.grid, nullptr);
        case GpackMode::U8Smem:  return launch_bs(uint8_t{},  FalseT{}, plan.grid, nullptr);
        case GpackMode::C4Smem:  return launch_coop(G8{}, FalseT{}, plan.grid, nullptr);
        case GpackMode::C8Smem:  return launch_coop(G4{}, FalseT{}, plan.grid, nullptr);
        case GpackMode::C16Smem: return launch_coop(G2{}, FalseT{}, plan.grid, nullptr);
        case GpackMode::C32Smem: return launch_coop(G1{}, FalseT{}, plan.grid, nullptr);

        case GpackMode::C4Hybrid:
        case GpackMode::C8Hybrid:
        case GpackMode::C16Hybrid:
        case GpackMode::C32Hybrid:
        case GpackMode::U32Hybrid:
        case GpackMode::U16Hybrid:
        case GpackMode::U8Hybrid: {
            if (!d_global_reg_scratch || plan.scratch_u32s_per_warp == 0ull) {
                return cudaErrorMemoryAllocation;
            }
            const uint32_t max_warps = (uint32_t)(global_reg_scratch_u32s / plan.scratch_u32s_per_warp);
            if (max_warps == 0u) {
                return cudaErrorMemoryAllocation;
            }
            const unsigned grid = (plan.grid < max_warps) ? plan.grid : max_warps;
            switch (plan.mode) {
                case GpackMode::C4Hybrid:  return launch_coop(G8{}, TrueT{}, grid, d_global_reg_scratch);
                case GpackMode::C8Hybrid:  return launch_coop(G4{}, TrueT{}, grid, d_global_reg_scratch);
                case GpackMode::C16Hybrid: return launch_coop(G2{}, TrueT{}, grid, d_global_reg_scratch);
                case GpackMode::C32Hybrid: return launch_coop(G1{}, TrueT{}, grid, d_global_reg_scratch);
                case GpackMode::U32Hybrid: return launch_bs(uint32_t{}, TrueT{}, grid, d_global_reg_scratch);
                case GpackMode::U16Hybrid: return launch_bs(uint16_t{}, TrueT{}, grid, d_global_reg_scratch);
                case GpackMode::U8Hybrid:  return launch_bs(uint8_t{},  TrueT{}, grid, d_global_reg_scratch);
                default: break;
            }
            return cudaErrorInvalidConfiguration;
        }
    }
    return cudaErrorInvalidConfiguration;
}

inline cudaError_t launch_gpu_pack_gate_program(
    const GpuPackProgramDev& prog,
    const uint32_t* d_inputs,
    F128* d_q,
    F128* d_a_slot,
    F128* d_b_slot,
    uint32_t* d_global_reg_scratch,
    uint64_t global_reg_scratch_u32s,
    int max_smem_optin,
    int sm_count,
    int l2_bytes,
    cudaStream_t stream)
{
    if (!prog.enabled || prog.n_t == 0u || prog.real_used_words == 0u) {
        return cudaSuccess;
    }
    const bool write_ab = (d_a_slot != nullptr && d_b_slot != nullptr);
    F128* d_q_slot = d_q + prog.dense_word_start;
    const uint64_t scratch_bytes_avail = global_reg_scratch_u32s * sizeof(uint32_t);
    const GpackLaunchPlan plan = choose_gpu_pack_plan_for_prog(
        prog, max_smem_optin, sm_count, l2_bytes, write_ab,
        scratch_bytes_avail > 0ull ? scratch_bytes_avail : (512ull << 20));

    if (prog.num_subblocks > 0u) {
        if (prog.num_zero_quarters > 0u) {
            const unsigned gx = (prog.n_t + 255u) >> 8;
            dim3 zgrid(gx, prog.num_zero_quarters, 1u);
            if (write_ab) {
                gpu_pack_zero_quarters_kernel<true><<<zgrid, 256, 0, stream>>>(
                    prog.d_zero_quarters, prog.num_zero_quarters,
                    d_q_slot, d_a_slot, d_b_slot, prog.n_t);
            } else {
                gpu_pack_zero_quarters_kernel<false><<<zgrid, 256, 0, stream>>>(
                    prog.d_zero_quarters, prog.num_zero_quarters,
                    d_q_slot, nullptr, nullptr, prog.n_t);
            }
            cudaError_t zerr = cudaGetLastError();
            if (zerr != cudaSuccess) return zerr;
        }
        return dispatch_gpu_pack_kernel<true>(
            prog, plan, d_inputs, d_q_slot, d_a_slot, d_b_slot,
            d_global_reg_scratch, global_reg_scratch_u32s, write_ab, stream);
    }
    return dispatch_gpu_pack_kernel<false>(
        prog, plan, d_inputs, d_q_slot, d_a_slot, d_b_slot,
        d_global_reg_scratch, global_reg_scratch_u32s, write_ab, stream);
}

#endif // __CUDACC__

} // namespace flock_union
