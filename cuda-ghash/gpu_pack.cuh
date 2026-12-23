#pragma once
// ============================================================================
// Direct-to-d_q Multi-Width Bit-Sliced GPU GateProgram Witness Packer (`gpu_pack.cuh`)
//
// Evaluates compact straight-line boolean GatePrograms directly on the GPU
// using bit-sliced `PlaneT` (`uint32_t`, `uint16_t`, or `uint8_t`) planes per
// thread (1,024 / 512 / 256 rows per warp), 16-byte aligned PackedGate16
// descriptors, 4-way unrolled source XORs, frequency-remapped hybrid
// SMEM+Global register files, and warp-shuffle input/output bit-matrix
// transposes writing directly into `d_q` (and optionally `(d_a, d_b)` in the
// same pass when `WRITE_AB == true` so zerocheck skips `eval_ab` completely).
//
// Mode selection (`choose_gpu_pack_plan`):
//   1. `uint32_t` 100%-SMEM (1,024 rows/warp, 128 B/reg): up to ~685 regs (AB)
//   2. `uint16_t` 100%-SMEM (  512 rows/warp,  64 B/reg): up to ~1,466 regs (AB)
//   3. `uint8_t`  100%-SMEM (  256 rows/warp,  32 B/reg): up to ~3,028 regs (AB)
//   4. Hybrid SMEM+Global (`U8Hybrid` / `U16Hybrid` / `U32Hybrid`):
//      - Small row counts (`tiles_u8 <= sm_count`, e.g. KeccakF1600): `U8Hybrid`
//        at 1 block/SM (1 wave, max `~3,028` SMEM regs, smallest L2 footprint).
//      - Medium row counts (`tiles_u16 <= sm_count`, e.g. Fp64SlotDot: 162 tiles
//        on 188 SMs): `U16Hybrid` at 1 block/SM (1 wave, `~1,466` SMEM regs,
//        2x fewer gate/source decodes than U8Hybrid, 64B coalesced spills).
//      - Large row counts (`tiles_u16 > sm_count`, e.g. Fp64Ext2Mul,
//        FastBoolTernary64, Fp64Mul2, Fp64PseudoMersenneMul): `U32Hybrid`
//        (4x fewer gate/source decodes than U8Hybrid, 128B full-line coalesced
//        spills, 1 block/SM for max SMEM & L2 residency, or 2 blocks/SM when
//        `tiles_u32` slightly exceeds `sm_count` to avoid a short tail wave).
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
    uint16_t*     d_in_to_reg = nullptr; // optional len `min(input_u32s * 32, num_regs)` remap
    uint64_t      dense_word_start = 0;
    uint32_t      n_t = 0;
    uint32_t      real_used_words = 0;
    uint32_t      gates_len = 0;
    uint32_t      sources_len = 0;
    uint32_t      num_regs = 0;
    uint32_t      input_u32s = 0;
    bool          enabled = false;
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

// Base dynamic SMEM sizes for `uint32_t` (preserved for external SMEM capability checks).
static constexpr uint32_t GPACK_SMEM_BYTES    = GpackPlaneTraits<uint32_t>::PLANE_BYTES;      //  4,224 B
static constexpr uint32_t GPACK_AB_SMEM_BYTES = 3u * GpackPlaneTraits<uint32_t>::PLANE_BYTES; // 12,672 B

enum class GpackMode : uint8_t {
    U32Smem   = 0,
    U16Smem   = 1,
    U8Smem    = 2,
    U32Hybrid = 3,
    U16Hybrid = 4,
    U8Hybrid  = 5,
};

inline bool is_hybrid_gpack_mode(GpackMode m) {
    return m == GpackMode::U32Hybrid || m == GpackMode::U16Hybrid || m == GpackMode::U8Hybrid;
}

inline const char* gpack_mode_name(GpackMode m) {
    switch (m) {
        case GpackMode::U32Smem:   return "U32Smem";
        case GpackMode::U16Smem:   return "U16Smem";
        case GpackMode::U8Smem:    return "U8Smem";
        case GpackMode::U32Hybrid: return "U32Hybrid";
        case GpackMode::U16Hybrid: return "U16Hybrid";
        case GpackMode::U8Hybrid:  return "U8Hybrid";
    }
    return "Unknown";
}

struct GpackLaunchPlan {
    GpackMode mode = GpackMode::U32Smem;
    uint32_t  total_tiles = 0;
    uint32_t  grid = 0;
    uint32_t  smem_regs = 0;
    uint32_t  cold_regs = 0;
    size_t    smem_bytes = 0;
    uint64_t  scratch_u32s_per_warp = 0;
    uint64_t  total_scratch_u32s = 0;
};

template <typename PlaneT>
inline GpackLaunchPlan build_hybrid_gpack_plan(
    GpackMode mode,
    uint32_t n_t,
    uint32_t num_regs,
    size_t usable_smem,
    size_t ab_mult,
    uint32_t sms,
    uint32_t blocks_per_sm,
    uint64_t max_bytes)
{
    using Traits = GpackPlaneTraits<PlaneT>;
    const size_t base = ab_mult * (size_t)Traits::PLANE_BYTES;
    const uint32_t tiles = (n_t + Traits::ROWS_PER_TILE - 1u) >> Traits::SHIFT_TILE;
    const size_t smem_budget = (blocks_per_sm >= 2u) ? (usable_smem / 2ull) : usable_smem;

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
        : tiles;
    const uint32_t target_warps = sms * blocks_per_sm;
    const uint32_t grid = std::max<uint32_t>(
        1u, std::min<uint32_t>(tiles, std::min<uint32_t>(by_mem, target_warps)));

    GpackLaunchPlan plan{};
    plan.mode = mode;
    plan.total_tiles = tiles;
    plan.grid = grid;
    plan.smem_regs = smem_regs;
    plan.cold_regs = cold_regs;
    plan.smem_bytes = base + (size_t)smem_regs * 32ull * sizeof(PlaneT);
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
    uint64_t max_bytes)
{
    (void)l2_bytes;
    GpackLaunchPlan plan{};
    if (n_t == 0 || num_regs == 0) return plan;

    const size_t raw_smem = (max_smem_optin > 49152) ? (size_t)max_smem_optin : 49152ull;
    const size_t usable_smem = (raw_smem > 1024ull) ? (raw_smem - 1024ull) : raw_smem;
    const size_t ab_mult = write_ab ? 3ull : 1ull;

    // 1. Try 100%-SMEM uint32_t (1,024 rows/warp).
    {
        const size_t base = ab_mult * (size_t)GpackPlaneTraits<uint32_t>::PLANE_BYTES;
        const size_t need = base + (size_t)num_regs * 32ull * sizeof(uint32_t);
        if (need <= usable_smem) {
            plan.mode = GpackMode::U32Smem;
            plan.total_tiles = (n_t + 1023u) >> 10;
            plan.grid = plan.total_tiles;
            plan.smem_regs = num_regs;
            plan.cold_regs = 0;
            plan.smem_bytes = need;
            return plan;
        }
    }

    // 2. Try 100%-SMEM uint16_t (512 rows/warp).
    {
        const size_t base = ab_mult * (size_t)GpackPlaneTraits<uint16_t>::PLANE_BYTES;
        const size_t need = base + (size_t)num_regs * 32ull * sizeof(uint16_t);
        if (need <= usable_smem) {
            plan.mode = GpackMode::U16Smem;
            plan.total_tiles = (n_t + 511u) >> 9;
            plan.grid = plan.total_tiles;
            plan.smem_regs = num_regs;
            plan.cold_regs = 0;
            plan.smem_bytes = need;
            return plan;
        }
    }

    // 3. Try 100%-SMEM uint8_t (256 rows/warp).
    {
        const size_t base = ab_mult * (size_t)GpackPlaneTraits<uint8_t>::PLANE_BYTES;
        const size_t need = base + (size_t)num_regs * 32ull * sizeof(uint8_t);
        if (need <= usable_smem) {
            plan.mode = GpackMode::U8Smem;
            plan.total_tiles = (n_t + 255u) >> 8;
            plan.grid = plan.total_tiles;
            plan.smem_regs = num_regs;
            plan.cold_regs = 0;
            plan.smem_bytes = need;
            return plan;
        }
    }

    // 4. Hybrid SMEM+Global: choose width (U8Hybrid / U16Hybrid / U32Hybrid) to minimize
    //    waves * gate-decode work per SM while preserving high SMEM residency and spill budget.
    const uint32_t tiles_u8  = (n_t + 255u) >> 8;
    const uint32_t tiles_u16 = (n_t + 511u) >> 9;
    const uint32_t tiles_u32 = (n_t + 1023u) >> 10;
    const uint32_t sms = (uint32_t)std::max(sm_count, 32);
    const uint32_t half_sms = std::max<uint32_t>(1u, sms >> 1);

    // 4a. Small row counts (`tiles_u8 <= sms`): finishes in 1 single wave even in u8,
    //     so U8Hybrid at 1 block/SM maximizes SMEM registers (~3,028) and minimizes L2 spill.
    if (tiles_u8 <= sms) {
        return build_hybrid_gpack_plan<uint8_t>(
            GpackMode::U8Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes);
    }

    // 4b. Medium row counts (`tiles_u16 <= sms`, e.g. Fp64SlotDot: 162 tiles on 188 SMs):
    //     U16Hybrid at 1 block/SM finishes in 1 single wave with 2x fewer gate/source decodes
    //     than U8Hybrid, full ~1,466 SMEM regs, and 64B coalesced spills.
    if (tiles_u16 <= sms) {
        GpackLaunchPlan p16 = build_hybrid_gpack_plan<uint16_t>(
            GpackMode::U16Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes);
        if (p16.grid >= std::min<uint32_t>(tiles_u16, half_sms)) {
            return p16;
        }
        return build_hybrid_gpack_plan<uint8_t>(
            GpackMode::U8Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 2u, max_bytes);
    }

    // 4c. Large row counts (`tiles_u16 > sms`): U32Hybrid cuts gate/source/ALU instructions
    //     by 4x vs U8Hybrid (2x vs U16Hybrid) with 100%-coalesced 128B cache-line spills.
    //     When `tiles_u32` slightly exceeds 1 wave (`sms < tiles_u32 <= 1.25 * sms`, e.g.
    //     FastBoolTernary64 with 202 tiles on 188 SMs), try 2 blocks/SM so all tiles complete
    //     in 1 wave without a long tail wave; otherwise use 1 block/SM for max SMEM & L2 fit.
    if (tiles_u32 > sms && tiles_u32 <= sms + (sms >> 2)) {
        GpackLaunchPlan p32_2 = build_hybrid_gpack_plan<uint32_t>(
            GpackMode::U32Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 2u, max_bytes);
        if (p32_2.grid >= tiles_u32) {
            return p32_2;
        }
    }
    {
        GpackLaunchPlan p32 = build_hybrid_gpack_plan<uint32_t>(
            GpackMode::U32Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes);
        if (p32.grid >= std::min<uint32_t>(tiles_u32, half_sms)) {
            return p32;
        }
    }
    {
        GpackLaunchPlan p16 = build_hybrid_gpack_plan<uint16_t>(
            GpackMode::U16Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 1u, max_bytes);
        if (p16.grid >= std::min<uint32_t>(tiles_u16, half_sms)) {
            return p16;
        }
    }
    return build_hybrid_gpack_plan<uint8_t>(
        GpackMode::U8Hybrid, n_t, num_regs, usable_smem, ab_mult, sms, 2u, max_bytes);
}

template <typename PlaneT, bool HYBRID_REGS, bool WRITE_AB>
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
    uint32_t input_u32s)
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

    PlaneT* __restrict__ s_regs = reinterpret_cast<PlaneT*>(
        smem_raw + (WRITE_AB ? (3u * PLANE_BYTES) : PLANE_BYTES));

    const uint32_t cold_regs = (num_regs > smem_regs) ? (num_regs - smem_regs) : 0u;
    PlaneT* __restrict__ g_regs = HYBRID_REGS
        ? (reinterpret_cast<PlaneT*>(d_reg_scratch) + (uint64_t)blockIdx.x * (uint64_t)cold_regs * 32ull)
        : nullptr;

    const uint32_t lane = threadIdx.x; // 0..31
    const uint32_t sink_reg = num_regs - 1u;
    const uint32_t total_tiles = (n_t + ROWS_PER_TILE - 1u) >> SHIFT_TILE;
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

    auto eval_xor = [&](uint32_t src_off, uint32_t len) __attribute__((always_inline)) -> PlaneT {
        uint32_t x = 0u;
        uint32_t k = 0u;
        // Peel 1 element when `src_off` is odd so paired 32-bit loads are strictly 4-byte aligned.
        if (len > 0u && ((src_off & 1u) != 0u)) {
            const uint32_t s0 = (uint32_t)__ldg(d_sources + src_off);
            x ^= (uint32_t)load_reg(s0);
            k = 1u;
        }
        for (; k + 8u <= len; k += 8u) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(d_sources + src_off + k);
            const uint32_t p01 = __ldg(p);
            const uint32_t p23 = __ldg(p + 1u);
            const uint32_t p45 = __ldg(p + 2u);
            const uint32_t p67 = __ldg(p + 3u);
            const uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu);
            const uint32_t v1 = (uint32_t)load_reg(p01 >> 16);
            const uint32_t v2 = (uint32_t)load_reg(p23 & 0xFFFFu);
            const uint32_t v3 = (uint32_t)load_reg(p23 >> 16);
            const uint32_t v4 = (uint32_t)load_reg(p45 & 0xFFFFu);
            const uint32_t v5 = (uint32_t)load_reg(p45 >> 16);
            const uint32_t v6 = (uint32_t)load_reg(p67 & 0xFFFFu);
            const uint32_t v7 = (uint32_t)load_reg(p67 >> 16);
            x ^= (v0 ^ v1) ^ (v2 ^ v3) ^ (v4 ^ v5) ^ (v6 ^ v7);
        }
        for (; k + 4u <= len; k += 4u) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(d_sources + src_off + k);
            const uint32_t p01 = __ldg(p);
            const uint32_t p23 = __ldg(p + 1u);
            const uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu);
            const uint32_t v1 = (uint32_t)load_reg(p01 >> 16);
            const uint32_t v2 = (uint32_t)load_reg(p23 & 0xFFFFu);
            const uint32_t v3 = (uint32_t)load_reg(p23 >> 16);
            x ^= (v0 ^ v1) ^ (v2 ^ v3);
        }
        for (; k + 2u <= len; k += 2u) {
            const uint32_t p01 = __ldg(reinterpret_cast<const uint32_t*>(d_sources + src_off + k));
            const uint32_t v0 = (uint32_t)load_reg(p01 & 0xFFFFu);
            const uint32_t v1 = (uint32_t)load_reg(p01 >> 16);
            x ^= v0 ^ v1;
        }
        if (k < len) {
            const uint32_t s0 = (uint32_t)__ldg(d_sources + src_off + k);
            x ^= (uint32_t)load_reg(s0);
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

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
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

        // 1. Zero non-input registers (or all registers before remapped input scatter)
        //    and transpose 32-row input chunks into bit-sliced `regs[r * 32 + lane]`.
        if (d_in_to_reg != nullptr) {
            for (uint32_t r = 0u; r < smem_regs; ++r) {
                s_regs[(r << 5) | lane] = static_cast<PlaneT>(0);
            }
            if constexpr (HYBRID_REGS) {
                for (uint32_t r = 0u; r < cold_regs; ++r) {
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

        // 2. Evaluate straight-line GateProgram in 128-gate (= 1 F128 word) blocks.
        for (uint32_t word = 0u; word < real_used_words; ++word) {
            const uint32_t w_gate_base = word << 7;
            const uint64_t word_off = (uint64_t)word * (uint64_t)n_t + tile_row_base;
            uint32_t* __restrict__ word_dst_q = reinterpret_cast<uint32_t*>(d_q_slot + word_off);
            uint32_t* __restrict__ word_dst_a = WRITE_AB ? reinterpret_cast<uint32_t*>(d_a_slot + word_off) : nullptr;
            uint32_t* __restrict__ word_dst_b = WRITE_AB ? reinterpret_cast<uint32_t*>(d_b_slot + word_off) : nullptr;

            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t q_gate_base = w_gate_base + (q << 5);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint32_t i = q_gate_base + j;
                    PlaneT z_plane = static_cast<PlaneT>(0);
                    PlaneT a_plane = static_cast<PlaneT>(0);
                    PlaneT b_plane = static_cast<PlaneT>(0);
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
                            z_plane = load_reg(gate_dst);
                            if constexpr (WRITE_AB) {
                                a_plane = z_plane;
                                b_plane = z_plane;
                            }
                        } else if (tag == GPACK_TAG_LINEAR) {
                            const PlaneT x = eval_xor(src_off, len0);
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
                            const PlaneT x = eval_xor(src_off, len0);
                            if (expr0_dst != sink_reg) {
                                store_reg(expr0_dst, x);
                            }
                            const PlaneT y = eval_xor(src_off + len0, len1);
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
                            const PlaneT x = eval_xor(src_off, len0);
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

                // Transpose 32 gates x 32 rows per active 32-row chunk and write quarter `q`
                // directly into L2-hot F128 u32 slots (`[q0, q1, q2, q3]`).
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
                        word_dst_q[dst_idx] = my_z;
                        if constexpr (WRITE_AB) {
                            word_dst_a[dst_idx] = my_a;
                            word_dst_b[dst_idx] = my_b;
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
    uint64_t max_bytes = (512ull << 20))
{
    const GpackLaunchPlan plan = choose_gpu_pack_plan(
        n_t, num_regs, max_smem_optin, sm_count, l2_bytes, write_ab, max_bytes);
    return plan.total_scratch_u32s;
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
    if (!prog.enabled || prog.n_t == 0 || prog.real_used_words == 0) {
        return cudaSuccess;
    }
    const bool write_ab = (d_a_slot != nullptr && d_b_slot != nullptr);
    F128* d_q_slot = d_q + prog.dense_word_start;
    const uint64_t scratch_bytes_avail = global_reg_scratch_u32s * sizeof(uint32_t);
    const GpackLaunchPlan plan = choose_gpu_pack_plan(
        prog.n_t, prog.num_regs, max_smem_optin, sm_count, l2_bytes, write_ab,
        scratch_bytes_avail > 0 ? scratch_bytes_avail : (512ull << 20));

    switch (plan.mode) {
        case GpackMode::U32Smem:
            if (write_ab) {
                gpu_pack_bitslice_warp_kernel<uint32_t, false, true><<<plan.grid, 32, plan.smem_bytes, stream>>>(
                    prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, nullptr,
                    d_q_slot, d_a_slot, d_b_slot,
                    prog.n_t, prog.real_used_words, prog.gates_len,
                    prog.num_regs, plan.smem_regs, prog.input_u32s);
            } else {
                gpu_pack_bitslice_warp_kernel<uint32_t, false, false><<<plan.grid, 32, plan.smem_bytes, stream>>>(
                    prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, nullptr,
                    d_q_slot, nullptr, nullptr,
                    prog.n_t, prog.real_used_words, prog.gates_len,
                    prog.num_regs, plan.smem_regs, prog.input_u32s);
            }
            return cudaGetLastError();

        case GpackMode::U16Smem:
            if (write_ab) {
                gpu_pack_bitslice_warp_kernel<uint16_t, false, true><<<plan.grid, 32, plan.smem_bytes, stream>>>(
                    prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, nullptr,
                    d_q_slot, d_a_slot, d_b_slot,
                    prog.n_t, prog.real_used_words, prog.gates_len,
                    prog.num_regs, plan.smem_regs, prog.input_u32s);
            } else {
                gpu_pack_bitslice_warp_kernel<uint16_t, false, false><<<plan.grid, 32, plan.smem_bytes, stream>>>(
                    prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, nullptr,
                    d_q_slot, nullptr, nullptr,
                    prog.n_t, prog.real_used_words, prog.gates_len,
                    prog.num_regs, plan.smem_regs, prog.input_u32s);
            }
            return cudaGetLastError();

        case GpackMode::U8Smem:
            if (write_ab) {
                gpu_pack_bitslice_warp_kernel<uint8_t, false, true><<<plan.grid, 32, plan.smem_bytes, stream>>>(
                    prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, nullptr,
                    d_q_slot, d_a_slot, d_b_slot,
                    prog.n_t, prog.real_used_words, prog.gates_len,
                    prog.num_regs, plan.smem_regs, prog.input_u32s);
            } else {
                gpu_pack_bitslice_warp_kernel<uint8_t, false, false><<<plan.grid, 32, plan.smem_bytes, stream>>>(
                    prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, nullptr,
                    d_q_slot, nullptr, nullptr,
                    prog.n_t, prog.real_used_words, prog.gates_len,
                    prog.num_regs, plan.smem_regs, prog.input_u32s);
            }
            return cudaGetLastError();

        case GpackMode::U32Hybrid:
        case GpackMode::U16Hybrid:
        case GpackMode::U8Hybrid: {
            if (!d_global_reg_scratch || plan.scratch_u32s_per_warp == 0) {
                return cudaErrorMemoryAllocation;
            }
            const uint32_t max_warps = (uint32_t)(global_reg_scratch_u32s / plan.scratch_u32s_per_warp);
            if (max_warps == 0) {
                return cudaErrorMemoryAllocation;
            }
            const unsigned grid = (plan.grid < max_warps) ? plan.grid : max_warps;
            if (plan.mode == GpackMode::U32Hybrid) {
                if (write_ab) {
                    gpu_pack_bitslice_warp_kernel<uint32_t, true, true><<<grid, 32, plan.smem_bytes, stream>>>(
                        prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, d_global_reg_scratch,
                        d_q_slot, d_a_slot, d_b_slot,
                        prog.n_t, prog.real_used_words, prog.gates_len,
                        prog.num_regs, plan.smem_regs, prog.input_u32s);
                } else {
                    gpu_pack_bitslice_warp_kernel<uint32_t, true, false><<<grid, 32, plan.smem_bytes, stream>>>(
                        prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, d_global_reg_scratch,
                        d_q_slot, nullptr, nullptr,
                        prog.n_t, prog.real_used_words, prog.gates_len,
                        prog.num_regs, plan.smem_regs, prog.input_u32s);
                }
            } else if (plan.mode == GpackMode::U16Hybrid) {
                if (write_ab) {
                    gpu_pack_bitslice_warp_kernel<uint16_t, true, true><<<grid, 32, plan.smem_bytes, stream>>>(
                        prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, d_global_reg_scratch,
                        d_q_slot, d_a_slot, d_b_slot,
                        prog.n_t, prog.real_used_words, prog.gates_len,
                        prog.num_regs, plan.smem_regs, prog.input_u32s);
                } else {
                    gpu_pack_bitslice_warp_kernel<uint16_t, true, false><<<grid, 32, plan.smem_bytes, stream>>>(
                        prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, d_global_reg_scratch,
                        d_q_slot, nullptr, nullptr,
                        prog.n_t, prog.real_used_words, prog.gates_len,
                        prog.num_regs, plan.smem_regs, prog.input_u32s);
                }
            } else {
                if (write_ab) {
                    gpu_pack_bitslice_warp_kernel<uint8_t, true, true><<<grid, 32, plan.smem_bytes, stream>>>(
                        prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, d_global_reg_scratch,
                        d_q_slot, d_a_slot, d_b_slot,
                        prog.n_t, prog.real_used_words, prog.gates_len,
                        prog.num_regs, plan.smem_regs, prog.input_u32s);
                } else {
                    gpu_pack_bitslice_warp_kernel<uint8_t, true, false><<<grid, 32, plan.smem_bytes, stream>>>(
                        prog.d_gates, prog.d_sources, prog.d_in_to_reg, d_inputs, d_global_reg_scratch,
                        d_q_slot, nullptr, nullptr,
                        prog.n_t, prog.real_used_words, prog.gates_len,
                        prog.num_regs, plan.smem_regs, prog.input_u32s);
                }
            }
            return cudaGetLastError();
        }
    }
    return cudaErrorInvalidConfiguration;
}

} // namespace flock_union
