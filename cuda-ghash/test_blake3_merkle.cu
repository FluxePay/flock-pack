// Unit test for cuda-ghash/blake3_merkle.cuh:
//   * Host & device non-root leaf CV (0 B .. 3000 B, including 960 B m=36 leaf)
//   * Non-root parent merge (PARENT flag, no ROOT flag)
//   * Full Merkle tree build (warp-staged 64 B path & general path)
//   * Incremental 4-lane CV streaming (contiguous blocks, lane-major 4-lane,
//     partial <4-lane tail, and zero-lane blocks) bit-identical to full tree
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "blake3_merkle.cuh"

#define CK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static void fill_det_data(std::vector<uint8_t>& out) {
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < out.size(); i++) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        out[i] = (uint8_t)(st >> 32);
    }
}

static bool check_bytes(const char* name, const uint8_t* got, const uint8_t* exp, size_t n) {
    if (memcmp(got, exp, n) == 0) return true;
    fprintf(stderr, "FAIL %s:\n  got: ", name);
    for (size_t i = 0; i < n && i < 32; i++) fprintf(stderr, "%02x", got[i]);
    fprintf(stderr, "\n  exp: ");
    for (size_t i = 0; i < n && i < 32; i++) fprintf(stderr, "%02x", exp[i]);
    fprintf(stderr, "\n");
    return false;
}

static int test_reference_leaves_and_pair() {
    struct LeafVec {
        const char* name;
        std::vector<uint8_t> data;
        uint8_t expected[32];
    };

    auto seq = [](size_t n, int mul, int add) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; i++) v[i] = (uint8_t)((i * (size_t)mul + (size_t)add) & 0xFFu);
        return v;
    };
    auto mod251 = [](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; i++) v[i] = (uint8_t)(i % 251u);
        return v;
    };

    const LeafVec vecs[] = {
        {"leaf_0b", {}, {0xb4,0x68,0x6b,0x3c,0x8d,0x95,0x3f,0x4d,0x18,0x5d,0x51,0xbc,0x9c,0xd7,0xbc,0xe6,0xd9,0x78,0x2d,0x76,0x59,0xf8,0xc0,0x60,0x68,0xd4,0xc3,0xff,0xa6,0xe5,0x68,0x41}},
        {"leaf_1b", {0x42}, {0xeb,0x43,0x7f,0x73,0x48,0x2d,0x05,0xfd,0x05,0x1b,0x27,0xf4,0xbd,0xef,0x04,0x26,0x14,0x0d,0xfe,0xd6,0x8a,0x8e,0xbf,0x1f,0xf6,0x0d,0x33,0xf2,0xe2,0x63,0xe0,0xdc}},
        {"leaf_64b", seq(64, 7, 3), {0xfb,0xe0,0x79,0xc6,0x6d,0x0b,0x1a,0x11,0xa3,0x5d,0x29,0x4d,0xab,0x36,0x13,0x1b,0xa3,0x84,0x3d,0xb2,0xe6,0xa0,0x5a,0xd9,0x77,0xbd,0xc8,0xe6,0x94,0xaf,0x27,0x66}},
        {"leaf_65b", seq(65, 11, 5), {0x61,0x0e,0x7d,0x69,0xa4,0x80,0x32,0x4c,0x02,0xc8,0x3f,0x22,0xf6,0x04,0xbd,0x52,0x73,0xcd,0x6f,0xb3,0x13,0x40,0x55,0x4e,0x9f,0xe1,0x78,0x00,0x07,0x32,0xe3,0xee}},
        {"leaf_960b", seq(960, 173, 19), {0x7f,0x7b,0x01,0xd5,0x8b,0xce,0x28,0x2c,0xc3,0x07,0xa5,0x46,0x00,0xf5,0x03,0x99,0xa7,0xf0,0x5c,0x2d,0xe8,0x86,0x65,0x62,0x9d,0x62,0xef,0x30,0xe9,0xf6,0x0f,0x71}},
        {"leaf_1024b", mod251(1024), {0x5c,0x9e,0x65,0x44,0x11,0xe3,0x93,0xd1,0xf4,0xbe,0xc7,0x10,0xcc,0xd5,0xbc,0x56,0x69,0xab,0x17,0x7d,0x61,0x0a,0x0e,0xb6,0x91,0xfc,0xfe,0xe9,0x2f,0xb4,0xe8,0xb1}},
        {"leaf_1025b", mod251(1025), {0x9b,0x4d,0xec,0x86,0x20,0x4c,0x5f,0xe5,0x33,0xc4,0x56,0xaa,0xf3,0x5d,0xeb,0xfc,0x8c,0xfb,0x7d,0x56,0x9f,0x2f,0x4b,0xe8,0xbf,0x61,0x6d,0xd5,0x14,0x40,0x54,0xc1}},
        {"leaf_2048b", seq(2048, 29, 13), {0xec,0xee,0xa7,0x8a,0x8c,0xf0,0x31,0x05,0xdc,0xde,0xc2,0x42,0xea,0x57,0xd7,0xe5,0xcd,0x47,0x1c,0x94,0x88,0xde,0x69,0x70,0xba,0x5e,0xd4,0xf1,0x99,0xc8,0x2d,0xac}},
        {"leaf_3000b", seq(3000, 1, 0), {0xa2,0x50,0x32,0x26,0x7f,0xb1,0x08,0x4f,0x24,0xca,0x9b,0x97,0xe4,0x1e,0x37,0x53,0xa6,0xcf,0x32,0x33,0x49,0xb5,0xb8,0xe6,0x5a,0xe1,0xf8,0xe2,0x91,0x2d,0xc6,0x12}},
    };

    for (const auto& v : vecs) {
        uint8_t got[32];
        blake3_merkle::hash_leaf_non_root(v.data.empty() ? nullptr : v.data.data(), v.data.size(), got);
        if (!check_bytes(v.name, got, v.expected, 32)) return 1;
    }

    uint8_t l[32], r[32], got_pair[32];
    memset(l, 7, 32);
    memset(r, 9, 32);
    const uint8_t exp_pair[32] = {0xa9,0xc9,0x43,0x49,0xc8,0xad,0xc1,0x63,0xc0,0x27,0x58,0x76,0x8f,0x47,0x41,0x52,0xa8,0xaf,0x39,0x4f,0xd2,0x97,0xf6,0x1c,0x29,0xbb,0x64,0x26,0xa3,0xcb,0x7c,0x03};
    blake3_merkle::hash_pair_non_root(l, r, got_pair);
    if (!check_bytes("pair_7_9", got_pair, exp_pair, 32)) return 1;

    return 0;
}

static int test_gpu_trees() {
    struct TreeVec {
        const char* name;
        uint64_t n_leaves;
        size_t leaf_size;
        uint8_t expected_root[32];
    };
    const TreeVec trees[] = {
        {"tree_16x64", 16, 64, {0x73,0xcb,0x8b,0x0e,0xef,0x6a,0x6f,0xfd,0x12,0x97,0x66,0xdc,0x6b,0x35,0x83,0x43,0x8d,0x8c,0x5a,0x84,0xcd,0x89,0xee,0x18,0x8c,0x29,0x79,0x69,0x7a,0xff,0xa8,0x03}},
        {"tree_32x960", 32, 960, {0xbe,0xaa,0x27,0xa2,0x86,0x34,0x4a,0x08,0xa7,0xf5,0xa5,0x69,0xd1,0x64,0x97,0xa5,0x34,0xd4,0x4c,0x0d,0xf3,0xef,0xeb,0x41,0xce,0x84,0xa7,0x8b,0x33,0xfa,0x22,0x65}},
        {"tree_16x100", 16, 100, {0x3b,0x59,0xf4,0xee,0xfe,0x41,0x35,0xf9,0x3d,0xc2,0x06,0x64,0x2b,0x5f,0x70,0x51,0x86,0xb3,0x34,0x17,0x3d,0xd0,0x41,0x84,0x8b,0x4d,0x79,0x45,0x87,0x70,0x3a,0x5b}},
        {"tree_8x2049", 8, 2049, {0xb2,0xce,0x92,0x93,0x17,0x9a,0x47,0x51,0x85,0x43,0xd8,0x53,0x12,0x74,0xcf,0x01,0x52,0xd4,0x9d,0xa7,0xa3,0x72,0xb2,0x52,0xea,0xd1,0x8d,0xb1,0xa2,0x61,0xb7,0xba}},
    };

    for (const auto& t : trees) {
        std::vector<uint8_t> h_data(t.n_leaves * t.leaf_size);
        fill_det_data(h_data);
        size_t tree_nodes = (size_t)(2 * t.n_leaves - 1);
        std::vector<uint8_t> h_tree(tree_nodes * 32);

        uint8_t *d_data = nullptr, *d_tree = nullptr;
        CK(cudaMalloc(&d_data, h_data.size()));
        CK(cudaMalloc(&d_tree, h_tree.size()));
        CK(cudaMemcpy(d_data, h_data.data(), h_data.size(), cudaMemcpyHostToDevice));

        CK(blake3_merkle::launch_merkle(d_data, d_tree, t.n_leaves, t.leaf_size));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_tree.data(), d_tree, h_tree.size(), cudaMemcpyDeviceToHost));

        const uint8_t* root = h_tree.data() + (tree_nodes - 1) * 32;
        if (!check_bytes(t.name, root, t.expected_root, 32)) {
            cudaFree(d_data);
            cudaFree(d_tree);
            return 1;
        }

        // Also verify every node against host calculation.
        std::vector<uint8_t> host_tree(tree_nodes * 32);
        for (uint64_t i = 0; i < t.n_leaves; i++) {
            blake3_merkle::hash_leaf_non_root(h_data.data() + i * t.leaf_size, t.leaf_size,
                                              host_tree.data() + i * 32);
        }
        uint64_t rs = 0, rl = t.n_leaves;
        while (rl > 1) {
            uint64_t nxt = rl >> 1;
            uint64_t ws = rs + rl;
            for (uint64_t j = 0; j < nxt; j++) {
                blake3_merkle::hash_pair_non_root(
                    host_tree.data() + (rs + 2 * j) * 32,
                    host_tree.data() + (rs + 2 * j + 1) * 32,
                    host_tree.data() + (ws + j) * 32);
            }
            rs += rl;
            rl = nxt;
        }
        if (!check_bytes(t.name, h_tree.data(), host_tree.data(), h_tree.size())) {
            cudaFree(d_data);
            cudaFree(d_tree);
            return 1;
        }

        cudaFree(d_data);
        cudaFree(d_tree);
    }
    return 0;
}

static int test_streaming_4lane_absorb() {
    // Sweep both full 60-lane (960 B) and partial-tail + zero-tail (t=37, live=18)
    struct Case { int t; int live; uint64_t n_leaves; };
    const Case cases[] = {
        {60, 60, 32},
        {37, 18, 32},
        {4, 4, 16},
        {3, 3, 16},
    };

    for (const auto& cs : cases) {
        size_t leaf_bytes = (size_t)cs.t * 16;
        std::vector<uint8_t> h_full(cs.n_leaves * leaf_bytes, 0);
        {
            std::vector<uint8_t> raw(cs.n_leaves * (size_t)cs.live * 16);
            fill_det_data(raw);
            for (uint64_t i = 0; i < cs.n_leaves; i++) {
                memcpy(h_full.data() + i * leaf_bytes,
                       raw.data() + i * (size_t)cs.live * 16,
                       (size_t)cs.live * 16);
            }
        }

        size_t tree_bytes = (size_t)(2 * cs.n_leaves - 1) * 32;
        uint8_t *d_full = nullptr, *d_tree_ref = nullptr, *d_tree_contig = nullptr, *d_tree_lane = nullptr;
        CK(cudaMalloc(&d_full, h_full.size()));
        CK(cudaMalloc(&d_tree_ref, tree_bytes));
        CK(cudaMalloc(&d_tree_contig, tree_bytes));
        CK(cudaMalloc(&d_tree_lane, tree_bytes));
        CK(cudaMemcpy(d_full, h_full.data(), h_full.size(), cudaMemcpyHostToDevice));

        CK(blake3_merkle::launch_merkle(d_full, d_tree_ref, cs.n_leaves, leaf_bytes));

        // Path A: contiguous blocks + zero blocks.
        CK(blake3_merkle::launch_init_cvs(reinterpret_cast<uint32_t*>(d_tree_contig), cs.n_leaves));
        int n_batches = (cs.t + 3) / 4;
        for (int b = 0; b < n_batches; b++) {
            int l0 = b * 4;
            int l1 = (l0 + 4 < cs.t) ? (l0 + 4) : cs.t;
            uint32_t valid_bytes = (uint32_t)((l1 - l0) * 16);
            bool is_first = (b == 0);
            bool is_last = (b + 1 == n_batches);
            if (l0 >= cs.live) {
                CK(blake3_merkle::launch_absorb_zero_blocks(
                    valid_bytes, is_first, is_last,
                    reinterpret_cast<uint32_t*>(d_tree_contig), cs.n_leaves));
            } else {
                std::vector<uint8_t> h_batch(cs.n_leaves * valid_bytes);
                for (uint64_t i = 0; i < cs.n_leaves; i++) {
                    memcpy(h_batch.data() + i * valid_bytes,
                           h_full.data() + i * leaf_bytes + (size_t)l0 * 16,
                           valid_bytes);
                }
                uint8_t* d_batch = nullptr;
                CK(cudaMalloc(&d_batch, h_batch.size()));
                CK(cudaMemcpy(d_batch, h_batch.data(), h_batch.size(), cudaMemcpyHostToDevice));
                CK(blake3_merkle::launch_absorb_contiguous_blocks(
                    d_batch, valid_bytes, is_first, is_last,
                    reinterpret_cast<uint32_t*>(d_tree_contig), cs.n_leaves));
                CK(cudaDeviceSynchronize());
                cudaFree(d_batch);
            }
        }
        CK(blake3_merkle::launch_merkle_from_leaves(d_tree_contig, cs.n_leaves));

        // Path B: lane-major 4-lane absorb.
        CK(blake3_merkle::launch_init_cvs(reinterpret_cast<uint32_t*>(d_tree_lane), cs.n_leaves));
        for (int b = 0; b < n_batches; b++) {
            int l0 = b * 4;
            int l1 = (l0 + 4 < cs.t) ? (l0 + 4) : cs.t;
            int active = l1 - l0;
            bool is_first = (b == 0);
            bool is_last = (b + 1 == n_batches);
            uint8_t* d_lanes[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int k = 0; k < active; k++) {
                std::vector<uint8_t> h_lane(cs.n_leaves * 16);
                for (uint64_t i = 0; i < cs.n_leaves; i++) {
                    memcpy(h_lane.data() + i * 16,
                           h_full.data() + i * leaf_bytes + (size_t)(l0 + k) * 16, 16);
                }
                CK(cudaMalloc(&d_lanes[k], h_lane.size()));
                CK(cudaMemcpy(d_lanes[k], h_lane.data(), h_lane.size(), cudaMemcpyHostToDevice));
            }
            CK(blake3_merkle::launch_absorb_lane_major_4(
                d_lanes[0], d_lanes[1], d_lanes[2], d_lanes[3],
                active, is_first, is_last,
                reinterpret_cast<uint32_t*>(d_tree_lane), cs.n_leaves));
            CK(cudaDeviceSynchronize());
            for (int k = 0; k < active; k++) cudaFree(d_lanes[k]);
        }
        CK(blake3_merkle::launch_merkle_from_leaves(d_tree_lane, cs.n_leaves));
        CK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_ref(tree_bytes), h_contig(tree_bytes), h_lane_tree(tree_bytes);
        CK(cudaMemcpy(h_ref.data(), d_tree_ref, tree_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_contig.data(), d_tree_contig, tree_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_lane_tree.data(), d_tree_lane, tree_bytes, cudaMemcpyDeviceToHost));

        cudaFree(d_full);
        cudaFree(d_tree_ref);
        cudaFree(d_tree_contig);
        cudaFree(d_tree_lane);

        if (!check_bytes("streaming_contig_vs_full", h_contig.data(), h_ref.data(), tree_bytes)) return 1;
        if (!check_bytes("streaming_lane4_vs_full", h_lane_tree.data(), h_ref.data(), tree_bytes)) return 1;
    }
    return 0;
}

int main() {
    if (test_reference_leaves_and_pair() != 0) return 1;
    if (test_gpu_trees() != 0) return 1;
    if (test_streaming_4lane_absorb() != 0) return 1;
    printf("PASS test_blake3_merkle (all non-root leaf, pair, tree, and 4-lane streaming checks)\n");
    return 0;
}
