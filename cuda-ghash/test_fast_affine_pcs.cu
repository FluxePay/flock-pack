// Self-checking CUDA test for Milestone M2 (FastAffine PCS):
//   1. FastAffine additive NTT vs direct novel-basis polynomial evaluation
//   2. 4-lane streaming BLAKE3 Merkle commitment vs full-materialized commitment
//   3. Pruned L0 query recomputation vs full-codeword row extraction + lane stats
//   4. Recursive L1..L4 prove_affine_l0 (m=24, m=26, m=29, m=33 5-level L0..L4)
//      with streaming == materialized bit-identity, PoW verification, and tamper rejection
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fast_affine_pcs.cuh"
#include "fast_affine_ntt.cuh"
#include "blake3_challenger.hpp"

using namespace fast_affine;

#define TCK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static std::vector<F128> gen_det_f128(size_t n, uint64_t seed) {
    std::vector<F128> out(n);
    uint64_t s = seed ^ 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t lo = s;
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t hi = s;
        out[i] = F128{lo, hi};
    }
    return out;
}

static bool eq_proofs(const FastAffineProof& a, const FastAffineProof& b) {
    if (a.initial_cap != b.initial_cap) return false;
    if (a.recursive_caps != b.recursive_caps) return false;
    if (a.openings.size() != b.openings.size()) return false;
    for (size_t i = 0; i < a.openings.size(); i++) {
        const auto& oa = a.openings[i];
        const auto& ob = b.openings[i];
        if (oa.num_rows != ob.num_rows || oa.row_len != ob.row_len) return false;
        if (oa.merkle_proof_flat != ob.merkle_proof_flat) return false;
        if (oa.opened_rows_flat.size() != ob.opened_rows_flat.size()) return false;
        for (size_t j = 0; j < oa.opened_rows_flat.size(); j++) {
            if (!f128_eq(oa.opened_rows_flat[j], ob.opened_rows_flat[j])) return false;
        }
    }
    if (a.grids.size() != b.grids.size()) return false;
    for (size_t i = 0; i < a.grids.size(); i++) {
        for (int k = 0; k < 5; k++) {
            if (!f128_eq(a.grids[i][k], b.grids[i][k])) return false;
        }
    }
    if (a.overflows.size() != b.overflows.size()) return false;
    for (size_t i = 0; i < a.overflows.size(); i++) {
        if (a.overflows[i].size() != b.overflows[i].size()) return false;
        for (size_t j = 0; j < a.overflows[i].size(); j++) {
            if (!f128_eq(a.overflows[i][j], b.overflows[i][j])) return false;
        }
    }
    if (a.yr.size() != b.yr.size()) return false;
    for (size_t i = 0; i < a.yr.size(); i++) {
        if (!f128_eq(a.yr[i], b.yr[i])) return false;
    }
    if (a.ood_values.size() != b.ood_values.size()) return false;
    for (size_t i = 0; i < a.ood_values.size(); i++) {
        if (!f128_eq(a.ood_values[i], b.ood_values[i])) return false;
    }
    if (a.fold_grinding_nonces != b.fold_grinding_nonces) return false;
    if (a.claim_batch_grinding_nonces != b.claim_batch_grinding_nonces) return false;
    if (a.consistency_batch_grinding_nonces != b.consistency_batch_grinding_nonces) return false;
    if (a.grinding_nonces != b.grinding_nonces) return false;
    return true;
}

// 1. FastAffine additive NTT vs direct novel-basis polynomial evaluation + X*g check.
static int test_ntt_vs_direct_poly() {
    {
        auto xs = gen_det_f128(64, 0xABCD1234ull);
        for (size_t i = 0; i + 1 < xs.size(); i++) {
            F128 got = fa_mul_host(xs[i], xs[i + 1]);
            F128 ref = f128_mul_hd(xs[i], xs[i + 1]);
            if (!f128_eq(got, ref)) {
                fprintf(stderr, "FAIL fa_mul_host != f128_mul_hd at i=%zu\n", i);
                return 1;
            }
        }
        auto p12 = carry_products_host(12);
        auto p32 = carry_products_host(32);
        for (size_t i = 0; i <= 12; i++) {
            if (!f128_eq(p12[i], p32[i])) {
                fprintf(stderr, "FAIL carry_products prefix mismatch at i=%zu\n", i);
                return 1;
            }
        }
    }
    struct Case { uint32_t log_dim; uint32_t rate; uint32_t lanes; uint32_t live; };
    const Case cases[] = {
        {4, 1, 4, 4},
        {8, 2, 11, 7},
        {11, 1, 60, 46},
    };
    for (const auto& cs : cases) {
        uint64_t D = 1ull << cs.log_dim;
        uint64_t N = 1ull << (cs.log_dim + cs.rate);
        std::vector<F128> h_q((size_t)cs.lanes * D, f128_zero());
        auto raw = gen_det_f128((size_t)cs.live * D, 0x1001ull + cs.log_dim);
        memcpy(h_q.data(), raw.data(), raw.size() * sizeof(F128));

        F128* d_q = nullptr;
        F128* d_cw = nullptr;
        uint8_t* d_tree = nullptr;
        TCK(cudaMalloc(&d_q, h_q.size() * sizeof(F128)));
        TCK(cudaMalloc(&d_cw, (size_t)N * cs.lanes * sizeof(F128)));
        TCK(cudaMalloc(&d_tree, (size_t)(2 * N - 1) * 32));
        TCK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(F128), cudaMemcpyHostToDevice));

        FastAffineL0CommitResult res;
        int rc = commit_lane_major_materialized(
            d_q, cs.log_dim, cs.rate, cs.lanes, 2, d_cw, d_tree, res);
        if (rc != 0) {
            fprintf(stderr, "FAIL test_ntt commit rc=%d\n", rc);
            return 1;
        }
        std::vector<F128> h_cw((size_t)N * cs.lanes);
        TCK(cudaMemcpy(h_cw.data(), d_cw, h_cw.size() * sizeof(F128), cudaMemcpyDeviceToHost));

        cudaFree(d_q);
        cudaFree(d_cw);
        cudaFree(d_tree);

        // Spot-check codeword positions against direct novel-basis evaluation.
        for (uint64_t s = 0; s < 16; s++) {
            uint64_t pos = (s * 131 + 7) % N;
            std::vector<F128> nb = novel_basis_evals_host(F128{pos, 0ull}, (size_t)D);
            for (uint32_t l = 0; l < cs.lanes; l++) {
                F128 want = f128_zero();
                for (uint64_t col = 0; col < D; col++) {
                    want = f128_add_hd(want, fa_mul_host(h_q[(size_t)l * D + col], nb[col]));
                }
                F128 got = h_cw[(size_t)pos * cs.lanes + l];
                if (!f128_eq(got, want)) {
                    fprintf(stderr, "FAIL ntt vs direct poly: log_dim=%u pos=%llu lane=%u\n",
                            cs.log_dim, (unsigned long long)pos, l);
                    return 1;
                }
            }
        }
    }

    // Verify carry_products / t_at matches x * poly(x) in novel basis.
    {
        uint32_t c = 6;
        size_t len = (size_t)1 << c;
        auto p = carry_products_host(c + 2);
        auto g = gen_det_f128(len, 0xCAFEBABEull);
        std::vector<F128> tg(len + 1);
        for (size_t m = 0; m <= len; m++) {
            tg[m] = t_at_host([&](size_t j) { return g[j]; }, len, m, p);
        }
        for (uint64_t pos = 0; pos < 64; pos++) {
            F128 x{pos, 0ull};
            auto nb = novel_basis_evals_host(x, len + 1);
            F128 eg = f128_zero(), etg = f128_zero();
            for (size_t i = 0; i < len; i++) eg = f128_add_hd(eg, fa_mul_host(g[i], nb[i]));
            for (size_t i = 0; i <= len; i++) etg = f128_add_hd(etg, fa_mul_host(tg[i], nb[i]));
            if (!f128_eq(etg, fa_mul_host(x, eg))) {
                fprintf(stderr, "FAIL T*g(x) != x*g(x) at pos=%llu\n", (unsigned long long)pos);
                return 1;
            }
        }
    }
    printf("PASS [1/4] FastAffine additive NTT & novel-basis polynomial evaluation\n");
    return 0;
}

// 2. 4-lane streaming Merkle commitment vs full-materialized commitment.
static int test_streaming_commit_vs_materialized() {
    struct Case { uint32_t log_dim; uint32_t rate; uint32_t lanes; uint32_t live; uint32_t cap_depth; };
    const Case cases[] = {
        {6, 2, 3, 2, 2},
        {11, 1, 60, 60, 7},  // m=24 full 60 lanes (15 batches)
        {11, 1, 60, 43, 7},  // m=24 partial batch + zero tail batches
        {11, 1, 64, 64, 7},  // m=24 full 64 lanes
        {15, 1, 60, 58, 7},  // multi-lane m=28/29-scale (960 B leaves, 2^16 leaves)
    };
    for (const auto& cs : cases) {
        uint64_t D = 1ull << cs.log_dim;
        uint64_t N = 1ull << (cs.log_dim + cs.rate);
        std::vector<F128> h_q((size_t)cs.lanes * D, f128_zero());
        auto raw = gen_det_f128((size_t)cs.live * D, 0x2002ull + cs.log_dim + cs.live);
        memcpy(h_q.data(), raw.data(), raw.size() * sizeof(F128));

        size_t tree_bytes = (size_t)(2 * N - 1) * 32ull;
        F128* d_q = nullptr;
        F128* d_cw = nullptr;
        uint8_t *d_tree_stream = nullptr, *d_tree_mat = nullptr;
        TCK(cudaMalloc(&d_q, h_q.size() * sizeof(F128)));
        TCK(cudaMalloc(&d_cw, (size_t)N * cs.lanes * sizeof(F128)));
        TCK(cudaMalloc(&d_tree_stream, tree_bytes));
        TCK(cudaMalloc(&d_tree_mat, tree_bytes));
        TCK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(F128), cudaMemcpyHostToDevice));

        FastAffineL0CommitResult res_s, res_m;
        int rc1 = commit_lane_major_streaming(
            d_q, cs.log_dim, cs.rate, cs.lanes, cs.cap_depth, d_tree_stream, res_s);
        int rc2 = commit_lane_major_materialized(
            d_q, cs.log_dim, cs.rate, cs.lanes, cs.cap_depth, d_cw, d_tree_mat, res_m);
        if (rc1 != 0 || rc2 != 0) {
            fprintf(stderr, "FAIL commit rc1=%d rc2=%d\n", rc1, rc2);
            return 1;
        }
        if (res_s.initial_cap != res_m.initial_cap || res_s.live_lanes != res_m.live_lanes) {
            fprintf(stderr, "FAIL cap/live mismatch log_dim=%u\n", cs.log_dim);
            return 1;
        }
        std::vector<uint8_t> ts(tree_bytes), tm(tree_bytes);
        TCK(cudaMemcpy(ts.data(), d_tree_stream, tree_bytes, cudaMemcpyDeviceToHost));
        TCK(cudaMemcpy(tm.data(), d_tree_mat, tree_bytes, cudaMemcpyDeviceToHost));
        if (memcmp(ts.data(), tm.data(), tree_bytes) != 0) {
            fprintf(stderr, "FAIL full Merkle tree mismatch log_dim=%u lanes=%u live=%u\n",
                    cs.log_dim, cs.lanes, cs.live);
            return 1;
        }

        cudaFree(d_q);
        cudaFree(d_cw);
        cudaFree(d_tree_stream);
        cudaFree(d_tree_mat);
    }
    printf("PASS [2/4] 4-lane streaming BLAKE3 Merkle commit == full materialized commit\n");
    return 0;
}

// 3. Pruned query recomputation vs full-codeword row extraction + GPU lane statistics.
static int test_pruned_queries_and_lane_stats() {
    struct Case { uint32_t log_dim; uint32_t rate; uint32_t lanes; uint32_t live; };
    const Case cases[] = {
        {5, 1, 8, 5},    // small c0 <= 8
        {11, 1, 60, 43}, // m=24 (top-8 + 1 bottom pass)
        {16, 1, 60, 58}, // m=29 multi-lane (top-8 + 2 bottom passes)
    };
    for (const auto& cs : cases) {
        uint64_t D = 1ull << cs.log_dim;
        uint64_t N = 1ull << (cs.log_dim + cs.rate);
        std::vector<F128> h_q((size_t)cs.lanes * D, f128_zero());
        auto raw = gen_det_f128((size_t)cs.live * D, 0x3003ull + cs.log_dim);
        memcpy(h_q.data(), raw.data(), raw.size() * sizeof(F128));

        F128* d_q = nullptr;
        F128* d_cw = nullptr;
        uint8_t* d_tree = nullptr;
        TCK(cudaMalloc(&d_q, h_q.size() * sizeof(F128)));
        TCK(cudaMalloc(&d_cw, (size_t)N * cs.lanes * sizeof(F128)));
        TCK(cudaMalloc(&d_tree, (size_t)(2 * N - 1) * 32));
        TCK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(F128), cudaMemcpyHostToDevice));

        FastAffineL0CommitResult res;
        if (commit_lane_major_materialized(d_q, cs.log_dim, cs.rate, cs.lanes, 2, d_cw, d_tree, res) != 0) {
            return 1;
        }

        // Include out-of-order and duplicate query positions.
        std::vector<uint64_t> queries(37);
        for (size_t i = 0; i < queries.size(); i++) {
            queries[i] = (i == 19) ? queries[3] : ((i * 7919ull + 13ull) % N);
        }

        std::vector<F128> rows_pruned, rows_mat;
        if (eval_positions_from_lane_major_device(
                d_q, cs.log_dim, cs.rate, cs.lanes, 0,
                queries.data(), queries.size(), rows_pruned) != 0) {
            fprintf(stderr, "FAIL eval_positions_from_lane_major_device log_dim=%u\n", cs.log_dim);
            return 1;
        }
        if (gather_codeword_rows_device(
                d_cw, cs.lanes, queries.data(), queries.size(), rows_mat) != 0) {
            return 1;
        }
        if (rows_pruned.size() != rows_mat.size()) return 1;
        for (size_t i = 0; i < rows_pruned.size(); i++) {
            if (!f128_eq(rows_pruned[i], rows_mat[i])) {
                fprintf(stderr, "FAIL pruned query row mismatch log_dim=%u idx=%zu\n", cs.log_dim, i);
                return 1;
            }
        }

        // Also verify compute_lane_statistics_device vs host shifted_eq_functionals_host.
        if (cs.log_dim <= 12) {
            uint32_t max_s = 6;
            auto col_pt = gen_det_f128(cs.log_dim, 0x4444ull);
            std::vector<F128> gpu_stats;
            if (compute_lane_statistics_device(
                    d_q, cs.log_dim, cs.lanes, cs.live, col_pt.data(), max_s, gpu_stats) != 0) {
                fprintf(stderr, "FAIL compute_lane_statistics_device\n");
                return 1;
            }
            auto p = carry_products_host(cs.log_dim + max_s + 2);
            for (uint32_t l = 0; l < cs.lanes; l++) {
                auto want = shifted_eq_functionals_host(
                    h_q.data() + (size_t)l * D, cs.log_dim, col_pt.data(), max_s, p);
                for (uint32_t s = 0; s <= max_s; s++) {
                    if (!f128_eq(gpu_stats[(size_t)l * (max_s + 1) + s], want[s])) {
                        fprintf(stderr, "FAIL lane stats mismatch log_dim=%u lane=%u s=%u\n",
                                cs.log_dim, l, s);
                        return 1;
                    }
                }
            }
        }

        cudaFree(d_q);
        cudaFree(d_cw);
        cudaFree(d_tree);
    }
    printf("PASS [3/4] Pruned L0 query recomputation & GPU lane statistics\n");
    return 0;
}

// 4. End-to-end recursive prove_affine_l0 + verify_affine_l0_host + tamper + bincode.
static int run_end_to_end_case(uint32_t m, uint32_t initial_k, uint32_t num_lanes, uint32_t live, bool check_materialized_parity) {
    FlockPcsConfig cfg{};
    if (!make_fast_affine_pcs_config(m, initial_k, num_lanes, cfg, FLOCK_PROFILE_FAST_AFFINE)) {
        fprintf(stderr, "FAIL make_fast_affine_pcs_config(m=%u, k=%u)\n", m, initial_k);
        return 1;
    }

    uint32_t c0 = cfg.initial_log_msg_cols;
    uint32_t log_n = initial_k + c0;
    uint64_t D = 1ull << c0;
    uint64_t N0 = 1ull << (c0 + cfg.log_inv_rates[0]);
    uint32_t cap_depth_0 = blake3_ch::stratified_cap_depth(
        std::vector<uint32_t>(cfg.stratified[0].summand_depths,
                              cfg.stratified[0].summand_depths + cfg.stratified[0].num_summands));

    std::vector<F128> h_q((size_t)num_lanes * D, f128_zero());
    auto raw = gen_det_f128((size_t)live * D, 0x5000ull + m);
    memcpy(h_q.data(), raw.data(), raw.size() * sizeof(F128));

    auto point = gen_det_f128(log_n, 0x7000ull + m);
    F128 gamma = F128{0x123456789abcdef0ull, 0x0fedcba987654321ull};

    // Compute exact target = gamma * <q, eq(point)> on host via split eq factors.
    std::vector<F128> eq_col = build_eq_table_host(point.data(), c0);
    std::vector<F128> eq_row = build_eq_table_host(point.data() + c0, initial_k);
    std::vector<F128> seeded_stats(num_lanes, f128_zero());
    F128 target = f128_zero();
    for (uint32_t l = 0; l < live; l++) {
        F128 dot = f128_zero();
        const F128* ql = h_q.data() + (size_t)l * D;
        for (uint64_t col = 0; col < D; col++) {
            dot = f128_add_hd(dot, fa_mul_host(ql[col], eq_col[col]));
        }
        seeded_stats[l] = dot;
        target = f128_add_hd(target, fa_mul_host(dot, eq_row[l]));
    }
    target = fa_mul_host(target, gamma);

    F128* d_q = nullptr;
    uint8_t* d_tree = nullptr;
    TCK(cudaMalloc(&d_q, h_q.size() * sizeof(F128)));
    TCK(cudaMalloc(&d_tree, (size_t)(2 * N0 - 1) * 32ull));
    TCK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(F128), cudaMemcpyHostToDevice));

    FastAffineL0CommitResult commit_res;
    if (commit_lane_major_streaming(
            d_q, c0, cfg.log_inv_rates[0], num_lanes, cap_depth_0, d_tree, commit_res) != 0) {
        fprintf(stderr, "FAIL streaming commit m=%u\n", m);
        return 1;
    }

    FastAffineProof proof_stream;
    FastAffinePowState pow_state;
    Blake3Challenger ch_p("fast-affine-test");
    if (prove_affine_l0(
            cfg, ch_p, d_q, d_tree, point.data(), gamma, target,
            seeded_stats.data(), proof_stream, {}, &pow_state) != 0) {
        fprintf(stderr, "FAIL prove_affine_l0 streaming m=%u\n", m);
        return 1;
    }

    Blake3Challenger ch_v("fast-affine-test");
    if (!verify_affine_l0_host(cfg, proof_stream, point.data(), gamma, target, commit_res.initial_cap, ch_v)) {
        fprintf(stderr, "FAIL verify_affine_l0_host m=%u\n", m);
        return 1;
    }

    // Verify bincode serialization helpers produce consistent sizes.
    std::vector<uint8_t> bincode_open, bincode_comm;
    serialize_batch_opening_proof_from_affine(proof_stream, bincode_open);
    serialize_pcs_commitment(cfg, commit_res.initial_cap, bincode_comm);
    size_t opt_lanes_bytes = (num_lanes == 0 || num_lanes == (1u << initial_k)) ? 1u : 9u;
    size_t expected_comm_bytes = 8 + commit_res.initial_cap.size() + 24 + 4 + opt_lanes_bytes + 4;
    if (bincode_open.size() < 256 || bincode_comm.size() != expected_comm_bytes) {
        fprintf(stderr, "FAIL bincode serialization size m=%u (got=%zu exp=%zu)\n",
                m, bincode_comm.size(), expected_comm_bytes);
        return 1;
    }

    // Check materialized parity when requested.
    if (check_materialized_parity) {
        F128* d_cw = nullptr;
        uint8_t* d_tree_mat = nullptr;
        TCK(cudaMalloc(&d_cw, (size_t)N0 * num_lanes * sizeof(F128)));
        TCK(cudaMalloc(&d_tree_mat, (size_t)(2 * N0 - 1) * 32ull));
        FastAffineL0CommitResult mat_res;
        if (commit_lane_major_materialized(
                d_q, c0, cfg.log_inv_rates[0], num_lanes, cap_depth_0, d_cw, d_tree_mat, mat_res) != 0) {
            return 1;
        }
        FastAffineProof proof_mat;
        Blake3Challenger ch_pm("fast-affine-test");
        if (prove_affine_l0(
                cfg, ch_pm, d_q, d_tree_mat, point.data(), gamma, target,
                nullptr, proof_mat, {}, &pow_state, 0, d_cw) != 0) {
            fprintf(stderr, "FAIL prove_affine_l0 materialized m=%u\n", m);
            return 1;
        }
        if (!eq_proofs(proof_stream, proof_mat)) {
            fprintf(stderr, "FAIL streaming vs materialized proof parity m=%u\n", m);
            return 1;
        }
        cudaFree(d_cw);
        cudaFree(d_tree_mat);
    }

    // Tamper checks (must reject).
    {
        Blake3Challenger ch_bad("fast-affine-test");
        if (verify_affine_l0_host(cfg, proof_stream, point.data(), gamma,
                                  f128_add_hd(target, f128_one()), commit_res.initial_cap, ch_bad)) {
            fprintf(stderr, "FAIL tamper target accepted m=%u\n", m);
            return 1;
        }
    }
    {
        FastAffineProof bad = proof_stream;
        bad.grids[0][0] = f128_add_hd(bad.grids[0][0], f128_one());
        Blake3Challenger ch_bad("fast-affine-test");
        if (verify_affine_l0_host(cfg, bad, point.data(), gamma, target, commit_res.initial_cap, ch_bad)) {
            fprintf(stderr, "FAIL tamper grid accepted m=%u\n", m);
            return 1;
        }
    }
    {
        FastAffineProof bad = proof_stream;
        bad.overflows[0][0] = f128_add_hd(bad.overflows[0][0], f128_one());
        Blake3Challenger ch_bad("fast-affine-test");
        if (verify_affine_l0_host(cfg, bad, point.data(), gamma, target, commit_res.initial_cap, ch_bad)) {
            fprintf(stderr, "FAIL tamper overflow accepted m=%u\n", m);
            return 1;
        }
    }
    {
        FastAffineProof bad = proof_stream;
        bad.yr[0] = f128_add_hd(bad.yr[0], f128_one());
        Blake3Challenger ch_bad("fast-affine-test");
        if (verify_affine_l0_host(cfg, bad, point.data(), gamma, target, commit_res.initial_cap, ch_bad)) {
            fprintf(stderr, "FAIL tamper yr accepted m=%u\n", m);
            return 1;
        }
    }
    {
        FastAffineProof bad = proof_stream;
        bad.openings[0].opened_rows_flat[0] = f128_add_hd(bad.openings[0].opened_rows_flat[0], f128_one());
        Blake3Challenger ch_bad("fast-affine-test");
        if (verify_affine_l0_host(cfg, bad, point.data(), gamma, target, commit_res.initial_cap, ch_bad)) {
            fprintf(stderr, "FAIL tamper opened_row accepted m=%u\n", m);
            return 1;
        }
    }

    pow_state.free();
    cudaFree(d_q);
    cudaFree(d_tree);
    printf("PASS [4/4] prove_affine_l0 + verify (m=%u, levels=%u, lanes=%u/%u, open=%zu B)\n",
           m, cfg.num_levels, live, num_lanes, bincode_open.size());
    return 0;
}

int main() {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    };
    auto t_all = clk::now();

    auto t0 = clk::now();
    if (test_ntt_vs_direct_poly() != 0) return 1;
    printf("  [time 1/4: %.1f ms]\n", ms_since(t0));

    t0 = clk::now();
    if (test_streaming_commit_vs_materialized() != 0) return 1;
    printf("  [time 2/4: %.1f ms]\n", ms_since(t0));

    t0 = clk::now();
    if (test_pruned_queries_and_lane_stats() != 0) return 1;
    printf("  [time 3/4: %.1f ms]\n", ms_since(t0));

    // m=24 (2 levels L0..L1, 46 lanes), m=26 (3 levels L0..L2, 60 lanes),
    // m=29 (4 levels L0..L3, 29 lanes), m=33 (5 levels L0..L4, 60 lanes — same
    // 5-level rates &[1,3,5,7,9] and (4,c) shapes as m=36!).
    t0 = clk::now();
    if (run_end_to_end_case(24, 6, 46, 41, true) != 0) return 1;
    printf("  [time 4/4 m=24: %.1f ms]\n", ms_since(t0));

    t0 = clk::now();
    if (run_end_to_end_case(26, 6, 60, 52, true) != 0) return 1;
    printf("  [time 4/4 m=26: %.1f ms]\n", ms_since(t0));

    t0 = clk::now();
    if (run_end_to_end_case(29, 5, 29, 25, true) != 0) return 1;
    printf("  [time 4/4 m=29: %.1f ms]\n", ms_since(t0));

    t0 = clk::now();
    if (run_end_to_end_case(33, 6, 60, 56, false) != 0) return 1;
    printf("  [time 4/4 m=33: %.1f ms]\n", ms_since(t0));

    printf("ALL FAST_AFFINE_PCS TESTS PASSED (total %.1f ms)\n", ms_since(t_all));
    return 0;
}
