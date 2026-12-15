// Unit test for cuda-ghash/blake3_challenger.hpp and cuda-ghash/blake3_pow.cuh:
//   * FsChallenger (FsState::Blake3) framing, XOF squeeze, fork/merge_child
//   * GPU BLAKE3 PoW leading-zero-bits grind (bits = 0, 6, 12, 14)
//   * GPU BLAKE3 PoW below-target grind (product_gkr fingerprint target)
//   * Smallest satisfying nonce invariance & verify_pow rejection on tampered nonces
//   * Stratified query schedule (244 queries @ log_block_len=24, m=36 L0)
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "blake3_challenger.hpp"
#include "blake3_pow.cuh"

using blake3_ch::ChF128;
using blake3_ch::ChF256;

#define CK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static bool eq_f128(ChF128 a, uint64_t lo, uint64_t hi) {
    return a.lo == lo && a.hi == hi;
}

int main() {
    // 1. Transcript framing, XOF squeeze, fork & merge_child exact vector parity.
    Blake3Challenger ch("ordinary-bn254-groth16");
    ch.observe_label("flock-mixed-v1");
    const uint8_t root_bytes[32] = {
        0xa9,0xc9,0x43,0x49,0xc8,0xad,0xc1,0x63,0xc0,0x27,0x58,0x76,0x8f,0x47,0x41,0x52,
        0xa8,0xaf,0x39,0x4f,0xd2,0x97,0xf6,0x1c,0x29,0xbb,0x64,0x26,0xa3,0xcb,0x7c,0x03
    };
    ch.observe_bytes(root_bytes, 32);
    ch.observe_f128(ChF128{0x1234ull, 0x5678ull});
    ChF128 sl[2] = {{1ull, 2ull}, {3ull, 4ull}};
    ch.observe_f128_slice(sl, 2);
    ch.observe_f256(ChF256{{5ull, 6ull}, {7ull, 8ull}});

    ChF128 s0 = ch.sample_f128();
    if (!eq_f128(s0, 0x5abdc8827760bba0ull, 0x59df9bf2f0265eb4ull)) {
        fprintf(stderr, "FAIL s0: got (%llx,%llx)\n",
                (unsigned long long)s0.lo, (unsigned long long)s0.hi);
        return 1;
    }

    ChF128 sv[5];
    ch.sample_f128_vec(sv, 5);
    const uint64_t exp_sv[5][2] = {
        {0x52f57cfe42f16c6cull, 0x8a0f202ac9d2013cull},
        {0xbbfc088d3bef870bull, 0x99a9986c0b9d5b3bull},
        {0xba3e7e2d6a37173full, 0xdac25bddc854cd76ull},
        {0xe0160157ee64f6a0ull, 0xe5443fed16a1d486ull},
        {0x3e8f97dc59a1a811ull, 0x54ea97bb1edba662ull},
    };
    for (int i = 0; i < 5; i++) {
        if (!eq_f128(sv[i], exp_sv[i][0], exp_sv[i][1])) {
            fprintf(stderr, "FAIL sv[%d]: got (%llx,%llx)\n", i,
                    (unsigned long long)sv[i].lo, (unsigned long long)sv[i].hi);
            return 1;
        }
    }

    Blake3Challenger child = ch.fork("flock-par-wiring-v1");
    child.observe_f128(ChF128{0xAAull, 0xBBull});
    ChF128 cs = child.sample_f128();
    if (!eq_f128(cs, 0xb699d51fc7bf5c68ull, 0xb1e3bc1c7c99525eull)) {
        fprintf(stderr, "FAIL child sample\n");
        return 1;
    }
    ch.merge_child(child);
    ChF128 after_merge = ch.sample_f128();
    if (!eq_f128(after_merge, 0xfc137ce0b1a35f4eull, 0x7c3926465aeba84full)) {
        fprintf(stderr, "FAIL after_merge: got (%llx,%llx)\n",
                (unsigned long long)after_merge.lo, (unsigned long long)after_merge.hi);
        return 1;
    }

    // Verify scalar vs length-1 slice separation and sample vs sample_vec(1) separation.
    {
        Blake3Challenger a("sep"), b("sep");
        ChF128 v{0xABull, 0xCDull};
        a.observe_f128(v);
        b.observe_f128_slice(&v, 1);
        ChF128 ra = a.sample_f128(), rb = b.sample_f128();
        if (ra.lo == rb.lo && ra.hi == rb.hi) {
            fprintf(stderr, "FAIL scalar vs slice collision\n");
            return 1;
        }
        Blake3Challenger c("sep"), d("sep");
        ChF128 rc = c.sample_f128();
        ChF128 rd;
        d.sample_f128_vec(&rd, 1);
        if (rc.lo == rd.lo && rc.hi == rd.hi) {
            fprintf(stderr, "FAIL sample vs sample_vec(1) collision\n");
            return 1;
        }
    }

    // 2. GPU PoW grinding (leading-zero bits & below-target).
    blake3_pow::Scratch scratch;
    CK(scratch.init());

    // Zero-bit grind canonical 0-nonce rule.
    {
        Blake3Challenger p = ch, v_ok = ch, v_bad = ch;
        uint64_t nonce = 999;
        CK(blake3_pow::grind_pow_device(p, 0, nonce, scratch));
        if (nonce != 0) { fprintf(stderr, "FAIL bits=0 nonce=%llu\n", (unsigned long long)nonce); return 1; }
        if (!v_ok.verify_pow(0, 0)) { fprintf(stderr, "FAIL verify_pow(0,0)\n"); return 1; }
        if (v_bad.verify_pow(1, 0)) { fprintf(stderr, "FAIL verify_pow(1,0) must reject\n"); return 1; }
    }

    // 12-bit grind -> expected 1136, exact post-grind sample.
    {
        Blake3Challenger verifier = ch;
        uint64_t nonce = 0;
        ChF128 post{};
        CK(blake3_pow::grind_pow_and_sample_f128_device(ch, 12, nonce, post, scratch));
        if (nonce != 1136ull || !eq_f128(post, 0x4db764f352915299ull, 0xf70ebff86b04b511ull)) {
            fprintf(stderr, "FAIL grind(12): nonce=%llu post=(%llx,%llx)\n",
                    (unsigned long long)nonce, (unsigned long long)post.lo, (unsigned long long)post.hi);
            return 1;
        }
        ChF128 vpost{};
        if (!verifier.verify_pow_and_sample_f128(nonce, 12, &vpost) ||
            vpost.lo != post.lo || vpost.hi != post.hi) {
            fprintf(stderr, "FAIL verifier replay at bits=12\n");
            return 1;
        }
    }

    // 14-bit grind -> expected 21427, exact post-grind sample.
    {
        Blake3Challenger bad = ch;
        uint64_t nonce = 0;
        ChF128 post{};
        CK(blake3_pow::grind_pow_and_sample_f128_device(ch, 14, nonce, post, scratch));
        if (nonce != 21427ull || !eq_f128(post, 0xc7e7fc08a082cfaaull, 0xe84a3a999615e8c3ull)) {
            fprintf(stderr, "FAIL grind(14): nonce=%llu post=(%llx,%llx)\n",
                    (unsigned long long)nonce, (unsigned long long)post.lo, (unsigned long long)post.hi);
            return 1;
        }
        if (bad.verify_pow(nonce ^ 1ull, 14)) {
            fprintf(stderr, "FAIL verify_pow accepted wrong nonce at bits=14\n");
            return 1;
        }
    }

    // Below-target grind (target = UINT64_MAX / 3000 -> expected 743).
    {
        uint64_t target = blake3_ch::grinding_target_for_degree(3000);
        Blake3Challenger verifier = ch;
        uint64_t nonce = 0;
        ChF128 post{};
        CK(blake3_pow::grind_pow_below_and_sample_f128_device(ch, target, nonce, post, scratch));
        if (nonce != 743ull || !eq_f128(post, 0xab7341ee4eba56aeull, 0xbeeb146a1c17bf47ull)) {
            fprintf(stderr, "FAIL grind_below(3000): nonce=%llu post=(%llx,%llx)\n",
                    (unsigned long long)nonce, (unsigned long long)post.lo, (unsigned long long)post.hi);
            return 1;
        }
        ChF128 vpost{};
        if (!verifier.verify_pow_below_and_sample_f128(nonce, target, &vpost) ||
            vpost.lo != post.lo || vpost.hi != post.hi) {
            fprintf(stderr, "FAIL verify_pow_below replay\n");
            return 1;
        }
    }

    // Direct GPU kernel search checks (bits=6, bits=12, and target=UINT64_MAX/20000),
    // verifying globally smallest satisfying nonce.
    {
        uint8_t sd[32];
        ch.state_digest(sd);
        for (uint32_t bits : {6u, 12u}) {
            uint64_t gpu_nonce = 0;
            CK(blake3_pow::search_nonce_bits_device(sd, bits, gpu_nonce, scratch));
            if (!blake3_ch::pow_has_leading_zero_bits(sd, gpu_nonce, bits)) {
                fprintf(stderr, "FAIL search_nonce_bits_device(%u) invalid nonce %llu\n",
                        bits, (unsigned long long)gpu_nonce);
                return 1;
            }
            for (uint64_t n = 0; n < gpu_nonce; n++) {
                if (blake3_ch::pow_has_leading_zero_bits(sd, n, bits)) {
                    fprintf(stderr, "FAIL search_nonce_bits_device(%u) missed smaller %llu < %llu\n",
                            bits, (unsigned long long)n, (unsigned long long)gpu_nonce);
                    return 1;
                }
            }
        }
        uint64_t tgt20k = blake3_ch::grinding_target_for_degree(20000);
        uint64_t gpu_nonce = 0;
        CK(blake3_pow::search_nonce_below_device(sd, tgt20k, gpu_nonce, scratch));
        if (!blake3_ch::pow_is_below_target(sd, gpu_nonce, tgt20k)) {
            fprintf(stderr, "FAIL search_nonce_below_device invalid\n");
            return 1;
        }
        for (uint64_t n = 0; n < gpu_nonce; n++) {
            if (blake3_ch::pow_is_below_target(sd, n, tgt20k)) {
                fprintf(stderr, "FAIL search_nonce_below_device missed smaller %llu\n",
                        (unsigned long long)n);
                return 1;
            }
        }
    }

    // 3. Stratified query schedule check (m=36 L0: 244 queries in 2^24 block).
    {
        auto depths = blake3_ch::stratified_depths(244, 24);
        const uint32_t exp_depths[5] = {7u, 6u, 5u, 4u, 2u};
        if (depths.size() != 5 || blake3_ch::stratified_cap_depth(depths) != 7u) {
            fprintf(stderr, "FAIL stratified depths size/cap\n");
            return 1;
        }
        for (int i = 0; i < 5; i++) {
            if (depths[i] != exp_depths[i]) { fprintf(stderr, "FAIL stratified depth[%d]\n", i); return 1; }
        }
        std::vector<size_t> q;
        uint64_t qnonce = 0;
        std::vector<ChF128> words(244);
        CK(blake3_pow::grind_pow_and_sample_f128_vec_device(ch, 16, qnonce, words.data(), 244, scratch));
        q = blake3_ch::stratified_queries_from_words(24, depths, words.data(), 244);
        if (q.size() != 244) { fprintf(stderr, "FAIL stratified query count\n"); return 1; }
    }

    scratch.free();
    printf("PASS test_blake3_pow (all challenger, GPU PoW bits/target, and stratified checks)\n");
    return 0;
}
