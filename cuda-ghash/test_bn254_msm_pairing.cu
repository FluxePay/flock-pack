// Standalone self-checking CUDA unit test for BN254 field/tower arithmetic,
// G1/G2 group ops & GLV endomorphisms, Pippenger MSM, GLV scale/fold, and
// batched multi-Miller loops / pairing bilinearity.
//
// Compile with:
//   nvcc -O3 -std=c++17 -arch=sm_120 test_bn254_msm_pairing.cu bn254_msm_pairing.cu -o test_bn254_msm_pairing
#include "bn254_ffi.h"
#include "bn254_field.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace bn254;

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

#define TEST_FFI(expr) do { \
    int32_t _rc = (expr); \
    if (_rc != BN254_CUDA_OK) { \
        fprintf(stderr, "FAIL: FFI returned %d at %s:%d\n", _rc, __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static uint64_t next_u64(uint64_t& rng) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545F4914F6CDD1DULL;
}

static Fr rand_fr(uint64_t& rng) {
    Fr f;
    for (int i = 0; i < 4; i++) f.limbs[i] = next_u64(rng);
    // Keep strictly < r (top 2 bits cleared -> < 2^253 < r).
    f.limbs[3] &= 0x1FFFFFFFFFFFFFFFULL;
    return f;
}

static Fp rand_fp(uint64_t& rng) {
    Fp f;
    for (int i = 0; i < 4; i++) f.limbs[i] = next_u64(rng);
    f.limbs[3] &= 0x1FFFFFFFFFFFFFFFULL;
    return fp_to_mont(f);
}

static G1Affine g1_gen() {
    return G1Affine{fp_one(), fp_from_u64(2ULL), 0U, 0U};
}

static G2Affine g2_gen() {
    Fp2 gx{
        {{0x8e83b5d102bc2026ULL, 0xdceb1935497b0172ULL, 0xfbb8264797811adfULL, 0x19573841af96503bULL}},
        {{0xafb4737da84c6140ULL, 0x6043dd5a5802d8c4ULL, 0x09e950fc52a02f86ULL, 0x14fef0833aea7b6bULL}}};
    Fp2 gy{
        {{0x619dfa9d886be9f6ULL, 0xfe7fd297f59e9b78ULL, 0xff9e1a62231b7dfeULL, 0x28fd7eebae9e4206ULL}},
        {{0x64095b56c71856eeULL, 0xdc57f922327d3cbbULL, 0x55f935be33351076ULL, 0x0da4a0e693fd6482ULL}}};
    return G2Affine{gx, gy, 0U, 0U};
}

static G1Jac g1_naive_mul(const G1Affine& p, const Fr& canon_s) {
    if (p.infinity || fr_is_zero(canon_s)) return g1_jac_zero();
    G1Jac acc = g1_jac_zero();
    bool started = false;
    for (int limb = 3; limb >= 0; limb--) {
        for (int b = 63; b >= 0; b--) {
            if (started) g1_dbl_in_place(acc);
            if ((canon_s.limbs[limb] >> b) & 1ULL) {
                if (!started) {
                    acc = g1_aff_to_jac(p);
                    started = true;
                } else {
                    g1_add_mixed_in_place(acc, p);
                }
            }
        }
    }
    return acc;
}

static G2Jac g2_naive_mul(const G2Affine& q, const Fr& canon_s) {
    if (q.infinity || fr_is_zero(canon_s)) return g2_jac_zero();
    G2Jac acc = g2_jac_zero();
    bool started = false;
    for (int limb = 3; limb >= 0; limb--) {
        for (int b = 63; b >= 0; b--) {
            if (started) g2_dbl_in_place(acc);
            if ((canon_s.limbs[limb] >> b) & 1ULL) {
                if (!started) {
                    acc = g2_aff_to_jac(q);
                    started = true;
                } else {
                    g2_add_mixed_in_place(acc, q);
                }
            }
        }
    }
    return acc;
}

static bool g1_jac_eq(const G1Jac& a, const G1Jac& b) {
    bool az = g1_jac_is_zero(a);
    bool bz = g1_jac_is_zero(b);
    if (az || bz) return az && bz;
    Fp z1z1 = fp_sqr(a.z);
    Fp z2z2 = fp_sqr(b.z);
    if (!fp_eq(fp_mul(a.x, z2z2), fp_mul(b.x, z1z1))) return false;
    return fp_eq(fp_mul(a.y, fp_mul(z2z2, b.z)), fp_mul(b.y, fp_mul(z1z1, a.z)));
}

static bool g1_aff_eq(const G1Affine& a, const G1Affine& b) {
    if (a.infinity || b.infinity) return a.infinity && b.infinity;
    return fp_eq(a.x, b.x) && fp_eq(a.y, b.y);
}

static bool g2_jac_eq(const G2Jac& a, const G2Jac& b) {
    bool az = g2_jac_is_zero(a);
    bool bz = g2_jac_is_zero(b);
    if (az || bz) return az && bz;
    Fp2 z1z1 = fp2_sqr(a.z);
    Fp2 z2z2 = fp2_sqr(b.z);
    if (!fp2_eq(fp2_mul(a.x, z2z2), fp2_mul(b.x, z1z1))) return false;
    return fp2_eq(fp2_mul(a.y, fp2_mul(z2z2, b.z)), fp2_mul(b.y, fp2_mul(z1z1, a.z)));
}

static bool g2_aff_eq(const G2Affine& a, const G2Affine& b) {
    if (a.infinity || b.infinity) return a.infinity && b.infinity;
    return fp2_eq(a.x, b.x) && fp2_eq(a.y, b.y);
}

static Fp12 host_miller_loop_pair(const G1Affine& p, const G2Affine& q) {
    if (p.infinity || q.infinity) return fp12_one();
    const Fp two_inv = fp_two_inv();
    G2HomProj r{q.x, q.y, fp2_one()};
    G2Affine neg_q = g2_aff_neg(q);

    Fp12 f = fp12_one();
    for (int i = 63; i >= 0; i--) {
        if (i != 63) f = fp12_sqr(f);
        EllCoeff cd = g2_hom_double(r, two_inv);
        ell_d_type(f, cd, p);
        int8_t bit = ate_loop_bit(i);
        if (bit != 0) {
            bool skip = false;
            EllCoeff ca = g2_hom_add(r, (bit > 0) ? q : neg_q, two_inv, skip);
            if (!skip) ell_d_type(f, ca, p);
        }
    }
    G2Affine q1 = psi_g2(q);
    G2Affine q2 = psi_g2(q1);
    q2.y = fp2_neg(q2.y);
    bool s1 = false, s2 = false;
    EllCoeff c1 = g2_hom_add(r, q1, two_inv, s1);
    if (!s1) ell_d_type(f, c1, p);
    EllCoeff c2 = g2_hom_add(r, q2, two_inv, s2);
    if (!s2) ell_d_type(f, c2, p);
    return f;
}

static Fp12 fp12_pow_raw(Fp12 base, const uint64_t exp[4]) {
    Fp12 res = fp12_one();
    for (int limb = 3; limb >= 0; limb--) {
        for (int b = 63; b >= 0; b--) {
            res = fp12_sqr(res);
            if ((exp[limb] >> b) & 1ULL) {
                res = fp12_mul(res, base);
            }
        }
    }
    return res;
}

__global__ void device_field_smoke_kernel(
    const Fp12* in12, const Fp2* in2, const Fp* in1,
    Fp12* out12, Fp2* out2, Fp* out1)
{
    if (threadIdx.x != 0) return;
    out12[0] = fp12_mul(in12[0], in12[1]);
    out12[1] = fp12_sqr(in12[0]);
    out2[0] = fp2_inv(in2[0]);
    out1[0] = fp_inv(in1[0]);
}

static int test_fields_and_curves() {
    uint64_t rng = 0x123456789ABCDEF1ULL;

    // Fp ops & inverse
    for (int i = 0; i < 64; i++) {
        Fp a = rand_fp(rng);
        Fp b = rand_fp(rng);
        Fp c = fp_add(a, b);
        TEST_ASSERT(fp_eq(fp_sub(c, b), a), "Fp add/sub");
        TEST_ASSERT(fp_eq(fp_from_mont(fp_to_mont(a)), a), "Fp mont roundtrip");
        if (!fp_is_zero(a)) {
            TEST_ASSERT(fp_eq(fp_mul(a, fp_inv(a)), fp_one()), "Fp inv");
        }
    }

    // beta^3 == 1, beta != 1, 1 + beta + beta^2 == 0
    Fp beta = fp_beta();
    Fp b2 = fp_sqr(beta);
    TEST_ASSERT(fp_eq(b2, fp_beta_sq()), "beta^2");
    TEST_ASSERT(!fp_eq(beta, fp_one()), "beta != 1");
    TEST_ASSERT(fp_eq(fp_mul(b2, beta), fp_one()), "beta^3 == 1");
    TEST_ASSERT(fp_is_zero(fp_add(fp_one(), fp_add(beta, b2))), "1 + beta + beta^2 == 0");

    // Fr Mont roundtrip
    for (int i = 0; i < 64; i++) {
        Fr s = rand_fr(rng);
        Fr sm = fr_to_mont(s);
        Fr sc = fr_from_mont(sm);
        TEST_ASSERT(s.limbs[0] == sc.limbs[0] && s.limbs[1] == sc.limbs[1] &&
                    s.limbs[2] == sc.limbs[2] && s.limbs[3] == sc.limbs[3],
                    "Fr mont roundtrip");
    }

    // Fp2, Fp6, Fp12 inverses + device check
    Fp2 a2{rand_fp(rng), rand_fp(rng)};
    Fp2 b2e{rand_fp(rng), rand_fp(rng)};
    TEST_ASSERT(fp2_eq(fp2_mul(a2, fp2_inv(a2)), fp2_one()), "Fp2 inv");
    TEST_ASSERT(fp2_eq(fp2_sqr(a2), fp2_mul(a2, a2)), "Fp2 sqr");
    TEST_ASSERT(fp2_eq(fp2_mul(a2, b2e), fp2_mul(b2e, a2)), "Fp2 comm");

    Fp6 a6{a2, b2e, Fp2{rand_fp(rng), rand_fp(rng)}};
    Fp6 a6_inv = fp6_inv(a6);
    Fp6 a6_id = fp6_mul(a6, a6_inv);
    TEST_ASSERT(fp2_eq(a6_id.c0, fp2_one()) && fp2_is_zero(a6_id.c1) && fp2_is_zero(a6_id.c2), "Fp6 inv");

    Fp12 a12{a6, Fp6{b2e, a2, Fp2{rand_fp(rng), rand_fp(rng)}}};
    Fp12 b12{Fp6{b2e, Fp2{rand_fp(rng), rand_fp(rng)}, a2}, a6};
    TEST_ASSERT(fp12_eq(fp12_mul(a12, fp12_inv(a12)), fp12_one()), "Fp12 inv");
    TEST_ASSERT(fp12_eq(fp12_sqr(a12), fp12_mul(a12, a12)), "Fp12 sqr");

    // Verify device Fp12 mul/sqr, Fp2 inv, and Fp inv match host
    Fp12 h_in12[2] = {a12, b12};
    Fp12 h_out12[2] = {};
    Fp2 h_out2{};
    Fp h_out1{};
    Fp12 *d_in12 = nullptr, *d_out12 = nullptr;
    Fp2 *d_in2 = nullptr, *d_out2 = nullptr;
    Fp *d_in1 = nullptr, *d_out1 = nullptr;
    cudaMalloc(&d_in12, sizeof(h_in12));
    cudaMalloc(&d_out12, sizeof(h_out12));
    cudaMalloc(&d_in2, sizeof(Fp2));
    cudaMalloc(&d_out2, sizeof(Fp2));
    cudaMalloc(&d_in1, sizeof(Fp));
    cudaMalloc(&d_out1, sizeof(Fp));
    cudaMemcpy(d_in12, h_in12, sizeof(h_in12), cudaMemcpyHostToDevice);
    cudaMemcpy(d_in2, &a2, sizeof(Fp2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_in1, &a2.c0, sizeof(Fp), cudaMemcpyHostToDevice);
    device_field_smoke_kernel<<<1, 1>>>(d_in12, d_in2, d_in1, d_out12, d_out2, d_out1);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out12, d_out12, sizeof(h_out12), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_out2, d_out2, sizeof(Fp2), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_out1, d_out1, sizeof(Fp), cudaMemcpyDeviceToHost);
    cudaFree(d_in12);
    cudaFree(d_out12);
    cudaFree(d_in2);
    cudaFree(d_out2);
    cudaFree(d_in1);
    cudaFree(d_out1);
    TEST_ASSERT(fp12_eq(h_out12[0], fp12_mul(a12, b12)), "device Fp12 mul matches host");
    TEST_ASSERT(fp12_eq(h_out12[1], fp12_sqr(a12)), "device Fp12 sqr matches host");
    TEST_ASSERT(fp2_eq(fp2_mul(a2, h_out2), fp2_one()), "device Fp2 inv");
    TEST_ASSERT(fp_eq(fp_mul(a2.c0, h_out1), fp_one()), "device Fp inv");

    // G1 & G2 subgroup order r: [r]G == O
    G1Affine g1 = g1_gen();
    G2Affine g2 = g2_gen();
    Fr r_order = fr_mod();
    TEST_ASSERT(g1_jac_is_zero(g1_naive_mul(g1, r_order)), "[r]G1 == O");
    TEST_ASSERT(g2_jac_is_zero(g2_naive_mul(g2, r_order)), "[r]G2 == O");

    // G1 curve eq y^2 == x^3 + 3 and phi^2 + phi + 1 == 0
    Fp three = fp_from_u64(3ULL);
    TEST_ASSERT(fp_eq(fp_sqr(g1.y), fp_add(fp_mul(fp_sqr(g1.x), g1.x), three)), "G1 curve eq");
    G1Affine phi_g1{fp_mul(fp_beta(), g1.x), g1.y, 0, 0};
    G1Affine phi2_g1{fp_mul(fp_beta(), phi_g1.x), phi_g1.y, 0, 0};
    G1Jac sum_phi = g1_aff_to_jac(g1);
    g1_add_mixed_in_place(sum_phi, phi_g1);
    g1_add_mixed_in_place(sum_phi, phi2_g1);
    TEST_ASSERT(g1_jac_is_zero(sum_phi), "1 + phi + phi^2 == 0 on G1");

    // G2 curve eq y^2 == x^3 + 3/(9+u)
    TEST_ASSERT(fp2_eq(fp2_sqr(g2.y), fp2_add(fp2_mul(fp2_sqr(g2.x), g2.x), g2_coeff_b())), "G2 curve eq");

    printf("[PASS] test_fields_and_curves\n");
    return 0;
}

static int test_glv_scale_and_fold() {
    uint64_t rng = 0xCAFEBABE1337ULL;
    G1Affine g1 = g1_gen();
    G2Affine g2 = g2_gen();

    std::vector<G1Affine> g1_pool(32);
    std::vector<G2Affine> g2_pool(32);
    G1Jac cur1 = g1_aff_to_jac(g1);
    G2Jac cur2 = g2_aff_to_jac(g2);
    for (int i = 0; i < 32; i++) {
        g1_pool[i] = (i % 9 == 0) ? g1_aff_zero() : g1_jac_to_aff(cur1);
        g2_pool[i] = (i % 7 == 2) ? g2_aff_zero() : g2_jac_to_aff(cur2);
        g1_add_mixed_in_place(cur1, g1);
        g1_dbl_in_place(cur1);
        g2_add_mixed_in_place(cur2, g2);
        g2_dbl_in_place(cur2);
    }

    const size_t lens[] = {0, 1, 127, 128, 129, 300};
    for (size_t len : lens) {
        std::vector<G1Affine> a(len), b(len), out_a(len), out_b(len);
        std::vector<G2Affine> g2_in(len), g2_out(len);
        std::vector<Fr> sc(len), sc_mont(len);
        for (size_t i = 0; i < len; i++) {
            a[i] = g1_pool[i % g1_pool.size()];
            b[i] = g1_pool[(i * 3 + 5) % g1_pool.size()];
            g2_in[i] = g2_pool[(i * 5 + 1) % g2_pool.size()];
            if (i == 0) sc[i] = Fr{{0, 0, 0, 0}};
            else if (i == 1) sc[i] = Fr{{1, 0, 0, 0}};
            else if (i == 2) { Fr m = fr_mod(); m.limbs[0] -= 1ULL; sc[i] = m; }
            else sc[i] = rand_fr(rng);
            sc_mont[i] = fr_to_mont(sc[i]);
        }

        TEST_FFI(bn254_cuda_g1_scale_pair(a.data(), b.data(), sc.data(), len, 0, out_a.data(), out_b.data()));
        for (size_t i = 0; i < len; i++) {
            G1Affine exp_a = g1_jac_to_aff(g1_naive_mul(a[i], sc[i]));
            G1Affine exp_b = g1_jac_to_aff(g1_naive_mul(b[i], sc[i]));
            TEST_ASSERT(g1_aff_eq(out_a[i], exp_a), "g1_scale_pair a mismatch");
            TEST_ASSERT(g1_aff_eq(out_b[i], exp_b), "g1_scale_pair b mismatch");
        }

        TEST_FFI(bn254_cuda_g2_scale(g2_in.data(), sc_mont.data(), len, 1, g2_out.data()));
        for (size_t i = 0; i < len; i++) {
            G2Affine exp_g2 = g2_jac_to_aff(g2_naive_mul(g2_in[i], sc[i]));
            TEST_ASSERT(g2_aff_eq(g2_out[i], exp_g2), "g2_scale mont mismatch");
        }

        if (len > 0) {
            Fr fold_s = (len == 1) ? Fr{{1, 0, 0, 0}} : rand_fr(rng);
            Fr fold_s_mont = fr_to_mont(fold_s);

            std::vector<G1Affine> f1_l0 = a, f1_r0 = b, f1_l1 = b, f1_r1 = a;
            std::vector<G1Affine> f1_o0(len), f1_o1(len);
            const G1Affine* l1_ptrs[2] = {f1_l0.data(), f1_l1.data()};
            const G1Affine* r1_ptrs[2] = {f1_r0.data(), f1_r1.data()};
            G1Affine* o1_ptrs[2] = {f1_o0.data(), f1_o1.data()};
            TEST_FFI(bn254_cuda_g1_fold_batch(l1_ptrs, r1_ptrs, 2, len, &fold_s_mont, 1, o1_ptrs));
            for (size_t i = 0; i < len; i++) {
                G1Jac e0 = g1_naive_mul(f1_r0[i], fold_s);
                g1_add_mixed_in_place(e0, f1_l0[i]);
                TEST_ASSERT(g1_aff_eq(f1_o0[i], g1_jac_to_aff(e0)), "g1_fold_batch 0 mismatch");
                G1Jac e1 = g1_naive_mul(f1_r1[i], fold_s);
                g1_add_mixed_in_place(e1, f1_l1[i]);
                TEST_ASSERT(g1_aff_eq(f1_o1[i], g1_jac_to_aff(e1)), "g1_fold_batch 1 mismatch");
            }

            std::vector<G2Affine> f2_l = g2_in, f2_r = g2_out, f2_o(len);
            const G2Affine* l2_ptrs[1] = {f2_l.data()};
            const G2Affine* r2_ptrs[1] = {f2_r.data()};
            G2Affine* o2_ptrs[1] = {f2_o.data()};
            TEST_FFI(bn254_cuda_g2_fold_batch(l2_ptrs, r2_ptrs, 1, len, &fold_s, 0, o2_ptrs));
            for (size_t i = 0; i < len; i++) {
                G2Jac e2 = g2_naive_mul(f2_r[i], fold_s);
                g2_add_mixed_in_place(e2, f2_l[i]);
                TEST_ASSERT(g2_aff_eq(f2_o[i], g2_jac_to_aff(e2)), "g2_fold_batch mismatch");
            }
        }
    }

    printf("[PASS] test_glv_scale_and_fold\n");
    return 0;
}

static int test_pippenger_msm() {
    uint64_t rng = 0xDEADBEEF4242ULL;
    G1Affine g1 = g1_gen();
    G2Affine g2 = g2_gen();

    std::vector<G1Affine> g1_pool(64);
    std::vector<G2Affine> g2_pool(64);
    G1Jac c1 = g1_aff_to_jac(g1);
    G2Jac c2 = g2_aff_to_jac(g2);
    for (int i = 0; i < 64; i++) {
        g1_pool[i] = (i % 13 == 0) ? g1_aff_zero() : g1_jac_to_aff(c1);
        g2_pool[i] = (i % 11 == 3) ? g2_aff_zero() : g2_jac_to_aff(c2);
        g1_add_mixed_in_place(c1, g1);
        g2_add_mixed_in_place(c2, g2);
    }

    const size_t lens[] = {0, 1, 2, 17, 127, 257, 1025, 4097};
    for (size_t len : lens) {
        std::vector<G1Affine> g1a(len), g1b(len);
        std::vector<G2Affine> g2a(len), g2b(len);
        std::vector<Fr> sc(len), sc_mont(len);

        G1Jac exp1a = g1_jac_zero(), exp1b = g1_jac_zero();
        G2Jac exp2a = g2_jac_zero(), exp2b = g2_jac_zero();

        for (size_t i = 0; i < len; i++) {
            g1a[i] = g1_pool[i % g1_pool.size()];
            g1b[i] = g1_pool[(i * 7 + 3) % g1_pool.size()];
            g2a[i] = g2_pool[i % g2_pool.size()];
            g2b[i] = g2_pool[(i * 5 + 2) % g2_pool.size()];

            if (i == 0) sc[i] = Fr{{0, 0, 0, 0}};
            else if (i == 1) sc[i] = Fr{{1, 0, 0, 0}};
            else if (i == 2) { Fr m = fr_mod(); m.limbs[0] -= 1ULL; sc[i] = m; }
            else sc[i] = rand_fr(rng);
            sc_mont[i] = fr_to_mont(sc[i]);

            g1_add_in_place(exp1a, g1_naive_mul(g1a[i], sc[i]));
            g1_add_in_place(exp1b, g1_naive_mul(g1b[i], sc[i]));
            g2_add_in_place(exp2a, g2_naive_mul(g2a[i], sc[i]));
            g2_add_in_place(exp2b, g2_naive_mul(g2b[i], sc[i]));
        }

        G1Jac got1a{}, got1b{};
        TEST_FFI(bn254_cuda_g1_msm(g1a.data(), sc.data(), len, 0, &got1a));
        TEST_ASSERT(g1_jac_eq(got1a, exp1a), "g1_msm mismatch");

        TEST_FFI(bn254_cuda_g1_msm_pair(g1a.data(), g1b.data(), sc_mont.data(), len, 1, &got1a, &got1b));
        TEST_ASSERT(g1_jac_eq(got1a, exp1a), "g1_msm_pair a mismatch");
        TEST_ASSERT(g1_jac_eq(got1b, exp1b), "g1_msm_pair b mismatch");

        G2Jac got2a{}, got2b{};
        TEST_FFI(bn254_cuda_g2_msm(g2a.data(), sc.data(), len, 0, &got2a));
        TEST_ASSERT(g2_jac_eq(got2a, exp2a), "g2_msm mismatch");

        TEST_FFI(bn254_cuda_g2_msm_pair(g2a.data(), g2b.data(), sc_mont.data(), len, 1, &got2a, &got2b));
        TEST_ASSERT(g2_jac_eq(got2a, exp2a), "g2_msm_pair a mismatch");
        TEST_ASSERT(g2_jac_eq(got2b, exp2b), "g2_msm_pair b mismatch");
    }

    // Skewed all-ones test (all points hit same bucket!)
    {
        size_t len = 512;
        std::vector<G1Affine> g1a(len, g1);
        std::vector<Fr> ones(len, Fr{{1, 0, 0, 0}});
        G1Jac got{};
        TEST_FFI(bn254_cuda_g1_msm(g1a.data(), ones.data(), len, 0, &got));
        Fr s_len{{(uint64_t)len, 0, 0, 0}};
        TEST_ASSERT(g1_jac_eq(got, g1_naive_mul(g1, s_len)), "skewed all-ones g1_msm mismatch");
    }

    printf("[PASS] test_pippenger_msm\n");
    return 0;
}

static int test_miller_and_pairing_bilinearity() {
    uint64_t rng = 0xA1B2C3D4E5F60718ULL;
    G1Affine g1 = g1_gen();
    G2Affine g2 = g2_gen();

    // 1. Bilinearity: e([a]P, [b]Q) == e(P, Q)^{a*b}
    {
        Fr a{{1234567ULL, 0, 0, 0}};
        Fr b{{7654321ULL, 0, 0, 0}};
        Fr ab = fr_from_mont(fr_mul_mont(fr_to_mont(a), fr_to_mont(b)));
        G1Affine ap = g1_jac_to_aff(g1_naive_mul(g1, a));
        G2Affine bq = g2_jac_to_aff(g2_naive_mul(g2, b));

        const G1Affine* g1_vecs[2] = {&g1, &ap};
        const G2Affine* g2_vecs[2] = {&g2, &bq};
        Bn254MillerTermDesc terms[2] = {{0, 0}, {1, 1}};
        Bn254MillerProductDesc prods[2] = {{0, 1}, {1, 1}};
        Fp12 ml[2];
        TEST_FFI(bn254_cuda_miller_products(g1_vecs, 2, g2_vecs, 2, 1, prods, 2, terms, 2, ml));

        Fp12 e_pq = fp12_final_exp(ml[0]);
        Fp12 e_ap_bq = fp12_final_exp(ml[1]);
        TEST_ASSERT(!fp12_eq(e_pq, fp12_one()), "e(G1, G2) != 1");
        TEST_ASSERT(fp12_eq(fp12_pow_raw(e_pq, fr_mod().limbs), fp12_one()), "e(G1, G2)^r == 1");
        TEST_ASSERT(fp12_eq(fp12_pow_raw(e_pq, ab.limbs), e_ap_bq), "pairing bilinearity");
    }

    // 2. Multi-product Miller loop with infinities & shared G2 vectors vs host reference
    for (size_t len : {(size_t)0, (size_t)1, (size_t)17, (size_t)257, (size_t)600}) {
        std::vector<G1Affine> x(len), y(len);
        std::vector<G2Affine> p(len), q(len);
        G1Jac c1 = g1_aff_to_jac(g1);
        G2Jac c2 = g2_aff_to_jac(g2);
        for (size_t i = 0; i < len; i++) {
            x[i] = (i % 7 == 0) ? g1_aff_zero() : g1_jac_to_aff(c1);
            y[i] = (i % 11 == 3) ? g1_aff_zero() : g1_aff_neg(g1_jac_to_aff(c1));
            p[i] = (i % 5 == 2) ? g2_aff_zero() : g2_jac_to_aff(c2);
            q[i] = (i % 9 == 4) ? g2_aff_zero() : g2_aff_neg(g2_jac_to_aff(c2));
            g1_add_mixed_in_place(c1, g1);
            g2_add_mixed_in_place(c2, g2);
            if (next_u64(rng) & 1ULL) g1_dbl_in_place(c1);
        }

        const G1Affine* g1_vecs[2] = {x.data(), y.data()};
        const G2Affine* g2_vecs[2] = {p.data(), q.data()};
        // 4 products:
        //   prod 0: e(x, p) * e(y, q)
        //   prod 1: e(x, q)
        //   prod 2: e(y, p) * e(y, p)
        //   prod 3: empty (1)
        Bn254MillerTermDesc terms[5] = {{0, 0}, {1, 1}, {0, 1}, {1, 0}, {1, 0}};
        Bn254MillerProductDesc prods[4] = {{0, 2}, {2, 1}, {3, 2}, {5, 0}};
        Fp12 gpu_ml[4];
        TEST_FFI(bn254_cuda_miller_products(g1_vecs, 2, g2_vecs, 2, len, prods, 4, terms, 5, gpu_ml));

        Fp12 exp_ml[4] = {fp12_one(), fp12_one(), fp12_one(), fp12_one()};
        for (size_t i = 0; i < len; i++) {
            Fp12 m_xp = host_miller_loop_pair(x[i], p[i]);
            Fp12 m_yq = host_miller_loop_pair(y[i], q[i]);
            Fp12 m_xq = host_miller_loop_pair(x[i], q[i]);
            Fp12 m_yp = host_miller_loop_pair(y[i], p[i]);
            exp_ml[0] = fp12_mul(exp_ml[0], fp12_mul(m_xp, m_yq));
            exp_ml[1] = fp12_mul(exp_ml[1], m_xq);
            exp_ml[2] = fp12_mul(exp_ml[2], fp12_mul(m_yp, m_yp));
        }

        for (int pid = 0; pid < 4; pid++) {
            Fp12 g_gt = fp12_final_exp(gpu_ml[pid]);
            Fp12 e_gt = fp12_final_exp(exp_ml[pid]);
            TEST_ASSERT(fp12_eq(gpu_ml[pid], exp_ml[pid]), "Miller loop pre-final-exp mismatch");
            TEST_ASSERT(fp12_eq(g_gt, e_gt), "Pairing GT mismatch");
        }
    }

    // Verify clean workspace release and reuse
    bn254_cuda_release_workspace();
    {
        G1Affine pts[4] = {g1, g1, g1, g1};
        Fr sc[4] = {Fr{{1,0,0,0}}, Fr{{2,0,0,0}}, Fr{{3,0,0,0}}, Fr{{4,0,0,0}}};
        G1Jac got{};
        TEST_FFI(bn254_cuda_g1_msm(pts, sc, 4, 0, &got));
        Fr ten{{10,0,0,0}};
        TEST_ASSERT(g1_jac_eq(got, g1_naive_mul(g1, ten)), "reuse after release_workspace");
        bn254_cuda_release_workspace();
    }

    printf("[PASS] test_miller_and_pairing_bilinearity\n");
    return 0;
}

int main() {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "No CUDA device available (%s)\n", cudaGetErrorString(err));
        return 1;
    }
    if (test_fields_and_curves() != 0) return 1;
    if (test_glv_scale_and_fold() != 0) return 1;
    if (test_pippenger_msm() != 0) return 1;
    if (test_miller_and_pairing_bilinearity() != 0) return 1;
    printf("ALL BN254 CUDA TESTS PASSED!\n");
    return 0;
}
