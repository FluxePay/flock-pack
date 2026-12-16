// BN254 field, tower (Fp2/Fp6/Fp12), curve (G1/G2), GLV endomorphism,
// and Ate pairing primitives for Blackwell (sm_120) CUDA & C++17 host.
//
// Exact mathematical equivalence with `ark_bn254` 0.4.x:
//   * Fp and Fr Montgomery representation with R = 2^256 mod {q, r}
//   * Fp2 = Fp[u]/(u^2 + 1), Fp6 = Fp2[v]/(v^3 - (9 + u)), Fp12 = Fp6[w]/(w^2 - v)
//   * G1: y^2 = x^3 + 3, 2D GLV with phi(x, y) = (beta * x, y)
//   * G2: y^2 = x^3 + 3/(9 + u) (D-type sextic twist), 4D Frobenius GLV
//   * Pairing: Optimal Ate loop (6u + 2, X > 0) + Fuentes-Castaneda final exp
#pragma once

#include <cstdint>
#include "bn254_ffi.h"

#ifndef BN254_HD
#ifdef __CUDACC__
#define BN254_HD __host__ __device__ __forceinline__
#define BN254_DEV __host__ __device__ inline
#define BN254_NOINLINE __host__ __device__ __noinline__ inline
#define BN254_UNROLL _Pragma("unroll")
#else
#define BN254_HD inline
#define BN254_DEV inline
#define BN254_NOINLINE inline
#define BN254_UNROLL
#endif
#endif

namespace bn254 {

using u64 = uint64_t;
using u32 = uint32_t;
using u128 = unsigned __int128;
using i128 = __int128;

using Fp = Bn254Fp;
using Fr = Bn254Fr;
using Fp2 = Bn254Fp2;
using Fp6 = Bn254Fp6;
using Fp12 = Bn254Fp12;
using G1Affine = Bn254G1Affine;
using G1Jac = Bn254G1Projective;
using G2Affine = Bn254G2Affine;
using G2Jac = Bn254G2Projective;

// ============================================================================
// Field Constants (all Fp constants are in Montgomery form R = 2^256 mod q)
// ============================================================================

enum : u64 {
    FQ_INV_VAL = 0x87d20782e4866389ULL,
    FR_INV_VAL = 0xc2e1f593efffffffULL,
};

BN254_HD Fp fq_mod() {
    return Fp{{0x3c208c16d87cfd47ULL, 0x97816a916871ca8dULL,
               0xb85045b68181585dULL, 0x30644e72e131a029ULL}};
}
BN254_HD Fr fr_mod() {
    return Fr{{0x43e1f593f0000001ULL, 0x2833e84879b97091ULL,
               0xb85045b68181585dULL, 0x30644e72e131a029ULL}};
}

BN254_HD Fp fp_zero() { return Fp{{0, 0, 0, 0}}; }
BN254_HD Fp fp_one() {
    return Fp{{0xd35d438dc58f0d9dULL, 0x0a78eb28f5c70b3dULL,
               0x666ea36f7879462cULL, 0x0e0a77c19a07df2fULL}};
}
BN254_HD Fp fp_r2() {
    return Fp{{0xf32cfc5b538afa89ULL, 0xb5e71911d44501fbULL,
               0x47ab1eff0a417ff6ULL, 0x06d89f71cab8351fULL}};
}
BN254_HD Fp fp_two_inv() {
    return Fp{{0x87bee7d24f060572ULL, 0xd0fd2add2f1c6ae5ULL,
               0x8f5f7492fcfd4f44ULL, 0x1f37631a3d9cbfacULL}};
}
BN254_HD Fp fp_beta() {
    return Fp{{0x3350c88e13e80b9cULL, 0x7dce557cdb5e56b9ULL,
               0x6001b4b8b615564aULL, 0x2682e617020217e0ULL}};
}
BN254_HD Fp fp_beta_sq() {
    return Fp{{0x71930c11d782e155ULL, 0xa6bb947cffbe3323ULL,
               0xaa303344d4741444ULL, 0x2c3b3f0d26594943ULL}};
}
BN254_HD Fp fp_beta_m1_inv() {
    return Fp{{0xdf6742d6b0a69be8ULL, 0xdec0e31c035262a1ULL,
               0x1695da9c73fe44b2ULL, 0x0a10426e841b235cULL}};
}

BN254_HD Fr fr_r1() {
    return Fr{{0xac96341c4ffffffbULL, 0x36fc76959f60cd29ULL,
               0x666ea36f7879462eULL, 0x0e0a77c19a07df2fULL}};
}
BN254_HD Fr fr_r2() {
    return Fr{{0x1bb8e645ae216da7ULL, 0x53fe3ab1e35c59e3ULL,
               0x8c49833d53bb8085ULL, 0x0216d0b17f4e44a5ULL}};
}

// ============================================================================
// 256-bit Montgomery Field Operations (Fp and Fr)
// ============================================================================

BN254_HD void cond_sub_mod(u64 a[4], const u64 m[4]) {
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a[0], a1 = (u32)(a[0] >> 32);
    u32 a2 = (u32)a[1], a3 = (u32)(a[1] >> 32);
    u32 a4 = (u32)a[2], a5 = (u32)(a[2] >> 32);
    u32 a6 = (u32)a[3], a7 = (u32)(a[3] >> 32);
    u32 m0 = (u32)m[0], m1 = (u32)(m[0] >> 32);
    u32 m2 = (u32)m[1], m3 = (u32)(m[1] >> 32);
    u32 m4 = (u32)m[2], m5 = (u32)(m[2] >> 32);
    u32 m6 = (u32)m[3], m7 = (u32)(m[3] >> 32);
    u32 d0, d1, d2, d3, d4, d5, d6, d7, mask;
    asm(
        "sub.cc.u32 %0, %9, %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32 %8, 0, 0;\n\t"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3),
          "=r"(d4), "=r"(d5), "=r"(d6), "=r"(d7), "=r"(mask)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
          "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7));
    u32 nmask = ~mask;
    a0 = (d0 & nmask) | (a0 & mask);
    a1 = (d1 & nmask) | (a1 & mask);
    a2 = (d2 & nmask) | (a2 & mask);
    a3 = (d3 & nmask) | (a3 & mask);
    a4 = (d4 & nmask) | (a4 & mask);
    a5 = (d5 & nmask) | (a5 & mask);
    a6 = (d6 & nmask) | (a6 & mask);
    a7 = (d7 & nmask) | (a7 & mask);
    a[0] = (u64)a0 | ((u64)a1 << 32);
    a[1] = (u64)a2 | ((u64)a3 << 32);
    a[2] = (u64)a4 | ((u64)a5 << 32);
    a[3] = (u64)a6 | ((u64)a7 << 32);
#else
    u64 d[4];
    u64 borrow = 0;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u64 ai = a[i];
        u64 mi = m[i];
        u64 t = ai - mi;
        u64 b1 = (ai < mi) ? 1ULL : 0ULL;
        u64 r = t - borrow;
        u64 b2 = (t < borrow) ? 1ULL : 0ULL;
        d[i] = r;
        borrow = b1 + b2;
    }
    u64 mask = 0ULL - borrow;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        a[i] = (d[i] & ~mask) | (a[i] & mask);
    }
#endif
}

BN254_HD void mod_add_raw(const u64 a[4], const u64 b[4], u64 out[4], const u64 m[4]) {
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a[0], a1 = (u32)(a[0] >> 32);
    u32 a2 = (u32)a[1], a3 = (u32)(a[1] >> 32);
    u32 a4 = (u32)a[2], a5 = (u32)(a[2] >> 32);
    u32 a6 = (u32)a[3], a7 = (u32)(a[3] >> 32);
    u32 b0 = (u32)b[0], b1 = (u32)(b[0] >> 32);
    u32 b2 = (u32)b[1], b3 = (u32)(b[1] >> 32);
    u32 b4 = (u32)b[2], b5 = (u32)(b[2] >> 32);
    u32 b6 = (u32)b[3], b7 = (u32)(b[3] >> 32);
    u32 s0, s1, s2, s3, s4, s5, s6, s7;
    asm(
        "add.cc.u32 %0, %8, %16;\n\t"
        "addc.cc.u32 %1, %9, %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t"
        "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t"
        "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t"
        "addc.u32 %7, %15, %23;\n\t"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3),
          "=r"(s4), "=r"(s5), "=r"(s6), "=r"(s7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7));
    out[0] = (u64)s0 | ((u64)s1 << 32);
    out[1] = (u64)s2 | ((u64)s3 << 32);
    out[2] = (u64)s4 | ((u64)s5 << 32);
    out[3] = (u64)s6 | ((u64)s7 << 32);
    cond_sub_mod(out, m);
#else
    u128 carry = 0;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u128 s = (u128)a[i] + (u128)b[i] + carry;
        out[i] = (u64)s;
        carry = s >> 64;
    }
    cond_sub_mod(out, m);
#endif
}

BN254_HD void mod_sub_raw(const u64 a[4], const u64 b[4], u64 out[4], const u64 m[4]) {
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a[0], a1 = (u32)(a[0] >> 32);
    u32 a2 = (u32)a[1], a3 = (u32)(a[1] >> 32);
    u32 a4 = (u32)a[2], a5 = (u32)(a[2] >> 32);
    u32 a6 = (u32)a[3], a7 = (u32)(a[3] >> 32);
    u32 b0 = (u32)b[0], b1 = (u32)(b[0] >> 32);
    u32 b2 = (u32)b[1], b3 = (u32)(b[1] >> 32);
    u32 b4 = (u32)b[2], b5 = (u32)(b[2] >> 32);
    u32 b6 = (u32)b[3], b7 = (u32)(b[3] >> 32);
    u32 d0, d1, d2, d3, d4, d5, d6, d7, mask;
    asm(
        "sub.cc.u32 %0, %9, %17;\n\t"
        "subc.cc.u32 %1, %10, %18;\n\t"
        "subc.cc.u32 %2, %11, %19;\n\t"
        "subc.cc.u32 %3, %12, %20;\n\t"
        "subc.cc.u32 %4, %13, %21;\n\t"
        "subc.cc.u32 %5, %14, %22;\n\t"
        "subc.cc.u32 %6, %15, %23;\n\t"
        "subc.cc.u32 %7, %16, %24;\n\t"
        "subc.u32 %8, 0, 0;\n\t"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3),
          "=r"(d4), "=r"(d5), "=r"(d6), "=r"(d7), "=r"(mask)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7));
    u32 m0 = ((u32)m[0]) & mask, m1 = ((u32)(m[0] >> 32)) & mask;
    u32 m2 = ((u32)m[1]) & mask, m3 = ((u32)(m[1] >> 32)) & mask;
    u32 m4 = ((u32)m[2]) & mask, m5 = ((u32)(m[2] >> 32)) & mask;
    u32 m6 = ((u32)m[3]) & mask, m7 = ((u32)(m[3] >> 32)) & mask;
    u32 r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "add.cc.u32 %0, %8, %16;\n\t"
        "addc.cc.u32 %1, %9, %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t"
        "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t"
        "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t"
        "addc.u32 %7, %15, %23;\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(d0), "r"(d1), "r"(d2), "r"(d3), "r"(d4), "r"(d5), "r"(d6), "r"(d7),
          "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7));
    out[0] = (u64)r0 | ((u64)r1 << 32);
    out[1] = (u64)r2 | ((u64)r3 << 32);
    out[2] = (u64)r4 | ((u64)r5 << 32);
    out[3] = (u64)r6 | ((u64)r7 << 32);
#else
    u64 d[4];
    u64 borrow = 0;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u64 ai = a[i];
        u64 bi = b[i];
        u64 t = ai - bi;
        u64 b1 = (ai < bi) ? 1ULL : 0ULL;
        u64 r = t - borrow;
        u64 b2 = (t < borrow) ? 1ULL : 0ULL;
        d[i] = r;
        borrow = b1 + b2;
    }
    u64 mask = 0ULL - borrow;
    u128 carry = 0;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u128 s = (u128)d[i] + (u128)(m[i] & mask) + carry;
        out[i] = (u64)s;
        carry = s >> 64;
    }
#endif
}

BN254_HD void mod_neg_raw(const u64 a[4], u64 out[4], const u64 m[4]) {
    if ((a[0] | a[1] | a[2] | a[3]) == 0ULL) {
        out[0] = out[1] = out[2] = out[3] = 0ULL;
        return;
    }
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a[0], a1 = (u32)(a[0] >> 32);
    u32 a2 = (u32)a[1], a3 = (u32)(a[1] >> 32);
    u32 a4 = (u32)a[2], a5 = (u32)(a[2] >> 32);
    u32 a6 = (u32)a[3], a7 = (u32)(a[3] >> 32);
    u32 m0 = (u32)m[0], m1 = (u32)(m[0] >> 32);
    u32 m2 = (u32)m[1], m3 = (u32)(m[1] >> 32);
    u32 m4 = (u32)m[2], m5 = (u32)(m[2] >> 32);
    u32 m6 = (u32)m[3], m7 = (u32)(m[3] >> 32);
    u32 r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "sub.cc.u32 %0, %8, %16;\n\t"
        "subc.cc.u32 %1, %9, %17;\n\t"
        "subc.cc.u32 %2, %10, %18;\n\t"
        "subc.cc.u32 %3, %11, %19;\n\t"
        "subc.cc.u32 %4, %12, %20;\n\t"
        "subc.cc.u32 %5, %13, %21;\n\t"
        "subc.cc.u32 %6, %14, %22;\n\t"
        "subc.u32 %7, %15, %23;\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7),
          "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    out[0] = (u64)r0 | ((u64)r1 << 32);
    out[1] = (u64)r2 | ((u64)r3 << 32);
    out[2] = (u64)r4 | ((u64)r5 << 32);
    out[3] = (u64)r6 | ((u64)r7 << 32);
#else
    u64 borrow = 0;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u64 mi = m[i];
        u64 ai = a[i];
        u64 t = mi - ai;
        u64 b1 = (mi < ai) ? 1ULL : 0ULL;
        u64 r = t - borrow;
        u64 b2 = (t < borrow) ? 1ULL : 0ULL;
        out[i] = r;
        borrow = b1 + b2;
    }
#endif
}

// CIOS Montgomery multiplication: valid for 254-bit modulus (2*m < 2^255).
BN254_HD void cios_mul_raw(const u64 a[4], const u64 b[4], u64 out[4], const u64 m[4], u64 inv) {
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a[0], a1 = (u32)(a[0] >> 32);
    u32 a2 = (u32)a[1], a3 = (u32)(a[1] >> 32);
    u32 a4 = (u32)a[2], a5 = (u32)(a[2] >> 32);
    u32 a6 = (u32)a[3], a7 = (u32)(a[3] >> 32);
    u32 b32[8] = {
        (u32)b[0], (u32)(b[0] >> 32), (u32)b[1], (u32)(b[1] >> 32),
        (u32)b[2], (u32)(b[2] >> 32), (u32)b[3], (u32)(b[3] >> 32)
    };
    u32 m0 = (u32)m[0], m1 = (u32)(m[0] >> 32);
    u32 m2 = (u32)m[1], m3 = (u32)(m[1] >> 32);
    u32 m4 = (u32)m[2], m5 = (u32)(m[2] >> 32);
    u32 m6 = (u32)m[3], m7 = (u32)(m[3] >> 32);
    u32 inv32 = (u32)inv;
    u32 t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;

    BN254_UNROLL
    for (int i = 0; i < 8; i++) {
        u32 bi = b32[i];
        u32 t8 = 0;
        asm(
            "mad.lo.cc.u32 %0, %9, %17, %0;\n\t"
            "madc.lo.cc.u32 %1, %10, %17, %1;\n\t"
            "madc.lo.cc.u32 %2, %11, %17, %2;\n\t"
            "madc.lo.cc.u32 %3, %12, %17, %3;\n\t"
            "madc.lo.cc.u32 %4, %13, %17, %4;\n\t"
            "madc.lo.cc.u32 %5, %14, %17, %5;\n\t"
            "madc.lo.cc.u32 %6, %15, %17, %6;\n\t"
            "madc.lo.cc.u32 %7, %16, %17, %7;\n\t"
            "addc.u32 %8, 0, 0;\n\t"
            "mad.hi.cc.u32 %1, %9, %17, %1;\n\t"
            "madc.hi.cc.u32 %2, %10, %17, %2;\n\t"
            "madc.hi.cc.u32 %3, %11, %17, %3;\n\t"
            "madc.hi.cc.u32 %4, %12, %17, %4;\n\t"
            "madc.hi.cc.u32 %5, %13, %17, %5;\n\t"
            "madc.hi.cc.u32 %6, %14, %17, %6;\n\t"
            "madc.hi.cc.u32 %7, %15, %17, %7;\n\t"
            "madc.hi.u32 %8, %16, %17, %8;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
              "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7),
              "=r"(t8)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(a4), "r"(a5), "r"(a6), "r"(a7),
              "r"(bi));
        u32 k = t0 * inv32;
        asm(
            "mad.lo.cc.u32 %0, %17, %9, %0;\n\t"
            "madc.lo.cc.u32 %1, %17, %10, %1;\n\t"
            "madc.lo.cc.u32 %2, %17, %11, %2;\n\t"
            "madc.lo.cc.u32 %3, %17, %12, %3;\n\t"
            "madc.lo.cc.u32 %4, %17, %13, %4;\n\t"
            "madc.lo.cc.u32 %5, %17, %14, %5;\n\t"
            "madc.lo.cc.u32 %6, %17, %15, %6;\n\t"
            "madc.lo.cc.u32 %7, %17, %16, %7;\n\t"
            "addc.u32 %8, %8, 0;\n\t"
            "mad.hi.cc.u32 %0, %17, %9, %1;\n\t"
            "madc.hi.cc.u32 %1, %17, %10, %2;\n\t"
            "madc.hi.cc.u32 %2, %17, %11, %3;\n\t"
            "madc.hi.cc.u32 %3, %17, %12, %4;\n\t"
            "madc.hi.cc.u32 %4, %17, %13, %5;\n\t"
            "madc.hi.cc.u32 %5, %17, %14, %6;\n\t"
            "madc.hi.cc.u32 %6, %17, %15, %7;\n\t"
            "madc.hi.u32 %7, %17, %16, %8;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
              "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7),
              "+r"(t8)
            : "r"(m0), "r"(m1), "r"(m2), "r"(m3),
              "r"(m4), "r"(m5), "r"(m6), "r"(m7),
              "r"(k));
    }
    u64 r[4] = {
        (u64)t0 | ((u64)t1 << 32),
        (u64)t2 | ((u64)t3 << 32),
        (u64)t4 | ((u64)t5 << 32),
        (u64)t6 | ((u64)t7 << 32)
    };
    cond_sub_mod(r, m);
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    out[3] = r[3];
#else
    u64 r[4] = {0, 0, 0, 0};
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u128 bi = (u128)b[i];
        u128 c1 = 0;
        BN254_UNROLL
        for (int j = 0; j < 4; j++) {
            u128 acc = (u128)r[j] + (u128)a[j] * bi + c1;
            r[j] = (u64)acc;
            c1 = acc >> 64;
        }
        u128 k = (u128)(r[0] * inv);
        u128 c2 = ((u128)r[0] + k * (u128)m[0]) >> 64;
        BN254_UNROLL
        for (int j = 1; j < 4; j++) {
            u128 acc = (u128)r[j] + k * (u128)m[j] + c2;
            r[j - 1] = (u64)acc;
            c2 = acc >> 64;
        }
        r[3] = (u64)c1 + (u64)c2;
    }
    cond_sub_mod(r, m);
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    out[3] = r[3];
#endif
}

// ============================================================================
// 512-bit Multiplication, Dedicated Squaring, and Montgomery Reduction
// ============================================================================

#ifdef __CUDA_ARCH__

BN254_HD void mul_256x256_u32(const u32 a[8], const u32 b[8], u32 t[16]) {
    u32 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    u32 a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
    {
        u32 b0 = b[0];
        asm(
            "mul.lo.u32 %0, %9, %17;\n\t"
            "mul.lo.u32 %1, %10, %17;\n\t"
            "mul.lo.u32 %2, %11, %17;\n\t"
            "mul.lo.u32 %3, %12, %17;\n\t"
            "mul.lo.u32 %4, %13, %17;\n\t"
            "mul.lo.u32 %5, %14, %17;\n\t"
            "mul.lo.u32 %6, %15, %17;\n\t"
            "mul.lo.u32 %7, %16, %17;\n\t"
            "mad.hi.cc.u32 %1, %9, %17, %1;\n\t"
            "madc.hi.cc.u32 %2, %10, %17, %2;\n\t"
            "madc.hi.cc.u32 %3, %11, %17, %3;\n\t"
            "madc.hi.cc.u32 %4, %12, %17, %4;\n\t"
            "madc.hi.cc.u32 %5, %13, %17, %5;\n\t"
            "madc.hi.cc.u32 %6, %14, %17, %6;\n\t"
            "madc.hi.cc.u32 %7, %15, %17, %7;\n\t"
            "madc.hi.u32 %8, %16, %17, 0;\n\t"
            : "=r"(t[0]), "=r"(t[1]), "=r"(t[2]), "=r"(t[3]),
              "=r"(t[4]), "=r"(t[5]), "=r"(t[6]), "=r"(t[7]), "=r"(t[8])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
              "r"(b0));
    }
    BN254_UNROLL
    for (int i = 1; i < 8; i++) {
        u32 bi = b[i];
        asm(
            "mad.lo.cc.u32 %0, %9, %17, %0;\n\t"
            "madc.lo.cc.u32 %1, %10, %17, %1;\n\t"
            "madc.lo.cc.u32 %2, %11, %17, %2;\n\t"
            "madc.lo.cc.u32 %3, %12, %17, %3;\n\t"
            "madc.lo.cc.u32 %4, %13, %17, %4;\n\t"
            "madc.lo.cc.u32 %5, %14, %17, %5;\n\t"
            "madc.lo.cc.u32 %6, %15, %17, %6;\n\t"
            "madc.lo.cc.u32 %7, %16, %17, %7;\n\t"
            "addc.u32 %8, 0, 0;\n\t"
            "mad.hi.cc.u32 %1, %9, %17, %1;\n\t"
            "madc.hi.cc.u32 %2, %10, %17, %2;\n\t"
            "madc.hi.cc.u32 %3, %11, %17, %3;\n\t"
            "madc.hi.cc.u32 %4, %12, %17, %4;\n\t"
            "madc.hi.cc.u32 %5, %13, %17, %5;\n\t"
            "madc.hi.cc.u32 %6, %14, %17, %6;\n\t"
            "madc.hi.cc.u32 %7, %15, %17, %7;\n\t"
            "madc.hi.u32 %8, %16, %17, %8;\n\t"
            : "+r"(t[i + 0]), "+r"(t[i + 1]), "+r"(t[i + 2]), "+r"(t[i + 3]),
              "+r"(t[i + 4]), "+r"(t[i + 5]), "+r"(t[i + 6]), "+r"(t[i + 7]),
              "=r"(t[i + 8])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
              "r"(bi));
    }
}

// Symmetric 256-bit squaring: 56 off-diagonal IMADs + 15 adds + 16 diagonal IMADs = 72 IMADs.
BN254_HD void sqr_256_u32(const u32 a[8], u32 t[16]) {
    u32 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    u32 a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
    u32 t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
    // i = 0: a0 * a[1..7] -> t[1..8]
    asm(
        "mul.lo.u32 %0, %8, %9;\n\t"
        "mul.lo.u32 %1, %8, %10;\n\t"
        "mul.lo.u32 %2, %8, %11;\n\t"
        "mul.lo.u32 %3, %8, %12;\n\t"
        "mul.lo.u32 %4, %8, %13;\n\t"
        "mul.lo.u32 %5, %8, %14;\n\t"
        "mul.lo.u32 %6, %8, %15;\n\t"
        "mad.hi.cc.u32 %1, %8, %9, %1;\n\t"
        "madc.hi.cc.u32 %2, %8, %10, %2;\n\t"
        "madc.hi.cc.u32 %3, %8, %11, %3;\n\t"
        "madc.hi.cc.u32 %4, %8, %12, %4;\n\t"
        "madc.hi.cc.u32 %5, %8, %13, %5;\n\t"
        "madc.hi.cc.u32 %6, %8, %14, %6;\n\t"
        "madc.hi.u32 %7, %8, %15, 0;\n\t"
        : "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4),
          "=r"(t5), "=r"(t6), "=r"(t7), "=r"(t8)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    // i = 1: a1 * a[2..7] -> t[3..9]
    asm(
        "mad.lo.cc.u32 %0, %7, %8, %0;\n\t"
        "madc.lo.cc.u32 %1, %7, %9, %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %10, %2;\n\t"
        "madc.lo.cc.u32 %3, %7, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %7, %12, %4;\n\t"
        "madc.lo.cc.u32 %5, %7, %13, %5;\n\t"
        "addc.u32 %6, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %7, %8, %1;\n\t"
        "madc.hi.cc.u32 %2, %7, %9, %2;\n\t"
        "madc.hi.cc.u32 %3, %7, %10, %3;\n\t"
        "madc.hi.cc.u32 %4, %7, %11, %4;\n\t"
        "madc.hi.cc.u32 %5, %7, %12, %5;\n\t"
        "madc.hi.u32 %6, %7, %13, %6;\n\t"
        : "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "=r"(t9)
        : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    // i = 2: a2 * a[3..7] -> t[5..10]
    asm(
        "mad.lo.cc.u32 %0, %6, %7, %0;\n\t"
        "madc.lo.cc.u32 %1, %6, %8, %1;\n\t"
        "madc.lo.cc.u32 %2, %6, %9, %2;\n\t"
        "madc.lo.cc.u32 %3, %6, %10, %3;\n\t"
        "madc.lo.cc.u32 %4, %6, %11, %4;\n\t"
        "addc.u32 %5, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %6, %7, %1;\n\t"
        "madc.hi.cc.u32 %2, %6, %8, %2;\n\t"
        "madc.hi.cc.u32 %3, %6, %9, %3;\n\t"
        "madc.hi.cc.u32 %4, %6, %10, %4;\n\t"
        "madc.hi.u32 %5, %6, %11, %5;\n\t"
        : "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9), "=r"(t10)
        : "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    // i = 3: a3 * a[4..7] -> t[7..11]
    asm(
        "mad.lo.cc.u32 %0, %5, %6, %0;\n\t"
        "madc.lo.cc.u32 %1, %5, %7, %1;\n\t"
        "madc.lo.cc.u32 %2, %5, %8, %2;\n\t"
        "madc.lo.cc.u32 %3, %5, %9, %3;\n\t"
        "addc.u32 %4, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %5, %6, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
        "madc.hi.cc.u32 %3, %5, %8, %3;\n\t"
        "madc.hi.u32 %4, %5, %9, %4;\n\t"
        : "+r"(t7), "+r"(t8), "+r"(t9), "+r"(t10), "=r"(t11)
        : "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    // i = 4: a4 * a[5..7] -> t[9..12]
    asm(
        "mad.lo.cc.u32 %0, %4, %5, %0;\n\t"
        "madc.lo.cc.u32 %1, %4, %6, %1;\n\t"
        "madc.lo.cc.u32 %2, %4, %7, %2;\n\t"
        "addc.u32 %3, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %4, %5, %1;\n\t"
        "madc.hi.cc.u32 %2, %4, %6, %2;\n\t"
        "madc.hi.u32 %3, %4, %7, %3;\n\t"
        : "+r"(t9), "+r"(t10), "+r"(t11), "=r"(t12)
        : "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    // i = 5: a5 * a[6..7] -> t[11..13], i = 6: a6 * a7 -> t[13..14]
    asm(
        "mad.lo.cc.u32 %0, %4, %5, %0;\n\t"
        "madc.lo.cc.u32 %1, %4, %6, %1;\n\t"
        "addc.u32 %2, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %4, %5, %1;\n\t"
        "madc.hi.u32 %2, %4, %6, %2;\n\t"
        "mad.lo.cc.u32 %2, %5, %6, %2;\n\t"
        "madc.hi.u32 %3, %5, %6, 0;\n\t"
        : "+r"(t11), "+r"(t12), "=r"(t13), "=r"(t14)
        : "r"(a5), "r"(a6), "r"(a7));
    // Double off-diagonal sum (t[1..14] <<= 1 into t[1..15]) and add diagonal squares a[k]^2.
    asm(
        "add.cc.u32 %1, %1, %1;\n\t"
        "addc.cc.u32 %2, %2, %2;\n\t"
        "addc.cc.u32 %3, %3, %3;\n\t"
        "addc.cc.u32 %4, %4, %4;\n\t"
        "addc.cc.u32 %5, %5, %5;\n\t"
        "addc.cc.u32 %6, %6, %6;\n\t"
        "addc.cc.u32 %7, %7, %7;\n\t"
        "addc.cc.u32 %8, %8, %8;\n\t"
        "addc.cc.u32 %9, %9, %9;\n\t"
        "addc.cc.u32 %10, %10, %10;\n\t"
        "addc.cc.u32 %11, %11, %11;\n\t"
        "addc.cc.u32 %12, %12, %12;\n\t"
        "addc.cc.u32 %13, %13, %13;\n\t"
        "addc.cc.u32 %14, %14, %14;\n\t"
        "addc.u32 %15, 0, 0;\n\t"
        "mul.lo.u32 %0, %16, %16;\n\t"
        "mad.hi.cc.u32 %1, %16, %16, %1;\n\t"
        "madc.lo.cc.u32 %2, %17, %17, %2;\n\t"
        "madc.hi.cc.u32 %3, %17, %17, %3;\n\t"
        "madc.lo.cc.u32 %4, %18, %18, %4;\n\t"
        "madc.hi.cc.u32 %5, %18, %18, %5;\n\t"
        "madc.lo.cc.u32 %6, %19, %19, %6;\n\t"
        "madc.hi.cc.u32 %7, %19, %19, %7;\n\t"
        "madc.lo.cc.u32 %8, %20, %20, %8;\n\t"
        "madc.hi.cc.u32 %9, %20, %20, %9;\n\t"
        "madc.lo.cc.u32 %10, %21, %21, %10;\n\t"
        "madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
        "madc.lo.cc.u32 %12, %22, %22, %12;\n\t"
        "madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
        "madc.lo.cc.u32 %14, %23, %23, %14;\n\t"
        "madc.hi.u32 %15, %23, %23, %15;\n\t"
        : "=r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7),
          "+r"(t8), "+r"(t9), "+r"(t10), "+r"(t11),
          "+r"(t12), "+r"(t13), "+r"(t14), "=r"(t15)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    t[0] = t0; t[1] = t1; t[2] = t2; t[3] = t3;
    t[4] = t4; t[5] = t5; t[6] = t6; t[7] = t7;
    t[8] = t8; t[9] = t9; t[10] = t10; t[11] = t11;
    t[12] = t12; t[13] = t13; t[14] = t14; t[15] = t15;
}

// Montgomery reduction for any 512-bit integer T < m * 2^256 (m = BN254 q < 2^254).
BN254_HD void mont_red_512_u32(u32 t[16], const u64 m[4], u32 inv32, u64 out[4]) {
    u32 m0 = (u32)m[0], m1 = (u32)(m[0] >> 32);
    u32 m2 = (u32)m[1], m3 = (u32)(m[1] >> 32);
    u32 m4 = (u32)m[2], m5 = (u32)(m[2] >> 32);
    u32 m6 = (u32)m[3], m7 = (u32)(m[3] >> 32);
    u32 prev_c = 0;
    BN254_UNROLL
    for (int i = 0; i < 8; i++) {
        u32 k = t[i] * inv32;
        u32 next_c = 0;
        asm(
            "mad.lo.cc.u32 %0, %18, %10, %0;\n\t"
            "madc.lo.cc.u32 %1, %18, %11, %1;\n\t"
            "madc.lo.cc.u32 %2, %18, %12, %2;\n\t"
            "madc.lo.cc.u32 %3, %18, %13, %3;\n\t"
            "madc.lo.cc.u32 %4, %18, %14, %4;\n\t"
            "madc.lo.cc.u32 %5, %18, %15, %5;\n\t"
            "madc.lo.cc.u32 %6, %18, %16, %6;\n\t"
            "madc.lo.cc.u32 %7, %18, %17, %7;\n\t"
            "addc.cc.u32 %8, %8, %19;\n\t"
            "addc.u32 %9, 0, 0;\n\t"
            "mad.hi.cc.u32 %1, %18, %10, %1;\n\t"
            "madc.hi.cc.u32 %2, %18, %11, %2;\n\t"
            "madc.hi.cc.u32 %3, %18, %12, %3;\n\t"
            "madc.hi.cc.u32 %4, %18, %13, %4;\n\t"
            "madc.hi.cc.u32 %5, %18, %14, %5;\n\t"
            "madc.hi.cc.u32 %6, %18, %15, %6;\n\t"
            "madc.hi.cc.u32 %7, %18, %16, %7;\n\t"
            "madc.hi.cc.u32 %8, %18, %17, %8;\n\t"
            "addc.u32 %9, %9, 0;\n\t"
            : "+r"(t[i + 0]), "+r"(t[i + 1]), "+r"(t[i + 2]), "+r"(t[i + 3]),
              "+r"(t[i + 4]), "+r"(t[i + 5]), "+r"(t[i + 6]), "+r"(t[i + 7]),
              "+r"(t[i + 8]), "=r"(next_c)
            : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7),
              "r"(k), "r"(prev_c));
        prev_c = next_c;
    }
    u64 r[4] = {
        (u64)t[8]  | ((u64)t[9]  << 32),
        (u64)t[10] | ((u64)t[11] << 32),
        (u64)t[12] | ((u64)t[13] << 32),
        (u64)t[14] | ((u64)t[15] << 32)
    };
    cond_sub_mod(r, m);
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    out[3] = r[3];
}

#else

BN254_HD void mul_256x256_u64(const u64 a[4], const u64 b[4], u64 t[8]) {
    for (int i = 0; i < 8; i++) t[i] = 0;
    for (int i = 0; i < 4; i++) {
        u128 bi = (u128)b[i];
        u128 c = 0;
        for (int j = 0; j < 4; j++) {
            u128 acc = (u128)t[i + j] + (u128)a[j] * bi + c;
            t[i + j] = (u64)acc;
            c = acc >> 64;
        }
        t[i + 4] = (u64)c;
    }
}

BN254_HD void sqr_256_u64(const u64 a[4], u64 t[8]) {
    t[0] = 0;
    u128 c = 0;
    // Off-diagonal pairs
    u128 p01 = (u128)a[0] * (u128)a[1];
    t[1] = (u64)p01; c = p01 >> 64;
    u128 p02 = (u128)a[0] * (u128)a[2] + c;
    t[2] = (u64)p02; c = p02 >> 64;
    u128 p03 = (u128)a[0] * (u128)a[3] + c;
    t[3] = (u64)p03; t[4] = (u64)(p03 >> 64);

    u128 p12 = (u128)a[1] * (u128)a[2] + (u128)t[3];
    t[3] = (u64)p12; c = p12 >> 64;
    u128 p13 = (u128)a[1] * (u128)a[3] + (u128)t[4] + c;
    t[4] = (u64)p13; t[5] = (u64)(p13 >> 64);

    u128 p23 = (u128)a[2] * (u128)a[3] + (u128)t[5];
    t[5] = (u64)p23; t[6] = (u64)(p23 >> 64);
    t[7] = 0;

    // Double off-diagonal
    u64 carry = 0;
    for (int i = 1; i < 8; i++) {
        u64 nc = t[i] >> 63;
        t[i] = (t[i] << 1) | carry;
        carry = nc;
    }
    // Add diagonals
    u128 dc = 0;
    for (int i = 0; i < 4; i++) {
        u128 sq = (u128)a[i] * (u128)a[i];
        u128 s0 = (u128)t[2 * i] + (u64)sq + dc;
        t[2 * i] = (u64)s0;
        dc = s0 >> 64;
        u128 s1 = (u128)t[2 * i + 1] + (sq >> 64) + dc;
        t[2 * i + 1] = (u64)s1;
        dc = s1 >> 64;
    }
}

BN254_HD void mont_red_512_u64(u64 t[8], const u64 m[4], u64 inv, u64 out[4]) {
    u64 prev_c = 0;
    for (int i = 0; i < 4; i++) {
        u128 k = (u128)(t[i] * inv);
        u128 c = ((u128)t[i] + k * (u128)m[0]) >> 64;
        for (int j = 1; j < 4; j++) {
            u128 acc = (u128)t[i + j] + k * (u128)m[j] + c;
            t[i + j] = (u64)acc;
            c = acc >> 64;
        }
        u128 hi = (u128)t[i + 4] + (u128)prev_c + c;
        t[i + 4] = (u64)hi;
        prev_c = (u64)(hi >> 64);
    }
    u64 r[4] = {t[4], t[5], t[6], t[7]};
    cond_sub_mod(r, m);
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    out[3] = r[3];
}

#endif

// ---- Fp Operations ----

BN254_HD bool fp_is_canonical(const Fp& a) {
    Fp m = fq_mod();
    for (int i = 3; i >= 0; i--) {
        if (a.limbs[i] != m.limbs[i]) return a.limbs[i] < m.limbs[i];
    }
    return false;
}

BN254_HD bool fp_is_zero(const Fp& a) {
    return (a.limbs[0] | a.limbs[1] | a.limbs[2] | a.limbs[3]) == 0ULL;
}

BN254_HD bool fp_eq(const Fp& a, const Fp& b) {
    return ((a.limbs[0] ^ b.limbs[0]) | (a.limbs[1] ^ b.limbs[1]) |
            (a.limbs[2] ^ b.limbs[2]) | (a.limbs[3] ^ b.limbs[3])) == 0ULL;
}

BN254_HD Fp fp_add(const Fp& a, const Fp& b) {
    Fp out;
    Fp m = fq_mod();
    mod_add_raw(a.limbs, b.limbs, out.limbs, m.limbs);
    return out;
}

BN254_HD Fp fp_sub(const Fp& a, const Fp& b) {
    Fp out;
    Fp m = fq_mod();
    mod_sub_raw(a.limbs, b.limbs, out.limbs, m.limbs);
    return out;
}

BN254_HD Fp fp_dbl(const Fp& a) { return fp_add(a, a); }

BN254_HD Fp fp_neg(const Fp& a) {
    Fp out;
    Fp m = fq_mod();
    mod_neg_raw(a.limbs, out.limbs, m.limbs);
    return out;
}

BN254_HD Fp fp_mul(const Fp& a, const Fp& b) {
    Fp out;
    Fp m = fq_mod();
    cios_mul_raw(a.limbs, b.limbs, out.limbs, m.limbs, FQ_INV_VAL);
    return out;
}

BN254_HD Fp fp_sqr(const Fp& a) {
    Fp out;
    Fp m = fq_mod();
#ifdef __CUDA_ARCH__
    u32 a32[8] = {
        (u32)a.limbs[0], (u32)(a.limbs[0] >> 32),
        (u32)a.limbs[1], (u32)(a.limbs[1] >> 32),
        (u32)a.limbs[2], (u32)(a.limbs[2] >> 32),
        (u32)a.limbs[3], (u32)(a.limbs[3] >> 32)
    };
    u32 t[16];
    sqr_256_u32(a32, t);
    mont_red_512_u32(t, m.limbs, (u32)FQ_INV_VAL, out.limbs);
#else
    u64 t[8];
    sqr_256_u64(a.limbs, t);
    mont_red_512_u64(t, m.limbs, FQ_INV_VAL, out.limbs);
#endif
    return out;
}

BN254_DEV Fp fp_to_mont(const Fp& canon) { return fp_mul(canon, fp_r2()); }

BN254_DEV Fp fp_from_mont(const Fp& mont) {
    Fp one_raw{{1, 0, 0, 0}};
    return fp_mul(mont, one_raw);
}

BN254_DEV Fp fp_from_u64(u64 v) {
    Fp canon{{v, 0, 0, 0}};
    return fp_to_mont(canon);
}

BN254_HD Fp fp_cmov(const Fp& a, const Fp& b, bool cond) {
    u64 mask = cond ? ~0ULL : 0ULL;
    Fp out;
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        out.limbs[i] = (a.limbs[i] & ~mask) | (b.limbs[i] & mask);
    }
    return out;
}

// Modular inverse in Fp via 4-bit fixed window exponentiation: a^(q - 2).
BN254_NOINLINE Fp fp_inv(const Fp& a) {
    if (fp_is_zero(a)) return fp_zero();
    // q - 2 = 0x30644e72e131a029 b85045b68181585d 97816a916871ca8d 3c208c16d87cfd45
    const u64 exp[4] = {
        0x3c208c16d87cfd45ULL, 0x97816a916871ca8dULL,
        0xb85045b68181585dULL, 0x30644e72e131a029ULL};
    Fp tab[16];
    tab[0] = fp_one();
    tab[1] = a;
    for (int i = 2; i < 16; i++) {
        tab[i] = fp_mul(tab[i - 1], a);
    }
    // Top nibble (index 63) is 0x3.
    Fp res = tab[3];
    for (int nib = 62; nib >= 0; nib--) {
        res = fp_sqr(res);
        res = fp_sqr(res);
        res = fp_sqr(res);
        res = fp_sqr(res);
        u32 d = (u32)((exp[nib >> 4] >> ((nib & 15) * 4)) & 0xFU);
        if (d != 0) {
            res = fp_mul(res, tab[d]);
        }
    }
    return res;
}

// ---- Fr Operations ----

BN254_HD bool fr_is_zero(const Fr& a) {
    return (a.limbs[0] | a.limbs[1] | a.limbs[2] | a.limbs[3]) == 0ULL;
}

BN254_HD bool fr_is_one_canon(const Fr& a) {
    return a.limbs[0] == 1ULL && (a.limbs[1] | a.limbs[2] | a.limbs[3]) == 0ULL;
}

BN254_HD Fr fr_from_mont(const Fr& mont) {
    Fr out;
    const u64 one_raw[4] = {1ULL, 0ULL, 0ULL, 0ULL};
    Fr m = fr_mod();
    cios_mul_raw(mont.limbs, one_raw, out.limbs, m.limbs, FR_INV_VAL);
    return out;
}

BN254_HD Fr fr_to_mont(const Fr& canon) {
    Fr out;
    Fr r2 = fr_r2();
    Fr m = fr_mod();
    cios_mul_raw(canon.limbs, r2.limbs, out.limbs, m.limbs, FR_INV_VAL);
    return out;
}

BN254_HD Fr fr_add(const Fr& a, const Fr& b) {
    Fr out;
    Fr m = fr_mod();
    mod_add_raw(a.limbs, b.limbs, out.limbs, m.limbs);
    return out;
}

BN254_HD Fr fr_sub(const Fr& a, const Fr& b) {
    Fr out;
    Fr m = fr_mod();
    mod_sub_raw(a.limbs, b.limbs, out.limbs, m.limbs);
    return out;
}

BN254_HD Fr fr_mul_mont(const Fr& a, const Fr& b) {
    Fr out;
    Fr m = fr_mod();
    cios_mul_raw(a.limbs, b.limbs, out.limbs, m.limbs, FR_INV_VAL);
    return out;
}

// ============================================================================
// Fp2 Arithmetic: Fp[u] / (u^2 + 1)
// ============================================================================

BN254_HD Fp2 fp2_zero() { return Fp2{fp_zero(), fp_zero()}; }
BN254_HD Fp2 fp2_one() { return Fp2{fp_one(), fp_zero()}; }

BN254_HD bool fp2_is_zero(const Fp2& a) {
    return fp_is_zero(a.c0) && fp_is_zero(a.c1);
}

BN254_HD bool fp2_eq(const Fp2& a, const Fp2& b) {
    return fp_eq(a.c0, b.c0) && fp_eq(a.c1, b.c1);
}

BN254_HD Fp2 fp2_add(const Fp2& a, const Fp2& b) {
    return Fp2{fp_add(a.c0, b.c0), fp_add(a.c1, b.c1)};
}

BN254_HD Fp2 fp2_sub(const Fp2& a, const Fp2& b) {
    return Fp2{fp_sub(a.c0, b.c0), fp_sub(a.c1, b.c1)};
}

BN254_HD Fp2 fp2_dbl(const Fp2& a) {
    return Fp2{fp_dbl(a.c0), fp_dbl(a.c1)};
}

BN254_HD Fp2 fp2_neg(const Fp2& a) {
    return Fp2{fp_neg(a.c0), fp_neg(a.c1)};
}

BN254_HD Fp2 fp2_conj(const Fp2& a) {
    return Fp2{a.c0, fp_neg(a.c1)};
}

BN254_HD Fp2 fp2_mul_fp(const Fp2& a, const Fp& b) {
    return Fp2{fp_mul(a.c0, b), fp_mul(a.c1, b)};
}

// Fast (9*a + c) mod q for 0 <= a < q and 0 <= c <= q (so X = 9*a + c < 10*q).
// Uses reciprocal C = 0xa948e8c0U: k_est = umulhi(x_h, C) >> 28 satisfies
// 0 <= X - k_est * q < 2*q, requiring only a single cond_sub_mod.
BN254_HD Fp fp_mul9_plus_reduced(const Fp& a, const u64 c[4]) {
    Fp m = fq_mod();
    Fp out;
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a.limbs[0], a1 = (u32)(a.limbs[0] >> 32);
    u32 a2 = (u32)a.limbs[1], a3 = (u32)(a.limbs[1] >> 32);
    u32 a4 = (u32)a.limbs[2], a5 = (u32)(a.limbs[2] >> 32);
    u32 a6 = (u32)a.limbs[3], a7 = (u32)(a.limbs[3] >> 32);
    u32 c0 = (u32)c[0], c1 = (u32)(c[0] >> 32);
    u32 c2 = (u32)c[1], c3 = (u32)(c[1] >> 32);
    u32 c4 = (u32)c[2], c5 = (u32)(c[2] >> 32);
    u32 c6 = (u32)c[3], c7 = (u32)(c[3] >> 32);
    u32 x0, x1, x2, x3, x4, x5, x6, x7, x_hi;
    asm(
        "mad.lo.cc.u32 %0, %9, 9, %17;\n\t"
        "madc.lo.cc.u32 %1, %10, 9, %18;\n\t"
        "madc.lo.cc.u32 %2, %11, 9, %19;\n\t"
        "madc.lo.cc.u32 %3, %12, 9, %20;\n\t"
        "madc.lo.cc.u32 %4, %13, 9, %21;\n\t"
        "madc.lo.cc.u32 %5, %14, 9, %22;\n\t"
        "madc.lo.cc.u32 %6, %15, 9, %23;\n\t"
        "madc.lo.cc.u32 %7, %16, 9, %24;\n\t"
        "addc.u32 %8, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %9, 9, %1;\n\t"
        "madc.hi.cc.u32 %2, %10, 9, %2;\n\t"
        "madc.hi.cc.u32 %3, %11, 9, %3;\n\t"
        "madc.hi.cc.u32 %4, %12, 9, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, 9, %5;\n\t"
        "madc.hi.cc.u32 %6, %14, 9, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, 9, %7;\n\t"
        "madc.hi.u32 %8, %16, 9, %8;\n\t"
        : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3),
          "=r"(x4), "=r"(x5), "=r"(x6), "=r"(x7), "=r"(x_hi)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5), "r"(c6), "r"(c7));
    u32 x_h = (x_hi << 31) | (x7 >> 1);
    u32 k_est = __umulhi(x_h, 0xa948e8c0U) >> 28;
    u32 m0 = (u32)m.limbs[0], m1 = (u32)(m.limbs[0] >> 32);
    u32 m2 = (u32)m.limbs[1], m3 = (u32)(m.limbs[1] >> 32);
    u32 m4 = (u32)m.limbs[2], m5 = (u32)(m.limbs[2] >> 32);
    u32 m6 = (u32)m.limbs[3], m7 = (u32)(m.limbs[3] >> 32);
    u32 kq0, kq1, kq2, kq3, kq4, kq5, kq6, kq7;
    asm(
        "mul.lo.u32 %0, %8, %16;\n\t"
        "mul.lo.u32 %1, %9, %16;\n\t"
        "mul.lo.u32 %2, %10, %16;\n\t"
        "mul.lo.u32 %3, %11, %16;\n\t"
        "mul.lo.u32 %4, %12, %16;\n\t"
        "mul.lo.u32 %5, %13, %16;\n\t"
        "mul.lo.u32 %6, %14, %16;\n\t"
        "mul.lo.u32 %7, %15, %16;\n\t"
        "mad.hi.cc.u32 %1, %8, %16, %1;\n\t"
        "madc.hi.cc.u32 %2, %9, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %10, %16, %3;\n\t"
        "madc.hi.cc.u32 %4, %11, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %12, %16, %5;\n\t"
        "madc.hi.cc.u32 %6, %13, %16, %6;\n\t"
        "madc.hi.u32 %7, %14, %16, %7;\n\t"
        : "=r"(kq0), "=r"(kq1), "=r"(kq2), "=r"(kq3),
          "=r"(kq4), "=r"(kq5), "=r"(kq6), "=r"(kq7)
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7),
          "r"(k_est));
    // Since 0 <= X - k_est*q < 2*q < 2^255 < 2^256, low 256 bits are exact.
    u32 r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "sub.cc.u32 %0, %8, %16;\n\t"
        "subc.cc.u32 %1, %9, %17;\n\t"
        "subc.cc.u32 %2, %10, %18;\n\t"
        "subc.cc.u32 %3, %11, %19;\n\t"
        "subc.cc.u32 %4, %12, %20;\n\t"
        "subc.cc.u32 %5, %13, %21;\n\t"
        "subc.cc.u32 %6, %14, %22;\n\t"
        "subc.u32 %7, %15, %23;\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6), "r"(x7),
          "r"(kq0), "r"(kq1), "r"(kq2), "r"(kq3), "r"(kq4), "r"(kq5), "r"(kq6), "r"(kq7));
    out.limbs[0] = (u64)r0 | ((u64)r1 << 32);
    out.limbs[1] = (u64)r2 | ((u64)r3 << 32);
    out.limbs[2] = (u64)r4 | ((u64)r5 << 32);
    out.limbs[3] = (u64)r6 | ((u64)r7 << 32);
    cond_sub_mod(out.limbs, m.limbs);
#else
    u64 x[4];
    u128 carry = 0;
    for (int i = 0; i < 4; i++) {
        u128 s = (u128)a.limbs[i] * 9U + (u128)c[i] + carry;
        x[i] = (u64)s;
        carry = s >> 64;
    }
    u32 x_hi = (u32)carry;
    u32 x7 = (u32)(x[3] >> 32);
    u32 x_h = (x_hi << 31) | (x7 >> 1);
    u64 k_est = (((u64)x_h * 0xa948e8c0ULL) >> 32) >> 28;
    u64 kq[4];
    u128 kc = 0;
    for (int i = 0; i < 4; i++) {
        u128 p = (u128)m.limbs[i] * k_est + kc;
        kq[i] = (u64)p;
        kc = p >> 64;
    }
    u64 borrow = 0;
    for (int i = 0; i < 4; i++) {
        u64 xi = x[i], qi = kq[i];
        u64 t = xi - qi;
        u64 b1 = (xi < qi) ? 1ULL : 0ULL;
        u64 r = t - borrow;
        u64 b2 = (t < borrow) ? 1ULL : 0ULL;
        out.limbs[i] = r;
        borrow = b1 + b2;
    }
    cond_sub_mod(out.limbs, m.limbs);
#endif
    return out;
}

// Nonresidue xi = 9 + u: (c0 + u*c1)*(9 + u) = (9*c0 - c1) + u*(9*c1 + c0)
// Uses 9*c0 + (q - c1) and 9*c1 + c0: 2 cond_sub_mod total instead of 10.
BN254_HD Fp2 fp2_mul_by_xi(const Fp2& a) {
    Fp m = fq_mod();
    u64 q_minus_c1[4];
#ifdef __CUDA_ARCH__
    u32 a0 = (u32)a.c1.limbs[0], a1 = (u32)(a.c1.limbs[0] >> 32);
    u32 a2 = (u32)a.c1.limbs[1], a3 = (u32)(a.c1.limbs[1] >> 32);
    u32 a4 = (u32)a.c1.limbs[2], a5 = (u32)(a.c1.limbs[2] >> 32);
    u32 a6 = (u32)a.c1.limbs[3], a7 = (u32)(a.c1.limbs[3] >> 32);
    u32 m0 = (u32)m.limbs[0], m1 = (u32)(m.limbs[0] >> 32);
    u32 m2 = (u32)m.limbs[1], m3 = (u32)(m.limbs[1] >> 32);
    u32 m4 = (u32)m.limbs[2], m5 = (u32)(m.limbs[2] >> 32);
    u32 m6 = (u32)m.limbs[3], m7 = (u32)(m.limbs[3] >> 32);
    u32 r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "sub.cc.u32 %0, %8, %16;\n\t"
        "subc.cc.u32 %1, %9, %17;\n\t"
        "subc.cc.u32 %2, %10, %18;\n\t"
        "subc.cc.u32 %3, %11, %19;\n\t"
        "subc.cc.u32 %4, %12, %20;\n\t"
        "subc.cc.u32 %5, %13, %21;\n\t"
        "subc.cc.u32 %6, %14, %22;\n\t"
        "subc.u32 %7, %15, %23;\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7),
          "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    q_minus_c1[0] = (u64)r0 | ((u64)r1 << 32);
    q_minus_c1[1] = (u64)r2 | ((u64)r3 << 32);
    q_minus_c1[2] = (u64)r4 | ((u64)r5 << 32);
    q_minus_c1[3] = (u64)r6 | ((u64)r7 << 32);
#else
    u64 borrow = 0;
    for (int i = 0; i < 4; i++) {
        u64 mi = m.limbs[i], ai = a.c1.limbs[i];
        u64 t = mi - ai;
        u64 b1 = (mi < ai) ? 1ULL : 0ULL;
        u64 r = t - borrow;
        u64 b2 = (t < borrow) ? 1ULL : 0ULL;
        q_minus_c1[i] = r;
        borrow = b1 + b2;
    }
#endif
    return Fp2{
        fp_mul9_plus_reduced(a.c0, q_minus_c1),
        fp_mul9_plus_reduced(a.c1, a.c0.limbs)};
}

// Lazy 2-reduction Karatsuba Fp2 multiplication:
//   p0 = a0 * b0, p1 = a1 * b1, p2 = (a0 + a1) * (b0 + b1)   (3 x 256x256 muls)
//   re = p0 - p1 + (p0 < p1 ? q * 2^256 : 0) < q * 2^256
//   im = p2 - p0 - p1 = a0*b1 + a1*b0 < 2*q^2 < q * 2^256
//   out = (mont_red_512(re), mont_red_512(im))               (2 reductions vs 3)
BN254_HD Fp2 fp2_mul(const Fp2& a, const Fp2& b) {
    Fp m = fq_mod();
    Fp2 out;
#ifdef __CUDA_ARCH__
    u32 a0[8] = {
        (u32)a.c0.limbs[0], (u32)(a.c0.limbs[0] >> 32), (u32)a.c0.limbs[1], (u32)(a.c0.limbs[1] >> 32),
        (u32)a.c0.limbs[2], (u32)(a.c0.limbs[2] >> 32), (u32)a.c0.limbs[3], (u32)(a.c0.limbs[3] >> 32)
    };
    u32 a1[8] = {
        (u32)a.c1.limbs[0], (u32)(a.c1.limbs[0] >> 32), (u32)a.c1.limbs[1], (u32)(a.c1.limbs[1] >> 32),
        (u32)a.c1.limbs[2], (u32)(a.c1.limbs[2] >> 32), (u32)a.c1.limbs[3], (u32)(a.c1.limbs[3] >> 32)
    };
    u32 b0[8] = {
        (u32)b.c0.limbs[0], (u32)(b.c0.limbs[0] >> 32), (u32)b.c0.limbs[1], (u32)(b.c0.limbs[1] >> 32),
        (u32)b.c0.limbs[2], (u32)(b.c0.limbs[2] >> 32), (u32)b.c0.limbs[3], (u32)(b.c0.limbs[3] >> 32)
    };
    u32 b1[8] = {
        (u32)b.c1.limbs[0], (u32)(b.c1.limbs[0] >> 32), (u32)b.c1.limbs[1], (u32)(b.c1.limbs[1] >> 32),
        (u32)b.c1.limbs[2], (u32)(b.c1.limbs[2] >> 32), (u32)b.c1.limbs[3], (u32)(b.c1.limbs[3] >> 32)
    };
    // Unreduced sums sa = a0 + a1 < 2q < 2^255, sb = b0 + b1 < 2q < 2^255.
    u32 sa[8], sb[8];
    asm(
        "add.cc.u32 %0, %8, %16;\n\t"
        "addc.cc.u32 %1, %9, %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t"
        "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t"
        "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t"
        "addc.u32 %7, %15, %23;\n\t"
        : "=r"(sa[0]), "=r"(sa[1]), "=r"(sa[2]), "=r"(sa[3]),
          "=r"(sa[4]), "=r"(sa[5]), "=r"(sa[6]), "=r"(sa[7])
        : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a0[4]), "r"(a0[5]), "r"(a0[6]), "r"(a0[7]),
          "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "r"(a1[4]), "r"(a1[5]), "r"(a1[6]), "r"(a1[7]));
    asm(
        "add.cc.u32 %0, %8, %16;\n\t"
        "addc.cc.u32 %1, %9, %17;\n\t"
        "addc.cc.u32 %2, %10, %18;\n\t"
        "addc.cc.u32 %3, %11, %19;\n\t"
        "addc.cc.u32 %4, %12, %20;\n\t"
        "addc.cc.u32 %5, %13, %21;\n\t"
        "addc.cc.u32 %6, %14, %22;\n\t"
        "addc.u32 %7, %15, %23;\n\t"
        : "=r"(sb[0]), "=r"(sb[1]), "=r"(sb[2]), "=r"(sb[3]),
          "=r"(sb[4]), "=r"(sb[5]), "=r"(sb[6]), "=r"(sb[7])
        : "r"(b0[0]), "r"(b0[1]), "r"(b0[2]), "r"(b0[3]), "r"(b0[4]), "r"(b0[5]), "r"(b0[6]), "r"(b0[7]),
          "r"(b1[0]), "r"(b1[1]), "r"(b1[2]), "r"(b1[3]), "r"(b1[4]), "r"(b1[5]), "r"(b1[6]), "r"(b1[7]));

    u32 p0[16], p1[16], p2[16];
    mul_256x256_u32(a0, b0, p0);
    mul_256x256_u32(a1, b1, p1);
    mul_256x256_u32(sa, sb, p2);

    // im = p2 - p0 - p1 (non-negative, < 2*q^2 < q * 2^256).
    asm(
        "sub.cc.u32 %0, %0, %16;\n\t"
        "subc.cc.u32 %1, %1, %17;\n\t"
        "subc.cc.u32 %2, %2, %18;\n\t"
        "subc.cc.u32 %3, %3, %19;\n\t"
        "subc.cc.u32 %4, %4, %20;\n\t"
        "subc.cc.u32 %5, %5, %21;\n\t"
        "subc.cc.u32 %6, %6, %22;\n\t"
        "subc.cc.u32 %7, %7, %23;\n\t"
        "subc.cc.u32 %8, %8, %24;\n\t"
        "subc.cc.u32 %9, %9, %25;\n\t"
        "subc.cc.u32 %10, %10, %26;\n\t"
        "subc.cc.u32 %11, %11, %27;\n\t"
        "subc.cc.u32 %12, %12, %28;\n\t"
        "subc.cc.u32 %13, %13, %29;\n\t"
        "subc.cc.u32 %14, %14, %30;\n\t"
        "subc.u32 %15, %15, %31;\n\t"
        : "+r"(p2[0]), "+r"(p2[1]), "+r"(p2[2]), "+r"(p2[3]),
          "+r"(p2[4]), "+r"(p2[5]), "+r"(p2[6]), "+r"(p2[7]),
          "+r"(p2[8]), "+r"(p2[9]), "+r"(p2[10]), "+r"(p2[11]),
          "+r"(p2[12]), "+r"(p2[13]), "+r"(p2[14]), "+r"(p2[15])
        : "r"(p0[0]), "r"(p0[1]), "r"(p0[2]), "r"(p0[3]),
          "r"(p0[4]), "r"(p0[5]), "r"(p0[6]), "r"(p0[7]),
          "r"(p0[8]), "r"(p0[9]), "r"(p0[10]), "r"(p0[11]),
          "r"(p0[12]), "r"(p0[13]), "r"(p0[14]), "r"(p0[15]));
    asm(
        "sub.cc.u32 %0, %0, %16;\n\t"
        "subc.cc.u32 %1, %1, %17;\n\t"
        "subc.cc.u32 %2, %2, %18;\n\t"
        "subc.cc.u32 %3, %3, %19;\n\t"
        "subc.cc.u32 %4, %4, %20;\n\t"
        "subc.cc.u32 %5, %5, %21;\n\t"
        "subc.cc.u32 %6, %6, %22;\n\t"
        "subc.cc.u32 %7, %7, %23;\n\t"
        "subc.cc.u32 %8, %8, %24;\n\t"
        "subc.cc.u32 %9, %9, %25;\n\t"
        "subc.cc.u32 %10, %10, %26;\n\t"
        "subc.cc.u32 %11, %11, %27;\n\t"
        "subc.cc.u32 %12, %12, %28;\n\t"
        "subc.cc.u32 %13, %13, %29;\n\t"
        "subc.cc.u32 %14, %14, %30;\n\t"
        "subc.u32 %15, %15, %31;\n\t"
        : "+r"(p2[0]), "+r"(p2[1]), "+r"(p2[2]), "+r"(p2[3]),
          "+r"(p2[4]), "+r"(p2[5]), "+r"(p2[6]), "+r"(p2[7]),
          "+r"(p2[8]), "+r"(p2[9]), "+r"(p2[10]), "+r"(p2[11]),
          "+r"(p2[12]), "+r"(p2[13]), "+r"(p2[14]), "+r"(p2[15])
        : "r"(p1[0]), "r"(p1[1]), "r"(p1[2]), "r"(p1[3]),
          "r"(p1[4]), "r"(p1[5]), "r"(p1[6]), "r"(p1[7]),
          "r"(p1[8]), "r"(p1[9]), "r"(p1[10]), "r"(p1[11]),
          "r"(p1[12]), "r"(p1[13]), "r"(p1[14]), "r"(p1[15]));

    // re = p0 - p1; if borrow, add q * 2^256 to upper 8 limbs p0[8..15].
    u32 mask;
    asm(
        "sub.cc.u32 %0, %0, %17;\n\t"
        "subc.cc.u32 %1, %1, %18;\n\t"
        "subc.cc.u32 %2, %2, %19;\n\t"
        "subc.cc.u32 %3, %3, %20;\n\t"
        "subc.cc.u32 %4, %4, %21;\n\t"
        "subc.cc.u32 %5, %5, %22;\n\t"
        "subc.cc.u32 %6, %6, %23;\n\t"
        "subc.cc.u32 %7, %7, %24;\n\t"
        "subc.cc.u32 %8, %8, %25;\n\t"
        "subc.cc.u32 %9, %9, %26;\n\t"
        "subc.cc.u32 %10, %10, %27;\n\t"
        "subc.cc.u32 %11, %11, %28;\n\t"
        "subc.cc.u32 %12, %12, %29;\n\t"
        "subc.cc.u32 %13, %13, %30;\n\t"
        "subc.cc.u32 %14, %14, %31;\n\t"
        "subc.cc.u32 %15, %15, %32;\n\t"
        "subc.u32 %16, 0, 0;\n\t"
        : "+r"(p0[0]), "+r"(p0[1]), "+r"(p0[2]), "+r"(p0[3]),
          "+r"(p0[4]), "+r"(p0[5]), "+r"(p0[6]), "+r"(p0[7]),
          "+r"(p0[8]), "+r"(p0[9]), "+r"(p0[10]), "+r"(p0[11]),
          "+r"(p0[12]), "+r"(p0[13]), "+r"(p0[14]), "+r"(p0[15]),
          "=r"(mask)
        : "r"(p1[0]), "r"(p1[1]), "r"(p1[2]), "r"(p1[3]),
          "r"(p1[4]), "r"(p1[5]), "r"(p1[6]), "r"(p1[7]),
          "r"(p1[8]), "r"(p1[9]), "r"(p1[10]), "r"(p1[11]),
          "r"(p1[12]), "r"(p1[13]), "r"(p1[14]), "r"(p1[15]));
    u32 m0 = ((u32)m.limbs[0]) & mask, m1 = ((u32)(m.limbs[0] >> 32)) & mask;
    u32 m2 = ((u32)m.limbs[1]) & mask, m3 = ((u32)(m.limbs[1] >> 32)) & mask;
    u32 m4 = ((u32)m.limbs[2]) & mask, m5 = ((u32)(m.limbs[2] >> 32)) & mask;
    u32 m6 = ((u32)m.limbs[3]) & mask, m7 = ((u32)(m.limbs[3] >> 32)) & mask;
    asm(
        "add.cc.u32 %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32 %7, %7, %15;\n\t"
        : "+r"(p0[8]), "+r"(p0[9]), "+r"(p0[10]), "+r"(p0[11]),
          "+r"(p0[12]), "+r"(p0[13]), "+r"(p0[14]), "+r"(p0[15])
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7));

    mont_red_512_u32(p0, m.limbs, (u32)FQ_INV_VAL, out.c0.limbs);
    mont_red_512_u32(p2, m.limbs, (u32)FQ_INV_VAL, out.c1.limbs);
#else
    u64 sa[4], sb[4];
    u128 ca = 0, cb = 0;
    for (int i = 0; i < 4; i++) {
        u128 s1 = (u128)a.c0.limbs[i] + (u128)a.c1.limbs[i] + ca;
        sa[i] = (u64)s1; ca = s1 >> 64;
        u128 s2 = (u128)b.c0.limbs[i] + (u128)b.c1.limbs[i] + cb;
        sb[i] = (u64)s2; cb = s2 >> 64;
    }
    u64 p0[8], p1[8], p2[8];
    mul_256x256_u64(a.c0.limbs, b.c0.limbs, p0);
    mul_256x256_u64(a.c1.limbs, b.c1.limbs, p1);
    mul_256x256_u64(sa, sb, p2);

    u64 b_im = 0;
    for (int i = 0; i < 8; i++) {
        u64 t = p2[i] - p0[i];
        u64 b1 = (p2[i] < p0[i]) ? 1ULL : 0ULL;
        u64 r = t - b_im;
        u64 b2 = (t < b_im) ? 1ULL : 0ULL;
        p2[i] = r; b_im = b1 + b2;
    }
    b_im = 0;
    for (int i = 0; i < 8; i++) {
        u64 t = p2[i] - p1[i];
        u64 b1 = (p2[i] < p1[i]) ? 1ULL : 0ULL;
        u64 r = t - b_im;
        u64 b2 = (t < b_im) ? 1ULL : 0ULL;
        p2[i] = r; b_im = b1 + b2;
    }
    u64 b_re = 0;
    for (int i = 0; i < 8; i++) {
        u64 t = p0[i] - p1[i];
        u64 b1 = (p0[i] < p1[i]) ? 1ULL : 0ULL;
        u64 r = t - b_re;
        u64 b2 = (t < b_re) ? 1ULL : 0ULL;
        p0[i] = r; b_re = b1 + b2;
    }
    if (b_re) {
        u128 c = 0;
        for (int i = 0; i < 4; i++) {
            u128 s = (u128)p0[i + 4] + (u128)m.limbs[i] + c;
            p0[i + 4] = (u64)s; c = s >> 64;
        }
    }
    mont_red_512_u64(p0, m.limbs, FQ_INV_VAL, out.c0.limbs);
    mont_red_512_u64(p2, m.limbs, FQ_INV_VAL, out.c1.limbs);
#endif
    return out;
}

BN254_HD Fp2 fp2_sqr(const Fp2& a) {
    Fp s = fp_add(a.c0, a.c1);
    Fp d = fp_sub(a.c0, a.c1);
    Fp two_a0 = fp_dbl(a.c0);
    return Fp2{fp_mul(s, d), fp_mul(two_a0, a.c1)};
}

BN254_NOINLINE Fp2 fp2_inv(const Fp2& a) {
    if (fp2_is_zero(a)) return fp2_zero();
    Fp norm = fp_add(fp_sqr(a.c0), fp_sqr(a.c1));
    Fp inv_norm = fp_inv(norm);
    return Fp2{fp_mul(a.c0, inv_norm), fp_mul(fp_neg(a.c1), inv_norm)};
}

BN254_DEV Fp2 fp2_frob(const Fp2& a, int power) {
    return (power & 1) ? fp2_conj(a) : a;
}

// ============================================================================
// Fp6 Arithmetic: Fp2[v] / (v^3 - xi)
// ============================================================================

BN254_HD Fp6 fp6_zero() { return Fp6{fp2_zero(), fp2_zero(), fp2_zero()}; }
BN254_HD Fp6 fp6_one() { return Fp6{fp2_one(), fp2_zero(), fp2_zero()}; }

BN254_HD Fp6 fp6_add(const Fp6& a, const Fp6& b) {
    return Fp6{fp2_add(a.c0, b.c0), fp2_add(a.c1, b.c1), fp2_add(a.c2, b.c2)};
}

BN254_HD Fp6 fp6_sub(const Fp6& a, const Fp6& b) {
    return Fp6{fp2_sub(a.c0, b.c0), fp2_sub(a.c1, b.c1), fp2_sub(a.c2, b.c2)};
}

BN254_HD Fp6 fp6_dbl(const Fp6& a) {
    return Fp6{fp2_dbl(a.c0), fp2_dbl(a.c1), fp2_dbl(a.c2)};
}

BN254_HD Fp6 fp6_neg(const Fp6& a) {
    return Fp6{fp2_neg(a.c0), fp2_neg(a.c1), fp2_neg(a.c2)};
}

BN254_HD Fp6 fp6_mul_by_v(const Fp6& a) {
    return Fp6{fp2_mul_by_xi(a.c2), a.c0, a.c1};
}

BN254_HD Fp6 fp6_mul_by_fp2(const Fp6& a, const Fp2& b) {
    return Fp6{fp2_mul(a.c0, b), fp2_mul(a.c1, b), fp2_mul(a.c2, b)};
}

BN254_HD Fp6 fp6_mul(const Fp6& a, const Fp6& b) {
    Fp2 v0 = fp2_mul(a.c0, b.c0);
    Fp2 v1 = fp2_mul(a.c1, b.c1);
    Fp2 v2 = fp2_mul(a.c2, b.c2);

    Fp2 s12 = fp2_sub(fp2_sub(fp2_mul(fp2_add(a.c1, a.c2), fp2_add(b.c1, b.c2)), v1), v2);
    Fp2 c0 = fp2_add(v0, fp2_mul_by_xi(s12));

    Fp2 s01 = fp2_sub(fp2_sub(fp2_mul(fp2_add(a.c0, a.c1), fp2_add(b.c0, b.c1)), v0), v1);
    Fp2 c1 = fp2_add(s01, fp2_mul_by_xi(v2));

    Fp2 s02 = fp2_sub(fp2_sub(fp2_mul(fp2_add(a.c0, a.c2), fp2_add(b.c0, b.c2)), v0), v2);
    Fp2 c2 = fp2_add(s02, v1);

    return Fp6{c0, c1, c2};
}

BN254_DEV Fp6 fp6_sqr(const Fp6& a) {
    Fp2 s0 = fp2_sqr(a.c0);
    Fp2 ab = fp2_mul(a.c0, a.c1);
    Fp2 s1 = fp2_dbl(ab);
    Fp2 s2 = fp2_sqr(fp2_add(fp2_sub(a.c0, a.c1), a.c2));
    Fp2 bc = fp2_mul(a.c1, a.c2);
    Fp2 s3 = fp2_dbl(bc);
    Fp2 s4 = fp2_sqr(a.c2);

    Fp2 c0 = fp2_add(s0, fp2_mul_by_xi(s3));
    Fp2 c1 = fp2_add(s1, fp2_mul_by_xi(s4));
    Fp2 c2 = fp2_sub(fp2_sub(fp2_add(fp2_add(s1, s2), s3), s0), s4);
    return Fp6{c0, c1, c2};
}

BN254_HD Fp6 fp6_mul_by_01(const Fp6& a, const Fp2& c0, const Fp2& c1) {
    Fp2 a_a = fp2_mul(a.c0, c0);
    Fp2 b_b = fp2_mul(a.c1, c1);

    Fp2 t1 = fp2_mul(c1, fp2_add(a.c1, a.c2));
    t1 = fp2_sub(t1, b_b);
    t1 = fp2_mul_by_xi(t1);
    t1 = fp2_add(t1, a_a);

    Fp2 t3 = fp2_mul(c0, fp2_add(a.c0, a.c2));
    t3 = fp2_sub(t3, a_a);
    t3 = fp2_add(t3, b_b);

    Fp2 t2 = fp2_mul(fp2_add(c0, c1), fp2_add(a.c0, a.c1));
    t2 = fp2_sub(t2, a_a);
    t2 = fp2_sub(t2, b_b);

    return Fp6{t1, t2, t3};
}

inline Fp6 fp6_inv(const Fp6& a) {
    Fp2 t0 = fp2_sub(fp2_sqr(a.c0), fp2_mul_by_xi(fp2_mul(a.c1, a.c2)));
    Fp2 t1 = fp2_sub(fp2_mul_by_xi(fp2_sqr(a.c2)), fp2_mul(a.c0, a.c1));
    Fp2 t2 = fp2_sub(fp2_sqr(a.c1), fp2_mul(a.c0, a.c2));
    Fp2 norm = fp2_add(
        fp2_mul(a.c0, t0),
        fp2_mul_by_xi(fp2_add(fp2_mul(a.c2, t1), fp2_mul(a.c1, t2))));
    Fp2 norm_inv = fp2_inv(norm);
    return Fp6{fp2_mul(t0, norm_inv), fp2_mul(t1, norm_inv), fp2_mul(t2, norm_inv)};
}

inline Fp2 fp6_frob_c1(int power) {
    switch (power & 3) {
        case 1: return Fp2{
            {{0xb5773b104563ab30ULL, 0x347f91c8a9aa6454ULL, 0x7a007127242e0991ULL, 0x1956bcd8118214ecULL}},
            {{0x6e849f1ea0aa4757ULL, 0xaa1c7b6d89f89141ULL, 0xb6e713cdfae0ca3aULL, 0x26694fbb4e82ebc3ULL}}};
        case 2: return Fp2{
            {{0x3350c88e13e80b9cULL, 0x7dce557cdb5e56b9ULL, 0x6001b4b8b615564aULL, 0x2682e617020217e0ULL}},
            {{0ULL, 0ULL, 0ULL, 0ULL}}};
        case 3: return Fp2{
            {{0xc9af22f716ad6badULL, 0xb311782a4aa662b2ULL, 0x19eeaf64e248c7f4ULL, 0x20273e77e3439f82ULL}},
            {{0xacc02860f7ce93acULL, 0x3933d5817ba76b4cULL, 0x69e6188b446c8467ULL, 0x0a46036d4417cc55ULL}}};
        default: return fp2_one();
    }
}

inline Fp2 fp6_frob_c2(int power) {
    switch (power & 3) {
        case 1: return Fp2{
            {{0x7361d77f843abe92ULL, 0xa5bb2bd3273411fbULL, 0x9c941f314b3e2399ULL, 0x15df9cddbb9fd3ecULL}},
            {{0x5dddfd154bd8c949ULL, 0x62cb29a5a4445b60ULL, 0x37bc870a0c7dd2b9ULL, 0x24830a9d3171f0fdULL}}};
        case 2: return Fp2{
            {{0x71930c11d782e155ULL, 0xa6bb947cffbe3323ULL, 0xaa303344d4741444ULL, 0x2c3b3f0d26594943ULL}},
            {{0ULL, 0ULL, 0ULL, 0ULL}}};
        case 3: return Fp2{
            {{0x448a93a57b6762dfULL, 0xbfd62df528fdeadfULL, 0xd858f5d00e9bd47aULL, 0x06b03d4d3476ec58ULL}},
            {{0x2b19daf4bcc936d1ULL, 0xa1a54e7a56f4299fULL, 0xb533eee05adeaef1ULL, 0x170c812b84dda0b2ULL}}};
        default: return fp2_one();
    }
}

inline Fp6 fp6_frob(const Fp6& a, int power) {
    Fp2 c0 = fp2_frob(a.c0, power);
    Fp2 c1 = fp2_mul(fp2_frob(a.c1, power), fp6_frob_c1(power));
    Fp2 c2 = fp2_mul(fp2_frob(a.c2, power), fp6_frob_c2(power));
    return Fp6{c0, c1, c2};
}

// ============================================================================
// Fp12 Arithmetic: Fp6[w] / (w^2 - v)
// ============================================================================

BN254_HD Fp12 fp12_zero() { return Fp12{fp6_zero(), fp6_zero()}; }
BN254_HD Fp12 fp12_one() { return Fp12{fp6_one(), fp6_zero()}; }

BN254_DEV bool fp12_eq(const Fp12& a, const Fp12& b) {
    return fp2_eq(a.c0.c0, b.c0.c0) && fp2_eq(a.c0.c1, b.c0.c1) &&
           fp2_eq(a.c0.c2, b.c0.c2) && fp2_eq(a.c1.c0, b.c1.c0) &&
           fp2_eq(a.c1.c1, b.c1.c1) && fp2_eq(a.c1.c2, b.c1.c2);
}

BN254_DEV bool fp12_is_zero(const Fp12& a) {
    return fp2_is_zero(a.c0.c0) && fp2_is_zero(a.c0.c1) &&
           fp2_is_zero(a.c0.c2) && fp2_is_zero(a.c1.c0) &&
           fp2_is_zero(a.c1.c1) && fp2_is_zero(a.c1.c2);
}

inline Fp12 fp12_conjugate(const Fp12& a) {
    return Fp12{a.c0, fp6_neg(a.c1)};
}

BN254_NOINLINE Fp12 fp12_mul(const Fp12& a, const Fp12& b) {
    Fp6 v0 = fp6_mul(a.c0, b.c0);
    Fp6 v1 = fp6_mul(a.c1, b.c1);
    Fp6 c1 = fp6_sub(fp6_sub(fp6_mul(fp6_add(a.c0, a.c1), fp6_add(b.c0, b.c1)), v0), v1);
    Fp6 c0 = fp6_add(v0, fp6_mul_by_v(v1));
    return Fp12{c0, c1};
}

BN254_NOINLINE Fp12 fp12_sqr(const Fp12& a) {
    Fp6 ab = fp6_mul(a.c0, a.c1);
    Fp6 c0_p_c1 = fp6_add(a.c0, a.c1);
    Fp6 c0_p_c1v = fp6_add(a.c0, fp6_mul_by_v(a.c1));
    Fp6 prod = fp6_mul(c0_p_c1, c0_p_c1v);
    Fp6 c0 = fp6_sub(fp6_sub(prod, ab), fp6_mul_by_v(ab));
    Fp6 c1 = fp6_dbl(ab);
    return Fp12{c0, c1};
}

BN254_HD void fp12_mul_by_034(Fp12& f, const Fp2& c0, const Fp2& c3, const Fp2& c4) {
    Fp6 a{fp2_mul(f.c0.c0, c0), fp2_mul(f.c0.c1, c0), fp2_mul(f.c0.c2, c0)};
    Fp6 b = fp6_mul_by_01(f.c1, c3, c4);
    Fp2 c0_p_c3 = fp2_add(c0, c3);
    Fp6 e = fp6_mul_by_01(fp6_add(f.c0, f.c1), c0_p_c3, c4);
    f.c1 = fp6_sub(e, fp6_add(a, b));
    f.c0 = fp6_add(fp6_mul_by_v(b), a);
}

inline void fp4_sqr_pair(const Fp2& a, const Fp2& b, Fp2& o0, Fp2& o1) {
    Fp2 ab = fp2_mul(a, b);
    Fp2 prod = fp2_mul(fp2_add(a, b), fp2_add(a, fp2_mul_by_xi(b)));
    o0 = fp2_sub(fp2_sub(prod, ab), fp2_mul_by_xi(ab));
    o1 = fp2_dbl(ab);
}

inline Fp12 fp12_cyclotomic_sqr(const Fp12& f) {
    Fp2 t0, t1, t2, t3, t4, t5;
    fp4_sqr_pair(f.c0.c0, f.c1.c1, t0, t1);
    fp4_sqr_pair(f.c1.c0, f.c0.c2, t2, t3);
    fp4_sqr_pair(f.c0.c1, f.c1.c2, t4, t5);

    Fp12 out;
    out.c0.c0 = fp2_add(fp2_dbl(fp2_sub(t0, f.c0.c0)), t0);
    out.c1.c1 = fp2_add(fp2_dbl(fp2_add(t1, f.c1.c1)), t1);
    Fp2 xi_t5 = fp2_mul_by_xi(t5);
    out.c1.c0 = fp2_add(fp2_dbl(fp2_add(f.c1.c0, xi_t5)), xi_t5);
    out.c0.c2 = fp2_add(fp2_dbl(fp2_sub(t4, f.c0.c2)), t4);
    out.c0.c1 = fp2_add(fp2_dbl(fp2_sub(t2, f.c0.c1)), t2);
    out.c1.c2 = fp2_add(fp2_dbl(fp2_add(f.c1.c2, t3)), t3);
    return out;
}

inline Fp12 fp12_inv(const Fp12& f) {
    Fp6 v0 = fp6_sqr(f.c0);
    Fp6 v1 = fp6_sqr(f.c1);
    Fp6 denom = fp6_sub(v0, fp6_mul_by_v(v1));
    Fp6 inv = fp6_inv(denom);
    return Fp12{fp6_mul(f.c0, inv), fp6_neg(fp6_mul(f.c1, inv))};
}

inline Fp2 fp12_frob_c1(int power) {
    switch (power & 3) {
        case 1: return Fp2{
            {{0xaf9ba69633144907ULL, 0xca6b1d7387afb78aULL, 0x11bded5ef08a2087ULL, 0x02f34d751a1f3a7cULL}},
            {{0xa222ae234c492d72ULL, 0xd00f02a4565de15bULL, 0xdc2ff3a253dfc926ULL, 0x10a75716b3899551ULL}}};
        case 2: return Fp2{
            {{0xca8d800500fa1bf2ULL, 0xf0c5d61468b39769ULL, 0x0e201271ad0d4418ULL, 0x04290f65bad856e6ULL}},
            {{0ULL, 0ULL, 0ULL, 0ULL}}};
        case 3: return Fp2{
            {{0x365316184e46d97dULL, 0x0af7129ed4c96d9fULL, 0x659da72fca1009b5ULL, 0x08116d8983a20d23ULL}},
            {{0xb1df4af7c39c1939ULL, 0x3d9f02878a73bf7fULL, 0x9b2220928caf0ae0ULL, 0x26684515eff054a6ULL}}};
        default: return fp2_one();
    }
}

inline Fp12 fp12_frob(const Fp12& a, int power) {
    Fp6 c0 = fp6_frob(a.c0, power);
    Fp6 c1 = fp6_mul_by_fp2(fp6_frob(a.c1, power), fp12_frob_c1(power));
    return Fp12{c0, c1};
}

// Bitmask representation of BN254 parameter u = 4965661367192848881 in NAF
// (bit 62 is +1; bits 0..61 encoded in U_NAF_POS / U_NAF_NEG).
enum : u64 {
    U_NAF_POS = 0x050a14044a890a01ULL,
    U_NAF_NEG = 0x0020815000200010ULL,
};

inline Fp12 fp12_exp_by_neg_x(const Fp12& f) {
    Fp12 f_inv = fp12_conjugate(f);
    Fp12 res = f;
    for (int i = 61; i >= 0; i--) {
        res = fp12_cyclotomic_sqr(res);
        u64 bit = 1ULL << i;
        if (U_NAF_POS & bit) {
            res = fp12_mul(res, f);
        } else if (U_NAF_NEG & bit) {
            res = fp12_mul(res, f_inv);
        }
    }
    return fp12_conjugate(res);
}

inline Fp12 fp12_final_exp(const Fp12& f) {
    if (fp12_is_zero(f)) return fp12_zero();
    Fp12 f1 = fp12_conjugate(f);
    Fp12 f2 = fp12_inv(f);
    Fp12 r = fp12_mul(f1, f2);
    r = fp12_mul(fp12_frob(r, 2), r);

    Fp12 y0 = fp12_exp_by_neg_x(r);
    Fp12 y1 = fp12_cyclotomic_sqr(y0);
    Fp12 y2 = fp12_cyclotomic_sqr(y1);
    Fp12 y3 = fp12_mul(y2, y1);
    Fp12 y4 = fp12_exp_by_neg_x(y3);
    Fp12 y5 = fp12_cyclotomic_sqr(y4);
    Fp12 y6 = fp12_exp_by_neg_x(y5);
    Fp12 y3_inv = fp12_conjugate(y3);
    Fp12 y6_inv = fp12_conjugate(y6);
    Fp12 y7 = fp12_mul(y6_inv, y4);
    Fp12 y8 = fp12_mul(y7, y3_inv);
    Fp12 y9 = fp12_mul(y8, y1);
    Fp12 y10 = fp12_mul(y8, y4);
    Fp12 y11 = fp12_mul(y10, r);
    Fp12 y12 = fp12_frob(y9, 1);
    Fp12 y13 = fp12_mul(y12, y11);
    Fp12 y8_f2 = fp12_frob(y8, 2);
    Fp12 y14 = fp12_mul(y8_f2, y13);
    Fp12 r_inv = fp12_conjugate(r);
    Fp12 y15 = fp12_frob(fp12_mul(r_inv, y9), 3);
    return fp12_mul(y15, y14);
}

// ============================================================================
// G1 Curve Operations (Jacobian + Affine)
// ============================================================================

BN254_HD G1Affine g1_aff_zero() { return G1Affine{fp_zero(), fp_zero(), 1U, 0U}; }
BN254_HD G1Jac g1_jac_zero() { return G1Jac{fp_zero(), fp_one(), fp_zero()}; }

BN254_HD bool g1_jac_is_zero(const G1Jac& p) { return fp_is_zero(p.z); }

BN254_HD G1Affine g1_aff_neg(const G1Affine& p) {
    if (p.infinity) return p;
    return G1Affine{p.x, fp_neg(p.y), 0U, 0U};
}

BN254_HD G1Jac g1_aff_to_jac(const G1Affine& p) {
    if (p.infinity) return g1_jac_zero();
    return G1Jac{p.x, p.y, fp_one()};
}

BN254_DEV G1Affine g1_jac_to_aff(const G1Jac& p) {
    if (fp_is_zero(p.z)) return g1_aff_zero();
    Fp z_inv = fp_inv(p.z);
    Fp z_inv2 = fp_sqr(z_inv);
    return G1Affine{fp_mul(p.x, z_inv2), fp_mul(p.y, fp_mul(z_inv2, z_inv)), 0U, 0U};
}

BN254_DEV void g1_dbl_in_place(G1Jac& p) {
    if (fp_is_zero(p.z)) return;
    Fp a = fp_sqr(p.x);
    Fp b = fp_sqr(p.y);
    Fp c = fp_sqr(b);
    Fp d = fp_dbl(fp_sub(fp_sub(fp_sqr(fp_add(p.x, b)), a), c));
    Fp e = fp_add(fp_dbl(a), a);
    Fp f = fp_sqr(e);
    Fp x3 = fp_sub(f, fp_dbl(d));
    Fp eight_c = fp_dbl(fp_dbl(fp_dbl(c)));
    Fp y3 = fp_sub(fp_mul(e, fp_sub(d, x3)), eight_c);
    Fp z3 = fp_dbl(fp_mul(p.y, p.z));
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

BN254_DEV void g1_add_mixed_in_place(G1Jac& p, const G1Affine& other) {
    if (other.infinity) return;
    if (fp_is_zero(p.z)) {
        p.x = other.x;
        p.y = other.y;
        p.z = fp_one();
        return;
    }
    Fp z1z1 = fp_sqr(p.z);
    Fp u2 = fp_mul(other.x, z1z1);
    Fp s2 = fp_mul(fp_mul(other.y, p.z), z1z1);
    if (fp_eq(p.x, u2)) {
        if (fp_eq(p.y, s2)) {
            g1_dbl_in_place(p);
        } else {
            p = g1_jac_zero();
        }
        return;
    }
    Fp h = fp_sub(u2, p.x);
    Fp hh = fp_sqr(h);
    Fp i = fp_dbl(fp_dbl(hh));
    Fp j = fp_mul(h, i);
    Fp r = fp_dbl(fp_sub(s2, p.y));
    Fp v = fp_mul(p.x, i);
    Fp x3 = fp_sub(fp_sub(fp_sqr(r), j), fp_dbl(v));
    Fp y3 = fp_sub(fp_mul(r, fp_sub(v, x3)), fp_mul(fp_dbl(p.y), j));
    Fp z3 = fp_sub(fp_sub(fp_sqr(fp_add(p.z, h)), z1z1), hh);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

BN254_DEV void g1_add_in_place(G1Jac& p, const G1Jac& other) {
    if (fp_is_zero(other.z)) return;
    if (fp_is_zero(p.z)) {
        p = other;
        return;
    }
    Fp z1z1 = fp_sqr(p.z);
    Fp z2z2 = fp_sqr(other.z);
    Fp u1 = fp_mul(p.x, z2z2);
    Fp u2 = fp_mul(other.x, z1z1);
    Fp s1 = fp_mul(fp_mul(p.y, other.z), z2z2);
    Fp s2 = fp_mul(fp_mul(other.y, p.z), z1z1);
    if (fp_eq(u1, u2)) {
        if (fp_eq(s1, s2)) {
            g1_dbl_in_place(p);
        } else {
            p = g1_jac_zero();
        }
        return;
    }
    Fp h = fp_sub(u2, u1);
    Fp i = fp_sqr(fp_dbl(h));
    Fp j = fp_mul(h, i);
    Fp r = fp_dbl(fp_sub(s2, s1));
    Fp v = fp_mul(u1, i);
    Fp x3 = fp_sub(fp_sub(fp_sqr(r), j), fp_dbl(v));
    Fp y3 = fp_sub(fp_mul(r, fp_sub(v, x3)), fp_mul(fp_dbl(s1), j));
    Fp z3 = fp_mul(fp_sub(fp_sub(fp_sqr(fp_add(p.z, other.z)), z1z1), z2z2), h);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

// ============================================================================
// G2 Curve Operations (Jacobian + Affine + Frobenius)
// ============================================================================

BN254_HD G2Affine g2_aff_zero() { return G2Affine{fp2_zero(), fp2_zero(), 1U, 0U}; }
BN254_HD G2Jac g2_jac_zero() { return G2Jac{fp2_zero(), fp2_one(), fp2_zero()}; }

BN254_HD bool g2_jac_is_zero(const G2Jac& p) { return fp2_is_zero(p.z); }

BN254_HD G2Affine g2_aff_neg(const G2Affine& p) {
    if (p.infinity) return p;
    return G2Affine{p.x, fp2_neg(p.y), 0U, 0U};
}

BN254_HD G2Jac g2_aff_to_jac(const G2Affine& p) {
    if (p.infinity) return g2_jac_zero();
    return G2Jac{p.x, p.y, fp2_one()};
}

BN254_DEV G2Affine g2_jac_to_aff(const G2Jac& p) {
    if (fp2_is_zero(p.z)) return g2_aff_zero();
    Fp2 z_inv = fp2_inv(p.z);
    Fp2 z_inv2 = fp2_sqr(z_inv);
    return G2Affine{fp2_mul(p.x, z_inv2), fp2_mul(p.y, fp2_mul(z_inv2, z_inv)), 0U, 0U};
}

BN254_DEV void g2_dbl_in_place(G2Jac& p) {
    if (fp2_is_zero(p.z)) return;
    Fp2 a = fp2_sqr(p.x);
    Fp2 b = fp2_sqr(p.y);
    Fp2 c = fp2_sqr(b);
    Fp2 d = fp2_dbl(fp2_sub(fp2_sub(fp2_sqr(fp2_add(p.x, b)), a), c));
    Fp2 e = fp2_add(fp2_dbl(a), a);
    Fp2 f = fp2_sqr(e);
    Fp2 x3 = fp2_sub(f, fp2_dbl(d));
    Fp2 eight_c = fp2_dbl(fp2_dbl(fp2_dbl(c)));
    Fp2 y3 = fp2_sub(fp2_mul(e, fp2_sub(d, x3)), eight_c);
    Fp2 z3 = fp2_dbl(fp2_mul(p.y, p.z));
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

BN254_DEV void g2_add_mixed_in_place(G2Jac& p, const G2Affine& other) {
    if (other.infinity) return;
    if (fp2_is_zero(p.z)) {
        p.x = other.x;
        p.y = other.y;
        p.z = fp2_one();
        return;
    }
    Fp2 z1z1 = fp2_sqr(p.z);
    Fp2 u2 = fp2_mul(other.x, z1z1);
    Fp2 s2 = fp2_mul(other.y, fp2_mul(p.z, z1z1));
    if (fp2_eq(p.x, u2)) {
        if (fp2_eq(p.y, s2)) {
            g2_dbl_in_place(p);
        } else {
            p = g2_jac_zero();
        }
        return;
    }
    Fp2 h = fp2_sub(u2, p.x);
    Fp2 hh = fp2_sqr(h);
    Fp2 i = fp2_dbl(fp2_dbl(hh));
    Fp2 j = fp2_mul(h, i);
    Fp2 r = fp2_dbl(fp2_sub(s2, p.y));
    Fp2 v = fp2_mul(p.x, i);
    Fp2 x3 = fp2_sub(fp2_sub(fp2_sqr(r), j), fp2_dbl(v));
    Fp2 y3 = fp2_sub(fp2_mul(r, fp2_sub(v, x3)), fp2_mul(fp2_dbl(p.y), j));
    Fp2 z3 = fp2_sub(fp2_sub(fp2_sqr(fp2_add(p.z, h)), z1z1), hh);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

BN254_DEV void g2_add_in_place(G2Jac& p, const G2Jac& other) {
    if (fp2_is_zero(other.z)) return;
    if (fp2_is_zero(p.z)) {
        p = other;
        return;
    }
    Fp2 z1z1 = fp2_sqr(p.z);
    Fp2 z2z2 = fp2_sqr(other.z);
    Fp2 u1 = fp2_mul(p.x, z2z2);
    Fp2 u2 = fp2_mul(other.x, z1z1);
    Fp2 s1 = fp2_mul(p.y, fp2_mul(other.z, z2z2));
    Fp2 s2 = fp2_mul(other.y, fp2_mul(p.z, z1z1));
    if (fp2_eq(u1, u2)) {
        if (fp2_eq(s1, s2)) {
            g2_dbl_in_place(p);
        } else {
            p = g2_jac_zero();
        }
        return;
    }
    Fp2 h = fp2_sub(u2, u1);
    Fp2 i = fp2_sqr(fp2_dbl(h));
    Fp2 j = fp2_mul(h, i);
    Fp2 r = fp2_dbl(fp2_sub(s2, s1));
    Fp2 v = fp2_mul(u1, i);
    Fp2 x3 = fp2_sub(fp2_sub(fp2_sqr(r), j), fp2_dbl(v));
    Fp2 y3 = fp2_sub(fp2_mul(r, fp2_sub(v, x3)), fp2_mul(fp2_dbl(s1), j));
    Fp2 z3 = fp2_mul(fp2_sub(fp2_sub(fp2_sqr(fp2_add(p.z, other.z)), z1z1), z2z2), h);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

BN254_HD Fp2 twist_mul_by_q_x() {
    return Fp2{
        {{0xb5773b104563ab30ULL, 0x347f91c8a9aa6454ULL, 0x7a007127242e0991ULL, 0x1956bcd8118214ecULL}},
        {{0x6e849f1ea0aa4757ULL, 0xaa1c7b6d89f89141ULL, 0xb6e713cdfae0ca3aULL, 0x26694fbb4e82ebc3ULL}}};
}

BN254_HD Fp2 twist_mul_by_q_y() {
    return Fp2{
        {{0xe4bbdd0c2936b629ULL, 0xbb30f162e133bacbULL, 0x31a9d1b6f9645366ULL, 0x253570bea500f8ddULL}},
        {{0xa1d77ce45ffe77c7ULL, 0x07affd117826d1dbULL, 0x6d16bd27bb7edc6bULL, 0x2c87200285defeccULL}}};
}

BN254_HD Fp2 g2_coeff_b() {
    return Fp2{
        {{0x3bf938e377b802a8ULL, 0x020b1b273633535dULL, 0x26b7edf049755260ULL, 0x2514c6324384a86dULL}},
        {{0x38e7ecccd1dcff67ULL, 0x65f0b37d93ce0d3eULL, 0xd749d0dd22ac00aaULL, 0x0141b9ce4a688d4dULL}}};
}

BN254_DEV G2Affine psi_g2(const G2Affine& q) {
    if (q.infinity) return q;
    return G2Affine{
        fp2_mul(fp2_conj(q.x), twist_mul_by_q_x()),
        fp2_mul(fp2_conj(q.y), twist_mul_by_q_y()),
        0U,
        0U};
}

BN254_DEV G2Affine psi2_g2(const G2Affine& q) {
    if (q.infinity) return q;
    return G2Affine{fp2_mul_fp(q.x, fp_beta()), fp2_neg(q.y), 0U, 0U};
}

BN254_DEV bool g1_is_valid_point(const G1Affine& p) {
    if (p.infinity) return true;
    if (!fp_is_canonical(p.x) || !fp_is_canonical(p.y)) return false;
    if (fp_is_zero(p.x) && fp_is_zero(p.y)) return false;
    Fp x2 = fp_sqr(p.x);
    Fp x3 = fp_mul(x2, p.x);
    Fp three = fp_add(fp_one(), fp_dbl(fp_one()));
    return fp_eq(fp_sqr(p.y), fp_add(x3, three));
}

BN254_DEV bool g2_jac_eq_internal(const G2Jac& a, const G2Jac& b) {
    bool az = fp2_is_zero(a.z);
    bool bz = fp2_is_zero(b.z);
    if (az || bz) return az == bz;
    Fp2 z1z1 = fp2_sqr(a.z);
    Fp2 z2z2 = fp2_sqr(b.z);
    if (!fp2_eq(fp2_mul(a.x, z2z2), fp2_mul(b.x, z1z1))) return false;
    Fp2 s1 = fp2_mul(a.y, fp2_mul(b.z, z2z2));
    Fp2 s2 = fp2_mul(b.y, fp2_mul(a.z, z1z1));
    return fp2_eq(s1, s2);
}

BN254_DEV bool g2_is_valid_point(const G2Affine& q) {
    if (q.infinity) return true;
    if (!fp_is_canonical(q.x.c0) || !fp_is_canonical(q.x.c1) ||
        !fp_is_canonical(q.y.c0) || !fp_is_canonical(q.y.c1)) {
        return false;
    }
    if (fp2_is_zero(q.x) && fp2_is_zero(q.y)) return false;
    Fp2 x2 = fp2_sqr(q.x);
    Fp2 x3 = fp2_mul(x2, q.x);
    if (!fp2_eq(fp2_sqr(q.y), fp2_add(x3, g2_coeff_b()))) return false;

    // Subgroup check: [u + 1]Q + psi([u]Q) + psi^2([u]Q) == [2]*psi^3([u]Q).
    // Uses U_NAF bitmasks and keeps at most 2 G2Jac live to cut register pressure.
    G2Jac u_q = g2_aff_to_jac(q);
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int i = 61; i >= 0; i--) {
        g2_dbl_in_place(u_q);
        u64 bit = 1ULL << i;
        if ((U_NAF_POS | U_NAF_NEG) & bit) {
            G2Affine pt = q;
            if (U_NAF_NEG & bit) pt.y = fp2_neg(pt.y);
            g2_add_mixed_in_place(u_q, pt);
        }
    }
    // Compute p1 = psi([u]Q), then fold [u]Q -> lhs = [u]Q + psi^2([u]Q) + Q + p1,
    // and transform p1 in-place -> rhs = [2]*psi^2(p1).
    G2Jac p1{fp2_mul(fp2_conj(u_q.x), twist_mul_by_q_x()),
             fp2_mul(fp2_conj(u_q.y), twist_mul_by_q_y()),
             fp2_conj(u_q.z)};
    {
        G2Jac p2{fp2_mul_fp(u_q.x, fp_beta()), fp2_neg(u_q.y), u_q.z};
        g2_add_in_place(u_q, p2);
    }
    g2_add_mixed_in_place(u_q, q);
    g2_add_in_place(u_q, p1);
    p1.x = fp2_mul_fp(p1.x, fp_beta());
    p1.y = fp2_neg(p1.y);
    g2_dbl_in_place(p1);
    return g2_jac_eq_internal(u_q, p1);
}

// ============================================================================
// GLV Decompositions (G1 2D + G2 4D Frobenius)
// ============================================================================

BN254_DEV u128 mul_4x3_round_shift_256(const u64 k[4], const u64 g[3]) {
    u64 prod[7] = {0, 0, 0, (1ULL << 63), 0, 0, 0};
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        u128 ki = (u128)k[i];
        u128 carry = 0;
        BN254_UNROLL
        for (int j = 0; j < 3; j++) {
            u128 acc = ki * (u128)g[j] + (u128)prod[i + j] + carry;
            prod[i + j] = (u64)acc;
            carry = acc >> 64;
        }
        int idx = i + 3;
        while (carry != 0) {
            u128 acc = (u128)prod[idx] + carry;
            prod[idx] = (u64)acc;
            carry = acc >> 64;
            idx++;
        }
    }
    return (u128)prod[4] | ((u128)prod[5] << 64);
}

struct G1GlvDecomp {
    u128 m0;
    u128 m1;
    bool neg0;
    bool neg1;
};

BN254_DEV G1GlvDecomp g1_glv_decompose(const Fr& canon_s) {
    const u128 G1_C0 = ((u128)0x6f4d8248eeb859fcULL << 64) | 0x8211bbeb7d4f1128ULL;
    const u128 G1_C1 = (u128)0x89d3256894d213e3ULL;
    const u128 G1_C2 = ((u128)0x6f4d8248eeb859fdULL << 64) | 0x0be4e1541221250bULL;
    const u64 G1_G1[3] = {0x5398fd0300ff6565ULL, 0x4ccef014a773d2d2ULL, 0x2ULL};
    const u64 G1_G2[3] = {0xd91d232ec7e0b3d7ULL, 0x2ULL, 0x0ULL};

    if (fr_is_zero(canon_s)) return G1GlvDecomp{0, 0, false, false};
    if (fr_is_one_canon(canon_s)) return G1GlvDecomp{1, 0, false, false};

    u128 k_lo = (u128)canon_s.limbs[0] | ((u128)canon_s.limbs[1] << 64);
    u128 b1 = mul_4x3_round_shift_256(canon_s.limbs, G1_G1);
    u128 b2 = mul_4x3_round_shift_256(canon_s.limbs, G1_G2);

    i128 k1 = (i128)(k_lo - b1 * G1_C0 - b2 * G1_C1);
    i128 k2 = (i128)(b1 * G1_C1 - b2 * G1_C2);

    bool n0 = k1 < 0;
    bool n1 = k2 < 0;
    u128 m0 = n0 ? (u128)(-(u128)k1) : (u128)k1;
    u128 m1 = n1 ? (u128)(-(u128)k2) : (u128)k2;
    return G1GlvDecomp{m0, m1, n0, n1};
}

// Packed G1 JSF representation: 8 x 4-bit digits per u32 word (68 bytes vs 130 bytes)
// to minimize register/local-memory pressure.
struct G1Jsf {
    u32 packed[17];
    int len;
    bool is_one;
};

BN254_HD uint8_t g1_jsf_get(const G1Jsf& jsf, int i) {
    return (uint8_t)((jsf.packed[i >> 3] >> ((i & 7) << 2)) & 0xFU);
}

BN254_DEV G1Jsf g1_glv_jsf(const Fr& canon_s) {
    G1Jsf out{};
    out.len = 0;
    out.is_one = false;
    if (fr_is_zero(canon_s)) return out;
    if (fr_is_one_canon(canon_s)) {
        out.is_one = true;
        return out;
    }
    G1GlvDecomp d = g1_glv_decompose(canon_s);
    int s1 = d.neg0 ? -1 : 1;
    int s2 = d.neg1 ? -1 : 1;
    u128 m0 = d.m0;
    u128 m1 = d.m1;
    while (m0 != 0 || m1 != 0) {
        int u0 = 0;
        if (m0 & 1U) {
            u0 = ((m0 & 3U) == 1U) ? 1 : -1;
            if (((m0 & 7U) == 3U || (m0 & 7U) == 5U) && (m1 & 3U) == 2U) u0 = -u0;
        }
        int u1 = 0;
        if (m1 & 1U) {
            u1 = ((m1 & 3U) == 1U) ? 1 : -1;
            if (((m1 & 7U) == 3U || (m1 & 7U) == 5U) && (m0 & 3U) == 2U) u1 = -u1;
        }
        int d1 = u0 * s1;
        int d2 = u1 * s2;
        u32 code = (u32)((d1 + 1) * 3 + (d2 + 1));
        int pos = out.len++;
        out.packed[pos >> 3] |= (code << ((pos & 7) << 2));
        m0 = (u128)((i128)m0 - (i128)u0) >> 1;
        m1 = (u128)((i128)m1 - (i128)u1) >> 1;
    }
    return out;
}

struct G2GlvDecomp {
    u64 mags[4];
    bool neg[4];
    int max_bits;
    bool is_one;
};

BN254_DEV G2GlvDecomp g2_glv_decompose(const Fr& canon_s) {
    const u64 U = 4965661367192848881ULL;
    const i128 BASIS[4][4] = {
        {(i128)(2 * U + 1), 0, (i128)(2 * U), 1},
        {(i128)(2 * U), (i128)(U + 1), -(i128)U, (i128)U},
        {(i128)(U + 1), (i128)U, (i128)U, -(i128)(2 * U)},
        {(i128)(2 * U + 1), -(i128)U, -(i128)(U + 1), -(i128)U},
    };
    const u64 G2_G[4][3] = {
        {0x2dff291532e42728ULL, 0x55b4ca7ba3e5577fULL, 0x9e80318ab0d92b95ULL},
        {0x46f4bda995d51bb1ULL, 0x08e5da66fc7184aeULL, 0x9e80318ab0d92b93ULL},
        {0xd91d232ec7e0b3d7ULL, 0x2ULL, 0x0ULL},
        {0xc170977dcef3cd3fULL, 0x55b4ca7ba3e5577dULL, 0x9e80318ab0d92b95ULL},
    };

    G2GlvDecomp out{};
    if (fr_is_zero(canon_s)) return out;
    if (fr_is_one_canon(canon_s)) {
        out.mags[0] = 1ULL;
        out.max_bits = 1;
        out.is_one = true;
        return out;
    }

    u128 k_lo = (u128)canon_s.limbs[0] | ((u128)canon_s.limbs[1] << 64);
    u128 qs[4];
    BN254_UNROLL
    for (int i = 0; i < 4; i++) {
        qs[i] = mul_4x3_round_shift_256(canon_s.limbs, G2_G[i]);
    }
    u64 uni = 0;
    BN254_UNROLL
    for (int j = 0; j < 4; j++) {
        u128 acc = (j == 0) ? k_lo : (u128)0;
        BN254_UNROLL
        for (int i = 0; i < 4; i++) {
            acc -= qs[i] * (u128)BASIS[i][j];
        }
        i128 kj = (i128)acc;
        out.neg[j] = kj < 0;
        u64 mag = (u64)(out.neg[j] ? (u128)(-(u128)kj) : (u128)kj);
        out.mags[j] = mag;
        uni |= mag;
    }
    int bits = 0;
    if (uni != 0) {
#ifdef __CUDA_ARCH__
        bits = 64 - __clzll((unsigned long long)uni);
#else
        bits = 64 - __builtin_clzll(uni);
#endif
    }
    out.max_bits = bits;
    return out;
}

// 2-pair 4D-JSF for G2 scalar multiplication (density 1/2 per pair vs 3/4 binary -> -25% adds).
// Bit positions 0..63 stored in pos[c]/neg[c]; bit position 64 stored in top_pos/top_neg (bit c).
struct G2Jsf4 {
    u64 pos[4];
    u64 neg[4];
    uint8_t top_pos;
    uint8_t top_neg;
    uint8_t max_bits;
    uint8_t is_one;
};

BN254_HD int g2_jsf4_digit(const G2Jsf4& jsf, int c, int bit) {
    if (bit < 64) {
        u64 m = 1ULL << bit;
        return ((jsf.pos[c] & m) ? 1 : 0) - ((jsf.neg[c] & m) ? 1 : 0);
    }
    uint8_t m = (uint8_t)(1U << c);
    return ((jsf.top_pos & m) ? 1 : 0) - ((jsf.top_neg & m) ? 1 : 0);
}

BN254_DEV G2Jsf4 g2_glv_jsf4(const Fr& canon_s) {
    G2Jsf4 out{};
    if (fr_is_zero(canon_s)) return out;
    if (fr_is_one_canon(canon_s)) {
        out.is_one = 1;
        out.max_bits = 1;
        out.pos[0] = 1ULL;
        return out;
    }
    G2GlvDecomp d = g2_glv_decompose(canon_s);
    int max_len = 0;
    BN254_UNROLL
    for (int pair = 0; pair < 2; pair++) {
        int c0 = pair * 2;
        int c1 = c0 + 1;
        int s0 = d.neg[c0] ? -1 : 1;
        int s1 = d.neg[c1] ? -1 : 1;
        u128 m0 = (u128)d.mags[c0];
        u128 m1 = (u128)d.mags[c1];
        int bit = 0;
        while (m0 != 0 || m1 != 0) {
            int u0 = 0;
            if (m0 & 1U) {
                u0 = ((m0 & 3U) == 1U) ? 1 : -1;
                if (((m0 & 7U) == 3U || (m0 & 7U) == 5U) && (m1 & 3U) == 2U) u0 = -u0;
            }
            int u1 = 0;
            if (m1 & 1U) {
                u1 = ((m1 & 3U) == 1U) ? 1 : -1;
                if (((m1 & 7U) == 3U || (m1 & 7U) == 5U) && (m0 & 3U) == 2U) u1 = -u1;
            }
            int d0 = u0 * s0;
            int d1 = u1 * s1;
            if (bit < 64) {
                u64 mask = 1ULL << bit;
                if (d0 > 0) out.pos[c0] |= mask;
                else if (d0 < 0) out.neg[c0] |= mask;
                if (d1 > 0) out.pos[c1] |= mask;
                else if (d1 < 0) out.neg[c1] |= mask;
            } else {
                if (d0 > 0) out.top_pos |= (uint8_t)(1U << c0);
                else if (d0 < 0) out.top_neg |= (uint8_t)(1U << c0);
                if (d1 > 0) out.top_pos |= (uint8_t)(1U << c1);
                else if (d1 < 0) out.top_neg |= (uint8_t)(1U << c1);
            }
            m0 = (u128)((i128)m0 - (i128)u0) >> 1;
            m1 = (u128)((i128)m1 - (i128)u1) >> 1;
            bit++;
        }
        if (bit > max_len) max_len = bit;
    }
    out.max_bits = (uint8_t)max_len;
    return out;
}

// ============================================================================
// Homogeneous Projective G2 Pairing Helpers (exact ark_bn254 D-type Twist)
// ============================================================================

struct G2HomProj {
    Fp2 x, y, z;
};

struct EllCoeff {
    Fp2 c0, c1, c2;
};

BN254_NOINLINE EllCoeff g2_hom_double(G2HomProj& r, const Fp& two_inv) {
    Fp2 a = fp2_mul_fp(fp2_mul(r.x, r.y), two_inv);
    Fp2 b = fp2_sqr(r.y);
    Fp2 c = fp2_sqr(r.z);
    Fp2 three_c = fp2_add(fp2_dbl(c), c);
    Fp2 e = fp2_mul(g2_coeff_b(), three_c);
    Fp2 f = fp2_add(fp2_dbl(e), e);
    Fp2 g = fp2_mul_fp(fp2_add(b, f), two_inv);
    Fp2 h = fp2_sub(fp2_sqr(fp2_add(r.y, r.z)), fp2_add(b, c));
    Fp2 i = fp2_sub(e, b);
    Fp2 j = fp2_sqr(r.x);
    Fp2 e_sq = fp2_sqr(e);

    r.x = fp2_mul(a, fp2_sub(b, f));
    r.y = fp2_sub(fp2_sqr(g), fp2_add(fp2_dbl(e_sq), e_sq));
    r.z = fp2_mul(b, h);
    return EllCoeff{fp2_neg(h), fp2_add(fp2_dbl(j), j), i};
}

BN254_NOINLINE EllCoeff g2_hom_add(G2HomProj& r, const G2Affine& q, const Fp& two_inv, bool& skip_line) {
    skip_line = false;
    if (q.infinity) {
        skip_line = true;
        return EllCoeff{fp2_zero(), fp2_zero(), fp2_zero()};
    }
    if (fp2_is_zero(r.z)) {
        r.x = q.x;
        r.y = q.y;
        r.z = fp2_one();
        skip_line = true;
        return EllCoeff{fp2_zero(), fp2_zero(), fp2_zero()};
    }
    Fp2 theta = fp2_sub(r.y, fp2_mul(q.y, r.z));
    Fp2 lambda = fp2_sub(r.x, fp2_mul(q.x, r.z));
    if (fp2_is_zero(lambda)) {
        if (fp2_is_zero(theta)) {
            return g2_hom_double(r, two_inv);
        }
        r.x = fp2_zero();
        r.y = fp2_one();
        r.z = fp2_zero();
        skip_line = true;
        return EllCoeff{fp2_zero(), fp2_zero(), fp2_zero()};
    }
    Fp2 c = fp2_sqr(theta);
    Fp2 d = fp2_sqr(lambda);
    Fp2 e = fp2_mul(lambda, d);
    Fp2 f = fp2_mul(r.z, c);
    Fp2 g = fp2_mul(r.x, d);
    Fp2 h = fp2_sub(fp2_add(e, f), fp2_dbl(g));
    r.x = fp2_mul(lambda, h);
    r.y = fp2_sub(fp2_mul(theta, fp2_sub(g, h)), fp2_mul(e, r.y));
    r.z = fp2_mul(r.z, e);
    Fp2 j = fp2_sub(fp2_mul(theta, q.x), fp2_mul(lambda, q.y));
    return EllCoeff{lambda, fp2_neg(theta), j};
}

BN254_HD void ell_d_type(Fp12& f, const EllCoeff& coeff, const G1Affine& p) {
    Fp2 c0 = fp2_mul_fp(coeff.c0, p.y);
    Fp2 c1 = fp2_mul_fp(coeff.c1, p.x);
    fp12_mul_by_034(f, c0, c1, coeff.c2);
}

// Minimal NAF of BN254 ATE_LOOP_COUNT = 6u + 2 = 29793968203157093288:
// bit 64 is +1; bits 0..63 have 21 nonzero digits (64 doublings + 21 adds + 2 Frobenius = 87 lines).
enum : int { NUM_MILLER_LINES = 87 };
enum : u64 {
    ATE_NAF_POS = 0xa002004200804028ULL,
    ATE_NAF_NEG = 0x02889008420a0480ULL,
};

BN254_HD int8_t ate_loop_bit(int i) {
    if (i == 64) return 1;
    u64 bit = 1ULL << i;
    return (int8_t)(((ATE_NAF_POS & bit) ? 1 : 0) - ((ATE_NAF_NEG & bit) ? 1 : 0));
}

} // namespace bn254
