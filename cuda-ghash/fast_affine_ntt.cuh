// FastAffine additive NTT & novel-basis math + ladder configs for Blackwell (sm_120).
//
// Header-only inline host/device primitives matching:
//   * crates/flock-core/src/pcs/ligerito/affine.rs (AFFINE_LADDERS,
//     carry_products, shifted_eq_functionals, subspace_evals, novel_basis_evals,
//     t_at, consistency_value, level_shapes, algebraic_grinding_schedule)
//   * crates/flock-core/src/ntt/additive_ntt_f128.rs (standard LCH basis & twiddles)
//   * crates/flock-core/src/pcs/stratified.rs (LevelSchedule::decompose)
//
// Safe to include in multiple -rdc=true translation units (contains only
// structs, constexprs, inline host helpers, and __device__ __forceinline__ fns).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#ifndef __CUDA_ARCH__
#include <emmintrin.h>
#include <wmmintrin.h>
#endif
#define FA_HAS_X86_PCLMUL 1
#endif

#include "f128.cuh"
#include "ntt_host.hpp"
#include "union_ffi.h"

namespace fast_affine {

// ---- Host F128 helpers -----------------------------------------------------

inline F128 f128_zero() { return F128{0ull, 0ull}; }
inline F128 f128_one() { return F128{1ull, 0ull}; }
inline bool f128_eq(F128 a, F128 b) { return a.lo == b.lo && a.hi == b.hi; }
inline bool f128_is_zero(F128 a) { return a.lo == 0ull && a.hi == 0ull; }

inline F128 f128_from_flock(FlockF128 a) { return F128{a.lo, a.hi}; }
inline FlockF128 f128_to_flock(F128 a) { return FlockF128{a.lo, a.hi}; }

#if defined(FA_HAS_X86_PCLMUL) && !defined(__CUDA_ARCH__)
__attribute__((target("pclmul,sse2")))
inline F128 fa_mul_host_pclmul(F128 a, F128 b) {
    __m128i va = _mm_set_epi64x((long long)a.hi, (long long)a.lo);
    __m128i vb = _mm_set_epi64x((long long)b.hi, (long long)b.lo);
    __m128i poly = _mm_set_epi64x(0, 0x87LL);
    __m128i t0 = _mm_clmulepi64_si128(va, vb, 0x00);
    __m128i t2 = _mm_clmulepi64_si128(va, vb, 0x11);
    __m128i t1 = _mm_xor_si128(
        _mm_clmulepi64_si128(va, vb, 0x01),
        _mm_clmulepi64_si128(va, vb, 0x10));
    t1 = _mm_xor_si128(
        t1,
        _mm_xor_si128(_mm_slli_si128(t2, 8), _mm_clmulepi64_si128(t2, poly, 0x01)));
    __m128i res = _mm_xor_si128(
        t0,
        _mm_xor_si128(_mm_slli_si128(t1, 8), _mm_clmulepi64_si128(t1, poly, 0x01)));
    F128 out;
    out.lo = (u64)_mm_cvtsi128_si64(res);
    out.hi = (u64)_mm_cvtsi128_si64(_mm_srli_si128(res, 8));
    return out;
}
#endif

inline F128 fa_mul_host(F128 a, F128 b) {
#if defined(FA_HAS_X86_PCLMUL) && !defined(__CUDA_ARCH__)
#ifdef __PCLMUL__
    return fa_mul_host_pclmul(a, b);
#else
    static const bool has_pclmul = __builtin_cpu_supports("pclmul");
    if (has_pclmul) return fa_mul_host_pclmul(a, b);
#endif
#endif
    return f128_mul_hd(a, b);
}

inline F128 fa_inv_host(F128 a) {
    F128 result{1ull, 0ull};
    F128 base = a;
    for (int i = 0; i < 128; i++) {
        if (i >= 1) result = fa_mul_host(result, base);
        base = fa_mul_host(base, base);
    }
    return result;
}

// ---- Device F128 & LCH primitives ------------------------------------------

#ifdef __CUDACC__

__device__ __forceinline__ F128 evaluate_ntt_twiddle_dev(
    const F128* __restrict__ basis,
    int layer,
    uint64_t block)
{
    F128 tw{0ull, 0ull};
    for (int j = 0; j < layer; j++) {
        if ((block >> j) & 1ull) tw = f128_add(tw, basis[j]);
    }
    return tw;
}

__device__ __forceinline__ const F128* ntt_basis_for_layer_dev(
    const F128* __restrict__ d_tw,
    int layer)
{
    return d_tw + ((uint64_t)layer * (uint64_t)(layer - 1)) / 2ull;
}

__device__ __forceinline__ void apply_ntt_butterfly_dev(
    F128& u,
    F128& v,
    F128 tw)
{
    F128 nu = f128_add(u, ghash_mul_karatsuba(v, tw));
    v = f128_add(v, nu);
    u = nu;
}

// Compute (T g)_m at device side using precomputed carry_products d_p.
// Note: caller supplies g(m-1) and g(m + 2^tz - 1) when in range.
__device__ __forceinline__ F128 t_at_step_dev(
    F128 g_prev,
    F128 g_far,
    bool has_far,
    uint32_t tz,
    const F128* __restrict__ d_p)
{
    F128 sum = has_far ? f128_add(g_prev, g_far) : g_prev;
    return (tz == 0u) ? sum : ghash_mul_karatsuba(d_p[tz], sum);
}

#endif // __CUDACC__

// ---- Host novel-basis & carry-product helpers ------------------------------

inline F128 next_s_host(F128 s, F128 s_at_root) {
    return f128_add_hd(fa_mul_host(s, s), fa_mul_host(s_at_root, s));
}

// Port of ligerito.rs::eval_sk_at_vks(dim): length dim + 1.
inline std::vector<F128> eval_sk_at_vks_host(size_t dim) {
    std::vector<F128> sks(dim + 1, f128_zero());
    sks[0] = f128_one();
    if (dim == 0) return sks;
    std::vector<F128> layer(dim);
    for (size_t i = 0; i < dim; i++) {
        size_t bit = i + 1;
        layer[i] = (bit < 64) ? F128{1ull << bit, 0ull} : F128{0ull, 1ull << (bit - 64)};
    }
    size_t cur_len = dim;
    for (size_t i = 0; i < dim; i++) {
        for (size_t j = 0; j < cur_len; j++) {
            F128 v = next_s_host(layer[j], sks[i]);
            if (j == 0) sks[i + 1] = v;
            else layer[j - 1] = v;
        }
        cur_len -= 1;
    }
    return sks;
}

// Port of affine.rs::carry_products(dim): P_i = a_0 ... a_{i-1}, length dim + 1.
inline std::vector<F128> compute_carry_products_host(size_t dim) {
    std::vector<F128> w(dim + 1);
    for (size_t i = 0; i <= dim; i++) {
        w[i] = (i < 64) ? F128{1ull << i, 0ull} : F128{0ull, 1ull << (i - 64)};
    }
    std::vector<F128> c;
    c.reserve(dim + 1);
    for (size_t i = 0; i <= dim; i++) {
        F128 ci = w[i];
        c.push_back(ci);
        for (size_t j = 0; j <= dim; j++) {
            w[j] = fa_mul_host(w[j], f128_add_hd(w[j], ci));
        }
    }
    std::vector<F128> p;
    p.reserve(dim + 1);
    p.push_back(f128_one());
    for (size_t i = 0; i < dim; i++) {
        F128 c2 = fa_mul_host(c[i], c[i]);
        F128 a = fa_mul_host(c[i + 1], fa_inv_host(c2));
        p.push_back(fa_mul_host(p[i], a));
    }
    return p;
}

inline const std::vector<F128>& carry_products_cache64() {
    static const std::vector<F128> cache = compute_carry_products_host(64);
    return cache;
}

inline std::vector<F128> carry_products_host(size_t dim) {
    if (dim <= 64) {
        const auto& cache = carry_products_cache64();
        return std::vector<F128>(cache.begin(), cache.begin() + dim + 1);
    }
    return compute_carry_products_host(dim);
}

struct SubspaceConstantsCache {
    static constexpr size_t MAX_DIM = 64;
    std::vector<F128> sks;
    std::vector<F128> inv;
    SubspaceConstantsCache() {
        sks = eval_sk_at_vks_host(MAX_DIM);
        inv.resize(MAX_DIM);
        for (size_t k = 0; k < MAX_DIM; k++) {
            inv[k] = fa_inv_host(sks[k]);
        }
    }
};

inline const SubspaceConstantsCache& subspace_constants_cache() {
    static const SubspaceConstantsCache cache;
    return cache;
}

// Port of affine.rs::subspace_evals(x, count), writing directly into w_out[0..count).
inline void subspace_evals_into_host(F128 x, size_t count, F128* w_out) {
    if (count == 0) return;
    if (count <= SubspaceConstantsCache::MAX_DIM) {
        const auto& cache = subspace_constants_cache();
        F128 s = x;
        for (size_t k = 0; k < count; k++) {
            if (k > 0) s = next_s_host(s, cache.sks[k - 1]);
            w_out[k] = fa_mul_host(s, cache.inv[k]);
        }
        return;
    }
    std::vector<F128> sks = eval_sk_at_vks_host(count);
    F128 s = x;
    for (size_t k = 0; k < count; k++) {
        if (k > 0) s = next_s_host(s, sks[k - 1]);
        w_out[k] = fa_mul_host(s, fa_inv_host(sks[k]));
    }
}

// Port of affine.rs::subspace_evals(x, count)
inline std::vector<F128> subspace_evals_host(F128 x, size_t count) {
    std::vector<F128> w(count);
    subspace_evals_into_host(x, count, w.data());
    return w;
}

inline void novel_basis_evals_from_w_into_host(const F128* w, size_t w_len, F128* tab) {
    tab[0] = f128_one();
    size_t len = 1;
    for (size_t b = 0; b < w_len; b++) {
        F128 wb = w[b];
        for (size_t i = 0; i < len; i++) {
            tab[len + i] = fa_mul_host(tab[i], wb);
        }
        len <<= 1;
    }
}

inline std::vector<F128> novel_basis_evals_from_w_host(const F128* w, size_t w_len) {
    std::vector<F128> tab((size_t)1 << w_len);
    novel_basis_evals_from_w_into_host(w, w_len, tab.data());
    return tab;
}

inline std::vector<F128> novel_basis_evals_host(F128 x, size_t len) {
    size_t bits = 0;
    size_t v = (len > 1) ? (len - 1) : 0;
    while (v > 0) { bits++; v >>= 1; }
    if (len <= 1) bits = 0;
    F128 w_stack[64];
    std::vector<F128> w_heap;
    F128* w_ptr = w_stack;
    if (bits > 64) {
        w_heap.resize(bits);
        w_ptr = w_heap.data();
    }
    subspace_evals_into_host(x, bits, w_ptr);
    std::vector<F128> tab = novel_basis_evals_from_w_host(w_ptr, bits);
    tab.resize(len);
    return tab;
}

inline std::vector<F128> build_eq_table_host(const F128* point, size_t d) {
    std::vector<F128> out;
    out.reserve((size_t)1 << d);
    out.push_back(f128_one());
    for (size_t j = 0; j < d; j++) {
        F128 r = point[j];
        F128 opr = f128_add_hd(f128_one(), r);
        size_t len = out.size();
        out.resize(2 * len);
        for (size_t i = 0; i < len; i++) {
            F128 val = out[i];
            out[i + len] = fa_mul_host(val, r);
            out[i] = fa_mul_host(val, opr);
        }
    }
    return out;
}

template <typename Getter>
inline F128 t_at_host(Getter&& g, size_t len, size_t m, const std::vector<F128>& p) {
    if (m == 0) return f128_zero();
    uint32_t tz = (uint32_t)__builtin_ctzll((unsigned long long)m);
    size_t j = m + ((size_t)1 << tz) - 1;
    F128 sum = (j < len) ? f128_add_hd(g(m - 1), g(j)) : g(m - 1);
    return (tz == 0) ? sum : fa_mul_host(p[tz], sum);
}

// Port of affine.rs::split_correction
inline void split_correction_host(
    std::vector<F128> win,
    size_t b,
    const F128* z,
    const std::vector<F128>& p,
    std::vector<F128>& out)
{
    size_t max_s = out.size() - 1;
    size_t half = (size_t)1 << b;
    size_t lo = half - max_s;
    std::vector<F128> low_eq(max_s);
    for (size_t j = 0; j < max_s; j++) {
        F128 e = f128_one();
        for (size_t i = 0; i < b; i++) {
            F128 fac = ((j >> i) & 1) ? z[i] : f128_add_hd(f128_one(), z[i]);
            e = fa_mul_host(e, fac);
        }
        low_eq[j] = e;
    }
    for (size_t s = 1; s <= max_s; s++) {
        size_t len = lo + win.size();
        std::vector<F128> cur = std::move(win);
        win.resize(len - lo + 1);
        for (size_t m = lo; m <= len; m++) {
            win[m - lo] = t_at_host(
                [&](size_t idx) { return (idx >= lo) ? cur[idx - lo] : f128_zero(); },
                len, m, p);
        }
        F128 overflow = f128_zero();
        for (size_t j = half; j < lo + win.size(); j++) {
            overflow = f128_add_hd(overflow, fa_mul_host(win[j - lo], low_eq[j - half]));
        }
        out[s] = f128_add_hd(out[s], fa_mul_host(z[b], overflow));
    }
}

// Port of affine.rs::shifted_eq_functionals
inline std::vector<F128> shifted_eq_functionals_host(
    const F128* g,
    size_t c,
    const F128* z,
    size_t max_s,
    const std::vector<F128>& p)
{
    size_t n = (size_t)1 << c;
    std::vector<F128> cur(g, g + n);
    std::vector<F128> out(max_s + 1, f128_zero());
    size_t b = c;
    size_t min_half = std::max<size_t>(max_s, 1);
    while (b > 0 && ((size_t)1 << (b - 1)) >= min_half) {
        b -= 1;
        size_t half = (size_t)1 << b;
        F128 zb = z[b];
        size_t lo = half - max_s;
        std::vector<F128> win(max_s);
        for (size_t j = 0; j < max_s; j++) {
            win[j] = f128_add_hd(cur[lo + j], cur[lo + j + half]);
        }
        split_correction_host(std::move(win), b, z, p, out);
        std::vector<F128> next(half);
        for (size_t j = 0; j < half; j++) {
            next[j] = f128_add_hd(cur[j], fa_mul_host(zb, f128_add_hd(cur[j], cur[j + half])));
        }
        cur = std::move(next);
    }
    std::vector<F128> eq = build_eq_table_host(z, b);
    std::vector<F128> xs = std::move(cur);
    for (size_t s = 0; s <= max_s; s++) {
        F128 dot = f128_zero();
        for (size_t i = 0; i < xs.size() && i < eq.size(); i++) {
            dot = f128_add_hd(dot, fa_mul_host(xs[i], eq[i]));
        }
        out[s] = f128_add_hd(out[s], dot);
        size_t len = xs.size();
        std::vector<F128> next_xs(len + 1);
        for (size_t m = 0; m <= len; m++) {
            next_xs[m] = t_at_host([&](size_t idx) { return xs[idx]; }, len, m, p);
        }
        xs = std::move(next_xs);
    }
    return out;
}

// Port of affine.rs::fold_claim
inline F128 fold_claim_host(const F128 g[6], F128 alpha, F128 beta, F128 r) {
    F128 e0 = f128_add_hd(f128_one(), r);
    auto pair = [&](F128 x, F128 y) {
        return f128_add_hd(fa_mul_host(e0, x), fa_mul_host(r, y));
    };
    F128 p0 = pair(g[0], g[1]);
    F128 p1 = fa_mul_host(alpha, pair(g[2], g[3]));
    F128 p2 = fa_mul_host(beta, pair(g[4], g[5]));
    return f128_add_hd(f128_add_hd(p0, p1), p2);
}

// Port of affine.rs::row_weights (into caller-provided buffer of length 2^gammas.size())
inline void row_weights_into_host(
    const std::vector<std::pair<F128, F128>>& gammas,
    F128 x,
    F128* tab)
{
    tab[0] = f128_one();
    size_t len = 1;
    for (const auto& ab : gammas) {
        F128 g = f128_add_hd(ab.first, fa_mul_host(ab.second, x));
        for (size_t i = 0; i < len; i++) {
            tab[len + i] = fa_mul_host(tab[i], g);
        }
        len <<= 1;
    }
}

inline std::vector<F128> row_weights_host(
    const std::vector<std::pair<F128, F128>>& gammas,
    F128 x)
{
    std::vector<F128> tab((size_t)1 << gammas.size());
    row_weights_into_host(gammas, x, tab.data());
    return tab;
}

// Port of affine.rs::consistency_value
inline F128 consistency_value_host(
    const F128* row,
    size_t row_len,
    uint64_t q,
    const std::vector<std::pair<F128, F128>>& gammas,
    const F128* overflow,
    size_t overflow_len,
    size_t log_cols)
{
    F128 x{q, 0ull};
    F128 omega_stack[256];
    std::vector<F128> omega_heap;
    size_t full_omega_len = (size_t)1 << gammas.size();
    F128* omega = omega_stack;
    if (full_omega_len > 256) {
        omega_heap.resize(full_omega_len);
        omega = omega_heap.data();
    }
    row_weights_into_host(gammas, x, omega);
    F128 folded = f128_zero();
    for (size_t i = 0; i < row_len; i++) {
        folded = f128_add_hd(folded, fa_mul_host(row[i], omega[i]));
    }
    if (overflow_len == 0) return folded;

    size_t bits = 0;
    size_t v = (overflow_len > 1) ? (overflow_len - 1) : 0;
    while (v > 0) { bits++; v >>= 1; }
    if (overflow_len <= 1) bits = 0;

    size_t need_w = std::max(log_cols + 1, bits);
    F128 w_stack[65];
    std::vector<F128> w_heap;
    F128* w = w_stack;
    if (need_w > 65) {
        w_heap.resize(need_w);
        w = w_heap.data();
    }
    subspace_evals_into_host(x, need_w, w);

    size_t low_pow = (size_t)1 << bits;
    F128 low_stack[256];
    std::vector<F128> low_heap;
    F128* low = low_stack;
    if (low_pow > 256) {
        low_heap.resize(low_pow);
        low = low_heap.data();
    }
    novel_basis_evals_from_w_into_host(w, bits, low);

    F128 tail = f128_zero();
    for (size_t i = 0; i < overflow_len; i++) {
        tail = f128_add_hd(tail, fa_mul_host(overflow[i], low[i]));
    }
    return f128_add_hd(folded, fa_mul_host(w[log_cols], tail));
}

// Port of affine.rs::batched_consistency
inline F128 batched_consistency_host(
    const F128* opened_rows_flat,
    size_t num_queries,
    size_t row_len,
    const uint64_t* queries,
    const std::vector<std::pair<F128, F128>>& gammas,
    const F128* overflow,
    size_t overflow_len,
    size_t log_cols,
    const std::vector<F128>& alpha)
{
    std::vector<F128> weights = build_eq_table_host(alpha.data(), alpha.size());
    F128 acc = f128_zero();
    for (size_t i = 0; i < num_queries; i++) {
        F128 cv = consistency_value_host(
            opened_rows_flat + i * row_len, row_len,
            queries[i], gammas, overflow, overflow_len, log_cols);
        acc = f128_add_hd(acc, fa_mul_host(weights[i], cv));
    }
    return acc;
}

// ---- Stratified & FastAffine Ladder Configuration --------------------------

inline uint32_t ceil_log2_u64(uint64_t n) {
    if (n <= 1) return 0;
    return 64u - (uint32_t)__builtin_clzll((unsigned long long)(n - 1));
}

inline std::vector<uint32_t> level_schedule_decompose(uint32_t queries, uint32_t log_block_len) {
    std::vector<uint32_t> depths;
    uint32_t rem = queries;
    while (rem > 0) {
        uint32_t c = 31u - (uint32_t)__builtin_clz(rem);
        if (c > log_block_len) c = log_block_len;
        depths.push_back(c);
        rem -= (1u << c);
    }
    return depths;
}

inline void algebraic_grinding_schedule_host(
    uint32_t log_inv_rate,
    double eta,
    uint32_t queries,
    uint32_t& claim_bits_out,
    uint32_t& consistency_bits_out)
{
    auto strict_bits = [](double log2_num) -> uint32_t {
        if (log2_num < 0.0) return 0u;
        return (uint32_t)std::floor(log2_num) + 1u;
    };
    double rho = std::exp2(-(double)log_inv_rate);
    double l_base = 1.0 / (2.0 * eta * std::sqrt(rho));
    double log2_l = std::log2(l_base);
    uint32_t consistency_degree = ceil_log2_u64(queries);
    double log2_cdeg = (consistency_degree <= 1) ? 0.0 : std::log2((double)consistency_degree);
    claim_bits_out = strict_bits(log2_l);
    consistency_bits_out = strict_bits(log2_l + log2_cdeg);
}

struct RegisteredAffineLadder {
    uint32_t base_profile; // FLOCK_PROFILE_FAST or FLOCK_PROFILE_SLIM
    uint32_t log_n;
    uint32_t initial_k;
    uint32_t num_levels;
    uint32_t rates[FLOCK_MAX_LADDERS];
    uint32_t fold_bits[FLOCK_MAX_LADDERS];
};

// Exact mirror of AFFINE_LADDERS in crates/flock-core/src/pcs/ligerito/affine.rs
inline bool lookup_registered_affine_ladder(
    uint32_t profile,
    uint32_t log_n,
    uint32_t initial_k,
    RegisteredAffineLadder& out)
{
    uint32_t base = profile;
    if (profile == FLOCK_PROFILE_FAST_AFFINE) base = FLOCK_PROFILE_FAST;
    else if (profile == FLOCK_PROFILE_SLIM_AFFINE) base = FLOCK_PROFILE_SLIM;

    static const RegisteredAffineLadder TABLE[] = {
        {FLOCK_PROFILE_FAST, 17, 6, 2, {1, 5}, {4, 5}},
        {FLOCK_PROFILE_FAST, 18, 6, 2, {1, 3}, {4, 5}},
        {FLOCK_PROFILE_FAST, 19, 6, 3, {1, 3, 7}, {4, 5, 6}},
        {FLOCK_PROFILE_FAST, 20, 6, 3, {1, 3, 7}, {4, 5, 5}},
        {FLOCK_PROFILE_FAST, 21, 4, 4, {1, 3, 5, 7}, {4, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 22, 5, 4, {1, 3, 5, 7}, {4, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 23, 6, 4, {1, 3, 5, 7}, {4, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 24, 6, 4, {1, 3, 5, 7}, {4, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 25, 6, 4, {1, 3, 5, 7}, {4, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 26, 6, 5, {1, 3, 5, 7, 9}, {4, 5, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 27, 6, 5, {1, 3, 5, 7, 9}, {4, 5, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 28, 6, 5, {1, 3, 5, 7, 9}, {4, 5, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 29, 6, 5, {1, 3, 5, 7, 9}, {4, 5, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 30, 6, 6, {1, 3, 5, 7, 9, 11}, {4, 5, 5, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 31, 6, 6, {1, 3, 5, 7, 9, 11}, {4, 5, 5, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 32, 6, 6, {1, 3, 5, 7, 9, 11}, {4, 5, 5, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 33, 6, 6, {1, 3, 5, 7, 9, 11}, {4, 5, 5, 5, 5, 5}},
        {FLOCK_PROFILE_FAST, 34, 6, 7, {1, 3, 5, 7, 9, 11, 13}, {4, 5, 5, 5, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 35, 6, 7, {1, 3, 5, 7, 9, 11, 13}, {4, 5, 5, 5, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 36, 6, 7, {1, 3, 5, 7, 9, 11, 13}, {4, 5, 5, 5, 5, 5, 6}},
        {FLOCK_PROFILE_FAST, 37, 6, 7, {1, 3, 5, 7, 9, 11, 13}, {4, 5, 5, 5, 5, 5, 6}},
        {FLOCK_PROFILE_SLIM, 22, 5, 4, {2, 4, 6, 8}, {4, 5, 5, 5}},
    };
    for (const auto& e : TABLE) {
        if (e.base_profile == base && e.log_n == log_n && e.initial_k == initial_k) {
            out = e;
            return true;
        }
    }
    return false;
}

// Construct a complete FlockPcsConfig for registered FastAffine / SlimAffine shapes
// (mirrors PcsParams::ligerito_prover_config() -> affine_ladder_for()).
inline bool make_fast_affine_pcs_config(
    uint32_t m,
    uint32_t initial_k,
    uint32_t num_lanes,
    FlockPcsConfig& out,
    uint32_t profile = FLOCK_PROFILE_FAST_AFFINE)
{
    if (m < 7 + initial_k) return false;
    uint32_t log_n = m - 7;
    RegisteredAffineLadder lad{};
    if (!lookup_registered_affine_ladder(profile, log_n, initial_k, lad)) {
        return false;
    }
    memset(&out, 0, sizeof(out));
    out.m = m;
    out.log_inv_rate = lad.rates[0];
    out.log_batch_size = initial_k;
    out.num_lanes = num_lanes;
    out.profile = profile;
    out.merkle_hash = FLOCK_HASH_BLAKE3;
    out.initial_log_msg_cols = log_n - initial_k;
    out.initial_log_num_interleaved = initial_k;
    out.initial_k = initial_k;

    uint32_t r = lad.num_levels - 1;
    out.recursive_steps = r;
    out.num_levels = lad.num_levels;

    uint32_t c_cur = out.initial_log_msg_cols;
    for (uint32_t li = 0; li < lad.num_levels; li++) {
        out.log_inv_rates[li] = lad.rates[li];
        out.fold_grinding_bits[li] = lad.fold_bits[li];
        out.grinding_bits[li] = 16u; // Fast / Slim split TOMLs all use 16 query grinding bits
        out.ood_samples[li] = (li == 0) ? 1u : 2u;
        uint32_t k_li = (li == 0) ? initial_k : 4u;
        if (li > 0) {
            if (c_cur <= k_li || k_li > (1u << (c_cur - k_li))) return false;
            c_cur -= k_li;
            out.recursive_ks[li - 1] = k_li;
            out.recursive_log_msg_cols[li - 1] = c_cur;
        }
        constexpr double ETA = 0.02;
        double a = std::exp2(-(double)lad.rates[li] * 0.5) + ETA;
        double per_query = -std::log2(a);
        double n_cw = std::exp2((double)(c_cur + lad.rates[li]));
        double loss = std::log2(1.0 + (double)k_li / (a * n_cw));
        double need = 128.0 - (double)out.grinding_bits[li];
        uint32_t q = (uint32_t)std::ceil(need / (per_query - loss) - 1e-9);
        out.queries[li] = q;
        algebraic_grinding_schedule_host(
            lad.rates[li], ETA, q,
            out.claim_batch_grinding_bits[li],
            out.consistency_batch_grinding_bits[li]);

        uint32_t log_block_len = c_cur + lad.rates[li];
        std::vector<uint32_t> depths = level_schedule_decompose(q, log_block_len);
        out.stratified[li].log_block_len = log_block_len;
        out.stratified[li].num_summands = (uint32_t)depths.size();
        for (size_t s = 0; s < depths.size() && s < FLOCK_MAX_STRATA; s++) {
            out.stratified[li].summand_depths[s] = depths[s];
        }
    }
    return true;
}

} // namespace fast_affine
