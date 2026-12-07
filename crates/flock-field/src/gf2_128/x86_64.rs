use core::arch::x86_64::{
    __m128i, _mm_bslli_si128, _mm_bsrli_si128, _mm_clmulepi64_si128, _mm_set_epi64x, _mm_xor_si128,
};
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
use core::arch::x86_64::{
    __m256i, _mm256_broadcastsi128_si256, _mm256_bslli_epi128, _mm256_bsrli_epi128,
    _mm256_clmulepi64_epi128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set_epi64x,
    _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
};
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use core::arch::x86_64::{
    __m512i, _mm_extract_epi64, _mm512_bslli_epi128, _mm512_clmulepi64_epi128,
    _mm512_extracti32x4_epi32, _mm512_loadu_si512, _mm512_set_epi64, _mm512_setzero_si512,
    _mm512_xor_si512,
};

use crate::gf2_128::{F128, F256Unreduced, ghash_reduce};

#[inline(always)]
fn f128_to_m128i(x: F128) -> __m128i {
    // SAFETY: `F128` is `#[repr(C, align(16))]` with `{ lo: u64, hi: u64 }`,
    // matching `__m128i` in size, alignment, and little-endian lane order.
    unsafe { core::mem::transmute(x) }
}

#[inline(always)]
fn m128i_to_f128(v: __m128i) -> F128 {
    // SAFETY: same size, alignment, and little-endian layout as `F128`.
    unsafe { core::mem::transmute(v) }
}

/// Per-lane reduction-poly low word: `{ lo: 0x87, hi: 0 }`.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn ghash_poly_x1() -> __m128i {
    _mm_set_epi64x(0, 0x87)
}

/// One recursive reduction stage: `t0 + x^64 · t1 (mod x^128 + 0x87)`.
#[inline]
#[target_feature(enable = "pclmulqdq")]
unsafe fn gf2_128_reduce_x1(t0: __m128i, t1: __m128i, poly: __m128i) -> __m128i {
    let shifted = _mm_bslli_si128::<8>(t1);
    let red = _mm_clmulepi64_si128::<0x01>(t1, poly);
    _mm_xor_si128(_mm_xor_si128(t0, shifted), red)
}

/// Schoolbook 4 CLMUL — fully independent products, then scalar reduction.
///
/// # Safety
/// Requires `pclmulqdq`, as declared by the target-feature attribute.
#[inline]
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn ghash_mul_schoolbook(a: F128, b: F128) -> F128 {
    let va = f128_to_m128i(a);
    let vb = f128_to_m128i(b);
    let p_ll = _mm_clmulepi64_si128::<0x00>(va, vb);
    let p_lh = _mm_clmulepi64_si128::<0x10>(va, vb);
    let p_hl = _mm_clmulepi64_si128::<0x01>(va, vb);
    let p_hh = _mm_clmulepi64_si128::<0x11>(va, vb);

    let cross = _mm_xor_si128(p_lh, p_hl);
    let lo = m128i_to_f128(_mm_xor_si128(p_ll, _mm_bslli_si128::<8>(cross)));
    let hi = m128i_to_f128(_mm_xor_si128(p_hh, _mm_bsrli_si128::<8>(cross)));

    ghash_reduce(lo.lo, lo.hi, hi.lo, hi.hi)
}

/// Binius-style: schoolbook 4 CLMUL + recursive 2-stage reduction (2 CLMUL).
///
/// # Safety
/// Requires `pclmulqdq`, as declared by the target-feature attribute.
#[inline]
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn ghash_mul_binius(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the required target features.
    unsafe {
        let va = f128_to_m128i(a);
        let vb = f128_to_m128i(b);
        let poly = ghash_poly_x1();

        let t0 = _mm_clmulepi64_si128::<0x00>(va, vb);
        let t1a = _mm_clmulepi64_si128::<0x10>(va, vb);
        let t1b = _mm_clmulepi64_si128::<0x01>(va, vb);
        let t2 = _mm_clmulepi64_si128::<0x11>(va, vb);
        let t1 = gf2_128_reduce_x1(_mm_xor_si128(t1a, t1b), t2, poly);
        m128i_to_f128(gf2_128_reduce_x1(t0, t1, poly))
    }
}

/// Karatsuba 3 CLMUL — middle term depends on XOR of inputs, then scalar reduction.
///
/// # Safety
/// Requires `pclmulqdq`, as declared by the target-feature attribute.
#[inline]
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn ghash_mul_karatsuba(a: F128, b: F128) -> F128 {
    let va = f128_to_m128i(a);
    let vb = f128_to_m128i(b);
    let p0 = _mm_clmulepi64_si128::<0x00>(va, vb);
    let p1 = _mm_clmulepi64_si128::<0x11>(va, vb);
    let va_xor = _mm_xor_si128(va, _mm_bsrli_si128::<8>(va));
    let vb_xor = _mm_xor_si128(vb, _mm_bsrli_si128::<8>(vb));
    let pm = _mm_clmulepi64_si128::<0x00>(va_xor, vb_xor);
    let cross = _mm_xor_si128(_mm_xor_si128(pm, p0), p1);

    let lo = m128i_to_f128(_mm_xor_si128(p0, _mm_bslli_si128::<8>(cross)));
    let hi = m128i_to_f128(_mm_xor_si128(p1, _mm_bsrli_si128::<8>(cross)));
    ghash_reduce(lo.lo, lo.hi, hi.lo, hi.hi)
}

/// Direct-XMM Karatsuba 3 CLMUL + 2-stage `0x87` reduction = 5 CLMUL total.
///
/// Keeps all operands and intermediates in XMM registers without GPR transfers.
/// `d2` reduction overlaps with the Karatsuba middle product `dm`.
///
/// # Safety
/// Requires `pclmulqdq`, as declared by the target-feature attribute.
#[inline]
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn ghash_mul_karatsuba_barrett(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the required target features.
    unsafe {
        let va = f128_to_m128i(a);
        let vb = f128_to_m128i(b);
        let poly = ghash_poly_x1();

        let d0 = _mm_clmulepi64_si128::<0x00>(va, vb);
        let d2 = _mm_clmulepi64_si128::<0x11>(va, vb);
        let va_xor = _mm_xor_si128(va, _mm_bsrli_si128::<8>(va));
        let vb_xor = _mm_xor_si128(vb, _mm_bsrli_si128::<8>(vb));
        let dm = _mm_clmulepi64_si128::<0x00>(va_xor, vb_xor);

        // Stage 1: fold d2 into d1 = dm ^ d0 ^ d2, overlapping d2.hi * 0x87 with dm.
        let d2_red = _mm_xor_si128(
            _mm_xor_si128(d2, _mm_bslli_si128::<8>(d2)),
            _mm_clmulepi64_si128::<0x01>(d2, poly),
        );
        let t1 = _mm_xor_si128(_mm_xor_si128(dm, d0), d2_red);

        // Stage 2: fold t1 into d0.
        m128i_to_f128(gf2_128_reduce_x1(d0, t1, poly))
    }
}

/// 256-bit unreduced Karatsuba product (3 CLMULs in XMM), for XOR-accumulation
/// followed by a single deferred `reduce()`.
///
/// # Safety
/// Requires `pclmulqdq`, as declared by the target-feature attribute.
#[inline]
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn ghash_mul_unreduced_x86(a: F128, b: F128) -> F256Unreduced {
    let va = f128_to_m128i(a);
    let vb = f128_to_m128i(b);
    let p_ll = _mm_clmulepi64_si128::<0x00>(va, vb);
    let p_hh = _mm_clmulepi64_si128::<0x11>(va, vb);
    let va_xor = _mm_xor_si128(va, _mm_bsrli_si128::<8>(va));
    let vb_xor = _mm_xor_si128(vb, _mm_bsrli_si128::<8>(vb));
    let pm = _mm_clmulepi64_si128::<0x00>(va_xor, vb_xor);
    let cross = _mm_xor_si128(_mm_xor_si128(pm, p_ll), p_hh);

    let lo = m128i_to_f128(_mm_xor_si128(p_ll, _mm_bslli_si128::<8>(cross)));
    let hi = m128i_to_f128(_mm_xor_si128(p_hh, _mm_bsrli_si128::<8>(cross)));

    F256Unreduced {
        r0: lo.lo,
        r1: lo.hi,
        r2: hi.lo,
        r3: hi.hi,
    }
}

// -----------------------------------------------------------------------
// AVX2 + VPCLMULQDQ: 2 independent GF(2^128) multiplies per instruction.
//
// Each 128-bit lane of a `__m256i` holds one `F128` (`{ lo, hi }`), matching
// contiguous `[F128; 2]` in memory with zero shuffling. Uses Karatsuba
// (3 CLMULs) + 2-stage `0x87` reduction (2 CLMULs) = 5 VPCLMULQDQ for two
// independent field products.
// -----------------------------------------------------------------------

/// Per-lane reduction-poly low word: each 128-bit lane = `{ lo: 0x87, hi: 0 }`.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ghash_poly_x2() -> __m256i {
    _mm256_set_epi64x(0, 0x87, 0, 0x87)
}

/// Per-128-bit-lane reduce: returns `t0 + x^64 · t1 (mod x^128 + 0x87)` in each lane.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn gf2_128_reduce_x2(t0: __m256i, t1: __m256i, poly: __m256i) -> __m256i {
    let shifted = _mm256_bslli_epi128::<8>(t1);
    let red = _mm256_clmulepi64_epi128::<0x01>(t1, poly);
    _mm256_xor_si256(_mm256_xor_si256(t0, shifted), red)
}

/// 2 independent GF(2^128) products. `x` and `y` each hold 2 contiguous `F128`;
/// the result holds the 2 reduced products. Bit-identical to scalar `F128::mul`.
///
/// # Safety
/// Caller must ensure `avx2` and `vpclmulqdq` are available.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub unsafe fn ghash_mul_x2(x: __m256i, y: __m256i) -> __m256i {
    // SAFETY: caller carries avx2+vpclmulqdq.
    unsafe {
        let poly = ghash_poly_x2();
        let d0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
        let d2 = _mm256_clmulepi64_epi128::<0x11>(x, y);
        let x_xor = _mm256_xor_si256(x, _mm256_bsrli_epi128::<8>(x));
        let y_xor = _mm256_xor_si256(y, _mm256_bsrli_epi128::<8>(y));
        let dm = _mm256_clmulepi64_epi128::<0x00>(x_xor, y_xor);

        let d2_red = _mm256_xor_si256(
            _mm256_xor_si256(d2, _mm256_bslli_epi128::<8>(d2)),
            _mm256_clmulepi64_epi128::<0x01>(d2, poly),
        );
        let t1 = _mm256_xor_si256(_mm256_xor_si256(dm, d0), d2_red);
        gf2_128_reduce_x2(d0, t1, poly)
    }
}

/// 2 independent GF(2^128) products where both lanes of `y` have `hi == 0`
/// (degree <= 63). Uses 3 VPCLMULQDQ instead of 5.
///
/// # Safety
/// Caller must ensure `avx2` and `vpclmulqdq` are available, and that the high
/// 64-bit word of each 128-bit lane in `y` is zero.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub unsafe fn ghash_mul_small_x2(x: __m256i, y: __m256i) -> __m256i {
    // SAFETY: caller carries avx2+vpclmulqdq.
    unsafe {
        let poly = ghash_poly_x2();
        let d0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
        let d1 = _mm256_clmulepi64_epi128::<0x01>(x, y);
        gf2_128_reduce_x2(d0, d1, poly)
    }
}

/// Load 2 contiguous `F128` (lane i = `p[i]`) into a `__m256i`.
///
/// # Safety
/// `p` must point to 2 readable `F128`; `avx2` available.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn f128x2_loadu(p: *const F128) -> __m256i {
    // SAFETY: caller guarantees 2 readable F128 at p.
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// Store 2 contiguous `F128` from a `__m256i` to `p`.
///
/// # Safety
/// `p` must point to 2 writable `F128`; `avx2` available.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn f128x2_storeu(p: *mut F128, v: __m256i) {
    // SAFETY: caller guarantees 2 writable F128 at p.
    unsafe { _mm256_storeu_si256(p as *mut __m256i, v) }
}

/// Pack 2 `F128` scalars into a `__m256i` (lane 0 = `a`, lane 1 = `b`).
///
/// # Safety
/// Requires `avx2`.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn f128x2_set(a: F128, b: F128) -> __m256i {
    _mm256_set_epi64x(b.hi as i64, b.lo as i64, a.hi as i64, a.lo as i64)
}

/// Broadcast one `F128` into both 128-bit lanes of a `__m256i`.
///
/// # Safety
/// Requires `avx2`.
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn f128x2_broadcast(v: F128) -> __m256i {
    _mm256_broadcastsi128_si256(f128_to_m128i(v))
}

/// 2-lane unreduced GF(2^128) product accumulator (deferred reduction).
#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
#[derive(Clone, Copy)]
pub struct WideGhashX2 {
    lo: __m256i,
    hi: __m256i,
    mid: __m256i,
}

#[cfg(all(target_feature = "avx2", target_feature = "vpclmulqdq"))]
impl WideGhashX2 {
    /// Empty accumulator.
    ///
    /// # Safety
    /// Requires `avx2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn zero() -> Self {
        let z = _mm256_setzero_si256();
        Self {
            lo: z,
            hi: z,
            mid: z,
        }
    }

    /// XOR-accumulate the 2 unreduced products `x[i]·y[i]` into self.
    ///
    /// # Safety
    /// Requires `avx2` + `vpclmulqdq`.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub unsafe fn mul_acc(&mut self, x: __m256i, y: __m256i) {
        let d0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
        let d2 = _mm256_clmulepi64_epi128::<0x11>(x, y);
        let x_xor = _mm256_xor_si256(x, _mm256_bsrli_epi128::<8>(x));
        let y_xor = _mm256_xor_si256(y, _mm256_bsrli_epi128::<8>(y));
        let dm = _mm256_clmulepi64_epi128::<0x00>(x_xor, y_xor);
        let d1 = _mm256_xor_si256(_mm256_xor_si256(dm, d0), d2);
        self.lo = _mm256_xor_si256(self.lo, d0);
        self.hi = _mm256_xor_si256(self.hi, d2);
        self.mid = _mm256_xor_si256(self.mid, d1);
    }

    /// Horizontally XOR the 2 lanes into a scalar `F256Unreduced`.
    ///
    /// # Safety
    /// Requires `avx2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn fold(self) -> F256Unreduced {
        let xor2 = |v: __m256i| {
            _mm_xor_si128(
                _mm256_extracti128_si256::<0>(v),
                _mm256_extracti128_si256::<1>(v),
            )
        };
        let lo = m128i_to_f128(xor2(self.lo));
        let hi = m128i_to_f128(xor2(self.hi));
        let mid = m128i_to_f128(xor2(self.mid));
        F256Unreduced {
            r0: lo.lo,
            r1: lo.hi ^ mid.lo,
            r2: hi.lo ^ mid.hi,
            r3: hi.hi,
        }
    }
}

// -----------------------------------------------------------------------
// AVX-512 + VPCLMULQDQ: 4 independent GF(2^128) multiplies per instruction.
//
// Lane-parallel port of `ghash_mul_binius` above — same 4 product CLMULs +
// two-stage `0x87` reduction, applied independently in each 128-bit lane of
// a `__m512i`. A `__m512i` holds 4 contiguous `F128` (lane i = {lo_i, hi_i});
// since `F128` is `repr(C, align(16))` little-endian, 4 elements load
// directly with `_mm512_loadu_si512` — no shuffles. The reduction is the
// same field element as the scalar `ghash_mul_binius` (cross-checked in the
// ntt module's tests), reached by the identical operation sequence.
// -----------------------------------------------------------------------

/// Per-lane reduction-poly low word: each 128-bit lane = {lo: 0x87, hi: 0}.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f,vpclmulqdq")]
unsafe fn ghash_poly_x4() -> __m512i {
    _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87)
}

/// Per-128-bit-lane reduce: returns `t0 + x^64 · t1` (mod p) in each lane.
/// Mirrors one stage of `ghash_mul_binius`'s recursive reduction:
/// `t0 ^= (t1 << 64)` then `t0 ^= t1.hi · 0x87` (clmul imm `0x01` = hi qword
/// of `t1` × lo qword of `poly`).
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f,vpclmulqdq")]
unsafe fn gf2_128_reduce_x4(mut t0: __m512i, t1: __m512i) -> __m512i {
    // SAFETY: caller carries avx512f+vpclmulqdq.
    unsafe {
        let poly = ghash_poly_x4();
        t0 = _mm512_xor_si512(t0, _mm512_bslli_epi128::<8>(t1));
        t0 = _mm512_xor_si512(t0, _mm512_clmulepi64_epi128::<0x01>(t1, poly));
        t0
    }
}

/// 4 independent GF(2^128) products. `x` and `y` each hold 4 contiguous
/// `F128`; the result holds the 4 reduced products. Field-identical to
/// applying `ghash_mul_binius` to each lane.
///
/// # Safety
/// Caller must ensure `avx512f` + `vpclmulqdq` are available (statically
/// satisfied by the cfg gate and target-feature attribute).
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub unsafe fn ghash_mul_x4(x: __m512i, y: __m512i) -> __m512i {
    // SAFETY: caller carries avx512f+vpclmulqdq.
    unsafe {
        // Cross terms: x.hi·y.lo (imm 0x01) ^ x.lo·y.hi (imm 0x10), at x^64.
        let t1a = _mm512_clmulepi64_epi128::<0x01>(x, y);
        let t1b = _mm512_clmulepi64_epi128::<0x10>(x, y);
        let mut t1 = _mm512_xor_si512(t1a, t1b);
        // High product x.hi·y.hi (imm 0x11), folded into the cross.
        let t2 = _mm512_clmulepi64_epi128::<0x11>(x, y);
        t1 = gf2_128_reduce_x4(t1, t2);
        // Low product x.lo·y.lo (imm 0x00), then fold t1 down to the result.
        let t0 = _mm512_clmulepi64_epi128::<0x00>(x, y);
        gf2_128_reduce_x4(t0, t1)
    }
}

// -----------------------------------------------------------------------
// Deferred-reduction 4-lane accumulator (port of binius `WideGhashProduct`,
// 4 lanes wide). Widen each product with 4 CLMULs but DON'T reduce; XOR many
// into the accumulator; reduce once at the end. Per 128-bit lane the
// unreduced product is `lo + mid·x^64 + hi·x^128` with `lo = x.lo·y.lo`,
// `hi = x.hi·y.hi`, `mid = x.hi·y.lo ⊕ x.lo·y.hi` — the same limb split the
// scalar `mul_unreduced`/`F256Unreduced` uses. `fold()` horizontally XORs
// the 4 lanes into one scalar `F256Unreduced`; since `ghash_reduce` is
// F2-linear, fold-then-reduce equals XOR-of-per-lane-reduce, which equals
// the scalar `Σ mul_unreduced` then `reduce`.
// -----------------------------------------------------------------------

/// Load 4 contiguous `F128` (lane i = `p[i]`) into a `__m512i`.
///
/// # Safety
/// `p` must point to 4 readable `F128`; `avx512f` available (cfg-gated).
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn f128x4_loadu(p: *const F128) -> __m512i {
    // SAFETY: caller guarantees 4 readable F128 at p.
    unsafe { _mm512_loadu_si512(p as *const __m512i) }
}

/// Pack 4 `F128` scalars into a `__m512i` (lane 0 = `a`, …, lane 3 = `d`).
///
/// # Safety
/// Requires `avx512f`, as guaranteed by the cfg gate.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn f128x4_set(a: F128, b: F128, c: F128, d: F128) -> __m512i {
    // Pure register assembly; avx512f cfg-gated.
    _mm512_set_epi64(
        d.hi as i64,
        d.lo as i64,
        c.hi as i64,
        c.lo as i64,
        b.hi as i64,
        b.lo as i64,
        a.hi as i64,
        a.lo as i64,
    )
}

/// XOR the four 128-bit lanes of `v` into a single `__m128i`.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn xor4_lanes(v: __m512i) -> __m128i {
    // Register-only lane extracts + XOR; avx512f cfg-gated.
    let l0 = _mm512_extracti32x4_epi32::<0>(v);
    let l1 = _mm512_extracti32x4_epi32::<1>(v);
    let l2 = _mm512_extracti32x4_epi32::<2>(v);
    let l3 = _mm512_extracti32x4_epi32::<3>(v);
    _mm_xor_si128(_mm_xor_si128(l0, l1), _mm_xor_si128(l2, l3))
}

/// 4-lane unreduced GF(2^128) product accumulator (deferred reduction).
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[derive(Clone, Copy)]
pub struct WideGhashX4 {
    lo: __m512i,
    hi: __m512i,
    mid: __m512i,
}

#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
impl WideGhashX4 {
    /// Empty accumulator.
    ///
    /// # Safety
    /// `avx512f` available (cfg-gated).
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn zero() -> Self {
        let z = _mm512_setzero_si512();
        Self {
            lo: z,
            hi: z,
            mid: z,
        }
    }

    /// XOR-accumulate the 4 unreduced products `x[i]·y[i]` into self.
    ///
    /// # Safety
    /// `avx512f` + `vpclmulqdq` available (cfg-gated).
    #[inline]
    #[target_feature(enable = "avx512f,vpclmulqdq")]
    pub unsafe fn mul_acc(&mut self, x: __m512i, y: __m512i) {
        // Register-only widen (4 CLMULs) + XOR-accumulate; cfg-gated.
        self.lo = _mm512_xor_si512(self.lo, _mm512_clmulepi64_epi128::<0x00>(x, y));
        self.hi = _mm512_xor_si512(self.hi, _mm512_clmulepi64_epi128::<0x11>(x, y));
        let m = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x01>(x, y),
            _mm512_clmulepi64_epi128::<0x10>(x, y),
        );
        self.mid = _mm512_xor_si512(self.mid, m);
    }

    /// Horizontally XOR the 4 lanes and assemble a scalar `F256Unreduced`
    /// (NOT yet reduced, so it can be XORed with a scalar tail accumulator).
    ///
    /// # Safety
    /// `avx512f` + `sse4.1` available (cfg-gated + attr).
    #[inline]
    #[target_feature(enable = "avx512f,sse4.1")]
    pub unsafe fn fold(self) -> F256Unreduced {
        // SAFETY: caller carries avx512f+sse4.1.
        unsafe {
            let lo = xor4_lanes(self.lo);
            let hi = xor4_lanes(self.hi);
            let mid = xor4_lanes(self.mid);
            let lo_lo = _mm_extract_epi64::<0>(lo) as u64;
            let lo_hi = _mm_extract_epi64::<1>(lo) as u64;
            let hi_lo = _mm_extract_epi64::<0>(hi) as u64;
            let hi_hi = _mm_extract_epi64::<1>(hi) as u64;
            let mid_lo = _mm_extract_epi64::<0>(mid) as u64;
            let mid_hi = _mm_extract_epi64::<1>(mid) as u64;
            F256Unreduced {
                r0: lo_lo,
                r1: lo_hi ^ mid_lo,
                r2: hi_lo ^ mid_hi,
                r3: hi_hi,
            }
        }
    }
}

/// Dedicated square: carry-less squaring has no cross term (`(a+b)^2 = a^2 + b^2`
/// over GF(2)), so only the two diagonal CLMULs plus 2-stage reduction are needed.
///
/// # Safety
/// Requires `pclmulqdq`, as declared by the target-feature attribute.
#[inline]
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn ghash_square_x86(a: F128) -> F128 {
    // SAFETY: function carries the required target features.
    unsafe {
        let va = f128_to_m128i(a);
        let poly = ghash_poly_x1();
        let d0 = _mm_clmulepi64_si128::<0x00>(va, va);
        let d2 = _mm_clmulepi64_si128::<0x11>(va, va);
        let t1 = _mm_xor_si128(
            _mm_bslli_si128::<8>(d2),
            _mm_clmulepi64_si128::<0x01>(d2, poly),
        );
        m128i_to_f128(gf2_128_reduce_x1(d0, t1, poly))
    }
}
