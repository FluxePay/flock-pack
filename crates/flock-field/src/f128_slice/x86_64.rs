#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use core::arch::x86_64::{_mm256_permute2x128_si256, _mm256_xor_si256};
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use core::arch::x86_64::{
    __m512i, _mm_set_epi64x, _mm512_broadcast_i32x4, _mm512_loadu_si512, _mm512_permutex2var_epi64,
    _mm512_set_epi64, _mm512_storeu_si512, _mm512_xor_si512,
};

use crate::F128;
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use crate::gf2_128::x86_64::{f128x2_broadcast, f128x2_loadu, f128x2_storeu, ghash_mul_x2};
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use crate::gf2_128::x86_64::ghash_mul_x4;

/// Four-lane pair fold using AVX-512 lane deinterleaving and VPCLMULQDQ.
///
/// # Safety
/// Requires `avx512f` and `vpclmulqdq`.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(super) unsafe fn fold_pairs(src: &[F128], base: usize, dst: &mut [F128], r: F128) {
    // SAFETY: caller guarantees the target features and source bounds.
    unsafe {
        let r_bcast = _mm512_broadcast_i32x4(_mm_set_epi64x(r.hi as i64, r.lo as i64));
        // u64-element selectors: even 128-bit lanes -> {0,1,4,5,8,9,12,13},
        // odd -> {2,3,6,7,10,11,14,15} over concat(lo, hi).
        let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        let lanes = dst.len() & !3;
        let mut t = 0;
        while t < lanes {
            let s = 2 * (base + t);
            let lo = _mm512_loadu_si512(src.as_ptr().add(s) as *const __m512i);
            let hi = _mm512_loadu_si512(src.as_ptr().add(s + 4) as *const __m512i);
            let even = _mm512_permutex2var_epi64(lo, idx_even, hi);
            let odd = _mm512_permutex2var_epi64(lo, idx_odd, hi);
            let new = _mm512_xor_si512(even, ghash_mul_x4(r_bcast, _mm512_xor_si512(even, odd)));
            _mm512_storeu_si512(dst.as_mut_ptr().add(t) as *mut __m512i, new);
            t += 4;
        }
        portable_tail(src, base, dst, r, t);
    }
}

/// Two-lane pair fold using AVX2 128-bit lane deinterleaving and VPCLMULQDQ,
/// unrolled 2× (4 pairs per iteration) to hide CLMUL latency.
///
/// # Safety
/// Requires `avx2` and `vpclmulqdq`.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn fold_pairs(src: &[F128], base: usize, dst: &mut [F128], r: F128) {
    // SAFETY: caller guarantees the target features and source bounds.
    unsafe {
        let r_bcast = f128x2_broadcast(r);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut t = 0;
        let lanes4 = dst.len() & !3;
        while t < lanes4 {
            let s = 2 * (base + t);
            let v0 = f128x2_loadu(src_ptr.add(s));
            let v1 = f128x2_loadu(src_ptr.add(s + 2));
            let v2 = f128x2_loadu(src_ptr.add(s + 4));
            let v3 = f128x2_loadu(src_ptr.add(s + 6));

            let even0 = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let odd0 = _mm256_permute2x128_si256::<0x31>(v0, v1);
            let even1 = _mm256_permute2x128_si256::<0x20>(v2, v3);
            let odd1 = _mm256_permute2x128_si256::<0x31>(v2, v3);

            let res0 = _mm256_xor_si256(even0, ghash_mul_x2(r_bcast, _mm256_xor_si256(even0, odd0)));
            let res1 = _mm256_xor_si256(even1, ghash_mul_x2(r_bcast, _mm256_xor_si256(even1, odd1)));

            f128x2_storeu(dst_ptr.add(t), res0);
            f128x2_storeu(dst_ptr.add(t + 2), res1);
            t += 4;
        }
        let lanes2 = dst.len() & !1;
        while t < lanes2 {
            let s = 2 * (base + t);
            let v0 = f128x2_loadu(src_ptr.add(s));
            let v1 = f128x2_loadu(src_ptr.add(s + 2));
            let even = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let odd = _mm256_permute2x128_si256::<0x31>(v0, v1);
            let res = _mm256_xor_si256(even, ghash_mul_x2(r_bcast, _mm256_xor_si256(even, odd)));
            f128x2_storeu(dst_ptr.add(t), res);
            t += 2;
        }
        portable_tail(src, base, dst, r, t);
    }
}

#[inline]
fn portable_tail(src: &[F128], base: usize, dst: &mut [F128], r: F128, mut t: usize) {
    let one_plus_r = F128::ONE + r;
    while t < dst.len() {
        let s = 2 * (base + t);
        dst[t] = src[s] * one_plus_r + src[s + 1] * r;
        t += 1;
    }
}
