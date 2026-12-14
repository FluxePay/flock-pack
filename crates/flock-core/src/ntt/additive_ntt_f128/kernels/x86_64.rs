#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use core::arch::x86_64::{
    __m256i, _MM_HINT_T1, _mm_prefetch, _mm256_bslli_epi128, _mm256_bsrli_epi128,
    _mm256_clmulepi64_epi128, _mm256_permute2x128_si256, _mm256_set_epi64x, _mm256_setzero_si256,
    _mm256_xor_si256,
};
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use core::arch::x86_64::{
    __m512i, _mm_set_epi64x, _mm512_broadcast_i32x4, _mm512_loadu_si512, _mm512_setzero_si512,
    _mm512_storeu_si512, _mm512_xor_si512,
};

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use crate::field::gf2_128::x86_64::{f128x2_broadcast, f128x2_loadu, f128x2_storeu};
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use crate::field::gf2_128::x86_64::ghash_mul_x4;
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use crate::ntt::additive_ntt_f128::kernels::portable::butterfly_fused_3layer as butterfly_fused_3layer_portable;
use crate::{
    field::F128,
    ntt::additive_ntt_f128::kernels::portable::{
        butterfly_fused_2layer as butterfly_fused_2layer_portable, butterfly_fused_4layer,
        butterfly_row_pair as butterfly_row_pair_portable,
    },
};

// ---------------------------------------------------------------------------
// AVX2 + VPCLMULQDQ helpers (2-wide F128 per YMM, precomputed twiddle XOR)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ghash_poly_x2() -> __m256i {
    _mm256_set_epi64x(0, 0x87, 0, 0x87)
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tw_prep_x2(tw: F128) -> (__m256i, __m256i) {
    // SAFETY: target_feature(enable = "avx2") holds.
    unsafe {
        let vt = f128x2_broadcast(tw);
        let vx = _mm256_xor_si256(vt, _mm256_bsrli_epi128::<8>(vt));
        (vt, vx)
    }
}

/// 2-lane GF(2^128) multiply with precomputed `tw_xor = tw ^ (tw >> 64)` and
/// hoisted reduction polynomial `poly = {0x87, 0}`. Bit-identical to
/// `flock_field::gf2_128::x86_64::ghash_mul_x2`.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn ghash_mul_pre_x2(v: __m256i, tw: __m256i, tw_xor: __m256i, poly: __m256i) -> __m256i {
    let d0 = _mm256_clmulepi64_epi128::<0x00>(v, tw);
    let d2 = _mm256_clmulepi64_epi128::<0x11>(v, tw);
    let v_xor = _mm256_xor_si256(v, _mm256_bsrli_epi128::<8>(v));
    let dm = _mm256_clmulepi64_epi128::<0x00>(v_xor, tw_xor);

    let d2_red = _mm256_xor_si256(
        _mm256_xor_si256(d2, _mm256_bslli_epi128::<8>(d2)),
        _mm256_clmulepi64_epi128::<0x01>(d2, poly),
    );
    let t1 = _mm256_xor_si256(_mm256_xor_si256(dm, d0), d2_red);
    let shifted = _mm256_bslli_epi128::<8>(t1);
    let red = _mm256_clmulepi64_epi128::<0x01>(t1, poly);
    _mm256_xor_si256(_mm256_xor_si256(d0, shifted), red)
}

/// 2-lane GF(2^128) multiply when `tw.hi == 0` (3 VPCLMULQDQ instead of 5).
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn ghash_mul_small_pre_x2(v: __m256i, tw: __m256i, poly: __m256i) -> __m256i {
    let d0 = _mm256_clmulepi64_epi128::<0x00>(v, tw);
    let d1 = _mm256_clmulepi64_epi128::<0x01>(v, tw);
    let shifted = _mm256_bslli_epi128::<8>(d1);
    let red = _mm256_clmulepi64_epi128::<0x01>(d1, poly);
    _mm256_xor_si256(_mm256_xor_si256(d0, shifted), red)
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn bf_x2<const SMALL: bool>(
    u: &mut __m256i,
    v: &mut __m256i,
    tw: __m256i,
    tw_xor: __m256i,
    poly: __m256i,
) {
    // SAFETY: target_feature(enable = "avx2,vpclmulqdq") holds.
    unsafe {
        let prod = if SMALL {
            ghash_mul_small_pre_x2(*v, tw, poly)
        } else {
            ghash_mul_pre_x2(*v, tw, tw_xor, poly)
        };
        let nu = _mm256_xor_si256(*u, prod);
        *v = _mm256_xor_si256(*v, nu);
        *u = nu;
    }
}

/// Complete a 4-point butterfly in registers (4 state YMMs, peak 11 YMMs).
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn bf_4pt_x2<const SMALL: bool>(
    a: &mut __m256i,
    b: &mut __m256i,
    c: &mut __m256i,
    d: &mut __m256i,
    t_out_v: __m256i,
    t_out_x: __m256i,
    t_out_zero: bool,
    t_in0_v: __m256i,
    t_in0_x: __m256i,
    t_in0_zero: bool,
    t_in1_v: __m256i,
    t_in1_x: __m256i,
    poly: __m256i,
) {
    // SAFETY: target_feature(enable = "avx2,vpclmulqdq") holds.
    unsafe {
        if t_out_zero {
            *c = _mm256_xor_si256(*c, *a);
            *d = _mm256_xor_si256(*d, *b);
        } else {
            bf_x2::<SMALL>(a, c, t_out_v, t_out_x, poly);
            bf_x2::<SMALL>(b, d, t_out_v, t_out_x, poly);
        }
        if t_in0_zero {
            *b = _mm256_xor_si256(*b, *a);
        } else {
            bf_x2::<SMALL>(a, b, t_in0_v, t_in0_x, poly);
        }
        bf_x2::<SMALL>(c, d, t_in1_v, t_in1_x, poly);
    }
}

// ---------------------------------------------------------------------------
// 1-layer row pair
// ---------------------------------------------------------------------------

#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(super) unsafe fn butterfly_row_pair(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    // SAFETY: caller guarantees the target features and equal slice lengths.
    unsafe {
        let twiddle_lanes =
            _mm512_broadcast_i32x4(_mm_set_epi64x(twiddle.hi as i64, twiddle.lo as i64));
        let lanes = top.len() & !3;
        let mut i = 0;
        while i < lanes {
            let top_lanes = _mm512_loadu_si512(top.as_ptr().add(i) as *const __m512i);
            let bot_lanes = _mm512_loadu_si512(bot.as_ptr().add(i) as *const __m512i);
            let new_top = _mm512_xor_si512(top_lanes, ghash_mul_x4(twiddle_lanes, bot_lanes));
            let new_bot = _mm512_xor_si512(bot_lanes, new_top);
            _mm512_storeu_si512(top.as_mut_ptr().add(i) as *mut __m512i, new_top);
            _mm512_storeu_si512(bot.as_mut_ptr().add(i) as *mut __m512i, new_bot);
            i += 4;
        }
        butterfly_row_pair_portable(&mut top[i..], &mut bot[i..], twiddle);
    }
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_row_pair(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    // SAFETY: caller guarantees the target features and equal slice lengths.
    unsafe {
        let top_ptr = top.as_mut_ptr();
        let bot_ptr = bot.as_mut_ptr();
        let len = top.len();
        let mut i = 0;
        if twiddle == F128::ZERO {
            let lanes4 = len & !3;
            while i < lanes4 {
                let top0 = f128x2_loadu(top_ptr.add(i));
                let bot0 = f128x2_loadu(bot_ptr.add(i));
                let top1 = f128x2_loadu(top_ptr.add(i + 2));
                let bot1 = f128x2_loadu(bot_ptr.add(i + 2));
                f128x2_storeu(bot_ptr.add(i), _mm256_xor_si256(bot0, top0));
                f128x2_storeu(bot_ptr.add(i + 2), _mm256_xor_si256(bot1, top1));
                i += 4;
            }
            let lanes2 = len & !1;
            while i < lanes2 {
                let top0 = f128x2_loadu(top_ptr.add(i));
                let bot0 = f128x2_loadu(bot_ptr.add(i));
                f128x2_storeu(bot_ptr.add(i), _mm256_xor_si256(bot0, top0));
                i += 2;
            }
            while i < len {
                *bot_ptr.add(i) += *top_ptr.add(i);
                i += 1;
            }
            return;
        }
        let poly = ghash_poly_x2();
        let (tw, tw_xor) = tw_prep_x2(twiddle);
        if twiddle.hi == 0 {
            let lanes4 = len & !3;
            while i < lanes4 {
                let mut top0 = f128x2_loadu(top_ptr.add(i));
                let mut bot0 = f128x2_loadu(bot_ptr.add(i));
                let mut top1 = f128x2_loadu(top_ptr.add(i + 2));
                let mut bot1 = f128x2_loadu(bot_ptr.add(i + 2));
                bf_x2::<true>(&mut top0, &mut bot0, tw, tw_xor, poly);
                bf_x2::<true>(&mut top1, &mut bot1, tw, tw_xor, poly);
                f128x2_storeu(top_ptr.add(i), top0);
                f128x2_storeu(bot_ptr.add(i), bot0);
                f128x2_storeu(top_ptr.add(i + 2), top1);
                f128x2_storeu(bot_ptr.add(i + 2), bot1);
                i += 4;
            }
            let lanes2 = len & !1;
            while i < lanes2 {
                let mut top0 = f128x2_loadu(top_ptr.add(i));
                let mut bot0 = f128x2_loadu(bot_ptr.add(i));
                bf_x2::<true>(&mut top0, &mut bot0, tw, tw_xor, poly);
                f128x2_storeu(top_ptr.add(i), top0);
                f128x2_storeu(bot_ptr.add(i), bot0);
                i += 2;
            }
        } else {
            let lanes4 = len & !3;
            while i < lanes4 {
                let mut top0 = f128x2_loadu(top_ptr.add(i));
                let mut bot0 = f128x2_loadu(bot_ptr.add(i));
                let mut top1 = f128x2_loadu(top_ptr.add(i + 2));
                let mut bot1 = f128x2_loadu(bot_ptr.add(i + 2));
                bf_x2::<false>(&mut top0, &mut bot0, tw, tw_xor, poly);
                bf_x2::<false>(&mut top1, &mut bot1, tw, tw_xor, poly);
                f128x2_storeu(top_ptr.add(i), top0);
                f128x2_storeu(bot_ptr.add(i), bot0);
                f128x2_storeu(top_ptr.add(i + 2), top1);
                f128x2_storeu(bot_ptr.add(i + 2), bot1);
                i += 4;
            }
            let lanes2 = len & !1;
            while i < lanes2 {
                let mut top0 = f128x2_loadu(top_ptr.add(i));
                let mut bot0 = f128x2_loadu(bot_ptr.add(i));
                bf_x2::<false>(&mut top0, &mut bot0, tw, tw_xor, poly);
                f128x2_storeu(top_ptr.add(i), top0);
                f128x2_storeu(bot_ptr.add(i), bot0);
                i += 2;
            }
        }
        if i < len {
            butterfly_row_pair_portable(&mut top[i..], &mut bot[i..], twiddle);
        }
    }
}

// ---------------------------------------------------------------------------
// Fused 2-layer (4-point) butterfly
// ---------------------------------------------------------------------------

#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_2layer(
    a: &mut [F128],
    b: &mut [F128],
    c: &mut [F128],
    d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    // SAFETY: caller guarantees the target features and equal slice lengths.
    unsafe {
        let broadcast =
            |value: F128| _mm512_broadcast_i32x4(_mm_set_epi64x(value.hi as i64, value.lo as i64));
        let outer = broadcast(t_outer);
        let inner_a = broadcast(t_inner_a);
        let inner_b = broadcast(t_inner_b);
        let lanes = a.len() & !3;
        let mut i = 0;
        while i < lanes {
            let mut va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
            let mut vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
            let mut vc = _mm512_loadu_si512(c.as_ptr().add(i) as *const __m512i);
            let mut vd = _mm512_loadu_si512(d.as_ptr().add(i) as *const __m512i);

            let new_a = _mm512_xor_si512(va, ghash_mul_x4(outer, vc));
            vc = _mm512_xor_si512(vc, new_a);
            va = new_a;
            let new_b = _mm512_xor_si512(vb, ghash_mul_x4(outer, vd));
            vd = _mm512_xor_si512(vd, new_b);
            vb = new_b;

            let new_a = _mm512_xor_si512(va, ghash_mul_x4(inner_a, vb));
            vb = _mm512_xor_si512(vb, new_a);
            va = new_a;
            let new_c = _mm512_xor_si512(vc, ghash_mul_x4(inner_b, vd));
            vd = _mm512_xor_si512(vd, new_c);
            vc = new_c;

            _mm512_storeu_si512(a.as_mut_ptr().add(i) as *mut __m512i, va);
            _mm512_storeu_si512(b.as_mut_ptr().add(i) as *mut __m512i, vb);
            _mm512_storeu_si512(c.as_mut_ptr().add(i) as *mut __m512i, vc);
            _mm512_storeu_si512(d.as_mut_ptr().add(i) as *mut __m512i, vd);
            i += 4;
        }
        butterfly_fused_2layer_portable(
            &mut a[i..],
            &mut b[i..],
            &mut c[i..],
            &mut d[i..],
            t_outer,
            t_inner_a,
            t_inner_b,
        );
    }
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn butterfly_fused_2layer_impl<const ALL_SMALL: bool>(
    a: &mut [F128],
    b: &mut [F128],
    c: &mut [F128],
    d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    // SAFETY: caller guarantees target features and equal slice lengths.
    unsafe {
        let poly = ghash_poly_x2();
        let (outer, outer_x) = tw_prep_x2(t_outer);
        let (inner_a, inner_a_x) = tw_prep_x2(t_inner_a);
        let (inner_b, inner_b_x) = tw_prep_x2(t_inner_b);
        let ap = a.as_mut_ptr();
        let bp = b.as_mut_ptr();
        let cp = c.as_mut_ptr();
        let dp = d.as_mut_ptr();
        let len = a.len();
        let lanes = len & !1;
        let mut i = 0;
        while i < lanes {
            let mut va = f128x2_loadu(ap.add(i));
            let mut vb = f128x2_loadu(bp.add(i));
            let mut vc = f128x2_loadu(cp.add(i));
            let mut vd = f128x2_loadu(dp.add(i));

            bf_4pt_x2::<ALL_SMALL>(
                &mut va, &mut vb, &mut vc, &mut vd, outer, outer_x, false, inner_a, inner_a_x,
                false, inner_b, inner_b_x, poly,
            );

            f128x2_storeu(ap.add(i), va);
            f128x2_storeu(bp.add(i), vb);
            f128x2_storeu(cp.add(i), vc);
            f128x2_storeu(dp.add(i), vd);
            i += 2;
        }
        if i < len {
            butterfly_fused_2layer_portable(
                &mut a[i..],
                &mut b[i..],
                &mut c[i..],
                &mut d[i..],
                t_outer,
                t_inner_a,
                t_inner_b,
            );
        }
    }
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_2layer(
    a: &mut [F128],
    b: &mut [F128],
    c: &mut [F128],
    d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    // SAFETY: caller guarantees the target features and equal slice lengths.
    unsafe {
        if t_outer == F128::ZERO && t_inner_a == F128::ZERO {
            let poly = ghash_poly_x2();
            let (ib, ib_x) = tw_prep_x2(t_inner_b);
            let small_b = t_inner_b.hi == 0;
            let ap = a.as_ptr();
            let bp = b.as_mut_ptr();
            let cp = c.as_mut_ptr();
            let dp = d.as_mut_ptr();
            let len = a.len();
            let lanes = len & !1;
            let mut i = 0;
            if small_b {
                while i < lanes {
                    let va = f128x2_loadu(ap.add(i));
                    let vb = f128x2_loadu(bp.add(i));
                    let mut vc = _mm256_xor_si256(f128x2_loadu(cp.add(i)), va);
                    let mut vd = _mm256_xor_si256(f128x2_loadu(dp.add(i)), vb);
                    f128x2_storeu(bp.add(i), _mm256_xor_si256(vb, va));
                    bf_x2::<true>(&mut vc, &mut vd, ib, ib_x, poly);
                    f128x2_storeu(cp.add(i), vc);
                    f128x2_storeu(dp.add(i), vd);
                    i += 2;
                }
            } else {
                while i < lanes {
                    let va = f128x2_loadu(ap.add(i));
                    let vb = f128x2_loadu(bp.add(i));
                    let mut vc = _mm256_xor_si256(f128x2_loadu(cp.add(i)), va);
                    let mut vd = _mm256_xor_si256(f128x2_loadu(dp.add(i)), vb);
                    f128x2_storeu(bp.add(i), _mm256_xor_si256(vb, va));
                    bf_x2::<false>(&mut vc, &mut vd, ib, ib_x, poly);
                    f128x2_storeu(cp.add(i), vc);
                    f128x2_storeu(dp.add(i), vd);
                    i += 2;
                }
            }
            if i < len {
                butterfly_fused_2layer_portable(
                    &mut a[i..],
                    &mut b[i..],
                    &mut c[i..],
                    &mut d[i..],
                    t_outer,
                    t_inner_a,
                    t_inner_b,
                );
            }
            return;
        }
        if (t_outer.hi | t_inner_a.hi | t_inner_b.hi) == 0 {
            butterfly_fused_2layer_impl::<true>(a, b, c, d, t_outer, t_inner_a, t_inner_b);
        } else {
            butterfly_fused_2layer_impl::<false>(a, b, c, d, t_outer, t_inner_a, t_inner_b);
        }
    }
}

// ---------------------------------------------------------------------------
// Fused 3-layer (8-point) row-range butterfly (hoisted twiddles, minimal stack)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn butterfly_fused_3layer_rows_impl<const INNER_SMALL: bool>(
    ptr: *mut F128,
    eighth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    t0: F128,
    t1: &[F128; 2],
    t2: &[F128; 4],
) {
    // SAFETY: caller guarantees target features, pointer validity, and disjointness.
    unsafe {
        let poly = ghash_poly_x2();
        let (vt0, xt0) = tw_prep_x2(t0);
        let (vt1_0, xt1_0) = tw_prep_x2(t1[0]);
        let (vt1_1, xt1_1) = tw_prep_x2(t1[1]);
        let (vt2_0, xt2_0) = tw_prep_x2(t2[0]);
        let (vt2_1, xt2_1) = tw_prep_x2(t2[1]);
        let (vt2_2, xt2_2) = tw_prep_x2(t2[2]);
        let (vt2_3, xt2_3) = tw_prep_x2(t2[3]);

        let t0_zero = t0 == F128::ZERO;
        let t1_0_zero = t1[0] == F128::ZERO;
        let t2_0_zero = t2[0] == F128::ZERO;

        let lanes2 = live & !1;
        let row_stride = eighth * num_ntts;

        for r in row_start..row_end {
            let r_base = ptr.add(r * num_ntts);
            let p0 = r_base;
            let p1 = r_base.add(row_stride);
            let p2 = r_base.add(2 * row_stride);
            let p3 = r_base.add(3 * row_stride);
            let p4 = r_base.add(4 * row_stride);
            let p5 = r_base.add(5 * row_stride);
            let p6 = r_base.add(6 * row_stride);
            let p7 = r_base.add(7 * row_stride);

            let mut i = 0;
            while i < lanes2 {
                // Stage 0: keep top 4 rows (a, b, c, d) in YMM registers (zero
                // stack traffic for the top half) and spill only bot[0..4].
                let mut a = f128x2_loadu(p0.add(i));
                let mut b = f128x2_loadu(p1.add(i));
                let mut c = f128x2_loadu(p2.add(i));
                let mut d = f128x2_loadu(p3.add(i));
                let mut e = f128x2_loadu(p4.add(i));
                let mut f = f128x2_loadu(p5.add(i));
                let mut g = f128x2_loadu(p6.add(i));
                let mut h = f128x2_loadu(p7.add(i));

                if t0_zero {
                    e = _mm256_xor_si256(e, a);
                    f = _mm256_xor_si256(f, b);
                    g = _mm256_xor_si256(g, c);
                    h = _mm256_xor_si256(h, d);
                } else {
                    bf_x2::<false>(&mut a, &mut e, vt0, xt0, poly);
                    bf_x2::<false>(&mut b, &mut f, vt0, xt0, poly);
                    bf_x2::<false>(&mut c, &mut g, vt0, xt0, poly);
                    bf_x2::<false>(&mut d, &mut h, vt0, xt0, poly);
                }
                let bot = [e, f, g, h];

                // Top 4-point butterfly in registers -> store p0..p3.
                bf_4pt_x2::<INNER_SMALL>(
                    &mut a, &mut b, &mut c, &mut d, vt1_0, xt1_0, t1_0_zero, vt2_0, xt2_0,
                    t2_0_zero, vt2_1, xt2_1, poly,
                );
                f128x2_storeu(p0.add(i), a);
                f128x2_storeu(p1.add(i), b);
                f128x2_storeu(p2.add(i), c);
                f128x2_storeu(p3.add(i), d);

                // Bottom 4-point butterfly in registers -> store p4..p7.
                let [mut e, mut f, mut g, mut h] = bot;
                bf_4pt_x2::<INNER_SMALL>(
                    &mut e, &mut f, &mut g, &mut h, vt1_1, xt1_1, false, vt2_2, xt2_2, false,
                    vt2_3, xt2_3, poly,
                );
                f128x2_storeu(p4.add(i), e);
                f128x2_storeu(p5.add(i), f);
                f128x2_storeu(p6.add(i), g);
                f128x2_storeu(p7.add(i), h);

                i += 2;
            }

            if i < live {
                let tail = live - i;
                butterfly_fused_3layer_portable(
                    [
                        core::slice::from_raw_parts_mut(p0.add(i), tail),
                        core::slice::from_raw_parts_mut(p1.add(i), tail),
                        core::slice::from_raw_parts_mut(p2.add(i), tail),
                        core::slice::from_raw_parts_mut(p3.add(i), tail),
                        core::slice::from_raw_parts_mut(p4.add(i), tail),
                        core::slice::from_raw_parts_mut(p5.add(i), tail),
                        core::slice::from_raw_parts_mut(p6.add(i), tail),
                        core::slice::from_raw_parts_mut(p7.add(i), tail),
                    ],
                    t0,
                    t1,
                    t2,
                );
            }
        }
    }
}

/// 2-wide AVX2+VPCLMULQDQ fused three-layer (8-point) row-range butterfly.
/// Hoists twiddle setup once per tile and uses a 4+4 zero-spill register
/// schedule with small-twiddle specialization for bottom layers.
///
/// # Safety
/// Caller guarantees avx2+vpclmulqdq, valid pointer geometry, `live <= num_ntts`,
/// and disjoint row ranges across concurrent calls.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_3layer_rows_x86(
    ptr: *mut F128,
    eighth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    t0: F128,
    t1: &[F128; 2],
    t2: &[F128; 4],
) {
    let inner_small = (t1[0].hi | t1[1].hi | t2[0].hi | t2[1].hi | t2[2].hi | t2[3].hi) == 0;
    // SAFETY: forwarded caller contract.
    unsafe {
        if inner_small {
            butterfly_fused_3layer_rows_impl::<true>(
                ptr, eighth, num_ntts, live, row_start, row_end, t0, t1, t2,
            );
        } else {
            butterfly_fused_3layer_rows_impl::<false>(
                ptr, eighth, num_ntts, live, row_start, row_end, t0, t1, t2,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Fused 4-layer (16-point) row-range butterfly (quad-fused Stage 0+1)
// ---------------------------------------------------------------------------

/// # Safety
/// The caller guarantees target features, pointer validity, `live <= num_ntts`,
/// and disjoint rows across concurrent calls.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline(never)]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_rows_io(
    src_ptr: *const F128,
    dst_ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: caller provides target features and pointer geometry.
    unsafe {
        let broadcast =
            |value: F128| _mm512_broadcast_i32x4(_mm_set_epi64x(value.hi as i64, value.lo as i64));
        let tw_v: [__m512i; 15] = core::array::from_fn(|i| broadcast(twiddles[i]));
        let lanes = live & !3;
        for r in row_start..row_end {
            let srow = |i: usize| src_ptr.add((i * sixteenth + r) * num_ntts);
            let drow = |i: usize| dst_ptr.add((i * sixteenth + r) * num_ntts);
            let mut lane = 0;
            while lane < lanes {
                let mut values = [_mm512_setzero_si512(); 16];
                for (i, value) in values.iter_mut().enumerate() {
                    *value = _mm512_loadu_si512(srow(i).add(lane) as *const __m512i);
                }

                macro_rules! butterfly {
                    ($u:expr, $v:expr, $twiddle:expr) => {{
                        let new_u =
                            _mm512_xor_si512(values[$u], ghash_mul_x4($twiddle, values[$v]));
                        values[$v] = _mm512_xor_si512(values[$v], new_u);
                        values[$u] = new_u;
                    }};
                }

                for i in 0..8 {
                    butterfly!(i, i + 8, tw_v[0]);
                }
                for s in 0..2 {
                    for i in 0..4 {
                        butterfly!(8 * s + i, 8 * s + i + 4, tw_v[1 + s]);
                    }
                }
                for s in 0..4 {
                    for i in 0..2 {
                        butterfly!(4 * s + i, 4 * s + i + 2, tw_v[3 + s]);
                    }
                }
                for s in 0..8 {
                    butterfly!(2 * s, 2 * s + 1, tw_v[7 + s]);
                }

                for (i, value) in values.iter().enumerate() {
                    _mm512_storeu_si512(drow(i).add(lane) as *mut __m512i, *value);
                }
                lane += 4;
            }

            while lane < live {
                let mut values = [F128::ZERO; 16];
                for (i, value) in values.iter_mut().enumerate() {
                    *value = *srow(i).add(lane);
                }
                butterfly_fused_4layer(&mut values, twiddles);
                for (i, value) in values.iter().enumerate() {
                    *drow(i).add(lane) = *value;
                }
                lane += 1;
            }
        }
    }
}

/// # Safety
/// The caller guarantees target features, pointer validity, `live <= num_ntts`,
/// and disjoint rows across concurrent calls.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[inline]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_rows(
    ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: caller provides target features and pointer geometry.
    unsafe {
        butterfly_fused_4layer_rows_io(
            ptr as *const F128,
            ptr,
            sixteenth,
            num_ntts,
            live,
            row_start,
            row_end,
            twiddles,
        );
    }
}

/// Complete a 16-point butterfly on 4 lanes (`2 × __m256i` per point) from
/// `src_base` to `dst_base` (`src_base == dst_base` for in-place) using a
/// quad-fused Stage 0+1 schedule: layers 0 and 1 run back-to-back in registers
/// on quads `(i, i+4, i+8, i+12)`, writing four 4-point L1 buffers once, then
/// layers 2 and 3 finish each 4-point quad in 4 state YMMs and store to `dst`.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn butterfly_16pt_quad_io<const INNER2_SMALL: bool>(
    src_base: *const F128,
    dst_base: *mut F128,
    row_stride: usize,
    lane: usize,
    tw_v: &[__m256i; 15],
    tw_x: &[__m256i; 15],
    t0_zero: bool,
    t1_zero: bool,
    t3_zero: bool,
    t7_zero: bool,
    poly: __m256i,
) {
    // SAFETY: caller guarantees target features and 16 valid 4-element rows.
    unsafe {
        let srow = |i: usize| src_base.add(i * row_stride + lane);
        let drow = |i: usize| dst_base.add(i * row_stride + lane);

        // Four 4-point quads (256 B each = 1 KiB total in L1D).
        let mut q0 = [[_mm256_setzero_si256(); 2]; 4];
        let mut q1 = [[_mm256_setzero_si256(); 2]; 4];
        let mut q2 = [[_mm256_setzero_si256(); 2]; 4];
        let mut q3 = [[_mm256_setzero_si256(); 2]; 4];

        // Layers 0 & 1 fused in registers: touches only 4 external cache lines
        // per `i` (4 <= 8-way L1D -> zero set conflicts) and eliminates all
        // intermediate stack stores between Layer 0 and Layer 1.
        for i in 0..4 {
            let p0 = srow(i);
            let p1 = srow(i + 4);
            let p2 = srow(i + 8);
            let p3 = srow(i + 12);

            for v in 0..2 {
                let off = v * 2;
                let mut a = f128x2_loadu(p0.add(off));
                let mut b = f128x2_loadu(p1.add(off));
                let mut c = f128x2_loadu(p2.add(off));
                let mut d = f128x2_loadu(p3.add(off));

                // Layer 0: (a, c) and (b, d) @ tw[0].
                if t0_zero {
                    c = _mm256_xor_si256(c, a);
                    d = _mm256_xor_si256(d, b);
                } else {
                    bf_x2::<false>(&mut a, &mut c, tw_v[0], tw_x[0], poly);
                    bf_x2::<false>(&mut b, &mut d, tw_v[0], tw_x[0], poly);
                }

                // Layer 1: (a, b) @ tw[1] and (c, d) @ tw[2].
                if t1_zero {
                    b = _mm256_xor_si256(b, a);
                } else {
                    bf_x2::<false>(&mut a, &mut b, tw_v[1], tw_x[1], poly);
                }
                bf_x2::<false>(&mut c, &mut d, tw_v[2], tw_x[2], poly);

                q0[i][v] = a;
                q1[i][v] = b;
                q2[i][v] = c;
                q3[i][v] = d;
            }
        }

        // Layers 2 & 3 on each 4-point quad in registers (4 state YMMs -> zero spills).
        for v in 0..2 {
            let off = v * 2;
            let [mut a, mut b, mut c, mut d] = [q0[0][v], q0[1][v], q0[2][v], q0[3][v]];
            bf_4pt_x2::<INNER2_SMALL>(
                &mut a, &mut b, &mut c, &mut d, tw_v[3], tw_x[3], t3_zero, tw_v[7], tw_x[7],
                t7_zero, tw_v[8], tw_x[8], poly,
            );
            f128x2_storeu(drow(0).add(off), a);
            f128x2_storeu(drow(1).add(off), b);
            f128x2_storeu(drow(2).add(off), c);
            f128x2_storeu(drow(3).add(off), d);
        }
        for v in 0..2 {
            let off = v * 2;
            let [mut a, mut b, mut c, mut d] = [q1[0][v], q1[1][v], q1[2][v], q1[3][v]];
            bf_4pt_x2::<INNER2_SMALL>(
                &mut a, &mut b, &mut c, &mut d, tw_v[4], tw_x[4], false, tw_v[9], tw_x[9], false,
                tw_v[10], tw_x[10], poly,
            );
            f128x2_storeu(drow(4).add(off), a);
            f128x2_storeu(drow(5).add(off), b);
            f128x2_storeu(drow(6).add(off), c);
            f128x2_storeu(drow(7).add(off), d);
        }
        for v in 0..2 {
            let off = v * 2;
            let [mut a, mut b, mut c, mut d] = [q2[0][v], q2[1][v], q2[2][v], q2[3][v]];
            bf_4pt_x2::<INNER2_SMALL>(
                &mut a, &mut b, &mut c, &mut d, tw_v[5], tw_x[5], false, tw_v[11], tw_x[11], false,
                tw_v[12], tw_x[12], poly,
            );
            f128x2_storeu(drow(8).add(off), a);
            f128x2_storeu(drow(9).add(off), b);
            f128x2_storeu(drow(10).add(off), c);
            f128x2_storeu(drow(11).add(off), d);
        }
        for v in 0..2 {
            let off = v * 2;
            let [mut a, mut b, mut c, mut d] = [q3[0][v], q3[1][v], q3[2][v], q3[3][v]];
            bf_4pt_x2::<INNER2_SMALL>(
                &mut a, &mut b, &mut c, &mut d, tw_v[6], tw_x[6], false, tw_v[13], tw_x[13], false,
                tw_v[14], tw_x[14], poly,
            );
            f128x2_storeu(drow(12).add(off), a);
            f128x2_storeu(drow(13).add(off), b);
            f128x2_storeu(drow(14).add(off), c);
            f128x2_storeu(drow(15).add(off), d);
        }
    }
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn butterfly_fused_4layer_rows_io_impl<const INNER2_SMALL: bool>(
    src_ptr: *const F128,
    dst_ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: caller guarantees target features, pointer validity, and disjointness.
    unsafe {
        let poly = ghash_poly_x2();
        let mut tw_v = [_mm256_setzero_si256(); 15];
        let mut tw_x = [_mm256_setzero_si256(); 15];
        for i in 0..15 {
            let (v, x) = tw_prep_x2(twiddles[i]);
            tw_v[i] = v;
            tw_x[i] = x;
        }
        let t0_zero = twiddles[0] == F128::ZERO;
        let t1_zero = twiddles[1] == F128::ZERO;
        let t3_zero = twiddles[3] == F128::ZERO;
        let t7_zero = twiddles[7] == F128::ZERO;

        let lanes4 = live & !3;
        let lanes2 = live & !1;
        let row_stride = sixteenth * num_ntts;
        let prefetch_l2 = sixteenth >= 64 && core::ptr::eq(src_ptr, dst_ptr as *const F128);

        for r in row_start..row_end {
            let s_base = src_ptr.add(r * num_ntts);
            let d_base = dst_ptr.add(r * num_ntts);

            if prefetch_l2 && r + 1 < row_end {
                let next_base = s_base.add(num_ntts);
                for i in 0..16 {
                    _mm_prefetch::<_MM_HINT_T1>(next_base.add(i * row_stride) as *const i8);
                }
            }

            let mut lane = 0;
            while lane < lanes4 {
                butterfly_16pt_quad_io::<INNER2_SMALL>(
                    s_base, d_base, row_stride, lane, &tw_v, &tw_x, t0_zero, t1_zero, t3_zero,
                    t7_zero, poly,
                );
                lane += 4;
            }

            // 2-lane tail: same quad-fused Stage 0+1 schedule for 1 vector.
            if lane < lanes2 {
                let srow = |i: usize| s_base.add(i * row_stride + lane);
                let drow = |i: usize| d_base.add(i * row_stride + lane);
                let mut q0 = [_mm256_setzero_si256(); 4];
                let mut q1 = [_mm256_setzero_si256(); 4];
                let mut q2 = [_mm256_setzero_si256(); 4];
                let mut q3 = [_mm256_setzero_si256(); 4];
                for i in 0..4 {
                    let mut a = f128x2_loadu(srow(i));
                    let mut b = f128x2_loadu(srow(i + 4));
                    let mut c = f128x2_loadu(srow(i + 8));
                    let mut d = f128x2_loadu(srow(i + 12));
                    if t0_zero {
                        c = _mm256_xor_si256(c, a);
                        d = _mm256_xor_si256(d, b);
                    } else {
                        bf_x2::<false>(&mut a, &mut c, tw_v[0], tw_x[0], poly);
                        bf_x2::<false>(&mut b, &mut d, tw_v[0], tw_x[0], poly);
                    }
                    if t1_zero {
                        b = _mm256_xor_si256(b, a);
                    } else {
                        bf_x2::<false>(&mut a, &mut b, tw_v[1], tw_x[1], poly);
                    }
                    bf_x2::<false>(&mut c, &mut d, tw_v[2], tw_x[2], poly);
                    q0[i] = a;
                    q1[i] = b;
                    q2[i] = c;
                    q3[i] = d;
                }
                let [mut a, mut b, mut c, mut d] = q0;
                bf_4pt_x2::<INNER2_SMALL>(
                    &mut a, &mut b, &mut c, &mut d, tw_v[3], tw_x[3], t3_zero, tw_v[7], tw_x[7],
                    t7_zero, tw_v[8], tw_x[8], poly,
                );
                f128x2_storeu(drow(0), a);
                f128x2_storeu(drow(1), b);
                f128x2_storeu(drow(2), c);
                f128x2_storeu(drow(3), d);

                let [mut a, mut b, mut c, mut d] = q1;
                bf_4pt_x2::<INNER2_SMALL>(
                    &mut a, &mut b, &mut c, &mut d, tw_v[4], tw_x[4], false, tw_v[9], tw_x[9],
                    false, tw_v[10], tw_x[10], poly,
                );
                f128x2_storeu(drow(4), a);
                f128x2_storeu(drow(5), b);
                f128x2_storeu(drow(6), c);
                f128x2_storeu(drow(7), d);

                let [mut a, mut b, mut c, mut d] = q2;
                bf_4pt_x2::<INNER2_SMALL>(
                    &mut a, &mut b, &mut c, &mut d, tw_v[5], tw_x[5], false, tw_v[11], tw_x[11],
                    false, tw_v[12], tw_x[12], poly,
                );
                f128x2_storeu(drow(8), a);
                f128x2_storeu(drow(9), b);
                f128x2_storeu(drow(10), c);
                f128x2_storeu(drow(11), d);

                let [mut a, mut b, mut c, mut d] = q3;
                bf_4pt_x2::<INNER2_SMALL>(
                    &mut a, &mut b, &mut c, &mut d, tw_v[6], tw_x[6], false, tw_v[13], tw_x[13],
                    false, tw_v[14], tw_x[14], poly,
                );
                f128x2_storeu(drow(12), a);
                f128x2_storeu(drow(13), b);
                f128x2_storeu(drow(14), c);
                f128x2_storeu(drow(15), d);
                lane += 2;
            }

            // 1-lane scalar tail.
            if lane < live {
                let mut values = [F128::ZERO; 16];
                for (i, value) in values.iter_mut().enumerate() {
                    *value = *s_base.add(i * row_stride + lane);
                }
                butterfly_fused_4layer(&mut values, twiddles);
                for (i, value) in values.iter().enumerate() {
                    *d_base.add(i * row_stride + lane) = *value;
                }
            }
        }
    }
}

/// Out-of-place (or in-place when `src_ptr == dst_ptr`) 2-wide AVX2+VPCLMULQDQ
/// fused four-layer (16-point) row-range butterfly.
///
/// # Safety
/// The caller guarantees target features, pointer validity, `live <= num_ntts`,
/// and disjoint destination rows across concurrent calls.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_rows_io(
    src_ptr: *const F128,
    dst_ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 15],
) {
    let inner2_small = (twiddles[3].hi
        | twiddles[4].hi
        | twiddles[5].hi
        | twiddles[6].hi
        | twiddles[7].hi
        | twiddles[8].hi
        | twiddles[9].hi
        | twiddles[10].hi
        | twiddles[11].hi
        | twiddles[12].hi
        | twiddles[13].hi
        | twiddles[14].hi)
        == 0;
    // SAFETY: caller guarantees target features and pointer geometry.
    unsafe {
        if inner2_small {
            butterfly_fused_4layer_rows_io_impl::<true>(
                src_ptr, dst_ptr, sixteenth, num_ntts, live, row_start, row_end, twiddles,
            );
        } else {
            butterfly_fused_4layer_rows_io_impl::<false>(
                src_ptr, dst_ptr, sixteenth, num_ntts, live, row_start, row_end, twiddles,
            );
        }
    }
}

/// 2-wide AVX2+VPCLMULQDQ fused four-layer (16-point) row-range butterfly.
///
/// Marked `#[inline(never)]` so its ~2 KiB L1 staging frame stays isolated from
/// Rayon work-stealing stack frames under ThinLTO.
///
/// # Safety
/// The caller guarantees target features, pointer validity, `live <= num_ntts`,
/// and disjoint rows across concurrent calls.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_rows(
    ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: caller guarantees target features and pointer geometry.
    unsafe {
        butterfly_fused_4layer_rows_io(
            ptr as *const F128,
            ptr,
            sixteenth,
            num_ntts,
            live,
            row_start,
            row_end,
            twiddles,
        );
    }
}

/// AVX2 4×4 in-register transpose of `num_pts` points (spaced by `pt_stride`)
/// over `nr` consecutive rows starting at `row_off`, across `live` lane-major
/// lanes (`q[lane * d + ...]`) into interleaved `dst[(idx * nr + dr) * batch_cap + lane]`.
///
/// # Safety
/// Caller guarantees `q` has `live * d` readable `F128`s, `dst` has
/// `num_pts * nr * batch_cap` writable `F128`s, `live <= batch_cap`, and
/// `(num_pts - 1) * pt_stride + row_off + nr <= d`.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transpose_lane_major_pts_tile(
    q: *const F128,
    dst: *mut F128,
    d: usize,
    batch_cap: usize,
    live: usize,
    pt_stride: usize,
    row_off: usize,
    num_pts: usize,
    nr: usize,
) {
    // SAFETY: caller guarantees bounds and target features.
    unsafe {
        let nr4 = nr & !3;
        let live4 = live & !3;
        for idx in 0..num_pts {
            let dst_i = dst.add(idx * nr * batch_cap);
            let q_pt_off = idx * pt_stride + row_off;

            let mut lane_blk = 0;
            while lane_blk < live4 {
                let p_q0 = q.add(lane_blk * d + q_pt_off);
                let p_q1 = p_q0.add(d);
                let p_q2 = p_q1.add(d);
                let p_q3 = p_q2.add(d);

                let mut dr = 0;
                while dr < nr4 {
                    let l0a = f128x2_loadu(p_q0.add(dr));
                    let l0b = f128x2_loadu(p_q0.add(dr + 2));
                    let l1a = f128x2_loadu(p_q1.add(dr));
                    let l1b = f128x2_loadu(p_q1.add(dr + 2));
                    let l2a = f128x2_loadu(p_q2.add(dr));
                    let l2b = f128x2_loadu(p_q2.add(dr + 2));
                    let l3a = f128x2_loadu(p_q3.add(dr));
                    let l3b = f128x2_loadu(p_q3.add(dr + 2));

                    let d0 = dst_i.add(dr * batch_cap + lane_blk);
                    let d1 = d0.add(batch_cap);
                    let d2 = d1.add(batch_cap);
                    let d3 = d2.add(batch_cap);

                    f128x2_storeu(d0, _mm256_permute2x128_si256::<0x20>(l0a, l1a));
                    f128x2_storeu(d0.add(2), _mm256_permute2x128_si256::<0x20>(l2a, l3a));
                    f128x2_storeu(d1, _mm256_permute2x128_si256::<0x31>(l0a, l1a));
                    f128x2_storeu(d1.add(2), _mm256_permute2x128_si256::<0x31>(l2a, l3a));
                    f128x2_storeu(d2, _mm256_permute2x128_si256::<0x20>(l0b, l1b));
                    f128x2_storeu(d2.add(2), _mm256_permute2x128_si256::<0x20>(l2b, l3b));
                    f128x2_storeu(d3, _mm256_permute2x128_si256::<0x31>(l0b, l1b));
                    f128x2_storeu(d3.add(2), _mm256_permute2x128_si256::<0x31>(l2b, l3b));
                    dr += 4;
                }
                while dr < nr {
                    let row_dst = dst_i.add(dr * batch_cap + lane_blk);
                    *row_dst = *p_q0.add(dr);
                    *row_dst.add(1) = *p_q1.add(dr);
                    *row_dst.add(2) = *p_q2.add(dr);
                    *row_dst.add(3) = *p_q3.add(dr);
                    dr += 1;
                }
                lane_blk += 4;
            }

            while lane_blk < live {
                let p_ql = q.add(lane_blk * d + q_pt_off);
                for dr in 0..nr {
                    *dst_i.add(dr * batch_cap + lane_blk) = *p_ql.add(dr);
                }
                lane_blk += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused lane-major transpose + replicate + 4-layer top NTT pass (AVX2)
// ---------------------------------------------------------------------------

/// L2-staged lane-major transpose + replicate + 4-layer top NTT pass over a
/// compact row tile `row_start..row_end` (sized so `16 * nr * num_ntts * 16 B`
/// fits in L2 cache, e.g. `nr = 16` -> ~244 KiB at 61 lanes):
///
/// 1. For each point `i in 0..16`, transpose `nr` consecutive rows of `q` into
///    Block 0 of `codeword` (`nr * num_ntts * 16 B <= 16 KiB` — L1D-resident!)
///    using 4×4 AVX2 in-register transposes so `q` is read in sequential bursts
///    with at most `live <= 64` active streams (fits L1 DTLB!).
/// 2. For each replica `b in 1..reps`, compute Block `b`'s fused-4 butterfly
///    reading Block 0 straight from L2 cache and writing Block `b` contiguously.
/// 3. Finish Block 0 in-place in L2 cache.
///
/// Marked `#[inline(never)]` for ThinLTO stack safety (~2 KiB local frame).
///
/// # Safety
/// - `q` points to at least `live * d` readable `F128` (`d == 16 * sixteenth`).
/// - `codeword` points to `twiddles.len() * d * num_ntts` writable `F128`.
/// - `live <= num_ntts`, `row_start <= row_end <= sixteenth`.
/// - Concurrent calls own disjoint `row_start..row_end` ranges.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_from_lane_major_tile(
    q: *const F128,
    codeword: *mut F128,
    d: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[[F128; 15]],
) {
    // SAFETY: caller guarantees target features, pointer bounds, and disjoint tiles.
    unsafe {
        debug_assert_eq!(d & 15, 0);
        let sixteenth = d >> 4;
        let block_elems = d * num_ntts;
        let row_stride = sixteenth * num_ntts;
        let nr = row_end - row_start;
        let nr4 = nr & !3;
        let live4 = live & !3;
        let dead = num_ntts - live;

        // Step 1: transpose `q` into Block 0 one point `i` at a time.
        // Each point's output is `nr * num_ntts * 16 B` (~15 KiB for nr=16, t=61),
        // staying L1D-hot while `q` is streamed in sequential `nr`-element bursts.
        for i in 0..16 {
            let dst_i = codeword.add((i * sixteenth + row_start) * num_ntts);
            let q_pt_off = i * sixteenth + row_start;

            let mut lane_blk = 0;
            while lane_blk < live4 {
                let p_q0 = q.add(lane_blk * d + q_pt_off);
                let p_q1 = p_q0.add(d);
                let p_q2 = p_q1.add(d);
                let p_q3 = p_q2.add(d);

                let mut dr = 0;
                while dr < nr4 {
                    let l0a = f128x2_loadu(p_q0.add(dr));
                    let l0b = f128x2_loadu(p_q0.add(dr + 2));
                    let l1a = f128x2_loadu(p_q1.add(dr));
                    let l1b = f128x2_loadu(p_q1.add(dr + 2));
                    let l2a = f128x2_loadu(p_q2.add(dr));
                    let l2b = f128x2_loadu(p_q2.add(dr + 2));
                    let l3a = f128x2_loadu(p_q3.add(dr));
                    let l3b = f128x2_loadu(p_q3.add(dr + 2));

                    let d0 = dst_i.add(dr * num_ntts + lane_blk);
                    let d1 = d0.add(num_ntts);
                    let d2 = d1.add(num_ntts);
                    let d3 = d2.add(num_ntts);

                    f128x2_storeu(d0, _mm256_permute2x128_si256::<0x20>(l0a, l1a));
                    f128x2_storeu(d0.add(2), _mm256_permute2x128_si256::<0x20>(l2a, l3a));
                    f128x2_storeu(d1, _mm256_permute2x128_si256::<0x31>(l0a, l1a));
                    f128x2_storeu(d1.add(2), _mm256_permute2x128_si256::<0x31>(l2a, l3a));
                    f128x2_storeu(d2, _mm256_permute2x128_si256::<0x20>(l0b, l1b));
                    f128x2_storeu(d2.add(2), _mm256_permute2x128_si256::<0x20>(l2b, l3b));
                    f128x2_storeu(d3, _mm256_permute2x128_si256::<0x31>(l0b, l1b));
                    f128x2_storeu(d3.add(2), _mm256_permute2x128_si256::<0x31>(l2b, l3b));
                    dr += 4;
                }
                while dr < nr {
                    let row_dst = dst_i.add(dr * num_ntts + lane_blk);
                    *row_dst = *p_q0.add(dr);
                    *row_dst.add(1) = *p_q1.add(dr);
                    *row_dst.add(2) = *p_q2.add(dr);
                    *row_dst.add(3) = *p_q3.add(dr);
                    dr += 1;
                }
                lane_blk += 4;
            }

            while lane_blk < live {
                let p_ql = q.add(lane_blk * d + q_pt_off);
                for dr in 0..nr {
                    *dst_i.add(dr * num_ntts + lane_blk) = *p_ql.add(dr);
                }
                lane_blk += 1;
            }

            if dead > 0 {
                for dr in 0..nr {
                    core::ptr::write_bytes(dst_i.add(dr * num_ntts + live), 0u8, dead);
                }
            }
        }

        // Step 2: compute replica blocks b = 1..reps reading Block 0 from L2 cache.
        for (b, tw) in twiddles.iter().enumerate().skip(1) {
            let dst_block = codeword.add(b * block_elems);
            if live > 0 {
                butterfly_fused_4layer_rows_io_impl::<false>(
                    codeword as *const F128,
                    dst_block,
                    sixteenth,
                    num_ntts,
                    live,
                    row_start,
                    row_end,
                    tw,
                );
            }
            if dead > 0 {
                for i in 0..16 {
                    let pt_base = dst_block.add(i * row_stride);
                    for r in row_start..row_end {
                        core::ptr::write_bytes(pt_base.add(r * num_ntts + live), 0u8, dead);
                    }
                }
            }
        }

        // Step 3: finish Block 0 in-place while still L2-hot.
        if live > 0 {
            butterfly_fused_4layer_rows_io_impl::<false>(
                codeword as *const F128,
                codeword,
                sixteenth,
                num_ntts,
                live,
                row_start,
                row_end,
                &twiddles[0],
            );
        }
    }
}
