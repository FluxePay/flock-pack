#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use core::arch::x86_64::{_mm256_setzero_si256, _mm256_xor_si256};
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
use crate::field::gf2_128::x86_64::{
    f128x2_broadcast, f128x2_loadu, f128x2_storeu, ghash_mul_small_x2, ghash_mul_x2,
};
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
        let twiddle_lanes = f128x2_broadcast(twiddle);
        let top_ptr = top.as_mut_ptr();
        let bot_ptr = bot.as_mut_ptr();
        let mut i = 0;
        if twiddle.hi == 0 {
            let lanes4 = top.len() & !3;
            while i < lanes4 {
                let top0 = f128x2_loadu(top_ptr.add(i));
                let bot0 = f128x2_loadu(bot_ptr.add(i));
                let top1 = f128x2_loadu(top_ptr.add(i + 2));
                let bot1 = f128x2_loadu(bot_ptr.add(i + 2));
                let new_top0 = _mm256_xor_si256(top0, ghash_mul_small_x2(bot0, twiddle_lanes));
                let new_top1 = _mm256_xor_si256(top1, ghash_mul_small_x2(bot1, twiddle_lanes));
                f128x2_storeu(top_ptr.add(i), new_top0);
                f128x2_storeu(bot_ptr.add(i), _mm256_xor_si256(bot0, new_top0));
                f128x2_storeu(top_ptr.add(i + 2), new_top1);
                f128x2_storeu(bot_ptr.add(i + 2), _mm256_xor_si256(bot1, new_top1));
                i += 4;
            }
            let lanes2 = top.len() & !1;
            while i < lanes2 {
                let top0 = f128x2_loadu(top_ptr.add(i));
                let bot0 = f128x2_loadu(bot_ptr.add(i));
                let new_top = _mm256_xor_si256(top0, ghash_mul_small_x2(bot0, twiddle_lanes));
                f128x2_storeu(top_ptr.add(i), new_top);
                f128x2_storeu(bot_ptr.add(i), _mm256_xor_si256(bot0, new_top));
                i += 2;
            }
        } else {
            let lanes4 = top.len() & !3;
            while i < lanes4 {
                let top0 = f128x2_loadu(top_ptr.add(i));
                let bot0 = f128x2_loadu(bot_ptr.add(i));
                let top1 = f128x2_loadu(top_ptr.add(i + 2));
                let bot1 = f128x2_loadu(bot_ptr.add(i + 2));
                let new_top0 = _mm256_xor_si256(top0, ghash_mul_x2(twiddle_lanes, bot0));
                let new_top1 = _mm256_xor_si256(top1, ghash_mul_x2(twiddle_lanes, bot1));
                f128x2_storeu(top_ptr.add(i), new_top0);
                f128x2_storeu(bot_ptr.add(i), _mm256_xor_si256(bot0, new_top0));
                f128x2_storeu(top_ptr.add(i + 2), new_top1);
                f128x2_storeu(bot_ptr.add(i + 2), _mm256_xor_si256(bot1, new_top1));
                i += 4;
            }
            let lanes2 = top.len() & !1;
            while i < lanes2 {
                let top0 = f128x2_loadu(top_ptr.add(i));
                let bot0 = f128x2_loadu(bot_ptr.add(i));
                let new_top = _mm256_xor_si256(top0, ghash_mul_x2(twiddle_lanes, bot0));
                f128x2_storeu(top_ptr.add(i), new_top);
                f128x2_storeu(bot_ptr.add(i), _mm256_xor_si256(bot0, new_top));
                i += 2;
            }
        }
        butterfly_row_pair_portable(&mut top[i..], &mut bot[i..], twiddle);
    }
}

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
        let outer = f128x2_broadcast(t_outer);
        let inner_a = f128x2_broadcast(t_inner_a);
        let inner_b = f128x2_broadcast(t_inner_b);
        let lanes = a.len() & !1;
        let mut i = 0;
        while i < lanes {
            let mut va = f128x2_loadu(a.as_ptr().add(i));
            let mut vb = f128x2_loadu(b.as_ptr().add(i));
            let mut vc = f128x2_loadu(c.as_ptr().add(i));
            let mut vd = f128x2_loadu(d.as_ptr().add(i));

            let new_a = _mm256_xor_si256(va, ghash_mul_x2(outer, vc));
            vc = _mm256_xor_si256(vc, new_a);
            va = new_a;
            let new_b = _mm256_xor_si256(vb, ghash_mul_x2(outer, vd));
            vd = _mm256_xor_si256(vd, new_b);
            vb = new_b;

            let new_a = _mm256_xor_si256(va, ghash_mul_x2(inner_a, vb));
            vb = _mm256_xor_si256(vb, new_a);
            va = new_a;
            let new_c = _mm256_xor_si256(vc, ghash_mul_x2(inner_b, vd));
            vd = _mm256_xor_si256(vd, new_c);
            vc = new_c;

            f128x2_storeu(a.as_mut_ptr().add(i), va);
            f128x2_storeu(b.as_mut_ptr().add(i), vb);
            f128x2_storeu(c.as_mut_ptr().add(i), vc);
            f128x2_storeu(d.as_mut_ptr().add(i), vd);
            i += 2;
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

/// 2-wide AVX2+VPCLMULQDQ fused three-layer (8-point) butterfly. Keeps all 8
/// state vectors in YMM registers (no spills on 16-YMM AVX2).
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_3layer(
    rows: [&mut [F128]; 8],
    t0: F128,
    t1: &[F128; 2],
    t2: &[F128; 4],
) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    debug_assert!(
        [&r1, &r2, &r3, &r4, &r5, &r6, &r7]
            .iter()
            .all(|r| r.len() == r0.len())
    );
    // SAFETY: caller guarantees avx2+vpclmulqdq and equal row lengths.
    unsafe {
        let len = r0.len();
        let lanes = len & !1;
        let vt0 = f128x2_broadcast(t0);
        let vt1 = [f128x2_broadcast(t1[0]), f128x2_broadcast(t1[1])];
        let vt2 = [
            f128x2_broadcast(t2[0]),
            f128x2_broadcast(t2[1]),
            f128x2_broadcast(t2[2]),
            f128x2_broadcast(t2[3]),
        ];
        let mut i = 0;
        while i < lanes {
            let mut v = [
                f128x2_loadu(r0.as_ptr().add(i)),
                f128x2_loadu(r1.as_ptr().add(i)),
                f128x2_loadu(r2.as_ptr().add(i)),
                f128x2_loadu(r3.as_ptr().add(i)),
                f128x2_loadu(r4.as_ptr().add(i)),
                f128x2_loadu(r5.as_ptr().add(i)),
                f128x2_loadu(r6.as_ptr().add(i)),
                f128x2_loadu(r7.as_ptr().add(i)),
            ];

            macro_rules! bf {
                ($u:expr, $w:expr, $tw:expr) => {{
                    let nu = _mm256_xor_si256(v[$u], ghash_mul_x2($tw, v[$w]));
                    v[$w] = _mm256_xor_si256(v[$w], nu);
                    v[$u] = nu;
                }};
            }

            if t0 == F128::ZERO {
                v[4] = _mm256_xor_si256(v[4], v[0]);
                v[5] = _mm256_xor_si256(v[5], v[1]);
                v[6] = _mm256_xor_si256(v[6], v[2]);
                v[7] = _mm256_xor_si256(v[7], v[3]);
            } else {
                bf!(0, 4, vt0);
                bf!(1, 5, vt0);
                bf!(2, 6, vt0);
                bf!(3, 7, vt0);
            }

            if t1[0] == F128::ZERO {
                v[2] = _mm256_xor_si256(v[2], v[0]);
                v[3] = _mm256_xor_si256(v[3], v[1]);
            } else {
                bf!(0, 2, vt1[0]);
                bf!(1, 3, vt1[0]);
            }
            bf!(4, 6, vt1[1]);
            bf!(5, 7, vt1[1]);

            if t2[0] == F128::ZERO {
                v[1] = _mm256_xor_si256(v[1], v[0]);
            } else {
                bf!(0, 1, vt2[0]);
            }
            bf!(2, 3, vt2[1]);
            bf!(4, 5, vt2[2]);
            bf!(6, 7, vt2[3]);

            f128x2_storeu(r0.as_mut_ptr().add(i), v[0]);
            f128x2_storeu(r1.as_mut_ptr().add(i), v[1]);
            f128x2_storeu(r2.as_mut_ptr().add(i), v[2]);
            f128x2_storeu(r3.as_mut_ptr().add(i), v[3]);
            f128x2_storeu(r4.as_mut_ptr().add(i), v[4]);
            f128x2_storeu(r5.as_mut_ptr().add(i), v[5]);
            f128x2_storeu(r6.as_mut_ptr().add(i), v[6]);
            f128x2_storeu(r7.as_mut_ptr().add(i), v[7]);
            i += 2;
        }
        if i < len {
            butterfly_fused_3layer_portable(
                [
                    &mut r0[i..],
                    &mut r1[i..],
                    &mut r2[i..],
                    &mut r3[i..],
                    &mut r4[i..],
                    &mut r5[i..],
                    &mut r6[i..],
                    &mut r7[i..],
                ],
                t0,
                t1,
                t2,
            );
        }
    }
}

/// # Safety
/// The caller guarantees target features, pointer validity, and disjoint rows.
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_row(
    ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    r: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: caller provides target features and pointer geometry.
    unsafe {
        let broadcast =
            |value: F128| _mm512_broadcast_i32x4(_mm_set_epi64x(value.hi as i64, value.lo as i64));
        let row = |i: usize| ptr.add((i * sixteenth + r) * num_ntts);
        let lanes = num_ntts & !3;
        let mut lane = 0;
        while lane < lanes {
            let mut values = [_mm512_setzero_si512(); 16];
            for (i, value) in values.iter_mut().enumerate() {
                *value = _mm512_loadu_si512(row(i).add(lane) as *const __m512i);
            }

            macro_rules! butterfly {
                ($u:expr, $v:expr, $twiddle:expr) => {{
                    let new_u = _mm512_xor_si512(values[$u], ghash_mul_x4($twiddle, values[$v]));
                    values[$v] = _mm512_xor_si512(values[$v], new_u);
                    values[$u] = new_u;
                }};
            }

            let outer = broadcast(twiddles[0]);
            for i in 0..8 {
                butterfly!(i, i + 8, outer);
            }
            for s in 0..2 {
                let twiddle = broadcast(twiddles[1 + s]);
                for i in 0..4 {
                    butterfly!(8 * s + i, 8 * s + i + 4, twiddle);
                }
            }
            for s in 0..4 {
                let twiddle = broadcast(twiddles[3 + s]);
                for i in 0..2 {
                    butterfly!(4 * s + i, 4 * s + i + 2, twiddle);
                }
            }
            for s in 0..8 {
                let twiddle = broadcast(twiddles[7 + s]);
                butterfly!(2 * s, 2 * s + 1, twiddle);
            }

            for (i, value) in values.iter().enumerate() {
                _mm512_storeu_si512(row(i).add(lane) as *mut __m512i, *value);
            }
            lane += 4;
        }

        while lane < num_ntts {
            let mut values = [F128::ZERO; 16];
            for (i, value) in values.iter_mut().enumerate() {
                *value = *row(i).add(lane);
            }
            butterfly_fused_4layer(&mut values, twiddles);
            for (i, value) in values.iter().enumerate() {
                *row(i).add(lane) = *value;
            }
            lane += 1;
        }
    }
}

/// 2-wide AVX2+VPCLMULQDQ fused four-layer (16-point) row butterfly.
///
/// # Safety
/// The caller guarantees target features, pointer validity, and disjoint rows.
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(super) unsafe fn butterfly_fused_4layer_row(
    ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    r: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: caller provides target features and pointer geometry.
    unsafe {
        let row = |i: usize| ptr.add((i * sixteenth + r) * num_ntts);
        let lanes = num_ntts & !1;
        let mut lane = 0;
        while lane < lanes {
            let mut values = [_mm256_setzero_si256(); 16];
            for (i, value) in values.iter_mut().enumerate() {
                *value = f128x2_loadu(row(i).add(lane));
            }

            macro_rules! butterfly {
                ($u:expr, $v:expr, $twiddle:expr) => {{
                    let new_u = _mm256_xor_si256(values[$u], ghash_mul_x2($twiddle, values[$v]));
                    values[$v] = _mm256_xor_si256(values[$v], new_u);
                    values[$u] = new_u;
                }};
            }

            let outer = f128x2_broadcast(twiddles[0]);
            for i in 0..8 {
                butterfly!(i, i + 8, outer);
            }
            for s in 0..2 {
                let twiddle = f128x2_broadcast(twiddles[1 + s]);
                for i in 0..4 {
                    butterfly!(8 * s + i, 8 * s + i + 4, twiddle);
                }
            }
            for s in 0..4 {
                let twiddle = f128x2_broadcast(twiddles[3 + s]);
                for i in 0..2 {
                    butterfly!(4 * s + i, 4 * s + i + 2, twiddle);
                }
            }
            for s in 0..8 {
                let twiddle = f128x2_broadcast(twiddles[7 + s]);
                butterfly!(2 * s, 2 * s + 1, twiddle);
            }

            for (i, value) in values.iter().enumerate() {
                f128x2_storeu(row(i).add(lane), *value);
            }
            lane += 2;
        }

        while lane < num_ntts {
            let mut values = [F128::ZERO; 16];
            for (i, value) in values.iter_mut().enumerate() {
                *value = *row(i).add(lane);
            }
            butterfly_fused_4layer(&mut values, twiddles);
            for (i, value) in values.iter().enumerate() {
                *row(i).add(lane) = *value;
            }
            lane += 1;
        }
    }
}
