//! Compile-time-selected leaf kernels for the F128 additive NTT.
//!
//! Transform scheduling and cache-blocking policy stay in the parent module;
//! this module owns the architecture-specific operations on blocks of data.

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
use crate::ntt::additive_ntt_f128::kernels::aarch64::{butterfly_block, butterfly_block_pair};
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "vpclmulqdq",
    any(target_feature = "avx512f", target_feature = "avx2")
)))]
use crate::ntt::additive_ntt_f128::kernels::portable::{
    butterfly_fused_2layer as butterfly_fused_2layer_portable,
    butterfly_fused_4layer_rows as butterfly_fused_4layer_rows_portable,
    butterfly_row_pair as butterfly_row_pair_portable,
};
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
)))]
use crate::ntt::additive_ntt_f128::kernels::portable::butterfly_fused_3layer as butterfly_fused_3layer_portable;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use crate::ntt::additive_ntt_f128::kernels::x86_64::{
    butterfly_fused_3layer_rows_x86,
    butterfly_fused_4layer_from_lane_major_tile as butterfly_fused_4layer_from_lane_major_tile_x86_64,
    transpose_lane_major_pts_tile as transpose_lane_major_pts_tile_x86_64,
};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "vpclmulqdq",
    any(target_feature = "avx512f", target_feature = "avx2")
))]
use crate::ntt::additive_ntt_f128::kernels::x86_64::{
    butterfly_fused_2layer as butterfly_fused_2layer_x86_64,
    butterfly_fused_4layer_rows as butterfly_fused_4layer_rows_x86_64,
    butterfly_fused_4layer_rows_io as butterfly_fused_4layer_rows_io_x86_64,
    butterfly_row_pair as butterfly_row_pair_x86_64,
};
use crate::field::F128;
mod portable;

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod aarch64;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "vpclmulqdq",
    any(target_feature = "avx512f", target_feature = "avx2")
))]
mod x86_64;

#[inline]
pub(super) fn butterfly_row_pair(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    debug_assert_eq!(top.len(), bot.len());

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    ))]
    // SAFETY: the cfg gate guarantees the required target features.
    unsafe {
        butterfly_row_pair_x86_64(top, bot, twiddle);
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    )))]
    butterfly_row_pair_portable(top, bot, twiddle);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn butterfly_fused_2layer(
    a: &mut [F128],
    b: &mut [F128],
    c: &mut [F128],
    d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    debug_assert_eq!(a.len(), d.len());

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    ))]
    // SAFETY: the cfg gate guarantees the required target features.
    unsafe {
        butterfly_fused_2layer_x86_64(a, b, c, d, t_outer, t_inner_a, t_inner_b);
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    )))]
    butterfly_fused_2layer_portable(a, b, c, d, t_outer, t_inner_a, t_inner_b);
}

/// Process a range of fused-three-layer row groups `row_start..row_end` across
/// the first `live` interleaved lanes of a `num_ntts`-wide block.
///
/// # Safety
/// Caller guarantees valid pointer geometry (`8 * eighth * num_ntts` elements),
/// `live <= num_ntts`, `row_start <= row_end <= eighth`, and disjoint row ranges.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn butterfly_fused_3layer_rows_tile(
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
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ))]
    // SAFETY: cfg gate guarantees avx2+vpclmulqdq; caller owns pointer contract.
    unsafe {
        butterfly_fused_3layer_rows_x86(
            ptr, eighth, num_ntts, live, row_start, row_end, t0, t1, t2,
        );
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    {
        let stride = eighth * num_ntts;
        for r in row_start..row_end {
            let o = r * num_ntts;
            // SAFETY: 8 row slices at `o + k * stride` are disjoint since `live <= num_ntts <= stride`.
            unsafe {
                butterfly_fused_3layer_portable(
                    [
                        core::slice::from_raw_parts_mut(ptr.add(o), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + stride), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + 2 * stride), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + 3 * stride), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + 4 * stride), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + 5 * stride), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + 6 * stride), live),
                        core::slice::from_raw_parts_mut(ptr.add(o + 7 * stride), live),
                    ],
                    t0,
                    t1,
                    t2,
                );
            }
        }
    }
}

/// Process a range of fused-four-layer row groups `row_start..row_end` across
/// the first `live` interleaved lanes of a `num_ntts`-wide block.
///
/// # Safety
/// The caller must ensure the 16 row slices selected by every `r in
/// row_start..row_end` are valid (`live <= num_ntts`) and disjoint from any
/// row range being processed concurrently.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn butterfly_fused_4layer_rows(
    ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 15],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    ))]
    // SAFETY: target features are guaranteed by cfg; the caller owns the row
    // geometry and disjointness contract.
    unsafe {
        butterfly_fused_4layer_rows_x86_64(
            ptr, sixteenth, num_ntts, live, row_start, row_end, twiddles,
        );
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    )))]
    // SAFETY: forwarded caller contract.
    unsafe {
        butterfly_fused_4layer_rows_portable(
            ptr, sixteenth, num_ntts, live, row_start, row_end, twiddles,
        );
    }
}

/// Out-of-place (or in-place when `src_ptr == dst_ptr`) fused four-layer row-range butterfly.
///
/// # Safety
/// Same geometry contract as [`butterfly_fused_4layer_rows`].
#[allow(clippy::too_many_arguments)]
#[inline]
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
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    ))]
    // SAFETY: target features are guaranteed by cfg; caller owns geometry contract.
    unsafe {
        butterfly_fused_4layer_rows_io_x86_64(
            src_ptr, dst_ptr, sixteenth, num_ntts, live, row_start, row_end, twiddles,
        );
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    )))]
    // SAFETY: forwarded caller contract.
    unsafe {
        if !core::ptr::eq(src_ptr, dst_ptr as *const F128) {
            let row_stride = sixteenth * num_ntts;
            for i in 0..16 {
                let s = src_ptr.add(i * row_stride);
                let d = dst_ptr.add(i * row_stride);
                for r in row_start..row_end {
                    core::ptr::copy_nonoverlapping(s.add(r * num_ntts), d.add(r * num_ntts), live);
                }
            }
        }
        butterfly_fused_4layer_rows_portable(
            dst_ptr, sixteenth, num_ntts, live, row_start, row_end, twiddles,
        );
    }
}

/// Transpose `num_pts` points (spaced by `pt_stride`), `nr` consecutive rows
/// starting at `row_off`, across `live` lane-major lanes into interleaved `dst`.
///
/// # Safety
/// Caller guarantees `q` has `live * d` readable elements, `dst` has
/// `num_pts * nr * batch_cap` writable elements, `live <= batch_cap`, and
/// `(num_pts - 1) * pt_stride + row_off + nr <= d`.
#[allow(clippy::too_many_arguments)]
#[inline]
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
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ))]
    // SAFETY: cfg gate guarantees avx2; caller owns pointer contract.
    unsafe {
        transpose_lane_major_pts_tile_x86_64(
            q, dst, d, batch_cap, live, pt_stride, row_off, num_pts, nr,
        );
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    // SAFETY: caller owns pointer geometry.
    unsafe {
        for idx in 0..num_pts {
            let dst_i = dst.add(idx * nr * batch_cap);
            let q_pt_off = idx * pt_stride + row_off;
            for lane in 0..live {
                let p_ql = q.add(lane * d + q_pt_off);
                for dr in 0..nr {
                    *dst_i.add(dr * batch_cap + lane) = *p_ql.add(dr);
                }
            }
        }
    }
}

/// Process one fused-four-layer row group across every interleaved NTT lane.
///
/// # Safety
/// The caller must ensure the 16 row slices selected by `r` are valid and
/// disjoint from any row group being processed concurrently.
#[cfg(test)]
#[inline]
pub(super) unsafe fn butterfly_fused_4layer_row(
    ptr: *mut F128,
    sixteenth: usize,
    num_ntts: usize,
    r: usize,
    twiddles: &[F128; 15],
) {
    // SAFETY: forwarded caller contract.
    unsafe {
        butterfly_fused_4layer_rows(ptr, sixteenth, num_ntts, num_ntts, r, r + 1, twiddles);
    }
}

/// Fused lane-major transpose + replicate + 4-layer top NTT pass over a row
/// tile `row_start..row_end`. AVX2+VPCLMULQDQ entry.
///
/// # Safety
/// Forwarded to `x86_64::butterfly_fused_4layer_from_lane_major_tile`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[inline]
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
    // SAFETY: cfg gate guarantees avx2+vpclmulqdq; caller owns pointer contract.
    unsafe {
        butterfly_fused_4layer_from_lane_major_tile_x86_64(
            q, codeword, d, num_ntts, live, row_start, row_end, twiddles,
        );
    }
}

/// In-place radix-8 (fused-3-layer) rows of one block; `zero_root` selects
/// the block-0 XOR-only spine. NEON-only entry (the ranked top pass).
///
/// # Safety
/// Row geometry valid; concurrent calls own disjoint row ranges.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn butterfly_fused_3layer_rows(
    ptr: *mut F128,
    eighth: usize,
    num_ntts: usize,
    row_start: usize,
    row_end: usize,
    twiddles: &[F128; 7],
    zero_root: bool,
) {
    // SAFETY: cfg gate guarantees PMULL; caller contract forwarded.
    unsafe {
        aarch64::butterfly_fused_3layer_rows(
            ptr, eighth, num_ntts, row_start, row_end, twiddles, zero_root,
        )
    }
}

/// Rate-1/2 dual-destination from-source radix-8 row (see the aarch64
/// module comment: staged L1 tiles + non-temporal row bursts). NEON-only.
///
/// # Safety
/// Geometry valid for all three pointers; disjoint row groups; `num_ntts`
/// even and ≤ 64; `t_zero[0]==t_zero[1]==t_zero[3]==0`.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn butterfly_fused_3layer_dual_from_src_row(
    src: *const F128,
    dst0: *mut F128,
    dst1: *mut F128,
    eighth: usize,
    num_ntts: usize,
    r: usize,
    t_zero: &[F128; 7],
    t_gen: &[F128; 7],
) {
    // SAFETY: cfg gate guarantees PMULL; caller contract forwarded.
    unsafe {
        aarch64::butterfly_fused_3layer_dual_from_src_row(
            src, dst0, dst1, eighth, num_ntts, r, t_zero, t_gen,
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(super) unsafe fn butterfly_neon_block(chunk: &mut [F128], twiddle: F128, half: usize) {
    // SAFETY: the cfg gate guarantees PMULL through the aes feature.
    unsafe { butterfly_block(chunk, twiddle, half) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(super) unsafe fn butterfly_neon_block_pair(
    data: &mut [F128],
    base: usize,
    t_a: F128,
    t_b: F128,
) {
    // SAFETY: the cfg gate guarantees PMULL through the aes feature.
    unsafe { butterfly_block_pair(&mut data[base..base + 4], t_a, t_b) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(super) unsafe fn butterfly_neon_block_pair_chunk(chunk: &mut [F128], t_a: F128, t_b: F128) {
    // SAFETY: the cfg gate guarantees PMULL through the aes feature.
    unsafe { butterfly_block_pair(chunk, t_a, t_b) }
}
