#[cfg(all(test, target_arch = "aarch64"))]
pub(super) use portable::bit_transpose_64bytes_scalar;
#[cfg(all(
    test,
    any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "gfni")
    )
))]
pub(super) use portable::shift_reduce_inner_ab_scalar;

#[cfg(target_arch = "aarch64")]
use crate::zerocheck::univariate_skip_optimized::kernels::aarch64::{
    accumulate_convert as accumulate_convert_aarch64,
    accumulate_convert_with_s_hat_v as accumulate_convert_with_s_hat_v_aarch64,
    bit_transpose_64bytes_neon, shift_reduce_inner_ab_fused_neon,
};
#[cfg(not(any(
    target_arch = "aarch64",
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )
)))]
use crate::zerocheck::univariate_skip_optimized::kernels::portable::{
    accumulate_convert as accumulate_convert_portable,
    accumulate_convert_ab_only as accumulate_convert_ab_only_portable,
};
#[cfg(not(any(
    target_arch = "aarch64",
    all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        any(target_feature = "avx512f", target_feature = "avx2")
    )
)))]
use crate::zerocheck::univariate_skip_optimized::kernels::portable::accumulate_convert_with_s_hat_v as accumulate_convert_with_s_hat_v_portable;
#[cfg(not(any(
    target_arch = "aarch64",
    all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ),
    all(target_arch = "x86_64", target_feature = "avx2")
)))]
use crate::zerocheck::univariate_skip_optimized::kernels::portable::bit_transpose_64bytes_word;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use crate::zerocheck::univariate_skip_optimized::kernels::portable::shift_reduce_inner_ab_scalar;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::{
    accumulate_convert_ab_only_x86_avx2, accumulate_convert_with_s_hat_v_x86_avx2,
    accumulate_convert_x86_avx2,
};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::accumulate_convert_with_s_hat_v_x86_avx512;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::bit_transpose_64bytes_avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::bit_transpose_64bytes_avx512;
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "gfni"),
    target_feature = "avx2"
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::shift_reduce_inner_ab_x86_avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::shift_reduce_inner_ab_x86_avx512;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::shift_reduce_inner_ab_x86_sse;
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "gfni"),
    not(target_feature = "avx2")
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::shift_reduce_inner_ab_x86_sse2;
use crate::zerocheck::univariate_skip_optimized::{F8, F128, InvNttTableByteSingleGf8};
mod portable;

#[cfg(target_arch = "aarch64")]
pub(super) mod aarch64;

#[cfg(target_arch = "x86_64")]
pub(super) mod x86_64;

#[inline]
pub(super) fn bit_transpose_64bytes(input: &[u8; 64], output: &mut [u8; 64]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 statically guarantees NEON.
    unsafe {
        bit_transpose_64bytes_neon(input, output);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))]
    // SAFETY: all target features required by the kernel are enabled.
    unsafe {
        bit_transpose_64bytes_avx512(input, output);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))
    ))]
    // SAFETY: AVX2 is enabled at compile time.
    unsafe {
        bit_transpose_64bytes_avx2(input, output);
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    bit_transpose_64bytes_word(input, output);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn shift_reduce_inner_ab(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
    a_col: &mut [F8],
    b_col: &mut [F8],
) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = (a_col, b_col);
        shift_reduce_inner_ab_fused_neon(
            a_packed,
            b_packed,
            inv_table,
            chunk_byte_base,
            b_med,
            out,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    {
        let _ = (a_col, b_col);
        // SAFETY: all required target features are enabled at compile time.
        unsafe {
            shift_reduce_inner_ab_x86_avx512(
                a_packed,
                b_packed,
                inv_table,
                chunk_byte_base,
                b_med,
                out,
            );
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    // SAFETY: gfni is enabled at compile time; SSE2 is baseline on x86_64.
    unsafe {
        shift_reduce_inner_ab_x86_sse(
            a_packed,
            b_packed,
            inv_table,
            chunk_byte_base,
            b_med,
            out,
            a_col,
            b_col,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "gfni"),
        target_feature = "avx2"
    ))]
    // SAFETY: AVX2 is enabled at compile time.
    unsafe {
        shift_reduce_inner_ab_x86_avx2(
            a_packed,
            b_packed,
            inv_table,
            chunk_byte_base,
            b_med,
            out,
            a_col,
            b_col,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "gfni"),
        not(target_feature = "avx2")
    ))]
    // SAFETY: x86_64 guarantees SSE2.
    unsafe {
        shift_reduce_inner_ab_x86_sse2(
            a_packed,
            b_packed,
            inv_table,
            chunk_byte_base,
            b_med,
            out,
            a_col,
            b_col,
        );
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    shift_reduce_inner_ab_scalar(
        a_packed,
        b_packed,
        inv_table,
        chunk_byte_base,
        b_med,
        out,
        a_col,
        b_col,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn accumulate_convert(
    chunk_ab_bytes: &[[u8; 64]; 16],
    chunk_c_bytes: &[[u8; 64]; 16],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; 64],
    partial_c: &mut [F128; 64],
) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 statically guarantees NEON and the fixed arrays cover
    // all table-selected loads.
    unsafe {
        accumulate_convert_aarch64(
            chunk_ab_bytes,
            chunk_c_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
            partial_c,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ))]
    // SAFETY: avx2+vpclmulqdq enabled at compile time; fixed arrays cover all 2-lane loads/stores.
    unsafe {
        accumulate_convert_x86_avx2(
            chunk_ab_bytes,
            chunk_c_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
            partial_c,
        );
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )
    )))]
    accumulate_convert_portable(
        chunk_ab_bytes,
        chunk_c_bytes,
        n_b_med,
        convert,
        eq_lo_val,
        partial_ab,
        partial_c,
    );
}

/// AB-only drain (C banks come from the lincheck-stripe fold).
#[cfg_attr(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ),
    allow(dead_code)
)]
#[inline]
pub(super) fn accumulate_convert_ab_only(
    chunk_ab_bytes: &[[u8; 64]; 16],
    n_b_med: usize,
    convert: &[super::F128],
    eq_lo_val: super::F128,
    partial_ab: &mut [super::F128; 64],
) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 statically guarantees NEON and the fixed arrays cover
    // all table-selected loads.
    unsafe {
        aarch64::accumulate_convert_ab_only(
            chunk_ab_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ))]
    // SAFETY: avx2+vpclmulqdq enabled at compile time; fixed arrays cover all 2-lane loads/stores.
    unsafe {
        accumulate_convert_ab_only_x86_avx2(
            chunk_ab_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
        );
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )
    )))]
    accumulate_convert_ab_only_portable(chunk_ab_bytes, n_b_med, convert, eq_lo_val, partial_ab);
}

#[cfg_attr(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ),
    allow(dead_code)
)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn accumulate_convert_with_s_hat_v(
    chunk_ab_bytes: &[[u8; 64]; 16],
    chunk_c_bytes: &[[u8; 64]; 16],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; 64],
    partial_c_0: &mut [F128; 64],
    partial_c_1: &mut [F128; 64],
) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 statically guarantees NEON and the fixed arrays cover
    // all table-selected loads.
    unsafe {
        accumulate_convert_with_s_hat_v_aarch64(
            chunk_ab_bytes,
            chunk_c_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
            partial_c_0,
            partial_c_1,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: the cfg gate guarantees the SIMD features and the fixed arrays
    // cover every four-lane load/store.
    unsafe {
        accumulate_convert_with_s_hat_v_x86_avx512(
            chunk_ab_bytes,
            chunk_c_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
            partial_c_0,
            partial_c_1,
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ))]
    // SAFETY: the cfg gate guarantees avx2+vpclmulqdq and the fixed arrays
    // cover every two-lane load/store.
    unsafe {
        accumulate_convert_with_s_hat_v_x86_avx2(
            chunk_ab_bytes,
            chunk_c_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            partial_ab,
            partial_c_0,
            partial_c_1,
        );
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            any(target_feature = "avx512f", target_feature = "avx2")
        )
    )))]
    accumulate_convert_with_s_hat_v_portable(
        chunk_ab_bytes,
        chunk_c_bytes,
        n_b_med,
        convert,
        eq_lo_val,
        partial_ab,
        partial_c_0,
        partial_c_1,
    );
}
