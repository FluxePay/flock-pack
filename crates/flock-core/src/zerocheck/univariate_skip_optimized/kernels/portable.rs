#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )
    ))
))]
use crate::zerocheck::univariate_skip_optimized::F128;
use crate::{
    field::gf2_8::gf8_reduce,
    zerocheck::univariate_skip_optimized::{F8, InvNttTableByteSingleGf8, N_CHUNKS},
};
#[cfg(test)]
thread_local! {
    static TRANSPOSE_BIT_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SCALAR_INNER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scalar bit transpose for C.
///
/// Input bytes are indexed by `(x_small * 8 + b_chunk)` with bit `t`
/// selecting a lane. Output bytes are indexed by `(b_chunk * 8 + t)` with
/// bit `x_small` selecting the inner polynomial coefficient.
#[allow(dead_code)]
pub(in super::super) fn bit_transpose_64bytes_scalar(input: &[u8; 64], output: &mut [u8; 64]) {
    output.fill(0);
    for (byte_idx, &input_byte) in input.iter().enumerate() {
        let x_small = byte_idx / 8;
        let b_chunk = byte_idx % 8;
        for t in 0..8 {
            #[cfg(test)]
            TRANSPOSE_BIT_STEPS.with(|n| n.set(n.get() + 1));
            if (input_byte >> t) & 1 != 0 {
                output[b_chunk * 8 + t] |= 1u8 << x_small;
            }
        }
    }
}

/// Transpose eight byte columns with independent 8-by-8 word swaps.
#[inline]
#[allow(dead_code)]
pub(in super::super) fn bit_transpose_64bytes_word(input: &[u8; 64], output: &mut [u8; 64]) {
    for column in 0..8 {
        let word = u64::from_le_bytes(std::array::from_fn(|row| input[row * 8 + column]));
        output[column * 8..column * 8 + 8]
            .copy_from_slice(&crate::bits::transpose_8x8_bits(word).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dispatched_inner_matches_oracle_without_scalar_products() {
        use crate::ntt::AdditiveNttGf8;
        let table = InvNttTableByteSingleGf8::new(
            &AdditiveNttGf8::new(6, F8::ZERO),
            &AdditiveNttGf8::new(6, F8(64)),
        );
        let mut seed = 0xa513_bac7_11f9_e42du64;
        let mut calls = 0;
        #[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
        super::super::x86_64::SSE2_INNER_CALLS.with(|n| n.set(0));
        for pattern in 0..8 {
            let mut a = [0u8; 2048];
            let mut b = [0u8; 2048];
            for (x, y) in a.iter_mut().zip(&mut b) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *x = seed as u8;
                *y = match pattern {
                    0 => 0,
                    1 => 0xff,
                    2 => 0x80,
                    3 => 0xaa,
                    _ => (seed >> 24) as u8,
                };
            }
            for base in [0, 64, 1024] {
                for medium in [0, 5, 15] {
                    if base + medium * 64 + 64 > a.len() {
                        continue;
                    }
                    let mut ac = [F8::ZERO; 64];
                    let mut bc = [F8::ZERO; 64];
                    let mut expected = [0u8; 64];
                    shift_reduce_inner_ab_scalar(
                        &a,
                        &b,
                        &table,
                        base,
                        medium,
                        &mut expected,
                        &mut ac,
                        &mut bc,
                    );
                    SCALAR_INNER_CALLS.with(|n| n.set(0));
                    let mut actual = [0xa5u8; 64];
                    super::super::shift_reduce_inner_ab(
                        &a,
                        &b,
                        &table,
                        base,
                        medium,
                        &mut actual,
                        &mut ac,
                        &mut bc,
                    );
                    assert_eq!(
                        actual, expected,
                        "pattern={pattern} base={base} medium={medium}"
                    );
                    calls += SCALAR_INNER_CALLS.with(|n| n.get());
                }
            }
        }
        assert_eq!(calls, 0, "x86 production kernel must batch field products");
        #[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
        assert_eq!(
            super::super::x86_64::SSE2_INNER_CALLS.with(|n| n.get()),
            0,
            "AVX2 production must use full-width byte products"
        );
    }

    #[test]
    fn dispatched_transpose_matches_bits_without_per_bit_work() {
        let mut seed = 0x91e1_0da5_c79e_7b1du64;
        TRANSPOSE_BIT_STEPS.with(|n| n.set(0));
        for case in 0..768 {
            let mut input = [0u8; 64];
            if case < 512 {
                input[case / 8] = 1 << (case % 8);
            } else if case < 516 {
                input.fill([0, 0xff, 0xaa, 0x55][case - 512]);
            } else {
                for byte in &mut input {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *byte = seed as u8;
                }
            }
            let mut expected = [0u8; 64];
            for row in 0..8 {
                for column in 0..8 {
                    for bit in 0..8 {
                        expected[column * 8 + bit] |= ((input[row * 8 + column] >> bit) & 1) << row;
                    }
                }
            }
            let mut output = [0xa5u8; 64];
            crate::zerocheck::univariate_skip_optimized::bit_transpose_64bytes(&input, &mut output);
            assert_eq!(output, expected, "case {case}");
        }
        assert_eq!(
            TRANSPOSE_BIT_STEPS.with(|n| n.get()),
            0,
            "production transpose must use word operations"
        );
    }

    #[test]
    fn dispatched_accumulate_convert_matches_portable() {
        let mut seed = 0x55AA_1234_9876_FEDC_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let convert: Vec<F128> = (0..16 * 256).map(|_| F128::new(next(), next())).collect();
        for n_b_med in [0usize, 1, 2, 7, 15, 16] {
            let mut chunk_ab = [[0u8; 64]; 16];
            let mut chunk_c = [[0u8; 64]; 16];
            for m in 0..16 {
                for j in 0..64 {
                    chunk_ab[m][j] = next() as u8;
                    chunk_c[m][j] = next() as u8;
                }
            }
            for eq_lo in [
                F128::ZERO,
                F128::ONE,
                F128::new(u64::MAX, u64::MAX),
                F128::new(next(), next()),
            ] {
                let init_ab: [F128; 64] = std::array::from_fn(|_| F128::new(next(), next()));
                let init_c0: [F128; 64] = std::array::from_fn(|_| F128::new(next(), next()));
                let init_c1: [F128; 64] = std::array::from_fn(|_| F128::new(next(), next()));

                // 1. accumulate_convert
                let (mut ref_ab, mut ref_c) = (init_ab, init_c0);
                let (mut got_ab, mut got_c) = (init_ab, init_c0);
                accumulate_convert(
                    &chunk_ab,
                    &chunk_c,
                    n_b_med,
                    &convert,
                    eq_lo,
                    &mut ref_ab,
                    &mut ref_c,
                );
                super::super::accumulate_convert(
                    &chunk_ab,
                    &chunk_c,
                    n_b_med,
                    &convert,
                    eq_lo,
                    &mut got_ab,
                    &mut got_c,
                );
                assert_eq!(got_ab, ref_ab, "accumulate_convert ab n_b_med={n_b_med}");
                assert_eq!(got_c, ref_c, "accumulate_convert c n_b_med={n_b_med}");

                // 2. accumulate_convert_ab_only
                let mut ref_only = init_ab;
                let mut got_only = init_ab;
                accumulate_convert_ab_only(&chunk_ab, n_b_med, &convert, eq_lo, &mut ref_only);
                super::super::accumulate_convert_ab_only(
                    &chunk_ab,
                    n_b_med,
                    &convert,
                    eq_lo,
                    &mut got_only,
                );
                assert_eq!(got_only, ref_only, "ab_only n_b_med={n_b_med}");

                // 3. accumulate_convert_with_s_hat_v
                let (mut r_ab, mut r_c0, mut r_c1) = (init_ab, init_c0, init_c1);
                let (mut g_ab, mut g_c0, mut g_c1) = (init_ab, init_c0, init_c1);
                accumulate_convert_with_s_hat_v(
                    &chunk_ab,
                    &chunk_c,
                    n_b_med,
                    &convert,
                    eq_lo,
                    &mut r_ab,
                    &mut r_c0,
                    &mut r_c1,
                );
                super::super::accumulate_convert_with_s_hat_v(
                    &chunk_ab,
                    &chunk_c,
                    n_b_med,
                    &convert,
                    eq_lo,
                    &mut g_ab,
                    &mut g_c0,
                    &mut g_c1,
                );
                assert_eq!(g_ab, r_ab, "s_hat_v ab n_b_med={n_b_med}");
                assert_eq!(g_c0, r_c0, "s_hat_v c0 n_b_med={n_b_med}");
                assert_eq!(g_c1, r_c1, "s_hat_v c1 n_b_med={n_b_med}");
            }
        }
    }
}

/// Scalar shift-reduce kernel and oracle for the architecture backends.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn shift_reduce_inner_ab_scalar(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
    a_col: &mut [F8],
    b_col: &mut [F8],
) {
    #[cfg(test)]
    SCALAR_INNER_CALLS.with(|n| n.set(n.get() + 1));
    let mut acc = [0u16; 64];
    let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
    for k in 0..8 {
        let chunk_off = byte_base_b + k * N_CHUNKS;
        inv_table.apply(&a_packed[chunk_off..chunk_off + N_CHUNKS], a_col);
        inv_table.apply(&b_packed[chunk_off..chunk_off + N_CHUNKS], b_col);
        for lane in 0..64 {
            let y = (a_col[lane] * b_col[lane]).0 as u16;
            acc[lane] ^= y << k;
        }
    }
    for lane in 0..64 {
        out[lane] = gf8_reduce(acc[lane]);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )
    ))
))]
pub(super) fn accumulate_convert(
    chunk_ab_bytes: &[[u8; 64]; 16],
    chunk_c_bytes: &[[u8; 64]; 16],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; 64],
    partial_c: &mut [F128; 64],
) {
    for lane in 0..64 {
        let mut converted_ab = F128::ZERO;
        let mut converted_c = F128::ZERO;
        for b_med in 0..n_b_med {
            let table_base = b_med * 256;
            converted_ab += convert[table_base + chunk_ab_bytes[b_med][lane] as usize];
            converted_c += convert[table_base + chunk_c_bytes[b_med][lane] as usize];
        }
        partial_ab[lane] += converted_ab * eq_lo_val;
        partial_c[lane] += converted_c * eq_lo_val;
    }
}

#[allow(clippy::too_many_arguments)]
/// AB-only drain: used when the C banks come from the lincheck-stripe fold,
/// so the C transpose and gathers are skipped entirely.
#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )
    ))
))]
pub(super) fn accumulate_convert_ab_only(
    chunk_ab_bytes: &[[u8; 64]; 16],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; 64],
) {
    for lane in 0..64 {
        let mut converted_ab = F128::ZERO;
        for b_med in 0..n_b_med {
            converted_ab += convert[b_med * 256 + chunk_ab_bytes[b_med][lane] as usize];
        }
        partial_ab[lane] += converted_ab * eq_lo_val;
    }
}

#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            any(target_feature = "avx512f", target_feature = "avx2")
        )
    ))
))]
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
    for lane in 0..64 {
        let mut converted_ab = F128::ZERO;
        let mut converted_c_0 = F128::ZERO;
        let mut converted_c_1 = F128::ZERO;
        for b_med in 0..n_b_med {
            let table_base = b_med * 256;
            let c = chunk_c_bytes[b_med][lane] as usize;
            converted_ab += convert[table_base + chunk_ab_bytes[b_med][lane] as usize];
            converted_c_0 += convert[table_base + (c & 0x55)];
            converted_c_1 += convert[table_base + (c & 0xaa)];
        }
        partial_ab[lane] += converted_ab * eq_lo_val;
        partial_c_0[lane] += converted_c_0 * eq_lo_val;
        partial_c_1[lane] += converted_c_1 * eq_lo_val;
    }
}
