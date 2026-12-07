// Every fn below is feature-gated, so the imports carry the union of their
// users' predicates — a featureless x86_64 build must stay warning-free.
#[cfg(target_feature = "gfni")]
use core::arch::x86_64::{
    __m128i, _mm_gf2p8mul_epi8, _mm_loadu_si128, _mm_set1_epi8, _mm_setzero_si128,
    _mm_storeu_si128, _mm_xor_si128,
};
#[cfg(any(
    all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ),
    all(
        target_feature = "gfni",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ),
    all(target_feature = "avx512f", target_feature = "vpclmulqdq")
))]
use core::arch::x86_64::{
    __m512i, _mm512_and_si512, _mm512_gf2p8mul_epi8, _mm512_loadu_si512, _mm512_permutexvar_epi8,
    _mm512_set1_epi8, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_slli_epi64,
    _mm512_srli_epi64, _mm512_storeu_si512, _mm512_xor_si512,
};

#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
use crate::field::gf2_128::x86_64::{f128x4_set, ghash_mul_x4};
#[cfg(all(
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
use crate::field::gf2_128::x86_64::{
    f128x2_broadcast, f128x2_loadu, f128x2_set, f128x2_storeu, ghash_mul_x2,
};
#[cfg(all(
    target_feature = "vpclmulqdq",
    any(target_feature = "avx512f", target_feature = "avx2")
))]
use crate::zerocheck::univariate_skip_optimized::{ELL, F128, N_MEDIUM};
use crate::zerocheck::univariate_skip_optimized::{F8, InvNttTableByteSingleGf8, N_CHUNKS};

#[cfg(all(test, not(target_feature = "gfni")))]
thread_local! {
    pub(super) static SSE2_INNER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(not(target_feature = "gfni"))]
use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_and_si128, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_set1_epi8,
    _mm_setzero_si128, _mm_srli_epi16, _mm_storeu_si128, _mm_sub_epi8, _mm_xor_si128,
};

#[cfg(not(target_feature = "gfni"))]
#[inline]
unsafe fn xtime_sse2(a: __m128i) -> __m128i {
    unsafe {
        let high = _mm_cmpgt_epi8(_mm_setzero_si128(), a);
        _mm_xor_si128(_mm_add_epi8(a, a), _mm_and_si128(high, _mm_set1_epi8(0x1b)))
    }
}

#[cfg(not(target_feature = "gfni"))]
#[inline]
unsafe fn mul_gf8_sse2(mut a: __m128i, mut b: __m128i) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        let one = _mm_set1_epi8(1);
        let low_seven = _mm_set1_epi8(0x7f);
        let mut product = zero;
        for _ in 0..8 {
            let select = _mm_sub_epi8(zero, _mm_and_si128(b, one));
            product = _mm_xor_si128(product, _mm_and_si128(a, select));
            a = xtime_sse2(a);
            b = _mm_and_si128(_mm_srli_epi16::<1>(b), low_seven);
        }
        product
    }
}

/// Sixteen parallel byte-field products, accumulated by Horner evaluation at x.
#[cfg(not(target_feature = "gfni"))]
#[inline]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn shift_reduce_inner_ab_x86_sse2(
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
    SSE2_INNER_CALLS.with(|n| n.set(n.get() + 1));
    assert_eq!(a_col.len(), 64);
    assert_eq!(b_col.len(), 64);
    let base = chunk_byte_base + b_med * N_CHUNKS * 8;
    // SAFETY: SSE2 is enabled; the checked columns and fixed output contain
    // all four 16-byte loads/stores. Packed input accesses use checked slices.
    unsafe {
        let mut acc = [_mm_setzero_si128(); 4];
        for k in (0..8).rev() {
            let offset = base + k * N_CHUNKS;
            inv_table.apply(&a_packed[offset..offset + N_CHUNKS], a_col);
            inv_table.apply(&b_packed[offset..offset + N_CHUNKS], b_col);
            for (chunk, acc) in acc.iter_mut().enumerate() {
                let a = _mm_loadu_si128(a_col.as_ptr().add(chunk * 16).cast());
                let b = _mm_loadu_si128(b_col.as_ptr().add(chunk * 16).cast());
                *acc = _mm_xor_si128(xtime_sse2(*acc), mul_gf8_sse2(a, b));
            }
        }
        for (chunk, acc) in acc.into_iter().enumerate() {
            _mm_storeu_si128(out.as_mut_ptr().add(chunk * 16).cast(), acc);
        }
    }
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
use core::arch::x86_64::{
    __m256i, _mm256_add_epi8, _mm256_adds_epi8, _mm256_and_si256, _mm256_cmpgt_epi8,
    _mm256_loadu_si256, _mm256_set1_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi8, _mm256_xor_si256,
};

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[inline]
unsafe fn xtime_avx2(a: __m256i) -> __m256i {
    unsafe {
        let high = _mm256_cmpgt_epi8(_mm256_setzero_si256(), a);
        _mm256_xor_si256(
            _mm256_add_epi8(a, a),
            _mm256_and_si256(high, _mm256_set1_epi8(0x1b)),
        )
    }
}

/// Tower-field `GF(2^8) ≅ GF((2^4)^2)` `vpshufb` lookup tables for AES-basis
/// `GF(2^8)` (`x^8 + x^4 + x^3 + x + 1`). Subfield `GF(2^4) = F_2[t]/(t^4+t+1)`
/// embedded via `w = 0x5c`, quadratic extension `Y^2 + Y + ν = 0` with `ν = 8`,
/// `Y = 0xa2`. Every 16-byte table is duplicated across both 128-bit lanes.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
struct Gf8TowerTablesAvx2 {
    fwd_lo: __m256i,
    fwd_hi: __m256i,
    inv_lo: __m256i,
    inv_hi: __m256i,
    log: __m256i,
    exp: __m256i,
    exp_nu: __m256i,
    mask_0f: __m256i,
    c14: __m256i,
    c15: __m256i,
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
impl Gf8TowerTablesAvx2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load() -> Self {
        #[rustfmt::skip]
        const FWD_LO: [u8; 32] = [
            0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67, 0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b,
            0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67, 0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b,
        ];
        #[rustfmt::skip]
        const FWD_HI: [u8; 32] = [
            0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd, 0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38,
            0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd, 0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38,
        ];
        #[rustfmt::skip]
        const INV_LO: [u8; 32] = [
            0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd, 0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1, 0xec, 0xed,
            0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd, 0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1, 0xec, 0xed,
        ];
        #[rustfmt::skip]
        const INV_HI: [u8; 32] = [
            0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18, 0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1, 0x61, 0xc3,
            0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18, 0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1, 0x61, 0xc3,
        ];
        #[rustfmt::skip]
        const LOG: [u8; 32] = [
            0x80, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a, 0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c,
            0x80, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a, 0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c,
        ];
        #[rustfmt::skip]
        const EXP: [u8; 32] = [
            0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00,
            0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00,
        ];
        #[rustfmt::skip]
        const EXP_NU: [u8; 32] = [
            0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x01, 0x02, 0x04, 0x00,
            0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x01, 0x02, 0x04, 0x00,
        ];
        // SAFETY: constant 32-byte arrays; AVX2 enabled by target_feature.
        unsafe {
            Self {
                fwd_lo: _mm256_loadu_si256(FWD_LO.as_ptr().cast()),
                fwd_hi: _mm256_loadu_si256(FWD_HI.as_ptr().cast()),
                inv_lo: _mm256_loadu_si256(INV_LO.as_ptr().cast()),
                inv_hi: _mm256_loadu_si256(INV_HI.as_ptr().cast()),
                log: _mm256_loadu_si256(LOG.as_ptr().cast()),
                exp: _mm256_loadu_si256(EXP.as_ptr().cast()),
                exp_nu: _mm256_loadu_si256(EXP_NU.as_ptr().cast()),
                mask_0f: _mm256_set1_epi8(0x0f),
                c14: _mm256_set1_epi8(14),
                c15: _mm256_set1_epi8(15),
            }
        }
    }

    /// 32-wide parallel `GF(2^8)` multiplication via `GF((2^4)^2)` tower field
    /// and `vpshufb` discrete log/exp tables in `GF(2^4)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, a: __m256i, b: __m256i) -> __m256i {
        // Forward isomorphism: AES basis -> packed tower (hi << 4 | lo).
        let a_lo_n = _mm256_and_si256(a, self.mask_0f);
        let a_hi_n = _mm256_and_si256(_mm256_srli_epi16::<4>(a), self.mask_0f);
        let at = _mm256_xor_si256(
            _mm256_shuffle_epi8(self.fwd_lo, a_lo_n),
            _mm256_shuffle_epi8(self.fwd_hi, a_hi_n),
        );

        let b_lo_n = _mm256_and_si256(b, self.mask_0f);
        let b_hi_n = _mm256_and_si256(_mm256_srli_epi16::<4>(b), self.mask_0f);
        let bt = _mm256_xor_si256(
            _mm256_shuffle_epi8(self.fwd_lo, b_lo_n),
            _mm256_shuffle_epi8(self.fwd_hi, b_hi_n),
        );

        let a0 = _mm256_and_si256(at, self.mask_0f);
        let a1 = _mm256_and_si256(_mm256_srli_epi16::<4>(at), self.mask_0f);
        let am = _mm256_xor_si256(a0, a1);

        let b0 = _mm256_and_si256(bt, self.mask_0f);
        let b1 = _mm256_and_si256(_mm256_srli_epi16::<4>(bt), self.mask_0f);
        let bm = _mm256_xor_si256(b0, b1);

        // GF(2^4) logs: 0 -> -128 (0x80), nonzero -> 0..=14.
        let la0 = _mm256_shuffle_epi8(self.log, a0);
        let la1 = _mm256_shuffle_epi8(self.log, a1);
        let lam = _mm256_shuffle_epi8(self.log, am);
        let lb0 = _mm256_shuffle_epi8(self.log, b0);
        let lb1 = _mm256_shuffle_epi8(self.log, b1);
        let lbm = _mm256_shuffle_epi8(self.log, bm);

        // Signed saturating add keeps any zero-operand sum negative (bit 7 = 1),
        // which `vpshufb` maps to 0; nonzero sums in 15..=28 wrap mod 15.
        let reduce_mod15 = |s: __m256i| {
            let wrap = _mm256_cmpgt_epi8(s, self.c14);
            _mm256_sub_epi8(s, _mm256_and_si256(wrap, self.c15))
        };

        let p0 = _mm256_shuffle_epi8(self.exp, reduce_mod15(_mm256_adds_epi8(la0, lb0)));
        let p1_nu = _mm256_shuffle_epi8(self.exp_nu, reduce_mod15(_mm256_adds_epi8(la1, lb1)));
        let pm = _mm256_shuffle_epi8(self.exp, reduce_mod15(_mm256_adds_epi8(lam, lbm)));

        let r0 = _mm256_xor_si256(p0, p1_nu);
        let r1 = _mm256_xor_si256(pm, p0);

        // Inverse isomorphism directly from separate nibbles (r0, r1).
        _mm256_xor_si256(
            _mm256_shuffle_epi8(self.inv_lo, r0),
            _mm256_shuffle_epi8(self.inv_hi, r1),
        )
    }
}

#[cfg(all(test, target_feature = "avx2", not(target_feature = "gfni")))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mul_gf8_avx2(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: AVX2 enabled by target_feature.
    unsafe { Gf8TowerTablesAvx2::load().mul(a, b) }
}

/// Thirty-two parallel byte-field products, accumulated by Horner evaluation at x.
/// Uses register-resident AVX2 inverse-NTT apply and `vpshufb` tower-field GF(2^8)
/// multiplication.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn shift_reduce_inner_ab_x86_avx2(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
    a_col: &mut [F8],
    b_col: &mut [F8],
) {
    let _ = (a_col, b_col);
    let base = chunk_byte_base + b_med * N_CHUNKS * 8;
    let end = base + 8 * N_CHUNKS;
    assert!(end <= a_packed.len() && end <= b_packed.len());
    // SAFETY: AVX2 is enabled; bounds for all 8 k-rows are checked above, and
    // `out` covers two 32-byte stores.
    unsafe {
        let tables = Gf8TowerTablesAvx2::load();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for k in (0..8).rev() {
            let offset = base + k * N_CHUNKS;
            let (a0, a1) = inv_table.apply_x86_avx2_register_unchecked(a_packed.as_ptr().add(offset));
            let (b0, b1) = inv_table.apply_x86_avx2_register_unchecked(b_packed.as_ptr().add(offset));
            acc0 = _mm256_xor_si256(xtime_avx2(acc0), tables.mul(a0, b0));
            acc1 = _mm256_xor_si256(xtime_avx2(acc1), tables.mul(a1, b1));
        }
        _mm256_storeu_si256(out.as_mut_ptr().cast(), acc0);
        _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), acc1);
    }
}

#[cfg(all(test, not(target_feature = "gfni")))]
mod sse2_tests {
    use super::*;

    #[cfg(target_feature = "avx2")]
    #[test]
    fn every_avx2_byte_product_matches_scalar_field() {
        for a in 0..=255u8 {
            for base in (0..256).step_by(32) {
                let left = [a; 32];
                let right: [u8; 32] = std::array::from_fn(|i| (base + i) as u8);
                let mut product = [0xa5u8; 32];
                let mut doubled = [0xa5u8; 32];
                // SAFETY: AVX2 is enabled; each buffer has 32 bytes.
                unsafe {
                    let x = _mm256_loadu_si256(left.as_ptr().cast());
                    let y = _mm256_loadu_si256(right.as_ptr().cast());
                    _mm256_storeu_si256(product.as_mut_ptr().cast(), mul_gf8_avx2(x, y));
                    _mm256_storeu_si256(doubled.as_mut_ptr().cast(), xtime_avx2(y));
                }
                for i in 0..32 {
                    assert_eq!(product[i], (F8(a) * F8(right[i])).0);
                    assert_eq!(doubled[i], (F8(2) * F8(right[i])).0);
                }
            }
        }
    }

    #[test]
    fn every_byte_product_matches_scalar_field() {
        for a in 0..=255u8 {
            for base in (0..256).step_by(16) {
                let left = [a; 16];
                let right: [u8; 16] = std::array::from_fn(|i| (base + i) as u8);
                let mut product = [0xa5u8; 16];
                let mut doubled = [0xa5u8; 16];
                // SAFETY: x86_64 guarantees SSE2; each buffer has 16 bytes.
                unsafe {
                    let x = _mm_loadu_si128(left.as_ptr().cast());
                    let y = _mm_loadu_si128(right.as_ptr().cast());
                    _mm_storeu_si128(product.as_mut_ptr().cast(), mul_gf8_sse2(x, y));
                    _mm_storeu_si128(doubled.as_mut_ptr().cast(), xtime_sse2(y));
                }
                for i in 0..16 {
                    assert_eq!(product[i], (F8(a) * F8(right[i])).0);
                    assert_eq!(doubled[i], (F8(2) * F8(right[i])).0);
                }
            }
        }
    }
}

/// AVX2 64-byte bit-transpose: in-register 8×8 byte transpose across two
/// `__m256i` vectors followed by three parallel 64-bit delta-swap rounds
/// (distances 7, 14, 28).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))
))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bit_transpose_64bytes_avx2(input: &[u8; 64], output: &mut [u8; 64]) {
    use core::arch::x86_64::{
        __m128i, _mm_storeu_si128, _mm256_and_si256, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu2_m128i, _mm256_permute2x128_si256,
        _mm256_set1_epi64x, _mm256_slli_epi64, _mm256_srli_epi64, _mm256_unpackhi_epi8,
        _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi8,
        _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm256_xor_si256,
    };
    // SAFETY: AVX2 is enabled; input/output are 64-byte arrays covering four 16-byte chunks.
    unsafe {
        let inp = input.as_ptr();
        // Load [r0, r1 | r4, r5] and [r2, r3 | r6, r7] directly, avoiding initial cross-lane permutes.
        let a = _mm256_loadu2_m128i(inp.add(32) as *const __m128i, inp as *const __m128i);
        let b = _mm256_loadu2_m128i(inp.add(48) as *const __m128i, inp.add(16) as *const __m128i);

        // Stage 1: 8×8 byte transpose into eight 64-bit column lanes across (y0, y1).
        let p0 = _mm256_unpacklo_epi64(a, b); // [r0, r2 | r4, r6]
        let p1 = _mm256_unpackhi_epi64(a, b); // [r1, r3 | r5, r7]
        let q0 = _mm256_unpacklo_epi8(p0, p1);
        let q1 = _mm256_unpackhi_epi8(p0, p1);
        let w0 = _mm256_unpacklo_epi16(q0, q1); // cols 0..3: [r0..3 | r4..7]
        let w1 = _mm256_unpackhi_epi16(q0, q1); // cols 4..7: [r0..3 | r4..7]
        let c_lo = _mm256_permute2x128_si256::<0x20>(w0, w1); // [c0..3(r0..3) | c4..7(r0..3)]
        let c_hi = _mm256_permute2x128_si256::<0x31>(w0, w1); // [c0..3(r4..7) | c4..7(r4..7)]
        let mut y0 = _mm256_unpacklo_epi32(c_lo, c_hi); // [col0, col1 | col4, col5]
        let mut y1 = _mm256_unpackhi_epi32(c_lo, c_hi); // [col2, col3 | col6, col7]

        // Stage 2: 8×8 bit transpose inside every 64-bit lane.
        let mask1 = _mm256_set1_epi64x(0x00AA_00AA_00AA_00AAu64 as i64);
        let mask2 = _mm256_set1_epi64x(0x0000_CCCC_0000_CCCCu64 as i64);
        let mask3 = _mm256_set1_epi64x(0x0000_0000_F0F0_F0F0u64 as i64);

        let t0 = _mm256_and_si256(_mm256_xor_si256(y0, _mm256_srli_epi64::<7>(y0)), mask1);
        y0 = _mm256_xor_si256(y0, _mm256_xor_si256(t0, _mm256_slli_epi64::<7>(t0)));
        let t1 = _mm256_and_si256(_mm256_xor_si256(y1, _mm256_srli_epi64::<7>(y1)), mask1);
        y1 = _mm256_xor_si256(y1, _mm256_xor_si256(t1, _mm256_slli_epi64::<7>(t1)));

        let t0 = _mm256_and_si256(_mm256_xor_si256(y0, _mm256_srli_epi64::<14>(y0)), mask2);
        y0 = _mm256_xor_si256(y0, _mm256_xor_si256(t0, _mm256_slli_epi64::<14>(t0)));
        let t1 = _mm256_and_si256(_mm256_xor_si256(y1, _mm256_srli_epi64::<14>(y1)), mask2);
        y1 = _mm256_xor_si256(y1, _mm256_xor_si256(t1, _mm256_slli_epi64::<14>(t1)));

        let t0 = _mm256_and_si256(_mm256_xor_si256(y0, _mm256_srli_epi64::<28>(y0)), mask3);
        y0 = _mm256_xor_si256(y0, _mm256_xor_si256(t0, _mm256_slli_epi64::<28>(t0)));
        let t1 = _mm256_and_si256(_mm256_xor_si256(y1, _mm256_srli_epi64::<28>(y1)), mask3);
        y1 = _mm256_xor_si256(y1, _mm256_xor_si256(t1, _mm256_slli_epi64::<28>(t1)));

        // Store the four 128-bit lane pairs directly in column order.
        let out = output.as_mut_ptr();
        _mm_storeu_si128(out as *mut __m128i, _mm256_castsi256_si128(y0));
        _mm_storeu_si128(out.add(16) as *mut __m128i, _mm256_castsi256_si128(y1));
        _mm_storeu_si128(out.add(32) as *mut __m128i, _mm256_extracti128_si256::<1>(y0));
        _mm_storeu_si128(out.add(48) as *mut __m128i, _mm256_extracti128_si256::<1>(y1));
    }
}

/// AVX-512 (VBMI) 64-byte bit-transpose — direct port of the NEON two-stage
/// algorithm. `_mm512_permutexvar_epi8` does the byte-gather (NEON `vqtbl4q`)
/// in one instruction; the three masked bit-swap rounds (distances 7/14/28)
/// are identical to the NEON version, applied to all eight 64-bit lanes at once.
///
/// Replaces `bit_transpose_64bytes_scalar` (512 branchy bit ops/call) — which
/// profiling showed was ~85% of round1's time on x86.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
#[target_feature(enable = "avx512vbmi,avx512bw,avx512f")]
pub(crate) unsafe fn bit_transpose_64bytes_avx512(input: &[u8; 64], output: &mut [u8; 64]) {
    // Gather index = NEON IDX0 ++ IDX1 ++ IDX2 ++ IDX3 (the 8×8 byte transpose).
    #[rustfmt::skip]
    const IDX: [i8; 64] = [
        0, 8, 16, 24, 32, 40, 48, 56,  1, 9, 17, 25, 33, 41, 49, 57,
        2, 10, 18, 26, 34, 42, 50, 58,  3, 11, 19, 27, 35, 43, 51, 59,
        4, 12, 20, 28, 36, 44, 52, 60,  5, 13, 21, 29, 37, 45, 53, 61,
        6, 14, 22, 30, 38, 46, 54, 62,  7, 15, 23, 31, 39, 47, 55, 63,
    ];
    unsafe {
        let inp = _mm512_loadu_si512(input.as_ptr() as *const __m512i);
        let idx = _mm512_loadu_si512(IDX.as_ptr() as *const __m512i);
        let mut y = _mm512_permutexvar_epi8(idx, inp); // y[i] = input[IDX[i]]

        let mask1 = _mm512_set1_epi64(0x00AA00AA00AA00AAu64 as i64);
        let mask2 = _mm512_set1_epi64(0x0000CCCC0000CCCCu64 as i64);
        let mask3 = _mm512_set1_epi64(0x00000000F0F0F0F0u64 as i64);

        let t = _mm512_and_si512(_mm512_xor_si512(y, _mm512_srli_epi64::<7>(y)), mask1);
        y = _mm512_xor_si512(y, _mm512_xor_si512(t, _mm512_slli_epi64::<7>(t)));
        let t = _mm512_and_si512(_mm512_xor_si512(y, _mm512_srli_epi64::<14>(y)), mask2);
        y = _mm512_xor_si512(y, _mm512_xor_si512(t, _mm512_slli_epi64::<14>(t)));
        let t = _mm512_and_si512(_mm512_xor_si512(y, _mm512_srli_epi64::<28>(y)), mask3);
        y = _mm512_xor_si512(y, _mm512_xor_si512(t, _mm512_slli_epi64::<28>(t)));

        _mm512_storeu_si512(output.as_mut_ptr() as *mut __m512i, y);
    }
}

/// SSE/GFNI x86 kernel. The inverse-NTT apply uses its best available x86 path,
/// writes two 64-byte columns, and this kernel multiplies them four XMM chunks
/// at a time. Kept as the fallback for GFNI CPUs without AVX-512.
#[inline]
#[allow(dead_code)] // unused in native AVX-512 builds; exercised by its oracle test
#[cfg(all(target_arch = "x86_64", target_feature = "gfni"))]
#[target_feature(enable = "gfni,sse2")]
pub(crate) unsafe fn shift_reduce_inner_ab_x86_sse(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
    a_col: &mut [F8],
    b_col: &mut [F8],
) {
    let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;

    // SAFETY: function carries gfni+sse2; raw loads/stores stay within the
    // validated `a_col`/`b_col` (len ELL) and `out` ([u8; 64]) buffers.
    unsafe {
        // 4 byte-accumulators × 16 lanes = ELL = 64 lanes, reduced F_8 values.
        let mut acc = [_mm_setzero_si128(); 4];
        for k in 0..8usize {
            let chunk_off = byte_base_b + k * N_CHUNKS;
            inv_table.apply(&a_packed[chunk_off..chunk_off + N_CHUNKS], a_col);
            inv_table.apply(&b_packed[chunk_off..chunk_off + N_CHUNKS], b_col);
            let a_ptr = a_col.as_ptr() as *const u8;
            let b_ptr = b_col.as_ptr() as *const u8;
            let xk = _mm_set1_epi8((1u8 << k) as i8); // x^k as an F_8 byte; k=0 ⇒ 1
            for c in 0..4usize {
                let av = _mm_loadu_si128(a_ptr.add(c * 16) as *const __m128i);
                let bv = _mm_loadu_si128(b_ptr.add(c * 16) as *const __m128i);
                // y = (a·b) · x^k in F_8. For k=0, xk=1 ⇒ second mul is identity.
                let y = _mm_gf2p8mul_epi8(_mm_gf2p8mul_epi8(av, bv), xk);
                acc[c] = _mm_xor_si128(acc[c], y);
            }
        }
        let out_ptr = out.as_mut_ptr();
        for c in 0..4usize {
            _mm_storeu_si128(out_ptr.add(c * 16) as *mut __m128i, acc[c]);
        }
    }
}

/// Fused AVX-512/GFNI x86 kernel. Each inverse-NTT apply returns all 64 F_8
/// evaluations in one ZMM register; the product and x^k scaling stay 64-wide
/// and register-resident through the final XOR accumulation.
#[inline]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
#[target_feature(enable = "gfni,avx512f,avx512bw")]
pub(crate) unsafe fn shift_reduce_inner_ab_x86_avx512(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
) {
    let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;

    // SAFETY: the caller's packed-input bounds guarantee 8 readable bytes at
    // every K-row offset. The table has the protocol-fixed ell=64/chunks=8
    // shape, and `out` is exactly one writable ZMM register.
    unsafe {
        let mut acc = _mm512_setzero_si512();
        for k in 0..8usize {
            let off = byte_base_b + k * N_CHUNKS;
            let av = inv_table.apply_x86_avx512_register_unchecked(a_packed.as_ptr().add(off));
            let bv = inv_table.apply_x86_avx512_register_unchecked(b_packed.as_ptr().add(off));
            let product = _mm512_gf2p8mul_epi8(av, bv);
            // x^0 is the multiplicative identity, so avoid one GFNI operation
            // for the first row.
            let scaled = if k == 0 {
                product
            } else {
                _mm512_gf2p8mul_epi8(product, _mm512_set1_epi8((1u8 << k) as i8))
            };
            acc = _mm512_xor_si512(acc, scaled);
        }
        _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, acc);
    }
}
/// x86 AVX-512 convert-table fold for the two-bank C path. Table lookups stay
/// scalar because their byte-selected addresses are irregular, while four
/// lanes of each resulting F128 accumulator are multiplied by `eq_lo_val` in
/// one VPCLMULQDQ batch before being XORed into the worker partials.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[target_feature(enable = "avx512f,vpclmulqdq")]
pub(crate) unsafe fn accumulate_convert_with_s_hat_v_x86_avx512(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    chunk_c_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; ELL],
    partial_c_0: &mut [F128; ELL],
    partial_c_1: &mut [F128; ELL],
) {
    debug_assert!(n_b_med <= 1 << N_MEDIUM);
    debug_assert_eq!(ELL % 4, 0);

    // SAFETY: the fixed-size input/partial arrays contain every four-lane load
    // and store below. Convert indices are `b_med * 256 + u8`, bounded by the
    // 16*256-entry table. The cfg gate supplies both required target features.
    unsafe {
        let eq = f128x4_set(eq_lo_val, eq_lo_val, eq_lo_val, eq_lo_val);
        for lane in (0..ELL).step_by(4) {
            let mut cf_ab = [F128::ZERO; 4];
            let mut cf_c_0 = [F128::ZERO; 4];
            let mut cf_c_1 = [F128::ZERO; 4];
            for b_med in 0..n_b_med {
                let table_base = b_med * 256;
                for j in 0..4 {
                    let v_ab = chunk_ab_bytes[b_med][lane + j] as usize;
                    let v_c = chunk_c_bytes[b_med][lane + j] as usize;
                    cf_ab[j] += convert[table_base + v_ab];
                    cf_c_0[j] += convert[table_base + (v_c & 0x55)];
                    cf_c_1[j] += convert[table_base + (v_c & 0xAA)];
                }
            }

            let scaled_ab = ghash_mul_x4(f128x4_set(cf_ab[0], cf_ab[1], cf_ab[2], cf_ab[3]), eq);
            let scaled_c_0 =
                ghash_mul_x4(f128x4_set(cf_c_0[0], cf_c_0[1], cf_c_0[2], cf_c_0[3]), eq);
            let scaled_c_1 =
                ghash_mul_x4(f128x4_set(cf_c_1[0], cf_c_1[1], cf_c_1[2], cf_c_1[3]), eq);

            let ab_ptr = partial_ab.as_mut_ptr().add(lane) as *mut __m512i;
            let c0_ptr = partial_c_0.as_mut_ptr().add(lane) as *mut __m512i;
            let c1_ptr = partial_c_1.as_mut_ptr().add(lane) as *mut __m512i;
            _mm512_storeu_si512(
                ab_ptr,
                _mm512_xor_si512(_mm512_loadu_si512(ab_ptr), scaled_ab),
            );
            _mm512_storeu_si512(
                c0_ptr,
                _mm512_xor_si512(_mm512_loadu_si512(c0_ptr), scaled_c_0),
            );
            _mm512_storeu_si512(
                c1_ptr,
                _mm512_xor_si512(_mm512_loadu_si512(c1_ptr), scaled_c_1),
            );
        }
    }
}

/// x86 AVX2+VPCLMULQDQ convert-table fold (standard AB + C path).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn accumulate_convert_x86_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    chunk_c_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; ELL],
    partial_c: &mut [F128; ELL],
) {
    debug_assert!(n_b_med <= 1 << N_MEDIUM);
    debug_assert_eq!(ELL % 2, 0);
    // SAFETY: fixed-size arrays cover all 2-lane loads/stores; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        for lane in (0..ELL).step_by(2) {
            let mut cf_ab0 = F128::ZERO;
            let mut cf_ab1 = F128::ZERO;
            let mut cf_c0 = F128::ZERO;
            let mut cf_c1 = F128::ZERO;
            for b_med in 0..n_b_med {
                let table_base = b_med * 256;
                cf_ab0 += convert[table_base + chunk_ab_bytes[b_med][lane] as usize];
                cf_ab1 += convert[table_base + chunk_ab_bytes[b_med][lane + 1] as usize];
                cf_c0 += convert[table_base + chunk_c_bytes[b_med][lane] as usize];
                cf_c1 += convert[table_base + chunk_c_bytes[b_med][lane + 1] as usize];
            }
            let scaled_ab = ghash_mul_x2(f128x2_set(cf_ab0, cf_ab1), eq);
            let scaled_c = ghash_mul_x2(f128x2_set(cf_c0, cf_c1), eq);
            let ab_ptr = partial_ab.as_mut_ptr().add(lane);
            let c_ptr = partial_c.as_mut_ptr().add(lane);
            f128x2_storeu(ab_ptr, _mm256_xor_si256(f128x2_loadu(ab_ptr), scaled_ab));
            f128x2_storeu(c_ptr, _mm256_xor_si256(f128x2_loadu(c_ptr), scaled_c));
        }
    }
}

/// x86 AVX2+VPCLMULQDQ convert-table fold (AB-only drain).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn accumulate_convert_ab_only_x86_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; ELL],
) {
    debug_assert!(n_b_med <= 1 << N_MEDIUM);
    debug_assert_eq!(ELL % 2, 0);
    // SAFETY: fixed-size arrays cover all 2-lane loads/stores; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        for lane in (0..ELL).step_by(2) {
            let mut cf_ab0 = F128::ZERO;
            let mut cf_ab1 = F128::ZERO;
            for b_med in 0..n_b_med {
                let table_base = b_med * 256;
                cf_ab0 += convert[table_base + chunk_ab_bytes[b_med][lane] as usize];
                cf_ab1 += convert[table_base + chunk_ab_bytes[b_med][lane + 1] as usize];
            }
            let scaled_ab = ghash_mul_x2(f128x2_set(cf_ab0, cf_ab1), eq);
            let ab_ptr = partial_ab.as_mut_ptr().add(lane);
            f128x2_storeu(ab_ptr, _mm256_xor_si256(f128x2_loadu(ab_ptr), scaled_ab));
        }
    }
}

/// x86 AVX2+VPCLMULQDQ convert-table fold for the two-bank C path.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn accumulate_convert_with_s_hat_v_x86_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    chunk_c_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    convert: &[F128],
    eq_lo_val: F128,
    partial_ab: &mut [F128; ELL],
    partial_c_0: &mut [F128; ELL],
    partial_c_1: &mut [F128; ELL],
) {
    debug_assert!(n_b_med <= 1 << N_MEDIUM);
    debug_assert_eq!(ELL % 2, 0);
    // SAFETY: fixed-size arrays cover all 2-lane loads/stores; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        for lane in (0..ELL).step_by(2) {
            let mut cf_ab0 = F128::ZERO;
            let mut cf_ab1 = F128::ZERO;
            let mut cf_c0_0 = F128::ZERO;
            let mut cf_c0_1 = F128::ZERO;
            let mut cf_c1_0 = F128::ZERO;
            let mut cf_c1_1 = F128::ZERO;
            for b_med in 0..n_b_med {
                let table_base = b_med * 256;
                let v_ab0 = chunk_ab_bytes[b_med][lane] as usize;
                let v_ab1 = chunk_ab_bytes[b_med][lane + 1] as usize;
                let v_c0 = chunk_c_bytes[b_med][lane] as usize;
                let v_c1 = chunk_c_bytes[b_med][lane + 1] as usize;
                cf_ab0 += convert[table_base + v_ab0];
                cf_ab1 += convert[table_base + v_ab1];
                cf_c0_0 += convert[table_base + (v_c0 & 0x55)];
                cf_c0_1 += convert[table_base + (v_c1 & 0x55)];
                cf_c1_0 += convert[table_base + (v_c0 & 0xAA)];
                cf_c1_1 += convert[table_base + (v_c1 & 0xAA)];
            }
            let scaled_ab = ghash_mul_x2(f128x2_set(cf_ab0, cf_ab1), eq);
            let scaled_c_0 = ghash_mul_x2(f128x2_set(cf_c0_0, cf_c0_1), eq);
            let scaled_c_1 = ghash_mul_x2(f128x2_set(cf_c1_0, cf_c1_1), eq);

            let ab_ptr = partial_ab.as_mut_ptr().add(lane);
            let c0_ptr = partial_c_0.as_mut_ptr().add(lane);
            let c1_ptr = partial_c_1.as_mut_ptr().add(lane);
            f128x2_storeu(ab_ptr, _mm256_xor_si256(f128x2_loadu(ab_ptr), scaled_ab));
            f128x2_storeu(c0_ptr, _mm256_xor_si256(f128x2_loadu(c0_ptr), scaled_c_0));
            f128x2_storeu(c1_ptr, _mm256_xor_si256(f128x2_loadu(c1_ptr), scaled_c_1));
        }
    }
}
