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
use crate::field::gf2_128::x86_64::{f128x2_broadcast, f128x2_loadu, f128x2_storeu, ghash_mul_x2};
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
    _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set1_epi8, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_srli_epi16, _mm256_storeu_si256,
    _mm256_sub_epi8, _mm256_xor_si256,
};

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[inline(always)]
unsafe fn xtime_avx2(a: __m256i) -> __m256i {
    unsafe {
        let high = _mm256_cmpgt_epi8(_mm256_setzero_si256(), a);
        _mm256_xor_si256(
            _mm256_add_epi8(a, a),
            _mm256_and_si256(high, _mm256_set1_epi8(0x1b)),
        )
    }
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
const FWD_LO_16: [u8; 16] = [
    0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67, 0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b,
];

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
const FWD_HI_16: [u8; 16] = [
    0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd, 0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38,
];

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[inline]
const fn tower_fwd_byte(x: u8) -> u8 {
    FWD_LO_16[(x & 0x0f) as usize] ^ FWD_HI_16[(x >> 4) as usize]
}

/// 64-byte cache-line-aligned backing array for the 16 KiB `k_skip = 6`
/// tower-basis inverse-NTT table so every 64-byte row fits on one L1D line.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[repr(C, align(64))]
pub(crate) struct AlignedTowerTable([u8; 256 * 64]);

/// Tower-basis transformed copy of a 16 KiB `k_skip = 6` inverse-NTT table.
/// Because the AES-to-tower isomorphism is F2-linear, pre-transforming the
/// table eliminates both forward-isomorphism steps per K-row multiply.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
pub(crate) enum TowerInvTable {
    Static(&'static [u8; 256 * 64]),
    Owned(Box<AlignedTowerTable>),
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
impl TowerInvTable {
    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Static(t) => t.as_ptr(),
            Self::Owned(t) => t.0.as_ptr(),
        }
    }
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
fn build_tower_table_from_ptr(src: *const u8) -> Box<AlignedTowerTable> {
    let mut out = Box::new(AlignedTowerTable([0u8; 256 * 64]));
    // SAFETY: `src` points to `256 * 64` bytes from a validated `k_skip=6` table.
    let raw = unsafe { core::slice::from_raw_parts(src, 256 * 64) };
    for (dst, &b) in out.0.iter_mut().zip(raw.iter()) {
        *dst = tower_fwd_byte(b);
    }
    out
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
pub(crate) fn tower_inv_table_for(inv_table: &InvNttTableByteSingleGf8) -> TowerInvTable {
    use std::sync::OnceLock;
    assert_eq!(inv_table.ell, 64);
    assert_eq!(inv_table.n_chunks, 8);
    let cached = crate::zerocheck::univariate_skip_optimized::cached_inv_table_k6();
    let ptr = inv_table.data_ptr();
    let cached_ptr = cached.data_ptr();
    // SAFETY: both tables have `ell = 64`, `n_chunks = 8`, hence `256 * 64` bytes.
    let matches_cached = core::ptr::eq(ptr, cached_ptr)
        || unsafe {
            core::slice::from_raw_parts(ptr, 256 * 64)
                == core::slice::from_raw_parts(cached_ptr, 256 * 64)
        };
    if matches_cached {
        static CACHED_TOWER_K6: OnceLock<Box<AlignedTowerTable>> = OnceLock::new();
        let t = CACHED_TOWER_K6.get_or_init(|| build_tower_table_from_ptr(cached_ptr));
        TowerInvTable::Static(&t.0)
    } else {
        TowerInvTable::Owned(build_tower_table_from_ptr(ptr))
    }
}

/// Apply an 8-byte packed word through a 64-byte-per-row table (`256 × 64` bytes)
/// using the AVX2 commuting lane-swap / half-swap tree, extracting all 8 byte
/// indices once from a single register word.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[inline(always)]
unsafe fn apply_word_avx2(base: *const u8, word: u64) -> (__m256i, __m256i) {
    // SAFETY: caller guarantees `base` points to `256 * 64` readable bytes and AVX2 is enabled.
    unsafe {
        let r0 = base.add(((word & 0xff) as usize) * 64);
        let r1 = base.add((((word >> 8) & 0xff) as usize) * 64);
        let r2 = base.add((((word >> 16) & 0xff) as usize) * 64);
        let r3 = base.add((((word >> 24) & 0xff) as usize) * 64);
        let r4 = base.add((((word >> 32) & 0xff) as usize) * 64);
        let r5 = base.add((((word >> 40) & 0xff) as usize) * 64);
        let r6 = base.add((((word >> 48) & 0xff) as usize) * 64);
        let r7 = base.add((((word >> 56) & 0xff) as usize) * 64);

        let e0_lo = _mm256_xor_si256(
            _mm256_loadu_si256(r0 as *const __m256i),
            _mm256_loadu_si256(r4.add(32) as *const __m256i),
        );
        let e0_hi = _mm256_xor_si256(
            _mm256_loadu_si256(r0.add(32) as *const __m256i),
            _mm256_loadu_si256(r4 as *const __m256i),
        );

        let e1_lo = _mm256_xor_si256(
            _mm256_loadu_si256(r1 as *const __m256i),
            _mm256_loadu_si256(r5.add(32) as *const __m256i),
        );
        let e1_hi = _mm256_xor_si256(
            _mm256_loadu_si256(r1.add(32) as *const __m256i),
            _mm256_loadu_si256(r5 as *const __m256i),
        );

        let e2_lo = _mm256_xor_si256(
            _mm256_loadu_si256(r2 as *const __m256i),
            _mm256_loadu_si256(r6.add(32) as *const __m256i),
        );
        let e2_hi = _mm256_xor_si256(
            _mm256_loadu_si256(r2.add(32) as *const __m256i),
            _mm256_loadu_si256(r6 as *const __m256i),
        );

        let e3_lo = _mm256_xor_si256(
            _mm256_loadu_si256(r3 as *const __m256i),
            _mm256_loadu_si256(r7.add(32) as *const __m256i),
        );
        let e3_hi = _mm256_xor_si256(
            _mm256_loadu_si256(r3.add(32) as *const __m256i),
            _mm256_loadu_si256(r7 as *const __m256i),
        );

        let even_lo = _mm256_xor_si256(e0_lo, _mm256_permute2x128_si256::<0x01>(e2_lo, e2_lo));
        let even_hi = _mm256_xor_si256(e0_hi, _mm256_permute2x128_si256::<0x01>(e2_hi, e2_hi));

        let odd_lo = _mm256_xor_si256(e1_lo, _mm256_permute2x128_si256::<0x01>(e3_lo, e3_lo));
        let odd_hi = _mm256_xor_si256(e1_hi, _mm256_permute2x128_si256::<0x01>(e3_hi, e3_hi));

        let lo = _mm256_xor_si256(even_lo, _mm256_shuffle_epi32::<0x4E>(odd_lo));
        let hi = _mm256_xor_si256(even_hi, _mm256_shuffle_epi32::<0x4E>(odd_hi));
        (lo, hi)
    }
}

/// Tower-field `GF(2^8) ≅ GF((2^4)^2)` `vpshufb` lookup tables for AES-basis
/// `GF(2^8)` (`x^8 + x^4 + x^3 + x + 1`). Subfield `GF(2^4) = F_2[t]/(t^4+t+1)`
/// embedded via `w = 0x5c`, quadratic extension `Y^2 + Y + ν = 0` with `ν = 8`,
/// `Y = 0xa2`. By F2-linearity of the inverse tower isomorphism
/// `inv(p0 + p1_nu, pm + p0) = (inv_lo[p0] ^ inv_hi[p0]) ^ inv_lo[p1_nu] ^ inv_hi[pm]`,
/// the `exp` and `inv` shuffles are fused into three tables, saving 2 `vpshufb`,
/// 1 `vpxor`, and 1 YMM constant register per 32-byte product.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
pub(crate) struct Gf8TowerTablesAvx2 {
    log: __m256i,
    exp_inv_01: __m256i,
    exp_nu_inv_lo: __m256i,
    exp_inv_hi: __m256i,
    mask_0f: __m256i,
    c14: __m256i,
}

#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
impl Gf8TowerTablesAvx2 {
    const fn fused_exp_inv_tables() -> ([u8; 32], [u8; 32], [u8; 32]) {
        const INV_LO: [u8; 16] = [
            0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd, 0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1,
            0xec, 0xed,
        ];
        const INV_HI: [u8; 16] = [
            0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18, 0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1,
            0x61, 0xc3,
        ];
        const EXP: [u8; 16] = [
            0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d,
            0x09, 0x00,
        ];
        const EXP_NU: [u8; 16] = [
            0x08, 0x03, 0x06, 0x0c, 0x0b, 0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x01, 0x02,
            0x04, 0x00,
        ];
        let mut e01 = [0u8; 32];
        let mut enu_lo = [0u8; 32];
        let mut e_hi = [0u8; 32];
        let mut i = 0;
        while i < 16 {
            let p = EXP[i] as usize;
            let pnu = EXP_NU[i] as usize;
            let v01 = INV_LO[p] ^ INV_HI[p];
            let vnu = INV_LO[pnu];
            let vhi = INV_HI[p];
            e01[i] = v01;
            e01[i + 16] = v01;
            enu_lo[i] = vnu;
            enu_lo[i + 16] = vnu;
            e_hi[i] = vhi;
            e_hi[i + 16] = vhi;
            i += 1;
        }
        (e01, enu_lo, e_hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn load() -> Self {
        #[rustfmt::skip]
        const LOG: [u8; 32] = [
            0x80, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a, 0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c,
            0x80, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a, 0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c,
        ];
        const FUSED: ([u8; 32], [u8; 32], [u8; 32]) = Gf8TowerTablesAvx2::fused_exp_inv_tables();
        // SAFETY: constant 32-byte arrays; AVX2 enabled by target_feature.
        unsafe {
            Self {
                log: _mm256_loadu_si256(LOG.as_ptr().cast()),
                exp_inv_01: _mm256_loadu_si256(FUSED.0.as_ptr().cast()),
                exp_nu_inv_lo: _mm256_loadu_si256(FUSED.1.as_ptr().cast()),
                exp_inv_hi: _mm256_loadu_si256(FUSED.2.as_ptr().cast()),
                mask_0f: _mm256_set1_epi8(0x0f),
                c14: _mm256_set1_epi8(14),
            }
        }
    }

    /// 32-wide parallel `GF(2^8)` multiplication from packed tower inputs
    /// `(at, bt)` directly to AES-basis output.
    ///
    /// For `s = adds_epi8(la, lb)`: zero-operand sums stay negative (bit 7 = 1,
    /// mapped to 0 by `vpshufb`), sums in `0..=14` index directly, and sums in
    /// `15..=28` have `wrap = cmpgt(s, 14) = 0xFF`, so `s - wrap = s + 1 ∈ 16..=29`
    /// has bit 7 = 0 and low nibble `(s + 1) & 0x0f = s - 15`, which `vpshufb`
    /// uses directly.
    #[inline(always)]
    unsafe fn mul_tower_to_aes(&self, at: __m256i, bt: __m256i) -> __m256i {
        // SAFETY: AVX2 enabled by cfg.
        unsafe {
            let a0 = _mm256_and_si256(at, self.mask_0f);
            let a1 = _mm256_and_si256(_mm256_srli_epi16::<4>(at), self.mask_0f);
            let am = _mm256_xor_si256(a0, a1);

            let b0 = _mm256_and_si256(bt, self.mask_0f);
            let b1 = _mm256_and_si256(_mm256_srli_epi16::<4>(bt), self.mask_0f);
            let bm = _mm256_xor_si256(b0, b1);

            let la0 = _mm256_shuffle_epi8(self.log, a0);
            let la1 = _mm256_shuffle_epi8(self.log, a1);
            let lam = _mm256_shuffle_epi8(self.log, am);
            let lb0 = _mm256_shuffle_epi8(self.log, b0);
            let lb1 = _mm256_shuffle_epi8(self.log, b1);
            let lbm = _mm256_shuffle_epi8(self.log, bm);

            let s0 = _mm256_adds_epi8(la0, lb0);
            let s1 = _mm256_adds_epi8(la1, lb1);
            let sm = _mm256_adds_epi8(lam, lbm);

            let i0 = _mm256_sub_epi8(s0, _mm256_cmpgt_epi8(s0, self.c14));
            let i1 = _mm256_sub_epi8(s1, _mm256_cmpgt_epi8(s1, self.c14));
            let im = _mm256_sub_epi8(sm, _mm256_cmpgt_epi8(sm, self.c14));

            let t0 = _mm256_shuffle_epi8(self.exp_inv_01, i0);
            let t1 = _mm256_shuffle_epi8(self.exp_nu_inv_lo, i1);
            let tm = _mm256_shuffle_epi8(self.exp_inv_hi, im);

            _mm256_xor_si256(_mm256_xor_si256(t0, t1), tm)
        }
    }

    /// 32-wide parallel `GF(2^8)` multiplication from AES-basis inputs.
    #[cfg(test)]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mul(&self, a: __m256i, b: __m256i) -> __m256i {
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
        // SAFETY: constant 32-byte arrays; AVX2 enabled by target_feature.
        unsafe {
            let fwd_lo = _mm256_loadu_si256(FWD_LO.as_ptr().cast());
            let fwd_hi = _mm256_loadu_si256(FWD_HI.as_ptr().cast());
            let at = _mm256_xor_si256(
                _mm256_shuffle_epi8(fwd_lo, _mm256_and_si256(a, self.mask_0f)),
                _mm256_shuffle_epi8(
                    fwd_hi,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(a), self.mask_0f),
                ),
            );
            let bt = _mm256_xor_si256(
                _mm256_shuffle_epi8(fwd_lo, _mm256_and_si256(b, self.mask_0f)),
                _mm256_shuffle_epi8(
                    fwd_hi,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(b), self.mask_0f),
                ),
            );
            self.mul_tower_to_aes(at, bt)
        }
    }
}

#[cfg(all(test, target_feature = "avx2", not(target_feature = "gfni")))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mul_gf8_avx2(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: AVX2 enabled by target_feature.
    unsafe { Gf8TowerTablesAvx2::load().mul(a, b) }
}

/// Thirty-two parallel byte-field products accumulated by Horner evaluation at x,
/// using a pre-transformed tower-basis inverse-NTT table, hoisted tower LUTs,
/// and exact zero / all-ones structured-operand shortcuts.
///
/// # Safety
/// Caller guarantees `a_ptr` and `b_ptr` each expose 64 readable bytes,
/// `raw_base` and `tower_base` each point to `256 * 64` readable bytes,
/// and AVX2 is enabled.
#[cfg(all(target_feature = "avx2", not(target_feature = "gfni")))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn shift_reduce_inner_ab_x86_avx2_with_tower(
    a_ptr: *const u8,
    b_ptr: *const u8,
    raw_base: *const u8,
    tower_base: *const u8,
    tables: &Gf8TowerTablesAvx2,
    out: &mut [u8; 64],
) {
    // SAFETY: AVX2 enabled; caller guarantees 64 readable bytes at a_ptr/b_ptr
    // and 256*64-byte raw/tower tables.
    unsafe {
        let mut bw = [0u64; 8];
        let mut b_or = 0u64;
        let mut b_and = u64::MAX;
        for k in 0..8 {
            let w = u64::from_le((b_ptr.add(k * 8) as *const u64).read_unaligned());
            bw[k] = w;
            b_or |= w;
            b_and &= w;
        }
        let zero = _mm256_setzero_si256();
        if b_or == 0 {
            _mm256_storeu_si256(out.as_mut_ptr().cast(), zero);
            _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), zero);
            return;
        }

        let mut aw = [0u64; 8];
        let mut a_or = 0u64;
        for k in 0..8 {
            let w = u64::from_le((a_ptr.add(k * 8) as *const u64).read_unaligned());
            aw[k] = w;
            a_or |= w;
        }
        if a_or == 0 {
            _mm256_storeu_si256(out.as_mut_ptr().cast(), zero);
            _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), zero);
            return;
        }

        // All-ones b block: NTT(0xFF..FF) = 0x01 in every lane, so y_k = ntt_a.
        if b_and == u64::MAX {
            let mut acc0 = zero;
            let mut acc1 = zero;
            for k in (0..8).rev() {
                if k < 7 {
                    acc0 = xtime_avx2(acc0);
                    acc1 = xtime_avx2(acc1);
                }
                if aw[k] != 0 {
                    let (a0, a1) = apply_word_avx2(raw_base, aw[k]);
                    acc0 = _mm256_xor_si256(acc0, a0);
                    acc1 = _mm256_xor_si256(acc1, a1);
                }
            }
            _mm256_storeu_si256(out.as_mut_ptr().cast(), acc0);
            _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), acc1);
            return;
        }

        // Single-K0 shortcut: rows 1..7 have b = 0 and contribute nothing.
        if (bw[1] | bw[2] | bw[3] | bw[4] | bw[5] | bw[6] | bw[7]) == 0 {
            let (acc0, acc1) = if aw[0] == 0 {
                (zero, zero)
            } else if bw[0] == u64::MAX {
                apply_word_avx2(raw_base, aw[0])
            } else if aw[0] == u64::MAX {
                apply_word_avx2(raw_base, bw[0])
            } else {
                let (a0, a1) = apply_word_avx2(tower_base, aw[0]);
                let (b0, b1) = apply_word_avx2(tower_base, bw[0]);
                (
                    tables.mul_tower_to_aes(a0, b0),
                    tables.mul_tower_to_aes(a1, b1),
                )
            };
            _mm256_storeu_si256(out.as_mut_ptr().cast(), acc0);
            _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), acc1);
            return;
        }

        let mut acc0 = zero;
        let mut acc1 = zero;
        for k in (0..8).rev() {
            if k < 7 {
                acc0 = xtime_avx2(acc0);
                acc1 = xtime_avx2(acc1);
            }
            let ak = aw[k];
            let bk = bw[k];
            if ak == 0 || bk == 0 {
                continue;
            }
            if bk == u64::MAX {
                let (a0, a1) = apply_word_avx2(raw_base, ak);
                acc0 = _mm256_xor_si256(acc0, a0);
                acc1 = _mm256_xor_si256(acc1, a1);
            } else if ak == u64::MAX {
                let (b0, b1) = apply_word_avx2(raw_base, bk);
                acc0 = _mm256_xor_si256(acc0, b0);
                acc1 = _mm256_xor_si256(acc1, b1);
            } else {
                let (a0, a1) = apply_word_avx2(tower_base, ak);
                let (b0, b1) = apply_word_avx2(tower_base, bk);
                acc0 = _mm256_xor_si256(acc0, tables.mul_tower_to_aes(a0, b0));
                acc1 = _mm256_xor_si256(acc1, tables.mul_tower_to_aes(a1, b1));
            }
        }
        _mm256_storeu_si256(out.as_mut_ptr().cast(), acc0);
        _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), acc1);
    }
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
    let tower = tower_inv_table_for(inv_table);
    // SAFETY: AVX2 is enabled; bounds for all 8 k-rows are checked above.
    unsafe {
        let tables = Gf8TowerTablesAvx2::load();
        shift_reduce_inner_ab_x86_avx2_with_tower(
            a_packed.as_ptr().add(base),
            b_packed.as_ptr().add(base),
            inv_table.data_ptr(),
            tower.as_ptr(),
            &tables,
            out,
        );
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

/// 2-lane deferred-reduction GF(2^128) accumulator stored as two YMM vectors
/// (`lo = {r0, r1}`, `hi = {r2, r3}` per 128-bit lane).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(crate) struct WideAccX2 {
    pub(crate) lo: core::arch::x86_64::__m256i,
    pub(crate) hi: core::arch::x86_64::__m256i,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
impl WideAccX2 {
    #[inline(always)]
    pub(crate) fn zero() -> Self {
        // SAFETY: avx2 enabled by cfg.
        unsafe {
            let z = core::arch::x86_64::_mm256_setzero_si256();
            Self { lo: z, hi: z }
        }
    }
}

/// Pack two 128-bit XMM vectors into one 256-bit YMM vector.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn pack_xmm_x2(
    lo: core::arch::x86_64::__m128i,
    hi: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{_mm256_castsi128_si256, _mm256_inserti128_si256};
    // SAFETY: avx2 guaranteed by cfg.
    unsafe { _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi) }
}

/// 3-CLMUL Karatsuba unreduced product accumulation into `acc` using a
/// precomputed `eq_xor = eq ^ (eq >> 64)`.
#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn wide_mul_acc_prexor(
    acc: &mut WideAccX2,
    x: core::arch::x86_64::__m256i,
    eq: core::arch::x86_64::__m256i,
    eq_xor: core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::{
        _mm256_bslli_epi128, _mm256_bsrli_epi128, _mm256_clmulepi64_epi128, _mm256_xor_si256,
    };
    // SAFETY: avx2+vpclmulqdq guaranteed by cfg.
    unsafe {
        let d0 = _mm256_clmulepi64_epi128::<0x00>(x, eq);
        let d2 = _mm256_clmulepi64_epi128::<0x11>(x, eq);
        let x_xor = _mm256_xor_si256(x, _mm256_bsrli_epi128::<8>(x));
        let dm = _mm256_clmulepi64_epi128::<0x00>(x_xor, eq_xor);
        let d1 = _mm256_xor_si256(_mm256_xor_si256(dm, d0), d2);
        acc.lo = _mm256_xor_si256(
            acc.lo,
            _mm256_xor_si256(d0, _mm256_bslli_epi128::<8>(d1)),
        );
        acc.hi = _mm256_xor_si256(
            acc.hi,
            _mm256_xor_si256(d2, _mm256_bsrli_epi128::<8>(d1)),
        );
    }
}

/// Reduce a 2-lane unreduced 256-bit polynomial `(lo, hi)` modulo
/// `x^128 + x^7 + x^2 + x + 1` in 2 VPCLMULQDQ instructions.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn reduce_256_to_128_x2(
    lo: core::arch::x86_64::__m256i,
    hi: core::arch::x86_64::__m256i,
    poly: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        _mm256_bslli_epi128, _mm256_bsrli_epi128, _mm256_clmulepi64_epi128, _mm256_xor_si256,
    };
    // SAFETY: avx2+vpclmulqdq guaranteed by cfg.
    unsafe {
        let a = _mm256_clmulepi64_epi128::<0x01>(hi, poly);
        let hi_lo = _mm256_xor_si256(hi, _mm256_bsrli_epi128::<8>(a));
        let b = _mm256_clmulepi64_epi128::<0x00>(hi_lo, poly);
        _mm256_xor_si256(_mm256_xor_si256(lo, _mm256_bslli_epi128::<8>(a)), b)
    }
}

/// Reduce 32 `WideAccX2` pairs, multiply each by `eq_hi_val`, XOR into `dst`,
/// and zero `wide` for reuse by the next `x_hi`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn flush_wide_x2_to_res(
    wide: &mut [WideAccX2; ELL / 2],
    eq_hi_val: F128,
    dst: &mut [F128; ELL],
) {
    use core::arch::x86_64::{_mm256_set_epi64x, _mm256_setzero_si256, _mm256_xor_si256};
    // SAFETY: fixed-size arrays cover all 32 2-lane operations; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq_hi = f128x2_broadcast(eq_hi_val);
        let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
        let z = _mm256_setzero_si256();
        let zero_acc = WideAccX2 { lo: z, hi: z };
        let dst_ptr = dst.as_mut_ptr();
        for i in 0..(ELL / 2) {
            let acc = wide[i];
            wide[i] = zero_acc;
            let reduced = reduce_256_to_128_x2(acc.lo, acc.hi, poly);
            let scaled = ghash_mul_x2(reduced, eq_hi);
            let p = dst_ptr.add(2 * i);
            f128x2_storeu(p, _mm256_xor_si256(f128x2_loadu(p), scaled));
        }
    }
}

/// Reduce 32 `WideAccX2` pairs whose lanes are paired at stride 8
/// (`idx = p*8 + t` holds lanes `(p*16 + t, p*16 + 8 + t)` for `p in 0..4, t in 0..8`),
/// multiply each by `eq_hi_val`, XOR into `dst`, and zero `wide` for reuse.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn flush_wide_x2_to_res_strided8(
    wide: &mut [WideAccX2; ELL / 2],
    eq_hi_val: F128,
    dst: &mut [F128; ELL],
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_xor_si128, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_set_epi64x, _mm256_setzero_si256,
    };
    // SAFETY: fixed-size arrays cover all 32 2-lane ops; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq_hi = f128x2_broadcast(eq_hi_val);
        let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
        let z = _mm256_setzero_si256();
        let zero_acc = WideAccX2 { lo: z, hi: z };
        let dst_ptr = dst.as_mut_ptr();
        for p in 0..4usize {
            for t in 0..8usize {
                let idx = p * 8 + t;
                let acc = wide[idx];
                wide[idx] = zero_acc;
                let reduced = reduce_256_to_128_x2(acc.lo, acc.hi, poly);
                let scaled = ghash_mul_x2(reduced, eq_hi);
                let p_lo = dst_ptr.add(p * 16 + t).cast::<__m128i>();
                let p_hi = dst_ptr.add(p * 16 + 8 + t).cast::<__m128i>();
                _mm_storeu_si128(
                    p_lo,
                    _mm_xor_si128(_mm_loadu_si128(p_lo), _mm256_castsi256_si128(scaled)),
                );
                _mm_storeu_si128(
                    p_hi,
                    _mm_xor_si128(_mm_loadu_si128(p_hi), _mm256_extracti128_si256::<1>(scaled)),
                );
            }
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
    use core::arch::x86_64::{
        __m128i, _mm_load_si128, _mm_setzero_si128, _mm_xor_si128, _mm256_xor_si256,
    };
    assert!(n_b_med <= 1 << N_MEDIUM);
    assert!(convert.len() >= n_b_med * 256);
    debug_assert_eq!(ELL % 2, 0);
    // SAFETY: bounds checked above; fixed-size arrays cover all 2-lane ops; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        let base_ptr = convert.as_ptr();
        for lane in (0..ELL).step_by(2) {
            let mut ab0 = _mm_setzero_si128();
            let mut ab1 = _mm_setzero_si128();
            let mut c0 = _mm_setzero_si128();
            let mut c1 = _mm_setzero_si128();
            for b_med in 0..n_b_med {
                let tb = base_ptr.add(b_med * 256);
                let ra = chunk_ab_bytes.get_unchecked(b_med);
                let rc = chunk_c_bytes.get_unchecked(b_med);
                ab0 = _mm_xor_si128(
                    ab0,
                    _mm_load_si128(tb.add(*ra.get_unchecked(lane) as usize).cast::<__m128i>()),
                );
                ab1 = _mm_xor_si128(
                    ab1,
                    _mm_load_si128(
                        tb.add(*ra.get_unchecked(lane + 1) as usize)
                            .cast::<__m128i>(),
                    ),
                );
                c0 = _mm_xor_si128(
                    c0,
                    _mm_load_si128(tb.add(*rc.get_unchecked(lane) as usize).cast::<__m128i>()),
                );
                c1 = _mm_xor_si128(
                    c1,
                    _mm_load_si128(
                        tb.add(*rc.get_unchecked(lane + 1) as usize)
                            .cast::<__m128i>(),
                    ),
                );
            }
            let scaled_ab = ghash_mul_x2(pack_xmm_x2(ab0, ab1), eq);
            let scaled_c = ghash_mul_x2(pack_xmm_x2(c0, c1), eq);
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
    use core::arch::x86_64::{
        __m128i, _mm_load_si128, _mm_setzero_si128, _mm_xor_si128, _mm256_xor_si256,
    };
    assert!(n_b_med <= 1 << N_MEDIUM);
    assert!(convert.len() >= n_b_med * 256);
    debug_assert_eq!(ELL % 2, 0);
    // SAFETY: bounds checked above; fixed-size arrays cover all 2-lane ops; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        let base_ptr = convert.as_ptr();
        for lane in (0..ELL).step_by(2) {
            let mut ab0 = _mm_setzero_si128();
            let mut ab1 = _mm_setzero_si128();
            for b_med in 0..n_b_med {
                let tb = base_ptr.add(b_med * 256);
                let ra = chunk_ab_bytes.get_unchecked(b_med);
                ab0 = _mm_xor_si128(
                    ab0,
                    _mm_load_si128(tb.add(*ra.get_unchecked(lane) as usize).cast::<__m128i>()),
                );
                ab1 = _mm_xor_si128(
                    ab1,
                    _mm_load_si128(
                        tb.add(*ra.get_unchecked(lane + 1) as usize)
                            .cast::<__m128i>(),
                    ),
                );
            }
            let scaled_ab = ghash_mul_x2(pack_xmm_x2(ab0, ab1), eq);
            let ab_ptr = partial_ab.as_mut_ptr().add(lane);
            f128x2_storeu(ab_ptr, _mm256_xor_si256(f128x2_loadu(ab_ptr), scaled_ab));
        }
    }
}

/// Transpose a `16 × 16` byte block `bytes[0..16][col..col+16]` into eight
/// YMM vectors, where entry `j` holds `[col(2j)(b=0..16) | col(2j+1)(b=0..16)]`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn transpose_16x16_pairs(
    bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    col: usize,
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::{
        __m128i, _mm256_loadu2_m128i, _mm256_permute4x64_epi64, _mm256_unpackhi_epi8,
        _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpacklo_epi8, _mm256_unpacklo_epi16,
        _mm256_unpacklo_epi32,
    };
    // SAFETY: caller guarantees `col + 16 <= ELL` and AVX2 is enabled by cfg.
    unsafe {
        let row = |r: usize| bytes.get_unchecked(r).as_ptr().add(col) as *const __m128i;
        let y0 = _mm256_loadu2_m128i(row(8), row(0));
        let y1 = _mm256_loadu2_m128i(row(9), row(1));
        let y2 = _mm256_loadu2_m128i(row(10), row(2));
        let y3 = _mm256_loadu2_m128i(row(11), row(3));
        let y4 = _mm256_loadu2_m128i(row(12), row(4));
        let y5 = _mm256_loadu2_m128i(row(13), row(5));
        let y6 = _mm256_loadu2_m128i(row(14), row(6));
        let y7 = _mm256_loadu2_m128i(row(15), row(7));

        let a0 = _mm256_unpacklo_epi8(y0, y1);
        let a1 = _mm256_unpackhi_epi8(y0, y1);
        let a2 = _mm256_unpacklo_epi8(y2, y3);
        let a3 = _mm256_unpackhi_epi8(y2, y3);
        let a4 = _mm256_unpacklo_epi8(y4, y5);
        let a5 = _mm256_unpackhi_epi8(y4, y5);
        let a6 = _mm256_unpacklo_epi8(y6, y7);
        let a7 = _mm256_unpackhi_epi8(y6, y7);

        let b0 = _mm256_unpacklo_epi16(a0, a2);
        let b1 = _mm256_unpackhi_epi16(a0, a2);
        let b2 = _mm256_unpacklo_epi16(a1, a3);
        let b3 = _mm256_unpackhi_epi16(a1, a3);
        let b4 = _mm256_unpacklo_epi16(a4, a6);
        let b5 = _mm256_unpackhi_epi16(a4, a6);
        let b6 = _mm256_unpacklo_epi16(a5, a7);
        let b7 = _mm256_unpackhi_epi16(a5, a7);

        let c0 = _mm256_unpacklo_epi32(b0, b4);
        let c1 = _mm256_unpackhi_epi32(b0, b4);
        let c2 = _mm256_unpacklo_epi32(b1, b5);
        let c3 = _mm256_unpackhi_epi32(b1, b5);
        let c4 = _mm256_unpacklo_epi32(b2, b6);
        let c5 = _mm256_unpackhi_epi32(b2, b6);
        let c6 = _mm256_unpacklo_epi32(b3, b7);
        let c7 = _mm256_unpackhi_epi32(b3, b7);

        [
            _mm256_permute4x64_epi64::<0xD8>(c0),
            _mm256_permute4x64_epi64::<0xD8>(c1),
            _mm256_permute4x64_epi64::<0xD8>(c2),
            _mm256_permute4x64_epi64::<0xD8>(c3),
            _mm256_permute4x64_epi64::<0xD8>(c4),
            _mm256_permute4x64_epi64::<0xD8>(c5),
            _mm256_permute4x64_epi64::<0xD8>(c6),
            _mm256_permute4x64_epi64::<0xD8>(c7),
        ]
    }
}

/// Expand a 32-bit `vpmovmskb` mask `[hi16 | lo16]` into `[lo16, 0, hi16, 0]`
/// (two 128-bit lanes whose low 64-bit halves hold the 16-bit bit-planes) using
/// a single `vpmovzxwq` with zero cross-lane `vpermq`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn expand_u16_pair(m: u32) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{_mm_cvtsi64_si128, _mm256_cvtepu16_epi64};
    // SAFETY: avx2 enabled by cfg.
    unsafe {
        let x = ((m & 0xFFFF) as u64) | (((m >> 16) as u64) << 32);
        _mm256_cvtepu16_epi64(_mm_cvtsi64_si128(x as i64))
    }
}

/// Merge an unreduced 16-bit × 128-bit product `(sum_lo: bits 0..79, sum_hi: bits 64..142)`
/// into a 2-lane deferred-reduction `WideAccX2` (`lo: bits 0..127, hi: bits 128..255`).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn wide_add_16x128(
    acc: &mut WideAccX2,
    sum_lo: core::arch::x86_64::__m256i,
    sum_hi: core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::{_mm256_bslli_epi128, _mm256_bsrli_epi128, _mm256_xor_si256};
    // SAFETY: avx2 enabled by cfg.
    unsafe {
        acc.lo = _mm256_xor_si256(
            acc.lo,
            _mm256_xor_si256(sum_lo, _mm256_bslli_epi128::<8>(sum_hi)),
        );
        acc.hi = _mm256_xor_si256(acc.hi, _mm256_bsrli_epi128::<8>(sum_hi));
    }
}

/// Precompute `[eq_lo_val * φ_8(2^k), eq_lo_val * φ_8(2^k)]` for `k = 0..8`
/// once per medium window, eliminating per-lane `eq_lo` multiplies and reductions.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn precompute_psi_x2(eq_lo_val: F128) -> [core::arch::x86_64::__m256i; 8] {
    use crate::field::PHI_8_TABLE;
    use core::arch::x86_64::_mm256_permute2x128_si256;
    // SAFETY: avx2 + vpclmulqdq enabled by cfg.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        let b12 = [PHI_8_TABLE[1 << 1], PHI_8_TABLE[1 << 2]];
        let b34 = [PHI_8_TABLE[1 << 3], PHI_8_TABLE[1 << 4]];
        let b56 = [PHI_8_TABLE[1 << 5], PHI_8_TABLE[1 << 6]];
        let b70 = [PHI_8_TABLE[1 << 7], F128::ZERO];
        let p12 = ghash_mul_x2(eq, f128x2_loadu(b12.as_ptr()));
        let p34 = ghash_mul_x2(eq, f128x2_loadu(b34.as_ptr()));
        let p56 = ghash_mul_x2(eq, f128x2_loadu(b56.as_ptr()));
        let p70 = ghash_mul_x2(eq, f128x2_loadu(b70.as_ptr()));
        [
            eq,
            _mm256_permute2x128_si256::<0x00>(p12, p12),
            _mm256_permute2x128_si256::<0x11>(p12, p12),
            _mm256_permute2x128_si256::<0x00>(p34, p34),
            _mm256_permute2x128_si256::<0x11>(p34, p34),
            _mm256_permute2x128_si256::<0x00>(p56, p56),
            _mm256_permute2x128_si256::<0x11>(p56, p56),
            _mm256_permute2x128_si256::<0x00>(p70, p70),
        ]
    }
}

/// Accumulate `Σ_{b=0..n_b_med} x^b · eq_lo · φ_8(ab[b][lane])` into `partial_ab`
/// using pre-scaled basis `psi[k] = eq_lo * φ_8(2^k)` with zero table lookups,
/// zero per-lane reductions, and zero per-lane `eq_lo` multiplies.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn accumulate_ab_with_psi_wide_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    mask32: u32,
    psi: &[core::arch::x86_64::__m256i; 8],
    partial_ab: &mut [WideAccX2; ELL / 2],
) {
    use core::arch::x86_64::{
        _mm256_add_epi8, _mm256_clmulepi64_epi128, _mm256_movemask_epi8, _mm256_setzero_si256,
        _mm256_xor_si256,
    };
    // SAFETY: fixed-size arrays cover all 4 × 16-lane blocks; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        for blk in 0..4usize {
            let ab_pairs = transpose_16x16_pairs(chunk_ab_bytes, blk * 16);
            for j in 0..8usize {
                let mut v = ab_pairs[j];
                if core::arch::x86_64::_mm256_testz_si256(v, v) != 0 {
                    continue;
                }
                let mut sum_lo = _mm256_setzero_si256();
                let mut sum_hi = _mm256_setzero_si256();
                for k in (0..8usize).rev() {
                    let m = (_mm256_movemask_epi8(v) as u32) & mask32;
                    if k > 0 {
                        v = _mm256_add_epi8(v, v);
                    }
                    let q = expand_u16_pair(m);
                    let pk = psi[k];
                    sum_lo = _mm256_xor_si256(sum_lo, _mm256_clmulepi64_epi128::<0x00>(q, pk));
                    sum_hi = _mm256_xor_si256(sum_hi, _mm256_clmulepi64_epi128::<0x10>(q, pk));
                }
                wide_add_16x128(partial_ab.get_unchecked_mut(blk * 8 + j), sum_lo, sum_hi);
            }
        }
    }
}

/// Accumulate both C banks directly from raw `c_packed` rows (16 rows × 64 bytes,
/// zero-padded for `b_med >= n_b_med`) using pre-scaled `psi[k] = eq_lo * φ_8(2^k)`.
/// Eliminates `bit_transpose_64bytes_avx2`, `chunk_c_bytes`, convert-table lookups,
/// per-lane reductions, and per-lane `eq_lo` multiplies.
///
/// Output accumulators use stride-8 lane pairing: `idx = p*8 + t` holds lanes
/// `(p*16 + t, p*16 + 8 + t)` for `p in 0..4, t in 0..8`; flush with
/// [`flush_wide_x2_to_res_strided8`].
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(always)]
unsafe fn accumulate_c_packed_with_psi_wide_avx2(
    c_rows: &[[u8; ELL]; 1 << N_MEDIUM],
    psi: &[core::arch::x86_64::__m256i; 8],
    partial_c_0: &mut [WideAccX2; ELL / 2],
    partial_c_1: &mut [WideAccX2; ELL / 2],
) {
    use core::arch::x86_64::{
        _mm256_add_epi8, _mm256_clmulepi64_epi128, _mm256_movemask_epi8, _mm256_xor_si256,
    };
    // SAFETY: fixed-size arrays cover all 4 × 16-byte K-pair blocks; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        // Each `c_rows[b]` holds 8 K-rows of 8 bytes (`col = K*8 + b_chunk`).
        // `c_t[blk][p]` (`p in 0..4`) = [K=2*blk, b_chunk=2*p (b=0..16) | b_chunk=2*p+1 (b=0..16)].
        // `c_t[blk][4+p]` (`p in 0..4`) = same for K=2*blk+1.
        let c_t = [
            transpose_16x16_pairs(c_rows, 0),
            transpose_16x16_pairs(c_rows, 16),
            transpose_16x16_pairs(c_rows, 32),
            transpose_16x16_pairs(c_rows, 48),
        ];

        let p0 = psi[0];
        let p2 = psi[2];
        let p4 = psi[4];
        let p6 = psi[6];
        let p1 = psi[1];
        let p3 = psi[3];
        let p5 = psi[5];
        let p7 = psi[7];

        for p in 0..4usize {
            // Bank 0: even K in {0, 2, 4, 6}.
            let mut e0 = c_t[0][p];
            let mut e1 = c_t[1][p];
            let mut e2 = c_t[2][p];
            let mut e3 = c_t[3][p];
            let e_or = core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_or_si256(e0, e1),
                core::arch::x86_64::_mm256_or_si256(e2, e3),
            );
            if core::arch::x86_64::_mm256_testz_si256(e_or, e_or) == 0 {
                for t in (0..8usize).rev() {
                    let q0 = expand_u16_pair(_mm256_movemask_epi8(e0) as u32);
                    let q1 = expand_u16_pair(_mm256_movemask_epi8(e1) as u32);
                    let q2 = expand_u16_pair(_mm256_movemask_epi8(e2) as u32);
                    let q3 = expand_u16_pair(_mm256_movemask_epi8(e3) as u32);
                    if t > 0 {
                        e0 = _mm256_add_epi8(e0, e0);
                        e1 = _mm256_add_epi8(e1, e1);
                        e2 = _mm256_add_epi8(e2, e2);
                        e3 = _mm256_add_epi8(e3, e3);
                    }
                    let lo01 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x00>(q0, p0),
                        _mm256_clmulepi64_epi128::<0x00>(q1, p2),
                    );
                    let hi01 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x10>(q0, p0),
                        _mm256_clmulepi64_epi128::<0x10>(q1, p2),
                    );
                    let lo23 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x00>(q2, p4),
                        _mm256_clmulepi64_epi128::<0x00>(q3, p6),
                    );
                    let hi23 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x10>(q2, p4),
                        _mm256_clmulepi64_epi128::<0x10>(q3, p6),
                    );
                    wide_add_16x128(
                        partial_c_0.get_unchecked_mut(p * 8 + t),
                        _mm256_xor_si256(lo01, lo23),
                        _mm256_xor_si256(hi01, hi23),
                    );
                }
            }

            // Bank 1: odd K in {1, 3, 5, 7}.
            let mut o0 = c_t[0][4 + p];
            let mut o1 = c_t[1][4 + p];
            let mut o2 = c_t[2][4 + p];
            let mut o3 = c_t[3][4 + p];
            let o_or = core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_or_si256(o0, o1),
                core::arch::x86_64::_mm256_or_si256(o2, o3),
            );
            if core::arch::x86_64::_mm256_testz_si256(o_or, o_or) == 0 {
                for t in (0..8usize).rev() {
                    let q0 = expand_u16_pair(_mm256_movemask_epi8(o0) as u32);
                    let q1 = expand_u16_pair(_mm256_movemask_epi8(o1) as u32);
                    let q2 = expand_u16_pair(_mm256_movemask_epi8(o2) as u32);
                    let q3 = expand_u16_pair(_mm256_movemask_epi8(o3) as u32);
                    if t > 0 {
                        o0 = _mm256_add_epi8(o0, o0);
                        o1 = _mm256_add_epi8(o1, o1);
                        o2 = _mm256_add_epi8(o2, o2);
                        o3 = _mm256_add_epi8(o3, o3);
                    }
                    let lo01 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x00>(q0, p1),
                        _mm256_clmulepi64_epi128::<0x00>(q1, p3),
                    );
                    let hi01 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x10>(q0, p1),
                        _mm256_clmulepi64_epi128::<0x10>(q1, p3),
                    );
                    let lo23 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x00>(q2, p5),
                        _mm256_clmulepi64_epi128::<0x00>(q3, p7),
                    );
                    let hi23 = _mm256_xor_si256(
                        _mm256_clmulepi64_epi128::<0x10>(q2, p5),
                        _mm256_clmulepi64_epi128::<0x10>(q3, p7),
                    );
                    wide_add_16x128(
                        partial_c_1.get_unchecked_mut(p * 8 + t),
                        _mm256_xor_si256(lo01, lo23),
                        _mm256_xor_si256(hi01, hi23),
                    );
                }
            }
        }
    }
}

/// x86 AVX2+VPCLMULQDQ convert fold (AB-only drain) using pre-scaled
/// `psi[k] = eq_lo * φ_8(2^k)` bit-slicing and deferred unreduced accumulation.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn accumulate_convert_ab_only_wide_x86_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    eq_lo_val: F128,
    partial_ab: &mut [WideAccX2; ELL / 2],
) {
    assert!(n_b_med <= 1 << N_MEDIUM);
    let mask16 = ((1u32 << n_b_med) - 1) & 0xFFFF;
    let mask32 = mask16 | (mask16 << 16);
    // SAFETY: cfg guarantees avx2+vpclmulqdq; fixed-size arrays match `ELL`/`N_MEDIUM`.
    unsafe {
        let psi = precompute_psi_x2(eq_lo_val);
        accumulate_ab_with_psi_wide_avx2(chunk_ab_bytes, mask32, &psi, partial_ab);
    }
}

/// x86 AVX2+VPCLMULQDQ fused AB + direct-`c_packed` two-bank C fold using
/// shared pre-scaled `psi[k] = eq_lo * φ_8(2^k)` bit-slicing.
///
/// `c_rows` holds the raw `c_packed` rows for this window (`n_b_med` live rows
/// followed by zero rows for `n_b_med..16`). `partial_c_0`/`partial_c_1` use
/// stride-8 lane pairing and must be flushed via [`flush_wide_x2_to_res_strided8`].
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn accumulate_ab_and_c_packed_wide_x86_avx2(
    chunk_ab_bytes: &[[u8; ELL]; 1 << N_MEDIUM],
    c_rows: &[[u8; ELL]; 1 << N_MEDIUM],
    n_b_med: usize,
    eq_lo_val: F128,
    partial_ab: &mut [WideAccX2; ELL / 2],
    partial_c_0: &mut [WideAccX2; ELL / 2],
    partial_c_1: &mut [WideAccX2; ELL / 2],
) {
    assert!(n_b_med <= 1 << N_MEDIUM);
    let mask16 = ((1u32 << n_b_med) - 1) & 0xFFFF;
    let mask32 = mask16 | (mask16 << 16);
    // SAFETY: cfg guarantees avx2+vpclmulqdq; fixed-size arrays match `ELL`/`N_MEDIUM`.
    unsafe {
        let psi = precompute_psi_x2(eq_lo_val);
        accumulate_ab_with_psi_wide_avx2(chunk_ab_bytes, mask32, &psi, partial_ab);
        accumulate_c_packed_with_psi_wide_avx2(c_rows, &psi, partial_c_0, partial_c_1);
    }
}

/// x86 AVX2+VPCLMULQDQ direct-`c_packed` two-bank C-only fold using
/// pre-scaled `psi[k] = eq_lo * φ_8(2^k)` bit-slicing.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn accumulate_c_packed_only_wide_x86_avx2(
    c_rows: &[[u8; ELL]; 1 << N_MEDIUM],
    eq_lo_val: F128,
    partial_c_0: &mut [WideAccX2; ELL / 2],
    partial_c_1: &mut [WideAccX2; ELL / 2],
) {
    // SAFETY: cfg guarantees avx2+vpclmulqdq; fixed-size arrays match `ELL`/`N_MEDIUM`.
    unsafe {
        let psi = precompute_psi_x2(eq_lo_val);
        accumulate_c_packed_with_psi_wide_avx2(c_rows, &psi, partial_c_0, partial_c_1);
    }
}

/// x86 AVX2+VPCLMULQDQ convert-table fold for the two-bank C path.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[allow(clippy::too_many_arguments)]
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
    use core::arch::x86_64::{
        __m128i, _mm_load_si128, _mm_setzero_si128, _mm_xor_si128, _mm256_xor_si256,
    };
    assert!(n_b_med <= 1 << N_MEDIUM);
    assert!(convert.len() >= n_b_med * 256);
    debug_assert_eq!(ELL % 2, 0);
    // SAFETY: bounds checked above; fixed-size arrays cover all 2-lane ops; cfg guarantees avx2+vpclmulqdq.
    unsafe {
        let eq = f128x2_broadcast(eq_lo_val);
        let base_ptr = convert.as_ptr();
        for lane in (0..ELL).step_by(2) {
            let mut ab0 = _mm_setzero_si128();
            let mut ab1 = _mm_setzero_si128();
            let mut c0_0 = _mm_setzero_si128();
            let mut c0_1 = _mm_setzero_si128();
            let mut c1_0 = _mm_setzero_si128();
            let mut c1_1 = _mm_setzero_si128();
            for b_med in 0..n_b_med {
                let tb = base_ptr.add(b_med * 256);
                let ra = chunk_ab_bytes.get_unchecked(b_med);
                let rc = chunk_c_bytes.get_unchecked(b_med);
                let vc0 = *rc.get_unchecked(lane) as usize;
                let vc1 = *rc.get_unchecked(lane + 1) as usize;
                ab0 = _mm_xor_si128(
                    ab0,
                    _mm_load_si128(tb.add(*ra.get_unchecked(lane) as usize).cast::<__m128i>()),
                );
                ab1 = _mm_xor_si128(
                    ab1,
                    _mm_load_si128(
                        tb.add(*ra.get_unchecked(lane + 1) as usize)
                            .cast::<__m128i>(),
                    ),
                );
                c0_0 = _mm_xor_si128(c0_0, _mm_load_si128(tb.add(vc0 & 0x55).cast::<__m128i>()));
                c0_1 = _mm_xor_si128(c0_1, _mm_load_si128(tb.add(vc1 & 0x55).cast::<__m128i>()));
                c1_0 = _mm_xor_si128(c1_0, _mm_load_si128(tb.add(vc0 & 0xAA).cast::<__m128i>()));
                c1_1 = _mm_xor_si128(c1_1, _mm_load_si128(tb.add(vc1 & 0xAA).cast::<__m128i>()));
            }
            let scaled_ab = ghash_mul_x2(pack_xmm_x2(ab0, ab1), eq);
            let scaled_c_0 = ghash_mul_x2(pack_xmm_x2(c0_0, c0_1), eq);
            let scaled_c_1 = ghash_mul_x2(pack_xmm_x2(c1_0, c1_1), eq);

            let ab_ptr = partial_ab.as_mut_ptr().add(lane);
            let c0_ptr = partial_c_0.as_mut_ptr().add(lane);
            let c1_ptr = partial_c_1.as_mut_ptr().add(lane);
            f128x2_storeu(ab_ptr, _mm256_xor_si256(f128x2_loadu(ab_ptr), scaled_ab));
            f128x2_storeu(c0_ptr, _mm256_xor_si256(f128x2_loadu(c0_ptr), scaled_c_0));
            f128x2_storeu(c1_ptr, _mm256_xor_si256(f128x2_loadu(c1_ptr), scaled_c_1));
        }
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
mod avx2_convert_tests {
    use super::*;
    use crate::test_rng::Rng;

    #[test]
    fn wide_reduce_matches_scalar() {
        let mut rng = Rng::new(0xC047_E172);
        // SAFETY: test cfg guarantees avx2+vpclmulqdq.
        unsafe {
            let mut wide = [WideAccX2::zero(); ELL / 2];
            let mut ref_acc = [F128::ZERO; ELL];
            for _ in 0..17 {
                let eq_lo = rng.f128();
                let eq = f128x2_broadcast(eq_lo);
                let eq_xor = core::arch::x86_64::_mm256_xor_si256(
                    eq,
                    core::arch::x86_64::_mm256_bsrli_epi128::<8>(eq),
                );
                for lp in 0..(ELL / 2) {
                    let x0 = rng.f128();
                    let x1 = rng.f128();
                    wide_mul_acc_prexor(
                        &mut wide[lp],
                        f128x2_loadu([x0, x1].as_ptr()),
                        eq,
                        eq_xor,
                    );
                    ref_acc[2 * lp] += x0 * eq_lo;
                    ref_acc[2 * lp + 1] += x1 * eq_lo;
                }
            }
            let eq_hi = rng.f128();
            let mut dst = [F128::ZERO; ELL];
            flush_wide_x2_to_res(&mut wide, eq_hi, &mut dst);
            for i in 0..ELL {
                assert_eq!(dst[i], eq_hi * ref_acc[i], "wide reduce mismatch at lane {i}");
            }
        }
    }

    #[test]
    fn bit_sliced_convert_matches_table_reference() {
        use crate::zerocheck::univariate_skip_optimized::convert_table;
        let convert = convert_table();
        let mut rng = Rng::new(0xB175_11CE);
        for n_b_med in [1usize, 3, 7, 15, 16] {
            let mut ab_bytes = [[0u8; ELL]; 1 << N_MEDIUM];
            let mut c_packed_rows = [[0u8; ELL]; 1 << N_MEDIUM];
            let mut c_bytes = [[0u8; ELL]; 1 << N_MEDIUM];
            for b in 0..(1 << N_MEDIUM) {
                rng.fill_bytes(&mut ab_bytes[b]);
                if b < n_b_med {
                    rng.fill_bytes(&mut c_packed_rows[b]);
                    // SAFETY: test cfg guarantees avx2.
                    unsafe { bit_transpose_64bytes_avx2(&c_packed_rows[b], &mut c_bytes[b]) };
                }
            }
            let eq_lo = rng.f128();
            let eq_hi = rng.f128();
            let mut ref_ab = [F128::ZERO; ELL];
            let mut ref_c0 = [F128::ZERO; ELL];
            let mut ref_c1 = [F128::ZERO; ELL];
            for lane in 0..ELL {
                let mut sab = F128::ZERO;
                let mut sc0 = F128::ZERO;
                let mut sc1 = F128::ZERO;
                for b in 0..n_b_med {
                    let tb = b * 256;
                    sab += convert[tb + ab_bytes[b][lane] as usize];
                    let vc = c_bytes[b][lane] as usize;
                    sc0 += convert[tb + (vc & 0x55)];
                    sc1 += convert[tb + (vc & 0xAA)];
                }
                ref_ab[lane] = eq_hi * (sab * eq_lo);
                ref_c0[lane] = eq_hi * (sc0 * eq_lo);
                ref_c1[lane] = eq_hi * (sc1 * eq_lo);
            }

            let mut w_ab = [WideAccX2::zero(); ELL / 2];
            let mut w_c0 = [WideAccX2::zero(); ELL / 2];
            let mut w_c1 = [WideAccX2::zero(); ELL / 2];
            let mut got_ab = [F128::ZERO; ELL];
            let mut got_c0 = [F128::ZERO; ELL];
            let mut got_c1 = [F128::ZERO; ELL];
            // SAFETY: test cfg guarantees avx2+vpclmulqdq.
            unsafe {
                accumulate_ab_and_c_packed_wide_x86_avx2(
                    &ab_bytes,
                    &c_packed_rows,
                    n_b_med,
                    eq_lo,
                    &mut w_ab,
                    &mut w_c0,
                    &mut w_c1,
                );
                flush_wide_x2_to_res(&mut w_ab, eq_hi, &mut got_ab);
                flush_wide_x2_to_res_strided8(&mut w_c0, eq_hi, &mut got_c0);
                flush_wide_x2_to_res_strided8(&mut w_c1, eq_hi, &mut got_c1);
            }
            assert_eq!(got_ab, ref_ab, "bit-sliced AB mismatch at n_b_med={n_b_med}");
            assert_eq!(got_c0, ref_c0, "direct-C C0 mismatch at n_b_med={n_b_med}");
            assert_eq!(got_c1, ref_c1, "direct-C C1 mismatch at n_b_med={n_b_med}");

            let mut w_ab2 = [WideAccX2::zero(); ELL / 2];
            let mut got_ab2 = [F128::ZERO; ELL];
            // SAFETY: test cfg guarantees avx2+vpclmulqdq.
            unsafe {
                accumulate_convert_ab_only_wide_x86_avx2(&ab_bytes, n_b_med, eq_lo, &mut w_ab2);
                flush_wide_x2_to_res(&mut w_ab2, eq_hi, &mut got_ab2);
            }
            assert_eq!(got_ab2, ref_ab, "AB-only mismatch at n_b_med={n_b_med}");
        }
    }
}
