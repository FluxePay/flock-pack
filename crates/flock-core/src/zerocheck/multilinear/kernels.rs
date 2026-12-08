#[cfg(target_arch = "aarch64")]
pub(super) mod aarch64;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
pub(super) mod x86_64;

/// 256-bit AVX2 + VPCLMULQDQ (2-wide GF(2^128)) kernels for multilinear tail
/// fold-and-message and streaming sparse R2->4 loops on x86_64 CPUs with
/// AVX2 + VPCLMULQDQ (e.g. AMD Zen 3). Self-contained inside `kernels.rs`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq"
))]
pub(super) mod x86_64_avx2 {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_extract_epi64, _mm_load_si128, _mm_loadu_si128, _mm_set_epi64x,
        _mm_setzero_si128, _mm_xor_si128, _mm256_blend_epi32, _mm256_broadcastsi128_si256,
        _mm256_bslli_epi128, _mm256_bsrli_epi128, _mm256_castsi128_si256, _mm256_castsi256_si128,
        _mm256_clmulepi64_epi128, _mm256_extracti128_si256, _mm256_inserti128_si256,
        _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set_epi64x, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm256_xor_si256,
    };

    use crate::field::{F128, F256Unreduced};

    #[inline(always)]
    unsafe fn m128_to_f128(v: __m128i) -> F128 {
        // SAFETY: SSE4.1 is implied by AVX2 (guaranteed by module cfg).
        unsafe {
            F128 {
                lo: _mm_extract_epi64::<0>(v) as u64,
                hi: _mm_extract_epi64::<1>(v) as u64,
            }
        }
    }

    #[inline(always)]
    unsafe fn ghash_poly_x2() -> __m256i {
        // SAFETY: avx2 guaranteed by module cfg.
        unsafe { _mm256_set_epi64x(0, 0x87, 0, 0x87) }
    }

    /// Per-128-bit-lane reduction stage: `t0 + x^64 · t1 (mod p)` in each lane.
    #[inline(always)]
    unsafe fn gf2_128_reduce_x2(t0: __m256i, t1: __m256i, poly: __m256i) -> __m256i {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let shifted = _mm256_bslli_epi128::<8>(t1);
            let red = _mm256_clmulepi64_epi128::<0x01>(t1, poly);
            _mm256_xor_si256(_mm256_xor_si256(t0, shifted), red)
        }
    }

    /// Two independent reduced GF(2^128) products using Karatsuba (3 CLMUL) +
    /// 2-stage `0x87` reduction (2 CLMUL) = 5 VPCLMULQDQ total, with precomputed
    /// `y_xor = y ^ (y >> 64)` and `poly = [0x87, 0, 0x87, 0]`.
    #[inline(always)]
    unsafe fn ghash_mul_x2_prexor(
        x: __m256i,
        y: __m256i,
        y_xor: __m256i,
        poly: __m256i,
    ) -> __m256i {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let d0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
            let d2 = _mm256_clmulepi64_epi128::<0x11>(x, y);
            let x_xor = _mm256_xor_si256(x, _mm256_bsrli_epi128::<8>(x));
            let dm = _mm256_clmulepi64_epi128::<0x00>(x_xor, y_xor);
            let d2_red = _mm256_xor_si256(
                _mm256_xor_si256(d2, _mm256_bslli_epi128::<8>(d2)),
                _mm256_clmulepi64_epi128::<0x01>(d2, poly),
            );
            let t1 = _mm256_xor_si256(_mm256_xor_si256(dm, d0), d2_red);
            gf2_128_reduce_x2(d0, t1, poly)
        }
    }

    /// Two independent reduced GF(2^128) products in one `__m256i` (5 VPCLMULQDQ).
    #[inline(always)]
    pub(crate) unsafe fn ghash_mul_x2(x: __m256i, y: __m256i) -> __m256i {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let poly = ghash_poly_x2();
            let y_xor = _mm256_xor_si256(y, _mm256_bsrli_epi128::<8>(y));
            ghash_mul_x2_prexor(x, y, y_xor, poly)
        }
    }

    /// Reduce a 2-lane unreduced 256-bit polynomial `(lo, hi)` modulo
    /// `x^128 + x^7 + x^2 + x + 1` in 2 VPCLMULQDQ instructions.
    #[inline(always)]
    unsafe fn reduce_256_to_128_x2(lo: __m256i, hi: __m256i, poly: __m256i) -> __m256i {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let a = _mm256_clmulepi64_epi128::<0x01>(hi, poly);
            let hi_lo = _mm256_xor_si256(hi, _mm256_bsrli_epi128::<8>(a));
            let b = _mm256_clmulepi64_epi128::<0x00>(hi_lo, poly);
            _mm256_xor_si256(_mm256_xor_si256(lo, _mm256_bslli_epi128::<8>(a)), b)
        }
    }

    #[inline(always)]
    unsafe fn pack_m128x2(lo: __m128i, hi: __m128i) -> __m256i {
        // SAFETY: avx2 guaranteed by module cfg.
        unsafe { _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi) }
    }

    #[inline(always)]
    unsafe fn f128_to_m128(v: F128) -> __m128i {
        // SAFETY: sse2 guaranteed on x86_64.
        unsafe { _mm_set_epi64x(v.hi as i64, v.lo as i64) }
    }

    #[inline(always)]
    unsafe fn extract_unreduced_m128(lo: __m128i, hi: __m128i) -> F256Unreduced {
        // SAFETY: sse4.1 implied by avx2.
        unsafe {
            F256Unreduced {
                r0: _mm_extract_epi64::<0>(lo) as u64,
                r1: _mm_extract_epi64::<1>(lo) as u64,
                r2: _mm_extract_epi64::<0>(hi) as u64,
                r3: _mm_extract_epi64::<1>(hi) as u64,
            }
        }
    }

    /// 2-lane deferred-reduction GF(2^128) product accumulator using 2 YMM
    /// registers (`lo = {r0, r1}`, `hi = {r2, r3}` per 128-bit lane) with
    /// 3-CLMUL Karatsuba accumulation.
    #[derive(Clone, Copy)]
    pub(crate) struct WideGhashX2 {
        lo: __m256i,
        hi: __m256i,
    }

    impl WideGhashX2 {
        #[inline(always)]
        pub(crate) unsafe fn zero() -> Self {
            // SAFETY: avx2 guaranteed by module cfg.
            unsafe {
                let z = _mm256_setzero_si256();
                Self { lo: z, hi: z }
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn mul_acc_prexor(&mut self, x: __m256i, y: __m256i, y_xor: __m256i) {
            // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
            unsafe {
                let d0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
                let d2 = _mm256_clmulepi64_epi128::<0x11>(x, y);
                let x_xor = _mm256_xor_si256(x, _mm256_bsrli_epi128::<8>(x));
                let dm = _mm256_clmulepi64_epi128::<0x00>(x_xor, y_xor);
                let pm = _mm256_xor_si256(_mm256_xor_si256(dm, d0), d2);
                self.lo = _mm256_xor_si256(
                    self.lo,
                    _mm256_xor_si256(d0, _mm256_bslli_epi128::<8>(pm)),
                );
                self.hi = _mm256_xor_si256(
                    self.hi,
                    _mm256_xor_si256(d2, _mm256_bsrli_epi128::<8>(pm)),
                );
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn mul_acc(&mut self, x: __m256i, y: __m256i) {
            // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
            unsafe {
                let y_xor = _mm256_xor_si256(y, _mm256_bsrli_epi128::<8>(y));
                self.mul_acc_prexor(x, y, y_xor);
            }
        }

        /// Horizontally XOR both 128-bit lanes into one scalar `F256Unreduced`.
        #[inline(always)]
        pub(crate) unsafe fn fold(self) -> F256Unreduced {
            // SAFETY: avx2 + sse4.1 guaranteed by module cfg.
            unsafe {
                let lo = _mm_xor_si128(
                    _mm256_castsi256_si128(self.lo),
                    _mm256_extracti128_si256::<1>(self.lo),
                );
                let hi = _mm_xor_si128(
                    _mm256_castsi256_si128(self.hi),
                    _mm256_extracti128_si256::<1>(self.hi),
                );
                extract_unreduced_m128(lo, hi)
            }
        }

        /// Extract lane 0 and lane 1 separately as `(lane0, lane1)`.
        #[inline(always)]
        pub(crate) unsafe fn fold_lanes(self) -> (F256Unreduced, F256Unreduced) {
            // SAFETY: avx2 + sse4.1 guaranteed by module cfg.
            unsafe {
                let l0 = extract_unreduced_m128(
                    _mm256_castsi256_si128(self.lo),
                    _mm256_castsi256_si128(self.hi),
                );
                let l1 = extract_unreduced_m128(
                    _mm256_extracti128_si256::<1>(self.lo),
                    _mm256_extracti128_si256::<1>(self.hi),
                );
                (l0, l1)
            }
        }
    }

    /// Fold two adjacent input pairs `[x00, x01, x10, x11]` at `r` (with
    /// hoisted `r_xor` and `poly`) into `[x0, x1]` directly in output lane order.
    #[inline(always)]
    unsafe fn fold_x2_prexor(
        src: *const F128,
        r: __m256i,
        r_xor: __m256i,
        poly: __m256i,
    ) -> __m256i {
        // SAFETY: caller supplies 4 readable F128 values at src.
        unsafe {
            let v0 = _mm256_loadu_si256(src.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(2).cast::<__m256i>());
            let even = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let odd = _mm256_permute2x128_si256::<0x31>(v0, v1);
            _mm256_xor_si256(
                even,
                ghash_mul_x2_prexor(_mm256_xor_si256(even, odd), r, r_xor, poly),
            )
        }
    }

    /// 2-wide AVX2+VPCLMULQDQ fused fold plus unreduced message accumulation
    /// over a contiguous run of `n_pairs = eq_lo.len()` output pairs.
    ///
    /// Reads `4 * n_pairs` elements from `a_in`/`b_in`, writes `2 * n_pairs`
    /// folded elements to `a_out`/`b_out`, and returns unreduced `(p1, pinf)`.
    /// Serves both the sparse tail's contiguous runs and the dense fused tail.
    ///
    /// # Safety
    /// Lengths must satisfy `a_in.len() == 4 * eq_lo.len()`,
    /// `b_in.len() == 4 * eq_lo.len()`, `a_out.len() == 2 * eq_lo.len()`,
    /// `b_out.len() == 2 * eq_lo.len()`.
    pub(crate) unsafe fn fold_and_message_contig_avx2(
        a_in: &[F128],
        b_in: &[F128],
        a_out: &mut [F128],
        b_out: &mut [F128],
        r_fold: F128,
        eq_lo: &[F128],
    ) -> (F256Unreduced, F256Unreduced) {
        let n_pairs = eq_lo.len();
        debug_assert_eq!(a_in.len(), 4 * n_pairs);
        debug_assert_eq!(b_in.len(), 4 * n_pairs);
        debug_assert_eq!(a_out.len(), 2 * n_pairs);
        debug_assert_eq!(b_out.len(), 2 * n_pairs);

        // SAFETY: length invariants bound every load/store; cfg guarantees AVX2+VPCLMULQDQ.
        unsafe {
            let poly = ghash_poly_x2();
            let r = _mm256_broadcastsi128_si256(f128_to_m128(r_fold));
            let r_xor = _mm256_xor_si256(r, _mm256_bsrli_epi128::<8>(r));
            let mut p1_wide = WideGhashX2::zero();
            let mut pinf_wide = WideGhashX2::zero();
            let mut i = 0usize;

            while i + 2 <= n_pairs {
                let in_off = 4 * i;
                let out_off = 2 * i;
                let a_lo = fold_x2_prexor(a_in.as_ptr().add(in_off), r, r_xor, poly);
                let a_hi = fold_x2_prexor(a_in.as_ptr().add(in_off + 4), r, r_xor, poly);
                let b_lo = fold_x2_prexor(b_in.as_ptr().add(in_off), r, r_xor, poly);
                let b_hi = fold_x2_prexor(b_in.as_ptr().add(in_off + 4), r, r_xor, poly);

                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off).cast::<__m256i>(), a_lo);
                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off + 2).cast::<__m256i>(), a_hi);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off).cast::<__m256i>(), b_lo);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off + 2).cast::<__m256i>(), b_hi);

                let a0 = _mm256_permute2x128_si256::<0x20>(a_lo, a_hi);
                let a1 = _mm256_permute2x128_si256::<0x31>(a_lo, a_hi);
                let b0 = _mm256_permute2x128_si256::<0x20>(b_lo, b_hi);
                let b1 = _mm256_permute2x128_si256::<0x31>(b_lo, b_hi);

                let g1 = ghash_mul_x2(a1, b1);
                let g_inf = ghash_mul_x2(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
                let eq = _mm256_loadu_si256(eq_lo.as_ptr().add(i).cast::<__m256i>());
                let eq_xor = _mm256_xor_si256(eq, _mm256_bsrli_epi128::<8>(eq));
                p1_wide.mul_acc_prexor(g1, eq, eq_xor);
                pinf_wide.mul_acc_prexor(g_inf, eq, eq_xor);
                i += 2;
            }

            let mut p1_acc = p1_wide.fold();
            let mut pinf_acc = pinf_wide.fold();

            if i < n_pairs {
                let in_off = 4 * i;
                let out_off = 2 * i;
                let a_pair = fold_x2_prexor(a_in.as_ptr().add(in_off), r, r_xor, poly);
                let b_pair = fold_x2_prexor(b_in.as_ptr().add(in_off), r, r_xor, poly);
                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off).cast::<__m256i>(), a_pair);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off).cast::<__m256i>(), b_pair);
                let a0 = a_out[out_off];
                let a1 = a_out[out_off + 1];
                let b0 = b_out[out_off];
                let b1 = b_out[out_off + 1];
                let eq_l = eq_lo[i];
                p1_acc ^= eq_l.mul_unreduced(a1 * b1);
                pinf_acc ^= eq_l.mul_unreduced((a0 + a1) * (b0 + b1));
            }

            (p1_acc, pinf_acc)
        }
    }

    /// Dense fused fold plus next-round message for one worker chunk on
    /// AVX2 + VPCLMULQDQ.
    ///
    /// # Safety
    /// Input/output lengths must satisfy `a_in.len() == 2 * a_out.len()`,
    /// `b_in.len() == 2 * b_out.len()`, `a_out.len() == 2 * eq_lo.len()`.
    #[cfg(not(target_feature = "avx512f"))]
    pub(crate) unsafe fn fold_and_message_x86_avx2(
        a_in: &[F128],
        b_in: &[F128],
        a_out: &mut [F128],
        b_out: &mut [F128],
        r_fold: F128,
        eq_lo: &[F128],
    ) -> (F128, F128) {
        // SAFETY: length contract matches `fold_and_message_contig_avx2`.
        let (p1, pinf) =
            unsafe { fold_and_message_contig_avx2(a_in, b_in, a_out, b_out, r_fold, eq_lo) };
        (p1.reduce(), pinf.reduce())
    }

    /// 8-byte row fold from a register word into a 128-bit XMM register using a
    /// balanced XOR tree for load-level parallelism.
    #[inline(always)]
    unsafe fn fold_row_word_m128(table_ptr: *const F128, w: u64) -> __m128i {
        // SAFETY: caller guarantees table (8 * 256 F128).
        unsafe {
            let l0 = _mm_load_si128(table_ptr.add((w & 0xff) as usize).cast::<__m128i>());
            let l1 = _mm_load_si128(
                table_ptr
                    .add(256 + ((w >> 8) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let l2 = _mm_load_si128(
                table_ptr
                    .add(512 + ((w >> 16) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let l3 = _mm_load_si128(
                table_ptr
                    .add(768 + ((w >> 24) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let l4 = _mm_load_si128(
                table_ptr
                    .add(1024 + ((w >> 32) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let l5 = _mm_load_si128(
                table_ptr
                    .add(1280 + ((w >> 40) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let l6 = _mm_load_si128(
                table_ptr
                    .add(1536 + ((w >> 48) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let l7 = _mm_load_si128(
                table_ptr
                    .add(1792 + ((w >> 56) & 0xff) as usize)
                    .cast::<__m128i>(),
            );
            let a01 = _mm_xor_si128(l0, l1);
            let a23 = _mm_xor_si128(l2, l3);
            let a45 = _mm_xor_si128(l4, l5);
            let a67 = _mm_xor_si128(l6, l7);
            _mm_xor_si128(_mm_xor_si128(a01, a23), _mm_xor_si128(a45, a67))
        }
    }

    #[inline(always)]
    unsafe fn fold_row_lut8_m128(table_ptr: *const F128, row_ptr: *const u8) -> __m128i {
        // SAFETY: caller guarantees table (8 * 256 F128) and row (8 bytes).
        unsafe {
            let w = u64::from_le((row_ptr as *const u64).read_unaligned());
            fold_row_word_m128(table_ptr, w)
        }
    }

    /// Accumulate one group's `(a01, b01, a23, b23)` weighted by `wt` into the
    /// four parity-split `WideGhashX2` accumulators using Karatsuba (22 CLMULs).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn round23_accum_group(
        a01: __m256i,
        b01: __m256i,
        a23: __m256i,
        b23: __m256i,
        wt: __m128i,
        poly: __m256i,
        acc_p1: &mut WideGhashX2,
        acc_pinf: &mut WideGhashX2,
        acc_w12: &mut WideGhashX2,
        acc_w03: &mut WideGhashX2,
    ) {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let wt2 = _mm256_broadcastsi128_si256(wt);
            let wt2_xor = _mm256_xor_si256(wt2, _mm256_bsrli_epi128::<8>(wt2));
            let a01w = ghash_mul_x2_prexor(a01, wt2, wt2_xor, poly);
            let a23w = ghash_mul_x2_prexor(a23, wt2, wt2_xor, poly);

            let a_02w = _mm256_permute2x128_si256::<0x20>(a01w, a23w);
            let a_13w = _mm256_permute2x128_si256::<0x31>(a01w, a23w);
            let b_02 = _mm256_permute2x128_si256::<0x20>(b01, b23);
            let b_13 = _mm256_permute2x128_si256::<0x31>(b01, b23);

            // (p1_even = a1w*b1, p1_odd = a3w*b3)
            acc_p1.mul_acc(a_13w, b_13);
            // (pinf_even = (a0w+a1w)*(b0+b1), pinf_odd = (a2w+a3w)*(b2+b3))
            acc_pinf.mul_acc(_mm256_xor_si256(a_02w, a_13w), _mm256_xor_si256(b_02, b_13));

            // (W_e = (a0w+a2w)*(b0+b2), W_o = (a1w+a3w)*(b1+b3))
            let e_o_aw = _mm256_xor_si256(a01w, a23w);
            let e_o_b = _mm256_xor_si256(b01, b23);
            acc_w12.mul_acc(e_o_aw, e_o_b);

            // (W_a2b2 = a2w*b2, W_eo = (e_aw+o_aw)*(e_b+o_b))
            let eo_sum_aw = _mm256_xor_si256(
                e_o_aw,
                _mm256_permute2x128_si256::<0x01>(e_o_aw, e_o_aw),
            );
            let eo_sum_b =
                _mm256_xor_si256(e_o_b, _mm256_permute2x128_si256::<0x01>(e_o_b, e_o_b));
            let w03_a = _mm256_blend_epi32::<0xF0>(a23w, eo_sum_aw);
            let w03_b = _mm256_blend_epi32::<0xF0>(b23, eo_sum_b);
            acc_w03.mul_acc(w03_a, w03_b);
        }
    }

    #[inline(always)]
    unsafe fn finish_round23_accs(
        acc_p1: WideGhashX2,
        acc_pinf: WideGhashX2,
        acc_w12: WideGhashX2,
        acc_w03: WideGhashX2,
    ) -> [F128; 8] {
        // SAFETY: avx2 + sse4.1 guaranteed by module cfg.
        unsafe {
            let (p1_even, p1_odd) = acc_p1.fold_lanes();
            let (pinf_even, pinf_odd) = acc_pinf.fold_lanes();
            let (w1, w2) = acc_w12.fold_lanes();
            let (w0, w3) = acc_w03.fold_lanes();

            [
                p1_even.reduce(),
                pinf_even.reduce(),
                p1_odd.reduce(),
                pinf_odd.reduce(),
                w0.reduce(),
                w1.reduce(),
                w2.reduce(),
                w3.reduce(),
            ]
        }
    }

    /// Accumulate a small L1-hot tile of `(a_buf, b_buf)` (`4 * n_quads` elements
    /// each) weighted by `eq_lo[2*u + 1]` into the four `WideGhashX2`
    /// accumulators. Kept out-of-line so the message loop gets all 16 YMM
    /// registers without colliding with the LUT-fold or 4->1-fold loop's state.
    #[inline(never)]
    unsafe fn accum_round23_f128_tile_avx2(
        a_ptr: *const F128,
        b_ptr: *const F128,
        eq_lo_ptr: *const F128,
        n_quads: usize,
        accs: &mut [WideGhashX2; 4],
    ) {
        // SAFETY: caller guarantees `4 * n_quads` elements at `a_ptr`/`b_ptr`
        // and `2 * n_quads` elements at `eq_lo_ptr`; cfg guarantees AVX2+VPCLMULQDQ.
        unsafe {
            let poly = ghash_poly_x2();
            let mut acc_p1 = accs[0];
            let mut acc_pinf = accs[1];
            let mut acc_w12 = accs[2];
            let mut acc_w03 = accs[3];

            for u in 0..n_quads {
                let off = 4 * u;
                let a01 = _mm256_loadu_si256(a_ptr.add(off).cast::<__m256i>());
                let a23 = _mm256_loadu_si256(a_ptr.add(off + 2).cast::<__m256i>());
                let b01 = _mm256_loadu_si256(b_ptr.add(off).cast::<__m256i>());
                let b23 = _mm256_loadu_si256(b_ptr.add(off + 2).cast::<__m256i>());
                let wt = _mm_loadu_si128(eq_lo_ptr.add(2 * u + 1).cast::<__m128i>());
                round23_accum_group(
                    a01,
                    b01,
                    a23,
                    b23,
                    wt,
                    poly,
                    &mut acc_p1,
                    &mut acc_pinf,
                    &mut acc_w12,
                    &mut acc_w03,
                );
            }

            accs[0] = acc_p1;
            accs[1] = acc_pinf;
            accs[2] = acc_w12;
            accs[3] = acc_w03;
        }
    }

    /// Branchless interior Pass-1 chunk for streaming sparse R2->4 when every
    /// group in `[pair_idx_base, pair_idx_base + 2*n_groups)` is live.
    /// Includes exact all-zero, all-ones, and constant-`b` group shortcuts.
    ///
    /// # Safety
    /// `table_ptr` must point to `8 * 256` `F128` entries; `a_packed`/`b_packed`
    /// must cover `[2*pair_idx_base*8, 2*(pair_idx_base+2*n_groups)*8)`;
    /// `eq_lo` must have length `>= 2 * n_groups`.
    pub(crate) unsafe fn round23_msgs_all_live_avx2(
        a_packed: &[u8],
        b_packed: &[u8],
        table_ptr: *const F128,
        eq_lo: &[F128],
        n_groups: usize,
        pair_idx_base: usize,
    ) -> [F128; 8] {
        debug_assert!(pair_idx_base.is_multiple_of(2));
        debug_assert!(eq_lo.len() >= 2 * n_groups);

        // SAFETY: caller guarantees packed, table, and eq_lo bounds; cfg guarantees AVX2+VPCLMULQDQ.
        unsafe {
            let a_pkt = a_packed.as_ptr();
            let b_pkt = b_packed.as_ptr();
            let poly = ghash_poly_x2();
            let zero_x = _mm_setzero_si128();
            let b_ones = fold_row_word_m128(table_ptr, u64::MAX);
            let b_ones_f = m128_to_f128(b_ones);
            let ones_is_one = b_ones_f == F128::ONE;

            let mut acc_p1 = WideGhashX2::zero();
            let mut acc_pinf = WideGhashX2::zero();
            let mut acc_w12 = WideGhashX2::zero();
            let mut acc_w03 = WideGhashX2::zero();

            for u in 0..n_groups {
                let byte_base = (pair_idx_base + 2 * u) * 16;
                let bp = b_pkt.add(byte_base);
                let b0w = u64::from_le((bp as *const u64).read_unaligned());
                let b1w = u64::from_le((bp.add(8) as *const u64).read_unaligned());
                let b2w = u64::from_le((bp.add(16) as *const u64).read_unaligned());
                let b3w = u64::from_le((bp.add(24) as *const u64).read_unaligned());
                if (b0w | b1w | b2w | b3w) == 0 {
                    continue;
                }

                let ap = a_pkt.add(byte_base);
                let a0w = u64::from_le((ap as *const u64).read_unaligned());
                let a1w = u64::from_le((ap.add(8) as *const u64).read_unaligned());
                let a2w = u64::from_le((ap.add(16) as *const u64).read_unaligned());
                let a3w = u64::from_le((ap.add(24) as *const u64).read_unaligned());
                if (a0w | a1w | a2w | a3w) == 0 {
                    continue;
                }

                let wt = _mm_loadu_si128(eq_lo.as_ptr().add(2 * u + 1).cast::<__m128i>());
                if ((b0w ^ b1w) | (b2w ^ b3w) | (b0w ^ b2w)) == 0 {
                    // Constant b across all 4 rows: pinf_even, pinf_odd, W_e, W_o, W_eo are
                    // identically zero; only (a1, a3)*(b*wt) and (a2, 0)*(b*wt) survive.
                    let a1 = fold_row_word_m128(table_ptr, a1w);
                    let a2 = fold_row_word_m128(table_ptr, a2w);
                    let a3 = fold_row_word_m128(table_ptr, a3w);
                    let wt2 = _mm256_broadcastsi128_si256(wt);
                    let bwt2 = if b0w == u64::MAX && ones_is_one {
                        wt2
                    } else {
                        let bc = if b0w == u64::MAX {
                            b_ones
                        } else {
                            fold_row_word_m128(table_ptr, b0w)
                        };
                        let bc2 = _mm256_broadcastsi128_si256(bc);
                        let wt2_xor = _mm256_xor_si256(wt2, _mm256_bsrli_epi128::<8>(wt2));
                        ghash_mul_x2_prexor(bc2, wt2, wt2_xor, poly)
                    };
                    let bwt2_xor = _mm256_xor_si256(bwt2, _mm256_bsrli_epi128::<8>(bwt2));
                    acc_p1.mul_acc_prexor(pack_m128x2(a1, a3), bwt2, bwt2_xor);
                    acc_w03.mul_acc_prexor(pack_m128x2(a2, zero_x), bwt2, bwt2_xor);
                    continue;
                }

                let a0 = fold_row_word_m128(table_ptr, a0w);
                let a1 = fold_row_word_m128(table_ptr, a1w);
                let a2 = fold_row_word_m128(table_ptr, a2w);
                let a3 = fold_row_word_m128(table_ptr, a3w);
                let b0 = fold_row_word_m128(table_ptr, b0w);
                let b1 = fold_row_word_m128(table_ptr, b1w);
                let b2 = fold_row_word_m128(table_ptr, b2w);
                let b3 = fold_row_word_m128(table_ptr, b3w);

                round23_accum_group(
                    pack_m128x2(a0, a1),
                    pack_m128x2(b0, b1),
                    pack_m128x2(a2, a3),
                    pack_m128x2(b2, b3),
                    wt,
                    poly,
                    &mut acc_p1,
                    &mut acc_pinf,
                    &mut acc_w12,
                    &mut acc_w03,
                );
            }

            finish_round23_accs(acc_p1, acc_pinf, acc_w12, acc_w03)
        }
    }

    /// 2-wide AVX2+VPCLMULQDQ Pass-1 chunk for streaming sparse R2->4 with
    /// per-pair liveness predicate (handles boundary groups and tests).
    ///
    /// # Safety
    /// `table_ptr` must point to `8 * 256` `F128` entries; `a_packed`/`b_packed`
    /// must cover all live pairs in `[pair_idx_base, pair_idx_base + 2*n_groups)`;
    /// `eq_lo` must have length `>= 2 * n_groups`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn round23_msgs_chunk_avx2<L: Fn(usize) -> bool>(
        a_packed: &[u8],
        b_packed: &[u8],
        table_ptr: *const F128,
        eq_lo: &[F128],
        n_groups: usize,
        pair_idx_base: usize,
        live: &L,
    ) -> [F128; 8] {
        debug_assert!(pair_idx_base.is_multiple_of(2));
        debug_assert!(eq_lo.len() >= 2 * n_groups);

        // SAFETY: caller guarantees packed, table, and eq_lo bounds; cfg guarantees AVX2+VPCLMULQDQ.
        unsafe {
            let a_pkt = a_packed.as_ptr();
            let b_pkt = b_packed.as_ptr();
            let poly = ghash_poly_x2();
            let zero2 = _mm256_setzero_si256();
            let mut acc_p1 = WideGhashX2::zero();
            let mut acc_pinf = WideGhashX2::zero();
            let mut acc_w12 = WideGhashX2::zero();
            let mut acc_w03 = WideGhashX2::zero();

            for u in 0..n_groups {
                let pe = 2 * u;
                let po = pe + 1;
                let even_ok = live(pair_idx_base + pe);
                let odd_ok = live(pair_idx_base + po);
                if !even_ok && !odd_ok {
                    continue;
                }

                let (a01, b01) = if even_ok {
                    let x0g = 2 * (pair_idx_base + pe);
                    let a0 = fold_row_lut8_m128(table_ptr, a_pkt.add(x0g * 8));
                    let a1 = fold_row_lut8_m128(table_ptr, a_pkt.add((x0g + 1) * 8));
                    let b0 = fold_row_lut8_m128(table_ptr, b_pkt.add(x0g * 8));
                    let b1 = fold_row_lut8_m128(table_ptr, b_pkt.add((x0g + 1) * 8));
                    (pack_m128x2(a0, a1), pack_m128x2(b0, b1))
                } else {
                    (zero2, zero2)
                };

                let (a23, b23) = if odd_ok {
                    let x0g = 2 * (pair_idx_base + po);
                    let a2 = fold_row_lut8_m128(table_ptr, a_pkt.add(x0g * 8));
                    let a3 = fold_row_lut8_m128(table_ptr, a_pkt.add((x0g + 1) * 8));
                    let b2 = fold_row_lut8_m128(table_ptr, b_pkt.add(x0g * 8));
                    let b3 = fold_row_lut8_m128(table_ptr, b_pkt.add((x0g + 1) * 8));
                    (pack_m128x2(a2, a3), pack_m128x2(b2, b3))
                } else {
                    (zero2, zero2)
                };

                let wt = _mm_loadu_si128(eq_lo.as_ptr().add(po).cast::<__m128i>());
                round23_accum_group(
                    a01,
                    b01,
                    a23,
                    b23,
                    wt,
                    poly,
                    &mut acc_p1,
                    &mut acc_pinf,
                    &mut acc_w12,
                    &mut acc_w03,
                );
            }

            finish_round23_accs(acc_p1, acc_pinf, acc_w12, acc_w03)
        }
    }

    /// Fold one 4-row group (32 bytes of `a`, 32 bytes of `b`) using ONLY the
    /// single 32 KiB base `UniSkipFoldTable` and F2-linear row deltas
    /// `f0 + λ1·fold(w1⊕w0) + λ2·fold(w2⊕w0) + λ3·fold(w3⊕w0)` in 11 VPCLMULQDQ
    /// (keeping only `f0` and `acc` live — 14 YMM total, zero spills).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn fold_group4_1tab_m256(
        table_ptr: *const F128,
        a_grp: *const u8,
        b_grp: *const u8,
        b_ones: __m128i,
        l1: __m256i,
        l1_xor: __m256i,
        l2: __m256i,
        l2_xor: __m256i,
        l3: __m256i,
        l3_xor: __m256i,
        poly: __m256i,
    ) -> (__m128i, __m128i) {
        // SAFETY: caller guarantees table (8*256 F128) and 32-byte group bounds.
        unsafe {
            let zero_x = _mm_setzero_si128();
            let a0w = u64::from_le((a_grp as *const u64).read_unaligned());
            let a1w = u64::from_le((a_grp.add(8) as *const u64).read_unaligned());
            let a2w = u64::from_le((a_grp.add(16) as *const u64).read_unaligned());
            let a3w = u64::from_le((a_grp.add(24) as *const u64).read_unaligned());
            let ad1 = a1w ^ a0w;
            let ad2 = a2w ^ a0w;
            let ad3 = a3w ^ a0w;

            let b0w = u64::from_le((b_grp as *const u64).read_unaligned());
            let b1w = u64::from_le((b_grp.add(8) as *const u64).read_unaligned());
            let b2w = u64::from_le((b_grp.add(16) as *const u64).read_unaligned());
            let b3w = u64::from_le((b_grp.add(24) as *const u64).read_unaligned());
            let bd1 = b1w ^ b0w;
            let bd2 = b2w ^ b0w;
            let bd3 = b3w ^ b0w;

            let a_const = (ad1 | ad2 | ad3) == 0;
            let b_const = (bd1 | bd2 | bd3) == 0;
            if a_const && b_const {
                let a0 = if a0w == 0 {
                    zero_x
                } else {
                    fold_row_word_m128(table_ptr, a0w)
                };
                let b0 = if b0w == 0 {
                    zero_x
                } else if b0w == u64::MAX {
                    b_ones
                } else {
                    fold_row_word_m128(table_ptr, b0w)
                };
                return (a0, b0);
            }

            let a0 = fold_row_word_m128(table_ptr, a0w);
            let b0 = if b0w == u64::MAX {
                b_ones
            } else {
                fold_row_word_m128(table_ptr, b0w)
            };
            let f0 = pack_m128x2(a0, b0);

            let mut acc = WideGhashX2::zero();
            if b_const {
                acc.mul_acc_prexor(pack_m128x2(fold_row_word_m128(table_ptr, ad1), zero_x), l1, l1_xor);
                acc.mul_acc_prexor(pack_m128x2(fold_row_word_m128(table_ptr, ad2), zero_x), l2, l2_xor);
                acc.mul_acc_prexor(pack_m128x2(fold_row_word_m128(table_ptr, ad3), zero_x), l3, l3_xor);
            } else if a_const {
                acc.mul_acc_prexor(pack_m128x2(zero_x, fold_row_word_m128(table_ptr, bd1)), l1, l1_xor);
                acc.mul_acc_prexor(pack_m128x2(zero_x, fold_row_word_m128(table_ptr, bd2)), l2, l2_xor);
                acc.mul_acc_prexor(pack_m128x2(zero_x, fold_row_word_m128(table_ptr, bd3)), l3, l3_xor);
            } else {
                acc.mul_acc_prexor(
                    pack_m128x2(
                        fold_row_word_m128(table_ptr, ad1),
                        fold_row_word_m128(table_ptr, bd1),
                    ),
                    l1,
                    l1_xor,
                );
                acc.mul_acc_prexor(
                    pack_m128x2(
                        fold_row_word_m128(table_ptr, ad2),
                        fold_row_word_m128(table_ptr, bd2),
                    ),
                    l2,
                    l2_xor,
                );
                acc.mul_acc_prexor(
                    pack_m128x2(
                        fold_row_word_m128(table_ptr, ad3),
                        fold_row_word_m128(table_ptr, bd3),
                    ),
                    l3,
                    l3_xor,
                );
            }
            let combined = _mm256_xor_si256(f0, reduce_256_to_128_x2(acc.lo, acc.hi, poly));
            (
                _mm256_castsi256_si128(combined),
                _mm256_extracti128_si256::<1>(combined),
            )
        }
    }

    /// Out-of-line Pass-2 fold sweep for a small L1-hot tile of `n_pairs`
    /// quarter-element pairs (`2 * n_pairs` outputs written to `a_out`/`b_out`).
    /// Separated from message accumulation so all 16 YMM registers stay
    /// available (no spilling), and pairs two constant-`b` groups into one
    /// 2-wide `WideGhashX2` fold (11 CLMULs for two groups instead of 22).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn fold_packed_pairs_1tab_tile_avx2(
        table_ptr: *const F128,
        lambda1: F128,
        lambda2: F128,
        lambda3: F128,
        a_pkt: *const u8,
        b_pkt: *const u8,
        n_pairs: usize,
        a_out: *mut F128,
        b_out: *mut F128,
    ) {
        // SAFETY: caller guarantees `64 * n_pairs` readable bytes at `a_pkt`/`b_pkt`
        // and `2 * n_pairs` writable `F128`s at `a_out`/`b_out`.
        unsafe {
            let poly = ghash_poly_x2();
            let zero_x = _mm_setzero_si128();
            let b_ones = fold_row_word_m128(table_ptr, u64::MAX);
            let l1 = _mm256_broadcastsi128_si256(f128_to_m128(lambda1));
            let l2 = _mm256_broadcastsi128_si256(f128_to_m128(lambda2));
            let l3 = _mm256_broadcastsi128_si256(f128_to_m128(lambda3));
            let l1_xor = _mm256_xor_si256(l1, _mm256_bsrli_epi128::<8>(l1));
            let l2_xor = _mm256_xor_si256(l2, _mm256_bsrli_epi128::<8>(l2));
            let l3_xor = _mm256_xor_si256(l3, _mm256_bsrli_epi128::<8>(l3));

            for p in 0..n_pairs {
                let bp = b_pkt.add(p * 64);
                let ap = a_pkt.add(p * 64);
                let b00 = u64::from_le((bp as *const u64).read_unaligned());
                let b01 = u64::from_le((bp.add(8) as *const u64).read_unaligned());
                let b02 = u64::from_le((bp.add(16) as *const u64).read_unaligned());
                let b03 = u64::from_le((bp.add(24) as *const u64).read_unaligned());
                let b10 = u64::from_le((bp.add(32) as *const u64).read_unaligned());
                let b11 = u64::from_le((bp.add(40) as *const u64).read_unaligned());
                let b12 = u64::from_le((bp.add(48) as *const u64).read_unaligned());
                let b13 = u64::from_le((bp.add(56) as *const u64).read_unaligned());

                let b_both_const = (((b01 ^ b00) | (b02 ^ b00) | (b03 ^ b00))
                    | ((b11 ^ b10) | (b12 ^ b10) | (b13 ^ b10)))
                    == 0;
                if b_both_const {
                    let b_lo = if b00 == 0 {
                        zero_x
                    } else if b00 == u64::MAX {
                        b_ones
                    } else {
                        fold_row_word_m128(table_ptr, b00)
                    };
                    let b_hi = if b10 == b00 {
                        b_lo
                    } else if b10 == 0 {
                        zero_x
                    } else if b10 == u64::MAX {
                        b_ones
                    } else {
                        fold_row_word_m128(table_ptr, b10)
                    };
                    _mm256_storeu_si256(
                        b_out.add(2 * p).cast::<__m256i>(),
                        pack_m128x2(b_lo, b_hi),
                    );

                    let a00 = u64::from_le((ap as *const u64).read_unaligned());
                    let a01 = u64::from_le((ap.add(8) as *const u64).read_unaligned());
                    let a02 = u64::from_le((ap.add(16) as *const u64).read_unaligned());
                    let a03 = u64::from_le((ap.add(24) as *const u64).read_unaligned());
                    let a10 = u64::from_le((ap.add(32) as *const u64).read_unaligned());
                    let a11 = u64::from_le((ap.add(40) as *const u64).read_unaligned());
                    let a12 = u64::from_le((ap.add(48) as *const u64).read_unaligned());
                    let a13 = u64::from_le((ap.add(56) as *const u64).read_unaligned());
                    let a0_f0 = if a00 == 0 {
                        zero_x
                    } else {
                        fold_row_word_m128(table_ptr, a00)
                    };
                    let a1_f0 = if a10 == 0 {
                        zero_x
                    } else {
                        fold_row_word_m128(table_ptr, a10)
                    };
                    let f0 = pack_m128x2(a0_f0, a1_f0);
                    let ad01 = a01 ^ a00;
                    let ad02 = a02 ^ a00;
                    let ad03 = a03 ^ a00;
                    let ad11 = a11 ^ a10;
                    let ad12 = a12 ^ a10;
                    let ad13 = a13 ^ a10;
                    let out_a = if (ad01 | ad02 | ad03 | ad11 | ad12 | ad13) == 0 {
                        f0
                    } else {
                        let mut acc = WideGhashX2::zero();
                        acc.mul_acc_prexor(
                            pack_m128x2(
                                fold_row_word_m128(table_ptr, ad01),
                                fold_row_word_m128(table_ptr, ad11),
                            ),
                            l1,
                            l1_xor,
                        );
                        acc.mul_acc_prexor(
                            pack_m128x2(
                                fold_row_word_m128(table_ptr, ad02),
                                fold_row_word_m128(table_ptr, ad12),
                            ),
                            l2,
                            l2_xor,
                        );
                        acc.mul_acc_prexor(
                            pack_m128x2(
                                fold_row_word_m128(table_ptr, ad03),
                                fold_row_word_m128(table_ptr, ad13),
                            ),
                            l3,
                            l3_xor,
                        );
                        _mm256_xor_si256(f0, reduce_256_to_128_x2(acc.lo, acc.hi, poly))
                    };
                    _mm256_storeu_si256(a_out.add(2 * p).cast::<__m256i>(), out_a);
                    continue;
                }

                let (a0, b0) = fold_group4_1tab_m256(
                    table_ptr, ap, bp, b_ones, l1, l1_xor, l2, l2_xor, l3, l3_xor, poly,
                );
                let (a1, b1) = fold_group4_1tab_m256(
                    table_ptr,
                    ap.add(32),
                    bp.add(32),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                _mm256_storeu_si256(a_out.add(2 * p).cast::<__m256i>(), pack_m128x2(a0, a1));
                _mm256_storeu_si256(b_out.add(2 * p).cast::<__m256i>(), pack_m128x2(b0, b1));
            }
        }
    }

    /// 2-wide L1-tiled AVX2+VPCLMULQDQ Pass-2 contiguous `all_live` run emitting
    /// both Round 4's message and Round 5's deferred quadratic (`[F128; 8]`
    /// parity aggregates) while folding 16 packed rows per quad into 4 quarter-
    /// level `(a_out, b_out)` elements using only the 32 KiB base table.
    ///
    /// # Safety
    /// `table_ptr` points to `8 * 256` `F128` entries; `a_pkt`/`b_pkt` cover
    /// bytes `[128 * q_start, 128 * q_end)`; `a_out`/`b_out` have length
    /// `4 * (q_end - q_start)`; `eq_lo` has length `>= 2 * (q_end - q_start)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn fold2_packed_all_live_round45_1tab_avx2(
        table_ptr: *const F128,
        lambda1: F128,
        lambda2: F128,
        lambda3: F128,
        a_pkt: *const u8,
        b_pkt: *const u8,
        q_start: usize,
        q_end: usize,
        a_out: &mut [F128],
        b_out: &mut [F128],
        eq_lo: &[F128],
    ) -> [F128; 8] {
        let n_quads = q_end - q_start;
        debug_assert_eq!(a_out.len(), 4 * n_quads);
        debug_assert_eq!(b_out.len(), 4 * n_quads);
        debug_assert!(eq_lo.len() >= 2 * n_quads);

        // 8 quads = 32 F128 outputs = 512 B per array (1 KiB total, L1D-hot
        // without evicting the 32 KiB fold LUT).
        const TILE_QUADS: usize = 8;
        // SAFETY: caller guarantees LUT, packed, output, and eq_lo bounds.
        unsafe {
            let mut accs = [WideGhashX2::zero(); 4];
            let mut q = 0usize;
            while q < n_quads {
                let take = (n_quads - q).min(TILE_QUADS);
                let byte_off = (q_start + q) * 128;
                let out_off = 4 * q;
                fold_packed_pairs_1tab_tile_avx2(
                    table_ptr,
                    lambda1,
                    lambda2,
                    lambda3,
                    a_pkt.add(byte_off),
                    b_pkt.add(byte_off),
                    2 * take,
                    a_out.as_mut_ptr().add(out_off),
                    b_out.as_mut_ptr().add(out_off),
                );
                accum_round23_f128_tile_avx2(
                    a_out.as_ptr().add(out_off),
                    b_out.as_ptr().add(out_off),
                    eq_lo.as_ptr().add(2 * q),
                    take,
                    &mut accs,
                );
                q += take;
            }
            finish_round23_accs(accs[0], accs[1], accs[2], accs[3])
        }
    }

    /// Out-of-line 4->1 `F128` fold over `n_out_pairs` output pairs (`2 * n_out_pairs`
    /// outputs from `8 * n_out_pairs` inputs) using 11 VPCLMULQDQ per 2 outputs
    /// (`f0 + λ1·(f1+f0) + λ2·(f2+f0) + λ3·(f3+f0)`), zero YMM spills.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn fold4_f128_slice_avx2(
        src: *const F128,
        dst: *mut F128,
        n_out_pairs: usize,
        l1: __m256i,
        l1_xor: __m256i,
        l2: __m256i,
        l2_xor: __m256i,
        l3: __m256i,
        l3_xor: __m256i,
        poly: __m256i,
    ) {
        // SAFETY: caller guarantees `8 * n_out_pairs` readable inputs at `src`
        // and `2 * n_out_pairs` writable outputs at `dst`.
        unsafe {
            for k in 0..n_out_pairs {
                let ip = src.add(8 * k);
                let v0 = _mm256_loadu_si256(ip.cast::<__m256i>());
                let v1 = _mm256_loadu_si256(ip.add(2).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(ip.add(4).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(ip.add(6).cast::<__m256i>());

                let f0 = _mm256_permute2x128_si256::<0x20>(v0, v2);
                let f1 = _mm256_permute2x128_si256::<0x31>(v0, v2);
                let f2 = _mm256_permute2x128_si256::<0x20>(v1, v3);
                let f3 = _mm256_permute2x128_si256::<0x31>(v1, v3);

                let mut acc = WideGhashX2::zero();
                acc.mul_acc_prexor(_mm256_xor_si256(f1, f0), l1, l1_xor);
                acc.mul_acc_prexor(_mm256_xor_si256(f2, f0), l2, l2_xor);
                acc.mul_acc_prexor(_mm256_xor_si256(f3, f0), l3, l3_xor);
                let out = _mm256_xor_si256(f0, reduce_256_to_128_x2(acc.lo, acc.hi, poly));
                _mm256_storeu_si256(dst.add(2 * k).cast::<__m256i>(), out);
            }
        }
    }

    /// 2-wide L1-tiled AVX2+VPCLMULQDQ 4->1 `F128` fold plus two-round deferred
    /// message accumulation over a contiguous run of `n_quads = a_out.len() / 4`
    /// output quads (`16 * n_quads` inputs -> `4 * n_quads` outputs).
    ///
    /// # Safety
    /// `a_out.len() == b_out.len() == 4 * n_quads`,
    /// `a_in.len() == b_in.len() == 16 * n_quads`,
    /// `eq_lo.len() >= 2 * n_quads`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn fold2_and_round23_contig_avx2(
        a_in: &[F128],
        b_in: &[F128],
        a_out: &mut [F128],
        b_out: &mut [F128],
        lambda1: F128,
        lambda2: F128,
        lambda3: F128,
        eq_lo: &[F128],
    ) -> [F128; 8] {
        debug_assert_eq!(a_out.len() % 4, 0);
        let n_quads = a_out.len() / 4;
        debug_assert_eq!(b_out.len(), 4 * n_quads);
        debug_assert_eq!(a_in.len(), 16 * n_quads);
        debug_assert_eq!(b_in.len(), 16 * n_quads);
        debug_assert!(eq_lo.len() >= 2 * n_quads);

        const TILE_QUADS: usize = 32;
        // SAFETY: length invariants bound every load/store; cfg guarantees AVX2+VPCLMULQDQ.
        unsafe {
            let poly = ghash_poly_x2();
            let l1 = _mm256_broadcastsi128_si256(f128_to_m128(lambda1));
            let l2 = _mm256_broadcastsi128_si256(f128_to_m128(lambda2));
            let l3 = _mm256_broadcastsi128_si256(f128_to_m128(lambda3));
            let l1_xor = _mm256_xor_si256(l1, _mm256_bsrli_epi128::<8>(l1));
            let l2_xor = _mm256_xor_si256(l2, _mm256_bsrli_epi128::<8>(l2));
            let l3_xor = _mm256_xor_si256(l3, _mm256_bsrli_epi128::<8>(l3));

            let mut accs = [WideGhashX2::zero(); 4];
            let mut q = 0usize;
            while q < n_quads {
                let take = (n_quads - q).min(TILE_QUADS);
                let in_off = 16 * q;
                let out_off = 4 * q;
                fold4_f128_slice_avx2(
                    a_in.as_ptr().add(in_off),
                    a_out.as_mut_ptr().add(out_off),
                    2 * take,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                fold4_f128_slice_avx2(
                    b_in.as_ptr().add(in_off),
                    b_out.as_mut_ptr().add(out_off),
                    2 * take,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                accum_round23_f128_tile_avx2(
                    a_out.as_ptr().add(out_off),
                    b_out.as_ptr().add(out_off),
                    eq_lo.as_ptr().add(2 * q),
                    take,
                    &mut accs,
                );
                q += take;
            }
            finish_round23_accs(accs[0], accs[1], accs[2], accs[3])
        }
    }

    /// 2-wide AVX2+VPCLMULQDQ Pass-2 contiguous `all_live` run using only the
    /// single 32 KiB `UniSkipFoldTable` (4x smaller LUT footprint than 4 scaled
    /// tables, avoiding L1D thrashing and eliminating scaled-table setup).
    ///
    /// # Safety
    /// `table_ptr` points to `8 * 256` `F128` entries; `a_pkt`/`b_pkt` cover
    /// bytes `[64 * t, 64 * run_end)`; `a_out`/`b_out` have length `2 * (run_end - t)`;
    /// `eq_lo` has length `>= run_end - t`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn fold2_packed_all_live_1tab_avx2(
        table_ptr: *const F128,
        lambda1: F128,
        lambda2: F128,
        lambda3: F128,
        a_pkt: *const u8,
        b_pkt: *const u8,
        t: usize,
        run_end: usize,
        a_out: &mut [F128],
        b_out: &mut [F128],
        eq_lo: &[F128],
    ) -> (F256Unreduced, F256Unreduced) {
        let n = run_end - t;
        debug_assert_eq!(a_out.len(), 2 * n);
        debug_assert_eq!(b_out.len(), 2 * n);
        debug_assert!(eq_lo.len() >= n);

        // SAFETY: caller guarantees LUT, packed, output, and eq_lo bounds.
        unsafe {
            let poly = ghash_poly_x2();
            let b_ones = fold_row_word_m128(table_ptr, u64::MAX);
            let l1 = _mm256_broadcastsi128_si256(f128_to_m128(lambda1));
            let l2 = _mm256_broadcastsi128_si256(f128_to_m128(lambda2));
            let l3 = _mm256_broadcastsi128_si256(f128_to_m128(lambda3));
            let l1_xor = _mm256_xor_si256(l1, _mm256_bsrli_epi128::<8>(l1));
            let l2_xor = _mm256_xor_si256(l2, _mm256_bsrli_epi128::<8>(l2));
            let l3_xor = _mm256_xor_si256(l3, _mm256_bsrli_epi128::<8>(l3));

            let mut p1_wide = WideGhashX2::zero();
            let mut pinf_wide = WideGhashX2::zero();
            let mut i = 0usize;

            while i + 2 <= n {
                let base0 = (t + i) * 64;
                let (a0_0, b0_0) = fold_group4_1tab_m256(
                    table_ptr,
                    a_pkt.add(base0),
                    b_pkt.add(base0),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                let (a1_0, b1_0) = fold_group4_1tab_m256(
                    table_ptr,
                    a_pkt.add(base0 + 32),
                    b_pkt.add(base0 + 32),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                let (a0_1, b0_1) = fold_group4_1tab_m256(
                    table_ptr,
                    a_pkt.add(base0 + 64),
                    b_pkt.add(base0 + 64),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                let (a1_1, b1_1) = fold_group4_1tab_m256(
                    table_ptr,
                    a_pkt.add(base0 + 96),
                    b_pkt.add(base0 + 96),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );

                let a_lo = pack_m128x2(a0_0, a1_0);
                let a_hi = pack_m128x2(a0_1, a1_1);
                let b_lo = pack_m128x2(b0_0, b1_0);
                let b_hi = pack_m128x2(b0_1, b1_1);

                let out_off = 2 * i;
                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off).cast::<__m256i>(), a_lo);
                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off + 2).cast::<__m256i>(), a_hi);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off).cast::<__m256i>(), b_lo);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off + 2).cast::<__m256i>(), b_hi);

                let a0 = pack_m128x2(a0_0, a0_1);
                let a1 = pack_m128x2(a1_0, a1_1);
                let b0 = pack_m128x2(b0_0, b0_1);
                let b1 = pack_m128x2(b1_0, b1_1);

                let g1 = ghash_mul_x2(a1, b1);
                let g_inf = ghash_mul_x2(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
                let eq = _mm256_loadu_si256(eq_lo.as_ptr().add(i).cast::<__m256i>());
                let eq_xor = _mm256_xor_si256(eq, _mm256_bsrli_epi128::<8>(eq));
                p1_wide.mul_acc_prexor(g1, eq, eq_xor);
                pinf_wide.mul_acc_prexor(g_inf, eq, eq_xor);
                i += 2;
            }

            let mut p1_acc = p1_wide.fold();
            let mut pinf_acc = pinf_wide.fold();

            if i < n {
                let base = (t + i) * 64;
                let (a0_v, b0_v) = fold_group4_1tab_m256(
                    table_ptr,
                    a_pkt.add(base),
                    b_pkt.add(base),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                let (a1_v, b1_v) = fold_group4_1tab_m256(
                    table_ptr,
                    a_pkt.add(base + 32),
                    b_pkt.add(base + 32),
                    b_ones,
                    l1,
                    l1_xor,
                    l2,
                    l2_xor,
                    l3,
                    l3_xor,
                    poly,
                );
                let a0 = m128_to_f128(a0_v);
                let a1 = m128_to_f128(a1_v);
                let b0 = m128_to_f128(b0_v);
                let b1 = m128_to_f128(b1_v);
                let out_off = 2 * i;
                a_out[out_off] = a0;
                a_out[out_off + 1] = a1;
                b_out[out_off] = b0;
                b_out[out_off + 1] = b1;
                let eq_l = eq_lo[i];
                p1_acc ^= eq_l.mul_unreduced(a1 * b1);
                pinf_acc ^= eq_l.mul_unreduced((a0 + a1) * (b0 + b1));
            }

            (p1_acc, pinf_acc)
        }
    }

    /// Fold one 4-row group (32 bytes of `a`, 32 bytes of `b`) directly into
    /// two XMM registers `(a_q, b_q)` using balanced XOR trees.
    #[cfg(test)]
    #[inline(always)]
    unsafe fn fold_group4_luts_m128(
        t0: *const F128,
        t1: *const F128,
        t2: *const F128,
        t3: *const F128,
        a_grp: *const u8,
        b_grp: *const u8,
    ) -> (__m128i, __m128i) {
        // SAFETY: caller guarantees LUT and 32-byte group bounds.
        unsafe {
            let a0 = fold_row_lut8_m128(t0, a_grp);
            let a1 = fold_row_lut8_m128(t1, a_grp.add(8));
            let a2 = fold_row_lut8_m128(t2, a_grp.add(16));
            let a3 = fold_row_lut8_m128(t3, a_grp.add(24));
            let b0 = fold_row_lut8_m128(t0, b_grp);
            let b1 = fold_row_lut8_m128(t1, b_grp.add(8));
            let b2 = fold_row_lut8_m128(t2, b_grp.add(16));
            let b3 = fold_row_lut8_m128(t3, b_grp.add(24));
            (
                _mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)),
                _mm_xor_si128(_mm_xor_si128(b0, b1), _mm_xor_si128(b2, b3)),
            )
        }
    }

    /// 2-wide AVX2+VPCLMULQDQ Pass-2 contiguous `all_live` run using four
    /// pre-scaled LUTs (kept for unit-test coverage alongside the 1-table kernel).
    ///
    /// # Safety
    /// `t0..t3` each point to `8 * 256` `F128` entries; `a_pkt`/`b_pkt` cover
    /// bytes `[64 * t, 64 * run_end)`; `a_out`/`b_out` have length `2 * (run_end - t)`;
    /// `eq_lo` has length `>= run_end - t` (starting at `t & lo_mask`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn fold2_packed_all_live_avx2(
        t0: *const F128,
        t1: *const F128,
        t2: *const F128,
        t3: *const F128,
        a_pkt: *const u8,
        b_pkt: *const u8,
        t: usize,
        run_end: usize,
        a_out: &mut [F128],
        b_out: &mut [F128],
        eq_lo: &[F128],
    ) -> (F256Unreduced, F256Unreduced) {
        let n = run_end - t;
        debug_assert_eq!(a_out.len(), 2 * n);
        debug_assert_eq!(b_out.len(), 2 * n);
        debug_assert!(eq_lo.len() >= n);

        // SAFETY: caller guarantees LUT, packed, output, and eq_lo bounds.
        unsafe {
            let mut p1_wide = WideGhashX2::zero();
            let mut pinf_wide = WideGhashX2::zero();
            let mut i = 0usize;

            while i + 2 <= n {
                let tt0 = t + i;
                let base0 = tt0 * 64;
                let (a0_0, b0_0) =
                    fold_group4_luts_m128(t0, t1, t2, t3, a_pkt.add(base0), b_pkt.add(base0));
                let (a1_0, b1_0) = fold_group4_luts_m128(
                    t0,
                    t1,
                    t2,
                    t3,
                    a_pkt.add(base0 + 32),
                    b_pkt.add(base0 + 32),
                );
                let (a0_1, b0_1) = fold_group4_luts_m128(
                    t0,
                    t1,
                    t2,
                    t3,
                    a_pkt.add(base0 + 64),
                    b_pkt.add(base0 + 64),
                );
                let (a1_1, b1_1) = fold_group4_luts_m128(
                    t0,
                    t1,
                    t2,
                    t3,
                    a_pkt.add(base0 + 96),
                    b_pkt.add(base0 + 96),
                );

                let a_lo = pack_m128x2(a0_0, a1_0);
                let a_hi = pack_m128x2(a0_1, a1_1);
                let b_lo = pack_m128x2(b0_0, b1_0);
                let b_hi = pack_m128x2(b0_1, b1_1);

                let out_off = 2 * i;
                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off).cast::<__m256i>(), a_lo);
                _mm256_storeu_si256(a_out.as_mut_ptr().add(out_off + 2).cast::<__m256i>(), a_hi);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off).cast::<__m256i>(), b_lo);
                _mm256_storeu_si256(b_out.as_mut_ptr().add(out_off + 2).cast::<__m256i>(), b_hi);

                let a0 = pack_m128x2(a0_0, a0_1);
                let a1 = pack_m128x2(a1_0, a1_1);
                let b0 = pack_m128x2(b0_0, b0_1);
                let b1 = pack_m128x2(b1_0, b1_1);

                let g1 = ghash_mul_x2(a1, b1);
                let g_inf = ghash_mul_x2(_mm256_xor_si256(a0, a1), _mm256_xor_si256(b0, b1));
                let eq = _mm256_loadu_si256(eq_lo.as_ptr().add(i).cast::<__m256i>());
                let eq_xor = _mm256_xor_si256(eq, _mm256_bsrli_epi128::<8>(eq));
                p1_wide.mul_acc_prexor(g1, eq, eq_xor);
                pinf_wide.mul_acc_prexor(g_inf, eq, eq_xor);
                i += 2;
            }

            let mut p1_acc = p1_wide.fold();
            let mut pinf_acc = pinf_wide.fold();

            if i < n {
                let tt = t + i;
                let base = tt * 64;
                let (a0_v, b0_v) =
                    fold_group4_luts_m128(t0, t1, t2, t3, a_pkt.add(base), b_pkt.add(base));
                let (a1_v, b1_v) = fold_group4_luts_m128(
                    t0,
                    t1,
                    t2,
                    t3,
                    a_pkt.add(base + 32),
                    b_pkt.add(base + 32),
                );
                let a0 = m128_to_f128(a0_v);
                let a1 = m128_to_f128(a1_v);
                let b0 = m128_to_f128(b0_v);
                let b1 = m128_to_f128(b1_v);
                let out_off = 2 * i;
                a_out[out_off] = a0;
                a_out[out_off + 1] = a1;
                b_out[out_off] = b0;
                b_out[out_off + 1] = b1;
                let eq_l = eq_lo[i];
                p1_acc ^= eq_l.mul_unreduced(a1 * b1);
                pinf_acc ^= eq_l.mul_unreduced((a0 + a1) * (b0 + b1));
            }

            (p1_acc, pinf_acc)
        }
    }
}
