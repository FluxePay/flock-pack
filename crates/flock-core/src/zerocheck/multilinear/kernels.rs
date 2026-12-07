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
    use core::{
        arch::x86_64::{
            __m128i, __m256i, _mm_extract_epi64, _mm_load_si128, _mm_loadu_si128, _mm_set_epi64x,
            _mm_setzero_si128, _mm_xor_si128, _mm256_broadcastsi128_si256, _mm256_bslli_epi128,
            _mm256_bsrli_epi128, _mm256_castsi128_si256, _mm256_castsi256_si128,
            _mm256_clmulepi64_epi128, _mm256_extracti128_si256, _mm256_inserti128_si256,
            _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set_epi64x, _mm256_setzero_si256,
            _mm256_storeu_si256, _mm256_xor_si256,
        },
        mem::transmute,
    };

    use crate::field::{F128, F256Unreduced};

    #[inline(always)]
    unsafe fn ghash_poly_x2() -> __m256i {
        // SAFETY: avx2 guaranteed by module cfg.
        unsafe { _mm256_set_epi64x(0, 0x87, 0, 0x87) }
    }

    /// Per-128-bit-lane reduction stage: `t0 + x^64 · t1 (mod p)` in each lane.
    #[inline(always)]
    unsafe fn gf2_128_reduce_x2(mut t0: __m256i, t1: __m256i) -> __m256i {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let poly = ghash_poly_x2();
            t0 = _mm256_xor_si256(t0, _mm256_bslli_epi128::<8>(t1));
            t0 = _mm256_xor_si256(t0, _mm256_clmulepi64_epi128::<0x01>(t1, poly));
            t0
        }
    }

    /// Two independent reduced GF(2^128) products in one `__m256i`.
    #[inline(always)]
    pub(crate) unsafe fn ghash_mul_x2(x: __m256i, y: __m256i) -> __m256i {
        // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
        unsafe {
            let t1a = _mm256_clmulepi64_epi128::<0x01>(x, y);
            let t1b = _mm256_clmulepi64_epi128::<0x10>(x, y);
            let mut t1 = _mm256_xor_si256(t1a, t1b);
            let t2 = _mm256_clmulepi64_epi128::<0x11>(x, y);
            t1 = gf2_128_reduce_x2(t1, t2);
            let t0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
            gf2_128_reduce_x2(t0, t1)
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
    /// registers (`lo = {r0, r1}`, `hi = {r2, r3}` per 128-bit lane) to minimize
    /// register pressure inside multi-accumulator loops.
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
        pub(crate) unsafe fn mul_acc(&mut self, x: __m256i, y: __m256i) {
            // SAFETY: avx2 + vpclmulqdq guaranteed by module cfg.
            unsafe {
                let p0 = _mm256_clmulepi64_epi128::<0x00>(x, y);
                let p2 = _mm256_clmulepi64_epi128::<0x11>(x, y);
                let pm = _mm256_xor_si256(
                    _mm256_clmulepi64_epi128::<0x01>(x, y),
                    _mm256_clmulepi64_epi128::<0x10>(x, y),
                );
                self.lo = _mm256_xor_si256(
                    self.lo,
                    _mm256_xor_si256(p0, _mm256_bslli_epi128::<8>(pm)),
                );
                self.hi = _mm256_xor_si256(
                    self.hi,
                    _mm256_xor_si256(p2, _mm256_bsrli_epi128::<8>(pm)),
                );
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

    /// Fold two adjacent input pairs `[x00, x01, x10, x11]` at `r` into
    /// `[x0, x1]` directly in output lane order.
    #[inline(always)]
    unsafe fn fold_x2(src: *const F128, r: __m256i) -> __m256i {
        // SAFETY: caller supplies 4 readable F128 values at src.
        unsafe {
            let v0 = _mm256_loadu_si256(src.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(2).cast::<__m256i>());
            let even = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let odd = _mm256_permute2x128_si256::<0x31>(v0, v1);
            _mm256_xor_si256(even, ghash_mul_x2(r, _mm256_xor_si256(even, odd)))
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
            let r = _mm256_broadcastsi128_si256(f128_to_m128(r_fold));
            let mut p1_wide = WideGhashX2::zero();
            let mut pinf_wide = WideGhashX2::zero();
            let mut i = 0usize;

            while i + 2 <= n_pairs {
                let in_off = 4 * i;
                let out_off = 2 * i;
                let a_lo = fold_x2(a_in.as_ptr().add(in_off), r);
                let a_hi = fold_x2(a_in.as_ptr().add(in_off + 4), r);
                let b_lo = fold_x2(b_in.as_ptr().add(in_off), r);
                let b_hi = fold_x2(b_in.as_ptr().add(in_off + 4), r);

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
                p1_wide.mul_acc(eq, g1);
                pinf_wide.mul_acc(eq, g_inf);
                i += 2;
            }

            let mut p1_acc = p1_wide.fold();
            let mut pinf_acc = pinf_wide.fold();

            if i < n_pairs {
                let in_off = 4 * i;
                let out_off = 2 * i;
                let a_pair = fold_x2(a_in.as_ptr().add(in_off), r);
                let b_pair = fold_x2(b_in.as_ptr().add(in_off), r);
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

    /// 8-byte row fold into a 128-bit XMM register using a balanced XOR tree
    /// for load-level parallelism (no GPR extract).
    #[inline(always)]
    unsafe fn fold_row_lut8_m128(table_ptr: *const F128, row_ptr: *const u8) -> __m128i {
        // SAFETY: caller guarantees table (8 * 256 F128) and row (8 bytes).
        unsafe {
            let w = u64::from_le((row_ptr as *const u64).read_unaligned());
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

    /// 2-wide AVX2+VPCLMULQDQ Pass-1 chunk for streaming sparse R2->4.
    ///
    /// Pairs the four `wt * a_i` scalings into 2 `ghash_mul_x2` calls and the
    /// eight parity-split unreduced products into 4 `WideGhashX2` accumulators:
    /// - `acc_p1`:   `(p1_even, p1_odd)`
    /// - `acc_pinf`: `(pinf_even, pinf_odd)`
    /// - `acc_w12`:  `(W_e, W_o)`
    /// - `acc_w03`:  `(W_a2b2, W_eo)`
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
                let wt2 = _mm256_broadcastsi128_si256(wt);
                let a01w = ghash_mul_x2(wt2, a01);
                let a23w = ghash_mul_x2(wt2, a23);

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
                let w03_a = _mm256_permute2x128_si256::<0x20>(a23w, eo_sum_aw);
                let w03_b = _mm256_permute2x128_si256::<0x20>(b23, eo_sum_b);
                acc_w03.mul_acc(w03_a, w03_b);
            }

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

    /// Fold one 4-row group (32 bytes of `a`, 32 bytes of `b`) directly into
    /// two XMM registers `(a_q, b_q)`.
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
            let mut acc_a = _mm_setzero_si128();
            let mut acc_b = _mm_setzero_si128();
            let tables = [t0, t1, t2, t3];
            for r in 0..4usize {
                let t = tables[r];
                let wa = u64::from_le((a_grp.add(r * 8) as *const u64).read_unaligned());
                let wb = u64::from_le((b_grp.add(r * 8) as *const u64).read_unaligned());
                for j in 0..8usize {
                    let base = t.add(j * 256);
                    let ba = ((wa >> (8 * j)) & 0xff) as usize;
                    let bb = ((wb >> (8 * j)) & 0xff) as usize;
                    acc_a = _mm_xor_si128(acc_a, _mm_load_si128(base.add(ba).cast::<__m128i>()));
                    acc_b = _mm_xor_si128(acc_b, _mm_load_si128(base.add(bb).cast::<__m128i>()));
                }
            }
            (acc_a, acc_b)
        }
    }

    /// 2-wide AVX2+VPCLMULQDQ Pass-2 contiguous `all_live` run: folds pairs
    /// `[t, run_end)` from packed bytes via `t0..t3`, stores `(a_out, b_out)`,
    /// and accumulates unreduced `(p1, pinf)`.
    ///
    /// # Safety
    /// `t0..t3` each point to `8 * 256` `F128` entries; `a_pkt`/`b_pkt` cover
    /// bytes `[64 * t, 64 * run_end)`; `a_out`/`b_out` have length `2 * (run_end - t)`;
    /// `eq_lo` has length `>= run_end - t` (starting at `t & lo_mask`).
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
                p1_wide.mul_acc(eq, g1);
                pinf_wide.mul_acc(eq, g_inf);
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
                let a0 = transmute::<__m128i, F128>(a0_v);
                let a1 = transmute::<__m128i, F128>(a1_v);
                let b0 = transmute::<__m128i, F128>(b0_v);
                let b1 = transmute::<__m128i, F128>(b1_v);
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
