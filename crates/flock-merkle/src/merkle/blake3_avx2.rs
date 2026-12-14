//! Eight-message AVX2 BLAKE3 leaf hashing for x86_64.
//!
//! Each `__m256i` holds one state/message word across 8 independent leaves in
//! lockstep (8 × u32 lanes). Supports arbitrary leaf sizes (`>= 1` byte),
//! including short/non-multiple-of-64 final blocks (e.g. 976 B L0 leaves) and
//! multi-chunk leaves (`> 1024` bytes, e.g. 1088 B or 2048 B) via in-register
//! 8-way parent CV merging.
//!
//! Digests are bit-identical to `Hasher::new().update(leaf).finalize_non_root()`.

use core::arch::x86_64::{
    __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_or_si256, _mm256_permute2x128_si256,
    _mm256_set1_epi32, _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32,
    _mm256_storeu_si256, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32,
    _mm256_unpacklo_epi64, _mm256_xor_si256,
};

use super::{BLAKE3_CHUNK_END, BLAKE3_CHUNK_START, BLAKE3_IV, BLAKE3_PARENT};

const MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

/// `vpshufb` masks for 32-bit rotate right by 16 and 8 bits (little-endian).
#[rustfmt::skip]
const ROT16_MASK: [u8; 32] = [
    2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
    2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
];

#[rustfmt::skip]
const ROT8_MASK: [u8; 32] = [
    1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
    1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
];

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ror16(x: __m256i, mask: __m256i) -> __m256i {
    _mm256_shuffle_epi8(x, mask)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ror12(x: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_srli_epi32::<12>(x), _mm256_slli_epi32::<20>(x))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ror8(x: __m256i, mask: __m256i) -> __m256i {
    _mm256_shuffle_epi8(x, mask)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ror7(x: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_srli_epi32::<7>(x), _mm256_slli_epi32::<25>(x))
}

/// 8×8 u32 matrix transpose across eight `__m256i` vectors.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose8(r: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);

    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// Load a full 64-byte block at `byte_off` from 8 consecutive `stride`-byte
/// messages, transposed so `out[w]` holds message word `w` across all 8 lanes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_block_transposed(
    data: *const u8,
    stride: usize,
    byte_off: usize,
) -> [__m256i; 16] {
    // SAFETY: caller guarantees 64 readable bytes at `lane * stride + byte_off` for lane in 0..8.
    unsafe {
        let lo = transpose8([
            _mm256_loadu_si256(data.add(byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(stride + byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(2 * stride + byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(3 * stride + byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(4 * stride + byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(5 * stride + byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(6 * stride + byte_off) as *const __m256i),
            _mm256_loadu_si256(data.add(7 * stride + byte_off) as *const __m256i),
        ]);
        let hi_off = byte_off + 32;
        let hi = transpose8([
            _mm256_loadu_si256(data.add(hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(stride + hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(2 * stride + hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(3 * stride + hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(4 * stride + hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(5 * stride + hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(6 * stride + hi_off) as *const __m256i),
            _mm256_loadu_si256(data.add(7 * stride + hi_off) as *const __m256i),
        ]);
        [
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3],
            hi[4], hi[5], hi[6], hi[7],
        ]
    }
}

/// Load a partial (`1..64` bytes) zero-padded final block from 8 leaves.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_block_transposed_partial(
    data: *const u8,
    stride: usize,
    byte_off: usize,
    len: usize,
) -> [__m256i; 16] {
    // SAFETY: caller guarantees `len` readable bytes at `lane * stride + byte_off`.
    unsafe {
        let mut bufs = [[0u8; 64]; 8];
        for (lane, buf) in bufs.iter_mut().enumerate() {
            core::ptr::copy_nonoverlapping(
                data.add(lane * stride + byte_off),
                buf.as_mut_ptr(),
                len,
            );
        }
        let lo = transpose8([
            _mm256_loadu_si256(bufs[0].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[1].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[2].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[3].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[4].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[5].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[6].as_ptr() as *const __m256i),
            _mm256_loadu_si256(bufs[7].as_ptr() as *const __m256i),
        ]);
        let hi = transpose8([
            _mm256_loadu_si256(bufs[0].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[1].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[2].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[3].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[4].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[5].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[6].as_ptr().add(32) as *const __m256i),
            _mm256_loadu_si256(bufs[7].as_ptr().add(32) as *const __m256i),
        ]);
        [
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3],
            hi[4], hi[5], hi[6], hi[7],
        ]
    }
}

/// Compress one 64-byte block across 8 lanes in lockstep, updating `cv`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn compress8(
    cv: &mut [__m256i; 8],
    m: &[__m256i; 16],
    counter_lo: __m256i,
    counter_hi: __m256i,
    blen: __m256i,
    flags: __m256i,
    r16: __m256i,
    r8: __m256i,
) {
    let mut v = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        _mm256_set1_epi32(BLAKE3_IV[0] as i32),
        _mm256_set1_epi32(BLAKE3_IV[1] as i32),
        _mm256_set1_epi32(BLAKE3_IV[2] as i32),
        _mm256_set1_epi32(BLAKE3_IV[3] as i32),
        counter_lo,
        counter_hi,
        blen,
        flags,
    ];

    macro_rules! g {
        ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
            let (a, b, c, d, x, y) = ($a, $b, $c, $d, $x, $y);
            v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m[x]);
            v[d] = ror16(_mm256_xor_si256(v[d], v[a]), r16);
            v[c] = _mm256_add_epi32(v[c], v[d]);
            v[b] = ror12(_mm256_xor_si256(v[b], v[c]));
            v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m[y]);
            v[d] = ror8(_mm256_xor_si256(v[d], v[a]), r8);
            v[c] = _mm256_add_epi32(v[c], v[d]);
            v[b] = ror7(_mm256_xor_si256(v[b], v[c]));
        }};
    }

    // SAFETY: caller carries avx2.
    unsafe {
        for s in &MSG_SCHEDULE {
            g!(0, 4, 8, 12, s[0], s[1]);
            g!(1, 5, 9, 13, s[2], s[3]);
            g!(2, 6, 10, 14, s[4], s[5]);
            g!(3, 7, 11, 15, s[6], s[7]);
            g!(0, 5, 10, 15, s[8], s[9]);
            g!(1, 6, 11, 12, s[10], s[11]);
            g!(2, 7, 8, 13, s[12], s[13]);
            g!(3, 4, 9, 14, s[14], s[15]);
        }
    }

    for i in 0..8 {
        cv[i] = _mm256_xor_si256(v[i], v[i + 8]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iv_state() -> [__m256i; 8] {
    [
        _mm256_set1_epi32(BLAKE3_IV[0] as i32),
        _mm256_set1_epi32(BLAKE3_IV[1] as i32),
        _mm256_set1_epi32(BLAKE3_IV[2] as i32),
        _mm256_set1_epi32(BLAKE3_IV[3] as i32),
        _mm256_set1_epi32(BLAKE3_IV[4] as i32),
        _mm256_set1_epi32(BLAKE3_IV[5] as i32),
        _mm256_set1_epi32(BLAKE3_IV[6] as i32),
        _mm256_set1_epi32(BLAKE3_IV[7] as i32),
    ]
}

/// Hash one chunk (1..=1024 bytes) at `chunk_off` across 8 leaves into a
/// transposed 8-way chaining value.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hash8_chunk(
    data: *const u8,
    stride: usize,
    chunk_off: usize,
    chunk_len: usize,
    chunk_counter: u64,
    r16: __m256i,
    r8: __m256i,
) -> [__m256i; 8] {
    debug_assert!((1..=1024).contains(&chunk_len));
    // SAFETY: caller carries avx2 and guarantees chunk_len readable bytes per leaf.
    unsafe {
        let mut cv = iv_state();
        let n_blocks = chunk_len.div_ceil(64);
        let last_len = chunk_len - 64 * (n_blocks - 1);
        let counter_lo = _mm256_set1_epi32(chunk_counter as u32 as i32);
        let counter_hi = _mm256_set1_epi32((chunk_counter >> 32) as u32 as i32);
        let full_blen = _mm256_set1_epi32(64);

        for b in 0..n_blocks {
            let mut fl = 0u8;
            if b == 0 {
                fl |= BLAKE3_CHUNK_START;
            }
            let last = b == n_blocks - 1;
            if last {
                fl |= BLAKE3_CHUNK_END;
            }
            let flv = _mm256_set1_epi32(fl as i32);
            let byte_off = chunk_off + b * 64;
            if last && last_len < 64 {
                let m = load_block_transposed_partial(data, stride, byte_off, last_len);
                let blen = _mm256_set1_epi32(last_len as i32);
                compress8(&mut cv, &m, counter_lo, counter_hi, blen, flv, r16, r8);
            } else {
                let m = load_block_transposed(data, stride, byte_off);
                compress8(&mut cv, &m, counter_lo, counter_hi, full_blen, flv, r16, r8);
            }
        }
        cv
    }
}

/// Merge two already-transposed 8-way child CVs into their 8-way parent CV
/// (non-root, `BLAKE3_PARENT` flag, counter 0, block length 64).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn merge8_parents(
    left: &[__m256i; 8],
    right: &[__m256i; 8],
    r16: __m256i,
    r8: __m256i,
) -> [__m256i; 8] {
    // SAFETY: caller carries avx2.
    unsafe {
        let mut cv = iv_state();
        let m = [
            left[0], left[1], left[2], left[3], left[4], left[5], left[6], left[7], right[0],
            right[1], right[2], right[3], right[4], right[5], right[6], right[7],
        ];
        let zero = _mm256_set1_epi32(0);
        let blen = _mm256_set1_epi32(64);
        let fl = _mm256_set1_epi32(BLAKE3_PARENT as i32);
        compress8(&mut cv, &m, zero, zero, blen, fl, r16, r8);
        cv
    }
}

/// Load 8 contiguous 32-byte CVs at `src` into 8 transposed `__m256i` words.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_cvs(src: *const u8) -> [__m256i; 8] {
    // SAFETY: caller carries avx2 and guarantees 256 readable bytes at `src`.
    unsafe {
        transpose8([
            _mm256_loadu_si256(src as *const __m256i),
            _mm256_loadu_si256(src.add(32) as *const __m256i),
            _mm256_loadu_si256(src.add(64) as *const __m256i),
            _mm256_loadu_si256(src.add(96) as *const __m256i),
            _mm256_loadu_si256(src.add(128) as *const __m256i),
            _mm256_loadu_si256(src.add(160) as *const __m256i),
            _mm256_loadu_si256(src.add(192) as *const __m256i),
            _mm256_loadu_si256(src.add(224) as *const __m256i),
        ])
    }
}

/// Absorb one 64-byte (zero-padded if `valid_bytes < 64`) block from 8
/// strided leaves at `data` into 8 contiguous CVs at `cvs` (`counter = 0`,
/// never setting `BLAKE3_ROOT`).
///
/// # Safety
/// `data` must hold at least `7 * stride + valid_bytes` readable bytes (`1 <= valid_bytes <= 64`,
/// `valid_bytes <= stride`); `cvs` must hold 256 writable bytes; CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn absorb8_blocks(
    data: *const u8,
    stride: usize,
    valid_bytes: usize,
    flags: u8,
    cvs: *mut u8,
) {
    debug_assert!((1..=64).contains(&valid_bytes));
    debug_assert!(valid_bytes <= stride);
    // SAFETY: caller upholds safety contract above and AVX2 availability.
    unsafe {
        let r16 = _mm256_loadu_si256(ROT16_MASK.as_ptr() as *const __m256i);
        let r8 = _mm256_loadu_si256(ROT8_MASK.as_ptr() as *const __m256i);
        let mut cv = load_cvs(cvs);
        let zero = _mm256_set1_epi32(0);
        let blen = _mm256_set1_epi32(valid_bytes as i32);
        let flv = _mm256_set1_epi32(flags as i32);
        let m = if valid_bytes == 64 {
            load_block_transposed(data, stride, 0)
        } else {
            load_block_transposed_partial(data, stride, 0, valid_bytes)
        };
        compress8(&mut cv, &m, zero, zero, blen, flv, r16, r8);
        store_cvs(cv, cvs);
    }
}

/// Store 8 transposed CVs into 8 contiguous 32-byte digests at `out`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_cvs(cv: [__m256i; 8], out: *mut u8) {
    // SAFETY: caller carries avx2 and guarantees 256 writable bytes at `out`.
    unsafe {
        let rows = transpose8(cv);
        for (j, row) in rows.into_iter().enumerate() {
            _mm256_storeu_si256(out.add(j * 32) as *mut __m256i, row);
        }
    }
}

/// Multi-chunk BLAKE3 tree merge for leaves > 1024 bytes. Kept out of line so
/// the common single-chunk path (`leaf_size <= 1024`) avoids the CV stack frame.
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn hash8_leaves_multichunk(
    data: *const u8,
    leaf_size: usize,
    out: *mut u8,
    r16: __m256i,
    r8: __m256i,
) {
    // SAFETY: caller guarantees AVX2, 8*leaf_size readable bytes, and 256 writable bytes.
    unsafe {
        let n_chunks = leaf_size.div_ceil(1024);
        let mut stack = [iv_state(); 54];
        let mut stack_len = 0usize;

        for chunk_idx in 0..n_chunks {
            let chunk_off = chunk_idx * 1024;
            let chunk_len = (leaf_size - chunk_off).min(1024);
            let mut cv = hash8_chunk(
                data,
                leaf_size,
                chunk_off,
                chunk_len,
                chunk_idx as u64,
                r16,
                r8,
            );
            if chunk_idx + 1 < n_chunks {
                let mut total = chunk_idx + 1;
                while total & 1 == 0 {
                    stack_len -= 1;
                    cv = merge8_parents(&stack[stack_len], &cv, r16, r8);
                    total >>= 1;
                }
                stack[stack_len] = cv;
                stack_len += 1;
            } else {
                while stack_len > 0 {
                    stack_len -= 1;
                    cv = merge8_parents(&stack[stack_len], &cv, r16, r8);
                }
                store_cvs(cv, out);
            }
        }
    }
}

/// Hash eight contiguous `leaf_size`-byte leaves (`leaf_size >= 1`) into eight
/// 32-byte non-root BLAKE3 chaining values at `out`.
///
/// Handles both single-chunk (`1..=1024` bytes) and multi-chunk (`> 1024` bytes)
/// leaves with exact BLAKE3 chunk counters, flags, and binary tree CV stacking.
///
/// # Safety
/// `data` must hold at least `8 * leaf_size` readable bytes; `out` must hold
/// 256 writable bytes; CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hash8_leaves(data: *const u8, leaf_size: usize, out: *mut u8) {
    debug_assert!(leaf_size >= 1);
    // SAFETY: caller guarantees AVX2, 8*leaf_size readable bytes, and 256 writable bytes.
    unsafe {
        let r16 = _mm256_loadu_si256(ROT16_MASK.as_ptr() as *const __m256i);
        let r8 = _mm256_loadu_si256(ROT8_MASK.as_ptr() as *const __m256i);

        if leaf_size <= 1024 {
            let cv = hash8_chunk(data, leaf_size, 0, leaf_size, 0, r16, r8);
            store_cvs(cv, out);
            return;
        }

        hash8_leaves_multichunk(data, leaf_size, out, r16, r8);
    }
}
