use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_xor_si128};

use rayon::{
    current_num_threads,
    prelude::{
        IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSliceMut,
    },
};

use crate::lincheck::{F128, build_sum_table};

const TILE_T: usize = 8;
const BLOCK_K: usize = 8;
/// Crossover in `useful_bits` above which partitioning `out` into L2-resident
/// strips beats outer-tile partitioning with per-worker full-`useful_bits`
/// accumulators (at `16_384`, `out` is 256 KB — half of Zen 3's 512 KB L2).
const IBLOCK_MIN_USEFUL_BITS: usize = 16_384;

/// x86 single-matrix inner kernel — sweeps `TILE_T = 8` stripes for one
/// `BLOCK_K = 8` block of `i_inner` positions, keeping all 8 F128 accumulators
/// in xmm registers so the output block is read/written once per tile.
///
/// # Safety
/// - `tile_bytes_ptr` must point to at least `(TILE_T - 1) * k + bs + 8` bytes.
/// - `tables_ptr` must point to at least `TILE_T * 256 * 16` bytes.
/// - `out_ptr` must point to at least 8 F128 (128 bytes) of mutable storage.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn process_block_x86(
    tile_bytes_ptr: *const u8,
    k: usize,
    bs: usize,
    tables_ptr: *const u8,
    out_ptr: *mut F128,
) {
    // SAFETY: caller upholds the pointer/length contract documented above; SSE2
    // is baseline on x86_64.
    unsafe {
        let o = out_ptr as *mut u8;
        let mut a0 = _mm_loadu_si128(o as *const __m128i);
        let mut a1 = _mm_loadu_si128(o.add(16) as *const __m128i);
        let mut a2 = _mm_loadu_si128(o.add(32) as *const __m128i);
        let mut a3 = _mm_loadu_si128(o.add(48) as *const __m128i);
        let mut a4 = _mm_loadu_si128(o.add(64) as *const __m128i);
        let mut a5 = _mm_loadu_si128(o.add(80) as *const __m128i);
        let mut a6 = _mm_loadu_si128(o.add(96) as *const __m128i);
        let mut a7 = _mm_loadu_si128(o.add(112) as *const __m128i);
        for t in 0..TILE_T {
            let stripe_ptr = tile_bytes_ptr.add(t * k + bs);
            let ta = tables_ptr.add(t * 256 * 16);
            let i0 = *stripe_ptr as usize;
            let i1 = *stripe_ptr.add(1) as usize;
            let i2 = *stripe_ptr.add(2) as usize;
            let i3 = *stripe_ptr.add(3) as usize;
            let i4 = *stripe_ptr.add(4) as usize;
            let i5 = *stripe_ptr.add(5) as usize;
            let i6 = *stripe_ptr.add(6) as usize;
            let i7 = *stripe_ptr.add(7) as usize;
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(ta.add(i0 * 16) as *const __m128i));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(ta.add(i1 * 16) as *const __m128i));
            a2 = _mm_xor_si128(a2, _mm_loadu_si128(ta.add(i2 * 16) as *const __m128i));
            a3 = _mm_xor_si128(a3, _mm_loadu_si128(ta.add(i3 * 16) as *const __m128i));
            a4 = _mm_xor_si128(a4, _mm_loadu_si128(ta.add(i4 * 16) as *const __m128i));
            a5 = _mm_xor_si128(a5, _mm_loadu_si128(ta.add(i5 * 16) as *const __m128i));
            a6 = _mm_xor_si128(a6, _mm_loadu_si128(ta.add(i6 * 16) as *const __m128i));
            a7 = _mm_xor_si128(a7, _mm_loadu_si128(ta.add(i7 * 16) as *const __m128i));
        }
        _mm_storeu_si128(o as *mut __m128i, a0);
        _mm_storeu_si128(o.add(16) as *mut __m128i, a1);
        _mm_storeu_si128(o.add(32) as *mut __m128i, a2);
        _mm_storeu_si128(o.add(48) as *mut __m128i, a3);
        _mm_storeu_si128(o.add(64) as *mut __m128i, a4);
        _mm_storeu_si128(o.add(80) as *mut __m128i, a5);
        _mm_storeu_si128(o.add(96) as *mut __m128i, a6);
        _mm_storeu_si128(o.add(112) as *mut __m128i, a7);
    }
}

/// Trailing-tile sibling of [`process_block_x86`] for `1 <= tile_stripes < TILE_T`.
///
/// # Safety
/// - `tile_bytes_ptr` must point to at least `(tile_stripes - 1) * k + bs + 8` bytes.
/// - `tables_ptr` must point to at least `tile_stripes * 256 * 16` bytes.
/// - `out_ptr` must point to at least 8 F128 (128 bytes) of mutable storage.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn process_block_x86_partial(
    tile_bytes_ptr: *const u8,
    k: usize,
    bs: usize,
    tables_ptr: *const u8,
    out_ptr: *mut F128,
    tile_stripes: usize,
) {
    debug_assert!((1..TILE_T).contains(&tile_stripes));
    // SAFETY: caller upholds pointer/length contract; SSE2 is baseline on x86_64.
    unsafe {
        let o = out_ptr as *mut u8;
        let mut a0 = _mm_loadu_si128(o as *const __m128i);
        let mut a1 = _mm_loadu_si128(o.add(16) as *const __m128i);
        let mut a2 = _mm_loadu_si128(o.add(32) as *const __m128i);
        let mut a3 = _mm_loadu_si128(o.add(48) as *const __m128i);
        let mut a4 = _mm_loadu_si128(o.add(64) as *const __m128i);
        let mut a5 = _mm_loadu_si128(o.add(80) as *const __m128i);
        let mut a6 = _mm_loadu_si128(o.add(96) as *const __m128i);
        let mut a7 = _mm_loadu_si128(o.add(112) as *const __m128i);
        for t in 0..tile_stripes {
            let stripe_ptr = tile_bytes_ptr.add(t * k + bs);
            let ta = tables_ptr.add(t * 256 * 16);
            let i0 = *stripe_ptr as usize;
            let i1 = *stripe_ptr.add(1) as usize;
            let i2 = *stripe_ptr.add(2) as usize;
            let i3 = *stripe_ptr.add(3) as usize;
            let i4 = *stripe_ptr.add(4) as usize;
            let i5 = *stripe_ptr.add(5) as usize;
            let i6 = *stripe_ptr.add(6) as usize;
            let i7 = *stripe_ptr.add(7) as usize;
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(ta.add(i0 * 16) as *const __m128i));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(ta.add(i1 * 16) as *const __m128i));
            a2 = _mm_xor_si128(a2, _mm_loadu_si128(ta.add(i2 * 16) as *const __m128i));
            a3 = _mm_xor_si128(a3, _mm_loadu_si128(ta.add(i3 * 16) as *const __m128i));
            a4 = _mm_xor_si128(a4, _mm_loadu_si128(ta.add(i4 * 16) as *const __m128i));
            a5 = _mm_xor_si128(a5, _mm_loadu_si128(ta.add(i5 * 16) as *const __m128i));
            a6 = _mm_xor_si128(a6, _mm_loadu_si128(ta.add(i6 * 16) as *const __m128i));
            a7 = _mm_xor_si128(a7, _mm_loadu_si128(ta.add(i7 * 16) as *const __m128i));
        }
        _mm_storeu_si128(o as *mut __m128i, a0);
        _mm_storeu_si128(o.add(16) as *mut __m128i, a1);
        _mm_storeu_si128(o.add(32) as *mut __m128i, a2);
        _mm_storeu_si128(o.add(48) as *mut __m128i, a3);
        _mm_storeu_si128(o.add(64) as *mut __m128i, a4);
        _mm_storeu_si128(o.add(80) as *mut __m128i, a5);
        _mm_storeu_si128(o.add(96) as *mut __m128i, a6);
        _mm_storeu_si128(o.add(112) as *mut __m128i, a7);
    }
}

/// Fold `tile_stripes` (`1..=TILE_T`) stripes starting at `stripe_base` into
/// `out_slice` covering columns `k_start .. k_start + out_slice.len()`.
#[cfg(target_arch = "x86_64")]
#[inline]
fn fold_tile_into_slice(
    z_packed: &[u8],
    k: usize,
    stripe_base: usize,
    tile_stripes: usize,
    k_start: usize,
    tables: &[F128],
    out_slice: &mut [F128],
) {
    let chunk_len = out_slice.len();
    let full_blocks = chunk_len / BLOCK_K;
    let full_k = full_blocks * BLOCK_K;
    let tables_ptr = tables.as_ptr() as *const u8;
    // SAFETY: `stripe_base + tile_stripes <= n_stripes`, `k_start + chunk_len <= k`.
    let tile_bytes_ptr = unsafe { z_packed.as_ptr().add(stripe_base * k + k_start) };

    if tile_stripes == TILE_T {
        for block_idx in 0..full_blocks {
            let bs = block_idx * BLOCK_K;
            // SAFETY: `bs + 8 <= full_k <= chunk_len`, so both `tile_bytes_ptr`
            // (with stride `k`) and `out_slice` are in bounds; `tables` has
            // `TILE_T * 256` entries.
            unsafe {
                process_block_x86(
                    tile_bytes_ptr,
                    k,
                    bs,
                    tables_ptr,
                    out_slice.as_mut_ptr().add(bs),
                );
            }
        }
    } else {
        for block_idx in 0..full_blocks {
            let bs = block_idx * BLOCK_K;
            // SAFETY: same bounds as above for `tile_stripes` stripes.
            unsafe {
                process_block_x86_partial(
                    tile_bytes_ptr,
                    k,
                    bs,
                    tables_ptr,
                    out_slice.as_mut_ptr().add(bs),
                    tile_stripes,
                );
            }
        }
    }

    if full_k < chunk_len {
        for t in 0..tile_stripes {
            let stripe_off = (stripe_base + t) * k + k_start;
            let table = &tables[t * 256..(t + 1) * 256];
            for i in full_k..chunk_len {
                let z_byte = z_packed[stripe_off + i];
                out_slice[i] += table[z_byte as usize];
            }
        }
    }
}

/// x86 tiled single-matrix partial fold over an arbitrary row prefix
/// `[0, n_rows)` (`n_rows <= n_outer`).
///
/// Handles arbitrary `n_rows` (including 0, partial last 8-row stripes, and
/// trailing `< TILE_T` stripes) and arbitrary `useful_bits` (including
/// non-multiples of `BLOCK_K = 8`) bit-identically to
/// [`crate::lincheck::partial_fold_packed_z_rows_padded`].
///
/// Parallelism and cache blocking adapt to `useful_bits`:
/// - For large `useful_bits` (`>= 16_384`, e.g. `Fp2Mul`'s 4 MB `k = 262_144`
///   accumulator), partitions `out[..useful_bits]` into L2-resident strips
///   (`64–128 KB` each), eliminating per-worker 4 MB allocations, reduction
///   passes, and accumulator DRAM round-trips.
/// - For smaller `useful_bits` (`< 16_384`, where `out` already fits in L1/L2),
///   partitions across `TILE_T`-stripe tiles so each tile's 32 KB sum tables
///   are built once and all cores stay saturated.
#[cfg(target_arch = "x86_64")]
pub fn partial_fold_packed_z_x86_tiled_rows_padded(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    eq_outer: &[F128],
    n_rows: usize,
) -> Vec<F128> {
    let n_log = m - k_log;
    let k = 1usize << k_log;
    let n_outer = 1usize << n_log;
    assert_eq!(z_packed.len(), (1usize << m) / 8);
    assert_eq!(eq_outer.len(), n_outer);
    assert!(n_log >= 3, "need n_outer ≥ 8 for byte stripes");
    assert!(useful_bits <= k);
    assert!(n_rows <= n_outer);

    let n_stripes = n_rows.div_ceil(8);
    if n_stripes == 0 || useful_bits == 0 {
        return vec![F128::ZERO; k];
    }

    let n_tiles = n_stripes.div_ceil(TILE_T);

    if useful_bits >= IBLOCK_MIN_USEFUL_BITS {
        // L2-blocked k-partition: each chunk owns a disjoint 64–128 KB slice of
        // `out`, keeping the accumulator L2-resident across every tile sweep.
        let n_threads = current_num_threads().max(1);
        let raw_chunk = (useful_bits / (n_threads * 2)).clamp(2048, 8192);
        let k_chunk = (raw_chunk + BLOCK_K - 1) & !(BLOCK_K - 1);

        let mut out = vec![F128::ZERO; k];
        out[..useful_bits]
            .par_chunks_mut(k_chunk)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let k_start = chunk_idx * k_chunk;
                let mut tables = vec![F128::ZERO; TILE_T * 256];
                for tile_idx in 0..n_tiles {
                    let stripe_base = tile_idx * TILE_T;
                    let tile_stripes = (n_stripes - stripe_base).min(TILE_T);
                    for t in 0..tile_stripes {
                        let eq_off = 8 * (stripe_base + t);
                        build_sum_table(
                            &eq_outer[eq_off..eq_off + 8],
                            &mut tables[t * 256..(t + 1) * 256],
                        );
                    }
                    fold_tile_into_slice(
                        z_packed,
                        k,
                        stripe_base,
                        tile_stripes,
                        k_start,
                        &tables,
                        out_chunk,
                    );
                }
            });
        return out;
    }

    // Small-k outer-tile partition: per-worker accumulator fits in L1/L2, so
    // distribute tiles across workers and build each tile's tables once.
    let tiles_per_chunk = (n_tiles / 256).max(1);
    let n_chunks = n_tiles.div_ceil(tiles_per_chunk);

    let mut folded = (0..n_chunks)
        .into_par_iter()
        .fold(
            || vec![F128::ZERO; useful_bits],
            |mut out, chunk_idx| {
                let tile_start = chunk_idx * tiles_per_chunk;
                let tile_end = (tile_start + tiles_per_chunk).min(n_tiles);
                let mut tables = vec![F128::ZERO; TILE_T * 256];
                for tile_idx in tile_start..tile_end {
                    let stripe_base = tile_idx * TILE_T;
                    let tile_stripes = (n_stripes - stripe_base).min(TILE_T);
                    for t in 0..tile_stripes {
                        let eq_off = 8 * (stripe_base + t);
                        build_sum_table(
                            &eq_outer[eq_off..eq_off + 8],
                            &mut tables[t * 256..(t + 1) * 256],
                        );
                    }
                    fold_tile_into_slice(
                        z_packed,
                        k,
                        stripe_base,
                        tile_stripes,
                        0,
                        &tables,
                        &mut out,
                    );
                }
                out
            },
        )
        .reduce(
            || vec![F128::ZERO; useful_bits],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += *y;
                }
                a
            },
        );
    folded.resize(k, F128::ZERO);
    folded
}

/// x86 tiled single-matrix partial fold for full-count tables (`n_rows == n_outer`).
#[cfg(target_arch = "x86_64")]
pub fn partial_fold_packed_z_x86_tiled_padded(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    let n_outer = 1usize << (m - k_log);
    partial_fold_packed_z_x86_tiled_rows_padded(z_packed, m, k_log, useful_bits, eq_outer, n_outer)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{lincheck::partial_fold_packed_z_rows_padded, test_rng::Rng};

    /// Bit-exact parity against untiled `partial_fold_packed_z_rows_padded`
    /// across arbitrary `n_rows`, `useful_bits` (including non-multiples of 8),
    /// and both the small-k (oblock) and large-k (L2-blocked iblock) paths.
    #[test]
    fn tiled_rows_matches_untiled_across_arbitrary_n_rows() {
        let mut rng = Rng::new(0x4141_711E);

        // Small-k oblock path: n_outer = 512 (m=15, k_log=6, k=64) and n_outer = 1024 (k=128).
        for &(k_log, n_log) in &[(6usize, 9usize), (7, 10)] {
            let m = k_log + n_log;
            let k = 1usize << k_log;
            let n_outer = 1usize << n_log;
            let mut z_packed = vec![0u8; (1usize << m) / 8];
            rng.fill_bytes(&mut z_packed);
            let eq_outer: Vec<F128> = (0..n_outer).map(|_| rng.f128()).collect();

            let ratio_rows = (n_outer * 413_848) / 524_288;
            for &n_rows in &[
                0usize,
                1,
                7,
                8,
                9,
                63,
                64,
                65,
                255,
                256,
                257,
                ratio_rows,
                n_outer - 1,
                n_outer,
            ] {
                if n_rows > n_outer {
                    continue;
                }
                for &useful_bits in &[0usize, 1, 7, 8, 9, k - 3, k] {
                    let expected = partial_fold_packed_z_rows_padded(
                        &z_packed,
                        m,
                        k_log,
                        useful_bits,
                        &eq_outer,
                        n_rows,
                    );
                    let got = partial_fold_packed_z_x86_tiled_rows_padded(
                        &z_packed,
                        m,
                        k_log,
                        useful_bits,
                        &eq_outer,
                        n_rows,
                    );
                    assert_eq!(
                        got, expected,
                        "oblock mismatch k_log={k_log} n_log={n_log} n_rows={n_rows} useful={useful_bits}"
                    );
                }
            }
        }

        // Large-k L2-blocked iblock path: k_log = 15 (k = 32_768 >= IBLOCK_MIN_USEFUL_BITS), n_log = 8 (n_outer = 256).
        {
            let k_log = 15usize;
            let n_log = 8usize;
            let m = k_log + n_log;
            let k = 1usize << k_log;
            let n_outer = 1usize << n_log;
            let mut z_packed = vec![0u8; (1usize << m) / 8];
            rng.fill_bytes(&mut z_packed);
            let eq_outer: Vec<F128> = (0..n_outer).map(|_| rng.f128()).collect();

            let ratio_rows = (n_outer * 413_848) / 524_288;
            for &n_rows in &[0usize, 1, 7, 8, 9, 63, 64, 65, ratio_rows, 255, 256] {
                for &useful_bits in &[16_384usize, 16_389, k - 5, k] {
                    let expected = partial_fold_packed_z_rows_padded(
                        &z_packed,
                        m,
                        k_log,
                        useful_bits,
                        &eq_outer,
                        n_rows,
                    );
                    let got = partial_fold_packed_z_x86_tiled_rows_padded(
                        &z_packed,
                        m,
                        k_log,
                        useful_bits,
                        &eq_outer,
                        n_rows,
                    );
                    assert_eq!(
                        got, expected,
                        "iblock mismatch n_rows={n_rows} useful={useful_bits}"
                    );
                }
            }
        }
    }
}
