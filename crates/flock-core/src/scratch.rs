//! Process-global pool for the prover's large transient `F128` buffers.
//!
//! Each prove allocates, faults in, and frees several 64–128 MB vectors
//! (the RS codeword, the round-2 fold outputs, the multilinear tail's
//! ping-pong scratch). The allocator returns such allocations to the OS on
//! free (`munmap`), so every prove re-pays soft page faults on first touch
//! and a single-threaded unmap on drop — a few ms per prove at m = 29 that
//! no kernel tuning can parallelize away.
//!
//! The pool recycles those buffers across phases and across proves: `take`
//! hands out a previously-used buffer when one with enough capacity exists,
//! `give` returns a buffer for later reuse. Returned buffers are always fully
//! initialized (recycled buffers may contain stale data from a previous use;
//! cold misses use OS lazy zero pages), so callers still write every slot they
//! depend on, while every returned `Vec<T>` upholds Rust's validity invariant.
//!
//! Steady-state retention is bounded by [`MAX_POOLED`] buffers (~640 MB for
//! the m = 29 prove set). Call [`clear`] to release everything to the OS,
//! e.g. after the last prove of a batch.

use core::{
    mem::{MaybeUninit, size_of},
    ops::Range,
};
use std::{env::var_os, mem::ManuallyDrop, ptr::write_bytes, sync::Mutex};

use rayon::prelude::{IntoParallelRefMutIterator, ParallelIterator, ParallelSliceMut};

use crate::{
    Zeroable, alloc_maybe_uninit_vec, alloc_zeroed_vec, assume_init_vec,
    field::{F128, F256},
    vec_into_maybe_uninit,
};

/// Element-count threshold (`1 << 20` `F128`s = 16 MiB) above which pooled
/// buffers enforce a tight 1.5× capacity window (never hijacked by smaller
/// requests) and support page-level OS release (`MADV_DONTNEED`).
const LARGE_F128_THRESHOLD: usize = 1 << 20;

/// Element-count floor (`1 << 16` `F128`s = 1 MiB) below which untagged buffers
/// are treated as tiny: they are not pooled once large buffers are present and
/// are evicted first so tiny GKR layers never evict multi-GiB buffers.
const TINY_F128_THRESHOLD: usize = 1 << 16;

/// Byte threshold (16 MiB) above which `U8_POOL` enforces a tight 1.5×
/// capacity window so smaller stripes never hijack multi-GiB zerocheck delta
/// buffers.
const LARGE_U8_THRESHOLD: usize = 16 << 20;

/// Minimum byte span (2 MiB) for `MADV_NOHUGEPAGE` advice; smaller buffers
/// cannot occupy a 2 MiB transparent hugepage.
const NOHUGE_MIN_BYTES: usize = 2 << 20;

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod os_mem {
    use core::ffi::{c_int, c_long, c_void};
    use std::sync::OnceLock;

    const MADV_DONTNEED: c_int = 4;
    const MADV_NOHUGEPAGE: c_int = 15;
    const SC_PAGESIZE: c_int = 30;

    unsafe extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        fn sysconf(name: c_int) -> c_long;
    }

    pub(super) fn page_size() -> usize {
        static PAGE: OnceLock<usize> = OnceLock::new();
        *PAGE.get_or_init(|| {
            // SAFETY: `sysconf(_SC_PAGESIZE)` has no memory preconditions.
            let p = unsafe { sysconf(SC_PAGESIZE) };
            if p > 0 && (p as usize).is_power_of_two() {
                p as usize
            } else {
                4096
            }
        })
    }

    /// Strictly interior page-aligned byte range `[aligned_start, aligned_end)`
    /// contained inside `[ptr, ptr + byte_len)`. Returns `None` if no full page
    /// lies strictly inside the allocation.
    pub(super) fn interior_page_range(ptr: *mut u8, byte_len: usize) -> Option<(usize, usize)> {
        let page = page_size();
        let start = ptr as usize;
        let end = start.checked_add(byte_len)?;
        let aligned_start = start.checked_add(page - 1)? & !(page - 1);
        let aligned_end = end & !(page - 1);
        (aligned_end > aligned_start).then_some((aligned_start, aligned_end))
    }

    /// Best-effort `MADV_NOHUGEPAGE` on the strictly interior pages of
    /// `[ptr, ptr + byte_len)`. Does not alter memory contents.
    pub(super) fn advise_nohuge(ptr: *const u8, byte_len: usize) {
        if let Some((start, end)) = interior_page_range(ptr as *mut u8, byte_len) {
            // SAFETY: `[start, end)` is page-aligned and lies strictly within
            // the live allocation; `MADV_NOHUGEPAGE` only updates VMA flags.
            let _ = unsafe { madvise(start as *mut c_void, end - start, MADV_NOHUGEPAGE) };
        }
    }

    /// Discard physical backing pages in the strictly interior page-aligned
    /// range of `[ptr, ptr + byte_len)` via `MADV_DONTNEED`. Returns the
    /// purged byte offsets `(head_end, tail_start)` relative to `ptr` if
    /// `madvise` succeeded (interior bytes now read as zeros on Linux anonymous
    /// memory), or `None` if no full page was purged or `madvise` failed.
    ///
    /// # Safety
    ///
    /// `[ptr, ptr + byte_len)` must be exclusively owned writable memory whose
    /// type permits all-zero bit patterns (`Zeroable`).
    pub(super) unsafe fn purge_interior(ptr: *mut u8, byte_len: usize) -> Option<(usize, usize)> {
        let (start, end) = interior_page_range(ptr, byte_len)?;
        // SAFETY: `[start, end)` is page-aligned, exclusively owned, and
        // strictly interior to the allocation (never touches adjacent objects).
        let rc = unsafe { madvise(start as *mut c_void, end - start, MADV_DONTNEED) };
        if rc == 0 {
            let base = ptr as usize;
            Some((start - base, end - base))
        } else {
            None
        }
    }
}

/// Advise the OS not to back `buf` with 2 MiB transparent hugepages
/// (`MADV_NOHUGEPAGE` on Linux; no-op elsewhere or below 2 MiB). Useful for
/// sparse padded buffers touched in strided slices so untouched regions do not
/// pull in 2 MiB physical pages.
pub fn advise_nohugepage(buf: &[F128]) {
    let bytes = buf.len().saturating_mul(size_of::<F128>());
    if bytes < NOHUGE_MIN_BYTES {
        return;
    }
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    os_mem::advise_nohuge(buf.as_ptr().cast::<u8>(), bytes);
}

/// [`take_f128`] with `MADV_NOHUGEPAGE` advice applied before returning.
pub fn take_f128_nohuge(n: usize) -> Vec<F128> {
    let v = take_f128(n);
    advise_nohugepage(&v);
    v
}

/// [`take_zeroed_f128`] with `MADV_NOHUGEPAGE` advice applied before returning.
pub fn take_zeroed_f128_nohuge(n: usize) -> Vec<F128> {
    let v = take_zeroed_f128(n);
    advise_nohugepage(&v);
    v
}

/// Discard the physical backing pages of a large `F128` buffer (`>= 16 MiB`)
/// via `MADV_DONTNEED` on Linux while leaving its virtual allocation intact.
/// Returns the purged interior byte offsets `(head_bytes, tail_start_bytes)`
/// relative to `v.as_ptr()` when purging succeeded.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn purge_f128_pages(v: &mut Vec<F128>) -> Option<(usize, usize)> {
    let cap_bytes = v.capacity().saturating_mul(size_of::<F128>());
    if v.capacity() < LARGE_F128_THRESHOLD || cap_bytes == 0 {
        return None;
    }
    // SAFETY: `v` is uniquely owned and `F128: Zeroable`, so replacing strictly
    // interior pages with demand-zero pages preserves element validity.
    unsafe { os_mem::purge_interior(v.as_mut_ptr().cast::<u8>(), cap_bytes) }
}

/// Release a buffer back to the scratch pool after discarding its physical
/// backing pages (`MADV_DONTNEED` on Linux for buffers `>= 16 MiB`) so peak
/// RSS drops immediately while preserving virtual mappings (and `NOHUGEPAGE`
/// flags) for later phases.
pub fn release_f128(mut v: Vec<F128>) {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = purge_f128_pages(&mut v);
    give_f128(v);
}

/// Discard the physical backing pages of a large `F128` buffer (`>= 16 MiB`)
/// via `MADV_DONTNEED` on Linux and immediately drop it (do not retain in the
/// pool). Ensures physical RSS drops even if the allocator caches the freed
/// virtual segment.
pub fn drop_and_purge_f128(mut v: Vec<F128>) {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = purge_f128_pages(&mut v);
    drop(v);
}

/// Release a `ZERO_POOL` buffer whose live writes fell inside `dirty`: for
/// large buffers (`>= 16 MiB`) on Linux, discards physical backing pages via
/// `MADV_DONTNEED` and zeroes only the unaligned `< 1 page` head/tail edges so
/// physical RSS drops immediately and the entire buffer remains all-zero;
/// otherwise delegates to [`give_zeroed_f128`].
pub fn release_zeroed_f128(mut v: Vec<F128>, dirty: &[Range<usize>]) {
    if v.capacity() == 0 {
        return;
    }
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    if let Some((head_bytes, tail_start_bytes)) = purge_f128_pages(&mut v) {
        let len = v.len();
        let elem = size_of::<F128>();
        let head_elems = head_bytes.div_ceil(elem).min(len);
        v[..head_elems].fill(F128::ZERO);
        let tail_elem = (tail_start_bytes / elem).min(len);
        v[tail_elem..].fill(F128::ZERO);
        give_zeroed_f128(v, &[]);
        return;
    }
    give_zeroed_f128(v, dirty);
}

/// Pooled scratch buffer tracking its initialized prefix.
///
/// `buf[..init_len]` is guaranteed initialized; `buf[init_len..cap]` may be
/// uninitialized (e.g., spare capacity from `Vec::with_capacity` or a shrunk
/// buffer). On reuse, any gap `init_len..n` is zero-initialized before
/// converting back to `Vec<T>`.
struct PooledBuf<T> {
    buf: Vec<MaybeUninit<T>>,
    init_len: usize,
    tag: u64,
}

impl<T: Zeroable + Send> PooledBuf<T> {
    fn from_vec(v: Vec<T>, tag: u64) -> Self {
        let init_len = v.len();
        Self {
            buf: vec_into_maybe_uninit(v),
            init_len,
            tag,
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Materialize a fully-initialized `Vec<T>` of length `n <= capacity()`.
    /// Zero-initializes only `init_len..n` when `init_len < n`.
    fn into_initialized_vec(mut self, n: usize, par_chunk: usize) -> Vec<T> {
        debug_assert!(n <= self.buf.capacity());
        // SAFETY: `MaybeUninit<T>` requires no initialization and `n <= cap`.
        unsafe { self.buf.set_len(n) };
        if self.init_len < n {
            let gap = &mut self.buf[self.init_len..n];
            if gap.len() >= par_chunk {
                gap.par_chunks_mut(par_chunk).for_each(|c| {
                    // SAFETY: `T: Zeroable`; writing zero bytes initializes every element.
                    unsafe { write_bytes(c.as_mut_ptr(), 0u8, c.len()) };
                });
            } else {
                // SAFETY: `T: Zeroable`; writing zero bytes initializes every element.
                unsafe { write_bytes(gap.as_mut_ptr(), 0u8, gap.len()) };
            }
        }
        // SAFETY: `0..min(init_len, n)` was already initialized and `init_len..n`
        // (when non-empty) was zero-initialized above.
        unsafe { assume_init_vec(self.buf) }
    }
}

/// Pool entries carry a provenance tag (0 = none): a producer that returns a
/// buffer whose byte contents it can vouch for attaches a layout-specific
/// tag; a later taker asking for the SAME tag and exact length receives the
/// buffer with contents intact (a "hit") and may skip rewriting the layout's
/// constant regions. Any other custody event — an untagged take, a
/// different-tag take — clears the tag, so a hit can only ever alias bytes
/// with a buffer that genuinely holds a previous run of the same layout.
static POOL: Mutex<Vec<PooledBuf<F128>>> = Mutex::new(Vec::new());

/// Max buffers retained. The m=29 prove cycle gives ~18 distinct buffers:
/// witness z/a/b, the L0 codeword, zerocheck's 2 fold outputs + 2 ping-pong
/// halves, ring-switch's per-claim rs_eq_ind vectors, b_combined, and
/// the PCS open's working buffers. Pooling ALL of the
/// open stage's transients matters beyond their own reuse: if they were
/// left to malloc while the earlier phases' buffers sat in the pool, the
/// open stage would fault fresh pages every prove (the pool denies malloc
/// the page reuse it would otherwise get from the freed early-phase
/// buffers) — measured as a +24% open_batch regression on M4 before this.
///
/// 48, not 24 (2026-09-06): the m=32 union prove with the AG zerocheck
/// cycles ~25 entries (a dozen small ladder/query buffers plus the big
/// set), so at 24 the pool overflowed EVERY prove and the
/// most-populated-class rule evicted the zerocheck's four
/// capacity-scaled giants (2^25.5 words each) — re-mapped fresh next
/// prove, ~3 GB of page faults per prove. Measured at steady state
/// (`BLAKE3_RUNS=8`, min, same binary): misses 45 → 12 per 9 proves,
/// page reclaims halved, zerocheck+lincheck −45 ms, prove total −47..−71
/// ms; peak RSS unchanged (retention adds idle footprint, not peak).
/// The 2026-07-28 byte-budget experiment below saw nothing because it
/// ranked by bytes rather than lifting the count.
const MAX_POOLED: usize = 48;

/// Take a length-`n` `F128` vector, preferring a pooled buffer (smallest
/// capacity ≥ `n`); falls back to a fresh OS lazy-zeroed allocation.
///
/// Returned elements are always initialized, though recycled buffers hold stale
/// data from a previous use. Callers must write every slot they depend on.
pub fn take_f128(n: usize) -> Vec<F128> {
    if let Some(v) = try_take_f128(n) {
        return v;
    }
    alloc_zeroed_vec(n)
}

/// Pool-only variant of [`take_f128`]: returns `None` instead of falling
/// back to a fresh allocation. Lets callers branch on warm-vs-cold (e.g.
/// the commit prefault skips its page-touch thread when the pool can
/// supply an already-resident buffer).
pub(crate) fn try_take_f128(n: usize) -> Option<Vec<F128>> {
    let mut pool = POOL.lock().unwrap();
    // Prefer `init_len >= n` (avoids zeroing spare capacity), then smallest
    // capacity.
    let better = |cand: &PooledBuf<F128>, cur: &PooledBuf<F128>| -> bool {
        let cand_ready = cand.init_len >= n;
        let cur_ready = cur.init_len >= n;
        (cand_ready && !cur_ready) || (cand_ready == cur_ready && cand.capacity() < cur.capacity())
    };
    let mut best_small: Option<usize> = None;
    let mut best_windowed: Option<usize> = None;
    for (i, entry) in pool.iter().enumerate() {
        let cap = entry.capacity();
        if cap < n {
            continue;
        }
        if cap >= LARGE_F128_THRESHOLD {
            // Large buffers (>= 16 MiB) require a tight <= 1.5x capacity match
            // and never enter the unbounded fallback so smaller requests cannot
            // hijack multi-GiB allocations.
            if cap <= n.saturating_add(n / 2)
                && best_windowed.is_none_or(|b: usize| better(entry, &pool[b]))
            {
                best_windowed = Some(i);
            }
            continue;
        }
        if best_small.is_none_or(|b: usize| better(entry, &pool[b])) {
            best_small = Some(i);
        }
        if cap < 4 * n.max(1) && best_windowed.is_none_or(|b: usize| better(entry, &pool[b])) {
            best_windowed = Some(i);
        }
    }
    let best = best_windowed.or(best_small);
    if let Some(i) = best {
        // Untagged custody: the tag (if any) dies here.
        let entry = pool.swap_remove(i);
        drop(pool);
        if var_os("FLOCK_POOL_TRACE").is_some() {
            eprintln!(
                "      [pool] take_f128 n=2^{:.1} cap=2^{:.1} ({}x)",
                (n as f64).log2(),
                (entry.capacity() as f64).log2(),
                entry.capacity() / n.max(1),
            );
        }
        return Some(entry.into_initialized_vec(n, 1 << 16));
    }
    if var_os("FLOCK_POOL_TRACE").is_some() {
        eprintln!(
            "      [pool] take_f128 n=2^{:.1} MISS (fresh)",
            (n as f64).log2()
        );
    }
    None
}

/// Return a buffer to the pool for reuse. When the pool is full, the
/// smallest-capacity buffer in the most-populated log2 size class is evicted.
pub fn give_f128(v: Vec<F128>) {
    give_f128_tagged(v, 0)
}

/// [`take_f128`] with provenance: returns `(buffer, hit)`. `hit` is true only
/// when the pool held a buffer given back via [`give_f128_tagged`] with this
/// exact `tag` and length `n` — its contents are then EXACTLY the previous
/// producer's output, so layout-constant regions need not be rewritten.
/// On a miss the buffer is ordinary scratch. `tag` 0 never hits.
pub fn take_f128_tagged(n: usize, tag: u64) -> (Vec<F128>, bool) {
    if tag != 0 {
        let mut pool = POOL.lock().unwrap();
        if let Some(i) = pool
            .iter()
            .position(|e| e.tag == tag && e.init_len == n && e.buf.len() == n)
        {
            let entry = pool.swap_remove(i);
            drop(pool);
            // SAFETY: `entry.init_len == n == entry.buf.len()`, so all `n`
            // elements are initialized with the producer's exact contents.
            let v = unsafe { assume_init_vec(entry.buf) };
            return (v, true);
        }
    }
    (take_f128(n), false)
}

/// [`give_f128`]-with-provenance: the caller vouches that `v`'s bytes are a
/// complete output of the layout named by `tag` (see [`take_f128_tagged`]).
pub fn give_f128_tagged(v: Vec<F128>, tag: u64) {
    let cap = v.capacity();
    if cap == 0 {
        return;
    }
    let mut pool = POOL.lock().unwrap();
    // Once large buffers (>= 16 MiB) are resident in the pool, skip pooling
    // tiny untagged buffers (< 1 MiB) so small GKR layers never churn or evict
    // multi-GiB buffers.
    if tag == 0
        && cap < TINY_F128_THRESHOLD
        && pool.iter().any(|e| e.capacity() >= LARGE_F128_THRESHOLD)
    {
        return;
    }
    let entry = PooledBuf::from_vec(v, tag);
    pool.push(entry);
    if pool.len() > MAX_POOLED {
        // Evict any tiny (< 1 MiB) buffer first; otherwise evict from the
        // most-populated log2 size class, breaking ties toward the SMALLEST
        // size class (and smallest buffer within that class).
        if let Some((victim, _)) = pool
            .iter()
            .enumerate()
            .filter(|(_, e)| e.capacity() < TINY_F128_THRESHOLD)
            .min_by_key(|(_, e)| e.capacity())
        {
            pool.swap_remove(victim);
            return;
        }
        let class_of = |c: usize| usize::BITS - c.leading_zeros();
        let mut counts = [0u32; 65];
        for e in pool.iter() {
            counts[class_of(e.capacity()) as usize] += 1;
        }
        let crowded = (0..counts.len())
            .max_by_key(|&k| (counts[k], usize::MAX - k))
            .expect("non-empty");
        let victim = pool
            .iter()
            .enumerate()
            .filter(|(_, e)| class_of(e.capacity()) as usize == crowded)
            .min_by_key(|(_, e)| e.capacity())
            .map(|(i, _)| i)
            .expect("crowded class non-empty");
        pool.swap_remove(victim);
    }
}

/// [`take_f128`] for `F256` buffers, SHARING the F128 pool: an F256 array is
/// layout-identical to twice-as-many F128s (`repr(C)`, two `F128` fields,
/// align 16 — `Layout::array::<F256>(n) == Layout::array::<F128>(2n)`), so
/// the F256 fold chain recycles the same physical buffers the F128 phases
/// cycle (witness, codeword, ping-pong) instead of faulting fresh pages
/// every prove.
pub fn take_f256(n: usize) -> Vec<F256> {
    let n2 = n.checked_mul(2).expect("F256 allocation size overflows");
    if let Some(v) = try_take_f128(n2) {
        // Reinterpreting requires an even F128 capacity so the F256 vec's
        // drop layout (`Layout::array::<F256>(cap/2)`) matches the
        // allocation. Practically every pooled buffer is a power-of-two
        // size; an odd-capacity stray goes back untouched.
        if v.capacity().is_multiple_of(2) {
            let mut v = ManuallyDrop::new(v);
            let (ptr, cap) = (v.as_mut_ptr(), v.capacity());
            // SAFETY: identical allocation layout (even capacity asserted above
            // and layout verified at compile time in `lib.rs`); both types are
            // Copy PODs valid for every bit pattern; `try_take_f128(2 * n)`
            // initialized all `2 * n` `F128` elements, so all `n` `F256`
            // elements are initialized and `n <= cap / 2`.
            return unsafe { Vec::from_raw_parts(ptr.cast::<F256>(), n, cap / 2) };
        }
        give_f128(v);
    }
    alloc_zeroed_vec(n)
}

/// Return an `F256` buffer to the shared pool (see [`take_f256`]).
pub fn give_f256(v: Vec<F256>) {
    let mut v = ManuallyDrop::new(v);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: exact inverse of the reinterpretation in [`take_f256`] —
    // identical allocation layout, initialized POD contents, doubled len/cap
    // in F128 units.
    give_f128(unsafe { Vec::from_raw_parts(ptr.cast::<F128>(), 2 * len, 2 * cap) });
}

// ---------------------------------------------------------------------------
// Zero pool: buffers KNOWN to be all-zero, for the padding-dominant witness
// shapes (every node-shaped circuit prove).
//
// `take_witness_buffers`' FreshZeroed branch used to `alloc_zeroed` fresh
// multi-GiB buffers per prove and never pool them. Early in a process that is
// lazy zero pages and nearly free; once the process has churned tens of GiB,
// `alloc_zeroed` gets recycled arena memory back from the allocator and
// memsets the whole request for real — measured as level-2 witgen going
// 35 → 590 ms in the SAME buffer mode. This pool keeps such buffers alive
// and ZERO: `give_zeroed_f128` re-zeros only the ranges the caller declares
// dirty (untouched lazy pages are never faulted), so a pooled buffer's
// zeroness is an invariant, not a per-take memset.
//
// Keyed by EXACT length: the prove shapes are stable per level, and exact
// matching sidesteps every question about zeroness beyond `len`.
// ---------------------------------------------------------------------------

static ZERO_POOL: Mutex<Vec<Vec<F128>>> = Mutex::new(Vec::new());

/// Max zero-pool buffers retained. A mixed prove cycles 5 per shape (witness
/// z/a/b + the element region pa/pb); the recursion tower runs three shapes
/// (leaf, level-1, level-2), but only the shape being proven cycles — the cap
/// covers two shapes' sets so a level's children and the level itself coexist.
const MAX_POOLED_ZERO: usize = 10;

/// Take a length-`n` all-zero `F128` vector: a pooled buffer of EXACTLY this
/// length when one exists (already zero — no memset, no faults), else a fresh
/// [`crate::alloc_zeroed_vec`] (lazy OS zero pages).
///
/// Return it with [`give_zeroed_f128`], declaring every range that may have
/// been written; the pool's invariant is that stored buffers are all-zero.
pub fn take_zeroed_f128(n: usize) -> Vec<F128> {
    let mut pool = ZERO_POOL.lock().unwrap();
    if let Some(i) = pool.iter().position(|v| v.len() == n) {
        let v = pool.swap_remove(i);
        drop(pool);
        if var_os("FLOCK_POOL_TRACE").is_some() {
            eprintln!("      [pool] take_zeroed n=2^{:.1} HIT", (n as f64).log2());
        }
        return v;
    }
    drop(pool);
    if var_os("FLOCK_POOL_TRACE").is_some() {
        eprintln!(
            "      [pool] take_zeroed n=2^{:.1} MISS (fresh lazy-zero)",
            (n as f64).log2()
        );
    }
    alloc_zeroed_vec(n)
}

/// Return an all-zero-except-`dirty` buffer to the zero pool: re-zero exactly
/// the declared `dirty` ranges (parallel memset — resident pages only, since
/// a range that was written is resident and one that was not needs no write),
/// then store the buffer with its zeroness remembered.
///
/// The caller CERTIFIES that every write since [`take_zeroed_f128`] fell
/// inside `dirty`; a stray write outside them would poison the pool. The two
/// callers make this structural rather than promised: the union witness
/// buffers only ever hand out their slot blocks (`slot_dests` carves exactly
/// those, borrow-checked), and `copy_live_region` writes exactly the live
/// spans its give-back re-zeros. Debug builds verify the invariant outright.
pub fn give_zeroed_f128(mut v: Vec<F128>, dirty: &[Range<usize>]) {
    if v.capacity() == 0 {
        return;
    }
    for r in dirty {
        v[r.start..r.end]
            .par_chunks_mut(1 << 16)
            .for_each(|c| c.fill(F128::ZERO));
    }
    debug_assert!(
        v.iter().all(|w| w.is_zero()),
        "a zero-pool give-back held nonzero words outside its declared dirty \
         ranges — the caller's dirty accounting is unsound"
    );
    let mut pool = ZERO_POOL.lock().unwrap();
    pool.push(v);
    if pool.len() > MAX_POOLED_ZERO {
        // Evict the smallest buffer: large ones are the expensive ones to
        // re-fault and re-zero (same rationale as `give_f128`).
        let victim = pool
            .iter()
            .enumerate()
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
            .expect("pool non-empty");
        pool.swap_remove(victim);
    }
}

// ---------------------------------------------------------------------------
// Byte pool, for the lincheck stripe.
//
// The stripe is the drivers' fourth output and is as large as the packed
// witness itself (134 MB at m = 30). `vec![0u8; n]` gets zero pages from the
// OS cheaply, but every page still soft-faults on first touch during the
// transpose — measured at ~0.8 ms per 134 MB, paid on every prove. Recycling
// resident buffers removes that; callers zero only the region they do not
// write (the stripe's per-group tail rows), which is a few percent.
// ---------------------------------------------------------------------------

static U8_POOL: Mutex<Vec<PooledBuf<u8>>> = Mutex::new(Vec::new());

/// Max byte buffers retained. One stripe per slot in flight, plus headroom.
const MAX_POOLED_U8: usize = 4;

/// Take a length-`n` byte vector, preferring a pooled buffer (preferring
/// `init_len >= n`, then smallest capacity ≥ `n`); falls back to a fresh
/// OS lazy-zeroed allocation.
///
/// Returned bytes are always initialized, though recycled buffers may hold
/// stale bytes from a previous use. Callers must write or explicitly zero
/// every byte they depend on.
pub fn take_u8(n: usize) -> Vec<u8> {
    let mut pool = U8_POOL.lock().unwrap();
    let better = |cand: &PooledBuf<u8>, cur: &PooledBuf<u8>| -> bool {
        let cand_ready = cand.init_len >= n;
        let cur_ready = cur.init_len >= n;
        (cand_ready && !cur_ready) || (cand_ready == cur_ready && cand.capacity() < cur.capacity())
    };
    let mut best: Option<usize> = None;
    for (i, entry) in pool.iter().enumerate() {
        let cap = entry.capacity();
        if cap < n {
            continue;
        }
        // Large byte buffers (>= 16 MiB) require a tight <= 1.5x capacity
        // window so smaller stripes never hijack multi-GiB zerocheck delta
        // buffers.
        if cap >= LARGE_U8_THRESHOLD && cap > n.saturating_add(n / 2) {
            continue;
        }
        if best.is_none_or(|b| better(entry, &pool[b])) {
            best = Some(i);
        }
    }
    if let Some(i) = best {
        let entry = pool.swap_remove(i);
        drop(pool);
        return entry.into_initialized_vec(n, 1 << 20);
    }
    drop(pool);
    alloc_zeroed_vec(n)
}

/// Return a byte buffer for reuse. Smallest-capacity eviction.
pub fn give_u8(v: Vec<u8>) {
    if v.capacity() == 0 {
        return;
    }
    let entry = PooledBuf::from_vec(v, 0);
    let mut pool = U8_POOL.lock().unwrap();
    pool.push(entry);
    if pool.len() > MAX_POOLED_U8 {
        let smallest = pool
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.capacity())
            .map(|(i, _)| i)
            .expect("pool non-empty");
        pool.swap_remove(smallest);
    }
}

/// Pre-warm the pool for proves at witness size `2^m`: allocate and
/// first-touch the full prove-cycle buffer set once, in parallel, then park
/// it in the pool. Called from the per-hash Setup constructors, this moves
/// ALL page-fault cost off the prove path — including the first prove — so
/// proving performs no memory-management syscalls on any machine. (This is
/// the machine-independent alternative to overlapping the faults with other
/// work: a race between fault cost and the hiding window flips sign across
/// machines; eliminated work doesn't.)
///
/// The set (sizes in F128s): 2^(m-6)-class — L0 codeword, zerocheck round-2
/// a/b, open-stage codeword ping-pong ×2 → 5 buffers; 2^(m-7)-class — witness
/// z/a/b, zerocheck tail ping-pong ×2, open-stage transients, rs_eq_ind ×2,
/// b_combined → 11 buffers. ~1.1 GB resident at m = 29; release with
/// [`clear`].
///
/// Sized for a UNIFORM buffer set, i.e. the single-table paths where the
/// padded `m` drives every class. The merged/union path is not uniform in
/// `m` (its commit/open stack is count-derived, not capacity-derived); a
/// union-shaped prewarm would list per-class sets via `prewarm_sets`. The one
/// that existed was deleted with the union probes that called it.
pub fn prewarm_prover(m: usize) {
    prewarm_sets(&[(m, 5, 11)]);
}

/// Byte budget for first-touched prewarm pages. Prewarming is only ever a
/// win while the touched set stays comfortably resident: past that the OS
/// starts compressing and reclaiming, and the prewarm costs more than the
/// faults it was meant to remove. MEASURED on the m30 load (one-shot prove,
/// median of 3): touching the full padded-`m` set reads 10.6 GB / 399 ms at
/// nu = 16, 21 GB / 477 ms at nu = 17 and 45 GB / 604 ms at nu = 18 — against
/// 450-460 ms for no prewarm at all. So the win inverts between 10 and 21 GB
/// on a 36 GB box; 8 GB keeps a margin and preserves every tier that was
/// already winning.
const PREWARM_BUDGET_BYTES: usize = 8 << 30;

/// Allocate and first-touch `(m, n_large, n_small)` buffer sets in order,
/// stopping once the cumulative touched bytes would exceed
/// [`PREWARM_BUDGET_BYTES`]. Earlier sets have priority, so callers list the
/// always-worth-it ones first. Buffers allocated past the budget are skipped
/// entirely rather than allocated-but-untouched: an untouched pooled buffer
/// would still be handed out by `take` and fault during the prove, which is
/// exactly the cost this is trying to place off the prove path.
fn prewarm_sets(sets: &[(usize, usize, usize)]) {
    let mut bufs: Vec<Vec<MaybeUninit<F128>>> = Vec::new();
    let mut budget = PREWARM_BUDGET_BYTES;
    let w = size_of::<F128>();
    for &(m, n_large, n_small) in sets {
        if m < 7 {
            continue;
        }
        for (count, len) in [(n_large, 1usize << (m - 6)), (n_small, 1usize << (m - 7))] {
            for _ in 0..count {
                let bytes = len * w;
                if bytes > budget {
                    break;
                }
                budget -= bytes;
                let buf = match try_take_f128(len) {
                    Some(v) => vec_into_maybe_uninit(v),
                    None => alloc_maybe_uninit_vec(len),
                };
                bufs.push(buf);
            }
        }
    }
    // First-touch and zero-initialize every page of every buffer across all
    // cores before converting to `Vec<F128>`.
    bufs.par_iter_mut().for_each(|b| {
        b.par_chunks_mut(1 << 16).for_each(|chunk| {
            // SAFETY: `F128` is `Zeroable`; writing zero bytes initializes every slot.
            unsafe { write_bytes(chunk.as_mut_ptr(), 0u8, chunk.len()) }
        });
    });
    for b in bufs {
        // SAFETY: every element in `0..b.len()` was zero-initialized above.
        give_f128(unsafe { assume_init_vec(b) });
    }
}

/// Release every pooled buffer back to the OS.
pub fn clear() {
    POOL.lock().unwrap().clear();
    U8_POOL.lock().unwrap().clear();
    ZERO_POOL.lock().unwrap().clear();
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard};

    use crate::{
        field::F256,
        scratch::{
            F128, LARGE_F128_THRESHOLD, LARGE_U8_THRESHOLD, MAX_POOLED, POOL,
            TINY_F128_THRESHOLD, clear, drop_and_purge_f128, give_f128, give_f128_tagged,
            give_f256, give_u8, give_zeroed_f128, prewarm_sets, release_f128, release_zeroed_f128,
            take_f128, take_f128_nohuge, take_f128_tagged, take_f256, take_u8, take_zeroed_f128,
            take_zeroed_f128_nohuge,
        },
    };

    /// The pool is process-global and these tests `clear()` it, so they must
    /// not interleave with each other (one test's clear between another's
    /// give and take hands back a fresh allocation — seen on the x86 CI leg).
    fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn cold_takes_are_initialized_and_readable() {
        let _serial = serial();
        clear();
        let f128 = take_f128(1024);
        assert_eq!(f128.len(), 1024);
        assert!(f128.iter().all(|w| w.is_zero()));
        let f256 = take_f256(512);
        assert_eq!(f256.len(), 512);
        assert!(f256.iter().all(|w| *w == F256::ZERO));
        let bytes = take_u8(4096);
        assert_eq!(bytes.len(), 4096);
        assert!(bytes.iter().all(|&b| b == 0));
        clear();
    }

    #[test]
    fn take_reuses_given_buffer() {
        let _serial = serial();
        clear();
        let mut v = take_f128(1024);
        for slot in v.iter_mut() {
            *slot = F128 { lo: 7, hi: 9 };
        }
        let ptr = v.as_ptr();
        give_f128(v);
        // Smaller request within the pool window gets the same allocation back.
        let v2 = take_f128(512);
        assert_eq!(v2.as_ptr(), ptr);
        assert_eq!(v2.len(), 512);
        assert!(v2.iter().all(|&w| w == F128 { lo: 7, hi: 9 }));
        clear();
    }

    #[test]
    fn shrink_then_regrow_initializes_gap() {
        let _serial = serial();
        clear();
        let mut v = take_f128(1024);
        for slot in v.iter_mut() {
            *slot = F128 { lo: 11, hi: 22 };
        }
        let ptr = v.as_ptr();
        give_f128(v);
        // Take a smaller prefix, then give it back (recording init_len = 256).
        let shrunk = take_f128(256);
        assert_eq!(shrunk.as_ptr(), ptr);
        give_f128(shrunk);
        // Regrow to full capacity: 0..256 preserved, 256..1024 zero-initialized.
        let regrown = take_f128(1024);
        assert_eq!(regrown.as_ptr(), ptr);
        assert_eq!(regrown.len(), 1024);
        assert!(regrown[..256].iter().all(|&w| w == F128 { lo: 11, hi: 22 }));
        assert!(regrown[256..].iter().all(|w| w.is_zero()));
        clear();
    }

    #[test]
    fn give_with_spare_capacity_initializes_uninit_tail() {
        let _serial = serial();
        clear();
        let mut v: Vec<F128> = Vec::with_capacity(512);
        v.push(F128 { lo: 1, hi: 2 });
        let ptr = v.as_ptr();
        give_f128(v);
        let taken = take_f128(512);
        assert_eq!(taken.as_ptr(), ptr);
        assert_eq!(taken[0], F128 { lo: 1, hi: 2 });
        assert!(taken[1..].iter().all(|w| w.is_zero()));

        // Zero-length Vec with spare capacity.
        let empty_cap: Vec<F128> = Vec::with_capacity(256);
        let ptr2 = empty_cap.as_ptr();
        give_f128(empty_cap);
        let taken2 = take_f128(256);
        assert_eq!(taken2.as_ptr(), ptr2);
        assert!(taken2.iter().all(|w| w.is_zero()));
        clear();
    }

    #[test]
    fn take_f256_even_and_odd_capacity() {
        let _serial = serial();
        clear();
        // Even capacity F128 buffer is reused for F256 and round-trips back.
        let even = vec![F128 { lo: 3, hi: 4 }; 512];
        let even_ptr = even.as_ptr();
        give_f128(even);
        let v256 = take_f256(256);
        assert_eq!(v256.as_ptr().cast::<F128>(), even_ptr);
        assert_eq!(v256.len(), 256);
        assert!(v256.iter().all(|w| w.c0 == F128 { lo: 3, hi: 4 } && w.c1 == F128 { lo: 3, hi: 4 }));
        give_f256(v256);
        let back = take_f128(512);
        assert_eq!(back.as_ptr(), even_ptr);

        // Odd capacity F128 buffer is declined by take_f256 and returned to pool.
        clear();
        let mut odd = Vec::with_capacity(513);
        odd.resize(513, F128 { lo: 5, hi: 6 });
        let odd_ptr = odd.as_ptr();
        assert_eq!(odd.capacity(), 513);
        give_f128(odd);
        let v256_fresh = take_f256(256);
        assert_ne!(v256_fresh.as_ptr().cast::<F128>(), odd_ptr);
        assert!(v256_fresh.iter().all(|w| *w == F256::ZERO));
        // Odd buffer is still available for F128 takes.
        let reclaimed = take_f128(513);
        assert_eq!(reclaimed.as_ptr(), odd_ptr);
        clear();
    }

    #[test]
    fn take_f128_tagged_hit_and_miss() {
        let _serial = serial();
        clear();
        let mut v = take_f128(256);
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = F128 { lo: i as u64, hi: 99 };
        }
        let ptr = v.as_ptr();
        give_f128_tagged(v, 0xCAFE);

        // Wrong tag misses (and does not claim the tagged buffer as a hit).
        let (miss_buf, hit) = take_f128_tagged(256, 0xBEEF);
        assert!(!hit);
        // Untagged fallback reused the buffer, stripping its tag.
        assert_eq!(miss_buf.as_ptr(), ptr);
        give_f128_tagged(miss_buf, 0xCAFE);

        // Exact tag + exact len hits and preserves contents.
        let (hit_buf, hit) = take_f128_tagged(256, 0xCAFE);
        assert!(hit);
        assert_eq!(hit_buf.as_ptr(), ptr);
        assert_eq!(hit_buf[42], F128 { lo: 42, hi: 99 });

        // Wrong length misses even with matching tag.
        give_f128_tagged(hit_buf, 0xCAFE);
        let (wrong_len, hit) = take_f128_tagged(128, 0xCAFE);
        assert!(!hit);
        assert_eq!(wrong_len.len(), 128);

        // Tag 0 never hits.
        give_f128_tagged(wrong_len, 0);
        let (_, hit) = take_f128_tagged(128, 0);
        assert!(!hit);
        clear();
    }

    #[test]
    fn take_u8_spare_capacity_initializes_tail() {
        let _serial = serial();
        clear();
        let mut v: Vec<u8> = Vec::with_capacity(4096);
        v.extend_from_slice(&[0xAB; 128]);
        let ptr = v.as_ptr();
        give_u8(v);
        let taken = take_u8(4096);
        assert_eq!(taken.as_ptr(), ptr);
        assert_eq!(taken.len(), 4096);
        assert!(taken[..128].iter().all(|&b| b == 0xAB));
        assert!(taken[128..].iter().all(|&b| b == 0));
        clear();
    }

    #[test]
    fn prewarm_sets_initializes_buffers() {
        let _serial = serial();
        clear();
        prewarm_sets(&[(10, 1, 1)]);
        let big = take_f128(1 << 4);
        assert!(big.iter().all(|w| w.is_zero()));
        let small = take_f128(1 << 3);
        assert!(small.iter().all(|w| w.is_zero()));
        clear();
    }

    #[test]
    fn zero_pool_round_trips_rezeroed_buffers() {
        let _serial = serial();
        clear();
        let mut v = take_zeroed_f128(1024);
        assert!(v.iter().all(|w| w.is_zero()), "fresh take is zero");
        // Dirty two disjoint ranges, declare them, and take the buffer back.
        for i in 100..200 {
            v[i] = F128 { lo: 1, hi: 2 };
        }
        for i in 700..1024 {
            v[i] = F128 { lo: 3, hi: 4 };
        }
        let ptr = v.as_ptr();
        give_zeroed_f128(v, &[100..200, 700..1024]);
        let v2 = take_zeroed_f128(1024);
        assert_eq!(v2.as_ptr(), ptr, "exact-length key returns the buffer");
        assert!(v2.iter().all(|w| w.is_zero()), "give-back re-zeroed it");
        // A different length misses and allocates fresh.
        let v3 = take_zeroed_f128(512);
        assert!(v3.iter().all(|w| w.is_zero()));
        assert_ne!(v3.as_ptr(), ptr);
        clear();
    }

    #[test]
    fn pool_is_bounded() {
        let _serial = serial();
        clear();
        for _ in 0..(MAX_POOLED + 4) {
            give_f128(take_f128(16));
        }
        assert!(POOL.lock().unwrap().len() <= MAX_POOLED);
        clear();
    }

    #[test]
    fn large_f128_buffers_are_never_hijacked_by_smaller_requests() {
        let _serial = serial();
        clear();
        // Pool a 3M-element (48 MiB) buffer.
        let big_n = 3 * LARGE_F128_THRESHOLD;
        let big = take_f128(big_n);
        let big_ptr = big.as_ptr();
        give_f128(big);

        // 1M (3x smaller), 1.5M (2x smaller), and tiny 1024 requests must NOT
        // hijack the 48 MiB buffer.
        let r_small = take_f128(1024);
        assert_ne!(r_small.as_ptr(), big_ptr);
        let r_third = take_f128(LARGE_F128_THRESHOLD);
        assert_ne!(r_third.as_ptr(), big_ptr);
        let r_half = take_f128(LARGE_F128_THRESHOLD + LARGE_F128_THRESHOLD / 2);
        assert_ne!(r_half.as_ptr(), big_ptr);

        // 2M request is within 1.5x (3M <= 2M + 1M) and reuses the 48 MiB buffer.
        let r_fit = take_f128(2 * LARGE_F128_THRESHOLD);
        assert_eq!(r_fit.as_ptr(), big_ptr);
        clear();
    }

    #[test]
    fn large_u8_buffers_are_never_hijacked_by_smaller_requests() {
        let _serial = serial();
        clear();
        // Pool a 48 MiB byte buffer (simulating zerocheck deltas).
        let big_n = 3 * LARGE_U8_THRESHOLD;
        let big = take_u8(big_n);
        let big_ptr = big.as_ptr();
        give_u8(big);

        // Small (1 MiB), 16 MiB (3x), and 24 MiB (2x) requests must NOT hijack it.
        let r_tiny = take_u8(1 << 20);
        assert_ne!(r_tiny.as_ptr(), big_ptr);
        let r_third = take_u8(LARGE_U8_THRESHOLD);
        assert_ne!(r_third.as_ptr(), big_ptr);
        let r_half = take_u8(LARGE_U8_THRESHOLD + LARGE_U8_THRESHOLD / 2);
        assert_ne!(r_half.as_ptr(), big_ptr);

        // 32 MiB request is within 1.5x (48 MiB <= 32 + 16) and reuses it.
        let r_fit = take_u8(2 * LARGE_U8_THRESHOLD);
        assert_eq!(r_fit.as_ptr(), big_ptr);
        clear();
    }

    #[test]
    fn tiny_buffers_do_not_evict_large_buffers_and_ties_evict_smaller_class() {
        let _serial = serial();
        clear();
        // Park a 16 MiB buffer, then flood with tiny (< 1 MiB) buffers.
        let big = take_f128(LARGE_F128_THRESHOLD);
        let big_ptr = big.as_ptr();
        give_f128(big);
        for k in 0..(MAX_POOLED + 16) {
            give_f128(vec![F128::ZERO; 1 << (k % 12)]);
        }
        // The 16 MiB buffer must still be in the pool untouched.
        let reclaimed = take_f128(LARGE_F128_THRESHOLD);
        assert_eq!(reclaimed.as_ptr(), big_ptr);
        assert!(POOL.lock().unwrap().is_empty());

        // Tie-breaking across non-tiny size classes: fill MAX_POOLED with
        // equal counts in two classes (1 MiB vs 2 MiB) plus 1 extra 1 MiB.
        clear();
        let c_small = TINY_F128_THRESHOLD; // 1 MiB
        let c_mid = TINY_F128_THRESHOLD * 2; // 2 MiB
        let half = MAX_POOLED / 2;
        for _ in 0..half {
            give_f128(vec![F128::ZERO; c_small]);
        }
        let mut mid_ptrs = Vec::with_capacity(half);
        for _ in 0..half {
            let v = vec![F128::ZERO; c_mid];
            mid_ptrs.push(v.as_ptr());
            give_f128(v);
        }
        // Push one more buffer in a 3rd class (4 MiB): classes c_small and c_mid
        // tie at `half` entries each; eviction must pick the SMALLER class (c_small),
        // keeping every c_mid buffer resident.
        let c_big = TINY_F128_THRESHOLD * 4;
        let big3 = vec![F128::ZERO; c_big];
        let big3_ptr = big3.as_ptr();
        give_f128(big3);
        {
            let pool = POOL.lock().unwrap();
            assert_eq!(pool.len(), MAX_POOLED);
            let mid_kept = pool.iter().filter(|e| e.capacity() == c_mid).count();
            let small_kept = pool.iter().filter(|e| e.capacity() == c_small).count();
            assert_eq!(mid_kept, half, "larger tied class must not be evicted");
            assert_eq!(small_kept, half - 1, "smaller tied class must be evicted");
            assert!(pool.iter().any(|e| e.buf.as_ptr().cast::<F128>() == big3_ptr));
        }
        clear();
    }

    #[test]
    fn nohuge_and_purge_release_helpers_preserve_validity() {
        let _serial = serial();
        clear();
        let mut v = take_f128_nohuge(LARGE_F128_THRESHOLD);
        assert_eq!(v.len(), LARGE_F128_THRESHOLD);
        v[0] = F128 { lo: 1, hi: 2 };
        v[LARGE_F128_THRESHOLD / 2] = F128 { lo: 3, hi: 4 };
        let ptr = v.as_ptr();
        release_f128(v);
        let v2 = take_f128(LARGE_F128_THRESHOLD);
        assert_eq!(v2.as_ptr(), ptr);
        // Interior page was purged on Linux (now zero) and remains valid F128.
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        assert_eq!(v2[LARGE_F128_THRESHOLD / 2], F128::ZERO);
        drop_and_purge_f128(v2);

        // Zero-pool purge release keeps entire buffer all-zero.
        let mut z = take_zeroed_f128_nohuge(LARGE_F128_THRESHOLD);
        z[0] = F128 { lo: 9, hi: 9 };
        z[LARGE_F128_THRESHOLD / 2] = F128 { lo: 8, hi: 8 };
        z[LARGE_F128_THRESHOLD - 1] = F128 { lo: 7, hi: 7 };
        let z_ptr = z.as_ptr();
        release_zeroed_f128(z, &[0..LARGE_F128_THRESHOLD]);
        let z2 = take_zeroed_f128(LARGE_F128_THRESHOLD);
        assert_eq!(z2.as_ptr(), z_ptr);
        assert!(z2.iter().all(|w| w.is_zero()));
        clear();
    }
}
