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
    mem::{MaybeUninit, align_of, size_of},
    ops::{Deref, DerefMut, Range},
    ptr::NonNull,
};
use std::{
    env::var_os,
    mem::ManuallyDrop,
    ptr::write_bytes,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use rayon::prelude::{IntoParallelRefMutIterator, ParallelIterator, ParallelSliceMut};

use crate::{
    Zeroable, alloc_maybe_uninit_vec, alloc_zeroed_vec, assume_init_vec,
    field::{F128, F256},
    merkle::Hash,
    vec_into_maybe_uninit,
};

/// Element-count threshold (`1 << 20` `F128`s = 16 MiB) above which pooled
/// buffers enforce a tight 1.5× capacity window for un-purged entries, purge
/// physical backing pages on [`give_f128`] / [`release_f128`] / [`drop_and_purge_f128`],
/// and never get hijacked by sub-threshold (`< 16 MiB`) requests.
const LARGE_F128_THRESHOLD: usize = 1 << 20;

/// Element-count threshold (`1 << 28` `F128`s = 4 GiB) above which
/// [`give_f128`] and [`release_zeroed_f128`] automatically discard physical
/// backing pages via `MADV_DONTNEED` (outside any pool lock). Keeping `< 4 GiB`
/// buffers pre-faulted avoids kernel page-fault/TLB storms while multi-GiB
/// allocations (`>= 4 GiB`, or explicit [`release_f128`]/[`drop_and_purge_f128`])
/// return physical RSS immediately.
const PURGE_F128_THRESHOLD: usize = 1 << 28;

/// Maximum un-purged large (`>= LARGE_F128_THRESHOLD`) element capacity kept
/// warm and pre-faulted inside `POOL` (`1 << 28` `F128`s = 4 GiB).
const MAX_UNPURGED_LARGE_ELEMS: usize = 1 << 28;

/// Maximum number of large (`>= LARGE_F128_THRESHOLD`) buffers retained in `POOL`.
const MAX_POOLED_LARGE: usize = 32;

/// Maximum cumulative virtual capacity (in `F128` elements: `2 << 30` = 32 GiB)
/// of large buffers retained in `POOL`. Excess large entries are evicted and
/// dropped outside `POOL.lock()`.
const MAX_POOLED_LARGE_ELEMS: usize = 2 << 30;

/// Element-count floor (`1 << 16` `F128`s = 1 MiB) below which untagged buffers
/// are treated as tiny: they are not pooled once large buffers are present and
/// are evicted first so tiny GKR layers never evict multi-GiB buffers.
const TINY_F128_THRESHOLD: usize = 1 << 16;

/// Byte threshold (16 MiB) above which `U8_POOL` enforces a tight 1.5×
/// capacity window so smaller stripes never hijack multi-GiB zerocheck delta
/// buffers.
const LARGE_U8_THRESHOLD: usize = 16 << 20;

/// Byte threshold (512 MiB) above which `give_u8` discards backing pages via
/// `MADV_DONTNEED`.
const PURGE_U8_THRESHOLD: usize = 512 << 20;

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

/// Discard the physical backing pages of an `F128` buffer whose capacity is at
/// least `min_elems` via `MADV_DONTNEED` on Linux while leaving its virtual
/// allocation intact. Returns the purged interior byte offsets
/// `(head_bytes, tail_start_bytes)` relative to `v.as_ptr()` when purging
/// succeeded.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn purge_f128_pages(v: &mut Vec<F128>, min_elems: usize) -> Option<(usize, usize)> {
    let cap_bytes = v.capacity().saturating_mul(size_of::<F128>());
    if v.capacity() < min_elems || cap_bytes == 0 {
        return None;
    }
    // SAFETY: `v` is uniquely owned and `F128: Zeroable`, so replacing strictly
    // interior pages with demand-zero pages preserves element validity.
    unsafe { os_mem::purge_interior(v.as_mut_ptr().cast::<u8>(), cap_bytes) }
}

/// Discard the physical backing pages of a `u8` buffer whose capacity is at
/// least `min_bytes` via `MADV_DONTNEED` on Linux while leaving its virtual
/// allocation intact.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn purge_u8_pages(v: &mut Vec<u8>, min_bytes: usize) -> Option<(usize, usize)> {
    let cap_bytes = v.capacity();
    if cap_bytes < min_bytes || cap_bytes == 0 {
        return None;
    }
    // SAFETY: `v` is uniquely owned and `u8: Zeroable`, so replacing strictly
    // interior pages with demand-zero pages preserves element validity.
    unsafe { os_mem::purge_interior(v.as_mut_ptr(), cap_bytes) }
}

/// Release a buffer back to the scratch pool, discarding physical backing pages
/// (`MADV_DONTNEED` on Linux, outside `POOL.lock()`) for large buffers
/// (`>= 16 MiB`) so peak RSS drops immediately between sequential phases.
pub fn release_f128(v: Vec<F128>) {
    give_f128_inner(v, 0, true, LARGE_F128_THRESHOLD);
}

/// Discard the physical backing pages of a large `F128` buffer (`>= 16 MiB`)
/// via `MADV_DONTNEED` on Linux and immediately drop it (do not retain in the
/// pool). Ensures physical RSS drops even if the allocator caches the freed
/// virtual segment.
pub fn drop_and_purge_f128(mut v: Vec<F128>) {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = purge_f128_pages(&mut v, LARGE_F128_THRESHOLD);
    drop(v);
}

/// Release a `ZERO_POOL` buffer whose live writes fell inside `dirty`: for
/// multi-GiB buffers (`>= 1 GiB`) on Linux, discards physical backing pages via
/// `MADV_DONTNEED` and zeroes only the unaligned `< 1 page` head/tail edges so
/// physical RSS drops immediately and the entire buffer remains all-zero;
/// otherwise delegates to [`give_zeroed_f128`].
pub fn release_zeroed_f128(mut v: Vec<F128>, dirty: &[Range<usize>]) {
    if v.capacity() == 0 {
        return;
    }
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    if let Some((head_bytes, tail_start_bytes)) = purge_f128_pages(&mut v, PURGE_F128_THRESHOLD) {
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
    purged: bool,
}

impl<T: Zeroable + Send> PooledBuf<T> {
    fn from_vec(v: Vec<T>, tag: u64, purged: bool) -> Self {
        let init_len = v.len();
        Self {
            buf: vec_into_maybe_uninit(v),
            init_len,
            tag,
            purged,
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

/// Inner `F128` pool state (wrapped in a global `Mutex` for production and
/// instantiated locally in unit tests to stay isolated from concurrent tests).
struct F128Pool {
    entries: Vec<PooledBuf<F128>>,
}

impl F128Pool {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn try_take_entry(&mut self, n: usize) -> Option<PooledBuf<F128>> {
        // Prefer `init_len >= n` (avoids zeroing spare capacity), then smallest
        // capacity.
        let better = |cand: &PooledBuf<F128>, cur: &PooledBuf<F128>| -> bool {
            let cand_ready = cand.init_len >= n;
            let cur_ready = cur.init_len >= n;
            (cand_ready && !cur_ready)
                || (cand_ready == cur_ready && cand.capacity() < cur.capacity())
        };
        let mut best_small: Option<usize> = None;
        let mut best_windowed: Option<usize> = None;
        let mut best_purged_large: Option<usize> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            let cap = entry.capacity();
            if cap < n {
                continue;
            }
            if cap >= LARGE_F128_THRESHOLD {
                // Large buffers (>= 16 MiB) are never hijacked by < 16 MiB requests.
                if n < LARGE_F128_THRESHOLD {
                    continue;
                }
                // Un-purged large buffers require a tight <= 1.5x capacity match.
                if cap <= n.saturating_add(n / 2) {
                    if best_windowed.is_none_or(|b: usize| better(entry, &self.entries[b])) {
                        best_windowed = Some(i);
                    }
                } else if entry.purged
                    && cap <= n.saturating_mul(4)
                    && best_purged_large.is_none_or(|b: usize| {
                        let cur = &self.entries[b];
                        entry.capacity() < cur.capacity()
                            || (entry.capacity() == cur.capacity() && better(entry, cur))
                    })
                {
                    // Purged large buffers have 0 physical RSS on untouched tail pages,
                    // so halving/sequential phases can reuse them up to 4x without
                    // stacking distinct size classes.
                    best_purged_large = Some(i);
                }
                continue;
            }
            if best_small.is_none_or(|b: usize| better(entry, &self.entries[b])) {
                best_small = Some(i);
            }
            if cap < 4 * n.max(1)
                && best_windowed.is_none_or(|b: usize| better(entry, &self.entries[b]))
            {
                best_windowed = Some(i);
            }
        }
        best_windowed
            .or(best_purged_large)
            .or(best_small)
            .map(|i| self.entries.swap_remove(i))
    }

    fn try_take_tagged_entry(&mut self, n: usize, tag: u64) -> Option<PooledBuf<F128>> {
        if tag == 0 {
            return None;
        }
        let i = self
            .entries
            .iter()
            .position(|e| e.tag == tag && e.init_len == n && e.buf.len() == n)?;
        Some(self.entries.swap_remove(i))
    }

    #[cfg(test)]
    fn give_tagged(&mut self, v: Vec<F128>, tag: u64) {
        let _ = self.give_tagged_collect_evicted(v, tag, false);
    }

    fn unpurged_large_elems(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| !e.purged && e.capacity() >= LARGE_F128_THRESHOLD)
            .map(|e| e.capacity())
            .sum()
    }

    fn give_tagged_collect_evicted(
        &mut self,
        v: Vec<F128>,
        tag: u64,
        purged: bool,
    ) -> Vec<PooledBuf<F128>> {
        let mut evicted = Vec::new();
        let cap = v.capacity();
        if cap == 0 {
            return evicted;
        }
        // Once large buffers (>= 16 MiB) are resident in the pool, skip pooling
        // tiny untagged buffers (< 1 MiB) so small GKR layers never churn or evict
        // multi-GiB buffers.
        if tag == 0
            && cap < TINY_F128_THRESHOLD
            && self
                .entries
                .iter()
                .any(|e| e.capacity() >= LARGE_F128_THRESHOLD)
        {
            evicted.push(PooledBuf::from_vec(v, tag, purged));
            return evicted;
        }
        self.entries.push(PooledBuf::from_vec(v, tag, purged));

        // Cap total large virtual buffers & cumulative virtual capacity so sequential
        // size classes do not pin unbounded address space in the pool.
        loop {
            let large_count = self
                .entries
                .iter()
                .filter(|e| e.capacity() >= LARGE_F128_THRESHOLD)
                .count();
            let large_elems: usize = self
                .entries
                .iter()
                .filter(|e| e.capacity() >= LARGE_F128_THRESHOLD)
                .map(|e| e.capacity())
                .sum();
            if large_count <= MAX_POOLED_LARGE && large_elems <= MAX_POOLED_LARGE_ELEMS {
                break;
            }
            if let Some((victim, _)) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.capacity() >= LARGE_F128_THRESHOLD)
                .min_by_key(|(_, e)| e.capacity())
            {
                evicted.push(self.entries.swap_remove(victim));
            } else {
                break;
            }
        }

        while self.entries.len() > MAX_POOLED {
            // Evict any tiny (< 1 MiB) buffer first; otherwise evict from the
            // most-populated log2 size class, breaking ties toward the SMALLEST
            // size class (and smallest buffer within that class).
            if let Some((victim, _)) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.capacity() < TINY_F128_THRESHOLD)
                .min_by_key(|(_, e)| e.capacity())
            {
                evicted.push(self.entries.swap_remove(victim));
                continue;
            }
            let class_of = |c: usize| usize::BITS - c.leading_zeros();
            let mut counts = [0u32; 65];
            for e in self.entries.iter() {
                counts[class_of(e.capacity()) as usize] += 1;
            }
            let crowded = (0..counts.len())
                .max_by_key(|&k| (counts[k], usize::MAX - k))
                .expect("non-empty");
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| class_of(e.capacity()) as usize == crowded)
                .min_by_key(|(_, e)| e.capacity())
                .map(|(i, _)| i)
                .expect("crowded class non-empty");
            evicted.push(self.entries.swap_remove(victim));
        }
        evicted
    }
}

/// Pool entries carry a provenance tag (0 = none): a producer that returns a
/// buffer whose byte contents it can vouch for attaches a layout-specific
/// tag; a later taker asking for the SAME tag and exact length receives the
/// buffer with contents intact (a "hit") and may skip rewriting the layout's
/// constant regions. Any other custody event — an untagged take, a
/// different-tag take — clears the tag, so a hit can only ever alias bytes
/// with a buffer that genuinely holds a previous run of the same layout.
static POOL: Mutex<F128Pool> = Mutex::new(F128Pool::new());

/// Max buffers retained.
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
    let entry = POOL.lock().unwrap().try_take_entry(n);
    if let Some(entry) = entry {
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

#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod slab_os {
    use core::ffi::{c_int, c_long, c_void};
    use std::sync::OnceLock;

    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 2;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: c_int = 0x20;
    #[cfg(target_os = "linux")]
    const MAP_NORESERVE: c_int = 0x4000;
    #[cfg(target_os = "macos")]
    const MAP_ANONYMOUS: c_int = 0x1000;
    #[cfg(target_os = "macos")]
    const MAP_NORESERVE: c_int = 0;
    const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;

    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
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

    /// Reserve a contiguous virtual address span with `PROT_NONE` (zero physical
    /// commit charge until `commit_range` enables `PROT_READ | PROT_WRITE`).
    pub(super) unsafe fn reserve_virtual(bytes: usize) -> Option<*mut u8> {
        // SAFETY: anonymous `PROT_NONE` mapping reserves virtual address space only.
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                bytes,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            None
        } else {
            Some(ptr.cast::<u8>())
        }
    }

    /// Enable read/write access on a page-aligned subrange of a `reserve_virtual` span.
    pub(super) unsafe fn commit_range(base: *mut u8, offset: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        // SAFETY: `[base + offset, base + offset + len)` lies inside the reserved mapping.
        let rc = unsafe { mprotect(base.add(offset).cast::<c_void>(), len, PROT_READ | PROT_WRITE) };
        rc == 0
    }

    pub(super) unsafe fn unmap_virtual(base: *mut u8, bytes: usize) {
        if !base.is_null() && bytes > 0 {
            // SAFETY: `base..base + bytes` was created by `reserve_virtual`.
            let _ = unsafe { munmap(base.cast::<c_void>(), bytes) };
        }
    }
}

/// Return a buffer to the pool for reuse. Buffers above [`PURGE_F128_THRESHOLD`]
/// (or exceeding [`MAX_UNPURGED_LARGE_ELEMS`]) purge physical backing pages via
/// `MADV_DONTNEED` outside any pool lock.
pub fn give_f128(v: Vec<F128>) {
    give_f128_inner(v, 0, true, PURGE_F128_THRESHOLD);
}

fn give_f128_inner(mut v: Vec<F128>, tag: u64, allow_purge: bool, min_purge_elems: usize) {
    if v.capacity() == 0 {
        return;
    }
    let mut purged = false;
    if allow_purge {
        let should_purge = if v.capacity() >= min_purge_elems {
            true
        } else if v.capacity() >= LARGE_F128_THRESHOLD {
            let cur_unpurged = POOL.lock().unwrap().unpurged_large_elems();
            cur_unpurged.saturating_add(v.capacity()) > MAX_UNPURGED_LARGE_ELEMS
        } else {
            false
        };
        if should_purge {
            #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
            if purge_f128_pages(&mut v, LARGE_F128_THRESHOLD).is_some() {
                purged = true;
            }
        }
    }
    let evicted = POOL
        .lock()
        .unwrap()
        .give_tagged_collect_evicted(v, tag, purged);
    drop(evicted);
}

/// [`take_f128`] with provenance: returns `(buffer, hit)`. `hit` is true only
/// when the pool held a buffer given back via [`give_f128_tagged`] with this
/// exact `tag` and length `n` — its contents are then EXACTLY the previous
/// producer's output, so layout-constant regions need not be rewritten.
/// On a miss the buffer is ordinary scratch. `tag` 0 never hits.
pub fn take_f128_tagged(n: usize, tag: u64) -> (Vec<F128>, bool) {
    if tag != 0
        && let Some(entry) = POOL.lock().unwrap().try_take_tagged_entry(n, tag)
    {
        // SAFETY: `entry.init_len == n == entry.buf.len()`, so all `n`
        // elements are initialized with the producer's exact contents.
        let v = unsafe { assume_init_vec(entry.buf) };
        return (v, true);
    }
    (take_f128(n), false)
}

/// [`give_f128`]-with-provenance: the caller vouches that `v`'s bytes are a
/// complete output of the layout named by `tag` (see [`take_f128_tagged`]).
pub fn give_f128_tagged(v: Vec<F128>, tag: u64) {
    give_f128_inner(v, tag, true, PURGE_F128_THRESHOLD);
}

static PERSISTENT_Q: Mutex<Vec<PooledBuf<F128>>> = Mutex::new(Vec::new());
const MAX_PERSISTENT_Q: usize = 2;

/// Take a length-`n` `F128` buffer from the dedicated persistent `q` slot
/// (never purged via `MADV_DONTNEED` and never hijacked by transient `POOL`
/// allocations), falling back to a fresh zeroed allocation on the first prove.
pub fn take_f128_persistent(n: usize) -> Vec<F128> {
    if n >= LARGE_F128_THRESHOLD {
        let picked = {
            let mut q_pool = PERSISTENT_Q.lock().unwrap();
            let mut best: Option<usize> = None;
            for (i, entry) in q_pool.iter().enumerate() {
                let cap = entry.capacity();
                if cap >= n
                    && cap <= n.saturating_add(n / 2)
                    && best.is_none_or(|b| cap < q_pool[b].capacity())
                {
                    best = Some(i);
                }
            }
            best.map(|i| q_pool.swap_remove(i))
        };
        if let Some(entry) = picked {
            return entry.into_initialized_vec(n, 1 << 16);
        }
    }
    alloc_zeroed_vec(n)
}

/// Return the persistent `q` witness buffer without `MADV_DONTNEED` purging,
/// keeping its backing pages warm across samples without occupying `POOL`.
pub fn give_f128_persistent(v: Vec<F128>) {
    if v.capacity() < LARGE_F128_THRESHOLD {
        give_f128(v);
        return;
    }
    let evicted = {
        let mut q_pool = PERSISTENT_Q.lock().unwrap();
        q_pool.push(PooledBuf::from_vec(v, 0, false));
        let mut evicted = Vec::new();
        while q_pool.len() > MAX_PERSISTENT_Q {
            if let Some((victim, _)) = q_pool.iter().enumerate().min_by_key(|(_, e)| e.capacity()) {
                evicted.push(q_pool.swap_remove(victim));
            } else {
                break;
            }
        }
        evicted
    };
    drop(evicted);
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
    let evicted = {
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
            Some(pool.swap_remove(victim))
        } else {
            None
        }
    };
    drop(evicted);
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

/// Inner byte-pool state (isolated locally in unit tests).
struct U8Pool {
    entries: Vec<PooledBuf<u8>>,
}

impl U8Pool {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn try_take_entry(&mut self, n: usize) -> Option<PooledBuf<u8>> {
        let better = |cand: &PooledBuf<u8>, cur: &PooledBuf<u8>| -> bool {
            let cand_ready = cand.init_len >= n;
            let cur_ready = cur.init_len >= n;
            (cand_ready && !cur_ready)
                || (cand_ready == cur_ready && cand.capacity() < cur.capacity())
        };
        let mut best: Option<usize> = None;
        for (i, entry) in self.entries.iter().enumerate() {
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
            if best.is_none_or(|b| better(entry, &self.entries[b])) {
                best = Some(i);
            }
        }
        best.map(|i| self.entries.swap_remove(i))
    }

    #[cfg(test)]
    fn give(&mut self, v: Vec<u8>) {
        let _ = self.give_collect_evicted(v);
    }

    fn give_collect_evicted(&mut self, v: Vec<u8>) -> Option<PooledBuf<u8>> {
        if v.capacity() == 0 {
            return None;
        }
        self.entries.push(PooledBuf::from_vec(v, 0, false));
        if self.entries.len() > MAX_POOLED_U8 {
            let smallest = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.capacity())
                .map(|(i, _)| i)
                .expect("pool non-empty");
            return Some(self.entries.swap_remove(smallest));
        }
        None
    }
}

static U8_POOL: Mutex<U8Pool> = Mutex::new(U8Pool::new());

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
    if let Some(entry) = U8_POOL.lock().unwrap().try_take_entry(n) {
        return entry.into_initialized_vec(n, 1 << 20);
    }
    alloc_zeroed_vec(n)
}

/// Return a byte buffer for reuse, purging large buffers (`>= 16 MiB`)
/// outside the pool lock. Smallest-capacity eviction.
pub fn give_u8(mut v: Vec<u8>) {
    if v.capacity() == 0 {
        return;
    }
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = purge_u8_pages(&mut v, PURGE_U8_THRESHOLD);
    let evicted = U8_POOL.lock().unwrap().give_collect_evicted(v);
    drop(evicted);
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
        // Prewarmed buffers intentionally remain resident (not purged).
        give_f128_inner(unsafe { assume_init_vec(b) }, 0, false, PURGE_F128_THRESHOLD);
    }
}

// ---------------------------------------------------------------------------
// Persistent Merkle hash pool (non-purged) for long-lived `ProverData.merkle_tree`.
// ---------------------------------------------------------------------------

/// Element-count threshold (`1 << 19` `Hash`es = 16 MiB) above which `HASH_POOL`
/// enforces a tight 1.5× capacity window and refuses sub-threshold hijacks.
const LARGE_HASH_THRESHOLD: usize = 1 << 19;

/// Maximum number of `Vec<Hash>` buffers retained in `HASH_POOL`.
const MAX_POOLED_HASH: usize = 16;

/// Maximum cumulative capacity (in `Hash` elements: `1 << 29` = 16 GiB) retained
/// in `HASH_POOL`.
const MAX_POOLED_HASH_ELEMS: usize = 1 << 29;

struct HashPool {
    entries: Vec<PooledBuf<Hash>>,
}

impl HashPool {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn try_take_entry(&mut self, n: usize) -> Option<PooledBuf<Hash>> {
        let better = |cand: &PooledBuf<Hash>, cur: &PooledBuf<Hash>| -> bool {
            let cand_ready = cand.init_len >= n;
            let cur_ready = cur.init_len >= n;
            (cand_ready && !cur_ready)
                || (cand_ready == cur_ready && cand.capacity() < cur.capacity())
        };
        let mut best: Option<usize> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            let cap = entry.capacity();
            if cap < n {
                continue;
            }
            if cap >= LARGE_HASH_THRESHOLD {
                if n < LARGE_HASH_THRESHOLD || cap > n.saturating_add(n / 2) {
                    continue;
                }
            } else if cap >= 4 * n.max(1) {
                continue;
            }
            if best.is_none_or(|b| better(entry, &self.entries[b])) {
                best = Some(i);
            }
        }
        best.map(|i| self.entries.swap_remove(i))
    }

    fn give_collect_evicted(&mut self, v: Vec<Hash>) -> Vec<PooledBuf<Hash>> {
        let mut evicted = Vec::new();
        if v.capacity() == 0 {
            return evicted;
        }
        self.entries.push(PooledBuf::from_vec(v, 0, false));
        loop {
            let total_elems: usize = self.entries.iter().map(|e| e.capacity()).sum();
            if self.entries.len() <= MAX_POOLED_HASH && total_elems <= MAX_POOLED_HASH_ELEMS {
                break;
            }
            if let Some((victim, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.capacity())
            {
                evicted.push(self.entries.swap_remove(victim));
            } else {
                break;
            }
        }
        evicted
    }
}

static HASH_POOL: Mutex<HashPool> = Mutex::new(HashPool::new());

/// Take a length-`n` `Hash` vector from the persistent non-purged `HASH_POOL`,
/// falling back to a fresh OS lazy-zeroed allocation. Recycled buffers may hold
/// stale bytes; callers must overwrite every element they read.
pub fn take_hash(n: usize) -> Vec<Hash> {
    if let Some(entry) = HASH_POOL.lock().unwrap().try_take_entry(n) {
        return entry.into_initialized_vec(n, 1 << 15);
    }
    alloc_zeroed_vec(n)
}

/// Return a `Hash` vector to the persistent non-purged `HASH_POOL`.
pub fn give_hash(v: Vec<Hash>) {
    if v.capacity() == 0 {
        return;
    }
    let evicted = HASH_POOL.lock().unwrap().give_collect_evicted(v);
    drop(evicted);
}

// ---------------------------------------------------------------------------
// Persistent contiguous virtual `ScratchSlab` for transient phase buffers.
// ---------------------------------------------------------------------------

const SLAB_ALIGN_BYTES: usize = 64;
const SLAB_COMMIT_CHUNK_BYTES: usize = 2 << 20;

struct ScratchSlab {
    base: *mut u8,
    reserve_bytes: usize,
    committed_bytes: usize,
    used_top: usize,
    ever_used_top: usize,
    active_allocs: usize,
    free_ranges: Vec<(usize, usize)>,
}

// SAFETY: `ScratchSlab` owns its disjoint virtual address reservation and is
// synchronized by `SCRATCH_SLAB: Mutex<ScratchSlab>`.
unsafe impl Send for ScratchSlab {}

impl ScratchSlab {
    const fn new() -> Self {
        Self {
            base: core::ptr::null_mut(),
            reserve_bytes: 0,
            committed_bytes: 0,
            used_top: 0,
            ever_used_top: 0,
            active_allocs: 0,
            free_ranges: Vec::new(),
        }
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn ensure_reserved(&mut self) -> bool {
        if !self.base.is_null() {
            return true;
        }
        #[cfg(target_pointer_width = "64")]
        let candidates: &[usize] = &[128 << 30, 64 << 30, 32 << 30, 16 << 30, 4 << 30];
        #[cfg(not(target_pointer_width = "64"))]
        let candidates: &[usize] = &[];

        for &bytes in candidates {
            // SAFETY: reserving `PROT_NONE` anonymous virtual space.
            if let Some(ptr) = unsafe { slab_os::reserve_virtual(bytes) } {
                self.base = ptr;
                self.reserve_bytes = bytes;
                self.committed_bytes = 0;
                self.used_top = 0;
                self.ever_used_top = 0;
                self.free_ranges.clear();
                return true;
            }
        }
        false
    }

    #[cfg(not(all(
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    fn ensure_reserved(&mut self) -> bool {
        false
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn ensure_committed(&mut self, needed_top: usize) -> bool {
        if needed_top <= self.committed_bytes {
            return true;
        }
        if needed_top > self.reserve_bytes {
            return false;
        }
        let page = slab_os::page_size();
        let gran = if needed_top >= SLAB_COMMIT_CHUNK_BYTES {
            SLAB_COMMIT_CHUNK_BYTES.max(page)
        } else {
            page
        };
        let target = needed_top.next_multiple_of(gran).min(self.reserve_bytes);
        // SAFETY: `self.base` is reserved up to `self.reserve_bytes >= target`.
        if !unsafe { slab_os::commit_range(self.base, self.committed_bytes, target - self.committed_bytes) } {
            return false;
        }
        self.committed_bytes = target;
        true
    }

    #[cfg(not(all(
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    fn ensure_committed(&mut self, _needed_top: usize) -> bool {
        false
    }

    fn alloc<T>(&mut self, n: usize) -> Option<(NonNull<T>, usize, usize, bool)> {
        if n == 0 {
            return None;
        }
        debug_assert!(align_of::<T>() <= SLAB_ALIGN_BYTES);
        let byte_len = n.checked_mul(size_of::<T>())?;
        let size = byte_len.max(SLAB_ALIGN_BYTES).next_multiple_of(SLAB_ALIGN_BYTES);

        if !self.ensure_reserved() {
            return None;
        }

        // Lowest-address first-fit over coalesced free ranges.
        if let Some(idx) = self.free_ranges.iter().position(|&(s, e)| e - s >= size) {
            let (start, end) = self.free_ranges[idx];
            if end - start == size {
                self.free_ranges.remove(idx);
            } else {
                self.free_ranges[idx].0 = start + size;
            }
            self.active_allocs += 1;
            // SAFETY: `start + size <= used_top <= committed_bytes`, and `start` is
            // 64-byte aligned (`>= align_of::<T>()`).
            let ptr = unsafe { NonNull::new_unchecked(self.base.add(start).cast::<T>()) };
            return Some((ptr, start, size, false));
        }

        let start = self.used_top;
        let new_top = start.checked_add(size)?;
        if !self.ensure_committed(new_top) {
            return None;
        }
        let is_fresh_zero = start >= self.ever_used_top;
        self.used_top = new_top;
        self.ever_used_top = self.ever_used_top.max(new_top);
        self.active_allocs += 1;
        // SAFETY: `new_top <= committed_bytes`, `start` is 64-byte aligned.
        let ptr = unsafe { NonNull::new_unchecked(self.base.add(start).cast::<T>()) };
        Some((ptr, start, size, is_fresh_zero))
    }

    fn free(&mut self, start: usize, size: usize) {
        let end = start + size;
        self.active_allocs -= 1;
        if end == self.used_top {
            self.used_top = start;
            while let Some(&(_, last_end)) = self.free_ranges.last() {
                if last_end == self.used_top {
                    let (last_start, _) = self.free_ranges.pop().unwrap();
                    self.used_top = last_start;
                } else {
                    break;
                }
            }
            return;
        }
        let pos = self.free_ranges.partition_point(|&(s, _)| s < start);
        let merge_prev = pos > 0 && self.free_ranges[pos - 1].1 == start;
        let merge_next = pos < self.free_ranges.len() && end == self.free_ranges[pos].0;
        match (merge_prev, merge_next) {
            (true, true) => {
                self.free_ranges[pos - 1].1 = self.free_ranges[pos].1;
                self.free_ranges.remove(pos);
            }
            (true, false) => {
                self.free_ranges[pos - 1].1 = end;
            }
            (false, true) => {
                self.free_ranges[pos].0 = start;
            }
            (false, false) => {
                self.free_ranges.insert(pos, (start, end));
            }
        }
    }

    fn clear(&mut self) {
        if self.active_allocs == 0 && !self.base.is_null() {
            #[cfg(all(
                any(target_os = "linux", target_os = "macos"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            // SAFETY: `active_allocs == 0`, so no live `SlabBuf` aliases `self.base`.
            unsafe {
                slab_os::unmap_virtual(self.base, self.reserve_bytes);
            }
            self.base = core::ptr::null_mut();
            self.reserve_bytes = 0;
            self.committed_bytes = 0;
            self.used_top = 0;
            self.ever_used_top = 0;
            self.free_ranges.clear();
        }
    }
}

static SCRATCH_SLAB: Mutex<ScratchSlab> = Mutex::new(ScratchSlab::new());
static SLAB_SCOPE_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// RAII scope activating persistent [`ScratchSlab`] sub-allocations even for
/// sub-threshold transient phase buffers.
pub struct SlabScope {
    _private: (),
}

impl Drop for SlabScope {
    fn drop(&mut self) {
        SLAB_SCOPE_DEPTH.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Activate a [`ScratchSlab`] scope for the lifetime of the returned guard.
pub fn enter_slab_scope() -> SlabScope {
    SLAB_SCOPE_DEPTH.fetch_add(1, Ordering::AcqRel);
    SlabScope { _private: () }
}

/// Whether a [`SlabScope`] is currently active.
pub fn slab_active() -> bool {
    SLAB_SCOPE_DEPTH.load(Ordering::Acquire) > 0
}

/// Total physical/virtual bytes committed in the persistent [`ScratchSlab`].
pub fn slab_committed_bytes() -> usize {
    SCRATCH_SLAB.lock().unwrap().committed_bytes
}

/// Currently active high-water byte cursor inside [`ScratchSlab`].
pub fn slab_used_bytes() -> usize {
    SCRATCH_SLAB.lock().unwrap().used_top
}

/// Element types supported by [`SlabBuf`], with fallback pooling when running
/// outside an active [`SlabScope`] or if virtual slab reservation is unavailable.
pub trait SlabElement: Zeroable + Send + Sync + 'static {
    fn slab_min_elems() -> usize;
    fn take_fallback(n: usize, zeroed: bool) -> Vec<Self>;
    fn give_fallback(v: Vec<Self>);
}

impl SlabElement for F128 {
    fn slab_min_elems() -> usize {
        LARGE_F128_THRESHOLD
    }
    fn take_fallback(n: usize, zeroed: bool) -> Vec<Self> {
        let mut v = take_f128(n);
        if zeroed {
            if n >= 1 << 16 {
                v.par_chunks_mut(1 << 16).for_each(|c| c.fill(F128::ZERO));
            } else {
                v.fill(F128::ZERO);
            }
        }
        v
    }
    fn give_fallback(v: Vec<Self>) {
        give_f128(v);
    }
}

impl SlabElement for F256 {
    fn slab_min_elems() -> usize {
        LARGE_F128_THRESHOLD / 2
    }
    fn take_fallback(n: usize, zeroed: bool) -> Vec<Self> {
        let mut v = take_f256(n);
        if zeroed {
            if n >= 1 << 15 {
                v.par_chunks_mut(1 << 15).for_each(|c| c.fill(F256::ZERO));
            } else {
                v.fill(F256::ZERO);
            }
        }
        v
    }
    fn give_fallback(v: Vec<Self>) {
        give_f256(v);
    }
}

impl SlabElement for u8 {
    fn slab_min_elems() -> usize {
        LARGE_U8_THRESHOLD
    }
    fn take_fallback(n: usize, zeroed: bool) -> Vec<Self> {
        let mut v = take_u8(n);
        if zeroed {
            if n >= 1 << 20 {
                v.par_chunks_mut(1 << 20).for_each(|c| c.fill(0));
            } else {
                v.fill(0);
            }
        }
        v
    }
    fn give_fallback(v: Vec<Self>) {
        give_u8(v);
    }
}

/// Scoped buffer sliced from the persistent non-purged [`ScratchSlab`] (or
/// falling back to the global scratch pool outside an active [`SlabScope`] for
/// small test allocations). Automatically returns its range on drop without
/// `MADV_DONTNEED`.
pub struct SlabBuf<T: SlabElement> {
    inner: SlabBufInner<T>,
}

enum SlabBufInner<T: SlabElement> {
    Empty,
    Vec(Vec<T>),
    Slab {
        ptr: NonNull<T>,
        len: usize,
        offset: usize,
        size: usize,
    },
}

// SAFETY: `SlabBuf` exclusively owns either a `Vec<T>` or a disjoint range of
// the `ScratchSlab` mapping, and `T: Send + Sync`.
unsafe impl<T: SlabElement> Send for SlabBuf<T> {}
unsafe impl<T: SlabElement> Sync for SlabBuf<T> {}

impl<T: SlabElement> SlabBuf<T> {
    /// Construct a zero-length buffer without touching the slab or pool.
    pub const fn empty() -> Self {
        Self {
            inner: SlabBufInner::Empty,
        }
    }

    pub fn len(&self) -> usize {
        match &self.inner {
            SlabBufInner::Empty => 0,
            SlabBufInner::Vec(v) => v.len(),
            SlabBufInner::Slab { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Wrap an existing `Vec<T>` as a `SlabBuf<T>` (returning it via
    /// `T::give_fallback` on drop).
    pub fn from_vec(v: Vec<T>) -> Self {
        if v.capacity() == 0 {
            Self::empty()
        } else {
            Self {
                inner: SlabBufInner::Vec(v),
            }
        }
    }

    /// Shorten the logical view of the buffer to `min(self.len(), new_len)`.
    /// For slab-backed buffers the full underlying slab slice is still returned
    /// on drop.
    pub fn truncate(&mut self, new_len: usize) {
        match &mut self.inner {
            SlabBufInner::Empty => {}
            SlabBufInner::Vec(v) => v.truncate(new_len),
            SlabBufInner::Slab { len, .. } => {
                *len = (*len).min(new_len);
            }
        }
    }

    /// Release the underlying slab slice or fallback vector immediately, leaving
    /// an empty buffer that can be reassigned later.
    pub fn release(&mut self) {
        *self = Self::empty();
    }
}

impl<T: SlabElement> From<Vec<T>> for SlabBuf<T> {
    fn from(v: Vec<T>) -> Self {
        Self::from_vec(v)
    }
}

impl<T: SlabElement + core::fmt::Debug> core::fmt::Debug for SlabBuf<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T: SlabElement + PartialEq> PartialEq for SlabBuf<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: SlabElement + PartialEq> PartialEq<[T]> for SlabBuf<T> {
    fn eq(&self, other: &[T]) -> bool {
        &**self == other
    }
}

impl<T: SlabElement + PartialEq> PartialEq<Vec<T>> for SlabBuf<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        &**self == other.as_slice()
    }
}

impl<T: SlabElement + PartialEq> PartialEq<SlabBuf<T>> for Vec<T> {
    fn eq(&self, other: &SlabBuf<T>) -> bool {
        self.as_slice() == &**other
    }
}

impl<'a, T: SlabElement> IntoIterator for &'a SlabBuf<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T: SlabElement> IntoIterator for &'a mut SlabBuf<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T: SlabElement> Deref for SlabBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match &self.inner {
            SlabBufInner::Empty => &[],
            SlabBufInner::Vec(v) => v.as_slice(),
            SlabBufInner::Slab { ptr, len, .. } => unsafe {
                // SAFETY: `[ptr, ptr + len)` is exclusively owned and initialized.
                core::slice::from_raw_parts(ptr.as_ptr(), *len)
            },
        }
    }
}

impl<T: SlabElement> DerefMut for SlabBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.inner {
            SlabBufInner::Empty => &mut [],
            SlabBufInner::Vec(v) => v.as_mut_slice(),
            SlabBufInner::Slab { ptr, len, .. } => unsafe {
                // SAFETY: `[ptr, ptr + len)` is exclusively owned and initialized.
                core::slice::from_raw_parts_mut(ptr.as_ptr(), *len)
            },
        }
    }
}

impl<T: SlabElement> Drop for SlabBuf<T> {
    fn drop(&mut self) {
        match core::mem::replace(&mut self.inner, SlabBufInner::Empty) {
            SlabBufInner::Empty => {}
            SlabBufInner::Vec(v) => T::give_fallback(v),
            SlabBufInner::Slab { offset, size, .. } => {
                SCRATCH_SLAB.lock().unwrap().free(offset, size);
            }
        }
    }
}

/// Allocate a transient `SlabBuf<T>` of length `n` from the persistent
/// `ScratchSlab` (when `slab_active()` or `n >= T::slab_min_elems()`), falling
/// back to the pool otherwise. Contents may be stale; callers must write every
/// element they depend on.
pub fn slab_take<T: SlabElement>(n: usize) -> SlabBuf<T> {
    slab_take_inner::<T>(n, false)
}

/// Zero-initialized counterpart to [`slab_take`]; fresh OS slab pages skip
/// redundant zeroing while reused slab slices are zeroed in parallel.
pub fn slab_take_zeroed<T: SlabElement>(n: usize) -> SlabBuf<T> {
    slab_take_inner::<T>(n, true)
}

fn slab_take_inner<T: SlabElement>(n: usize, zeroed: bool) -> SlabBuf<T> {
    if n == 0 {
        return SlabBuf::empty();
    }
    if (slab_active() || n >= T::slab_min_elems())
        && let Some((ptr, offset, size, is_fresh_zero)) = SCRATCH_SLAB.lock().unwrap().alloc::<T>(n)
    {
        let mut buf = SlabBuf {
            inner: SlabBufInner::Slab {
                ptr,
                len: n,
                offset,
                size,
            },
        };
        if zeroed && !is_fresh_zero {
            let par_chunk = (1usize << 20) / size_of::<T>().max(1);
            if n >= par_chunk {
                buf.par_chunks_mut(par_chunk).for_each(|c| {
                    // SAFETY: `T: Zeroable`, zero bytes initialize all elements.
                    unsafe { write_bytes(c.as_mut_ptr(), 0u8, c.len()) };
                });
            } else {
                // SAFETY: `T: Zeroable`, zero bytes initialize all elements.
                unsafe { write_bytes(buf.as_mut_ptr(), 0u8, n) };
            }
        }
        return buf;
    }
    SlabBuf {
        inner: SlabBufInner::Vec(T::take_fallback(n, zeroed)),
    }
}

/// Shorthand for [`slab_take::<F128>`].
pub fn slab_take_f128(n: usize) -> SlabBuf<F128> {
    slab_take::<F128>(n)
}

/// Shorthand for [`slab_take_zeroed::<F128>`].
pub fn slab_take_zeroed_f128(n: usize) -> SlabBuf<F128> {
    slab_take_zeroed::<F128>(n)
}

/// Release every pooled buffer back to the OS.
pub fn clear() {
    POOL.lock().unwrap().clear();
    PERSISTENT_Q.lock().unwrap().clear();
    U8_POOL.lock().unwrap().clear();
    ZERO_POOL.lock().unwrap().clear();
    HASH_POOL.lock().unwrap().clear();
    SCRATCH_SLAB.lock().unwrap().clear();
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use crate::{
        alloc_zeroed_vec, assume_init_vec,
        field::F256,
        scratch::{
            F128, F128Pool, HashPool, LARGE_F128_THRESHOLD, LARGE_HASH_THRESHOLD,
            LARGE_U8_THRESHOLD, MAX_POOLED, ScratchSlab, TINY_F128_THRESHOLD, U8Pool,
            advise_nohugepage, drop_and_purge_f128, enter_slab_scope, give_zeroed_f128,
            prewarm_sets, release_f128, release_zeroed_f128, slab_take_f128,
            slab_take_zeroed_f128, take_f128, take_f128_nohuge, take_zeroed_f128,
            take_zeroed_f128_nohuge,
        },
    };

    fn pool_take_f128(pool: &mut F128Pool, n: usize) -> Vec<F128> {
        match pool.try_take_entry(n) {
            Some(entry) => entry.into_initialized_vec(n, 1 << 16),
            None => alloc_zeroed_vec(n),
        }
    }

    fn pool_take_f128_tagged(pool: &mut F128Pool, n: usize, tag: u64) -> (Vec<F128>, bool) {
        if let Some(entry) = pool.try_take_tagged_entry(n, tag) {
            // SAFETY: `try_take_tagged_entry` guarantees `init_len == n == buf.len()`.
            return (unsafe { assume_init_vec(entry.buf) }, true);
        }
        (pool_take_f128(pool, n), false)
    }

    fn pool_take_f256(pool: &mut F128Pool, n: usize) -> Vec<F256> {
        let n2 = n.checked_mul(2).unwrap();
        if let Some(entry) = pool.try_take_entry(n2) {
            let v = entry.into_initialized_vec(n2, 1 << 16);
            if v.capacity().is_multiple_of(2) {
                let mut v = ManuallyDrop::new(v);
                let (ptr, cap) = (v.as_mut_ptr(), v.capacity());
                return unsafe { Vec::from_raw_parts(ptr.cast::<F256>(), n, cap / 2) };
            }
            pool.give_tagged(v, 0);
        }
        alloc_zeroed_vec(n)
    }

    fn pool_give_f256(pool: &mut F128Pool, v: Vec<F256>) {
        let mut v = ManuallyDrop::new(v);
        let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
        pool.give_tagged(
            unsafe { Vec::from_raw_parts(ptr.cast::<F128>(), 2 * len, 2 * cap) },
            0,
        );
    }

    fn pool_take_u8(pool: &mut U8Pool, n: usize) -> Vec<u8> {
        match pool.try_take_entry(n) {
            Some(entry) => entry.into_initialized_vec(n, 1 << 20),
            None => alloc_zeroed_vec(n),
        }
    }

    #[test]
    fn cold_takes_are_initialized_and_readable() {
        let mut f_pool = F128Pool::new();
        let mut b_pool = U8Pool::new();
        let f128 = pool_take_f128(&mut f_pool, 1024);
        assert_eq!(f128.len(), 1024);
        assert!(f128.iter().all(|w| w.is_zero()));
        let f256 = pool_take_f256(&mut f_pool, 512);
        assert_eq!(f256.len(), 512);
        assert!(f256.iter().all(|w| *w == F256::ZERO));
        let bytes = pool_take_u8(&mut b_pool, 4096);
        assert_eq!(bytes.len(), 4096);
        assert!(bytes.iter().all(|&b| b == 0));
    }

    #[test]
    fn take_reuses_given_buffer() {
        let mut pool = F128Pool::new();
        let mut v = pool_take_f128(&mut pool, 1024);
        for slot in v.iter_mut() {
            *slot = F128 { lo: 7, hi: 9 };
        }
        let ptr = v.as_ptr();
        pool.give_tagged(v, 0);
        // Smaller request within the pool window gets the same allocation back.
        let v2 = pool_take_f128(&mut pool, 512);
        assert_eq!(v2.as_ptr(), ptr);
        assert_eq!(v2.len(), 512);
        assert!(v2.iter().all(|&w| w == F128 { lo: 7, hi: 9 }));
    }

    #[test]
    fn shrink_then_regrow_initializes_gap() {
        let mut pool = F128Pool::new();
        let mut v = pool_take_f128(&mut pool, 1024);
        for slot in v.iter_mut() {
            *slot = F128 { lo: 11, hi: 22 };
        }
        let ptr = v.as_ptr();
        pool.give_tagged(v, 0);
        // Take a smaller prefix, then give it back (recording init_len = 256).
        let shrunk = pool_take_f128(&mut pool, 256);
        assert_eq!(shrunk.as_ptr(), ptr);
        pool.give_tagged(shrunk, 0);
        // Regrow to full capacity: 0..256 preserved, 256..1024 zero-initialized.
        let regrown = pool_take_f128(&mut pool, 1024);
        assert_eq!(regrown.as_ptr(), ptr);
        assert_eq!(regrown.len(), 1024);
        assert!(
            regrown[..256]
                .iter()
                .all(|&w| w == F128 { lo: 11, hi: 22 })
        );
        assert!(regrown[256..].iter().all(|w| w.is_zero()));
    }

    #[test]
    fn give_with_spare_capacity_initializes_uninit_tail() {
        let mut pool = F128Pool::new();
        let mut v: Vec<F128> = Vec::with_capacity(512);
        v.push(F128 { lo: 1, hi: 2 });
        let ptr = v.as_ptr();
        pool.give_tagged(v, 0);
        let taken = pool_take_f128(&mut pool, 512);
        assert_eq!(taken.as_ptr(), ptr);
        assert_eq!(taken[0], F128 { lo: 1, hi: 2 });
        assert!(taken[1..].iter().all(|w| w.is_zero()));

        // Zero-length Vec with spare capacity.
        let empty_cap: Vec<F128> = Vec::with_capacity(256);
        let ptr2 = empty_cap.as_ptr();
        pool.give_tagged(empty_cap, 0);
        let taken2 = pool_take_f128(&mut pool, 256);
        assert_eq!(taken2.as_ptr(), ptr2);
        assert!(taken2.iter().all(|w| w.is_zero()));
    }

    #[test]
    fn take_f256_even_and_odd_capacity() {
        let mut pool = F128Pool::new();
        // Even capacity F128 buffer is reused for F256 and round-trips back.
        let even = vec![F128 { lo: 3, hi: 4 }; 512];
        let even_ptr = even.as_ptr();
        pool.give_tagged(even, 0);
        let v256 = pool_take_f256(&mut pool, 256);
        assert_eq!(v256.as_ptr().cast::<F128>(), even_ptr);
        assert_eq!(v256.len(), 256);
        assert!(
            v256.iter()
                .all(|w| w.c0 == F128 { lo: 3, hi: 4 } && w.c1 == F128 { lo: 3, hi: 4 })
        );
        pool_give_f256(&mut pool, v256);
        let back = pool_take_f128(&mut pool, 512);
        assert_eq!(back.as_ptr(), even_ptr);

        // Odd capacity F128 buffer is declined by take_f256 and returned to pool.
        pool.clear();
        let mut odd = Vec::with_capacity(513);
        odd.resize(513, F128 { lo: 5, hi: 6 });
        let odd_ptr = odd.as_ptr();
        assert_eq!(odd.capacity(), 513);
        pool.give_tagged(odd, 0);
        let v256_fresh = pool_take_f256(&mut pool, 256);
        assert_ne!(v256_fresh.as_ptr().cast::<F128>(), odd_ptr);
        assert!(v256_fresh.iter().all(|w| *w == F256::ZERO));
        // Odd buffer is still available for F128 takes.
        let reclaimed = pool_take_f128(&mut pool, 513);
        assert_eq!(reclaimed.as_ptr(), odd_ptr);
    }

    #[test]
    fn take_f128_tagged_hit_and_miss() {
        let mut pool = F128Pool::new();
        let mut v = pool_take_f128(&mut pool, 256);
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = F128 {
                lo: i as u64,
                hi: 99,
            };
        }
        let ptr = v.as_ptr();
        pool.give_tagged(v, 0xCAFE);

        // Wrong tag misses (and does not claim the tagged buffer as a hit).
        let (miss_buf, hit) = pool_take_f128_tagged(&mut pool, 256, 0xBEEF);
        assert!(!hit);
        // Untagged fallback reused the buffer, stripping its tag.
        assert_eq!(miss_buf.as_ptr(), ptr);
        pool.give_tagged(miss_buf, 0xCAFE);

        // Exact tag + exact len hits and preserves contents.
        let (hit_buf, hit) = pool_take_f128_tagged(&mut pool, 256, 0xCAFE);
        assert!(hit);
        assert_eq!(hit_buf.as_ptr(), ptr);
        assert_eq!(hit_buf[42], F128 { lo: 42, hi: 99 });

        // Wrong length misses even with matching tag.
        pool.give_tagged(hit_buf, 0xCAFE);
        let (wrong_len, hit) = pool_take_f128_tagged(&mut pool, 128, 0xCAFE);
        assert!(!hit);
        assert_eq!(wrong_len.len(), 128);

        // Tag 0 never hits.
        pool.give_tagged(wrong_len, 0);
        let (_, hit) = pool_take_f128_tagged(&mut pool, 128, 0);
        assert!(!hit);
    }

    #[test]
    fn take_u8_spare_capacity_initializes_tail() {
        let mut pool = U8Pool::new();
        let mut v: Vec<u8> = Vec::with_capacity(4096);
        v.extend_from_slice(&[0xAB; 128]);
        let ptr = v.as_ptr();
        pool.give(v);
        let taken = pool_take_u8(&mut pool, 4096);
        assert_eq!(taken.as_ptr(), ptr);
        assert_eq!(taken.len(), 4096);
        assert!(taken[..128].iter().all(|&b| b == 0xAB));
        assert!(taken[128..].iter().all(|&b| b == 0));
    }

    #[test]
    fn prewarm_sets_initializes_buffers() {
        prewarm_sets(&[(10, 1, 1)]);
        let big = take_f128(1 << 4);
        assert_eq!(big.len(), 1 << 4);
        let small = take_f128(1 << 3);
        assert_eq!(small.len(), 1 << 3);
    }

    #[test]
    fn zero_pool_round_trips_rezeroed_buffers() {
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
    }

    #[test]
    fn pool_is_bounded() {
        let mut pool = F128Pool::new();
        for _ in 0..(MAX_POOLED + 4) {
            pool.give_tagged(vec![F128::ZERO; 16], 0);
        }
        assert!(pool.entries.len() <= MAX_POOLED);
    }

    #[test]
    fn large_f128_buffers_are_never_hijacked_by_smaller_requests() {
        let mut pool = F128Pool::new();
        // Pool a 3M-element (48 MiB) buffer.
        let big_n = 3 * LARGE_F128_THRESHOLD;
        let big = pool_take_f128(&mut pool, big_n);
        let big_ptr = big.as_ptr();
        pool.give_tagged(big, 0);

        // 1M (3x smaller), 1.5M (2x smaller), and tiny 1024 requests must NOT
        // hijack the 48 MiB buffer.
        let r_small = pool_take_f128(&mut pool, 1024);
        assert_ne!(r_small.as_ptr(), big_ptr);
        let r_third = pool_take_f128(&mut pool, LARGE_F128_THRESHOLD);
        assert_ne!(r_third.as_ptr(), big_ptr);
        let r_half = pool_take_f128(&mut pool, LARGE_F128_THRESHOLD + LARGE_F128_THRESHOLD / 2);
        assert_ne!(r_half.as_ptr(), big_ptr);

        // 2M request is within 1.5x (3M <= 2M + 1M) and reuses the 48 MiB buffer.
        let r_fit = pool_take_f128(&mut pool, 2 * LARGE_F128_THRESHOLD);
        assert_eq!(r_fit.as_ptr(), big_ptr);
    }

    #[test]
    fn large_u8_buffers_are_never_hijacked_by_smaller_requests() {
        let mut pool = U8Pool::new();
        // Pool a 48 MiB byte buffer (simulating zerocheck deltas).
        let big_n = 3 * LARGE_U8_THRESHOLD;
        let big = pool_take_u8(&mut pool, big_n);
        let big_ptr = big.as_ptr();
        pool.give(big);

        // Small (1 MiB), 16 MiB (3x), and 24 MiB (2x) requests must NOT hijack it.
        let r_tiny = pool_take_u8(&mut pool, 1 << 20);
        assert_ne!(r_tiny.as_ptr(), big_ptr);
        let r_third = pool_take_u8(&mut pool, LARGE_U8_THRESHOLD);
        assert_ne!(r_third.as_ptr(), big_ptr);
        let r_half = pool_take_u8(&mut pool, LARGE_U8_THRESHOLD + LARGE_U8_THRESHOLD / 2);
        assert_ne!(r_half.as_ptr(), big_ptr);

        // 32 MiB request is within 1.5x (48 MiB <= 32 + 16) and reuses it.
        let r_fit = pool_take_u8(&mut pool, 2 * LARGE_U8_THRESHOLD);
        assert_eq!(r_fit.as_ptr(), big_ptr);
    }

    #[test]
    fn tiny_buffers_do_not_evict_large_buffers_and_ties_evict_smaller_class() {
        let mut pool = F128Pool::new();
        // Park a 16 MiB buffer, then flood with tiny (< 1 MiB) buffers.
        let big = pool_take_f128(&mut pool, LARGE_F128_THRESHOLD);
        let big_ptr = big.as_ptr();
        pool.give_tagged(big, 0);
        for k in 0..(MAX_POOLED + 16) {
            pool.give_tagged(vec![F128::ZERO; 1 << (k % 12)], 0);
        }
        // The 16 MiB buffer must still be in the pool untouched, and none of
        // the tiny buffers were retained alongside it.
        let reclaimed = pool_take_f128(&mut pool, LARGE_F128_THRESHOLD);
        assert_eq!(reclaimed.as_ptr(), big_ptr);
        assert!(pool.entries.is_empty());

        // Tie-breaking across non-tiny size classes: fill MAX_POOLED with
        // equal counts in two classes (1 MiB vs 2 MiB).
        let c_small = TINY_F128_THRESHOLD; // 1 MiB
        let c_mid = TINY_F128_THRESHOLD * 2; // 2 MiB
        let half = MAX_POOLED / 2;
        for _ in 0..half {
            pool.give_tagged(vec![F128::ZERO; c_small], 0);
        }
        for _ in 0..half {
            pool.give_tagged(vec![F128::ZERO; c_mid], 0);
        }
        // Push one more buffer in a 3rd class (4 MiB): classes c_small and c_mid
        // tie at `half` entries each; eviction must pick the SMALLER class (c_small),
        // keeping every c_mid buffer resident.
        let c_big = TINY_F128_THRESHOLD * 4;
        let big3 = vec![F128::ZERO; c_big];
        let big3_ptr = big3.as_ptr();
        pool.give_tagged(big3, 0);
        assert_eq!(pool.entries.len(), MAX_POOLED);
        let mid_kept = pool
            .entries
            .iter()
            .filter(|e| e.capacity() == c_mid)
            .count();
        let small_kept = pool
            .entries
            .iter()
            .filter(|e| e.capacity() == c_small)
            .count();
        assert_eq!(mid_kept, half, "larger tied class must not be evicted");
        assert_eq!(small_kept, half - 1, "smaller tied class must be evicted");
        assert!(
            pool.entries
                .iter()
                .any(|e| e.buf.as_ptr().cast::<F128>() == big3_ptr)
        );
    }

    #[test]
    fn nohuge_and_purge_release_helpers_preserve_validity() {
        let mut v = take_f128_nohuge(LARGE_F128_THRESHOLD);
        assert_eq!(v.len(), LARGE_F128_THRESHOLD);
        advise_nohugepage(&v);
        v[0] = F128 { lo: 1, hi: 2 };
        v[LARGE_F128_THRESHOLD / 2] = F128 { lo: 3, hi: 4 };
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            assert!(crate::scratch::purge_f128_pages(&mut v, LARGE_F128_THRESHOLD).is_some());
            assert_eq!(v[LARGE_F128_THRESHOLD / 2], F128::ZERO);
        }
        release_f128(v);
        let v2 = take_f128(LARGE_F128_THRESHOLD);
        assert_eq!(v2.len(), LARGE_F128_THRESHOLD);
        drop_and_purge_f128(v2);

        // Zero-pool purge release keeps entire buffer all-zero.
        let mut z = take_zeroed_f128_nohuge(LARGE_F128_THRESHOLD);
        z[0] = F128 { lo: 9, hi: 9 };
        z[LARGE_F128_THRESHOLD / 2] = F128 { lo: 8, hi: 8 };
        z[LARGE_F128_THRESHOLD - 1] = F128 { lo: 7, hi: 7 };
        release_zeroed_f128(z, core::slice::from_ref(&(0..LARGE_F128_THRESHOLD)));
        let z2 = take_zeroed_f128(LARGE_F128_THRESHOLD);
        assert!(z2.iter().all(|w| w.is_zero()));
    }

    #[test]
    fn purged_large_buffers_reuse_without_stacking_and_resist_small_hijack() {
        let mut pool = F128Pool::new();
        let mut big = pool_take_f128(&mut pool, 4 * LARGE_F128_THRESHOLD);
        big[0] = F128 { lo: 1, hi: 2 };
        big[2 * LARGE_F128_THRESHOLD] = F128 { lo: 3, hi: 4 };
        let big_ptr = big.as_ptr();
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        let purged = crate::scratch::purge_f128_pages(&mut big, LARGE_F128_THRESHOLD).is_some();
        #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
        let purged = false;

        let evicted = pool.give_tagged_collect_evicted(big, 0, purged);
        assert!(evicted.is_empty());

        // Sub-threshold (< 16 MiB) requests must never hijack a large buffer.
        let small = pool_take_f128(&mut pool, LARGE_F128_THRESHOLD / 2);
        assert_ne!(small.as_ptr(), big_ptr);

        // Halving and quartering requests (>= 16 MiB) reuse the purged 4M buffer.
        if purged {
            let half = pool_take_f128(&mut pool, 2 * LARGE_F128_THRESHOLD);
            assert_eq!(half.as_ptr(), big_ptr);
            let evicted = pool.give_tagged_collect_evicted(half, 0, true);
            assert!(evicted.is_empty());

            let quarter = pool_take_f128(&mut pool, LARGE_F128_THRESHOLD);
            assert_eq!(quarter.as_ptr(), big_ptr);
        }
    }

    #[test]
    fn hash_pool_reuses_and_resists_small_hijack() {
        use crate::merkle::Hash;
        let mut pool = HashPool::new();
        let n = 3 * LARGE_HASH_THRESHOLD;
        let mut h: Vec<Hash> = alloc_zeroed_vec(n);
        h[0] = [0xAB; 32];
        let ptr = h.as_ptr();
        let evicted = pool.give_collect_evicted(h);
        assert!(evicted.is_empty());

        // Small (< 16 MiB) and 2x smaller requests must not hijack.
        assert!(pool.try_take_entry(1024).is_none());
        assert!(
            pool.try_take_entry(LARGE_HASH_THRESHOLD + LARGE_HASH_THRESHOLD / 2)
                .is_none()
        );

        // Within 1.5x reuses the same buffer and preserves initialized prefix.
        let reused = pool
            .try_take_entry(2 * LARGE_HASH_THRESHOLD)
            .expect("within 1.5x window")
            .into_initialized_vec(2 * LARGE_HASH_THRESHOLD, 1 << 15);
        assert_eq!(reused.as_ptr(), ptr);
        assert_eq!(reused[0], [0xAB; 32]);
    }

    #[test]
    fn scratch_slab_coalesces_out_of_order_frees() {
        let mut slab = ScratchSlab::new();
        let Some((p0, o0, s0, fresh0)) = slab.alloc::<F128>(1024) else {
            return; // non-64-bit or unsupported OS fallback
        };
        assert!(fresh0);
        let (_, o1, s1, fresh1) = slab.alloc::<F128>(512).unwrap();
        assert!(fresh1);
        let (_, o2, s2, fresh2) = slab.alloc::<F128>(256).unwrap();
        assert!(fresh2);
        assert_eq!(o0, 0);
        assert_eq!(o1, s0);
        assert_eq!(o2, s0 + s1);
        assert_eq!(slab.used_top, s0 + s1 + s2);

        // Out-of-order free: free `o0` while `o1` and `o2` remain live.
        slab.free(o0, s0);
        assert_eq!(slab.free_ranges, vec![(o0, o0 + s0)]);
        assert_eq!(slab.used_top, s0 + s1 + s2);

        // Free `o1`: coalesces with `o0`!
        slab.free(o1, s1);
        assert_eq!(slab.free_ranges, vec![(o0, o0 + s0 + s1)]);

        // Reallocate `512` inside the coalesced free hole at offset 0.
        let (p_reuse, o_reuse, s_reuse, fresh_reuse) = slab.alloc::<F128>(512).unwrap();
        assert!(!fresh_reuse);
        assert_eq!(o_reuse, 0);
        assert_eq!(p_reuse, p0);

        // Free `o2` (at top) and `o_reuse`: entire slab collapses back to `used_top == 0`.
        slab.free(o2, s2);
        assert_eq!(slab.used_top, s_reuse);
        slab.free(o_reuse, s_reuse);
        assert_eq!(slab.used_top, 0);
        assert!(slab.free_ranges.is_empty());

        slab.clear();
    }

    #[test]
    fn slab_scope_and_standalone_fallback_work() {
        // Without an active scope, small requests work via fallback pool.
        let mut standalone = slab_take_zeroed_f128(256);
        assert_eq!(standalone.len(), 256);
        assert!(standalone.iter().all(|w| w.is_zero()));
        standalone[7] = F128::new(11, 22);
        drop(standalone);

        // With an active scope, sub-allocations reuse slab cleanly and zeroed takes are zero.
        let _scope = enter_slab_scope();
        let mut a = slab_take_f128(512);
        a.fill(F128::new(0xDEAD, 0xBEEF));
        let mut b = slab_take_f128(512);
        b.fill(F128::new(0xCAFE, 0xBABE));
        drop(a);
        drop(b);
        let mut z = slab_take_zeroed_f128(1024);
        assert_eq!(z.len(), 1024);
        assert!(z.iter().all(|w| w.is_zero()));
        z.truncate(256);
        assert_eq!(z.len(), 256);
        drop(z);

        let n = LARGE_F128_THRESHOLD + 777;
        let q = super::take_f128_persistent(n);
        let q_ptr = q.as_ptr();
        super::give_f128_persistent(q);
        // Transient `take_f128` must not hijack the dedicated persistent `q` slot.
        let t = take_f128(n);
        assert_ne!(t.as_ptr(), q_ptr);
        super::give_f128(t);
        let q2 = super::take_f128_persistent(n);
        assert_eq!(q2.as_ptr(), q_ptr);
        super::give_f128_persistent(q2);
    }
}
