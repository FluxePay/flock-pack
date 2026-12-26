//! Zerocheck-stage cost on BN254-shaped sparse union layouts: wall time,
//! peak live heap (a counting global allocator, so this file holds its own
//! test binary) and peak RSS of one
//! `prove_packed_padded_capture_s_hat_v_c_with_grinding` call, the entry
//! point the union prover uses.

use std::{
    alloc::{GlobalAlloc, Layout},
    fs,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

use flock_core::{
    challenger::FsChallenger,
    r1cs::SparseBinaryMatrix,
    schedule::{Registry, TableClass, TableType},
    scratch,
    union::UnionInstance,
    zerocheck::{
        PaddingSpec, ZerocheckGrinding, prove_packed_padded_capture_s_hat_v_c_with_grinding,
    },
};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator, ParallelSliceMut,
};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(n: usize) {
    let now = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(now, Relaxed);
}

// SAFETY: every call forwards to `System` with the caller's layout; the
// counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { mimalloc::MiMalloc.alloc(layout) };
        if !p.is_null() {
            grow(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) };
        if !p.is_null() {
            grow(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { mimalloc::MiMalloc.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { mimalloc::MiMalloc.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                grow(new_size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// The tests share the process-wide counters.
static SERIAL: Mutex<()> = Mutex::new(());

/// BN254 SnarkPack boolean table shapes at N = 65,536 (capacity 2^19):
/// `(width, useful_bits, rows)`.
const TABLES: [(usize, usize, usize); 20] = [
    (262144, 262141, 470483),
    (131072, 96216, 131372),
    (131072, 96624, 118930),
    (65536, 65313, 290498),
    (16384, 11484, 160),
    (16384, 16001, 520945),
    (16384, 16161, 417483),
    (16384, 11707, 53666),
    (4096, 3871, 131260),
    (1024, 513, 384),
    (1024, 897, 295163),
    (1024, 769, 65573),
    (1024, 769, 2078),
    (1024, 513, 286991),
    (1024, 891, 50612),
    (1024, 513, 38445),
    (512, 321, 9541),
    (512, 449, 344912),
    (512, 321, 16705),
    (512, 512, 76999),
];

/// The union's boolean padding spec at capacity `2^nu`, rows scaled by
/// `2^(nu - 19)`. Returns `(m, spec, live 128-bit pairs)`.
fn bn254_shape(nu: usize) -> (usize, PaddingSpec, usize) {
    let stub = || SparseBinaryMatrix::new(0, 0, Vec::new());
    let types = TABLES
        .iter()
        .map(|&(width, useful_bits, _)| TableType {
            k_log: width.ilog2() as usize,
            useful_bits,
            a_0: stub(),
            b_0: stub(),
            c_0: stub(),
            const_pin: None,
            class: TableClass::Boolean,
            io_schema: Vec::new(),
        })
        .collect();
    let reg = Registry::new(types, nu);
    let counts = TABLES
        .iter()
        .map(|&(_, _, rows)| (rows << nu).div_ceil(1 << 19))
        .collect();
    let union = UnionInstance::new(&reg, counts);
    let spec = union.boolean_padding_spec();
    let pairs = spec
        .useful_block_intervals(7)
        .iter()
        .map(|&(s, e)| e - s)
        .sum();
    (union.m_bool(), spec, pairs)
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Honest witness, word at a time: random `a`, `b` on the useful bits, zero
/// elsewhere, `c = a·b`.
fn witness(m: usize, spec: &PaddingSpec) -> [Vec<u8>; 3] {
    let n_bytes = (1usize << m) / 8;
    let (mut a, mut b) = (vec![0u8; n_bytes], vec![0u8; n_bytes]);
    let mut s = 0x5EED_u64;
    for (lo, hi) in spec.useful_intervals() {
        for w in lo / 64..hi.div_ceil(64) {
            let (ws, we) = ((w * 64).max(lo), ((w + 1) * 64).min(hi));
            let mask = (u64::MAX >> (64 - (we - ws))) << (ws - w * 64);
            for (buf, salt) in [(&mut a, 0u64), (&mut b, 1)] {
                let r = splitmix(&mut s) ^ salt;
                let cur = u64::from_le_bytes(buf[w * 8..w * 8 + 8].try_into().unwrap());
                buf[w * 8..w * 8 + 8].copy_from_slice(&(cur | (r & mask)).to_le_bytes());
            }
        }
    }
    let mut c = vec![0u8; n_bytes];
    c.par_chunks_mut(1 << 20)
        .enumerate()
        .for_each(|(i, chunk)| {
            let base = i << 20;
            for (j, x) in chunk.iter_mut().enumerate() {
                *x = a[base + j] & b[base + j];
            }
        });
    [a, b, c]
}

fn status_kib(key: &str) -> usize {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with(key)).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// One cold-pool zerocheck: `(seconds, peak live-heap growth, peak RSS
/// growth)` in bytes.
fn measure(m: usize, spec: &PaddingSpec, w: &[Vec<u8>; 3]) -> (f64, usize, usize) {
    scratch::clear();
    // Reset the RSS high-water mark to the current RSS.
    fs::write("/proc/self/clear_refs", "5").unwrap();
    let rss0 = status_kib("VmRSS:") * 1024;
    let live0 = LIVE.load(Relaxed);
    PEAK.store(live0, Relaxed);
    let mut ch = FsChallenger::new(b"zerocheck-stage-cost");
    let t = Instant::now();
    let out = prove_packed_padded_capture_s_hat_v_c_with_grinding(
        &w[0],
        &w[1],
        &w[2],
        m,
        spec,
        ZerocheckGrinding::per_challenge_128(),
        &mut ch,
    );
    let secs = t.elapsed().as_secs_f64();
    let heap = PEAK.load(Relaxed) - live0;
    let rss = (status_kib("VmHWM:") * 1024).saturating_sub(rss0);
    drop(out);
    scratch::clear();
    (secs, heap, rss)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Streaming two-pass R2->4 keeps no intermediate round-2 state; peak live
/// buffers are the quarter-level `(a, b)` (16 B per live pair) plus the
/// exact-sized first tail scratch `(a_nxt, b_nxt)` (8 B per live pair), so
/// stage RSS growth stays near 24 B per live pair.
#[test]
fn sparse_zerocheck_stage_rss_stays_below_28_bytes_per_live_pair() {
    let _guard = SERIAL.lock().unwrap();
    let (m, spec, pairs) = bn254_shape(10);
    let w = witness(m, &spec);
    let (secs, heap, rss) = measure(m, &spec, &w);
    println!(
        "stage-cost nu=10 m={m} live_pairs={pairs} secs={secs:.3} peak_heap={heap} \
         ({:.1} B/pair) peak_rss_growth={rss} ({:.1} B/pair)",
        heap as f64 / pairs as f64,
        rss as f64 / pairs as f64
    );
    assert!(
        rss <= 28 * pairs,
        "zerocheck stage RSS growth {rss} B exceeds 28 B per live pair ({pairs} pairs)"
    );
}

/// Wall time and peak memory of the zerocheck stage on the largest
/// BN254-shaped layout the shared dev host admits: capacity 2^16 (1/8 of
/// the N = 65,536 rows) with at least 90 GiB available, else 2^15.
#[test]
#[ignore = "large-memory timing probe; run explicitly"]
fn sparse_zerocheck_stage_time_and_peak_bn254_shape() {
    let _guard = SERIAL.lock().unwrap();
    // SAFETY: the other test of this binary waits on `SERIAL`, so no thread
    // reads the environment concurrently.
    unsafe { std::env::set_var("FLOCK_ZC_TIMING", "1") };
    let avail = status_meminfo_kib("MemAvailable:") * 1024;
    let nu = if avail >= 90 << 30 { 16 } else { 15 };
    let (m, spec, pairs) = bn254_shape(nu);
    let w = witness(m, &spec);
    println!(
        "stage-cost nu={nu} m={m} live_pairs={pairs} threads={} mem_available={avail}",
        rayon::current_num_threads()
    );
    let mut times = Vec::new();
    let mut heaps = Vec::new();
    let mut rsss = Vec::new();
    for run in 0..5 {
        let (secs, heap, rss) = measure(m, &spec, &w);
        println!(
            "stage-cost nu={nu} run={run} secs={secs:.3} peak_heap={heap} ({:.1} B/pair) \
             peak_rss_growth={rss} ({:.1} B/pair)",
            heap as f64 / pairs as f64,
            rss as f64 / pairs as f64
        );
        times.push(secs);
        heaps.push(heap as f64);
        rsss.push(rss as f64);
    }
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "stage-cost nu={nu} summary secs_min={:.3} secs_median={:.3} peak_heap_min={} \
         peak_heap_median={} peak_rss_growth_min={} peak_rss_growth_median={}",
        min(&times),
        median(times.clone()),
        min(&heaps),
        median(heaps.clone()),
        min(&rsss),
        median(rsss.clone())
    );
    let mut w = w;
    w.par_iter_mut().for_each(|v| v.clear());
}

fn status_meminfo_kib(key: &str) -> usize {
    let info = fs::read_to_string("/proc/meminfo").unwrap();
    let line = info.lines().find(|l| l.starts_with(key)).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}
