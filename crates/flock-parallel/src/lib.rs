//! Shared parallel execution resources.


#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(target_os = "macos")]
use std::env::var;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
#[cfg(target_os = "macos")]
use std::sync::OnceLock;
use std::thread::scope;
#[cfg(target_os = "macos")]
use std::thread::available_parallelism;

use rayon::{current_num_threads, scope as rayon_scope};
#[cfg(target_os = "macos")]
use rayon::{ThreadPool, ThreadPoolBuilder};

#[cfg(target_os = "macos")]
static ALL_CORE_POOL: OnceLock<ThreadPool> = OnceLock::new();

/// Size the all-core pool explicitly, before its first use. For embedders
/// (an iOS app, say) that cannot set `RAYON_NUM_THREADS` and want to measure
/// pool sizes on the device. Returns `false` if the pool was already built
/// (or on non-macOS targets where no separate all-core pool is constructed),
/// in which case the existing size stands.
#[cfg(target_os = "macos")]
pub fn init_all_core_pool(threads: usize) -> bool {
    assert!(threads > 0, "the all-core pool needs at least one thread");
    ALL_CORE_POOL
        .set(
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 << 20)
                .build()
                .expect("failed to build the all-core rayon pool"),
        )
        .is_ok()
}

/// Non-macOS no-op: no duplicate `ALL_CORE_POOL` is constructed, so Linux runs
/// stay on Rayon's global pool without doubling thread counts.
#[cfg(not(target_os = "macos"))]
pub fn init_all_core_pool(_threads: usize) -> bool {
    false
}

/// Dedicated all-core (P+E) rayon pool for flat, fine-grained parallel-for
/// passes. The global pool deliberately excludes efficiency cores (perf
/// setups pin it to P-cores via `init_perf_thread_pool`) because they
/// straggle at the synchronization barriers of NTT-shaped phases. Passes
/// with many small independent work items and a single join (e.g. the PCS
/// combine's block fold: 4096 blocks of ~4 µs each) let the work-stealing
/// scheduler drain around slow cores, and measurably gain from the extra
/// E-core throughput (open_combine_probe: 18.0 → 12.8 ms, −29% at m=30 on
/// 4P+4E).
///
/// Built lazily on first use. Respects `RAYON_NUM_THREADS` (so single-thread
/// parity tests and ST bench conventions stay single-threaded). Exactly one
/// such pool may exist per process — a second copy oversubscribes the cores
/// it shares with the first, which is why this crate owns it.
#[cfg(target_os = "macos")]
pub fn all_core_pool() -> &'static ThreadPool {
    ALL_CORE_POOL.get_or_init(|| {
        let threads = var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or_else(|| {
                available_parallelism()
                    .map(|value| value.get())
                    .unwrap_or(1)
            });
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(8 << 20)
            .build()
            .expect("failed to build the all-core rayon pool")
    })
}

/// Run `f` on the all-core pool (on macOS) or directly via Rayon's global
/// pool (inline if already inside a Rayon worker) on other platforms.
pub fn all_core_install<F: FnOnce() -> R + Send, R: Send>(f: F) -> R {
    #[cfg(target_os = "macos")]
    {
        all_core_pool().install(f)
    }
    #[cfg(not(target_os = "macos"))]
    {
        f()
    }
}

/// Thread count of the all-core pool (on macOS) or Rayon's global pool (on
/// other platforms).
pub fn all_core_num_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        all_core_pool().current_num_threads()
    }
    #[cfg(not(target_os = "macos"))]
    {
        current_num_threads()
    }
}

/// Tag the current thread as utility QoS (`QOS_CLASS_UTILITY = 0x11`). On
/// Apple Silicon the scheduler prefers the efficiency cores for utility
/// threads while default-QoS work holds the P-cores — helper threads that
/// should ride the E-cores (the commit's leaf pipeline, the ranked NTT top
/// tiles) want exactly this split. (Background QoS is too weak: it can be
/// starved entirely while the P pool is saturated.)
#[cfg(target_os = "macos")]
pub fn set_utility_qos() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    unsafe {
        let _ = pthread_set_qos_class_self_np(0x11, 0);
    }
}
#[cfg(not(target_os = "macos"))]
pub fn set_utility_qos() {}

/// Run `f(0..n_chunks)` with one shared work counter drained by BOTH the
/// current rayon pool and two utility-QoS helper threads (E-cores on Apple
/// Silicon) — heterogeneous tile distribution for passes whose chunks are
/// independent. `f` must tolerate concurrent calls on distinct indices;
/// which worker runs a chunk cannot change its output.
pub fn run_hetero_chunks<F: Fn(usize) + Sync>(n_chunks: usize, f: F) {
    if n_chunks == 0 {
        return;
    }
    // A deliberately single-threaded pool (RAYON_NUM_THREADS=1, ST parity
    // runs) stays truly single-threaded: run inline, spawn nothing.
    if current_num_threads() <= 1 {
        for i in 0..n_chunks {
            f(i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let pull = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n_chunks {
                break;
            }
            f(i);
        }
    };
    let pull = &pull;
    scope(|s| {
        for _ in 0..2 {
            s.spawn(move || {
                set_utility_qos();
                pull();
            });
        }
        rayon_scope(|s| {
            for _ in 0..current_num_threads() {
                s.spawn(move |_| pull());
            }
        });
    });
}

/// [`run_hetero_chunks`] with per-worker state: each pull-loop worker (rayon
/// task or E-thread) builds one `S` via `init` on first use and threads it
/// through its chunks — for drains that accumulate per-worker partials the
/// caller merges afterwards. Collected states are returned in no particular
/// order.
pub fn run_hetero_chunks_stateful<S, I, F>(n_chunks: usize, init: I, f: F) -> Vec<S>
where
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) + Sync,
{
    if n_chunks == 0 {
        return Vec::new();
    }
    if current_num_threads() <= 1 {
        let mut s = init();
        for i in 0..n_chunks {
            f(&mut s, i);
        }
        return vec![s];
    }
    let next = AtomicUsize::new(0);
    let states: Mutex<Vec<S>> = Mutex::new(Vec::new());
    let pull = || {
        let first = next.fetch_add(1, Ordering::Relaxed);
        if first >= n_chunks {
            return;
        }
        let mut s = init();
        f(&mut s, first);
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n_chunks {
                break;
            }
            f(&mut s, i);
        }
        states.lock().unwrap().push(s);
    };
    let pull = &pull;
    scope(|sc| {
        for _ in 0..2 {
            sc.spawn(move || {
                set_utility_qos();
                pull();
            });
        }
        rayon_scope(|sc| {
            for _ in 0..current_num_threads() {
                sc.spawn(move |_| pull());
            }
        });
    });
    states.into_inner().unwrap()
}
