//! FFI bridge to the cuda-ghash GPU prover.
//!
//! The `gpu` feature gates the whole surface: without it this crate is empty
//! and costs nothing to build. The legacy C ABI is defined by
//! `cuda-ghash/prove_ffi.cu` and the frozen union-circuit C ABI is defined by
//! `cuda-ghash/union_ffi.h` (`union_ffi` module).


#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "gpu")]
pub mod union_ffi;

#[cfg(feature = "gpu")]
pub mod gpu {
    unsafe extern "C" {
        /// Returns the CUDA device count as a link-and-launch smoke check
        /// (negative on CUDA runtime error).
        pub fn flock_cuda_device_count() -> i32;
    }

    /// Safe wrapper: number of visible CUDA devices, or an error code < 0.
    pub fn device_count() -> i32 {
        unsafe { flock_cuda_device_count() }
    }
}
