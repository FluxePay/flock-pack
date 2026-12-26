//! Hashing and Fiat-Shamir transcripts for Flock protocols.


#[cfg(all(test, not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod challenger;
pub mod transcript_record;
