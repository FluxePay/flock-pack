//! Stage-B typed boolean tables, Stage-A statement verifier, and `akita-verifier`
//! circuit for `LNPS-over-Akita Flock outer aggregation`.


#[cfg(all(any(feature = "mimalloc", test), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub(crate) mod akita_stage2_circuit;
pub(crate) mod akita_verifier_circuit;
pub mod backend;
pub(crate) mod ccs_prove_circuit;
pub mod circuit;
pub(crate) mod fast_bool_circuit;
pub(crate) mod fold_algebra_circuit;
pub(crate) mod fold_sponge_circuit;
#[cfg(feature = "gpu")]
pub mod gpu;
pub(crate) mod gpu_stage;
pub(crate) mod poseidon2_gkr_circuit;
pub mod sponge_circuit;
pub(crate) mod akita_agg_verifier;
pub mod tables;
