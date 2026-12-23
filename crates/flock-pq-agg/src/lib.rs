//! Stage-B typed boolean tables, `akita-verifier` circuit, and $W_w$ coupling
//! for `SPEC-PQ-FLUXE-AGG`.

pub(crate) mod akita_stage2_circuit;
pub(crate) mod akita_verifier_circuit;
pub mod backend;
pub(crate) mod ccs_prove_circuit;
pub mod circuit;
pub mod coupling;
pub(crate) mod fast_bool_circuit;
pub(crate) mod fold_algebra_circuit;
pub(crate) mod fold_sponge_circuit;
#[cfg(feature = "gpu")]
pub mod gpu;
pub(crate) mod gpu_stage;
pub(crate) mod keccak_gkr_circuit;
pub(crate) mod lift_circuit;
pub(crate) mod poseidon2_gkr_circuit;
pub mod sponge_circuit;
pub(crate) mod stage_a_v2_verifier;
pub(crate) mod stage_a_verifier;
pub mod tables;
