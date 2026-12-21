//! Stage-B typed boolean tables, `akita-verifier` circuit, and $W_w$ coupling
//! for `SPEC-PQ-FLUXE-AGG`.

pub(crate) mod akita_stage2_circuit;
pub(crate) mod akita_verifier_circuit;
pub mod backend;
pub mod circuit;
pub mod coupling;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod sponge_circuit;
pub(crate) mod stage_a_verifier;
pub mod tables;
