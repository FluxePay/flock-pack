//! Constrained target-group and scalar building blocks.
#[cfg(test)]
mod geometry;
pub mod scalar;
pub mod target;

pub mod circuit;
pub mod native;
mod terminal;
pub mod transcript;
pub mod trust;
pub mod wire;
pub mod witness;

#[cfg(test)]
#[path = "../../tests/support/snarkpack_matching.rs"]
mod matching_tests;
