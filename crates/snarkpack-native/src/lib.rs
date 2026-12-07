#[macro_use]
mod macros;

mod bn254;
mod commitment;
mod errors;
mod ip;
mod pairing_check;
mod proof;
mod prover;
pub mod srs;
pub mod transcript;
mod verifier;

pub use commitment::Output as CommitmentOutput;
pub use errors::*;
pub use proof::{AggregateProof, GipaProof, KZGOpening, TippMippProof};
pub use prover::*;
pub use transcript::*;
pub use verifier::*;

use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::Field;
use ark_std::ops::AddAssign;
use rayon::prelude::*;
/// Returns `[1, s, s^2, ..., s^(num-1)]`, computed in parallel chunks when `num >= 512`.
pub(crate) fn structured_scalar_power<F: Field>(num: usize, s: &F) -> Vec<F> {
    if num == 0 {
        return Vec::new();
    }
    if num < 512 {
        let mut powers = Vec::with_capacity(num);
        powers.push(F::one());
        for i in 1..num {
            powers.push(powers[i - 1] * s);
        }
        return powers;
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk = num.div_ceil(threads * 2).max(128);
    let s_val = *s;
    let mut powers = vec![F::zero(); num];
    powers
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(ch_idx, slice)| {
            let mut cur = s_val.pow([(ch_idx * chunk) as u64]);
            for slot in slice.iter_mut() {
                *slot = cur;
                cur *= s_val;
            }
        });
    powers
}

/// Converts projective points to affine in parallel batches using Montgomery's
/// trick. Batch size adapts so small vectors still fan out across worker threads.
/// The identity maps to the affine identity.
pub(crate) fn batch_into_affine<G: CurveGroup>(points: &[G]) -> Vec<G::Affine> {
    if points.is_empty() {
        return Vec::new();
    }
    let threads = rayon::current_num_threads().max(1);
    let batch = if points.len() <= 32 {
        points.len()
    } else {
        points.len().div_ceil(threads * 2).clamp(32, AFFINE_BATCH)
    };
    points
        .par_chunks(batch)
        .flat_map_iter(G::normalize_batch)
        .collect()
}
const AFFINE_BATCH: usize = 1024;

/// compress is similar to commit::{V,W}KEY::compress: it modifies the `vec`
/// vector by setting the value at index $i:0 -> split$  $vec[i] = vec[i] +
/// vec[i+split]^scaler$. The `vec` vector is half of its size after this call.
pub(crate) fn compress<C: AffineRepr>(vec: &mut Vec<C>, split: usize, scaler: &C::ScalarField) {
    let (left, right) = vec.split_at(split);
    if let (Some(l), Some(r), Some(s)) = (
        bn254::cast_slice::<C, ark_bn254::G1Affine>(left),
        bn254::cast_slice::<C, ark_bn254::G1Affine>(right),
        bn254::cast_ref::<C::ScalarField, ark_bn254::Fr>(scaler),
    ) {
        let decomp = bn254::glv::G1GlvDecomp::from_scalar(s);
        let out = bn254::glv::fold_g1_with_decomp(l, r, &decomp);
        *vec = bn254::cast_vec::<ark_bn254::G1Affine, C>(out).unwrap();
        return;
    }
    if let (Some(l), Some(r), Some(s)) = (
        bn254::cast_slice::<C, ark_bn254::G2Affine>(left),
        bn254::cast_slice::<C, ark_bn254::G2Affine>(right),
        bn254::cast_ref::<C::ScalarField, ark_bn254::Fr>(scaler),
    ) {
        let decomp = bn254::glv::G2GlvDecomp::from_scalar(s);
        let out = bn254::glv::fold_g2_with_decomp(l, r, &decomp);
        *vec = bn254::cast_vec::<ark_bn254::G2Affine, C>(out).unwrap();
        return;
    }
    let folded = left
        .par_iter()
        .zip(right.par_iter())
        .map(|(a_l, a_r)| {
            let mut x = a_r.mul(*scaler);
            x.add_assign(*a_l);
            x
        })
        .collect::<Vec<_>>();
    *vec = batch_into_affine(&folded);
}

#[cfg(test)]
mod batch_into_affine_tests {
    use super::*;
    use ark_bn254::{G1Projective, G2Projective};
    use rand_core::SeedableRng;

    fn matches_single_point_conversion<G: CurveGroup>(rng: &mut rand_chacha::ChaChaRng) {
        for len in [
            0,
            1,
            AFFINE_BATCH - 1,
            AFFINE_BATCH,
            AFFINE_BATCH + 1,
            2 * AFFINE_BATCH + 3,
        ] {
            let points = (0..len)
                .map(|i| {
                    let p = G::rand(rng);
                    match i % 5 {
                        0 => G::zero(),
                        // Cancellation leaves a noncanonical projective identity.
                        1 => p - p,
                        2 => p.into_affine().into_group(),
                        _ => p + p,
                    }
                })
                .collect::<Vec<_>>();
            assert!(len < 2 || points[1].is_zero());
            let expected = points.iter().map(|p| p.into_affine()).collect::<Vec<_>>();
            assert_eq!(batch_into_affine(&points), expected, "len={len}");
        }
    }

    #[test]
    fn batched_affine_conversion_matches_single_point_conversion() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(11);
        matches_single_point_conversion::<G1Projective>(&mut rng);
        matches_single_point_conversion::<G2Projective>(&mut rng);
    }
}
