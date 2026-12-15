#[cfg(feature = "gpu")]
#[path = "gpu_accel.rs"]
pub(crate) mod gpu_accel;

use crate::Error;
use ark_ec::{
    pairing::{MillerLoopOutput, Pairing},
    AffineRepr,
};
use ark_ff::One;
use ark_std::vec::Vec;
use rayon::prelude::*;

// Work performed on the calling thread; tests read them inside a one-thread pool.
#[cfg(test)]
std::thread_local! {
    pub(crate) static PREPARED_G2: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static FINAL_EXPONENTIATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Indices whose G2 inputs are prepared together. A chunk's prepared lines are
/// dropped once every product has consumed them, so prepared memory stays at a
/// few chunks per worker instead of whole vectors.
const PREPARED_CHUNK: usize = 16;

/// One inner pairing product: the product over its terms `(g1, j)` of
/// $\prod_i e(g1_i, g2_{j,i})$, where `j` selects one of the shared G2 vectors.
pub(crate) type Terms<'a, G1> = &'a [(&'a [G1], usize)];

/// Returns pre-final-exponentiation Miller loop outputs for every product. All
/// vectors have one common length. Each shared G2 vector is prepared once per
/// chunk of indices for all products that consume it.
pub(crate) fn miller_products<E: Pairing>(
    g2: &[&[E::G2Affine]],
    products: &[Terms<'_, E::G1Affine>],
) -> Result<Vec<E::TargetField>, Error> {
    if std::any::TypeId::of::<E>() == std::any::TypeId::of::<ark_bn254::Bn254>() {
        let g2_bn: Vec<&[ark_bn254::G2Affine]> = g2
            .iter()
            .map(|s| crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(s).unwrap())
            .collect();
        let prod_storage: Vec<Vec<(&[ark_bn254::G1Affine], usize)>> = products
            .iter()
            .map(|terms| {
                terms
                    .iter()
                    .map(|(g1, j)| {
                        (
                            crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(g1)
                                .unwrap(),
                            *j,
                        )
                    })
                    .collect()
            })
            .collect();
        let prod_refs: Vec<&[(&[ark_bn254::G1Affine], usize)]> =
            prod_storage.iter().map(|v| v.as_slice()).collect();
        #[cfg(feature = "gpu")]
        {
            let len = g2_bn.first().map_or(0, |v| v.len());
            if len >= gpu_accel::GPU_PAIRING_THRESHOLD {
                let out = gpu_accel::miller_products_bn254(&g2_bn, &prod_refs)?;
                #[cfg(test)]
                PREPARED_G2.with(|c| c.set(c.get() + g2_bn.len() * len));
                return Ok(crate::bn254::cast_vec::<ark_bn254::Fq12, E::TargetField>(out).unwrap());
            }
        }
        let out = crate::bn254::pairing::miller_products_bn254(&g2_bn, &prod_refs)?;
        return Ok(crate::bn254::cast_vec::<ark_bn254::Fq12, E::TargetField>(out).unwrap());
    }
    let len = g2.first().map_or(0, |v| v.len());
    if g2.iter().any(|v| v.len() != len)
        || products
            .iter()
            .flat_map(|terms| terms.iter())
            .any(|(g1, j)| g1.len() != len || *j >= g2.len())
    {
        return Err(Error::InvalidIPVectorLength);
    }
    let one = vec![E::TargetField::one(); products.len()];
    let miller = (0..len.div_ceil(PREPARED_CHUNK))
        .into_par_iter()
        .map(|chunk| {
            let range = chunk * PREPARED_CHUNK..len.min((chunk + 1) * PREPARED_CHUNK);
            let prepared = g2
                .iter()
                .map(|v| {
                    v[range.clone()]
                        .iter()
                        .map(E::G2Prepared::from)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            #[cfg(test)]
            PREPARED_G2.with(|c| c.set(c.get() + g2.len() * range.len()));
            products
                .iter()
                .map(|terms| {
                    let (p, q): (Vec<E::G1Prepared>, Vec<E::G2Prepared>) = terms
                        .iter()
                        .flat_map(|(g1, j)| {
                            g1[range.clone()]
                                .iter()
                                .map(E::G1Prepared::from)
                                .zip(prepared[*j].iter().cloned())
                        })
                        .unzip();
                    E::multi_miller_loop(p, q).0
                })
                .collect::<Vec<_>>()
        })
        .reduce(
            || one.clone(),
            |a, b| a.into_iter().zip(b).map(|(x, y)| x * y).collect(),
        );
    Ok(miller)
}

/// Applies parallel final exponentiation to a batch of Miller loop outputs.
pub(crate) fn final_exponentiations<E: Pairing>(
    miller: Vec<E::TargetField>,
) -> Result<Vec<E::TargetField>, Error> {
    #[cfg(test)]
    FINAL_EXPONENTIATIONS.with(|c| c.set(c.get() + miller.len()));
    if std::any::TypeId::of::<E>() == std::any::TypeId::of::<ark_bn254::Bn254>() {
        let miller_bn = crate::bn254::cast_vec::<E::TargetField, ark_bn254::Fq12>(miller).unwrap();
        let out: Result<Vec<ark_bn254::Fq12>, Error> = miller_bn
            .into_par_iter()
            .map(|f| {
                crate::bn254::field::final_exponentiation_bn254(f).ok_or(Error::InvalidPairing)
            })
            .collect();
        return Ok(crate::bn254::cast_vec::<ark_bn254::Fq12, E::TargetField>(out?).unwrap());
    }
    miller
        .into_par_iter()
        .map(|f| {
            E::final_exponentiation(MillerLoopOutput(f))
                .map(|out| out.0)
                .ok_or(Error::InvalidPairing)
        })
        .collect()
}

/// Returns every product's pairing value. All vectors have one common length.
/// Each shared G2 vector is prepared once per chunk of indices for all products
/// that consume it, and the Miller loops of one product are multiplied before
/// its single final exponentiation, which equals the product of its pairings.
pub(crate) fn pairing_products<E: Pairing>(
    g2: &[&[E::G2Affine]],
    products: &[Terms<'_, E::G1Affine>],
) -> Result<Vec<E::TargetField>, Error> {
    let miller = miller_products::<E>(g2, products)?;
    final_exponentiations::<E>(miller)
}

pub(crate) fn multiexponentiation<G: AffineRepr>(
    left: &[G],
    right: &[G::ScalarField],
) -> Result<G::Group, Error> {
    if left.len() != right.len() {
        return Err(Error::InvalidPairing);
    }
    #[cfg(feature = "gpu")]
    if left.len() >= gpu_accel::GPU_MSM_THRESHOLD {
        if let (Some(bases), Some(scalars)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(left),
            crate::bn254::cast_slice::<G::ScalarField, ark_bn254::Fr>(right),
        ) {
            let res = gpu_accel::msm_g1(bases, scalars)?;
            return Ok(*crate::bn254::cast_ref::<ark_bn254::G1Projective, G::Group>(&res).unwrap());
        }
        if let (Some(bases), Some(scalars)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(left),
            crate::bn254::cast_slice::<G::ScalarField, ark_bn254::Fr>(right),
        ) {
            let res = gpu_accel::msm_g2(bases, scalars)?;
            return Ok(*crate::bn254::cast_ref::<ark_bn254::G2Projective, G::Group>(&res).unwrap());
        }
    }
    Ok(crate::bn254::msm::msm(left, right))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Bn254, Fq12, G1Affine, G1Projective, G2Affine, G2Projective};
    use ark_ec::CurveGroup;
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    fn g1s(rng: &mut rand_chacha::ChaChaRng, len: usize) -> Vec<G1Affine> {
        (0..len)
            .map(|i| match i % 7 {
                3 => G1Affine::zero(),
                _ => G1Projective::rand(rng).into_affine(),
            })
            .collect()
    }
    fn g2s(rng: &mut rand_chacha::ChaChaRng, len: usize) -> Vec<G2Affine> {
        (0..len)
            .map(|i| match i % 5 {
                2 => G2Affine::zero(),
                _ => G2Projective::rand(rng).into_affine(),
            })
            .collect()
    }
    fn oracle(terms: &[(&[G1Affine], &[G2Affine])]) -> Fq12 {
        terms
            .iter()
            .flat_map(|(g1, g2)| g1.iter().zip(g2.iter()))
            .map(|(a, b)| Bn254::pairing(*a, *b).0)
            .product()
    }

    #[test]
    fn shared_preparation_matches_independent_pairings() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(3);
        for len in [
            0,
            1,
            PREPARED_CHUNK - 1,
            PREPARED_CHUNK,
            PREPARED_CHUNK + 1,
            3 * PREPARED_CHUNK + 5,
        ] {
            let (x, y) = (g1s(&mut rng, len), g1s(&mut rng, len));
            let (p, q) = (g2s(&mut rng, len), g2s(&mut rng, len));
            let out = pairing_products::<Bn254>(
                &[&p, &q],
                &[&[(&x, 0), (&y, 1)], &[(&x, 1)], &[(&y, 0), (&y, 0)], &[]],
            )
            .unwrap();
            assert_eq!(
                out,
                vec![
                    oracle(&[(&x, &p), (&y, &q)]),
                    oracle(&[(&x, &q)]),
                    oracle(&[(&y, &p), (&y, &p)]),
                    Fq12::one(),
                ],
                "len={len}"
            );
        }
    }

    #[test]
    fn shared_preparation_rejects_mismatched_vectors() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(4);
        let (x, p) = (g1s(&mut rng, 4), g2s(&mut rng, 4));
        assert!(pairing_products::<Bn254>(&[&p], &[&[(&x, 0)]]).is_ok());
        for result in [
            pairing_products::<Bn254>(&[&p, &p[1..]], &[&[(&x, 0)]]),
            pairing_products::<Bn254>(&[&p], &[&[(&x[1..], 0)]]),
            pairing_products::<Bn254>(&[&p], &[&[(&x, 1)]]),
        ] {
            assert!(matches!(result, Err(Error::InvalidIPVectorLength)));
        }
    }
}
