use crate::{batch_into_affine, Error};
use ark_ec::{pairing::Pairing, AffineRepr};
use ark_ff::CyclotomicMultSubgroup;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{fmt::Debug, ops::AddAssign, vec::Vec};
use rayon::prelude::*;
/// This module implements two binding commitment schemes used in the Groth16
/// aggregation.
/// The first one is a commitment scheme that commits to a single vector $a$ of
/// length n in the second base group $G_1$ (for example):
/// * it requires a structured SRS $v_1$ of the form $(h,h^u,h^{u^2}, ...
/// ,g^{h^{n-1}})$ with $h \in G_2$ being a random generator of $G_2$ and $u$ a
/// random scalar (coming from a power of tau ceremony for example)
/// * it requires a second structured SRS $v_2$ of the form $(h,h^v,h^{v^2},
/// ...$ with $v$ being a random scalar different than u (coming from another
/// power of tau ceremony for example)
/// The Commitment is a tuple $(\prod_{i=0}^{n-1} e(a_i,v_{1,i}),
/// \prod_{i=0}^{n-1} e(a_i,v_{2,i}))$
///
/// The second one takes two vectors $a \in G_1^n$ and $b \in G_2^n$ and commits
/// to them using a similar approach as above. It requires an additional SRS
/// though:
/// * $v_1$ and $v_2$ stay the same
/// * An additional tuple $w_1 = (g^{u^n},g^{u^{n+1}},...g^{u^{2n-1}})$ and $w_2 =
/// (g^{v^n},g^{v^{n+1},...,g^{v^{2n-1}})$ where $g$ is a random generator of
/// $G_1$
/// The commitment scheme returns a tuple:
/// * $\prod_{i=0}^{n-1} e(a_i,v_{1,i})e(w_{1,i},b_i)$
/// * $\prod_{i=0}^{n-1} e(a_i,v_{2,i})e(w_{2,i},b_i)$
///
/// The second commitment scheme enables to save some KZG verification in the
/// verifier of the Groth16 verification protocol since we pack two vectors in
/// one commitment.
/// Key is a generic commitment key that is instanciated with g and h as basis,
/// and a and b as powers.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct Key<G: AffineRepr> {
    /// Exponent is a
    pub a: Vec<G>,
    /// Exponent is b
    pub b: Vec<G>,
}

/// Commitment key used by the "single" commitment on G1 values as
/// well as in the "pair" commtitment.
/// It contains $\{h^a^i\}_{i=1}^n$ and $\{h^b^i\}_{i=1}^n$
pub type VKey<E> = Key<<E as Pairing>::G2Affine>;

/// Commitment key used by the "pair" commitment. Note the sequence of
/// powers starts at $n$ already.
/// It contains $\{g^{a^{n+i}}\}_{i=1}^n$ and $\{g^{b^{n+i}}\}_{i=1}^n$
pub type WKey<E> = Key<<E as Pairing>::G1Affine>;

impl<G> Key<G>
where
    G: AffineRepr,
{
    /// Returns true if commitment keys have the exact required length.
    /// It is necessary for the IPP scheme to work that commitment
    /// key have the exact same number of arguments as the number of proofs to
    /// aggregate.
    pub fn has_correct_len(&self, n: usize) -> bool {
        self.a.len() == n && self.b.len() == n
    }

    /// Returns both vectors scaled by the given vector entrywise.
    /// In other words, it returns $\{v_i^{s_i}\}$
    pub fn scale(&self, s_vec: &[G::ScalarField]) -> Result<Self, Error> {
        if self.a.len() != s_vec.len() {
            return Err(Error::InvalidKeyLength);
        }
        if let (Some(a), Some(b), Some(s)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(&self.a),
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(&self.b),
            crate::bn254::cast_slice::<G::ScalarField, ark_bn254::Fr>(s_vec),
        ) {
            let (out_a, out_b) = crate::bn254::glv::scale_g1_pair(a, b, s);
            return Ok(Self {
                a: crate::bn254::cast_vec::<ark_bn254::G1Affine, G>(out_a).unwrap(),
                b: crate::bn254::cast_vec::<ark_bn254::G1Affine, G>(out_b).unwrap(),
            });
        }
        if let (Some(a), Some(b), Some(s)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(&self.a),
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(&self.b),
            crate::bn254::cast_slice::<G::ScalarField, ark_bn254::Fr>(s_vec),
        ) {
            let (out_a, out_b) = rayon::join(
                || crate::bn254::glv::scale_g2(a, s),
                || crate::bn254::glv::scale_g2(b, s),
            );
            return Ok(Self {
                a: crate::bn254::cast_vec::<ark_bn254::G2Affine, G>(out_a).unwrap(),
                b: crate::bn254::cast_vec::<ark_bn254::G2Affine, G>(out_b).unwrap(),
            });
        }
        let (a, b): (Vec<G::Group>, Vec<G::Group>) = self
            .a
            .par_iter()
            .zip(self.b.par_iter())
            .zip(s_vec.par_iter())
            .map(|((ap, bp), si)| (ap.mul(si), bp.mul(si)))
            .unzip();

        Ok(Self {
            a: batch_into_affine(&a),
            b: batch_into_affine(&b),
        })
    }

    /// Returns the left and right commitment key part. It makes copy.
    pub fn split(mut self, at: usize) -> (Self, Self) {
        let a_right = self.a.split_off(at);
        let b_right = self.b.split_off(at);
        (
            Self {
                a: self.a,
                b: self.b,
            },
            Self {
                a: a_right,
                b: b_right,
            },
        )
    }

    /// Takes a left and right commitment key and returns a commitment
    /// key $left \circ right^{scale} = (left_i*right_i^{scale} ...)$. This is
    /// required step during GIPA recursion.
    pub fn compress(&self, right: &Self, scale: &G::ScalarField) -> Result<Self, Error> {
        let left = self;
        if left.a.len() != right.a.len() {
            return Err(Error::InvalidKeyLength);
        }
        if let (Some(la), Some(lb), Some(ra), Some(rb), Some(s)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(&left.a),
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(&left.b),
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(&right.a),
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(&right.b),
            crate::bn254::cast_ref::<G::ScalarField, ark_bn254::Fr>(scale),
        ) {
            let decomp = crate::bn254::glv::G1GlvDecomp::from_scalar(s);
            let (out_a, out_b) = rayon::join(
                || crate::bn254::glv::fold_g1_with_decomp(la, ra, &decomp),
                || crate::bn254::glv::fold_g1_with_decomp(lb, rb, &decomp),
            );
            return Ok(Self {
                a: crate::bn254::cast_vec::<ark_bn254::G1Affine, G>(out_a).unwrap(),
                b: crate::bn254::cast_vec::<ark_bn254::G1Affine, G>(out_b).unwrap(),
            });
        }
        if let (Some(la), Some(lb), Some(ra), Some(rb), Some(s)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(&left.a),
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(&left.b),
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(&right.a),
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(&right.b),
            crate::bn254::cast_ref::<G::ScalarField, ark_bn254::Fr>(scale),
        ) {
            let decomp = crate::bn254::glv::G2GlvDecomp::from_scalar(s);
            let (out_a, out_b) = rayon::join(
                || crate::bn254::glv::fold_g2_with_decomp(la, ra, &decomp),
                || crate::bn254::glv::fold_g2_with_decomp(lb, rb, &decomp),
            );
            return Ok(Self {
                a: crate::bn254::cast_vec::<ark_bn254::G2Affine, G>(out_a).unwrap(),
                b: crate::bn254::cast_vec::<ark_bn254::G2Affine, G>(out_b).unwrap(),
            });
        }
        let (a, b): (Vec<G::Group>, Vec<G::Group>) = left
            .a
            .par_iter()
            .zip(left.b.par_iter())
            .zip(right.a.par_iter())
            .zip(right.b.par_iter())
            .map(|(((left_a, left_b), right_a), right_b)| {
                let mut ra = right_a.mul(scale);
                let mut rb = right_b.mul(scale);
                ra.add_assign(left_a);
                rb.add_assign(left_b);
                (ra, rb)
            })
            .unzip();

        Ok(Self {
            a: batch_into_affine(&a),
            b: batch_into_affine(&b),
        })
    }

    /// Returns the first values in the vector of v1 and v2 (respectively
    /// w1 and w2). When commitment key is of size one, it's a proxy to get the
    /// final values.
    pub fn first(&self) -> (G, G) {
        (self.a[0], self.b[0])
    }
}

/// Both commitment outputs a pair of $F_q^k$ element.
#[derive(PartialEq, CanonicalSerialize, CanonicalDeserialize, Clone, Debug)]
pub struct Output<F: CanonicalSerialize + CanonicalDeserialize + CyclotomicMultSubgroup>(
    pub F,
    pub F,
);
