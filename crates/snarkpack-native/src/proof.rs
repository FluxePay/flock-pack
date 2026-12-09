use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
use ark_ff::{Field, One, PrimeField, Zero};
use ark_serialize::{
    CanonicalDeserialize, CanonicalSerialize, Compress, SerializationError, Valid, Validate,
};
use rayon::prelude::*;
use std::io::{Read, Write};

use super::Error;
use super::{
    commitment::{self, Output},
    srs,
};

/// AggregateProof contains all elements to verify n aggregated Groth16 proofs
/// using inner pairing product arguments. This proof can be created by any
/// party in possession of valid Groth16 proofs.
#[derive(CanonicalSerialize, CanonicalDeserialize, Debug, Clone)]
pub struct AggregateProof<E: Pairing> {
    /// commitment to A and B using the pair commitment scheme needed to verify
    /// TIPP relation.
    pub com_ab: commitment::Output<<E as Pairing>::TargetField>,
    /// commit to C separate since we use it only in MIPP
    pub com_c: commitment::Output<<E as Pairing>::TargetField>,
    /// $A^r * B = Z$ is the left value on the aggregated Groth16 equation
    pub ip_ab: <E as Pairing>::TargetField,
    /// $C^r$ is used on the right side of the aggregated Groth16 equation
    pub agg_c: E::G1Affine,
    pub tmipp: TippMippProof<E>,
}

impl<E: Pairing> PartialEq for AggregateProof<E> {
    fn eq(&self, other: &Self) -> bool {
        self.com_ab == other.com_ab
            && self.com_c == other.com_c
            && self.ip_ab == other.ip_ab
            && self.agg_c == other.agg_c
            && self.tmipp == other.tmipp
    }
}

impl<E: Pairing> AggregateProof<E> {
    /// Performs some high level checks on the length of vectors and others to
    /// make sure all items in the proofs are consistent with each other.
    pub fn parsing_check(&self) -> Result<(), Error> {
        let gipa = &self.tmipp.gipa;
        // 1. Check length of the proofs
        if gipa.nproofs < 2 || gipa.nproofs as usize > srs::MAX_SRS_SIZE {
            return Err(Error::InvalidProof(
                "Proof length out of bounds".to_string(),
            ));
        }
        // 2. Check if it's a power of two
        if !gipa.nproofs.is_power_of_two() {
            return Err(Error::InvalidProof(
                "Proof length not a power of two".to_string(),
            ));
        }
        // 3. Check all vectors are of the same length and of the correct length
        let ref_len = GipaProof::<E>::log_proofs(gipa.nproofs as usize);
        let all_same = ref_len == gipa.comms_ab.len()
            && ref_len == gipa.comms_c.len()
            && ref_len == gipa.z_ab.len()
            && ref_len == gipa.z_c.len();
        if !all_same {
            return Err(Error::InvalidProof(
                "Proof vectors unequal sizes".to_string(),
            ));
        }
        let top_gt = [
            &self.com_ab.0,
            &self.com_ab.1,
            &self.com_c.0,
            &self.com_c.1,
            &self.ip_ab,
        ];
        let (inner_res, top_res) = rayon::join(
            || self.check(),
            || {
                top_gt
                    .par_iter()
                    .map(|v| check_gt::<E>(v))
                    .collect::<Vec<_>>()
            },
        );
        inner_res?;
        for r in top_res {
            r?;
        }
        Ok(())
    }

    /// Writes the aggregate proof to the given destination. This method is for
    /// high level protocol to use it as a library. If you want to use within
    /// another arkwork protocol, you can use the underlying implementation of
    /// `CanonicalSerialize`.
    pub fn write<W: Write>(&self, mut out: W) -> Result<(), Error> {
        self.serialize_compressed(&mut out)
            .map_err(|e| Error::Serialization(e))
    }

    /// Reads the aggregate proof to the given destination. This method is for
    /// high level protocol to use it as a library. If you want to use within
    /// another arkwork protocol, you can use the underlying implementation of
    /// `CanonicalSerialize`.
    pub fn read<R: Read>(mut source: R) -> Result<Self, Error> {
        Self::deserialize_compressed(&mut source).map_err(|e| Error::Serialization(e))
    }
}

/// It contains all elements derived in the GIPA loop for both TIPP and MIPP at
/// the same time. Serialization is done manually here for better inspection
/// (CanonicalSerialization is implemented manually, not via the macro).
#[derive(Debug, Clone)]
pub struct GipaProof<E: Pairing> {
    pub nproofs: u32,
    pub comms_ab: Vec<(
        commitment::Output<<E as Pairing>::TargetField>,
        commitment::Output<<E as Pairing>::TargetField>,
    )>,
    pub comms_c: Vec<(
        commitment::Output<<E as Pairing>::TargetField>,
        commitment::Output<<E as Pairing>::TargetField>,
    )>,
    pub z_ab: Vec<(<E as Pairing>::TargetField, <E as Pairing>::TargetField)>,
    pub z_c: Vec<(E::G1Affine, E::G1Affine)>,
    pub final_a: E::G1Affine,
    pub final_b: E::G2Affine,
    pub final_c: E::G1Affine,
    /// final commitment keys $v$ and $w$ - there is only one element at the
    /// end for v1 and v2 hence it's a tuple.
    pub final_vkey: (E::G2Affine, E::G2Affine),
    pub final_wkey: (E::G1Affine, E::G1Affine),
}

impl<E: Pairing> PartialEq for GipaProof<E> {
    fn eq(&self, other: &Self) -> bool {
        self.nproofs == other.nproofs
            && self.comms_ab == other.comms_ab
            && self.comms_c == other.comms_c
            && self.z_ab == other.z_ab
            && self.z_c == other.z_c
            && self.final_a == other.final_a
            && self.final_b == other.final_b
            && self.final_c == other.final_c
            && self.final_vkey == other.final_vkey
            && self.final_wkey == other.final_wkey
    }
}

impl<E: Pairing> GipaProof<E> {
    fn log_proofs(nproofs: usize) -> usize {
        nproofs.ilog2() as usize
    }
}

impl<E: Pairing> CanonicalSerialize for GipaProof<E> {
    fn serialized_size(&self, compress: Compress) -> usize {
        self.nproofs.serialized_size(compress)
            + self
                .comms_ab
                .iter()
                .map(|x| x.serialized_size(compress))
                .sum::<usize>()
            + self
                .comms_c
                .iter()
                .map(|x| x.serialized_size(compress))
                .sum::<usize>()
            + self
                .z_ab
                .iter()
                .map(|x| x.serialized_size(compress))
                .sum::<usize>()
            + self
                .z_c
                .iter()
                .map(|x| x.serialized_size(compress))
                .sum::<usize>()
            + self.final_a.serialized_size(compress)
            + self.final_b.serialized_size(compress)
            + self.final_c.serialized_size(compress)
            + self.final_vkey.serialized_size(compress)
            + self.final_wkey.serialized_size(compress)
    }
    fn serialize_with_mode<W: Write>(
        &self,
        mut out: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        if self.nproofs < 2
            || self.nproofs as usize > srs::MAX_SRS_SIZE
            || !self.nproofs.is_power_of_two()
        {
            return Err(SerializationError::InvalidData);
        }
        let log_proofs = Self::log_proofs(self.nproofs as usize);
        if self.comms_ab.len() != log_proofs
            || self.comms_c.len() != log_proofs
            || self.z_ab.len() != log_proofs
            || self.z_c.len() != log_proofs
        {
            return Err(SerializationError::InvalidData);
        }

        // number of proofs
        self.nproofs.serialize_with_mode(&mut out, compress)?;

        // comms_ab
        for (x, y) in &self.comms_ab {
            x.serialize_with_mode(&mut out, compress)?;
            y.serialize_with_mode(&mut out, compress)?;
        }

        // comms_c
        for (x, y) in &self.comms_c {
            x.serialize_with_mode(&mut out, compress)?;
            y.serialize_with_mode(&mut out, compress)?;
        }

        // z_ab
        for (x, y) in &self.z_ab {
            x.serialize_with_mode(&mut out, compress)?;
            y.serialize_with_mode(&mut out, compress)?;
        }

        // z_c
        for (x, y) in &self.z_c {
            x.serialize_with_mode(&mut out, compress)?;
            y.serialize_with_mode(&mut out, compress)?;
        }

        // final values of the loop
        self.final_a.serialize_with_mode(&mut out, compress)?;
        self.final_b.serialize_with_mode(&mut out, compress)?;
        self.final_c.serialize_with_mode(&mut out, compress)?;

        // final commitment keys
        self.final_vkey.serialize_with_mode(&mut out, compress)?;
        self.final_wkey.serialize_with_mode(&mut out, compress)?;

        Ok(())
    }
}

impl<E> Valid for GipaProof<E>
where
    E: Pairing,
{
    fn check(&self) -> Result<(), SerializationError> {
        if self.nproofs < 2
            || self.nproofs as usize > srs::MAX_SRS_SIZE
            || !self.nproofs.is_power_of_two()
        {
            return Err(SerializationError::InvalidData);
        }
        let rounds = Self::log_proofs(self.nproofs as usize);
        if [
            self.comms_ab.len(),
            self.comms_c.len(),
            self.z_ab.len(),
            self.z_c.len(),
        ]
        .iter()
        .any(|n| *n != rounds)
        {
            return Err(SerializationError::InvalidData);
        }
        let mut gt_values = Vec::with_capacity(
            4 * (self.comms_ab.len() + self.comms_c.len()) + 2 * self.z_ab.len(),
        );
        for (l, r) in self.comms_ab.iter().chain(self.comms_c.iter()) {
            gt_values.extend([&l.0, &l.1, &r.0, &r.1]);
        }
        for (l, r) in &self.z_ab {
            gt_values.push(l);
            gt_values.push(r);
        }
        let gt_results: Vec<Result<(), SerializationError>> = gt_values
            .par_iter()
            .map(|x| check_gt::<E>(x))
            .collect();
        for res in gt_results {
            res?;
        }
        self.z_c.check()?;
        self.final_a.check()?;
        self.final_b.check()?;
        self.final_c.check()?;
        self.final_vkey.check()?;
        self.final_wkey.check()?;
        Ok(())
    }
}

impl<E> CanonicalDeserialize for GipaProof<E>
where
    E: Pairing,
{
    fn deserialize_with_mode<R: Read>(
        mut source: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        let result = {
            let nproofs = u32::deserialize_compressed(&mut source)?;
            if nproofs < 2 || nproofs as usize > srs::MAX_SRS_SIZE || !nproofs.is_power_of_two() {
                return Err(SerializationError::InvalidData);
            }

            let log_proofs = Self::log_proofs(nproofs as usize);

            let mut comms_ab = Vec::with_capacity(log_proofs);
            for _ in 0..log_proofs {
                comms_ab.push((
                    Output::<<E as Pairing>::TargetField>::deserialize_with_mode(
                        &mut source,
                        compress,
                        Validate::No,
                    )?,
                    Output::<<E as Pairing>::TargetField>::deserialize_with_mode(
                        &mut source,
                        compress,
                        Validate::No,
                    )?,
                ));
            }

            let mut comms_c = Vec::with_capacity(log_proofs);
            for _ in 0..log_proofs {
                comms_c.push((
                    Output::<<E as Pairing>::TargetField>::deserialize_with_mode(
                        &mut source,
                        compress,
                        Validate::No,
                    )?,
                    Output::<<E as Pairing>::TargetField>::deserialize_with_mode(
                        &mut source,
                        compress,
                        Validate::No,
                    )?,
                ));
            }

            let mut z_ab = Vec::with_capacity(log_proofs);
            for _ in 0..log_proofs {
                z_ab.push((
                    <E as Pairing>::TargetField::deserialize_with_mode(
                        &mut source,
                        compress,
                        Validate::No,
                    )?,
                    <E as Pairing>::TargetField::deserialize_with_mode(
                        &mut source,
                        compress,
                        Validate::No,
                    )?,
                ));
            }

            let mut z_c = Vec::with_capacity(log_proofs);
            for _ in 0..log_proofs {
                z_c.push((
                    E::G1Affine::deserialize_with_mode(&mut source, compress, Validate::No)?,
                    E::G1Affine::deserialize_with_mode(&mut source, compress, Validate::No)?,
                ));
            }

            let final_a = E::G1Affine::deserialize_with_mode(&mut source, compress, Validate::No)?;
            let final_b = E::G2Affine::deserialize_with_mode(&mut source, compress, Validate::No)?;
            let final_c = E::G1Affine::deserialize_with_mode(&mut source, compress, Validate::No)?;

            let final_vkey = (
                E::G2Affine::deserialize_with_mode(&mut source, compress, Validate::No)?,
                E::G2Affine::deserialize_with_mode(&mut source, compress, Validate::No)?,
            );
            let final_wkey = (
                E::G1Affine::deserialize_with_mode(&mut source, compress, Validate::No)?,
                E::G1Affine::deserialize_with_mode(&mut source, compress, Validate::No)?,
            );

            GipaProof {
                nproofs,
                comms_ab,
                comms_c,
                z_ab,
                z_c,
                final_a,
                final_b,
                final_c,
                final_vkey,
                final_wkey,
            }
        };
        if let Validate::Yes = validate {
            result.check()?;
        }
        Ok(result)
    }
}

/// It contains the GIPA recursive elements as well as the KZG openings for v
/// and w
#[derive(CanonicalSerialize, CanonicalDeserialize, Debug, Clone)]
pub struct TippMippProof<E: Pairing> {
    pub gipa: GipaProof<E>,
    pub vkey_opening: KZGOpening<E::G2Affine>,
    pub wkey_opening: KZGOpening<E::G1Affine>,
}

impl<E: Pairing> PartialEq for TippMippProof<E> {
    fn eq(&self, other: &Self) -> bool {
        self.gipa == other.gipa
            && self.vkey_opening == other.vkey_opening
            && self.wkey_opening == other.wkey_opening
    }
}

/// KZGOpening represents the KZG opening of a commitment key (which is a tuple
/// given commitment keys are a tuple).
#[derive(Clone, Debug, PartialEq, CanonicalSerialize, CanonicalDeserialize)]
pub struct KZGOpening<G: AffineRepr>(pub G, pub G);

impl<G: AffineRepr> KZGOpening<G> {
    pub fn new_from_proj(a: G::Group, b: G::Group) -> Self {
        KZGOpening(a.into_affine(), b.into_affine())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::commitment::Output as O;
    use ark_bn254::{Bn254, G1Affine, G2Affine};

    fn fake_proof() -> AggregateProof<Bn254> {
        // create pairing, as pairing results can be compressed
        let p = G1Affine::generator();
        let q = G2Affine::generator();
        let a = Bn254::pairing(p, q);

        AggregateProof::<Bn254> {
            com_ab: O(a.0, a.0),
            com_c: O(a.0, a.0),
            ip_ab: a.0,
            agg_c: G1Affine::generator(),
            tmipp: TippMippProof::<Bn254> {
                gipa: GipaProof {
                    nproofs: 4,
                    comms_ab: vec![(O(a.0, a.0), O(a.0, a.0)), (O(a.0, a.0), O(a.0, a.0))],
                    comms_c: vec![(O(a.0, a.0), O(a.0, a.0)), (O(a.0, a.0), O(a.0, a.0))],
                    z_ab: vec![(a.0, a.0), (a.0, a.0)],
                    z_c: vec![
                        (G1Affine::generator(), G1Affine::generator()),
                        (G1Affine::generator(), G1Affine::generator()),
                    ],
                    final_a: G1Affine::generator(),
                    final_b: G2Affine::generator(),
                    final_c: G1Affine::generator(),
                    final_vkey: (G2Affine::generator(), G2Affine::generator()),
                    final_wkey: (G1Affine::generator(), G1Affine::generator()),
                },
                vkey_opening: KZGOpening(G2Affine::generator(), G2Affine::generator()),
                wkey_opening: KZGOpening(G1Affine::generator(), G1Affine::generator()),
            },
        }
    }

    #[test]
    fn test_proof_io() {
        let proof = fake_proof();
        let mut buffer = Vec::new();
        proof.write(&mut buffer).unwrap();
        let out = AggregateProof::<Bn254>::read(std::io::Cursor::new(&buffer)).unwrap();
        assert_eq!(proof, out);

        let mut bad = proof.clone();
        bad.tmipp.gipa.nproofs = 0;
        assert!(bad.write(&mut Vec::new()).is_err());

        let mut mismatched = proof.clone();
        mismatched.tmipp.gipa.comms_ab.pop();
        assert!(mismatched.write(&mut Vec::new()).is_err());
    }

    #[test]
    fn test_proof_check() {
        let p = G1Affine::generator();
        let q = G2Affine::generator();
        let a = Bn254::pairing(p, q);

        let mut proof = fake_proof();
        proof.parsing_check().expect("proof should be valid");

        let oldn = proof.tmipp.gipa.nproofs;
        proof.tmipp.gipa.nproofs = 14;
        proof.parsing_check().expect_err("proof should be invalid");
        proof.tmipp.gipa.nproofs = oldn;

        proof
            .tmipp
            .gipa
            .comms_ab
            .append(&mut vec![(Output(a.0, a.0), Output(a.0, a.0))]);
        proof.parsing_check().expect_err("Proof should be invalid");
    }
}

// Raw extension-field elements are not automatically members of GT.
fn check_gt<E: Pairing>(value: &E::TargetField) -> Result<(), SerializationError> {
    if let Some(v) = crate::bn254::cast_ref::<E::TargetField, ark_bn254::Fq12>(value) {
        if !crate::bn254::gt::is_in_gt_subgroup(v) {
            return Err(SerializationError::InvalidData);
        }
        return Ok(());
    }
    if value.is_zero() || value.pow(E::ScalarField::MODULUS) != E::TargetField::one() {
        return Err(SerializationError::InvalidData);
    }
    Ok(())
}
