use ark_ec::pairing::Pairing;
use ark_ff::Field;
use ark_serialize::{CanonicalSerialize, Compress};
use merlin::Transcript as Merlin;
use std::marker::PhantomData;

/// Curve-typed protocol events. Context seeding belongs to the constructor.
pub trait Transcript<E: Pairing> {
    fn append_scalar(&mut self, label: &'static [u8], value: &E::ScalarField);
    fn append_g1(&mut self, label: &'static [u8], value: &E::G1Affine);
    fn append_g2(&mut self, label: &'static [u8], value: &E::G2Affine);
    fn append_gt(&mut self, label: &'static [u8], value: &E::TargetField);
    fn append_gt_pair(&mut self, label: &'static [u8], value: (&E::TargetField, &E::TargetField));
    fn challenge_scalar(&mut self, label: &'static [u8]) -> E::ScalarField;
}

#[derive(Clone)]
pub struct MerlinTranscript<E: Pairing> {
    inner: Merlin,
    curve: PhantomData<E>,
}

pub fn new_merlin_transcript<E: Pairing>(label: &'static [u8]) -> MerlinTranscript<E> {
    MerlinTranscript {
        inner: Merlin::new(label),
        curve: PhantomData,
    }
}
impl<E: Pairing> MerlinTranscript<E> {
    /// Caller-trusted application context; never used to dispatch protocol events.
    pub fn append_context<S: CanonicalSerialize>(&mut self, label: &'static [u8], value: &S) {
        // Preserve the original Merlin framing, including its zero-filled prefix.
        let mut bytes = vec![0; value.serialized_size(Compress::Yes)];
        value
            .serialize_compressed(&mut bytes)
            .expect("serialization failed");
        self.inner.append_message(label, &bytes);
    }
    pub fn domain_sep(&mut self) {
        self.inner
            .append_message(b"dom-sep", b"groth16-aggregation-snarkpack");
    }
}
/// Original Merlin rejection sampler, also available for small-field boundary tests.
pub fn merlin_nonzero<F: Field>(inner: &mut Merlin, label: &'static [u8]) -> F {
    let mut bytes = [0; 64];
    loop {
        inner.challenge_bytes(label, &mut bytes);
        if let Some(value) = F::from_random_bytes(&bytes) {
            if !value.is_zero() {
                return value;
            }
        }
    }
}
impl<E: Pairing> Transcript<E> for MerlinTranscript<E> {
    fn append_scalar(&mut self, label: &'static [u8], value: &E::ScalarField) {
        self.append_context(label, value);
    }
    fn append_g1(&mut self, label: &'static [u8], value: &E::G1Affine) {
        self.append_context(label, value);
    }
    fn append_g2(&mut self, label: &'static [u8], value: &E::G2Affine) {
        self.append_context(label, value);
    }
    fn append_gt(&mut self, label: &'static [u8], value: &E::TargetField) {
        self.append_context(label, value);
    }
    fn append_gt_pair(&mut self, label: &'static [u8], value: (&E::TargetField, &E::TargetField)) {
        self.append_context(label, &(*value.0, *value.1));
    }
    fn challenge_scalar(&mut self, label: &'static [u8]) -> E::ScalarField {
        merlin_nonzero(&mut self.inner, label)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use ark_bls12_381::{Bls12_381, G1Affine};
    use ark_ec::AffineRepr;
    #[test]
    fn transcript() {
        let mut a = new_merlin_transcript::<Bls12_381>(b"test");
        a.append_g1(b"point", &G1Affine::generator());
        let mut b = new_merlin_transcript::<Bls12_381>(b"test");
        b.append_g1(b"point", &G1Affine::generator());
        assert_eq!(a.challenge_scalar(b"scalar"), b.challenge_scalar(b"scalar"));
    }
}

/// Bind the terminal GIPA messages before deriving the adaptive KZG opening point.
/// The stateful transcript already contains every ordered cross message and folding coin.
pub(crate) fn kzg_challenge<E: ark_ec::pairing::Pairing>(
    transcript: &mut impl Transcript<E>,
    proof: &crate::proof::GipaProof<E>,
    last_challenge: &E::ScalarField,
) -> E::ScalarField {
    transcript.append_scalar(b"c_inv", last_challenge);
    transcript.append_g1(b"final-a", &proof.final_a);
    transcript.append_g2(b"final-b", &proof.final_b);
    transcript.append_g1(b"final-c", &proof.final_c);
    let link = transcript.challenge_scalar(b"gipa-extra-link");
    transcript.append_scalar(b"kzg-challenge", &link);
    transcript.append_g2(b"vkey0", &proof.final_vkey.0);
    transcript.append_g2(b"vkey1", &proof.final_vkey.1);
    transcript.append_g1(b"wkey0", &proof.final_wkey.0);
    transcript.append_g1(b"wkey1", &proof.final_wkey.1);
    transcript.append_g1(b"final-a", &proof.final_a);
    transcript.append_g2(b"final-b", &proof.final_b);
    transcript.append_g1(b"final-c", &proof.final_c);
    transcript.challenge_scalar(b"z-challenge")
}
