//! Exact chained BLAKE3 typed transcript; independent of Merlin framing.
use super::{
    native,
    trust::TrustedBundle,
    wire::{self, Result},
};
use ark04_bn254::{Bn254, Fq12, Fr, G1Affine, G2Affine};
use ark04_ff::{One, PrimeField, Zero};
use snarkpack_native::Transcript;

pub(crate) fn preimage(label: &[u8], items: &[Vec<u64>]) -> Vec<u64> {
    [
        wire::label(b"flock-bn254-snarkpack"),
        wire::label(label),
        wire::sequence(items),
    ]
    .concat()
}
pub(crate) fn hash32(label: &[u8], items: &[Vec<u64>]) -> [u8; 32] {
    *blake3::hash(&wire::bytes(&preimage(label, items))).as_bytes()
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Challenge {
    pub label: &'static [u8],
    pub preimage: Vec<u8>,
    pub xof: [u8; 64],
    pub scalar: [u64; 4],
    pub pending_count: usize,
}
pub struct NativeTranscript {
    state: [u8; 32],
    pending: Vec<Vec<u64>>,
    challenges: Vec<Challenge>,
    trust_prover_gt: bool,
}
impl NativeTranscript {
    pub fn new(trust: &TrustedBundle, publics: &[u64]) -> Result<Self> {
        Ok(Self {
            state: trust.hcom_hash(publics)?,
            pending: Vec::new(),
            challenges: Vec::new(),
            trust_prover_gt: false,
        })
    }
    /// Internal prover constructor: `Fq12` elements fed to `append_gt*` come
    /// directly from `final_exponentiation` inside the prover and are already
    /// in the prime-order `GT` subgroup.
    pub(crate) fn new_for_prover(trust: &TrustedBundle, publics: &[u64]) -> Result<Self> {
        Ok(Self {
            state: trust.hcom_hash(publics)?,
            pending: Vec::new(),
            challenges: Vec::new(),
            trust_prover_gt: true,
        })
    }
    pub fn state(&self) -> [u8; 32] {
        self.state
    }
    pub fn challenges(&self) -> &[Challenge] {
        &self.challenges
    }
    fn append(&mut self, label: &'static [u8], value: Vec<u64>) {
        self.pending
            .push(wire::sequence(&[wire::label(label), value]));
    }
}
impl Transcript<Bn254> for NativeTranscript {
    fn append_scalar(&mut self, label: &'static [u8], v: &Fr) {
        self.append(label, wire::record(2, &v.into_bigint().0));
    }
    fn append_g1(&mut self, label: &'static [u8], v: &G1Affine) {
        self.append(
            label,
            native::from_g1(*v).expect("valid native G1").encode(),
        );
    }
    fn append_g2(&mut self, label: &'static [u8], v: &G2Affine) {
        self.append(
            label,
            native::from_g2(*v).expect("valid native G2").encode(),
        );
    }
    fn append_gt(&mut self, label: &'static [u8], v: &Fq12) {
        let encoded = if self.trust_prover_gt {
            native::from_gt_prover_unchecked(*v).encode()
        } else {
            native::from_gt(*v).expect("valid native GT").encode()
        };
        self.append(label, encoded);
    }
    fn append_gt_pair(&mut self, label: &'static [u8], v: (&Fq12, &Fq12)) {
        let (gt0, gt1) = if self.trust_prover_gt {
            (
                native::from_gt_prover_unchecked(*v.0).encode(),
                native::from_gt_prover_unchecked(*v.1).encode(),
            )
        } else {
            rayon::join(
                || native::from_gt(*v.0).expect("valid native GT").encode(),
                || native::from_gt(*v.1).expect("valid native GT").encode(),
            )
        };
        self.append(label, wire::sequence(&[gt0, gt1]));
    }
    fn challenge_scalar(&mut self, label: &'static [u8]) -> Fr {
        let input = wire::bytes(&preimage(
            label,
            &[
                wire::record(7, &wire::words(&self.state).unwrap()),
                wire::sequence(&self.pending),
            ],
        ));
        let mut xof = [0; 64];
        blake3::Hasher::new()
            .update(&input)
            .finalize_xof()
            .fill(&mut xof);
        let mut value = Fr::from_le_bytes_mod_order(&xof);
        if value.is_zero() {
            value = Fr::one();
        }
        self.challenges.push(Challenge {
            label,
            preimage: input,
            xof,
            scalar: value.into_bigint().0,
            pending_count: self.pending.len(),
        });
        self.state.copy_from_slice(&xof[..32]);
        self.pending.clear();
        value
    }
}

use crate::trace::{BigUint, CircuitBuilder, PrimeField as CircuitField, Wire};
/// Constructor-owned public wires and raw hash state. No initial-state advice.
pub struct ConstrainedTranscript<'a> {
    b: &'a CircuitBuilder,
    pub publics: BigUint,
    state: [Wire; 4],
    pending: Vec<Vec<Wire>>,
}
impl<'a> ConstrainedTranscript<'a> {
    pub fn new(b: &'a CircuitBuilder, trust: &TrustedBundle) -> Self {
        let count = trust.n() * trust.l();
        let publics = BigUint::new_inout(b, 4 * count);
        let f = CircuitField::new(b, crate::SCALAR_MODULUS);
        for v in publics.limbs.chunks_exact(4) {
            f.assert_canonical(b, &BigUint { limbs: v.to_vec() });
        }
        let statement = trust
            .statement(&vec![0; 4 * count])
            .expect("checked trust");
        let offset = statement.len() - 6 * count;
        let mut wires = statement
            .iter()
            .map(|&w| b.add_constant_64(w))
            .collect::<Vec<_>>();
        for i in 0..count {
            wires[offset + 6 * i + 2..offset + 6 * i + 6]
                .copy_from_slice(&publics.limbs[4 * i..4 * i + 4]);
        }
        let mut out = Self {
            b,
            publics,
            state: [b.add_constant_64(0); 4],
            pending: Vec::new(),
        };
        out.state = out.hash(b"hcom", &[wires], 4).try_into().unwrap();
        out
    }
    fn constants(&self, w: &[u64]) -> Vec<Wire> {
        w.iter().map(|&v| self.b.add_constant_64(v)).collect()
    }
    fn record(&self, tag: u64, p: &[Wire]) -> Vec<Wire> {
        [self.constants(&[tag, p.len() as u64]), p.to_vec()].concat()
    }
    fn sequence(&self, items: &[Vec<Wire>]) -> Vec<Wire> {
        self.record(
            9,
            &[self.constants(&[items.len() as u64]), items.concat()].concat(),
        )
    }
    fn hash(&self, label: &[u8], items: &[Vec<Wire>], length: usize) -> Vec<Wire> {
        let words = [
            self.constants(&wire::label(b"flock-bn254-snarkpack")),
            self.constants(&wire::label(label)),
            self.sequence(items),
        ]
        .concat();
        crate::transcript::xof(self.b, &words, length)
    }
    fn append(&mut self, label: &'static [u8], value: Vec<Wire>) {
        self.pending
            .push(self.sequence(&[self.constants(&wire::label(label)), value]));
    }
    pub fn append_scalar(&mut self, label: &'static [u8], value: &BigUint) {
        assert_eq!(value.limbs.len(), 4);
        CircuitField::new(self.b, crate::SCALAR_MODULUS).assert_canonical(self.b, value);
        self.append(label, self.record(2, &value.limbs));
    }
    pub fn append_g1(
        &mut self,
        label: &'static [u8],
        value: &crate::group::Point<crate::extension::Fp>,
    ) {
        let c = crate::extension::Context::new(self.b);
        value.assert_g1(&c);
        self.append(
            label,
            self.record(4, &crate::transcript::point_words(&c, value)),
        );
    }
    pub fn append_g2(
        &mut self,
        label: &'static [u8],
        value: &crate::group::Point<crate::extension::Fp2>,
    ) {
        let c = crate::extension::Context::new(self.b);
        value.assert_g2(&c);
        self.append(
            label,
            self.record(5, &crate::transcript::point_words(&c, value)),
        );
    }
    pub fn append_gt(&mut self, label: &'static [u8], value: &super::target::Gt) {
        use crate::extension::Element;
        self.append(label, self.record(6, &value.value().wires()));
    }
    pub fn append_gt_pair(
        &mut self,
        label: &'static [u8],
        values: (&super::target::Gt, &super::target::Gt),
    ) {
        use crate::extension::Element;
        self.append(
            label,
            self.sequence(&[
                self.record(6, &values.0.value().wires()),
                self.record(6, &values.1.value().wires()),
            ]),
        );
    }
    pub fn challenge_scalar(&mut self, label: &'static [u8]) -> BigUint {
        let output = self.hash(
            label,
            &[self.record(7, &self.state), self.sequence(&self.pending)],
            8,
        );
        self.state.copy_from_slice(&output[..4]);
        self.pending.clear();
        super::scalar::nonzero_from_words(self.b, &output.try_into().unwrap())
    }
    pub fn state(&self) -> [Wire; 4] {
        self.state
    }
}
