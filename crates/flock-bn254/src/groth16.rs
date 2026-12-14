//! Ordinary fixed-key BN254 Groth16 with L >= 0 public scalars and a private variable proof.
use crate::trace::BigUint;
use crate::trace::{CircuitBuilder, WitnessFiller};
use crate::{PrimeField, SCALAR_MODULUS, transcript};
use crate::{
    extension::{Context, Element, Fp, Fp2, Fp12},
    group::Point,
    pairing::{Prepared, final_exponentiation, miller_loop},
};
use ark_bn254::{Bn254, Fr, G1Affine, G2Affine};
use ark_ec::pairing::Pairing;
use ark_ff::{AdditiveGroup, PrimeField as NativePrime};

#[derive(Clone)]
pub struct VerificationKey {
    pub alpha: G1Affine,
    pub beta: G2Affine,
    pub gamma: G2Affine,
    pub delta: G2Affine,
    pub k: Vec<G1Affine>,
}
#[derive(Clone)]
pub struct Proof {
    pub a: G1Affine,
    pub b: G2Affine,
    pub c: G1Affine,
}

pub struct VerifierCircuit {
    pub scalars: Vec<BigUint>,
    pub a: Point<Fp>,
    pub b: Point<Fp2>,
    pub c: Point<Fp>,
}
impl VerifierCircuit {
    /// Key validation is performed on fixed constants. Proof validation is entirely constrained.
    pub fn synthesize(builder: &CircuitBuilder, vk: &VerificationKey) -> Self {
        Self::validate_key(vk);
        let l = vk.k.len() - 1;
        let ctx = Context::new(builder);
        let c = &ctx;
        let instance = Self::allocate(c, l);
        let Self {
            scalars,
            a,
            b,
            c: proof_c,
        } = &instance;
        let l_point = if l == 0 {
            Point::<Fp>::from_native(c, vk.k[0])
        } else if l == 1 {
            Point::fixed_msm(c, &scalars[0], vk.k[0], vk.k[1])
        } else {
            Point::<Fp>::from_native(c, vk.k[0])
                .add(c, &Point::fixed_multi_msm(c, &vk.k[1..], scalars))
        };
        let variable = Prepared::variable(c, b);
        let gamma = Prepared::constant(c, -vk.gamma);
        let delta = Prepared::constant(c, -vk.delta);
        let miller = miller_loop(c, &[(a, &variable), (&l_point, &gamma), (proof_c, &delta)]);
        let paired = final_exponentiation(c, &miller);
        paired.assert_equal(c, &Fp12::constant(c, Bn254::pairing(vk.alpha, vk.beta).0));
        instance
    }
    fn validate_key(vk: &VerificationKey) {
        assert!(!vk.k.is_empty(), "verification key must contain IC_0");
        for p in std::iter::once(&vk.alpha).chain(&vk.k) {
            assert!(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve());
            assert!(
                !p.infinity || (p.x == Default::default() && p.y == Default::default()),
                "noncanonical infinity"
            );
        }
        for p in [vk.beta, vk.gamma, vk.delta] {
            assert!(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve());
            assert!(
                !p.infinity || (p.x == Default::default() && p.y == Default::default()),
                "noncanonical infinity"
            );
        }
    }
    fn allocate(c: &Context<'_>, l: usize) -> Self {
        let fr = PrimeField::new(c.b, SCALAR_MODULUS);
        let scalars = (0..l)
            .map(|_| {
                let scalar = BigUint::new_inout(c.b, 4);
                fr.assert_canonical(c.b, &scalar);
                scalar
            })
            .collect();
        let a = Point {
            x: Fp::witness(c),
            y: Fp::witness(c),
        };
        let b = Point {
            x: Fp2::witness(c),
            y: Fp2::witness(c),
        };
        let proof_c = Point {
            x: Fp::witness(c),
            y: Fp::witness(c),
        };
        a.assert_g1(c);
        b.assert_g2(c);
        proof_c.assert_g1(c);
        Self {
            scalars,
            a,
            b,
            c: proof_c,
        }
    }
    /// Supplies encodings only; no native proof verification participates in witness generation.
    pub fn populate(&self, w: &mut WitnessFiller, proof: &Proof, scalars: &[Fr]) {
        assert_eq!(scalars.len(), self.scalars.len(), "scalar count mismatch");
        assert!(
            !proof.a.infinity
                || (proof.a.x == ark_bn254::Fq::ZERO && proof.a.y == ark_bn254::Fq::ZERO),
            "noncanonical infinity"
        );
        assert!(
            !proof.c.infinity
                || (proof.c.x == ark_bn254::Fq::ZERO && proof.c.y == ark_bn254::Fq::ZERO),
            "noncanonical infinity"
        );
        assert!(
            !proof.b.infinity
                || (proof.b.x == ark_bn254::Fq2::ZERO && proof.b.y == ark_bn254::Fq2::ZERO),
            "noncanonical infinity"
        );
        for (wire, &scalar) in self.scalars.iter().zip(scalars) {
            wire.populate_limbs(w, &scalar.into_bigint().0);
        }
        for (wire, p) in [(&self.a, proof.a), (&self.c, proof.c)] {
            if p.infinity {
                wire.populate(w, ark_bn254::Fq::ZERO, ark_bn254::Fq::ZERO);
            } else {
                wire.populate(w, p.x, p.y);
            }
        }
        if proof.b.infinity {
            self.b
                .populate(w, ark_bn254::Fq2::ZERO, ark_bn254::Fq2::ZERO);
        } else {
            self.b.populate(w, proof.b.x, proof.b.y);
        }
    }
}

/// Transcript-weighted Groth16 equations under one trusted fixed key.
/// Classical random-oracle error is at most (Q+1)*2^-128 plus the applicable
/// outer knowledge/extraction failure and concrete hash-model error.
/// Public scalars occupy four canonical u64 words per public input, in proof-major order.
pub struct BatchVerifierCircuit {
    instances: Vec<VerifierCircuit>,
}

impl BatchVerifierCircuit {
    pub fn synthesize(builder: &CircuitBuilder, vk: &VerificationKey, count: usize) -> Self {
        assert!(count > 0, "batch must contain at least one proof");
        let _ = u64::try_from(count).expect("batch count exceeds u64");
        VerifierCircuit::validate_key(vk);
        let l = vk.k.len() - 1;
        let per_proof = 32usize
            .checked_mul(l)
            .and_then(|n| n.checked_add(280))
            .expect("transcript size overflow");
        let header = 72usize
            .checked_mul(l + 1)
            .and_then(|n| n.checked_add(520))
            .expect("transcript size overflow");
        let bytes = count
            .checked_mul(per_proof)
            .and_then(|n| n.checked_add(header))
            .expect("transcript size overflow");
        count
            .checked_mul(l)
            .and_then(|n| n.checked_mul(4))
            .expect("public size overflow");
        if count == 1 {
            return Self {
                instances: vec![VerifierCircuit::synthesize(builder, vk)],
            };
        }
        let ctx = Context::new(builder);
        let c = &ctx;
        let instances = (0..count)
            .map(|_| VerifierCircuit::allocate(c, l))
            .collect::<Vec<_>>();
        let mut framing = (transcript::DOMAIN.len() as u64).to_le_bytes().to_vec();
        framing.extend(transcript::DOMAIN);
        framing.extend([0u8; 2]);
        let mut words = framing
            .chunks_exact(8)
            .map(|v| builder.add_constant_64(u64::from_le_bytes(v.try_into().unwrap())))
            .collect::<Vec<_>>();
        words.extend(transcript::point_words(
            c,
            &Point::<Fp>::from_native(c, vk.alpha),
        ));
        for point in [vk.beta, vk.gamma, vk.delta] {
            words.extend(transcript::point_words(
                c,
                &Point::<Fp2>::from_native(c, point),
            ));
        }
        for &point in &vk.k {
            words.extend(transcript::point_words(
                c,
                &Point::<Fp>::from_native(c, point),
            ));
        }
        words.push(builder.add_constant_64(count as u64));
        for instance in &instances {
            words.extend(transcript::point_words(c, &instance.a));
            words.extend(transcript::point_words(c, &instance.b));
            words.extend(transcript::point_words(c, &instance.c));
            for scalar in &instance.scalars {
                words.extend(&scalar.limbs);
            }
        }
        assert_eq!(words.len() * 8, bytes);
        let output = transcript::xof(builder, &words, count.checked_mul(2).unwrap());
        let coefficients = output
            .chunks_exact(2)
            .map(|v| transcript::coefficient(builder, v[0], v[1]))
            .collect::<Vec<_>>();
        let fr = PrimeField::new(builder, SCALAR_MODULUS);
        let mut sum = coefficients[0].clone();
        let zero = BigUint {
            limbs: vec![builder.add_constant_64(0); 4],
        };
        let mut public_sums = vec![zero; l];
        for (acc, scalar) in public_sums.iter_mut().zip(&instances[0].scalars) {
            *acc = builder.weighted_mac(&coefficients[0], scalar, acc);
        }
        let mut cs = instances[0].c.mul_coefficient(c, &coefficients[0]);
        let mut weighted_a = vec![instances[0].a.mul_coefficient(c, &coefficients[0])];
        for i in 1..count {
            sum = fr.add(builder, &sum, &coefficients[i]);
            for (acc, scalar) in public_sums.iter_mut().zip(&instances[i].scalars) {
                *acc = builder.weighted_mac(&coefficients[i], scalar, acc);
            }
            cs = cs.add(c, &instances[i].c.mul_coefficient(c, &coefficients[i]));
            weighted_a.push(instances[i].a.mul_coefficient(c, &coefficients[i]));
        }
        let identity = G1Affine::identity();
        let mut l_scalars = Vec::with_capacity(1 + l);
        l_scalars.push(sum.clone());
        l_scalars.extend(public_sums);
        let l_point = Point::fixed_multi_msm(c, &vk.k, &l_scalars);
        let alpha = Point::fixed_msm(c, &sum, identity, vk.alpha);
        let bs = instances
            .iter()
            .map(|instance| Prepared::variable(c, &instance.b))
            .collect::<Vec<_>>();
        let gamma = Prepared::constant(c, -vk.gamma);
        let delta = Prepared::constant(c, -vk.delta);
        let beta = Prepared::constant(c, -vk.beta);
        let mut pairs = weighted_a.iter().zip(&bs).collect::<Vec<_>>();
        pairs.extend([(&l_point, &gamma), (&cs, &delta), (&alpha, &beta)]);
        let miller = miller_loop(c, &pairs);
        final_exponentiation(c, &miller).assert_equal(c, &Fp12::one(c));
        Self { instances }
    }

    /// Populates each private proof independently; all lengths must match the circuit.
    pub fn populate(&self, w: &mut WitnessFiller, proofs: &[Proof], scalars: &[Fr]) {
        assert_eq!(proofs.len(), self.instances.len(), "proof count mismatch");
        let l = self.instances[0].scalars.len();
        assert_eq!(
            scalars.len(),
            self.instances
                .len()
                .checked_mul(l)
                .expect("scalar count overflow"),
            "scalar count mismatch"
        );
        if l == 0 {
            for (instance, proof) in self.instances.iter().zip(proofs) {
                instance.populate(w, proof, &[]);
            }
        } else {
            for ((instance, proof), chunk) in self
                .instances
                .iter()
                .zip(proofs)
                .zip(scalars.chunks_exact(l))
            {
                instance.populate(w, proof, chunk);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::AffineRepr;

    fn key() -> VerificationKey {
        VerificationKey {
            alpha: G1Affine::generator(),
            beta: G2Affine::generator(),
            gamma: G2Affine::generator(),
            delta: G2Affine::generator(),
            k: vec![G1Affine::generator(); 2],
        }
    }

    #[test]
    fn weighted_shape_one_final_exponentiation() {
        for count in [1, 2] {
            crate::pairing::reset_final_exponentiations();
            let builder = CircuitBuilder::default();
            let _ = BatchVerifierCircuit::synthesize(&builder, &key(), count);
            assert_eq!(crate::pairing::final_exponentiations(), 1, "batch {count}");
            assert_eq!(
                crate::pairing::miller_pairs(),
                vec![if count == 1 { 3 } else { count + 3 }]
            );
        }
    }

    #[test]
    fn weighted_identity_intermediates_and_high_coefficient() {
        use crate::trace::{OpKind, WordKind, WordTable};
        use ark_ec::CurveGroup;
        let builder = CircuitBuilder::new();
        let mut vk = key();
        vk.alpha = G1Affine::identity();
        vk.k = vec![G1Affine::identity(); 2];
        let circuit = BatchVerifierCircuit::synthesize(&builder, &vk, 2);
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        let p = Proof {
            a: G1Affine::identity(),
            b: G2Affine::identity(),
            c: G1Affine::identity(),
        };
        circuit.populate(&mut w, &[p.clone(), p], &[Fr::ZERO; 2]);
        trace.populate_wire_witness(&mut w);
        // Inspect actual assertion/range matrices; full fixture proofs cover the whole pairing path.
        let mut checked = 0;
        for op in &trace.ops {
            if let OpKind::Word(
                kind @ (WordKind::AssertEq
                | WordKind::AssertEqCond
                | WordKind::RangeQ
                | WordKind::RangeR),
            ) = op.kind
            {
                let table = WordTable::new(kind);
                let inputs = op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
                assert!(table.table.satisfies(&table.witness(&inputs, &[])));
                checked += 1;
            }
        }
        assert!(checked > 0);
        let builder = CircuitBuilder::new();
        let c = Context::new(&builder);
        let input = BigUint::new_witness(&builder, 2);
        let rho = transcript::coefficient(&builder, input.limbs[0], input.limbs[1]);
        let point = Point::<Fp>::from_native(&c, G1Affine::generator());
        let out = point.mul_coefficient(&c, &rho);
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        input.populate_limbs(&mut w, &[u64::MAX; 2]);
        trace.populate_wire_witness(&mut w);
        let h = Fr::from_bigint(ark_ff::BigInt([0, 0, 1, 0])).unwrap();
        let expected = (G1Affine::generator() * h).into_affine();
        assert_eq!(out.read(&w), (expected.x, expected.y));
    }

    #[test]
    fn weighted_shape_transcript_compressions() {
        let builder = CircuitBuilder::new();
        let _ = BatchVerifierCircuit::synthesize(&builder, &key(), 2);
        let trace = builder.build();
        // Compression has fourteen input u64 words and eight output words.
        let count = trace
            .ops
            .iter()
            .filter(|op| op.inputs.len() == 14 && op.outputs.len() == 8)
            .count();
        assert_eq!(count, 22);
    }
}
