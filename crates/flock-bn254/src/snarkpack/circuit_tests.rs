//! Exactness and cost of the logarithmic geometric sum.
use super::geometric_sum;
use crate::{
    SCALAR_MODULUS,
    tables::Kind,
    trace::{BigUint, CircuitBuilder, FieldModulus, OpKind, PrimeField as CircuitField},
};
use ark_bn254::Fr;
use ark_ff::{AdditiveGroup, FftField, Field, PrimeField};

#[test]
fn geometric_sum_matches_horner_at_boundary_and_generic_challenges() {
    let generic = Fr::from_le_bytes_mod_order(blake3::hash(b"generic challenge").as_bytes());
    for k in 1..=16 {
        let b = CircuitBuilder::new();
        let rho = BigUint::new_inout(&b, 4);
        CircuitField::new(&b, SCALAR_MODULUS).assert_canonical(&b, &rho);
        let sum = geometric_sum(&b, &rho, k);
        let trace = b.build();
        let count = |kind| {
            trace
                .ops
                .iter()
                .filter(|op| op.kind == OpKind::Field(FieldModulus::Scalar, kind))
                .count()
        };
        assert_eq!((count(Kind::Mul), count(Kind::Add)), (2 * (k - 1), k));
        // A primitive 2^k-th root of unity makes the last factor and the sum zero.
        let root = Fr::get_root_of_unity(1 << k).unwrap();
        for value in [Fr::ZERO, Fr::ONE, -Fr::ONE, Fr::from(2u64), root, generic] {
            let mut w = trace.new_witness_filler();
            rho.populate_limbs(&mut w, &value.into_bigint().0);
            trace.populate_wire_witness(&mut w);
            let mut power = Fr::ONE;
            let mut expected = Fr::ZERO;
            for _ in 0..1u32 << k {
                expected += power;
                power *= value;
            }
            let limbs = std::array::from_fn(|i| w[sum.limbs[i]]);
            assert_eq!(
                Fr::from_bigint(ark_ff::BigInt(limbs)),
                Some(expected),
                "k={k} rho={value}"
            );
            assert!(trace.satisfies(&w), "k={k} rho={value}");
            // The sum is the last output: forging it leaves no descendant to rehint.
            let mut forged = w.clone();
            sum.populate_limbs(&mut forged, &(expected + Fr::ONE).into_bigint().0);
            assert!(!trace.satisfies(&forged), "forged sum k={k} rho={value}");
        }
    }
}
