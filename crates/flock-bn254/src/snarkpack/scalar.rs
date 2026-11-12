//! Canonical full-field transcript scalars and constrained inverse advice.
use crate::{
    SCALAR_MODULUS,
    trace::{BigUint, CircuitBuilder, PrimeField, Wire, select},
};

/// Reduce all 512 input bits in Fr, then map zero to one.
pub fn nonzero_from_words(b: &CircuitBuilder, words: &[Wire; 8]) -> BigUint {
    let f = PrimeField::new(b, SCALAR_MODULUS);
    let zero = b.add_constant(0);
    let lift = |word| BigUint {
        limbs: vec![word, zero, zero, zero],
    };
    let radix = BigUint {
        limbs: vec![zero, b.add_constant(1), zero, zero],
    };
    let mut a = lift(words[7]);
    for &word in words[..7].iter().rev() {
        a = f.add(b, &f.mul(b, &a, &radix), &lift(word));
    }
    let any = a.limbs.iter().copied().reduce(|a, c| b.bor(a, c)).unwrap();
    select(b, b.icmp_eq(any, zero), &lift(b.add_constant(1)), &a)
}

/// Allocate canonical inverse advice and constrain a*y=1. Zero a is unsatisfiable.
/// Caller fills the returned limbs; no native acceptance flag enters the relation.
pub fn inverse_witness(b: &CircuitBuilder, a: &BigUint) -> BigUint {
    assert_eq!(a.limbs.len(), 4);
    let f = PrimeField::new(b, SCALAR_MODULUS);
    f.assert_canonical(b, a);
    let y = BigUint::new_witness(b, 4);
    f.assert_canonical(b, &y);
    let product = f.mul(b, a, &y);
    for (i, &word) in product.limbs.iter().enumerate() {
        b.assert_eq("Fr inverse", word, b.add_constant(u64::from(i == 0)));
    }
    y
}
