
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::Fr;
use ark_ff::{AdditiveGroup, Field, PrimeField};
use flock_bn254::{
    snarkpack::scalar,
    trace::{BigUint, CircuitBuilder},
};
#[test]
fn full_width_reduction_and_inverse_bind_advice() {
    let b = CircuitBuilder::new();
    let words = BigUint::new_inout(&b, 8);
    let result = scalar::nonzero_from_words(&b, &words.limbs.clone().try_into().unwrap());
    let inverse = scalar::inverse_witness(&b, &result);
    let trace = b.build();
    let mut cases = vec![[0; 8], [u64::MAX; 8]];
    for value in [Fr::ONE, -Fr::ONE] {
        let mut a = [0; 8];
        a[..4].copy_from_slice(&value.into_bigint().0);
        cases.push(a);
    }
    let mut modulus = [0; 8];
    modulus[..4].copy_from_slice(&flock_bn254::SCALAR_MODULUS);
    cases.push(modulus);
    for i in 0..8 {
        let mut a = [0; 8];
        a[i] = 1 << 63;
        cases.push(a);
    }
    for value in cases {
        let mut expected = Fr::from_le_bytes_mod_order(
            &value
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        if expected == Fr::ZERO {
            expected = Fr::ONE;
        }
        let mut w = trace.new_witness_filler();
        words.populate_limbs(&mut w, &value);
        inverse.populate_limbs(&mut w, &expected.inverse().unwrap().into_bigint().0);
        trace.populate_wire_witness(&mut w);
        assert!(trace.satisfies(&w));
        assert_eq!(
            result.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>(),
            expected.into_bigint().0
        );
        w[inverse.limbs[0]] ^= 1;
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
    let b = CircuitBuilder::new();
    let a = BigUint::new_inout(&b, 4);
    let y = scalar::inverse_witness(&b, &a);
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    a.populate_limbs(&mut w, &[0; 4]);
    y.populate_limbs(&mut w, &[1, 0, 0, 0]);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
}
