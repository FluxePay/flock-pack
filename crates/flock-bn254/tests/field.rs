
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_bn254::{BASE_MODULUS, MulCircuit, SCALAR_MODULUS};
use num_bigint::BigUint;

#[test]
fn canonical_multiplication_and_raw_corruption() {
    for modulus in [BASE_MODULUS, SCALAR_MODULUS] {
        let circuit = MulCircuit::new(modulus);
        let p = BigUint::from_bytes_le(
            &modulus
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        for (a, b) in [
            (BigUint::from(0u8), &p - 1u8),
            (&p - 1u8, &p - 1u8),
            (&p - 2u8, BigUint::from(19u8)),
        ] {
            let mut raw = circuit.witness(&a, &b);
            assert!(circuit.satisfies(&raw));
            assert_eq!(circuit.result(&raw), (&a * &b) % &p);
            for i in (1024..circuit.useful_bits()).step_by(997) {
                raw[i] ^= true;
                assert!(!circuit.satisfies(&raw), "unbound intermediate bit {i}");
                raw[i] ^= true;
            }
            for i in (512..1024).step_by(17) {
                raw[i] ^= true;
                assert!(
                    !circuit.satisfies(&raw),
                    "unbound input/result/quotient bit {i}"
                );
                raw[i] ^= true;
            }
        }
        println!(
            "modulus={modulus:x?} useful_bits={} padded_bits={} nonzeros={}",
            circuit.useful_bits(),
            circuit.r1cs().n(),
            circuit.nonzeros()
        );
    }
}

#[test]
fn aliases_fail_relation_even_after_hint_generation() {
    for modulus in [BASE_MODULUS, SCALAR_MODULUS] {
        let circuit = MulCircuit::new(modulus);
        let p = BigUint::from_bytes_le(
            &modulus
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        for bad in [&p + 0u8, &p + 1u8, (BigUint::from(1u8) << 256) - 1u8] {
            let raw = circuit.witness(&bad, &BigUint::from(1u8));
            assert!(!circuit.satisfies(&raw));
        }
    }
}
