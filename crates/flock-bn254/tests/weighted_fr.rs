
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_bn254::{
    BASE_MODULUS, SCALAR_MODULUS,
    tables::{ArithmeticTable, Kind},
    trace::{BigUint, CircuitBuilder, PrimeField},
};
use num_bigint::BigUint as Integer;

fn integer(words: &[u64]) -> Integer {
    Integer::from_bytes_le(
        &words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}
fn limbs(x: &Integer) -> Vec<u64> {
    let mut out = x.to_u64_digits();
    out.resize(4, 0);
    out
}

#[test]
fn weighted_fr_native_fold_and_local_matrices() {
    let r = integer(&SCALAR_MODULUS);
    for kind in [Kind::Add, Kind::Sub, Kind::Mul] {
        for (a, d) in [
            (Integer::ZERO, Integer::ZERO),
            (1u32.into(), &r - 1u32),
            (&r - 1u32, &r - 1u32),
            ((Integer::from(1u32) << 128) - 1u32, 1u32.into()),
        ] {
            for constant in [false, true] {
                let b = CircuitBuilder::new();
                let f = PrimeField::new(&b, SCALAR_MODULUS);
                let make = |v: &Integer| {
                    if constant {
                        BigUint {
                            limbs: limbs(v).iter().map(|&w| b.add_constant_64(w)).collect(),
                        }
                    } else {
                        BigUint::new_witness(&b, 4)
                    }
                };
                let x = make(&a);
                let y = make(&d);
                let out = match kind {
                    Kind::Add => f.add(&b, &x, &y),
                    Kind::Sub => f.sub(&b, &x, &y),
                    Kind::Mul => f.mul(&b, &x, &y),
                };
                let trace = b.build();
                let mut w = trace.new_witness_filler();
                x.populate_limbs(&mut w, &limbs(&a));
                y.populate_limbs(&mut w, &limbs(&d));
                trace.populate_wire_witness(&mut w);
                let expected = match kind {
                    Kind::Add => (&a + &d) % &r,
                    Kind::Sub => (&a + &r - &d) % &r,
                    Kind::Mul => &a * &d % &r,
                };
                assert_eq!(
                    integer(&out.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>()),
                    expected
                );
                assert!(trace.satisfies(&w));
                w[out.limbs[0]] ^= 1;
                assert!(!trace.satisfies(&w));
            }
        }
    }
}

#[test]
fn weighted_fr_wrong_modulus_alias_quotient_carry() {
    let r = integer(&SCALAR_MODULUS);
    for kind in [Kind::Add, Kind::Sub, Kind::Mul] {
        let fr = ArithmeticTable::new(kind, SCALAR_MODULUS);
        let fq = ArithmeticTable::new(kind, BASE_MODULUS);
        let a = &r - 1u32;
        let b = if kind == Kind::Sub {
            &r - 2u32
        } else {
            a.clone()
        };
        let mut z = fr.witness(&a, &b);
        assert!(fr.satisfies(&z));
        // Subtraction needs underflow to distinguish the two moduli.
        let (a, b) = if kind == Kind::Sub {
            (Integer::ZERO, b)
        } else {
            (a, b)
        };
        let expected = fr.result(&fr.witness(&a, &b));
        let mut swapped = fq.witness(&a, &b);
        for bit in 0..256 {
            swapped[768 + bit] = expected.bit(bit as u64);
        }
        assert!(!fq.satisfies(&swapped));
        for bit in (512..fr.useful_bits()).step_by(997) {
            z[bit] ^= true;
            assert!(!fr.satisfies(&z), "unbound quotient/carry bit {bit}");
            z[bit] ^= true;
        }
        for alias in [&r + 0u32, &r + 1u32] {
            assert!(!fr.satisfies(&fr.witness(&alias, &1u32.into())));
        }
        let result_alias = fr.result(&z) + &r;
        for bit in 0..256 {
            z[768 + bit] = result_alias.bit(bit as u64);
        }
        assert!(!fr.satisfies(&z));
    }
}

#[test]
fn weighted_fr_canonical_cache_separates_moduli() {
    let b = CircuitBuilder::new();
    let x = BigUint::new_witness(&b, 4);
    PrimeField::new(&b, BASE_MODULUS).assert_canonical(&b, &x);
    PrimeField::new(&b, SCALAR_MODULUS).assert_canonical(&b, &x);
    let trace = b.build();
    assert_eq!(trace.ops.len(), 2);
    let mut w = trace.new_witness_filler();
    x.populate_limbs(&mut w, &SCALAR_MODULUS);
    trace.populate_wire_witness(&mut w);
    assert!(!trace.satisfies(&w));
}
