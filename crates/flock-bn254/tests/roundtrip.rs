
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use flock_bn254::{BASE_MODULUS, MulCircuit, SCALAR_MODULUS};
use flock_core::{
    pcs::{PcsParams, ligerito::LigeritoProfile},
    schedule::{Registry, TableType},
    union::UnionInstance,
};
use num_bigint::BigUint;

#[test]
fn naive_verifier_import_geometry_selects_registered_fast_profile_only() {
    // Capacity for one canonical scalar multiplication per source R1CS row.
    // Linear combinations and commitment verification require additional constraints.
    // A registered profile is not evidence that this import fits in memory.
    let source_rows = 926_115usize;
    let arithmetic = MulCircuit::new(SCALAR_MODULUS);
    let nu = source_rows.next_power_of_two().ilog2() as usize;
    let registry = Registry::new(vec![TableType::from_block_r1cs(arithmetic.r1cs())], nu);
    let union = UnionInstance::new(&registry, vec![source_rows]);
    let mut params = PcsParams {
        m: union.dense_m(),
        log_inv_rate: 1,
        log_batch_size: 6,
        profile: LigeritoProfile::Fast,
        num_lanes: union.commit_lanes(6),
        merkle_hash: Default::default(),
    };
    assert_eq!(params.m, 39);
    params
        .ligerito_prover_config()
        .expect("registered strict m39 Fast prover profile");
    params
        .ligerito_verifier_config()
        .expect("registered strict m39 Fast verifier profile");
    for profile in [
        LigeritoProfile::Fast100,
        LigeritoProfile::Slim,
        LigeritoProfile::Slim100,
        LigeritoProfile::Secure,
    ] {
        params.profile = profile;
        let err = params
            .ligerito_prover_config()
            .err()
            .expect("unregistered strict profile must not silently select weaker parameters");
        assert!(err.contains("no security config registered"), "{err}");
        assert!(params.ligerito_verifier_config().is_err());
    }
    println!(
        "NAIVE IMPORT CAPACITY ONLY source_rows={source_rows} nu={nu} k_log={} m={} dense_words={} useful_bits_per_mul={}",
        arithmetic.r1cs().k_log,
        params.m,
        union.dense_words(),
        arithmetic.useful_bits()
    );
}

#[test]
fn arithmetic_table_witness_rejects_operands_wider_than_256_bits() {
    use flock_bn254::tables::{ArithmeticTable, Kind};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let one = BigUint::from(1u32);
    let wide = &one << 256usize;
    let full = &wide - 1u32;
    let wider = &wide + 1u32;
    for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
        let table = ArithmeticTable::new(kind, BASE_MODULUS);
        let z = table.witness(&BigUint::from(3u32), &BigUint::from(5u32));
        assert!(table.satisfies(&z), "{kind:?}");
        // Full-width 256-bit raw operands are admitted and encoded exactly.
        let z = table.witness(&full, &one);
        assert!((0..256).all(|i| z[i]) && z[256] && (257..512).all(|i| !z[i]), "{kind:?}");
        // A 257th bit would otherwise be dropped, e.g. 2^256 * 0 encoded as a valid 0 * 0 row.
        for (a, b) in [(&wide, &BigUint::ZERO), (&BigUint::ZERO, &wide), (&full, &wider)] {
            let result = catch_unwind(AssertUnwindSafe(|| table.witness(a, b)));
            assert!(result.is_err(), "{kind:?} accepted a={a} b={b}");
        }
    }
}

/// Public x shifted left by 63 equals a public expected word.
fn shifted_by_63(x: u64) -> (flock_bn254::backend::CompiledTrace, Vec<u64>) {
    use flock_bn254::{
        backend::CompiledTrace,
        trace::{BigUint as Words, CircuitBuilder},
    };
    let b = CircuitBuilder::new();
    let input = Words::new_inout(&b, 1);
    let expected = Words::new_inout(&b, 1);
    let shifted = b.shl(input.limbs[0], 63);
    b.assert_eq("shifted", shifted, expected.limbs[0]);
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    input.populate_limbs(&mut w, &[x]);
    expected.populate_limbs(&mut w, &[x << 63]);
    trace.populate_wire_witness(&mut w);
    (CompiledTrace::new(trace), w)
}

#[test]
fn shl_rejects_amounts_above_63_for_constant_and_variable_operands() {
    use flock_bn254::trace::{BigUint as Words, CircuitBuilder};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    for n in [64, 65, 127, u32::MAX] {
        let b = CircuitBuilder::new();
        let constant = b.add_constant_64(1);
        let variable = Words::new_inout(&b, 1).limbs[0];
        assert!(catch_unwind(AssertUnwindSafe(|| b.shl(constant, n))).is_err(), "constant << {n}");
        assert!(catch_unwind(AssertUnwindSafe(|| b.shl(variable, n))).is_err(), "variable << {n}");
    }
    let b = CircuitBuilder::new();
    let constant = b.add_constant_64(1);
    assert_eq!(b.shl(constant, 63), b.add_constant_64(1 << 63));
    let (compiled, w) = shifted_by_63(3);
    assert!(compiled.check(&w));
}

#[test]
fn compiled_check_rejects_witness_of_wrong_length() {
    let (compiled, w) = shifted_by_63(3);
    assert!(compiled.check(&w));
    // Trailing words equal to the appended fixed one/zero must not be ignored.
    let mut longer = w.clone();
    longer.extend([1, 0]);
    assert!(!compiled.check(&longer));
    let mut extra = w.clone();
    extra.push(0);
    assert!(!compiled.check(&extra));
    // A short witness is rejected instead of indexed out of bounds.
    assert!(!compiled.check(&w[..w.len() - 1].to_vec()));
    assert!(!compiled.check(&Vec::new()));
}
