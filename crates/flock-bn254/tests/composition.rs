use flock_bn254::{
    BASE_MODULUS,
    backend::CompiledTrace,
    trace::{BigUint, CircuitBuilder, PrimeField},
};
#[test]
fn arithmetic_trace_wiring_binds_constants_and_public() {
    let b = CircuitBuilder::new();
    let f = PrimeField::new(&b, BASE_MODULUS);
    let a = BigUint::new_inout(&b, 4);
    let d = BigUint::new_witness(&b, 4);
    let p = f.mul(&b, &a, &d);
    let nine = b.add_constant_64(9);
    b.assert_eq("product", p.limbs[0], nine);
    for &i in &p.limbs[1..] {
        b.assert_eq("product high", i, b.add_constant_64(0));
    }
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    a.populate_limbs(&mut w, &[3, 0, 0, 0]);
    d.populate_limbs(&mut w, &[3, 0, 0, 0]);
    trace.populate_wire_witness(&mut w);
    let compiled = CompiledTrace::new(trace);
    assert!(compiled.check(&w));
    let saved = w[d.limbs[0]];
    w[d.limbs[0]] = 4;
    assert!(!compiled.check(&w));
    w[d.limbs[0]] = saved;
    let artifact = compiled.prove(&w);
    assert!(compiled.verify(&artifact, &[3, 0, 0, 0]));
    assert!(!compiled.verify(&artifact, &[4, 0, 0, 0]));
    let mut corrupt = artifact.clone();
    let i = corrupt.len() / 2;
    corrupt[i] ^= 1;
    assert!(!compiled.verify(&corrupt, &[3, 0, 0, 0]));
}

#[test]
fn sharing_registered_consumers_reject_disconnected_outputs() {
    let b = CircuitBuilder::new();
    let f = PrimeField::new(&b, BASE_MODULUS);
    let a = BigUint::new_inout(&b, 4);
    let c = BigUint::new_witness(&b, 4);
    let expected = BigUint::new_inout(&b, 4);
    let first = f.mul(&b, &a, &c);
    let reused = f.mul(&b, &a, &c);
    let private = f.add(&b, &reused, &c);
    for i in 0..4 {
        b.assert_eq("public product", reused.limbs[i], expected.limbs[i]);
    }
    let trace = b.build();
    assert_eq!(
        trace.public,
        [a.limbs.clone(), expected.limbs.clone()].concat()
    );
    let mut w = trace.new_witness_filler();
    a.populate_limbs(&mut w, &[3, 0, 0, 0]);
    c.populate_limbs(&mut w, &[5, 0, 0, 0]);
    expected.populate_limbs(&mut w, &[15, 0, 0, 0]);
    trace.populate_wire_witness(&mut w);
    // Explicitly supply the claimed result even if a mutant made it a fresh input.
    reused.populate_limbs(&mut w, &[15, 0, 0, 0]);
    private.populate_limbs(&mut w, &[20, 0, 0, 0]);
    let compiled = CompiledTrace::new(trace);
    assert!(compiled.check(&w));
    let honest = w.clone();
    reused.populate_limbs(&mut w, &[16, 0, 0, 0]);
    expected.populate_limbs(&mut w, &[16, 0, 0, 0]);
    private.populate_limbs(&mut w, &[21, 0, 0, 0]);
    assert!(
        !compiled.check(&w),
        "disconnected shared output accepted with fresh local hints"
    );
    assert_eq!(first.limbs, reused.limbs);
    let public = [3, 0, 0, 0, 15, 0, 0, 0];
    let proof = compiled.prove(&honest);
    assert!(compiled.verify(&proof, &public));
    for i in 0..public.len() {
        let mut bad = public;
        bad[i] ^= 1;
        assert!(!compiled.verify(&proof, &bad));
    }
    assert!(!compiled.verify(&proof, &public[..7]));
    assert!(!compiled.verify(&proof, &[public.as_slice(), &[0]].concat()));
    let mut corrupt = proof.clone();
    let middle = corrupt.len() / 2;
    corrupt[middle] ^= 1;
    assert!(!compiled.verify(&corrupt, &public));
    if let Some(dir) = std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::write(dir.join("shared-output-proof.bin"), &proof).unwrap();
        std::fs::write(
            dir.join("shared-output-public.json"),
            serde_json::to_vec(&public).unwrap(),
        )
        .unwrap();
    }
    println!(
        "SHARED_OUTPUT_PROOF bytes={} public_mutations=8",
        proof.len()
    );
}

#[test]
fn sharing_registered_explicit_range_is_retained() {
    let b = CircuitBuilder::new();
    let f = PrimeField::new(&b, BASE_MODULUS);
    let x = BigUint::new_inout(&b, 4);
    f.assert_canonical(&b, &x);
    f.assert_canonical(&b, &x);
    for &wire in &x.limbs {
        b.bnot(wire);
    }
    let trace = b.build();
    let mut w = trace.new_witness_filler();
    x.populate_limbs(&mut w, &BASE_MODULUS);
    trace.populate_wire_witness(&mut w);
    let compiled = CompiledTrace::new(trace);
    assert!(!compiled.check(&w), "noncanonical public input accepted");
}
