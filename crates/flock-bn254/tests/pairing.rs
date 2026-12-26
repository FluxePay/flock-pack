
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Bn254, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use flock_bn254::{
    extension::{Context, Element, Fp, Fp2},
    group::Point,
    pairing::{Prepared, final_exponentiation, miller_loop},
    trace::CircuitBuilder,
};
#[test]
fn variable_pairing_infinity_and_raw_output_attack() {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let a = Point::<Fp>::input(&c);
    let d = Point::<Fp2>::input(&c);
    let prepared = Prepared::variable(&c, &d);
    let miller = miller_loop(&c, &[(&a, &prepared)]);
    let out = final_exponentiation(&c, &miller);
    let circuit = b.build();
    for (p, q) in [
        (
            (G1Affine::generator() * Fr::from(13u32)).into_affine(),
            (G2Affine::generator() * Fr::from(17u32)).into_affine(),
        ),
        (G1Affine::identity(), G2Affine::generator()),
        (G1Affine::generator(), G2Affine::identity()),
        (G1Affine::identity(), G2Affine::identity()),
    ] {
        let mut w = circuit.new_witness_filler();
        a.populate(&mut w, p.x, p.y);
        d.populate(&mut w, q.x, q.y);
        circuit.populate_wire_witness(&mut w);
        assert_eq!(miller.read(&w), Bn254::multi_miller_loop([p], [q]).0);
        assert_eq!(out.read(&w), Bn254::pairing(p, q).0);
        println!("PAIRING ops={} checking", circuit.ops.len());
        assert!(circuit.satisfies(&w));
        println!("PAIRING accepted");
        let wire = out.wires()[0];
        w[wire] ^= 1;
        assert!(!circuit.satisfies(&w));
    }
}
