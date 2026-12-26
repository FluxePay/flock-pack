//! Challenger Tier-3 (`L >= 0` PIs) enforced end-to-end `Circuit::emit` -> `compile` -> `prove` -> `verify`
//! probes across `L = 0, 1, 3, 5` (including empty-PI `L = 0`, tampered PI at index `0` and `L - 1`,
//! and mismatched `L` bundle/statement rejection).


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use ark_bn254::{Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{Field, PrimeField};
pub use flock_bn254::{BASE_MODULUS, SCALAR_MODULUS, groth16, snarkpack};
use flock_bn254::{
    groth16::{Proof, VerificationKey},
    snarkpack::{
        circuit::{Circuit, EnforcedAttempt, proof_preflight},
        native,
        trust::{self, TrustedBundle},
    },
};

#[path = "support/snarkpack_oracle.rs"]
mod oracle;

fn synthetic_case(
    l: usize,
    n: usize,
) -> (
    TrustedBundle,
    Vec<Proof>,
    Vec<u64>,
) {
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let alpha_s = Fr::from(7u64);
    let beta_s = Fr::from(11u64);
    let gamma_s = Fr::from(13u64);
    let delta_s = Fr::from(17u64);
    let delta_inv = delta_s.inverse().unwrap();
    let ic_s: Vec<Fr> = (0..=l).map(|j| Fr::from((19 + 5 * j) as u64)).collect();
    let vk = VerificationKey {
        alpha: (g1 * alpha_s).into_affine(),
        beta: (g2 * beta_s).into_affine(),
        gamma: (g2 * gamma_s).into_affine(),
        delta: (g2 * delta_s).into_affine(),
        k: ic_s.iter().map(|&s| (g1 * s).into_affine()).collect(),
    };
    let mut proofs = Vec::with_capacity(n);
    let mut publics = Vec::with_capacity(4 * n * l);
    for i in 0..n {
        let a_s = Fr::from((23 + 7 * i) as u64);
        let b_s = Fr::from((29 + 11 * i) as u64);
        let mut l_s = ic_s[0];
        for j in 0..l {
            let u = Fr::from(((i + 1) * (j + 3) + 100) as u64);
            publics.extend(u.into_bigint().0);
            l_s += ic_s[j + 1] * u;
        }
        let c_s = (a_s * b_s - alpha_s * beta_s - l_s * gamma_s) * delta_inv;
        proofs.push(Proof {
            a: (g1 * a_s).into_affine(),
            b: (g2 * b_s).into_affine(),
            c: (g1 * c_s).into_affine(),
        });
    }
    let r16 = include_bytes!("../testdata/snarkpack/aggregate-srs-r16.bin");
    let pin: [u8; 32] = oracle::hash(b"srs", &[r16.to_vec()], 32)
        .try_into()
        .unwrap();
    let srs = trust::decode_srs(r16, 16, pin).unwrap();
    let trust = TrustedBundle::new(&vk, &srs, 16, n, pin).unwrap();
    (trust, proofs, publics)
}

#[test]
#[ignore = "enforced resource controls required; run via rt.py enforced challenger_enforced_probes --ignored"]
fn multi_pi_end_to_end_prove_verify_l0_l1_l3_l5() {
    let attempt = EnforcedAttempt::current().expect("must run under EnforcedAttempt");
    let n = 2usize;

    let mut bundles_and_proofs = Vec::new();
    for l in [0usize, 1, 3, 5] {
        let (trust, proofs, publics) = synthetic_case(l, n);
        let agg = native::aggregate(&trust, &publics, &proofs).unwrap();
        native::verify(&trust, &publics, &agg).unwrap();

        let circuit = Circuit::emit(&trust).unwrap();
        assert_eq!(circuit.trace.public.len(), 4 * n * l);
        let geometry = flock_bn254::backend::Geometry::for_trace(&circuit.trace);
        let admission = proof_preflight(&geometry, &attempt).unwrap();
        let compiled = circuit.compile(admission).unwrap();
        let out = compiled.prove(&trust, &publics, &agg).unwrap();
        let max_bytes = out.bytes.len() as u64;

        // Honest proof verifies.
        assert!(
            compiled
                .verify(&trust, &publics, &out.bytes, max_bytes)
                .unwrap(),
            "honest L={l} proof failed verify"
        );

        if l == 0 {
            // Non-empty publics rejected on L = 0.
            assert!(compiled.verify(&trust, &[0u64; 4], &out.bytes, max_bytes).is_err());
        } else {
            // Tampered PI at index 0 (first PI of proof 0) rejected.
            let mut bad_first = publics.clone();
            bad_first[0] ^= 1;
            assert!(
                !compiled
                    .verify(&trust, &bad_first, &out.bytes, max_bytes)
                    .unwrap(),
                "tampered PI at index 0 accepted for L={l}"
            );

            // Tampered PI at index L - 1 (last PI of proof 0, and of proof N - 1) rejected.
            let mut bad_last_p0 = publics.clone();
            bad_last_p0[4 * (l - 1)] ^= 1;
            assert!(
                !compiled
                    .verify(&trust, &bad_last_p0, &out.bytes, max_bytes)
                    .unwrap(),
                "tampered PI at index L-1 of proof 0 accepted for L={l}"
            );
            let mut bad_last_pn = publics.clone();
            bad_last_pn[4 * (n * l - 1)] ^= 1;
            assert!(
                !compiled
                    .verify(&trust, &bad_last_pn, &out.bytes, max_bytes)
                    .unwrap(),
                "tampered PI at index L-1 of last proof accepted for L={l}"
            );
        }

        // Tampered proof bytes rejected.
        let mut tampered_bytes = out.bytes.clone();
        let mid = tampered_bytes.len() / 2;
        tampered_bytes[mid] ^= 1;
        assert!(
            !compiled
                .verify(&trust, &publics, &tampered_bytes, max_bytes)
                .unwrap_or(false),
            "tampered outer proof bytes accepted for L={l}"
        );

        bundles_and_proofs.push((l, trust, publics, compiled, out.bytes, max_bytes));
    }

    // Mismatched L bundle / statement rejection across compiled contexts.
    for i in 0..bundles_and_proofs.len() {
        for j in 0..bundles_and_proofs.len() {
            if i == j {
                continue;
            }
            let (_, ref trust_i, ref pub_i, _, _, _) = bundles_and_proofs[i];
            let (_, _, _, ref compiled_j, ref bytes_j, max_j) = bundles_and_proofs[j];
            assert!(
                compiled_j.verify(trust_i, pub_i, bytes_j, max_j).is_err(),
                "mismatched L trust accepted"
            );
        }
    }
}
