use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{CurveGroup, pairing::Pairing};
use ark_ff::{Field, PrimeField};
use flock_bn254::{
    groth16,
    snarkpack::{self, trust::TrustedBundle},
};

// Same coordinate conversion and distinct valid rescaling as snarkpack_circuit.
// Inputs are compiled source fixtures, never an artifact's claimed context.
pub fn fixture(text: &str) -> (groth16::VerificationKey, groth16::Proof, Fr) {
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    let f = |s: &serde_json::Value| s.as_str().unwrap().parse::<Fq>().unwrap();
    let g1 = |p: &serde_json::Value| G1Affine::new_unchecked(f(&p[0]), f(&p[1]));
    let g2 = |p: &serde_json::Value| {
        G2Affine::new_unchecked(Fq2::new(f(&p[0]), f(&p[1])), Fq2::new(f(&p[2]), f(&p[3])))
    };
    (
        groth16::VerificationKey {
            alpha: g1(&v["alpha"]),
            beta: g2(&v["beta"]),
            gamma: g2(&v["gamma"]),
            delta: g2(&v["delta"]),
            k: [g1(&v["K"][0]), g1(&v["K"][1])],
        },
        groth16::Proof {
            a: g1(&v["A"]),
            b: g2(&v["B"]),
            c: g1(&v["C"]),
        },
        v["public"][0].as_str().unwrap().parse().unwrap(),
    )
}
pub fn original(mixed: bool) -> (groth16::VerificationKey, groth16::Proof, Fr) {
    fixture(if mixed {
        include_str!("../../../testdata/shared-9.json")
    } else {
        include_str!("../../../testdata/ordinary-1.json")
    })
}
pub fn publics(n: usize, mixed: bool) -> Vec<u64> {
    let (_, _, nine) = original(mixed);
    let (_, _, sixteen) = fixture(include_str!("../../../testdata/shared-16.json"));
    assert_eq!(nine, Fr::from(9u64));
    assert_eq!(sixteen, Fr::from(16u64));
    (0..n)
        .flat_map(|i| {
            if mixed && (i == 1 || i == 2) {
                sixteen
            } else {
                nine
            }
            .into_bigint()
            .0
        })
        .collect()
}
pub fn originals(n: usize, mixed: bool) -> Vec<groth16::Proof> {
    let (vk, p, _) = original(mixed);
    let (_, p16, _) = fixture(include_str!("../../../testdata/shared-16.json"));
    let words = publics(n, mixed);
    (0..n)
        .map(|i| {
            let base = if mixed && (i == 1 || i == 2) {
                &p16
            } else {
                &p
            };
            let scale = Fr::from(i as u64 + 1);
            let p = groth16::Proof {
                a: (base.a * scale).into_affine(),
                b: (base.b * scale.inverse().unwrap()).into_affine(),
                c: base.c,
            };
            let u = Fr::from_bigint(ark_ff::BigInt(words[4 * i..4 * i + 4].try_into().unwrap()))
                .unwrap();
            assert_eq!(
                Bn254::pairing(p.a, p.b).0,
                Bn254::pairing(vk.alpha, vk.beta).0
                    * Bn254::pairing((vk.k[0] + vk.k[1] * u).into_affine(), vk.gamma).0
                    * Bn254::pairing(p.c, vk.delta).0
            );
            p
        })
        .collect()
}

// Test-only immutable input file: LE u64 count, source VK (78 wire words),
// source publics (4*N words), then A/B/C (9/17/9 wire words) for each proof.
// No artifact-provided context or digest is trusted. The 32-byte BLAKE3 pin
// lives in a separate caller-owned file; controller seals both after review.
// These are existing wire coordinates, with no protocol tags/versions added.
use flock_bn254::snarkpack::wire;
use std::{fs::{File, OpenOptions}, io::{Read, Write}, path::Path};

fn input_size(n: usize) -> wire::Result<usize> {
    if !matches!(n, 2 | 4 | 4096 | 65536) {
        return Err("input cache supports unit N2/N4 or campaign N4096/N65536");
    }
    Ok(8 * (79 + 39 * n))
}
fn input_vk_words(vk: &groth16::VerificationKey) -> wire::Result<Vec<u64>> {
    let mut words = wire::G1::from_value(vk.alpha)?.words().to_vec();
    for p in [vk.beta, vk.gamma, vk.delta] {
        if p.infinity { return Err("infinite input VK"); }
        words.extend(wire::G2::from_value(p)?.words());
    }
    for p in vk.k {
        if p.infinity { return Err("infinite input VK"); }
        words.extend(wire::G1::from_value(p)?.words());
    }
    if vk.alpha.infinity { return Err("infinite input VK"); }
    Ok(words)
}
pub fn input_proof_words(p: &groth16::Proof) -> wire::Result<Vec<u64>> {
    if p.a.infinity || p.b.infinity || p.c.infinity {
        return Err("infinite input proof");
    }
    let mut words = wire::G1::from_value(p.a)?.words().to_vec();
    words.extend(wire::G2::from_value(p.b)?.words());
    words.extend(wire::G1::from_value(p.c)?.words());
    Ok(words)
}
fn input_read(path: &Path, size: usize) -> wire::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path).map_err(|_| "input cache open")?
        .take(size as u64 + 1).read_to_end(&mut bytes)
        .map_err(|_| "input cache read")?;
    if bytes.len() != size { return Err("input cache exact length"); }
    Ok(bytes)
}

/// Caller supplies context and external pin. Never verifies ordinary pairings
/// per load: creation already did that once, and the caller pins those bytes.
pub fn decode_input_cache(
    bytes: &[u8], pin: [u8; 32], n: usize,
    vk: &groth16::VerificationKey, public: &[u64],
) -> wire::Result<Vec<groth16::Proof>> {
    if bytes.len() != input_size(n)? { return Err("input cache exact length"); }
    let expected_vk = input_vk_words(&original(false).0)?;
    if input_vk_words(vk)? != expected_vk || public != publics(n, false) {
        return Err("input cache caller source context");
    }
    if blake3::hash(bytes).as_bytes() != &pin { return Err("input cache caller pin"); }
    let words: Vec<u64> = bytes.chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
    if words[0] != n as u64 { return Err("input cache count"); }
    if words[1..79] != expected_vk { return Err("input cache VK"); }
    let end_public = 79 + 4 * n;
    for scalar in words[79..end_public].chunks_exact(4) {
        wire::Scalar::new(scalar.try_into().unwrap())?;
    }
    if &words[79..end_public] != public { return Err("input cache publics"); }
    words[end_public..].chunks_exact(35).map(|p| {
        let a = wire::G1::new(p[..9].try_into().unwrap())?.value();
        let b = wire::G2::new(p[9..26].try_into().unwrap())?.value();
        let c = wire::G1::new(p[26..].try_into().unwrap())?.value();
        if a.infinity || b.infinity || c.infinity { return Err("infinite input proof"); }
        Ok(groth16::Proof { a, b, c })
    }).collect()
}

pub fn load_input_cache(
    path: &Path, pin_path: &Path, n: usize,
    vk: &groth16::VerificationKey, public: &[u64],
) -> wire::Result<Vec<groth16::Proof>> {
    let size = input_size(n)?;
    if path.canonicalize().map_err(|_| "input cache path")?
        == pin_path.canonicalize().map_err(|_| "input caller pin path")? {
        return Err("input caller pin must be separate");
    }
    let pin = input_read(pin_path, 32)?.try_into().unwrap();
    decode_input_cache(&input_read(path, size)?, pin, n, vk, public)
}

/// Rescale the existing ordinary Groth16 proof, not a fresh prover execution.
/// Reserve both new destinations before generating; never overwrite/reuse.
pub fn create_input_cache(path: &Path, pin_path: &Path, n: usize) -> wire::Result<[u8; 32]> {
    input_size(n)?;
    if path == pin_path || path.symlink_metadata().is_ok() || pin_path.symlink_metadata().is_ok() {
        return Err("input cache destinations must be new and separate");
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)
        .map_err(|_| "input cache create new")?;
    let mut pin_file = OpenOptions::new().write(true).create_new(true).open(pin_path)
        .map_err(|_| "input caller pin create new")?;
    let (vk, _, _) = original(false);
    let public = publics(n, false);
    let mut words = vec![n as u64];
    words.extend(input_vk_words(&vk)?);
    for scalar in public.chunks_exact(4) {
        wire::Scalar::new(scalar.try_into().unwrap())?;
    }
    words.extend(&public);
    // originals performs the full ordinary Groth16 equation once per proof.
    for proof in originals(n, false) { words.extend(input_proof_words(&proof)?); }
    let bytes = wire::bytes(&words);
    let pin = *blake3::hash(&bytes).as_bytes();
    decode_input_cache(&bytes, pin, n, &vk, &public)?;
    file.write_all(&bytes).and_then(|_| file.sync_all()).map_err(|_| "input cache write")?;
    pin_file.write_all(&pin).and_then(|_| pin_file.sync_all()).map_err(|_| "input caller pin write")?;
    Ok(pin)
}

/// Small registered backend fixture: proves real constrained hash/copy/PCS.
/// Only local driver checking; never reported as a full aggregate proof.
pub fn small_backend() -> (
    flock_bn254::backend::CompiledTrace,
    Vec<u64>,
    flock_bn254::trace::WitnessFiller,
    flock_bn254::snarkpack::circuit::Admission,
    flock_bn254::backend::Geometry,
) {
    let attempt = snarkpack::circuit::EnforcedAttempt::current().unwrap();
    use ark04_ff::PrimeField as _;
    use flock_bn254::{
        backend::{CompiledTrace, Geometry},
        snarkpack::transcript::{ConstrainedTranscript, NativeTranscript},
        trace::{BigUint, CircuitBuilder},
    };
    use snarkpack_native::Transcript;
    let (vk, _, _) = original(false);
    let pin = serde_json::from_str(include_str!(
        "../../../testdata/snarkpack/registered-hash-caller-pin.json"
    ))
    .unwrap();
    let srs = snarkpack::trust::decode_srs(
        include_bytes!("../../../testdata/snarkpack/registered-hash-srs.r16"),
        16,
        pin,
    )
    .unwrap();
    let trust = TrustedBundle::new(&vk, &srs, 16, 2, pin).unwrap();
    let mut public = vec![9, 0, 0, 0, 16, 0, 0, 0];
    let mut native = NativeTranscript::new(&trust, &public).unwrap();
    native.append_scalar(b"c_inv", &ark04_bn254::Fr::from(19u64));
    let expected_words = native.challenge_scalar(b"challenge_i").into_bigint().0;
    public.extend([19, 0, 0, 0]);
    public.extend(expected_words);
    let b = CircuitBuilder::new();
    let mut t = ConstrainedTranscript::new(&b, &trust);
    let input = t.publics.clone();
    let scalar = BigUint::new_inout(&b, 4);
    t.append_scalar(b"c_inv", &scalar);
    let value = t.challenge_scalar(b"challenge_i");
    let inverse = snarkpack::scalar::inverse_witness(&b, &value);
    let expected = BigUint::new_inout(&b, 4);
    for (&a, &v) in value.limbs.iter().zip(&expected.limbs) {
        b.assert_eq("expected challenge", a, v);
    }
    drop(t);
    let trace = b.build();
    let g = Geometry::for_trace(&trace);
    assert_eq!(
        (
            g.dense_words,
            g.committed_words,
            g.padded_bits,
            g.copy_cells
        ),
        (11371, 32768, 16777216, 8192)
    );
    let admission = super::admit(&g, &attempt).unwrap();
    admission.recheck(&g).unwrap();
    let c = CompiledTrace::new(trace);
    let inv = Fr::from_bigint(ark_ff::BigInt(expected_words))
        .unwrap()
        .inverse()
        .unwrap()
        .into_bigint()
        .0;
    let w = c.populate_witness(|w| {
        input.populate_limbs(w, &public[..8]);
        scalar.populate_limbs(w, &[19, 0, 0, 0]);
        inverse.populate_limbs(w, &inv);
        expected.populate_limbs(w, &expected_words);
    });
    admission.recheck(&g).unwrap();
    (c, public, w, admission, g)
}
