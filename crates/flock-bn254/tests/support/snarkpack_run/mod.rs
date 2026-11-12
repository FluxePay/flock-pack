pub mod campaign;
pub mod fixtures;
pub mod resources;

use flock_bn254::{
    backend::{Geometry, ProductionTiming},
    snarkpack::circuit::{Admission, EnforcedAttempt, proof_preflight, read_outer_proof},
};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
};

pub fn small_geometry() -> Geometry {
    Geometry {
        tables: vec![],
        width_sum: 1,
        capacity: 16,
        padded_bits: 1 << 22,
        dense_words: 1 << 15,
        committed_words: 1 << 15,
        copy_cells: 16,
        copy_classes: 1,
        wired_cells: 1,
    }
}

pub fn admit(g: &Geometry, attempt: &EnforcedAttempt) -> Result<Admission, String> {
    proof_preflight(g, attempt)
}

pub fn read_saved(reader: impl std::io::Read, max_bytes: u64) -> Result<Vec<u8>, String> {
    read_outer_proof(reader, max_bytes)
}

pub fn save_new(path: &Path, bytes: &[u8]) {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
}
pub fn save_json(path: &Path, value: &serde_json::Value) {
    save_new(path, &serde_json::to_vec_pretty(value).unwrap());
}
pub fn read_exact(path: &Path, size: usize) -> Vec<u8> {
    use std::io::Read;
    let mut bytes = Vec::new();
    File::open(path)
        .unwrap()
        .take(size as u64 + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert_eq!(
        bytes.len(),
        size,
        "caller-fixed byte count: {}",
        path.display()
    );
    bytes
}

pub fn timing(
    native: u128,
    population: u128,
    backend: &ProductionTiming,
    joint: u128,
) -> Result<serde_json::Value, String> {
    let witness = population
        .checked_add(backend.prepare_ns)
        .and_then(|x| x.checked_add(backend.pack_ns))
        .ok_or("timing overflow")?;
    let accounted = native
        .checked_add(witness)
        .and_then(|x| x.checked_add(backend.prove_ns))
        .ok_or("timing overflow")?;
    let overhead = joint
        .checked_sub(accounted)
        .ok_or("overlapping timing intervals")?;
    Ok(
        serde_json::json!({"native_ns":native,"population_ns":population,"prepare_ns":backend.prepare_ns,
        "pack_ns":backend.pack_ns,"witness_ns":witness,"outer_ns":backend.prove_ns,
        "unattributed_ns":overhead,"joint_ns":joint}),
    )
}

/// Mutations enter the actual outer verifier. Cap is the production root
/// commitment; wiring.gather is the production copy-binding proof.
pub fn hostile(bytes: &[u8], public: &[u64], verify: impl Fn(&[u8], &[u64]) -> bool) -> usize {
    use flock_core::{pcs::Commitment, proof::R1csProofCircuitMerged};
    assert!(verify(bytes, public));
    let mut count = 0;
    for i in (0..4.min(public.len())).chain(public.len().saturating_sub(4)..public.len()) {
        let mut bad = public.to_vec();
        bad[i] ^= 1;
        assert!(!verify(bytes, &bad), "public word {i}");
        count += 1;
    }
    assert!(!verify(bytes, &public[..public.len() - 1]));
    count += 1;
    let mut longer = public.to_vec();
    longer.push(0);
    assert!(!verify(bytes, &longer));
    count += 1;
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert!(!verify(&trailing, public));
    count += 1;
    assert!(!verify(&bytes[..bytes.len() - 1], public));
    count += 1;
    let mut corrupt = bytes.to_vec();
    corrupt[bytes.len() / 2] ^= 1;
    assert!(!verify(&corrupt, public));
    count += 1;
    let (proof, commitment): (R1csProofCircuitMerged, Commitment) =
        bincode::deserialize(bytes).unwrap();
    let mut root = commitment.clone();
    // Replace one authentic cap node with another bit pattern using the
    // existing serde representation, without adding a wire format.
    let mut node = bincode::serialize(&root.cap[0]).unwrap();
    let last = node.len() - 1;
    node[last] ^= 1;
    root.cap[0] = bincode::deserialize(&node).unwrap();
    assert!(!verify(
        &bincode::serialize(&(proof.clone(), root)).unwrap(),
        public
    ));
    count += 1;
    let mut opening = proof.clone();
    opening.pcs_open.q_eval += flock_core::field::F128::ONE;
    assert!(!verify(
        &bincode::serialize(&(opening, commitment.clone())).unwrap(),
        public
    ));
    count += 1;
    let mut copy = proof;
    assert!(!copy.wiring.gather.is_empty());
    copy.wiring.gather[0] += flock_core::field::F128::ONE;
    assert!(!verify(
        &bincode::serialize(&(copy, commitment)).unwrap(),
        public
    ));
    count += 1;
    count
}
