use flock_bn254::{BASE_MODULUS, MulCircuit, SCALAR_MODULUS};
use flock_core::{
    circuit::builder::{CircuitBuilder, GateType, SlotWitness},
    field::F128,
    pcs::{PcsParams, ligerito::LigeritoProfile},
    schedule::{IoWord, Registry, TableType},
    union::UnionInstance,
    verifier::verify_ligerito_union_circuit,
};
use flock_prover::{
    challenger::FsChallenger,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
};
use num_bigint::BigUint;
use std::{sync::Arc, time::Instant};

struct MulGate(Arc<MulCircuit>);
fn unpack(v: &[F128]) -> BigUint {
    BigUint::from_bytes_le(
        &v.iter()
            .flat_map(|w| w.lo.to_le_bytes().into_iter().chain(w.hi.to_le_bytes()))
            .collect::<Vec<_>>(),
    )
}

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
fn pack(z: &[bool]) -> F128 {
    let mut v = 0u128;
    for (i, &bit) in z.iter().enumerate() {
        v |= (bit as u128) << i;
    }
    F128::new(v as u64, (v >> 64) as u64)
}
impl GateType for MulGate {
    type Row = Vec<bool>;
    type Hint = ();
    fn table(&self) -> TableType {
        TableType::from_block_r1cs(self.0.r1cs()).with_io_schema(vec![
            IoWord::input(0),
            IoWord::input(1),
            IoWord::input(2),
            IoWord::input(3),
            IoWord::output(6),
            IoWord::output(7),
        ])
    }
    fn eval(&self, inputs: &[F128], _: &(), outputs: &mut Vec<F128>) -> Self::Row {
        let z = self.0.witness(&unpack(&inputs[..2]), &unpack(&inputs[2..]));
        outputs.push(pack(&z[768..896]));
        outputs.push(pack(&z[896..1024]));
        z
    }
    fn witness(&self, _: &[Self::Row], _: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

#[test]
#[ignore = "serial arithmetic diagnostic; strict PCS, not a full Groth16 measurement"]
fn canonical_multiplication_backend_roundtrip() {
    let arithmetic = Arc::new(MulCircuit::new(BASE_MODULUS));
    let nu = 3;
    let mut b = CircuitBuilder::new(nu);
    let g = b.slot(MulGate(arithmetic.clone()));
    let inputs =
        [F128::new(7, 0), F128::ZERO, F128::new(9, 0), F128::ZERO].map(|x| b.public_value(x));
    let outputs = b.gate(g, &inputs);
    for wire in outputs {
        b.publish(wire);
    }
    let built = b.finish().unwrap();
    let rows = built.rows::<MulGate>(g);
    let row = &rows[0];
    assert!(arithmetic.satisfies(row));
    let start = Instant::now();
    let k = arithmetic.r1cs().k();
    let a = arithmetic.r1cs().apply_a(row);
    let c = arithmetic.r1cs().apply_b(row);
    let scatter = |bits: &[bool]| {
        let mut out = vec![F128::ZERO; (k / 128) << nu];
        for (word, chunk) in bits.chunks(128).enumerate() {
            out[word << nu] = pack(chunk);
        }
        out
    };
    let mut stripe = vec![0u8; k];
    for (i, &bit) in row.iter().enumerate() {
        stripe[i] = bit as u8;
    }
    let witness = (scatter(row), scatter(&a), scatter(&c), stripe);
    let witness_time = start.elapsed();
    let union = UnionInstance::new(&built.shape.registry, built.shape.counts.clone());
    let params = PcsParams {
        m: union.dense_m(),
        log_inv_rate: 1,
        log_batch_size: 6,
        profile: LigeritoProfile::Fast,
        num_lanes: union.commit_lanes(6),
        merkle_hash: Default::default(),
    };
    params
        .ligerito_prover_config()
        .expect("strict registered security profile");
    let lc = arithmetic.r1cs().csc_lincheck_circuit();
    let start = Instant::now();
    let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
        &union,
        &built.shape.circuit,
        &built.witness.public,
        &params,
        vec![UnionSlotProverInput::new(witness, lc)],
        vec![],
        &mut FsChallenger::new(b"bn254-field-diagnostic-v1"),
    );
    let prove_time = start.elapsed();
    let encoded = bincode::serialize(&proof).unwrap();
    let proof = bincode::deserialize(&encoded).unwrap();
    let start = Instant::now();
    verify_ligerito_union_circuit(
        &union,
        &built.shape.circuit,
        &built.witness.public,
        &[lc],
        &commitment,
        &proof,
        &params,
        &mut FsChallenger::new(b"bn254-field-diagnostic-v1"),
    )
    .unwrap();
    let verify_time = start.elapsed();
    let mut wrong = built.witness.public.clone();
    wrong[0] += F128::ONE;
    assert!(
        verify_ligerito_union_circuit(
            &union,
            &built.shape.circuit,
            &wrong,
            &[lc],
            &commitment,
            &proof,
            &params,
            &mut FsChallenger::new(b"bn254-field-diagnostic-v1")
        )
        .is_err()
    );
    let encoded = bincode::serialize(&(&proof, &commitment, &built.witness.public)).unwrap();
    let bytes = encoded.len();
    if let Some(dir) = std::env::var_os("BN254_EVIDENCE_DIR") {
        std::fs::write(
            std::path::Path::new(&dir).join("flock-field-proof.bin"),
            &encoded,
        )
        .unwrap();
    }
    println!(
        "ARITHMETIC ONLY m={} profile=Fast bytes={bytes} witness_pack={witness_time:?} prove={prove_time:?} verify={verify_time:?}",
        params.m
    );
}
