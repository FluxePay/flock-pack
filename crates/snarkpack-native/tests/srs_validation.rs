use ark_bn254::{Bn254, Fq, Fq2, G1Affine, G2Affine};
use ark_ec::{
    pairing::{MillerLoopOutput, Pairing, PairingOutput},
    AffineRepr,
};
use ark_serialize::Valid;
use rand_core::SeedableRng;
use snarkpack::{
    srs::{setup_fake_srs, GenericSRS, MAX_SRS_SIZE},
    Error,
};
use std::{collections::HashSet, sync::Mutex, thread::ThreadId, time::Instant};

// Delegate every operation to BN254 and observe threads executing real Miller loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Observed;
static THREADS: Mutex<Vec<(ThreadId, Option<usize>)>> = Mutex::new(Vec::new());
impl Pairing for Observed {
    type BaseField = <Bn254 as Pairing>::BaseField;
    type ScalarField = <Bn254 as Pairing>::ScalarField;
    type G1 = <Bn254 as Pairing>::G1;
    type G1Affine = <Bn254 as Pairing>::G1Affine;
    type G1Prepared = <Bn254 as Pairing>::G1Prepared;
    type G2 = <Bn254 as Pairing>::G2;
    type G2Affine = <Bn254 as Pairing>::G2Affine;
    type G2Prepared = <Bn254 as Pairing>::G2Prepared;
    type TargetField = <Bn254 as Pairing>::TargetField;
    fn multi_miller_loop(
        a: impl IntoIterator<Item = impl Into<Self::G1Prepared>>,
        b: impl IntoIterator<Item = impl Into<Self::G2Prepared>>,
    ) -> MillerLoopOutput<Self> {
        THREADS
            .lock()
            .unwrap()
            .push((std::thread::current().id(), rayon::current_thread_index()));
        MillerLoopOutput(Bn254::multi_miller_loop(a, b).0)
    }
    fn final_exponentiation(m: MillerLoopOutput<Self>) -> Option<PairingOutput<Self>> {
        Bn254::final_exponentiation(MillerLoopOutput(m.0)).map(|p| PairingOutput(p.0))
    }
}

fn fixture(n: usize) -> GenericSRS<Bn254> {
    setup_fake_srs(&mut rand_chacha::ChaCha20Rng::seed_from_u64(0x535253), n)
}
fn outcome(result: Result<(), Error>) -> String {
    format!("{result:?}")
}

// Keep the serial predicate as an independent control for rejection and timing.
fn serial<E: Pairing>(s: &GenericSRS<E>) -> Result<(), Error> {
    let len = s.g_alpha_powers.len();
    if len < 4
        || len > MAX_SRS_SIZE
        || !len.is_power_of_two()
        || s.g_beta_powers.len() != len
        || s.h_alpha_powers.len() != len
        || s.h_beta_powers.len() != len
    {
        return Err(Error::InvalidSRS("invalid power vector lengths".into()));
    }
    for p in s.g_alpha_powers.iter().chain(&s.g_beta_powers) {
        p.check()?;
        if p.is_zero() {
            return Err(Error::InvalidSRS("identity power".into()));
        }
    }
    for p in s.h_alpha_powers.iter().chain(&s.h_beta_powers) {
        p.check()?;
        if p.is_zero() {
            return Err(Error::InvalidSRS("identity power".into()));
        }
    }
    if s.g_alpha_powers[0] != s.g_beta_powers[0] || s.h_alpha_powers[0] != s.h_beta_powers[0] {
        return Err(Error::InvalidSRS("different ceremony bases".into()));
    }
    s.specialize(2).1.validate()?;
    for (g, h) in [
        (&s.g_alpha_powers, &s.h_alpha_powers),
        (&s.g_beta_powers, &s.h_beta_powers),
    ] {
        for i in 1..len {
            let power = E::pairing(g[i], h[0]);
            if power != E::pairing(g[i - 1], h[1]) || power != E::pairing(g[0], h[i]) {
                return Err(Error::InvalidSRS("inconsistent powers".into()));
            }
        }
    }
    Ok(())
}

fn invalids(s: &GenericSRS<Bn254>) -> Vec<(String, GenericSRS<Bn254>)> {
    let last = s.g_alpha_powers.len() - 1;
    let off_g = G1Affine::new_unchecked(Fq::from(0u64), Fq::from(0u64));
    let off_h = G2Affine::new_unchecked(Fq2::from(0u64), Fq2::from(0u64));
    assert!(!off_g.is_on_curve() && !off_h.is_on_curve());
    let torsion = (0..1000)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::from(1u64)), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .expect("on-curve G2 outside prime subgroup");
    assert!(torsion.is_on_curve() && torsion.check().is_err());
    let mut cases = Vec::new();
    for group in 0..4 {
        for kind in ["power", "identity", "curve", "short", "base"] {
            let mut b = s.clone();
            if group < 2 {
                let v = if group == 0 {
                    &mut b.g_alpha_powers
                } else {
                    &mut b.g_beta_powers
                };
                match kind {
                    "power" => v[last] = v[last - 1],
                    "identity" => v[last] = G1Affine::zero(),
                    "curve" => v[last] = off_g,
                    "short" => {
                        v.pop();
                    }
                    "base" => v[0] = v[1],
                    _ => unreachable!(),
                }
            } else {
                let v = if group == 2 {
                    &mut b.h_alpha_powers
                } else {
                    &mut b.h_beta_powers
                };
                match kind {
                    "power" => v[last] = v[last - 1],
                    "identity" => v[last] = G2Affine::zero(),
                    "curve" => v[last] = off_h,
                    "short" => {
                        v.pop();
                    }
                    "base" => v[0] = v[1],
                    _ => unreachable!(),
                }
            }
            cases.push((format!("{group}-{kind}"), b));
        }
    }
    for alpha in [true, false] {
        let mut b = s.clone();
        if alpha {
            b.h_alpha_powers[last] = torsion;
        } else {
            b.h_beta_powers[last] = torsion;
        }
        cases.push((format!("subgroup-alpha={alpha}"), b));
    }
    for len in [0, 2, 6, MAX_SRS_SIZE + 1] {
        let mut b = s.clone();
        b.g_alpha_powers.resize(len, s.g_alpha_powers[0]);
        if len <= 6 {
            b.g_beta_powers.resize(len, s.g_beta_powers[0]);
            b.h_alpha_powers.resize(len, s.h_alpha_powers[0]);
            b.h_beta_powers.resize(len, s.h_beta_powers[0]);
        }
        cases.push((format!("shape-{len}"), b));
    }
    let mut b = s.clone();
    b.g_beta_powers = b.g_alpha_powers.clone();
    b.h_beta_powers = b.h_alpha_powers.clone();
    cases.push(("same-secret".into(), b));
    let mut b = s.clone();
    b.g_alpha_powers.fill(s.g_alpha_powers[0]);
    b.h_alpha_powers.fill(s.h_alpha_powers[0]);
    cases.push(("unit-secret".into(), b));
    let mut b = s.clone();
    b.g_alpha_powers[last - 1] = G1Affine::zero();
    b.g_alpha_powers[last] = off_g;
    cases.push(("ordered-errors".into(), b));
    cases
}

#[test]
fn same_equations_and_real_parallel_dispatch() {
    let s = fixture(16);
    let cases = invalids(&s);
    let expected: Vec<_> = cases
        .iter()
        .map(|(label, b)| {
            let result = serial(b);
            assert!(result.is_err(), "invalid fixture accepted: {label}");
            outcome(result)
        })
        .collect();
    let observed = GenericSRS::<Observed> {
        g_alpha_powers: s.g_alpha_powers.clone(),
        h_alpha_powers: s.h_alpha_powers.clone(),
        g_beta_powers: s.g_beta_powers.clone(),
        h_beta_powers: s.h_beta_powers.clone(),
    };
    let check = |mode: &str, workers: usize| {
        assert_eq!(rayon::current_num_threads(), workers);
        s.validate().unwrap();
        for ((label, bad), expected) in cases.iter().zip(&expected) {
            assert_eq!(
                &outcome(bad.validate()),
                expected,
                "{mode}/{workers}/{label}"
            );
        }
        THREADS.lock().unwrap().clear();
        observed.validate().unwrap();
        let calls = THREADS.lock().unwrap();
        assert_eq!(calls.len(), 4 + 6 * (s.g_alpha_powers.len() - 1));
        let used = calls
            .iter()
            .filter_map(|(id, worker)| worker.map(|_| *id))
            .collect::<HashSet<_>>()
            .len();
        let callers = calls
            .iter()
            .filter(|(_, worker)| worker.is_none())
            .map(|(id, _)| *id)
            .collect::<HashSet<_>>()
            .len();
        assert!(used <= workers);
        println!("SRS_CALLERS mode={mode} threads={callers}");
        println!("SRS_DISPATCH mode={mode} configured={workers} used={used} pairings={} invalid_cases={}", calls.len(), cases.len());
        (mode.to_owned(), workers, used)
    };
    let mut dispatch = vec![check("global", rayon::current_num_threads())];
    for workers in [1, 2, 32] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        dispatch.push(pool.install(|| check("custom", workers)));
    }
    for (mode, workers, used) in dispatch {
        if workers > 1 {
            assert!(
                used > 1,
                "actual SRS pairing dispatch remains serial: {mode}/{workers} used={used}"
            );
        } else {
            assert_eq!(used, 1);
        }
    }
}

#[test]
#[ignore = "bounded serial/current wall-clock comparison"]
fn measure_validation_64_128() {
    for n in [64, 128] {
        let s = fixture(n);
        for workers in [1, 2, 32] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(rayon::current_num_threads(), workers);
                for sample in 0..3 {
                    let start = Instant::now();
                    serial(&s).unwrap();
                    let serial_ns = start.elapsed().as_nanos();
                    let start = Instant::now();
                    s.validate().unwrap();
                    let current_ns = start.elapsed().as_nanos();
                    println!("SRS_TIME n={n} workers={workers} sample={sample} serial_ns={serial_ns} current_ns={current_ns}");
                }
            });
        }
    }
}
