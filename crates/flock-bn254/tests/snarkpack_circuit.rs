use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
pub use flock_bn254::{BASE_MODULUS, SCALAR_MODULUS, groth16, snarkpack};
use flock_bn254::{
    backend::Geometry,
    extension::{Element, Fp},
    group::Point,
    tables::Kind,
    trace::{BigUint, OpKind, Trace, WitnessFiller, WordKind},
};
use snarkpack::{
    circuit::Circuit,
    native,
    trust::{self, TrustedBundle},
    wire::{Aggregate, G1, G2, Gt},
    witness,
};
#[path = "support/snarkpack_oracle.rs"]
mod oracle;

fn fixture(text: &str) -> (groth16::VerificationKey, groth16::Proof, Fr) {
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
fn point(p: &Point<Fp>, w: &WitnessFiller) -> G1Affine {
    let (x, y) = p.read(w);
    if x == Fq::ZERO && y == Fq::ZERO {
        G1Affine::identity()
    } else {
        G1Affine::new_unchecked(x, y)
    }
}
fn scalar(p: &BigUint, w: &WitnessFiller) -> [u64; 4] {
    p.limbs
        .iter()
        .map(|&i| w[i])
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}
fn save(name: &str, value: &serde_json::Value) {
    if let Some(dir) = std::env::var_os("SNARKPACK_CIRCUIT_ARTIFACT_DIR") {
        std::fs::write(
            std::path::Path::new(&dir).join(name),
            serde_json::to_vec_pretty(value).unwrap(),
        )
        .unwrap();
    }
}
fn memory() -> serde_json::Value {
    let mut readings = std::collections::BTreeMap::new();
    for (path, keys) in [
        ("/proc/self/status", &["VmRSS:", "VmHWM:"][..]),
        ("/proc/meminfo", &["MemAvailable:", "MemTotal:"][..]),
    ] {
        for line in std::fs::read_to_string(path).unwrap().lines() {
            for key in keys {
                if let Some(value) = line.strip_prefix(key) {
                    readings.insert(
                        *key,
                        value
                            .split_whitespace()
                            .next()
                            .unwrap()
                            .parse::<u64>()
                            .unwrap()
                            * 1024,
                    );
                }
            }
        }
    }
    serde_json::json!(readings)
}
struct Scratch(std::path::PathBuf);
impl Scratch {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "snarkpack-circuit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn trusted(n: usize) -> TrustedBundle {
    let (vk, _, _) = fixture(include_str!("../testdata/ordinary-1.json"));
    let r16 = include_bytes!("../testdata/snarkpack/aggregate-srs-r16.bin");
    let pin: [u8; 32] = oracle::hash(b"srs", &[r16.to_vec()], 32)
        .try_into()
        .unwrap();
    let srs = trust::decode_srs(r16, 16, pin).unwrap();
    TrustedBundle::new(&vk, &srs, 16, n, pin).unwrap()
}
/// Prints emitted operations, rows, useful bits and dense words by table.
fn print_geometry(n: usize, trace: &Trace) -> Geometry {
    let g = Geometry::for_trace(trace);
    let mut tables = g.tables.iter().collect::<Vec<_>>();
    tables.sort_by_key(|t| format!("{:?}", t.kind));
    for t in tables {
        println!(
            "RELATION_TABLE n={n} kind={:?} operations={} pack={} rows={} useful_bits={} words={}",
            t.kind,
            t.operations,
            t.pack,
            t.rows,
            t.useful_bits,
            t.rows * t.useful_bits.div_ceil(128)
        );
    }
    println!(
        "RELATION_GEOMETRY n={n} operations={} dense_words={} committed_words={} capacity={} width_sum={}",
        trace.ops.len(),
        g.dense_words,
        g.committed_words,
        g.capacity,
        g.width_sum
    );
    g
}
// Native arithmetic and production assertion diagnostics only. This never
// constructs Boolean rows and cannot establish table, bridge, copy or PCS soundness.
fn diagnostics(trace: &Trace, w: &WitnessFiller) -> bool {
    let field = |modulus: [u64; 4], kind: Kind, inputs: &[u64], outputs: &[u64], inverse: bool| {
        let integer = |v: &[u64]| num_bigint::BigUint::from_bytes_le(&oracle::le(v));
        let modulus = integer(&modulus);
        let a = integer(&inputs[..4]);
        let out = integer(outputs);
        if a >= modulus || out >= modulus {
            return false;
        }
        if inverse {
            return (a * out) % modulus == num_bigint::BigUint::from(1u32);
        }
        let b = integer(&inputs[4..]);
        if b >= modulus {
            return false;
        }
        let expected = match kind {
            Kind::Add => (a + b) % &modulus,
            Kind::Sub => (a + &modulus - b) % &modulus,
            Kind::Mul => (a * b) % &modulus,
        };
        expected == out
    };
    // Cheap failure checks first, matching the emitted assertion owners.
    for op in &trace.ops {
        let v = &op.inputs;
        let valid = match op.kind {
            OpKind::Word(WordKind::AssertEq) => w[v[0]] == w[v[1]],
            OpKind::Word(WordKind::AssertEqCond) => w[v[2]] >> 63 == 0 || w[v[0]] == w[v[1]],
            OpKind::Word(WordKind::RangeQ | WordKind::RangeR) => {
                let p = if op.kind == OpKind::Word(WordKind::RangeQ) {
                    BASE_MODULUS
                } else {
                    SCALAR_MODULUS
                };
                v.iter()
                    .rev()
                    .map(|&i| w[i])
                    .cmp(p.into_iter().rev())
                    .is_lt()
            }
            _ => true,
        };
        if !valid {
            return false;
        }
    }
    for op in &trace.ops {
        let input = op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let output = op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let valid = match op.kind {
            OpKind::Field(m, k) => field(m.limbs(), k, &input, &output, false),
            OpKind::Fp2Mul => {
                let integer = |v: &[u64]| num_bigint::BigUint::from_bytes_le(
                    &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
                let p = integer(&BASE_MODULUS);
                let v = input.chunks_exact(4).map(integer).collect::<Vec<_>>();
                let r = output.chunks_exact(4).map(integer).collect::<Vec<_>>();
                v.iter().chain(&r).all(|x| x < &p)
                    && r[0] == (&v[0]*&v[2]+&p*&p-&v[1]*&v[3]) % &p
                    && r[1] == (&v[0]*&v[3]+&v[1]*&v[2]) % &p
            }
            OpKind::Fp2Nonresidue => {
                let integer = |v: &[u64]| num_bigint::BigUint::from_bytes_le(
                    &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
                let p = integer(&BASE_MODULUS);
                let v = input.chunks_exact(4).map(integer).collect::<Vec<_>>();
                let r = output.chunks_exact(4).map(integer).collect::<Vec<_>>();
                v.iter().chain(&r).all(|x| x < &p)
                    && r[0] == (&v[0] * 9u32 + &p - &v[1]) % &p
                    && r[1] == (&v[0] + &v[1] * 9u32) % &p
            }
            OpKind::InverseFq => field(BASE_MODULUS, Kind::Mul, &input, &output, true),
            OpKind::Fp6Evaluate | OpKind::Fp6Interpolate => {
                let fq = |v: &[u64]| Fq::from_bigint(ark_ff::BigInt(v.try_into().unwrap()));
                match (
                    input.chunks_exact(4).map(fq).collect::<Option<Vec<_>>>(),
                    output.chunks_exact(4).map(fq).collect::<Option<Vec<_>>>(),
                ) {
                    (Some(v), Some(r)) => {
                        let e = |x: &[Fq], i: usize| Fq2::new(x[2 * i], x[2 * i + 1]);
                        let u = Fq2::new(Fq::ZERO, Fq::ONE);
                        if op.kind == OpKind::Fp6Evaluate {
                            let (a0, a1, a2) = (e(&v, 0), e(&v, 1), e(&v, 2));
                            [a0 + a1 + a2, a0 - a1 + a2, a0 + u * a1 - a2] == [e(&r, 0), e(&r, 1), e(&r, 2)]
                        } else {
                            // r = c mod (v³ - ξ) for the degree-4 c with c(0) = P0 and top
                            // coefficient P∞; c must also take the values P1, P-1, Pu at 1, -1, u.
                            let xi = Fq2::new(Fq::from(9u64), Fq::ONE);
                            let (p0, pi) = (e(&v, 0), e(&v, 4));
                            let c = [p0, e(&r, 1) - xi * pi, e(&r, 2), (e(&r, 0) - p0) * xi.inverse().unwrap(), pi];
                            let at = |t: Fq2| c.iter().rev().fold(Fq2::ZERO, |acc, &k| acc * t + k);
                            at(Fq2::ONE) == e(&v, 1) && at(-Fq2::ONE) == e(&v, 2) && at(u) == e(&v, 3)
                        }
                    }
                    _ => false,
                }
            }
            OpKind::CyclotomicSums | OpKind::CyclotomicOutputs | OpKind::CyclotomicOutputsXi => {
                let fq = |v: &[u64]| Fq::from_bigint(ark_ff::BigInt(v.try_into().unwrap()));
                match (
                    input.chunks_exact(4).map(fq).collect::<Option<Vec<_>>>(),
                    output.chunks_exact(4).map(fq).collect::<Option<Vec<_>>>(),
                ) {
                    (Some(v), Some(r)) => {
                        let e = |x: &[Fq], i: usize| Fq2::new(x[2 * i], x[2 * i + 1]);
                        let xi = Fq2::new(Fq::from(9u64), Fq::ONE);
                        let want = if op.kind == OpKind::CyclotomicSums {
                            vec![e(&v, 0) + e(&v, 1), e(&v, 0) + xi * e(&v, 1)]
                        } else {
                            // Inputs w, t, x, y: 3(w - t - ξt) - 2x and 6t + 2y (6ξt for the ξ kind).
                            let (w, t, x, y) = (e(&v, 0), e(&v, 1), e(&v, 2), e(&v, 3));
                            let six = Fq2::from(6u64);
                            let t6 = if op.kind == OpKind::CyclotomicOutputsXi { six * xi * t } else { six * t };
                            vec![Fq2::from(3u64) * (w - t - xi * t) - x.double(), t6 + y.double()]
                        };
                        want == [e(&r, 0), e(&r, 1)]
                    }
                    _ => false,
                }
            }
            OpKind::Select16 => {
                let idx = (0..4).fold(0usize, |acc, k| acc | (((input[k] >> 63) as usize) << k));
                output == input[4 + 4 * idx..8 + 4 * idx]
            }
            // Hash/state/word relations have separate independent full-byte
            // endpoint parity above; no Boolean-gadget coverage claimed here.
            _ => true,
        };
        if !valid {
            return false;
        }
    }
    true
}
fn rehint(c: &Circuit, w: &mut WitnessFiller) {
    // Invalid raw group encodings cannot enter the checked host adapter. Read
    // the actual constrained hashes, then independently repair only inverse
    // advice and recompute all derived wires. No stale-hash rejection shortcut.
    c.trace.populate_wire_witness(w);
    let inverse = |i: usize, w: &WitnessFiller| {
        oracle::fr(scalar(&c.plan.coins[i], w))
            .inverse()
            .unwrap()
            .into_bigint()
            .0
    };
    c.plan.rho_inverse.populate_limbs(w, &inverse(0, w));
    for (i, target) in c.plan.coin_inverses.iter().enumerate() {
        target.populate_limbs(w, &inverse(i + 2, w));
    }
    c.trace.populate_wire_witness(w);
}
fn attacks(
    c: &mut Circuit,
    t: &TrustedBundle,
    publics: &[u64],
    p: &Aggregate,
    good: &WitnessFiller,
) {
    let mut w = good.clone();
    let delta = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    let mut mutants: Vec<(&str, Aggregate)> = Vec::new();
    macro_rules! gt_mutant { ($($field:ident),+) => { $(
        { let mut a = p.clone(); a.$field = Gt::from_value(a.$field.value() * delta).unwrap(); mutants.push((stringify!($field), a)); }
    )+ }; }
    macro_rules! g1_mutant { ($($field:ident),+) => { $(
        { let mut a = p.clone(); a.$field = G1::from_value((a.$field.value() + G1Affine::generator()).into_affine()).unwrap(); mutants.push((stringify!($field), a)); }
    )+ }; }
    macro_rules! g2_mutant { ($($field:ident),+) => { $(
        { let mut a = p.clone(); a.$field = G2::from_value((a.$field.value() + G2Affine::generator()).into_affine()).unwrap(); mutants.push((stringify!($field), a)); }
    )+ }; }
    gt_mutant!(z, d1, d2, t1, t2);
    g1_mutant!(q, a, c, w1, w2, pi_w1, pi_w2);
    g2_mutant!(b, v1, v2, pi_v1, pi_v2);
    for i in 0..p.rounds.len() {
        macro_rules! round_gt { ($($field:ident),+) => { $(
            { let mut a = p.clone(); a.rounds[i].$field = Gt::from_value(a.rounds[i].$field.value() * delta).unwrap(); mutants.push((stringify!($field),a)); }
        )+ }; }
        round_gt!(zl, zr, d1l, d2l, d1r, d2r, t1l, t2l, t1r, t2r);
        for left in [true, false] {
            let mut a = p.clone();
            let point = if left {
                &mut a.rounds[i].ql
            } else {
                &mut a.rounds[i].qr
            };
            *point = G1::from_value((point.value() + G1Affine::generator()).into_affine()).unwrap();
            mutants.push((if left { "ql" } else { "qr" }, a));
        }
    }
    let x = oracle::fr(scalar(&c.plan.coins[2], good));
    let mut cancel = p.clone();
    cancel.rounds[0].d1l = Gt::from_value(cancel.rounds[0].d1l.value() * delta).unwrap();
    cancel.rounds[0].d1r = Gt::from_value(
        cancel.rounds[0].d1r.value() * delta.pow((-x.inverse().unwrap().square()).into_bigint()),
    )
    .unwrap();
    mutants.push(("adaptive_first_cross_cancellation", cancel));
    for (name, mutant) in &mutants {
        assert!(diagnostics(&c.trace, good), "paired honest {name}");
        c.plan.populate(t, publics, mutant, &mut w).unwrap();
        c.trace.populate_wire_witness(&mut w);
        assert!(
            !diagnostics(&c.trace, &w),
            "valid raw field mutation {name}"
        );
        println!("ADAPTIVE_REJECT {name}");
    }
    // Sensitivity: make precisely E1's emitted coefficient assertions vacuous,
    // observe mutant acceptance, restore them, observe rejection. Test-only
    // trace mutation; production emitter always retains all ten equations.
    let opening = mutants.iter().find(|(n, _)| *n == "pi_v1").unwrap();
    c.plan.populate(t, publics, &opening.1, &mut w).unwrap();
    c.trace.populate_wire_witness(&mut w);
    let edges: Vec<_> = c.endpoints.terminal_lhs[1]
        .wires()
        .into_iter()
        .zip(c.endpoints.terminal_rhs[1].wires())
        .collect();
    let mut changed = vec![];
    for (i, op) in c.trace.ops.iter_mut().enumerate() {
        if op.kind == OpKind::Word(WordKind::AssertEq)
            && edges.contains(&(op.inputs[0], op.inputs[1]))
        {
            changed.push((i, op.inputs[1]));
            op.inputs[1] = op.inputs[0];
        }
    }
    assert_eq!(changed.len(), 48);
    assert!(diagnostics(&c.trace, good));
    assert!(
        diagnostics(&c.trace, &w),
        "omitted E1 must accept this valid-opening mutant"
    );
    for (i, rhs) in changed {
        c.trace.ops[i].inputs[1] = rhs;
    }
    assert!(!diagnostics(&c.trace, &w));
    println!("MUTATION_SENSITIVITY E1_omitted_accepts=true E1_restored_rejects=true");

    for i in 0..publics.len() {
        assert!(diagnostics(&c.trace, good));
        let mut changed = publics.to_vec();
        changed[i] = if i % 4 == 0 { 16 } else { changed[i] ^ 1 };
        c.plan.populate(t, &changed, p, &mut w).unwrap();
        c.trace.populate_wire_witness(&mut w);
        assert_ne!(scalar(&c.plan.coins[0], &w), scalar(&c.plan.coins[0], good));
        assert!(!diagnostics(&c.trace, &w), "adaptive public word {i}");
    }
    let target = &c.plan.aggregate;
    let mut raw: Vec<(&str, Vec<usize>, Vec<u64>)> = vec![];
    for (name, v) in [("gt_zero", Fq12::ZERO), ("gt_order2", -Fq12::ONE)] {
        raw.push((name, target.d1.value().wires(), oracle::gt_words(v)));
    }
    let seed = Fq12::from(7u64) + oracle::gt(p.d1.words());
    let unitary = seed / seed.frobenius_map(6);
    assert_ne!(unitary.pow(Fr::MODULUS), Fq12::ONE);
    raw.push((
        "unitary_non_gt",
        target.d1.value().wires(),
        oracle::gt_words(unitary),
    ));
    raw.push((
        "off_curve_g1",
        target.a.wires(),
        [vec![1, 0, 0, 0], vec![1, 0, 0, 0]].concat(),
    ));
    raw.push((
        "off_curve_g2",
        target.b.wires(),
        [vec![1, 0, 0, 0], vec![0; 4], vec![1, 0, 0, 0], vec![0; 4]].concat(),
    ));
    let torsion = (0u64..)
        .find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    let words = [torsion.x.c0, torsion.x.c1, torsion.y.c0, torsion.y.c1]
        .into_iter()
        .flat_map(|v| v.into_bigint().0)
        .collect();
    raw.push(("g2_nonsubgroup", target.b.wires(), words));
    raw.push(("g1_identity_terminal", target.a.wires(), vec![0; 8]));
    raw.push(("g2_identity_terminal", target.b.wires(), vec![0; 16]));
    raw.push(("fq_alias", target.a.x.wires(), BASE_MODULUS.to_vec()));
    raw.push(("fq_upper_bit", target.a.x.wires(), vec![0, 0, 0, 1 << 63]));
    raw.push((
        "fr_alias",
        c.plan.publics.limbs[..4].to_vec(),
        SCALAR_MODULUS.to_vec(),
    ));
    raw.push((
        "fr_upper_bit",
        c.plan.publics.limbs[..4].to_vec(),
        vec![0, 0, 0, 1 << 63],
    ));
    for (name, ids, values) in raw {
        assert!(diagnostics(&c.trace, good), "paired honest {name}");
        w.clone_from(good);
        for (id, value) in ids.into_iter().zip(values) {
            w[id] = value;
        }
        rehint(c, &mut w);
        assert!(!diagnostics(&c.trace, &w), "raw recomputed-advice {name}");
        println!("RAW_REHINT_REJECT {name}");
    }
    for target in std::iter::once(&c.plan.rho_inverse).chain(&c.plan.coin_inverses) {
        for words in [[0; 4], SCALAR_MODULUS, [0, 0, 0, 1 << 63]] {
            assert!(diagnostics(&c.trace, good));
            w.clone_from(good);
            target.populate_limbs(&mut w, &words);
            c.trace.populate_wire_witness(&mut w);
            assert!(!diagnostics(&c.trace, &w), "bad inverse advice");
        }
    }
    // Retain a forged S at its producer and rehint only its descendants.
    let producer = c
        .trace
        .ops
        .iter()
        .position(|op| op.outputs == c.endpoints.sum.limbs)
        .unwrap();
    let sum = oracle::fr(scalar(&c.endpoints.sum, good));
    w.clone_from(good);
    c.endpoints
        .sum
        .populate_limbs(&mut w, &(sum + Fr::ONE).into_bigint().0);
    let all = std::mem::take(&mut c.trace.ops);
    c.trace.ops = all[producer + 1..].to_vec();
    c.trace.populate_wire_witness(&mut w);
    c.trace.ops = all;
    assert_eq!(oracle::fr(scalar(&c.endpoints.sum, &w)), sum + Fr::ONE);
    assert!(diagnostics(&c.trace, good));
    assert!(!diagnostics(&c.trace, &w), "retained forged S");
    assert_ne!(
        c.endpoints.terminal_lhs[0].read(&w),
        c.endpoints.terminal_rhs[0].read(&w),
        "E0 rejects a retained forged S"
    );
    println!("RETAINED_FORGED_S producer_and_E0_reject=true");
    println!(
        "ATTACK_MATRIX valid_fields={} public_words={} raw=12 inverse={}",
        mutants.len(),
        publics.len(),
        3 * (1 + p.rounds.len())
    );
}
fn whole(n: usize, mixed: bool) {
    let start = std::time::Instant::now();
    let (vk, original, u) = fixture(if mixed {
        include_str!("../testdata/shared-9.json")
    } else {
        include_str!("../testdata/ordinary-1.json")
    });
    let (_, p16, u16) = fixture(include_str!("../testdata/shared-16.json"));
    let originals = (0..n)
        .map(|i| {
            let (p, u) = if mixed && (i == 1 || i == 2) {
                (&p16, u16)
            } else {
                (&original, u)
            };
            let scale = Fr::from(i as u64 + 1);
            let p = groth16::Proof {
                a: (p.a * scale).into_affine(),
                b: (p.b * scale.inverse().unwrap()).into_affine(),
                c: p.c,
            };
            assert_eq!(
                Bn254::pairing(p.a, p.b).0,
                Bn254::pairing(vk.alpha, vk.beta).0
                    * Bn254::pairing((vk.k[0] + vk.k[1] * u).into_affine(), vk.gamma).0
                    * Bn254::pairing(p.c, vk.delta).0
            );
            (p, u)
        })
        .collect::<Vec<_>>();
    let publics = originals
        .iter()
        .flat_map(|(_, u)| u.into_bigint().0)
        .collect::<Vec<_>>();
    let r16 = include_bytes!("../testdata/snarkpack/aggregate-srs-r16.bin");
    let pin: [u8; 32] = oracle::hash(b"srs", &[r16.to_vec()], 32)
        .try_into()
        .unwrap();
    let srs = trust::decode_srs(r16, 16, pin).unwrap();
    let t = TrustedBundle::new(&vk, &srs, 16, n, pin).unwrap();
    if let Some(dir) = std::env::var_os("SNARKPACK_CIRCUIT_RELOAD") {
        let bytes = std::fs::read(std::path::Path::new(&dir).join("aggregate.r14")).unwrap();
        let p = Aggregate::decode(&bytes, n).unwrap();
        native::verify(&t, &publics, &p).unwrap();
        let mut o = oracle::Oracle::new(oracle::statement(&vk, &srs, n, &publics));
        let coins = oracle::schedule(&mut o, &p);
        oracle::exact(&vk, &srs, &p, &publics, &coins);
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(Aggregate::decode(&extra, n).is_err());
        assert!(Aggregate::decode(&bytes[..bytes.len() - 1], n).is_err());
        println!(
            "INDEPENDENT_NATIVE_RELOAD n={n} mixed={mixed} caller_trust=true caller_publics=true"
        );
        return;
    }
    let p = native::aggregate(
        &t,
        &publics,
        &originals.into_iter().map(|x| x.0).collect::<Vec<_>>(),
    )
    .unwrap();
    native::verify(&t, &publics, &p).unwrap();
    let mut o = oracle::Oracle::new(oracle::statement(&vk, &srs, n, &publics));
    let coins = oracle::schedule(&mut o, &p);
    let expected = oracle::exact(&vk, &srs, &p, &publics, &coins);
    let replay = witness::replay(&t, &publics, &p).unwrap();
    for (actual, reference) in replay.challenges().iter().zip(&o.vectors) {
        assert_eq!(
            actual.preimage,
            serde_json::from_value::<Vec<u8>>(reference["preimage"].clone()).unwrap()
        );
        assert_eq!(
            actual.xof.to_vec(),
            serde_json::from_value::<Vec<u8>>(reference["xof"].clone()).unwrap()
        );
        assert_eq!(
            actual.scalar,
            serde_json::from_value::<[u64; 4]>(reference["scalar"].clone()).unwrap()
        );
    }
    let mut c = Circuit::emit(&t).unwrap();
    println!(
        "FULL_EMITTED n={n} mixed={mixed} ops={} elapsed={:?}",
        c.trace.ops.len(),
        start.elapsed()
    );
    let g = Geometry::for_trace(&c.trace);
    let counts = c.trace.ops.iter().fold(
        std::collections::BTreeMap::<String, usize>::new(),
        |mut a, op| {
            *a.entry(format!("{:?}", op.kind)).or_default() += 1;
            a
        },
    );
    let geometry = serde_json::json!({"n":n,"mixed":mixed,"D":g.dense_words,"Q":g.committed_words,"padded_bits":g.padded_bits,"width":g.width_sum,"capacity":g.capacity,"copy_cells":g.copy_cells,"copy_classes":g.copy_classes,"wired_cells":g.wired_cells,"operations":counts,"tables":g.tables.iter().map(|t|serde_json::json!({"kind":format!("{:?}",t.kind),"operations":t.operations,"pack":t.pack,"rows":t.rows,"useful_bits":t.useful_bits,"width":t.width,"ports":t.ports})).collect::<Vec<_>>(),"FE":c.endpoints.terminal_lhs.len(),"miller_terms":c.endpoints.miller_terms,"G1_equalities":1,"public_words":c.trace.public.len(),"elapsed_ns":start.elapsed().as_nanos(),"memory":memory()});
    save(&format!("n{n}-mixed{mixed}-geometry.json"), &geometry);
    let mut w = c.trace.new_witness_filler();
    c.plan.populate(&t, &publics, &p, &mut w).unwrap();
    c.trace.populate_wire_witness(&mut w);
    assert_eq!(c.trace.public.len(), 4 * n);
    for (i, coin) in coins.iter().enumerate() {
        assert_eq!(
            scalar(&c.plan.coins[i], &w),
            coin.into_bigint().0,
            "coin {i}"
        );
        let raw: Vec<u8> = serde_json::from_value(o.vectors[i]["xof"].clone()).unwrap();
        assert_eq!(
            c.plan.states[i + 1]
                .iter()
                .flat_map(|&j| w[j].to_le_bytes())
                .collect::<Vec<_>>(),
            raw[..32]
        );
    }
    assert_eq!(
        scalar(&c.plan.rho_inverse, &w),
        coins[0].inverse().unwrap().into_bigint().0
    );
    for (a, x) in c
        .plan
        .coin_inverses
        .iter()
        .zip(&coins[2..2 + p.rounds.len()])
    {
        assert_eq!(scalar(a, &w), x.inverse().unwrap().into_bigint().0);
    }
    for (a, name) in [
        (&c.endpoints.fv_z, "fv_z"),
        (&c.endpoints.fw_z, "fw_z"),
        (&c.endpoints.a_star, "a_star"),
        (&c.endpoints.sum, "S"),
        (&c.endpoints.weighted_public, "U"),
    ] {
        assert_eq!(
            scalar(a, &w),
            serde_json::from_value::<[u64; 4]>(expected[name].clone()).unwrap(),
            "{name}"
        );
    }
    for (i, fold) in c.endpoints.folds.iter().enumerate() {
        for (j, gt) in fold.gt.iter().enumerate() {
            assert_eq!(
                oracle::gt_words(gt.value().read(&w)),
                serde_json::from_value::<Vec<u64>>(expected["gt_folds"][i][j].clone()).unwrap(),
                "fold {i}/{j}"
            );
        }
        assert_eq!(
            oracle::pg1(point(&fold.q, &w)),
            serde_json::from_value::<Vec<u8>>(expected["q_folds"][i].clone()).unwrap()
        );
    }
    assert_eq!(
        point(&c.endpoints.q_expected, &w),
        point(&c.endpoints.folds.last().unwrap().q, &w)
    );
    for (i, (a, b)) in c
        .endpoints
        .terminal_lhs
        .iter()
        .zip(&c.endpoints.terminal_rhs)
        .enumerate()
    {
        assert_eq!(a.read(&w), b.read(&w), "E{i}");
    }
    println!(
        "FULL_PARITY n={n} mixed={mixed} elapsed={:?}",
        start.elapsed()
    );
    assert!(
        diagnostics(&c.trace, &w),
        "whole honest native/assertion diagnostics"
    );
    println!(
        "FULL_NATIVE_DIAGNOSTIC_POSITIVE n={n} mixed={mixed} elapsed={:?}",
        start.elapsed()
    );
    if n == 2 {
        attacks(&mut c, &t, &publics, &p, &w);
    }
    if mixed {
        let mut reordered = publics.clone();
        reordered[..4].copy_from_slice(&publics[4..8]);
        reordered[4..8].copy_from_slice(&publics[..4]);
        let mut bad = w.clone();
        c.plan.populate(&t, &reordered, &p, &mut bad).unwrap();
        c.trace.populate_wire_witness(&mut bad);
        assert!(
            !diagnostics(&c.trace, &bad),
            "reordered mixed caller publics"
        );
    }
    // Opening is outside the hash. Recompute all arithmetic and inverse advice;
    // this mutation is rejected only by the corresponding exact KZG equation.
    let mut bad = p.clone();
    bad.pi_v1 = G2::from_value((bad.pi_v1.value() + G2Affine::generator()).into_affine()).unwrap();
    c.plan.populate(&t, &publics, &bad, &mut w).unwrap();
    c.trace.populate_wire_witness(&mut w);
    assert!(
        !diagnostics(&c.trace, &w),
        "E1 must reject changed valid opening"
    );
    let preflight = format!("{:?}", snarkpack::circuit::profile_preflight(&g));
    if let Some(dir) = std::env::var_os("SNARKPACK_CIRCUIT_ARTIFACT_DIR") {
        std::fs::write(
            std::path::Path::new(&dir).join(format!("n{n}-mixed{mixed}-aggregate.r14")),
            p.encode(n).unwrap(),
        )
        .unwrap();
    }
    let scratch = Scratch::new();
    std::fs::write(scratch.0.join("aggregate.r14"), p.encode(n).unwrap()).unwrap();
    let name = match (n, mixed) {
        (2, false) => "whole_b2_trace_and_opening",
        (4, false) => "whole_b4_trace",
        (4, true) => "whole_mixed_b4_trace",
        _ => unreachable!(),
    };
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env("SNARKPACK_CIRCUIT_RELOAD", &scratch.0)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "reload failed: {} {}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    println!("{}", String::from_utf8_lossy(&child.stdout));
    save(
        &format!("n{n}-mixed{mixed}-parity.json"),
        &serde_json::json!({"publics":publics,"events":o.vectors,"endpoints":expected,"positive_native_assertion_diagnostics":true,"full_boolean_table_check":false,"outer_proof":false,"opening_rejected":true,"proof_preflight":preflight,"conservative_variable_floor":snarkpack::circuit::allocation_floor(&g).unwrap(),"elapsed_ns":start.elapsed().as_nanos(),"memory":memory()}),
    );
    println!(
        "FULL_NATIVE_DIAGNOSTIC_NEGATIVE n={n} mixed={mixed} opening=true elapsed={:?} preflight={preflight}",
        start.elapsed()
    );
}
#[test]
fn whole_b2_trace_and_opening() {
    whole(2, false);
}
#[test]
fn whole_b4_trace() {
    whole(4, false);
}
#[test]
fn whole_mixed_b4_trace() {
    whole(4, true);
}

#[test]
fn emitted_relation_geometry_by_table() {
    for n in [2, 4] {
        let c = Circuit::emit(&trusted(n)).unwrap();
        print_geometry(n, &c.trace);
        assert_eq!(c.trace.public.len(), 4 * n);
        assert_eq!(c.endpoints.terminal_lhs.len(), 10);
    }
}

#[test]
fn strict_saved_outer_reader_and_registered_hash_reload() {
    use flock_bn254::{backend::CompiledTrace, trace::CircuitBuilder};
    use snarkpack::{
        circuit::{EnforcedAttempt, proof_preflight, read_outer_proof, validate_outer_proof},
        transcript::ConstrainedTranscript,
    };
    let proof = include_bytes!("../testdata/snarkpack/registered-hash-proof.bin");
    let max_bytes = proof.len() as u64;
    validate_outer_proof(proof, max_bytes).unwrap();
    assert_eq!(read_outer_proof(&proof[..], max_bytes).unwrap(), proof);
    assert!(validate_outer_proof(proof, max_bytes - 1).is_err());
    for cut in [0, 1, proof.len() - 1] {
        assert!(validate_outer_proof(&proof[..cut], max_bytes).is_err());
    }
    let mut extra = proof.to_vec();
    extra.push(0);
    assert!(validate_outer_proof(&extra, max_bytes + 1).is_err());
    assert!(read_outer_proof(&extra[..], max_bytes).is_err());
    assert!(validate_outer_proof(&[255; 16], max_bytes).is_err());
    let (vk, _, _) = fixture(include_str!("../testdata/ordinary-1.json"));
    let pin: [u8; 32] = serde_json::from_str(include_str!(
        "../testdata/snarkpack/registered-hash-caller-pin.json"
    ))
    .unwrap();
    let srs = trust::decode_srs(
        include_bytes!("../testdata/snarkpack/registered-hash-srs.r16"),
        16,
        pin,
    )
    .unwrap();
    let trust = TrustedBundle::new(&vk, &srs, 16, 2, pin).unwrap();
    let public: Vec<u64> = serde_json::from_str(include_str!(
        "../testdata/snarkpack/registered-hash-public.json"
    ))
    .unwrap();
    assert_eq!(&public[..12], &[9, 0, 0, 0, 16, 0, 0, 0, 19, 0, 0, 0]);
    let mut oracle = oracle::Oracle::new(oracle::statement(&vk, &srs, 2, &public[..8]));
    oracle.append(b"c_inv", oracle::rec(2, &oracle::le(&public[8..12])));
    assert_eq!(
        oracle.challenge(b"challenge_i").into_bigint().0,
        public[12..16]
    );
    let b = CircuitBuilder::new();
    let mut transcript = ConstrainedTranscript::new(&b, &trust);
    let scalar = BigUint::new_inout(&b, 4);
    transcript.append_scalar(b"c_inv", &scalar);
    let value = transcript.challenge_scalar(b"challenge_i");
    snarkpack::scalar::inverse_witness(&b, &value);
    let expected = BigUint::new_inout(&b, 4);
    for (&a, &v) in value.limbs.iter().zip(&expected.limbs) {
        b.assert_eq("expected challenge", a, v);
    }
    drop(transcript);
    let trace = b.build();
    let geometry = Geometry::for_trace(&trace);
    let attempt = EnforcedAttempt::current().unwrap();
    let admission = proof_preflight(&geometry, &attempt).unwrap();
    admission.recheck(&geometry).unwrap();
    let compiled = CompiledTrace::new(trace);
    assert!(compiled.verify(proof, &public));
    for i in 0..public.len() {
        let mut bad = public.clone();
        bad[i] ^= 1;
        assert!(!compiled.verify(proof, &bad));
    }
    let mut bad = proof.to_vec();
    bad[proof.len() / 2] ^= 1;
    assert!(!compiled.verify(&bad, &public));
    assert!(!compiled.verify(proof, &public[..public.len() - 1]));
    let mut extra_public = public.clone();
    extra_public.push(0);
    assert!(!compiled.verify(proof, &extra_public));
    admission.recheck(&geometry).unwrap();
    println!(
        "REGISTERED_HASH_SAVED_RELOAD bytes={} exact_reader=true public_attacks=16 corrupt=true",
        proof.len()
    );
}

#[test]
fn compile_gate_fails_closed() {
    use snarkpack::circuit::{EnforcedAttempt, profile_preflight};
    assert!(
        EnforcedAttempt::current().is_err(),
        "run denial test outside worker service"
    );
    let g = Geometry {
        tables: vec![],
        width_sum: 1,
        capacity: 16,
        padded_bits: 1 << 22,
        dense_words: (1usize << 37) + 1,
        committed_words: 1 << 38,
        copy_cells: 16,
        copy_classes: 1,
        wired_cells: 1,
    };
    assert!(
        profile_preflight(&g)
            .unwrap_err()
            .contains("strict SnarkPack prover profile m45")
    );
}

#[test]
fn scalar_work_beyond_the_weighted_public_sum_is_logarithmic() {
    use flock_bn254::trace::FieldModulus;
    let counts = [2usize, 4, 8].map(|n| {
        let c = Circuit::emit(&trusted(n)).unwrap();
        print_geometry(n, &c.trace);
        let count = |kind| {
            c.trace
                .ops
                .iter()
                .filter(|op| op.kind == OpKind::Field(FieldModulus::Scalar, kind))
                .count()
        };
        (n, count(Kind::Mul), count(Kind::Add))
    });
    println!("SCALAR_FIELD_OPERATIONS (n, mul, add) {counts:?}");
    // The ordered weighted public sum is one Horner step per public input. Everything
    // else may grow only by a fixed amount per folding round.
    let per_round = counts
        .windows(2)
        .map(|pair| {
            let publics = pair[1].0 - pair[0].0;
            (
                pair[1].1 - pair[0].1 - publics,
                pair[1].2 - pair[0].2 - publics,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        per_round[0], per_round[1],
        "per-round scalar work {per_round:?}"
    );
}

#[test]
fn wrong_caller_fixed_key_and_srs_recompute_relation() {
    let (vk, _, _) = fixture(include_str!("../testdata/ordinary-1.json"));
    let bytes = include_bytes!("../testdata/snarkpack/aggregate-srs-r16.bin");
    let pin: [u8; 32] = oracle::hash(b"srs", &[bytes.to_vec()], 32)
        .try_into()
        .unwrap();
    let srs = trust::decode_srs(bytes, 16, pin).unwrap();
    let honest = TrustedBundle::new(&vk, &srs, 16, 2, pin).unwrap();
    let p = Aggregate::decode(include_bytes!("../testdata/snarkpack/n2-aggregate.r14"), 2).unwrap();
    let publics = [9, 0, 0, 0, 9, 0, 0, 0];
    native::verify(&honest, &publics, &p).unwrap();
    let (mut wrong_vk, _, _) = fixture(include_str!("../testdata/ordinary-1.json"));
    wrong_vk.alpha = (wrong_vk.alpha + G1Affine::generator()).into_affine();
    let wrong_key = TrustedBundle::new(&wrong_vk, &srs, 16, 2, pin).unwrap();
    let other_pin: [u8; 32] = serde_json::from_str(include_str!(
        "../testdata/snarkpack/registered-hash-caller-pin.json"
    ))
    .unwrap();
    let other_srs = trust::decode_srs(
        include_bytes!("../testdata/snarkpack/registered-hash-srs.r16"),
        16,
        other_pin,
    )
    .unwrap();
    let wrong_srs = TrustedBundle::new(&vk, &other_srs, 16, 2, other_pin).unwrap();
    let evaluate = |t: &TrustedBundle| {
        let c = Circuit::emit(t).unwrap();
        let mut w = c.trace.new_witness_filler();
        c.plan.populate(t, &publics, &p, &mut w).unwrap();
        c.trace.populate_wire_witness(&mut w);
        diagnostics(&c.trace, &w)
    };
    for (name, wrong) in [("VK", wrong_key), ("SRS", wrong_srs)] {
        assert!(evaluate(&honest), "paired honest {name}");
        assert!(
            !evaluate(&wrong),
            "raw aggregate under independently reconstructed wrong {name}"
        );
    }
    let four = TrustedBundle::new(&vk, &srs, 16, 4, pin).unwrap();
    assert!(witness::replay(&four, &[9, 0, 0, 0].repeat(4), &p).is_err());
    assert!(
        Aggregate::decode(include_bytes!("../testdata/snarkpack/n2-aggregate.r14"), 4).is_err()
    );
    println!(
        "FIXED_TRUST_NEGATIVE VK=true SRS=true recomputed_advice=true specialization_shape=true"
    );
}

#[test]
fn identical_operations_on_identical_wires_are_emitted_once() {
    // Length of each of the two leading operands that the relation treats symmetrically.
    let symmetric = |kind| match kind {
        OpKind::Field(_, Kind::Add | Kind::Mul) => Some(4),
        OpKind::Fp2Mul => Some(8),
        OpKind::Word(
            WordKind::And
            | WordKind::Or
            | WordKind::Xor
            | WordKind::Eq
            | WordKind::AssertEq
            | WordKind::AssertEqCond,
        ) => Some(1),
        OpKind::Field(_, Kind::Sub)
        | OpKind::InverseFq
        | OpKind::Select16
        | OpKind::Word(WordKind::Not | WordKind::Shl | WordKind::Select | WordKind::ScalarSplit) => {
            Some(0)
        }
        _ => None,
    };
    for n in [2usize, 4] {
        let k = n.ilog2() as usize;
        let c = Circuit::emit(&trusted(n)).unwrap();
        print_geometry(n, &c.trace);
        let mut seen = std::collections::HashSet::new();
        let mut repeated = std::collections::BTreeMap::<String, usize>::new();
        for op in &c.trace.ops {
            let Some(group) = symmetric(op.kind) else {
                continue;
            };
            let mut inputs = op.inputs.clone();
            let (a, b) = inputs.split_at_mut(group);
            if group != 0 && *a > b[..group] {
                a.swap_with_slice(&mut b[..group]);
            }
            if !seen.insert((op.kind, inputs)) {
                *repeated.entry(format!("{:?}", op.kind)).or_default() += 1;
            }
        }
        println!("REPEATED_OPERATIONS n={n} {repeated:?}");
        // One curve equation per distinct private point: 2k+7 G1 points with four limbs
        // and five G2 points with eight.
        let curve = c
            .trace
            .ops
            .iter()
            .filter(|op| op.kind == OpKind::Word(WordKind::AssertEqCond))
            .count();
        println!("CURVE_EQUATIONS n={n} {curve}");
        assert!(repeated.is_empty(), "n={n} repeated {repeated:?}");
        assert_eq!(curve, 4 * (2 * k + 7) + 8 * 5, "n={n}");
    }
}
