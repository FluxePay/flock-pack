//! Whole B2 emitter exercise only; no aggregate witness or proving authorization.
use super::{scalar, target::Gt};
use crate::{
    BASE_MODULUS, SCALAR_MODULUS,
    backend::Geometry,
    extension::{Context, Element, Fp, Fp2, Fp12},
    group::Point,
    pairing::{self, Prepared, final_exponentiation, miller_loop},
    trace::{BigUint, CircuitBuilder, OpKind, PrimeField, Wire},
    transcript,
};
use ark_bn254::{Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{AdditiveGroup, Field, PrimeField as NativePrime};
use flock_core::pcs::{PcsParams, ligerito::LigeritoProfile};
use std::{io::Read, rc::Rc, str::FromStr};

fn constant(b: &CircuitBuilder, words: &[u64]) -> Vec<Wire> {
    words.iter().map(|&v| b.add_constant(v)).collect()
}
fn record(b: &CircuitBuilder, tag: u64, payload: Vec<Wire>) -> Vec<Wire> {
    let mut out = constant(b, &[tag, payload.len() as u64]);
    out.extend(payload);
    out
}
fn seq(b: &CircuitBuilder, items: Vec<Vec<Wire>>) -> Vec<Wire> {
    let mut p = constant(b, &[items.len() as u64]);
    p.extend(items.into_iter().flatten());
    record(b, 9, p)
}
fn label(b: &CircuitBuilder, text: &str) -> Vec<Wire> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize(bytes.len().div_ceil(8) * 8, 0);
    let mut p = constant(b, &[text.len() as u64]);
    p.extend(
        bytes
            .chunks_exact(8)
            .map(|v| b.add_constant(u64::from_le_bytes(v.try_into().unwrap()))),
    );
    record(b, 8, p)
}
fn uint(b: &CircuitBuilder, v: u64) -> Vec<Wire> {
    record(b, 1, constant(b, &[v]))
}
fn fr(b: &CircuitBuilder, v: &BigUint) -> Vec<Wire> {
    record(b, 2, v.limbs.clone())
}
fn gt(b: &CircuitBuilder, v: &Gt) -> Vec<Wire> {
    record(b, 6, v.value().wires())
}
fn point<E: Element>(c: &Context<'_>, tag: u64, p: &Point<E>) -> Vec<Wire> {
    let mut words = vec![c.b.band(p.is_infinity(c), c.b.add_constant(1))];
    words.extend(p.wires());
    record(c.b, tag, words)
}
fn hash(
    c: &Context<'_>,
    name: &str,
    items: Vec<Vec<Wire>>,
    bytes: usize,
    output: usize,
) -> Vec<Wire> {
    let mut words = label(c.b, "flock-bn254-snarkpack");
    words.extend(label(c.b, name));
    words.extend(seq(c.b, items));
    assert_eq!(words.len() * 8, bytes, "hash framing {name}");
    transcript::xof(c.b, &words, output)
}
fn nz(c: &Context<'_>, name: &str, items: Vec<Vec<Wire>>, bytes: usize) -> BigUint {
    scalar::nonzero_from_words(c.b, &hash(c, name, items, bytes, 8).try_into().unwrap())
}

// Small test-only OS-random lab powers; no secrets or seeds leave this function.
fn lab_powers() -> ([G1Affine; 2], [G2Affine; 2], [u64; 4]) {
    let mut random = std::fs::File::open("/dev/urandom").unwrap();
    let mut secrets = [Fr::ZERO; 2];
    for i in 0..2 {
        loop {
            let mut bytes = [0u8; 32];
            random.read_exact(&mut bytes).unwrap();
            let words = std::array::from_fn(|j| {
                u64::from_le_bytes(bytes[j * 8..j * 8 + 8].try_into().unwrap())
            });
            bytes.fill(0);
            std::hint::black_box(&bytes);
            if let Some(x) = Fr::from_bigint(ark_ff::BigInt(words)) {
                if x != Fr::ZERO && x != Fr::ONE && (i == 0 || x != secrets[0]) {
                    secrets[i] = x;
                    break;
                }
            }
        }
    }
    let gs = secrets.map(|s| (G1Affine::generator() * s).into_affine());
    let hs = secrets.map(|s| (G2Affine::generator() * s).into_affine());
    // Digest full N=2 group bundle using the accepted record framing.
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let mut payload = label(&b, "BN254");
    payload.extend(record(&b, 15, constant(&b, &BASE_MODULUS)));
    payload.extend(record(&b, 15, constant(&b, &SCALAR_MODULUS)));
    payload.extend(uint(&b, 2));
    for secret in &mut secrets {
        let mut power = Fr::ONE;
        let mut g = Vec::new();
        let mut h = Vec::new();
        for i in 0..4 {
            g.push(point(
                &c,
                4,
                &Point::<Fp>::from_native(&c, (G1Affine::generator() * power).into_affine()),
            ));
            if i < 2 {
                h.push(point(
                    &c,
                    5,
                    &Point::<Fp2>::from_native(&c, (G2Affine::generator() * power).into_affine()),
                ));
            }
            power *= *secret;
        }
        payload.extend(seq(&b, g));
        payload.extend(seq(&b, h));
        // Best-effort erasure of temporary lab scalars, not a ceremony claim.
        unsafe {
            std::ptr::write_volatile(secret, Fr::ZERO);
            std::ptr::write_volatile(&mut power, Fr::ZERO);
        }
    }
    let mut words = label(&b, "flock-bn254-snarkpack");
    words.extend(label(&b, "srs"));
    words.extend(seq(&b, vec![record(&b, 16, payload)]));
    let t = b.build();
    let w = t.new_witness_filler();
    let bytes = words
        .iter()
        .flat_map(|&i| w[i].to_le_bytes())
        .collect::<Vec<_>>();
    let digest = blake3::hash(&bytes);
    let digest = std::array::from_fn(|i| {
        u64::from_le_bytes(digest.as_bytes()[i * 8..i * 8 + 8].try_into().unwrap())
    });
    (gs, hs, digest)
}
fn fixture() -> crate::groth16::VerificationKey {
    let j: serde_json::Value =
        serde_json::from_str(include_str!("../../testdata/ordinary-1.json")).unwrap();
    let f = |v: &serde_json::Value| Fq::from_str(v.as_str().unwrap()).unwrap();
    let g = |v: &serde_json::Value| G1Affine::new_unchecked(f(&v[0]), f(&v[1]));
    let h = |v: &serde_json::Value| {
        G2Affine::new_unchecked(Fq2::new(f(&v[0]), f(&v[1])), Fq2::new(f(&v[2]), f(&v[3])))
    };
    crate::groth16::VerificationKey {
        alpha: g(&j["alpha"]),
        beta: h(&j["beta"]),
        gamma: h(&j["gamma"]),
        delta: h(&j["delta"]),
        k: [g(&j["K"][0]), g(&j["K"][1])],
    }
}
thread_local! {
    static STAGES: std::cell::RefCell<Vec<serde_json::Value>> = const { std::cell::RefCell::new(Vec::new()) };
}
fn stage(name: &str, b: &CircuitBuilder) {
    let counts = b
        .operation_counts()
        .into_iter()
        .map(|(k, v)| (format!("{k:?}"), v))
        .collect::<std::collections::BTreeMap<_, _>>();
    STAGES.with(|s| {
        s.borrow_mut()
            .push(serde_json::json!({"name":name,"counts":counts}))
    });
    println!("B2_STAGE {name} {:?}", b.operation_counts());
    println!("B2_CACHE {name} {}", b.sharing_statistics());
}
fn terminal(c: &Context<'_>, pairs: &[(&Point<Fp>, &Prepared)], target: &Fp12) {
    stage("terminal_inputs", c.b);
    let product = miller_loop(c, pairs);
    stage("terminal_miller", c.b);
    let result = final_exponentiation(c, &product);
    stage("terminal_final_exponentiation", c.b);
    result.assert_equal(c, target);
    stage("terminal_assertion", c.b);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalMode {
    Exact,
    Batched,
}

// Test-only alternative lowering. Coins are constrained outputs, never advice.
struct TerminalChecks {
    mode: TerminalMode,
    coins: Vec<BigUint>,
    contributions: usize,
    weighted_scalars: usize,
    weighted_powers: usize,
    pairs: Vec<(Point<Fp>, Rc<Prepared>)>,
    target: Option<Fp12>,
}
impl TerminalChecks {
    fn submit(
        &mut self,
        c: &Context<'_>,
        pairs: &[(&Point<Fp>, &Rc<Prepared>)],
        target: Option<&Gt>,
    ) {
        let index = self.contributions;
        self.contributions += 1;
        if self.mode == TerminalMode::Exact {
            let refs = pairs
                .iter()
                .map(|(p, q)| (*p, q.as_ref()))
                .collect::<Vec<_>>();
            terminal(c, &refs, target.map(Gt::value).unwrap_or(&Fp12::one(c)));
            return;
        }
        assert!(index < 10);
        for &(p, q) in pairs {
            let p = if index < 9 {
                self.weighted_scalars += 1;
                p.mul_scalar(c, &self.coins[index])
            } else {
                p.clone()
            };
            self.pairs.push((p, Rc::clone(q)));
        }
        stage("terminal_weight_scalars", c.b);
        // Four KZG targets equal one; five folded GT targets need powers.
        if let Some(target) = target {
            let value = if index < 9 {
                self.weighted_powers += 1;
                target.pow(c, &self.coins[index]).value().clone()
            } else {
                target.value().clone()
            };
            self.target = Some(match self.target.take() {
                Some(acc) => acc.mul(c, &value),
                None => value,
            });
        }
        stage("terminal_weight_targets", c.b);
    }
    fn finish(&self, c: &Context<'_>) {
        assert_eq!(self.contributions, 10);
        if self.mode == TerminalMode::Batched {
            assert_eq!(self.coins.len(), 9);
            assert_eq!(self.weighted_scalars, 15);
            assert_eq!(self.weighted_powers, 5);
            let refs = self
                .pairs
                .iter()
                .map(|(p, q)| (p, q.as_ref()))
                .collect::<Vec<_>>();
            terminal(c, &refs, self.target.as_ref().unwrap());
        }
        assert_eq!(
            pairing::final_exponentiations(),
            if self.mode == TerminalMode::Exact {
                10
            } else {
                1
            }
        );
        assert_eq!(pairing::miller_pairs().iter().sum::<usize>(), 18);
    }
}

// COST ASSUMPTION: existing random-r label over Seq(Statement, Aggregate).
// One fully constrained BLAKE3 tree, nine distinct ROOT counters (576 bytes).
// This is a resource candidate, not an approved Fiat-Shamir contract.
fn terminal_coins(
    c: &Context<'_>,
    statement: Vec<Wire>,
    round: Vec<Wire>,
    inputs: &[Gt],
    g: &[Point<Fp>],
    h: &[Point<Fp2>],
) -> (Vec<BigUint>, Vec<Wire>) {
    let mut aggregate = uint(c.b, 2);
    aggregate.extend(uint(c.b, 1));
    for t in &inputs[..5] {
        aggregate.extend(gt(c.b, t));
    }
    aggregate.extend(point(c, 4, &g[0]));
    aggregate.extend(seq(c.b, vec![round]));
    aggregate.extend(point(c, 4, &g[3]));
    aggregate.extend(point(c, 5, &h[0]));
    aggregate.extend(point(c, 4, &g[4]));
    for p in &h[1..3] {
        aggregate.extend(point(c, 5, p));
    }
    for p in &g[5..7] {
        aggregate.extend(point(c, 4, p));
    }
    for p in &h[3..5] {
        aggregate.extend(point(c, 5, p));
    }
    for p in &g[7..9] {
        aggregate.extend(point(c, 4, p));
    }
    let aggregate = record(c.b, 14, aggregate);
    assert_eq!(aggregate.len() * 8, 7656);
    let mut words = label(c.b, "flock-bn254-snarkpack");
    words.extend(label(c.b, "random-r"));
    words.extend(seq(c.b, vec![statement, aggregate]));
    assert_eq!(words.len() * 8, 9616);
    let source_words = inputs
        .iter()
        .flat_map(|t| t.value().wires())
        .chain(g.iter().flat_map(Point::wires))
        .chain(h.iter().flat_map(Point::wires));
    for word in source_words {
        assert!(words.contains(&word), "raw proof source omitted");
    }
    stage("coin_framing", c.b);
    let chunks = transcript::xof(c.b, &words, 72);
    stage("coin_hash", c.b);
    let coins = chunks
        .chunks_exact(8)
        .map(|chunk| scalar::nonzero_from_words(c.b, chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(
        coins
            .iter()
            .map(|v| v.limbs.clone())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        9
    );
    stage("coin_conversions", c.b);
    (coins, words)
}

#[test]
#[ignore = "whole B2 trace geometry only; requires shared resource lock"]
fn whole_b2_batched_geometry() {
    emit_whole_b2(TerminalMode::Batched);
}

#[test]
#[ignore = "whole B2 trace geometry only; requires shared resource lock"]
fn whole_b2_geometry() {
    emit_whole_b2(TerminalMode::Exact);
}

fn emit_whole_b2(mode: TerminalMode) {
    STAGES.with(|s| s.borrow_mut().clear());
    // Trace only: at most 10M operations, each <= 14 inputs/8 outputs (BLAKE3),
    // <= 8 fresh wires. Vec growth, maps and canonicality cache included in 16 GiB.
    // No CSR/CSC, registry, copy routing, advice or packed witness allocation here.
    let available = std::fs::read_to_string("/proc/meminfo")
        .unwrap()
        .lines()
        .find_map(|l| {
            l.strip_prefix("MemAvailable:")
                .map(|v| v.split_whitespace().next().unwrap().parse::<u64>().unwrap() * 1024)
        })
        .unwrap();
    assert!(
        available >= (8u64 << 30) + (16u64 << 30) * 6 / 5,
        "trace construction reserve"
    );
    println!(
        "B2_ALLOCATION_GUARD available_bytes={available} reserve_bytes={} variable_bound_bytes={} margin=1.2",
        8u64 << 30,
        16u64 << 30
    );
    let (gs, hs, digest) = lab_powers();
    let vk = fixture();
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let c = &c;
    let f = PrimeField::new(&b, SCALAR_MODULUS);
    let one = BigUint {
        limbs: constant(&b, &[1, 0, 0, 0]),
    };
    let u = (0..2)
        .map(|_| {
            let v = BigUint::new_inout(&b, 4);
            f.assert_canonical(&b, &v);
            v
        })
        .collect::<Vec<_>>();
    let inputs = (0..15)
        .map(|_| Gt::checked(c, &Fp12::witness(c)))
        .collect::<Vec<_>>();
    stage("membership", &b);
    let g = (0..9)
        .map(|_| {
            let p = Point {
                x: Fp::witness(c),
                y: Fp::witness(c),
            };
            p.assert_g1(c);
            p
        })
        .collect::<Vec<_>>();
    let h = (0..5)
        .map(|_| {
            let p = Point {
                x: Fp2::witness(c),
                y: Fp2::witness(c),
            };
            p.assert_g2(c);
            p
        })
        .collect::<Vec<_>>();
    stage("input_groups", &b);
    let generator = Point::<Fp>::from_native(c, G1Affine::generator());
    let hgen = Point::<Fp2>::from_native(c, G2Affine::generator());
    let mut key = uint(&b, 1);
    key.extend(point(c, 4, &Point::<Fp>::from_native(c, vk.alpha)));
    for q in [vk.beta, vk.gamma, vk.delta] {
        key.extend(point(c, 5, &Point::<Fp2>::from_native(c, q)));
    }
    for p in vk.k {
        key.extend(point(c, 4, &Point::<Fp>::from_native(c, p)));
    }
    let key = record(&b, 10, key);
    assert_eq!(key.len() * 8, 760);
    let mut trust = uint(&b, 2);
    trust.extend(uint(&b, 2));
    trust.extend(record(&b, 7, constant(&b, &digest)));
    trust.extend(point(c, 4, &generator));
    trust.extend(point(c, 5, &hgen));
    for p in gs {
        trust.extend(point(c, 4, &Point::<Fp>::from_native(c, p)));
    }
    for q in hs {
        trust.extend(point(c, 5, &Point::<Fp2>::from_native(c, q)));
    }
    let trust = record(&b, 11, trust);
    assert_eq!(trust.len() * 8, 832);
    let mut statement = label(&b, "BN254");
    statement.extend(record(&b, 15, constant(&b, &BASE_MODULUS)));
    statement.extend(record(&b, 15, constant(&b, &SCALAR_MODULUS)));
    statement.extend(key);
    statement.extend(trust);
    statement.extend(seq(&b, u.iter().map(|v| fr(&b, v)).collect()));
    let statement = record(&b, 12, statement);
    assert_eq!(statement.len() * 8, 1856);
    let terminal_statement = statement.clone();
    let mut items = vec![statement];
    items.extend(inputs[..4].iter().map(|v| gt(&b, v)));
    let hcom = hash(c, "hcom", items, 3560, 4);
    let rho = nz(c, "random-r", vec![record(&b, 7, hcom.clone())], 152);
    let rho_inv = scalar::inverse_witness(&b, &rho);
    let seed = hash(
        c,
        "gipa-seed",
        vec![
            record(&b, 7, hcom),
            gt(&b, &inputs[4]),
            point(c, 4, &g[0]),
            fr(&b, &rho),
        ],
        696,
        4,
    );
    let mut round = gt(&b, &inputs[5]);
    round.extend(gt(&b, &inputs[6]));
    round.extend(point(c, 4, &g[1]));
    round.extend(point(c, 4, &g[2]));
    for v in &inputs[7..] {
        round.extend(gt(&b, v));
    }
    let round = record(&b, 13, round);
    assert_eq!(round.len() * 8, 4192);
    let terminal_round = round.clone();
    let q = nz(
        c,
        "gipa-round",
        vec![
            record(&b, 7, seed.clone()),
            uint(&b, 0),
            fr(&b, &rho),
            round.clone(),
        ],
        4424,
    );
    let x = scalar::inverse_witness(&b, &q);
    let link = hash(
        c,
        "gipa-extra-link",
        vec![
            record(&b, 7, seed),
            fr(&b, &q),
            fr(&b, &x),
            point(c, 4, &g[3]),
            point(c, 5, &h[0]),
            point(c, 4, &g[4]),
            round,
        ],
        4776,
        4,
    );
    let z = nz(
        c,
        "random-z",
        vec![
            record(&b, 7, link),
            point(c, 5, &h[1]),
            point(c, 5, &h[2]),
            point(c, 4, &g[5]),
            point(c, 4, &g[6]),
            point(c, 4, &g[3]),
            point(c, 5, &h[0]),
            point(c, 4, &g[4]),
        ],
        960,
    );
    stage("transcript", &b);
    let (coins, coin_words) = if mode == TerminalMode::Batched {
        terminal_coins(c, terminal_statement, terminal_round, &inputs, &g, &h)
    } else {
        (Vec::new(), Vec::new())
    };
    let coin_limbs = coins
        .iter()
        .flat_map(|v| v.limbs.iter().copied())
        .collect::<Vec<_>>();
    let fv = f.add(&b, &one, &f.mul(&b, &q, &z));
    let fw = f.mul(
        &b,
        &f.mul(&b, &z, &z),
        &f.add(&b, &one, &f.mul(&b, &x, &f.mul(&b, &rho_inv, &z))),
    );
    let a_star = f.add(&b, &one, &f.mul(&b, &q, &rho));
    let s = f.add(&b, &f.mul(&b, &one, &rho), &one);
    let weighted_u = f.add(&b, &f.mul(&b, &u[1], &rho), &u[0]);
    let cross = [(7, 9), (8, 10), (11, 13), (12, 14), (5, 6)];
    let folded = (0..5)
        .map(|i| {
            inputs[i]
                .mul(c, &inputs[cross[i].0].pow(c, &x))
                .mul(c, &inputs[cross[i].1].pow(c, &q))
        })
        .collect::<Vec<_>>();
    stage("folds", &b);
    let q_star = g[0]
        .add(c, &g[1].mul_scalar(c, &x))
        .add(c, &g[2].mul_scalar(c, &q));
    let final_q = g[4].mul_scalar(c, &a_star);
    q_star.x.assert_equal(c, &final_q.x);
    q_star.y.assert_equal(c, &final_q.y);
    let zg = Point::fixed_msm(c, &z, G1Affine::identity(), G1Affine::generator());
    let fwg = Point::fixed_msm(c, &fw, G1Affine::identity(), G1Affine::generator());
    let fvh = hgen.mul_scalar(c, &fv);
    let zh = hgen.mul_scalar(c, &z);
    stage("scalar_groups", &b);
    pairing::reset_final_exponentiations();
    let mut checks = TerminalChecks {
        mode,
        coins,
        contributions: 0,
        weighted_scalars: 0,
        weighted_powers: 0,
        pairs: Vec::new(),
        target: None,
    };
    let hp = Rc::new(Prepared::constant(c, G2Affine::generator()));
    stage("terminal_fixed_preparation", &b);
    for i in 0..2 {
        let v = h[1 + i].add(c, &fvh.neg(c));
        stage("terminal_group_preparation", &b);
        let p = Rc::new(Prepared::variable(c, &v));
        let open = Rc::new(Prepared::variable(c, &h[3 + i]));
        stage("terminal_variable_preparation", &b);
        let left = Point::<Fp>::from_native(c, gs[i]).add(c, &zg.neg(c));
        checks.submit(c, &[(&generator, &p), (&left.neg(c), &open)], None);
        let left = g[5 + i].add(c, &fwg.neg(c));
        let hminus = Point::<Fp2>::from_native(c, hs[i]).add(c, &zh.neg(c));
        stage("terminal_group_preparation", &b);
        let right = Rc::new(Prepared::variable(c, &hminus));
        stage("terminal_variable_preparation", &b);
        checks.submit(c, &[(&left, &hp), (&g[7 + i].neg(c), &right)], None);
    }
    let bp = Rc::new(Prepared::variable(c, &h[0]));
    stage("terminal_variable_preparation", &b);
    checks.submit(c, &[(&g[3], &bp)], Some(&folded[4]));
    for i in 0..2 {
        let v = Rc::new(Prepared::variable(c, &h[1 + i]));
        stage("terminal_variable_preparation", &b);
        checks.submit(c, &[(&g[3], &v), (&g[5 + i], &bp)], Some(&folded[i]));
        checks.submit(c, &[(&g[4], &v)], Some(&folded[2 + i]));
    }
    let sa = Point::fixed_msm(c, &s, G1Affine::identity(), vk.alpha);
    let ic = Point::fixed_msm(c, &s, G1Affine::identity(), vk.k[0]).add(
        c,
        &Point::fixed_msm(c, &weighted_u, G1Affine::identity(), vk.k[1]),
    );
    stage("terminal_fixed_msm", &b);
    checks.submit(
        c,
        &[
            (&sa, &Rc::new(Prepared::constant(c, vk.beta))),
            (&ic, &Rc::new(Prepared::constant(c, vk.gamma))),
            (&g[0], &Rc::new(Prepared::constant(c, vk.delta))),
        ],
        Some(&inputs[4]),
    );
    checks.finish(c);
    stage("terminals", &b);
    let sharing = b.sharing_statistics();
    let trace = b.build();
    assert_eq!(trace.public.len(), 8);
    assert!(trace.ops.len() < 10_000_000);
    let hash_compressions = trace
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::Blake3)
        .count();
    if mode == TerminalMode::Exact {
        assert_eq!(hash_compressions, 241);
    }
    if mode == TerminalMode::Batched {
        for &word in &trace.public {
            assert!(coin_words.contains(&word), "raw public omitted");
        }
        // Every serialized source reaches the coins through emitted operations.
        let mut used = vec![false; trace.values.len()];
        for &word in &coin_limbs {
            used[word] = true;
        }
        for op in trace.ops.iter().rev() {
            if op.outputs.iter().any(|&w| used[w]) {
                for &w in &op.inputs {
                    used[w] = true;
                }
            }
        }
        for &word in &coin_words {
            assert!(used[word], "coin source lacks constrained dependency");
        }
        let zero_selects = trace
            .ops
            .iter()
            .filter(|o| {
                o.kind == OpKind::Word(crate::trace::WordKind::Select)
                    && o.outputs.iter().any(|w| coin_limbs.contains(w))
            })
            .count();
        assert_eq!(zero_selects, 36, "nine full nonzero selections");
    }
    println!(
        "B2_TRACE mode={mode:?} operations={} wires={} publics={} FE={} miller_pairs={:?}",
        trace.ops.len(),
        trace.values.len(),
        trace.public.len(),
        pairing::final_exponentiations(),
        pairing::miller_pairs()
    );
    let geometry = Geometry::for_trace(&trace);
    // This exercise builds its own trace (241 compressions, separate GT powers, generic G2
    // scalar multiplication), so its operation counts and totals differ from those of
    // `Circuit::emit`; every table both traces use has the same row shape (useful bits, pack).
    if mode == TerminalMode::Exact {
        assert_eq!(
            (
                geometry.dense_words,
                geometry.committed_words,
                geometry.capacity,
                geometry.width_sum
            ),
            (221912977, 268435456, 131072, 758272),
            "exact-terminal exercise geometry"
        );
    }
    let m = geometry.committed_words.ilog2() as usize + 7;
    let lanes = geometry.dense_words.div_ceil(geometry.committed_words / 64);
    let params = PcsParams {
        m,
        log_inv_rate: 1,
        log_batch_size: 6,
        profile: LigeritoProfile::Fast,
        num_lanes: (lanes < 64).then_some(lanes),
        merkle_hash: Default::default(),
    };
    println!(
        "B2_FAST m={m} rate=1 batch=6 lanes={lanes} registered={:?}",
        params.ligerito_prover_config().map(|_| ())
    );
    println!(
        "B2_RESOURCE padded_bytes={} three_packed_bytes={} dense_bytes={} encoded_bytes={} width_sum={}",
        geometry.padded_bits / 8,
        3 * (geometry.padded_bits / 8),
        16 * geometry.committed_words,
        16 * params.codeword_len_f128(),
        geometry.width_sum
    );
    let tables = geometry
        .tables
        .iter()
        .map(|t| {
            serde_json::json!({
                "kind":format!("{:?}",t.kind),"operations":t.operations,"pack":t.pack,"rows":t.rows,
                "useful_bits":t.useful_bits,"width":t.width,"ports":t.ports
            })
        })
        .collect::<Vec<_>>();
    let report = serde_json::json!({"batch":2,"scope":"whole emitter; no matrices or proof",
        "operations":trace.ops.len(),"wires":trace.values.len(),"public_words":trace.public.len(),
        "mode":format!("{mode:?}"),"hash_compressions":hash_compressions,"miller_pairs":pairing::miller_pairs(),
        "final_exponentiations":pairing::final_exponentiations(),"contributions":checks.contributions,
        "terminal_coins":checks.coins.len(),"coin_preimage_bytes":coin_words.len()*8,
        "terminal_scalar_muls":checks.weighted_scalars,"terminal_gt_powers":checks.weighted_powers,
        "all_gt_powers":10+checks.weighted_powers,"all_g1_generic_scalar_muls":3+checks.weighted_scalars,
        "all_g2_generic_scalar_muls":2,"all_g1_fixed_msms":5,"gt_admissions":15,
        "stages":STAGES.with(|s| s.borrow().clone()),
        "capacity":geometry.capacity,"width_sum":geometry.width_sum,"padded_bits":geometry.padded_bits,
        "dense_words":geometry.dense_words,"committed_words":geometry.committed_words,
        "copy_cells":geometry.copy_cells,"copy_classes":geometry.copy_classes,"wired_cells":geometry.wired_cells,
        "fast_m":m,"fast_registered":params.ligerito_prover_config().is_ok(),"lanes":lanes,
        "tables":tables,"sharing":sharing});
    if let Some(dir) = std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR") {
        std::fs::write(
            std::path::PathBuf::from(dir).join(if mode == TerminalMode::Exact {
                "b2-geometry.json"
            } else {
                "b2-batched-geometry.json"
            }),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    // Stop here. Whole SnarkPack matrices/proof require independent parent approval.
}

#[test]
fn terminal_native_equation_oracle() {
    use ark_bn254::{Bn254, Fq12};
    use ark_ec::pairing::Pairing;
    // Full-width, distinct nonzero coefficients for a deterministic algebra fixture.
    let weights = (0u64..9)
        .map(|i| {
            let mut bytes = [0u8; 64];
            blake3::Hasher::new()
                .update(&i.to_le_bytes())
                .finalize_xof()
                .fill(&mut bytes);
            let r = Fr::from_le_bytes_mod_order(&bytes);
            if r == Fr::ZERO { Fr::ONE } else { r }
        })
        .collect::<Vec<_>>();
    assert_eq!(
        weights
            .iter()
            .map(|x| x.into_bigint())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        9
    );
    assert!(weights.iter().all(|x| x.into_bigint().0[3] != 0));
    let sizes = [2, 2, 2, 2, 1, 2, 1, 2, 1, 3];
    let pairs = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            (0..n)
                .map(|j| {
                    let p = (G1Affine::generator() * Fr::from((3 + i + j) as u64)).into_affine();
                    let q = (G2Affine::generator() * Fr::from((7 + i) as u64)).into_affine();
                    (p, q)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut pairs = pairs;
    for row in &mut pairs[..4] {
        row[1] = (-row[0].0, row[0].1);
    }
    let targets = pairs
        .iter()
        .map(|row| Bn254::multi_pairing(row.iter().map(|p| p.0), row.iter().map(|p| p.1)).0)
        .collect::<Vec<_>>();
    assert!(targets[..4].iter().all(|t| *t == Fq12::ONE));
    let oracle = |pairs: &[Vec<(G1Affine, G2Affine)>], targets: &[Fq12], weighted: bool| {
        let mut left_g = Vec::new();
        let mut left_h = Vec::new();
        let mut right = Fq12::ONE;
        for (i, row) in pairs.iter().enumerate() {
            let r = if weighted && i < 9 {
                weights[i]
            } else {
                Fr::ONE
            };
            for &(p, q) in row {
                left_g.push((p * r).into_affine());
                left_h.push(q);
            }
            right *= targets[i].pow(r.into_bigint());
        }
        Bn254::final_exponentiation(Bn254::multi_miller_loop(left_g, left_h))
            .unwrap()
            .0
            == right
    };
    assert!(oracle(&pairs, &targets, true));
    let residual = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
    for i in 0..10 {
        let mut bad = pairs.clone();
        bad[i][0].0 = (bad[i][0].0.into_group() + G1Affine::generator()).into_affine();
        assert!(!oracle(&bad, &targets, true), "omitted contribution {i}");
    }
    // Equal/opposite nontrivial residuals pass a free product, fail these weights.
    let mut cancel = targets.clone();
    cancel[4] *= residual;
    cancel[5] *= residual.inverse().unwrap();
    assert!(oracle(&pairs, &cancel, false));
    assert!(!oracle(&pairs, &cancel, true));
    println!(
        "NATIVE_ORACLE contributions=10 pairs=18 distinct_full_width_weights=9 valid=1 single_invalid=10 cancellation_rejected=1"
    );
}

type Counts = std::collections::HashMap<OpKind, usize>;
fn census(site: &str, b: &CircuitBuilder, before: &Counts) {
    let counts = b
        .operation_counts()
        .into_iter()
        .filter_map(|(k, v)| {
            let d = v - before.get(&k).copied().unwrap_or(0);
            (d > 0).then(|| (format!("{k:?}"), d))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    println!("CENSUS {site} {}", serde_json::json!(counts));
}
fn census_site<T>(site: &str, setup: impl FnOnce(&Context<'_>) -> T, run: impl FnOnce(&Context<'_>, T)) {
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let inputs = setup(&c);
    let before = b.operation_counts();
    run(&c, inputs);
    census(site, &b, &before);
}

/// Operations emitted per extension call site by the shipping gadgets. One fold
/// round shares wires as the circuit does: its ten admitted values feed five
/// joint powers with the round's two scalars, folded into admitted accumulators.
#[test]
fn extension_call_site_census() {
    let two = |c: &Context<'_>| (Fp12::witness(c), Fp12::witness(c));
    census_site("fp6_product", two, |c, (x, y)| {
        x.c0.mul(c, &y.c0);
    });
    census_site("fp12_product", two, |c, (x, y)| {
        x.mul(c, &y);
    });
    census_site("fp12_square", two, |c, (x, _)| {
        x.square(c);
    });
    census_site("cyclotomic_square", two, |c, (x, _)| {
        pairing::cyclotomic_square(c, &x);
    });
    census_site("fp12_frobenius_1", two, |c, (x, _)| {
        x.frobenius(c, 1);
    });
    census_site(
        "fp12_mul_034",
        |c| (Fp12::witness(c), [Fp2::witness(c), Fp2::witness(c), Fp2::witness(c)]),
        |c, (x, [a, b, d])| {
            x.mul_034(c, &a, &b, &d);
        },
    );
    census_site("gt_admission", |c| Fp12::witness(c), |c, x| {
        Gt::checked(c, &x);
    });
    census_site("final_exponentiation", |c| Fp12::witness(c), |c, x| {
        final_exponentiation(c, &x);
    });
    let g2 = |c: &Context<'_>| Point { x: Fp2::witness(c), y: Fp2::witness(c) };
    let g1 = |c: &Context<'_>| Point { x: Fp::witness(c), y: Fp::witness(c) };
    census_site("prepared_variable", g2, |c, q| {
        Prepared::variable(c, &q);
    });
    for pairs in [1usize, 2] {
        census_site(
            &format!("miller_loop_{pairs}"),
            |c| (0..pairs).map(|_| (g1(c), Prepared::variable(c, &g2(c)))).collect::<Vec<_>>(),
            |c, v| {
                let refs = v.iter().map(|(p, q)| (p, q)).collect::<Vec<_>>();
                miller_loop(c, &refs);
            },
        );
    }
    let b = CircuitBuilder::new();
    let c = Context::new(&b);
    let accumulators = (0..5).map(|_| Gt::checked(&c, &Fp12::witness(&c))).collect::<Vec<_>>();
    let (inverse, challenge) = (BigUint::new_witness(&b, 4), BigUint::new_witness(&b, 4));
    let before = b.operation_counts();
    let values = (0..10).map(|_| Gt::checked(&c, &Fp12::witness(&c))).collect::<Vec<_>>();
    census("round_admissions", &b, &before);
    let before = b.operation_counts();
    for (i, acc) in accumulators.iter().enumerate() {
        acc.mul(&c, &Gt::pow_product2(&c, &values[2 * i], &inverse, &values[2 * i + 1], &challenge));
    }
    census("round_folds", &b, &before);
}
