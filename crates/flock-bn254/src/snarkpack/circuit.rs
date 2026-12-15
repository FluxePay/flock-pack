//! Complete matching aggregate relation. Construction consumes caller trust only.
use super::{
    scalar, target::Gt, terminal, transcript::ConstrainedTranscript, trust::TrustedBundle, wire,
};
use crate::{
    SCALAR_MODULUS,
    extension::{Context, Element, Fp, Fp2, Fp12},
    group::Point,
    trace::{BigUint, CircuitBuilder, PrimeField, Trace, Wire},
};

#[derive(Clone)]
pub struct RoundWires {
    pub zl: Gt,
    pub zr: Gt,
    pub ql: Point<Fp>,
    pub qr: Point<Fp>,
    pub d1l: Gt,
    pub d2l: Gt,
    pub d1r: Gt,
    pub d2r: Gt,
    pub t1l: Gt,
    pub t2l: Gt,
    pub t1r: Gt,
    pub t2r: Gt,
}
#[derive(Clone)]
pub struct AggregateWires {
    pub d1: Gt,
    pub d2: Gt,
    pub t1: Gt,
    pub t2: Gt,
    pub z: Gt,
    pub q: Point<Fp>,
    pub rounds: Vec<RoundWires>,
    pub a: Point<Fp>,
    pub b: Point<Fp2>,
    pub c: Point<Fp>,
    pub v1: Point<Fp2>,
    pub v2: Point<Fp2>,
    pub w1: Point<Fp>,
    pub w2: Point<Fp>,
    pub pi_v1: Point<Fp2>,
    pub pi_v2: Point<Fp2>,
    pub pi_w1: Point<Fp>,
    pub pi_w2: Point<Fp>,
}
impl AggregateWires {
    fn new(c: &Context<'_>, k: usize) -> Self {
        let gt = || Gt::checked(c, &Fp12::witness(c));
        let g1 = || {
            let p = Point {
                x: Fp::witness(c),
                y: Fp::witness(c),
            };
            p.assert_g1(c);
            p
        };
        let g2 = || {
            let p = Point {
                x: Fp2::witness(c),
                y: Fp2::witness(c),
            };
            p.assert_g2(c);
            p
        };
        Self {
            d1: gt(),
            d2: gt(),
            t1: gt(),
            t2: gt(),
            z: gt(),
            q: g1(),
            rounds: (0..k)
                .map(|_| RoundWires {
                    zl: gt(),
                    zr: gt(),
                    ql: g1(),
                    qr: g1(),
                    d1l: gt(),
                    d2l: gt(),
                    d1r: gt(),
                    d2r: gt(),
                    t1l: gt(),
                    t2l: gt(),
                    t1r: gt(),
                    t2r: gt(),
                })
                .collect(),
            a: g1(),
            b: g2(),
            c: g1(),
            v1: g2(),
            v2: g2(),
            w1: g1(),
            w2: g1(),
            pi_v1: g2(),
            pi_v2: g2(),
            pi_w1: g1(),
            pi_w2: g1(),
        }
    }
}

/// Challenge order is rho, seed, chronological x_j, ell, z.
pub struct AdvicePlan {
    pub publics: BigUint,
    pub aggregate: AggregateWires,
    pub coins: Vec<BigUint>,
    pub states: Vec<[Wire; 4]>,
    pub rho_inverse: BigUint,
    pub coin_inverses: Vec<BigUint>,
    pub(crate) trust_statement: Vec<u64>,
}
#[derive(Clone)]
pub struct Fold {
    /// Z, D1, D2, T1, T2, in this order.
    pub gt: [Gt; 5],
    pub q: Point<Fp>,
}
pub struct Endpoints {
    /// Initial and final collapsed accumulators.
    pub folds: Vec<Fold>,
    pub fv_z: BigUint,
    pub fw_z: BigUint,
    pub a_star: BigUint,
    pub sum: BigUint,
    pub weighted_publics: Vec<BigUint>,
    /// Actual final exponentiation results, each constrained against its RHS.
    pub terminal_lhs: Vec<Fp12>,
    pub terminal_rhs: Vec<Fp12>,
    pub q_expected: Point<Fp>,
    pub miller_terms: usize,
}
pub struct Circuit {
    pub trace: Trace,
    pub plan: AdvicePlan,
    pub endpoints: Endpoints,
    attempt: EnforcedAttempt,
}

pub(crate) fn constant(b: &CircuitBuilder, value: u64) -> BigUint {
    BigUint {
        limbs: [value, 0, 0, 0].map(|v| b.add_constant_64(v)).to_vec(),
    }
}
fn polynomial(b: &CircuitBuilder, x: &BigUint, coins: &[BigUint]) -> BigUint {
    let f = PrimeField::new(b, SCALAR_MODULUS);
    let one = constant(b, 1);
    let mut powers = vec![x.clone()];
    for _ in 1..coins.len() {
        let last = powers.last().unwrap();
        powers.push(f.mul(b, last, last));
    }
    coins
        .iter()
        .zip(powers.iter().rev())
        .fold(one.clone(), |acc, (coin, power)| {
            f.mul(b, &acc, &f.add(b, &one, &f.mul(b, coin, power)))
        })
}
/// sum_{i<2^k} rho^i = prod_{j<k} (1 + rho^(2^j)) for every rho, including 0, 1 and -1,
/// with no division. The squarings are the operations `polynomial(rho, ..)` emits for
/// a_star, so the builder shares them.
fn geometric_sum(b: &CircuitBuilder, rho: &BigUint, k: usize) -> BigUint {
    let f = PrimeField::new(b, SCALAR_MODULUS);
    let one = constant(b, 1);
    let mut power = rho.clone();
    let mut sum = f.add(b, &one, &power);
    for _ in 1..k {
        power = f.mul(b, &power, &power);
        sum = f.mul(b, &sum, &f.add(b, &one, &power));
    }
    sum
}

/// Trace/wire computation only. This does not authorize packed matrices or proofs.
pub fn trace_preflight(n: usize, attempt: &EnforcedAttempt) -> Result<(u64, u64), String> {
    trace_preflight_with_l(n, 1, attempt)
}

/// Trace/wire computation for arbitrary `l >= 0` public inputs per proof.
/// Returns identical `(operations, variable)` to `trace_preflight` when `l <= 1`.
#[cfg(not(feature = "gpu"))]
pub fn trace_preflight_with_l(
    n: usize,
    l: usize,
    attempt: &EnforcedAttempt,
) -> Result<(u64, u64), String> {
    let k = wire::batch(n)? as u64;
    let extra_l = l.saturating_sub(1) as u64;
    let operations = 4_000_000u64
        .checked_add(2_000_000 * k)
        .and_then(|x| x.checked_add(512u64.checked_mul(n as u64)?))
        .and_then(|x| x.checked_add(512u64.checked_mul(n as u64)?.checked_mul(extra_l)?))
        .and_then(|x| x.checked_add(4096u64.checked_mul(extra_l)?))
        .ok_or("trace planning overflow")?;
    let variable = operations
        .div_ceil(10_000_000)
        .checked_mul(16u64 << 30)
        .ok_or("trace planning overflow")?;
    attempt.recheck()?;
    if variable > attempt.cap_bytes() {
        return Err("trace planning amount exceeds enforced cap".into());
    }
    Ok((operations, variable))
}

#[cfg(feature = "gpu")]
pub fn trace_preflight_with_l(
    n: usize,
    l: usize,
    attempt: &EnforcedAttempt,
) -> Result<(u64, u64), String> {
    let k = wire::batch(n)? as u64;
    let extra_l = l.saturating_sub(1) as u64;
    let operations = 4_000_000u64
        .checked_add(2_000_000 * k)
        .and_then(|x| x.checked_add(512u64.checked_mul(n as u64)?))
        .and_then(|x| x.checked_add(512u64.checked_mul(n as u64)?.checked_mul(extra_l)?))
        .and_then(|x| x.checked_add(4096u64.checked_mul(extra_l)?))
        .ok_or("trace planning overflow")?;
    // GPU outer prover keeps trace/witness metadata and staged dense `q` on host
    // without host `(a, b)`, `merkle_tree`, `codeword`, or `product_gkr`:
    // 1 GiB base + 1.5 GiB per 10M ops -> 2.5 GiB (n=1, l=1), 11.5 GiB (n=65536, l=1).
    let variable = (1u64 << 30)
        .checked_add(
            operations
                .div_ceil(10_000_000)
                .checked_mul(1536u64 << 20)
                .ok_or("trace planning overflow")?,
        )
        .ok_or("trace planning overflow")?;
    attempt.recheck()?;
    if variable > attempt.cap_bytes() {
        return Err("trace planning amount exceeds enforced cap".into());
    }
    Ok((operations, variable))
}

impl Circuit {
    pub fn emit(trust: &TrustedBundle) -> wire::Result<Self> {
        let attempt =
            EnforcedAttempt::current().map_err(|_| "enforced resource controls required")?;
        let (operation_bound, _) = trace_preflight_with_l(trust.n(), trust.l(), &attempt)
            .map_err(|_| "resource trace admission denied")?;
        let k = wire::batch(trust.n())?;
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let f = PrimeField::new(&b, SCALAR_MODULUS);
        let p = AggregateWires::new(&ctx, k);
        let mut t = ConstrainedTranscript::new(&b, trust);
        let publics = t.publics.clone();
        let mut states = vec![t.state()];
        let mut coins = Vec::with_capacity(k + 4);
        t.append_gt_pair(b"AB-commitment", (&p.d1, &p.d2));
        t.append_gt_pair(b"C-commitment", (&p.t1, &p.t2));
        let rho = t.challenge_scalar(b"r-random-fiatshamir");
        coins.push(rho.clone());
        states.push(t.state());
        let rho_inverse = scalar::inverse_witness(&b, &rho);
        t.append_gt(b"inner-product-ab", &p.z);
        t.append_g1(b"comm-c", &p.q);
        let mut previous = t.challenge_scalar(b"first-challenge");
        coins.push(previous.clone());
        states.push(t.state());
        let mut xs = Vec::with_capacity(k);
        let mut cs = Vec::with_capacity(k);
        for r in &p.rounds {
            t.append_scalar(b"c_inv", &previous);
            t.append_gt(b"zab_l", &r.zl);
            t.append_gt(b"zab_r", &r.zr);
            t.append_g1(b"zc_l", &r.ql);
            t.append_g1(b"zc_r", &r.qr);
            t.append_gt_pair(b"tab_l", (&r.d1l, &r.d2l));
            t.append_gt_pair(b"tab_r", (&r.d1r, &r.d2r));
            t.append_gt_pair(b"tuc_l", (&r.t1l, &r.t2l));
            t.append_gt_pair(b"tuc_r", (&r.t1r, &r.t2r));
            previous = t.challenge_scalar(b"challenge_i");
            cs.push(scalar::inverse_witness(&b, &previous));
            xs.push(previous.clone());
            coins.push(previous.clone());
            states.push(t.state());
        }
        t.append_scalar(b"c_inv", cs.last().unwrap());
        t.append_g1(b"final-a", &p.a);
        t.append_g2(b"final-b", &p.b);
        t.append_g1(b"final-c", &p.c);
        let ell = t.challenge_scalar(b"gipa-extra-link");
        coins.push(ell.clone());
        states.push(t.state());
        t.append_scalar(b"kzg-challenge", &ell);
        t.append_g2(b"vkey0", &p.v1);
        t.append_g2(b"vkey1", &p.v2);
        t.append_g1(b"wkey0", &p.w1);
        t.append_g1(b"wkey1", &p.w2);
        t.append_g1(b"final-a", &p.a);
        t.append_g2(b"final-b", &p.b);
        t.append_g1(b"final-c", &p.c);
        let z = t.challenge_scalar(b"z-challenge");
        coins.push(z.clone());
        states.push(t.state());
        drop(t);

        let fv_z = polynomial(&b, &z, &xs);
        let a_star = polynomial(&b, &rho, &xs);
        let mut zn = z.clone();
        for _ in 0..k {
            zn = f.mul(&b, &zn, &zn);
        }
        let fw_z = f.mul(&b, &zn, &polynomial(&b, &f.mul(&b, &rho_inverse, &z), &cs));
        let sum = geometric_sum(&b, &rho, k);
        let n = trust.n();
        let l = trust.l();
        let mut weighted_publics = Vec::with_capacity(l);
        // Proof-major flat packing: [u_{0,0}, ..., u_{0,L-1}, ..., u_{N-1,0}, ..., u_{N-1,L-1}].
        // Horner preserves the caller's original proof order for each column j in 0..L.
        for j in 0..l {
            let mut acc = constant(&b, 0);
            for i in (0..n).rev() {
                let start = 4 * (i * l + j);
                acc = f.add(
                    &b,
                    &f.mul(&b, &acc, &rho),
                    &BigUint {
                        limbs: publics.limbs[start..start + 4].to_vec(),
                    },
                );
            }
            weighted_publics.push(acc);
        }
        let initial = Fold {
            gt: [
                p.z.clone(),
                p.d1.clone(),
                p.d2.clone(),
                p.t1.clone(),
                p.t2.clone(),
            ],
            q: p.q.clone(),
        };
        let mut gt_bases: [Vec<&Gt>; 5] = std::array::from_fn(|_| Vec::with_capacity(2 * k));
        let mut gt_scalars: Vec<&BigUint> = Vec::with_capacity(2 * k);
        let mut q_bases = Vec::with_capacity(2 * k);
        let mut q_scalars = Vec::with_capacity(2 * k);
        for ((r, x), c) in p.rounds.iter().zip(&xs).zip(&cs) {
            let pairs = [
                (&r.zl, &r.zr),
                (&r.d1l, &r.d1r),
                (&r.d2l, &r.d2r),
                (&r.t1l, &r.t1r),
                (&r.t2l, &r.t2r),
            ];
            for (i, (l, rr)) in pairs.into_iter().enumerate() {
                gt_bases[i].push(l);
                gt_bases[i].push(rr);
            }
            gt_scalars.push(c);
            gt_scalars.push(x);
            q_bases.push(r.ql.clone());
            q_scalars.push(c.clone());
            q_bases.push(r.qr.clone());
            q_scalars.push(x.clone());
        }
        let gt_batch_refs: [&[&Gt]; 5] = std::array::from_fn(|i| gt_bases[i].as_slice());
        let gt_pows = Gt::multi_pow_batch(&ctx, &gt_scalars, &gt_batch_refs);
        let gt_final = std::array::from_fn(|i| initial.gt[i].mul(&ctx, &gt_pows[i]));
        let q_final = initial
            .q
            .add(&ctx, &Point::multi_scalar_mul(&ctx, &q_bases, &q_scalars));
        let folds = vec![
            initial,
            Fold {
                gt: gt_final,
                q: q_final,
            },
        ];
        let q_expected = p.c.mul_scalar(&ctx, &a_star);
        let q = &folds.last().unwrap().q;
        q.x.assert_equal(&ctx, &q_expected.x);
        q.y.assert_equal(&ctx, &q_expected.y);
        let mut endpoints = Endpoints {
            folds,
            fv_z,
            fw_z,
            a_star,
            sum,
            weighted_publics,
            terminal_lhs: vec![],
            terminal_rhs: vec![],
            q_expected,
            miller_terms: 0,
        };
        terminal::emit(&ctx, trust, &p, &z, &mut endpoints)?;
        let plan = AdvicePlan {
            publics,
            aggregate: p,
            coins,
            states,
            rho_inverse,
            coin_inverses: cs,
            trust_statement: trust.statement(&vec![0; 4 * n * l])?,
        };
        let trace = b.build();
        assert_eq!(trace.public, plan.publics.limbs);
        assert!(
            trace.ops.len() as u64 <= operation_bound,
            "trace operation envelope"
        );
        attempt
            .recheck()
            .map_err(|_| "resource controls changed during emission")?;
        Ok(Self {
            attempt,
            trace,
            plan,
            endpoints,
        })
    }
}

/// Conservative necessary touched-payload lower bound, not reserved capacity,
/// a whole-process upper bound, measured RSS, or a guarantee that a proof fits.
/// Generic Template::fill_rows writes every z/a/b word in each declared row.
/// Geometry rows are already packed; elided capacity tails are not necessary
/// writes. Hash slots and any extra cleared fringe are conservatively omitted.
/// A full Q-word buffer backs q; when lengths differ, compaction writes it
/// separately while z/a/b remain live (union.rs and prove_union). Equal lengths
/// may alias z, so preserve the conservative max rather than adding twice.
/// Stripes, codewords, trees, trace, scratch and allocator overhead are omitted.
#[cfg(not(feature = "gpu"))]
pub fn allocation_floor(g: &crate::backend::Geometry) -> Result<u64, String> {
    let generic = g
        .tables
        .iter()
        .filter(|t| t.kind != crate::trace::OpKind::Blake3)
        .try_fold(0u128, |sum, t| {
            let bytes = (t.width as u128)
                .checked_mul(t.rows as u128)?
                .checked_mul(3)?
                / 8;
            sum.checked_add(bytes)
        })
        .ok_or("touched payload floor overflow")?;
    let q = (g.committed_words as u128)
        .checked_mul(16)
        .ok_or("touched payload floor overflow")?;
    let bytes = if g.committed_words as u128 != g.padded_bits as u128 / 128 {
        generic
            .checked_add(q)
            .ok_or("touched payload floor overflow")?
    } else {
        generic.max(q)
    };
    u64::try_from(bytes).map_err(|_| "touched payload floor overflow".into())
}

#[cfg(feature = "gpu")]
pub fn allocation_floor(g: &crate::backend::Geometry) -> Result<u64, String> {
    if g.padded_bits < (1usize << 24) {
        // Small proofs (m < 24) run on CPU and still require full host generic + q bounds.
        let generic = g
            .tables
            .iter()
            .filter(|t| t.kind != crate::trace::OpKind::Blake3)
            .try_fold(0u128, |sum, t| {
                let bytes = (t.width as u128)
                    .checked_mul(t.rows as u128)?
                    .checked_mul(3)?
                    / 8;
                sum.checked_add(bytes)
            })
            .ok_or("touched payload floor overflow")?;
        let q = (g.committed_words as u128)
            .checked_mul(16)
            .ok_or("touched payload floor overflow")?;
        let bytes = if g.committed_words as u128 != g.padded_bits as u128 / 128 {
            generic
                .checked_add(q)
                .ok_or("touched payload floor overflow")?
        } else {
            generic.max(q)
        };
        return u64::try_from(bytes).map_err(|_| "touched payload floor overflow".into());
    }
    // GPU path (m >= 24): host never materializes (a, b, z) generic buffers, codewords,
    // merkle trees, or product_gkr layers; only staged dense `q` and compact copy-class wiring.
    let q = (g.committed_words as u128)
        .checked_mul(16)
        .ok_or("touched payload floor overflow")?;
    let dense_q = (g.dense_words as u128)
        .checked_mul(16)
        .ok_or("touched payload floor overflow")?;
    let wiring = (g.wired_cells as u128)
        .checked_mul(4)
        .and_then(|x| {
            x.checked_add(
                (g.copy_classes as u128)
                    .checked_add(1)?
                    .checked_mul(4)?,
            )
        })
        .ok_or("touched payload floor overflow")?;
    let bytes = dense_q
        .checked_add(wiring)
        .ok_or("touched payload floor overflow")?
        .max(q);
    u64::try_from(bytes).map_err(|_| "touched payload floor overflow".into())
}
fn strict_params(g: &crate::backend::Geometry) -> Result<flock_core::pcs::PcsParams, String> {
    if !g.committed_words.is_power_of_two() || g.committed_words < 64 {
        return Err("invalid committed geometry".into());
    }
    let lanes = g.dense_words.div_ceil(g.committed_words / 64);
    let m = g.committed_words.ilog2() as usize + 7;
    let params = crate::backend::pcs_params(m, (lanes < 64).then_some(lanes));
    params
        .ligerito_prover_config()
        .map_err(|e| format!("strict SnarkPack prover profile m{}: {e}", params.m))?;
    params
        .ligerito_verifier_config()
        .map_err(|e| format!("strict SnarkPack verifier profile m{}: {e}", params.m))?;
    Ok(params)
}
/// Strict profile and grinding checks precede resource admission.
pub fn profile_preflight(g: &crate::backend::Geometry) -> Result<(), String> {
    profile_preflight_with(g, std::env::var_os("FLOCK_NO_GRIND").is_some())
}
fn profile_preflight_with(g: &crate::backend::Geometry, no_grind: bool) -> Result<(), String> {
    strict_params(g)?;
    if no_grind {
        return Err("strict production grinding required".into());
    }
    Ok(())
}

#[path = "resource.rs"]
pub mod resource;
pub use resource::{Admission, EnforcedAttempt};

/// Admission authorizes a contained attempt, never a guaranteed-to-fit job.
pub fn proof_preflight(
    g: &crate::backend::Geometry,
    attempt: &EnforcedAttempt,
) -> Result<Admission, String> {
    profile_preflight(g)?;
    attempt.admit(g)
}

#[cfg(test)]
#[path = "runtime_guard_tests.rs"]
mod runtime_guard_tests;

#[cfg(test)]
#[path = "circuit_tests.rs"]
mod circuit_tests;

pub struct CompiledCircuit {
    backend: crate::backend::CompiledTrace,
    plan: AdvicePlan,
    geometry: crate::backend::Geometry,
    admission: Admission,
}
pub struct ProofOutput {
    pub bytes: Vec<u8>,
    /// Raw input/inverse population AND constrained wire computation.
    pub population_ns: u128,
    pub backend_timing: crate::backend::ProductionTiming,
}
impl Circuit {
    pub fn compile(self, admission: Admission) -> Result<CompiledCircuit, String> {
        self.attempt.recheck()?;
        let geometry = crate::backend::Geometry::for_trace(&self.trace);
        admission.recheck(&geometry)?;
        let backend = crate::backend::CompiledTrace::new_with_geometry(self.trace, &geometry);
        admission.recheck(&geometry)?;
        Ok(CompiledCircuit {
            backend,
            plan: self.plan,
            geometry,
            admission,
        })
    }
}
impl CompiledCircuit {
    /// Uses the existing backend's actual packed witness and strict proof path.
    pub fn prove(
        &self,
        trust: &TrustedBundle,
        publics: &[u64],
        aggregate: &wire::Aggregate,
    ) -> Result<ProofOutput, String> {
        self.admission.recheck(&self.geometry)?;
        self.plan.validate(trust, publics, aggregate)?;
        let start = std::time::Instant::now();
        let witness = self.backend.populate_witness(|w| {
            self.plan
                .populate_validated(trust, publics, aggregate, w)
                .expect("validated immutable input")
        });
        let population_ns = start.elapsed().as_nanos();
        let (bytes, backend_timing) = self.backend.prove_with_timings(&witness);
        self.admission.recheck(&self.geometry)?;
        Ok(ProofOutput {
            bytes,
            population_ns,
            backend_timing,
        })
    }
    /// Rebuild this object from caller trust on independent reload. Artifact
    /// bytes never choose VK/SRS/n/publics or the proof decoding limit.
    pub fn verify(
        &self,
        trust: &TrustedBundle,
        publics: &[u64],
        bytes: &[u8],
        max_bytes: u64,
    ) -> Result<bool, String> {
        self.admission.recheck(&self.geometry)?;
        self.plan.validate_trust(trust)?;
        trust.publics(publics)?;
        validate_outer_proof(bytes, max_bytes)?;
        let valid = self.backend.verify(bytes, publics);
        self.admission.recheck(&self.geometry)?;
        Ok(valid)
    }
}

/// Match bincode::serialize's fixed-int little-endian tuple encoding exactly.
/// Bound bytes before parsing; reject trailing data and noncanonical reencoding.
pub fn validate_outer_proof(bytes: &[u8], max_bytes: u64) -> Result<(), String> {
    use bincode::Options;
    use flock_core::{pcs::Commitment, proof::R1csProofCircuitMerged};
    if bytes.is_empty() || bytes.len() as u64 > max_bytes {
        return Err("outer proof byte bound".into());
    }
    let options = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(max_bytes)
        .reject_trailing_bytes();
    let decoded: (R1csProofCircuitMerged, Commitment) = options
        .deserialize(bytes)
        .map_err(|e| format!("outer proof encoding: {e}"))?;
    if options.serialize(&decoded).map_err(|e| e.to_string())? != bytes {
        return Err("noncanonical outer proof".into());
    }
    Ok(())
}
pub fn read_outer_proof(reader: impl std::io::Read, max_bytes: u64) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let limit = max_bytes
        .checked_add(1)
        .ok_or("outer proof limit overflow")?;
    let mut bytes = Vec::new();
    reader
        .take(limit)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    validate_outer_proof(&bytes, max_bytes)?;
    Ok(bytes)
}
