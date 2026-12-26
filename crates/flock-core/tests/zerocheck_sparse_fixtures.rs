//! Byte-exact prover-output fixtures for the zerocheck on sparse multi-interval
//! padding specs (the union prove path's boolean run lists).
//!
//! Each case proves a deterministic witness through the shipping
//! `prove_packed_padded_capture_s_hat_v_c_with_grinding` entry point and hashes
//! everything the prover emits: every transcript observation and sampled
//! challenge in order, the proof bytes, the claim, the captured `s_hat_v_c`,
//! and one challenge sampled after the proof (the transcript state the caller
//! continues from). Every case is also compared message by message with the
//! proof of the same witness under the dense spec, which takes the dense
//! route, and verified.
//!
//! A second test proves every case from an empty scratch pool, then again on
//! the recycled buffers of that proof with every slot overwritten by a
//! nonzero poison pattern, so a slot the prover reads before writing changes
//! the digest instead of reading a zero page or a stale equal value.


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::sync::{Mutex, MutexGuard, PoisonError};

use flock_core::{
    challenger::{Challenger, FsChallenger},
    field::{F128, F256},
    r1cs::SparseBinaryMatrix,
    schedule::{Registry, TableClass, TableType},
    scratch,
    union::UnionInstance,
    zerocheck::{
        PaddingRun, PaddingSpec, ZerocheckClaim, ZerocheckGrinding, ZerocheckProof,
        prove_packed_padded_capture_s_hat_v_c_with_grinding, verify_with_grinding,
    },
};

/// Transcript wrapper: forwards every operation to an [`FsChallenger`],
/// hashes each observation and sample in order, and replaces scripted
/// samples (by `sample_f128` call index, or by `sample_f128_vec` call and
/// element) with fixed values so exceptional challenges can be forced.
struct Scripted {
    inner: FsChallenger,
    log: blake3::Hasher,
    n_scalar: usize,
    n_vec: usize,
    scalar_script: Vec<(usize, F128)>,
    vec_script: Vec<(usize, usize, F128)>,
}

impl Scripted {
    fn new(label: &[u8], script: &Script) -> Self {
        Self {
            inner: FsChallenger::new(label),
            log: blake3::Hasher::new(),
            n_scalar: 0,
            n_vec: 0,
            scalar_script: script.scalar.clone(),
            vec_script: script.vec.clone(),
        }
    }

    fn record(&mut self, tag: u8, v: F128) {
        self.log.update(&[tag]);
        self.log.update(&v.lo.to_le_bytes());
        self.log.update(&v.hi.to_le_bytes());
    }
}

impl Challenger for Scripted {
    fn supports_fused_pow_squeeze(&self) -> bool {
        self.inner.supports_fused_pow_squeeze()
    }
    fn observe_label(&mut self, label: &[u8]) {
        self.log.update(b"L");
        self.log.update(&(label.len() as u64).to_le_bytes());
        self.log.update(label);
        self.inner.observe_label(label);
    }
    fn observe_f128(&mut self, value: F128) {
        self.record(b'o', value);
        self.inner.observe_f128(value);
    }
    fn observe_f128_slice(&mut self, values: &[F128]) {
        for &v in values {
            self.record(b's', v);
        }
        self.inner.observe_f128_slice(values);
    }
    fn observe_f256(&mut self, value: F256) {
        self.log.update(b"f256");
        self.inner.observe_f256(value);
    }
    fn observe_bytes(&mut self, bytes: &[u8]) {
        self.log.update(b"B");
        self.log.update(&(bytes.len() as u64).to_le_bytes());
        self.log.update(bytes);
        self.inner.observe_bytes(bytes);
    }
    fn sample_f128(&mut self) -> F128 {
        let mut v = self.inner.sample_f128();
        if let Some(&(_, forced)) = self.scalar_script.iter().find(|(i, _)| *i == self.n_scalar) {
            v = forced;
        }
        self.n_scalar += 1;
        self.record(b'c', v);
        v
    }
    fn sample_f128_vec(&mut self, n: usize) -> Vec<F128> {
        let mut v = self.inner.sample_f128_vec(n);
        for &(call, idx, forced) in &self.vec_script {
            if call == self.n_vec {
                v[idx] = forced;
            }
        }
        self.n_vec += 1;
        for &x in &v {
            self.record(b'v', x);
        }
        v
    }
    fn grind_pow(&mut self, bits: u32) -> u64 {
        let nonce = self.inner.grind_pow(bits);
        self.log.update(&nonce.to_le_bytes());
        nonce
    }
    fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        self.log.update(&nonce.to_le_bytes());
        self.inner.verify_pow(nonce, bits)
    }
    fn grind_pow_and_sample_f128(&mut self, bits: u32) -> (u64, F128) {
        assert!(
            self.scalar_script.is_empty(),
            "scripts run without grinding"
        );
        let (nonce, v) = self.inner.grind_pow_and_sample_f128(bits);
        self.log.update(&nonce.to_le_bytes());
        self.record(b'c', v);
        (nonce, v)
    }
    fn verify_pow_and_sample_f128(&mut self, nonce: u64, bits: u32) -> Option<F128> {
        let v = self.inner.verify_pow_and_sample_f128(nonce, bits)?;
        self.log.update(&nonce.to_le_bytes());
        self.record(b'c', v);
        Some(v)
    }
    fn grind_pow_and_sample_f128_vec(&mut self, bits: u32, n: usize) -> (u64, Vec<F128>) {
        assert!(self.vec_script.is_empty(), "scripts run without grinding");
        let (nonce, v) = self.inner.grind_pow_and_sample_f128_vec(bits, n);
        self.log.update(&nonce.to_le_bytes());
        for &x in &v {
            self.record(b'v', x);
        }
        (nonce, v)
    }
    fn verify_pow_and_sample_f128_vec(
        &mut self,
        nonce: u64,
        bits: u32,
        n: usize,
    ) -> Option<Vec<F128>> {
        let v = self.inner.verify_pow_and_sample_f128_vec(nonce, bits, n)?;
        self.log.update(&nonce.to_le_bytes());
        for &x in &v {
            self.record(b'v', x);
        }
        Some(v)
    }
    fn fork_from_seed(&self, seed: [F128; 2], label: &'static [u8]) -> Self {
        Self {
            inner: self.inner.fork_from_seed(seed, label),
            log: blake3::Hasher::new(),
            n_scalar: 0,
            n_vec: 0,
            scalar_script: Vec::new(),
            vec_script: Vec::new(),
        }
    }
}

/// Forced challenges. Without grinding the prover's samples are, in order:
/// vector 0 = `r[0..K_SKIP]`, vector 1 = the outer eq weights; scalar 0 = the
/// skip point `z`, scalar `1 + j` = the `j`-th multilinear round challenge.
#[derive(Clone, Default)]
struct Script {
    scalar: Vec<(usize, F128)>,
    vec: Vec<(usize, usize, F128)>,
}

fn put(out: &mut Vec<u8>, v: F128) {
    out.extend_from_slice(&v.lo.to_le_bytes());
    out.extend_from_slice(&v.hi.to_le_bytes());
}

fn proof_bytes(p: &ZerocheckProof) -> Vec<u8> {
    let mut out = Vec::new();
    for list in [&p.round1_ab, &p.round1_c] {
        out.extend_from_slice(&(list.len() as u64).to_le_bytes());
        list.iter().for_each(|&v| put(&mut out, v));
    }
    out.extend_from_slice(&(p.multilinear_rounds.len() as u64).to_le_bytes());
    for &(g1, ginf) in &p.multilinear_rounds {
        put(&mut out, g1);
        put(&mut out, ginf);
    }
    put(&mut out, p.final_a_eval);
    put(&mut out, p.final_b_eval);
    put(&mut out, p.final_c_eval);
    out.extend_from_slice(&(p.grinding_nonces.len() as u64).to_le_bytes());
    for n in &p.grinding_nonces {
        out.extend_from_slice(&n.to_le_bytes());
    }
    out
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Honest witness: random `a`, `b` on the declared useful bits, zero
/// elsewhere, `c = a·b`.
fn witness(m: usize, spec: &PaddingSpec, seed: u64) -> [Vec<u8>; 3] {
    let n_bytes = (1usize << m) / 8;
    let (mut a, mut b) = (vec![0u8; n_bytes], vec![0u8; n_bytes]);
    let mut s = seed;
    for (lo, hi) in spec.useful_intervals() {
        for bit in lo..hi {
            let r = splitmix(&mut s);
            a[bit / 8] |= ((r & 1) as u8) << (bit % 8);
            b[bit / 8] |= (((r >> 1) & 1) as u8) << (bit % 8);
        }
    }
    let c = a.iter().zip(&b).map(|(x, y)| x & y).collect();
    [a, b, c]
}

/// The sparse-spec proof of a case and its fixture digest.
struct SparseProof {
    proof: ZerocheckProof,
    claim: ZerocheckClaim,
    after: F128,
    digest: String,
}

fn prove_sparse(
    label: &str,
    m: usize,
    spec: &PaddingSpec,
    witness: &[Vec<u8>; 3],
    grinding: ZerocheckGrinding,
    script: &Script,
) -> SparseProof {
    assert!(
        spec.as_single_run().is_none(),
        "{label}: multi-run spec required"
    );
    let [a, b, c] = witness;
    let mut ch = Scripted::new(label.as_bytes(), script);
    let (proof, claim, s_hat_v_c) =
        prove_packed_padded_capture_s_hat_v_c_with_grinding(a, b, c, m, spec, grinding, &mut ch);
    let after = ch.sample_f128();

    let mut h = ch.log.clone();
    h.update(&proof_bytes(&proof));
    h.update(format!("{claim:?}").as_bytes());
    for &v in &s_hat_v_c {
        h.update(&v.lo.to_le_bytes());
        h.update(&v.hi.to_le_bytes());
    }
    h.update(&after.lo.to_le_bytes());
    h.update(&after.hi.to_le_bytes());
    SparseProof {
        proof,
        claim,
        after,
        digest: h.finalize().to_hex().to_string(),
    }
}

fn run(
    label: &str,
    m: usize,
    spec: &PaddingSpec,
    seed: u64,
    grinding: ZerocheckGrinding,
    script: &Script,
) -> String {
    let witness = witness(m, spec, seed);
    let [a, b, c] = &witness;
    let domain = label.as_bytes();
    let SparseProof {
        proof,
        claim,
        after,
        digest,
    } = prove_sparse(label, m, spec, &witness, grinding, script);

    // Message-by-message against the dense-spec proof of the same witness.
    let mut ch_dense = Scripted::new(domain, script);
    let (dense, dense_claim, _) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
        a,
        b,
        c,
        m,
        &PaddingSpec::dense(m),
        grinding,
        &mut ch_dense,
    );
    assert_eq!(proof.round1_ab, dense.round1_ab, "{label}: round-1 AB");
    assert_eq!(proof.round1_c, dense.round1_c, "{label}: round-1 C");
    assert_eq!(
        proof.multilinear_rounds.len(),
        dense.multilinear_rounds.len()
    );
    for (j, (s, d)) in proof
        .multilinear_rounds
        .iter()
        .zip(&dense.multilinear_rounds)
        .enumerate()
    {
        assert_eq!(s, d, "{label}: multilinear round {j}");
    }
    assert_eq!(proof, dense, "{label}: proof");
    assert_eq!(claim, dense_claim, "{label}: claim");
    assert_eq!(after, ch_dense.sample_f128(), "{label}: transcript state");

    // Positive verifier twin under the same transcript script. Forced
    // challenges can land on interpolation nodes, so only the unscripted
    // cases require acceptance; the scripted ones report the verdict.
    let mut ch_verify = Scripted::new(domain, script);
    let verdict = verify_with_grinding(m, &proof, grinding, &mut ch_verify);
    if script.scalar.is_empty() && script.vec.is_empty() {
        let verified = verdict.unwrap_or_else(|e| panic!("{label}: honest proof rejected: {e:?}"));
        assert_eq!(verified.z, claim.z, "{label}: verifier z");
        assert_eq!(verified.mlv_challenges, claim.mlv_challenges, "{label}");
    } else {
        println!("{label}: verifier accepts = {}", verdict.is_ok());
    }
    digest
}

fn r(k_log: usize, useful_bits_per_block: usize, n_blocks: usize) -> PaddingRun {
    PaddingRun {
        k_log,
        useful_bits_per_block,
        n_blocks,
    }
}

/// Live pair intervals (128-bit pairs) starting and ending on both parities,
/// single-pair and single-row intervals, dense stretches, fragmented blocks
/// and long dead gaps.
fn crafted_boundaries() -> PaddingSpec {
    PaddingSpec::from_runs(vec![
        r(7, 128, 3),    // pairs [0, 3): ends odd
        r(7, 0, 2),      // dead pairs 3, 4
        r(7, 100, 5),    // pairs [5, 10): starts odd
        r(10, 1, 7),     // one live row per 8 pairs from pair 10
        r(7, 0, 1),      // shift the next blocks to an odd pair
        r(9, 200, 6),    // two live pairs per 4, starting odd
        r(8, 129, 9),    // contiguous stretch built from 2-pair blocks
        r(11, 2048, 40), // dense 640-pair stretch
        r(7, 64, 1),     // one pair, low row only
        r(12, 300, 50),  // 3 live pairs per 32
        r(7, 0, 1501),   // long dead gap
        r(7, 65, 1),     // one pair after the gap
    ])
}

/// Single 64-bit rows at both row parities and single pairs at both pair
/// parities, separated by gaps of every small size.
fn crafted_single_rows() -> PaddingSpec {
    let mut runs = Vec::new();
    for gap in 0..24usize {
        runs.push(r(6, 0, gap % 5 + (gap & 1)));
        runs.push(r(6, 1 + gap, 1));
        runs.push(r(7, 0, gap % 3));
        runs.push(r(7, 64 + gap, 1));
    }
    runs.push(r(13, 8192, 3));
    runs.push(r(6, 7, 1));
    PaddingSpec::from_runs(runs)
}

/// Deterministic random run list filling at most `fill` of `2^m` bits.
fn random_spec(m: usize, seed: u64, fill: f64) -> PaddingSpec {
    let mut s = seed;
    let mut runs = Vec::new();
    let budget = ((1usize << m) as f64 * fill) as usize;
    let mut used = 0usize;
    for _ in 0..400 {
        let k_log = 6 + (splitmix(&mut s) % 7) as usize;
        let n_blocks = 1 + (splitmix(&mut s) % 6) as usize;
        let useful = match splitmix(&mut s) % 4 {
            0 => 0,
            1 => 1usize << k_log,
            _ => (splitmix(&mut s) as usize) % ((1usize << k_log) + 1),
        };
        if used + (n_blocks << k_log) <= budget {
            used += n_blocks << k_log;
            runs.push(r(k_log, useful, n_blocks));
        }
    }
    assert!(runs.len() >= 2, "random spec needs several runs");
    PaddingSpec::from_runs(runs)
}

/// A boolean union with the BN254 SnarkPack table shapes (widths, useful
/// bits, row proportions of the N = 65,536 geometry) at capacity 8.
fn bn254_shaped_union_spec() -> (usize, PaddingSpec) {
    // (width, useful_bits, rows at N = 65,536 with capacity 2^19)
    const TABLES: [(usize, usize, usize); 20] = [
        (262144, 262141, 470483),
        (131072, 96216, 131372),
        (131072, 96624, 118930),
        (65536, 65313, 290498),
        (16384, 11484, 160),
        (16384, 16001, 520945),
        (16384, 16161, 417483),
        (16384, 11707, 53666),
        (4096, 3871, 131260),
        (1024, 513, 384),
        (1024, 897, 295163),
        (1024, 769, 65573),
        (1024, 769, 2078),
        (1024, 513, 286991),
        (1024, 891, 50612),
        (1024, 513, 38445),
        (512, 321, 9541),
        (512, 449, 344912),
        (512, 321, 16705),
        (512, 512, 76999),
    ];
    let nu = 3usize;
    let stub = || SparseBinaryMatrix::new(0, 0, Vec::new());
    let types = TABLES
        .iter()
        .map(|&(width, useful_bits, _)| TableType {
            k_log: width.ilog2() as usize,
            useful_bits,
            a_0: stub(),
            b_0: stub(),
            c_0: stub(),
            const_pin: None,
            class: TableClass::Boolean,
            io_schema: Vec::new(),
        })
        .collect();
    let reg = Registry::new(types, nu);
    let counts = TABLES
        .iter()
        .map(|&(_, _, rows)| (rows << nu).div_ceil(1 << 19))
        .collect();
    let union = UnionInstance::new(&reg, counts);
    (union.m_bool(), union.boolean_padding_spec())
}

/// Digests captured from the sparse round-2 implementation before its state
/// representation changed.
const FIXTURES: &[(&str, &str)] = &[
    (
        "boundaries-m20-grind",
        "ec1310fbd99e30d5b289ce50fadc6259ef71df6f35495e57e954d2ff5fa01c46",
    ),
    (
        "boundaries-m20",
        "6cb8986b7bec5ec1d55f3eb9a9837ff441c3348c008e2dca655833f2ff040b96",
    ),
    (
        "single-rows-m18-grind",
        "7e2aa56adb720491f55118f55582455fd028d199782b119d78f8b367d71aeb9e",
    ),
    (
        "random-a-m20-grind",
        "b370e20e29929546cccdbee72cce6e88dbb4500c15bcd82e9977372d239760b0",
    ),
    (
        "random-b-m18",
        "6d7b9c734f86dbcb98a3ee950fa67217da4603bb57aa3924c685cd923ce17ecb",
    ),
    (
        "random-c-m13-grind",
        "100379a7af06b30015fe84eeb1a31a47a4c857c78b417d56e1885ad422d37474",
    ),
    (
        "random-d-m16",
        "1df241ffd8c0aa85792884f76ea590ccd412452b3dd6ec5d81824ffeb5be0011",
    ),
    (
        "z0-rho1-0-rho2-1-rho3-0",
        "dec68f77b6221198be02d9dc63f23e8084e2620a9491aef72627823fe9dec1bf",
    ),
    (
        "z1-rho1-1-rho2-0-outer0-0-outer1-1",
        "7a0428d94ce009eb3c4a85ce596ede5a2f5ace816014c093220e6615c8ba5b83",
    ),
    (
        "rho1-1-rho2-1-rho3-1-rho4-0",
        "1a23f42ed8ce2058744e2477d557e05d4e5fa0eb1e375bbc33fba7ebfde98b94",
    ),
    (
        "single-rows-rho1-0-rho2-0",
        "f4ad50a62add9094008a966cb17249cd7b915e0189aec797f70d7171208e39a6",
    ),
    (
        "bn254-shape-cap8-grind",
        "731f471e135d23bdf9c94e9e4d6e75d878d3a770ce752ac3c1e45bd926007e6d",
    ),
];

type Case = (&'static str, usize, PaddingSpec, ZerocheckGrinding, Script);

fn cases() -> Vec<Case> {
    let grind = ZerocheckGrinding::per_challenge_128();
    let none = ZerocheckGrinding::disabled();
    let plain = Script::default();
    let script = |scalar: &[(usize, F128)], vec: &[(usize, usize, F128)]| Script {
        scalar: scalar.to_vec(),
        vec: vec.to_vec(),
    };
    let (zero, one) = (F128::ZERO, F128::ONE);
    let (bn_m, bn_spec) = bn254_shaped_union_spec();

    let cases: Vec<Case> = vec![
        (
            "boundaries-m20-grind",
            20,
            crafted_boundaries(),
            grind,
            plain.clone(),
        ),
        (
            "boundaries-m20",
            20,
            crafted_boundaries(),
            none,
            plain.clone(),
        ),
        (
            "single-rows-m18-grind",
            18,
            crafted_single_rows(),
            grind,
            plain.clone(),
        ),
        (
            "random-a-m20-grind",
            20,
            random_spec(20, 11, 0.45),
            grind,
            plain.clone(),
        ),
        (
            "random-b-m18",
            18,
            random_spec(18, 12, 0.6),
            none,
            plain.clone(),
        ),
        (
            "random-c-m13-grind",
            13,
            random_spec(13, 13, 0.4),
            grind,
            plain.clone(),
        ),
        (
            "random-d-m16",
            16,
            random_spec(16, 14, 0.9),
            none,
            plain.clone(),
        ),
        (
            "z0-rho1-0-rho2-1-rho3-0",
            20,
            crafted_boundaries(),
            none,
            script(&[(0, zero), (1, zero), (2, one), (3, zero)], &[]),
        ),
        (
            "z1-rho1-1-rho2-0-outer0-0-outer1-1",
            20,
            crafted_boundaries(),
            none,
            script(
                &[(0, one), (1, one), (2, zero)],
                &[(1, 0, zero), (1, 1, one)],
            ),
        ),
        (
            "rho1-1-rho2-1-rho3-1-rho4-0",
            20,
            random_spec(20, 15, 0.5),
            none,
            script(&[(1, one), (2, one), (3, one), (4, zero)], &[]),
        ),
        (
            "single-rows-rho1-0-rho2-0",
            18,
            crafted_single_rows(),
            none,
            script(&[(1, zero), (2, zero)], &[]),
        ),
        (
            "bn254-shape-cap8-grind",
            bn_m,
            bn_spec,
            grind,
            plain.clone(),
        ),
    ];
    assert_eq!(cases.len(), FIXTURES.len());
    for ((name, ..), (fx_name, _)) in cases.iter().zip(FIXTURES) {
        assert_eq!(name, fx_name);
    }
    cases
}

fn case_seed(name: &str) -> u64 {
    blake3::hash(name.as_bytes()).as_bytes()[0] as u64 + 1
}

/// The scratch pools are process-global: tests that run proves hold this so
/// one test's pool custody (poisoning, counting) never sees another's
/// buffers.
fn scratch_custody() -> MutexGuard<'static, ()> {
    static CUSTODY: Mutex<()> = Mutex::new(());
    CUSTODY.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn sparse_zerocheck_prover_output_matches_fixtures() {
    let _custody = scratch_custody();
    let mut mismatches = Vec::new();
    for ((name, m, spec, grinding, sc), &(_, fx)) in cases().iter().zip(FIXTURES) {
        let got = run(name, *m, spec, case_seed(name), *grinding, sc);
        println!("fixture {name} m={m} digest={got}");
        if got != fx {
            mismatches.push(format!("(\"{name}\", \"{got}\"),"));
        }
    }
    assert!(
        mismatches.is_empty(),
        "prover output differs from the fixtures:\n{}",
        mismatches.join("\n")
    );
}

/// Fill for recycled scratch: nonzero in both limbs, so a slot read before
/// it is written is neither an honest zero nor a value a previous proof of
/// the same witness left behind.
const POISON: F128 = F128::new(0xA5A5_5A5A_DEAD_BEEF, 0x0F1E_2D3C_4B5A_6978);
const POISON_BYTE: u8 = 0xA5;

/// Every buffer in the `F128` and byte scratch pools, taken out whole
/// (`take(0)` hands out the smallest pooled buffer; an empty pool gives a
/// zero-capacity vector).
fn drain_pools() -> (Vec<Vec<F128>>, Vec<Vec<u8>>) {
    let mut words = Vec::new();
    loop {
        let v = scratch::take_f128(0);
        if v.capacity() == 0 {
            break;
        }
        words.push(v);
    }
    let mut bytes = Vec::new();
    loop {
        let v = scratch::take_u8(0);
        if v.capacity() == 0 {
            break;
        }
        bytes.push(v);
    }
    (words, bytes)
}

/// Address and capacity of every buffer [`poison_pools`] filled.
struct Poisoned {
    words: Vec<(usize, usize)>,
    bytes: Vec<(usize, usize)>,
}

/// Overwrite the whole capacity of every pooled buffer with poison and give
/// it back, so the next proof's `take_f128`/`take_u8` calls are served
/// poisoned recycled memory.
fn poison_pools() -> Poisoned {
    let (words, bytes) = drain_pools();
    let mut ids = Poisoned {
        words: Vec::new(),
        bytes: Vec::new(),
    };
    for mut v in words {
        v.resize(v.capacity(), POISON);
        ids.words.push((v.as_ptr() as usize, v.capacity()));
        scratch::give_f128(v);
    }
    for mut v in bytes {
        v.resize(v.capacity(), POISON_BYTE);
        ids.bytes.push((v.as_ptr() as usize, v.capacity()));
        scratch::give_u8(v);
    }
    ids
}

/// Custody of one pool after a proof over poisoned pools: `written` counts
/// poisoned buffers the proof took and wrote into (back in the pool, poison
/// overwritten), `fresh` counts pooled buffers that were not poisoned, i.e.
/// fresh allocations after a pool miss.
#[derive(Debug)]
struct Served {
    written: usize,
    fresh: usize,
}

fn served<T: Copy + PartialEq>(
    pooled: Vec<Vec<T>>,
    poisoned: &[(usize, usize)],
    fill: T,
) -> Served {
    let mut out = Served {
        written: 0,
        fresh: 0,
    };
    for mut v in pooled {
        if !poisoned.contains(&(v.as_ptr() as usize, v.capacity())) {
            out.fresh += 1;
            continue;
        }
        // SAFETY: a poisoned buffer had its whole capacity initialized by the
        // poison fill, and the prover only stores initialized values.
        unsafe { v.set_len(v.capacity()) };
        if v.iter().any(|&x| x != fill) {
            out.written += 1;
        }
    }
    out
}

#[test]
fn sparse_zerocheck_prover_output_matches_fixtures_on_poisoned_scratch() {
    let _custody = scratch_custody();
    let mut mismatches = Vec::new();
    for ((name, m, spec, grinding, sc), &(_, fx)) in cases().iter().zip(FIXTURES) {
        let witness = witness(*m, spec, case_seed(name));
        // The first proof starts from an empty pool and leaves exactly the
        // buffers it used there; all of them are then poisoned.
        scratch::clear();
        let cold = prove_sparse(name, *m, spec, &witness, *grinding, sc);
        let poisoned = poison_pools();
        let recycled = prove_sparse(name, *m, spec, &witness, *grinding, sc);
        let (words, bytes) = drain_pools();
        let words = served(words, &poisoned.words, POISON);
        let bytes = served(bytes, &poisoned.bytes, POISON_BYTE);
        println!(
            "poisoned {name} m={m} poisoned={}+{} written={}+{} fresh={}+{} digest={}",
            poisoned.words.len(),
            poisoned.bytes.len(),
            words.written,
            bytes.written,
            words.fresh,
            bytes.fresh,
            recycled.digest
        );
        // Every take of the recycled proof was served a poisoned buffer:
        // none missed the pool, the streaming R2->4 path allocates no
        // byte-pool deltas, and all simultaneously live `F128` buffers
        // (quarter-level a, b and tail ping-pong / dense-expansion buffers)
        // were served poisoned and overwritten.
        assert_eq!(
            (words.fresh, bytes.fresh),
            (0, 0),
            "{name}: a take missed the poisoned pool"
        );
        assert_eq!(
            (poisoned.bytes.len(), bytes.written),
            (0, 0),
            "{name}: streaming R2->4 must not take byte-pool scratch"
        );
        assert!(words.written >= 4, "{name}: {words:?}");

        for (j, (p, c)) in recycled
            .proof
            .multilinear_rounds
            .iter()
            .zip(&cold.proof.multilinear_rounds)
            .enumerate()
        {
            assert_eq!(p, c, "{name}: multilinear round {j} on poisoned scratch");
        }
        assert_eq!(
            recycled.proof, cold.proof,
            "{name}: proof on poisoned scratch"
        );
        assert_eq!(
            recycled.claim, cold.claim,
            "{name}: claim on poisoned scratch"
        );
        assert_eq!(recycled.after, cold.after, "{name}: transcript state");
        for (label, got) in [("cold", &cold.digest), ("poisoned", &recycled.digest)] {
            if got != fx {
                mismatches.push(format!("{label} (\"{name}\", \"{got}\"),"));
            }
        }
    }
    scratch::clear();
    assert!(
        mismatches.is_empty(),
        "prover output differs from the fixtures:\n{}",
        mismatches.join("\n")
    );
}
