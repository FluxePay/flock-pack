//! Independent test oracle: explicit byte records, BigUint reduction, Ark 0.5 equations.
use crate::{groth16::VerificationKey, snarkpack::wire::Aggregate};
use ark_bn254::{Bn254, Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, PrimeField};
use num_bigint::BigUint;

pub fn le(w: &[u64]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn rec(tag: u64, p: &[u8]) -> Vec<u8> {
    assert_eq!(p.len() % 8, 0);
    [le(&[tag, (p.len() / 8) as u64]), p.to_vec()].concat()
}
pub fn label(s: &[u8]) -> Vec<u8> {
    let mut p = le(&[s.len() as u64]);
    p.extend(s);
    while p.len() % 8 != 0 {
        p.push(0);
    }
    rec(8, &p)
}
pub fn seq(items: &[Vec<u8>]) -> Vec<u8> {
    rec(9, &[le(&[items.len() as u64]), items.concat()].concat())
}
pub fn preimage(label_value: &[u8], items: &[Vec<u8>]) -> Vec<u8> {
    [
        label(b"flock-bn254-snarkpack"),
        label(label_value),
        seq(items),
    ]
    .concat()
}
pub fn hash(label: &[u8], items: &[Vec<u8>], n: usize) -> Vec<u8> {
    let mut out = vec![0; n];
    blake3::Hasher::new()
        .update(&preimage(label, items))
        .finalize_xof()
        .fill(&mut out);
    out
}
pub fn reduce(b: &[u8]) -> [u64; 4] {
    let modulus: BigUint =
        b"21888242871839275222246405745257275088548364400416034343698204186575808495617"
            .as_slice()
            .iter()
            .fold(BigUint::ZERO, |a, c| a * 10u32 + u32::from(c - b'0'));
    let mut a = BigUint::from_bytes_le(b) % modulus;
    if a == BigUint::ZERO {
        a = BigUint::from(1u32);
    }
    let mut words = a.to_u64_digits();
    words.resize(4, 0);
    words.try_into().unwrap()
}
pub fn fr(w: [u64; 4]) -> Fr {
    Fr::from_bigint(ark_ff::BigInt(w)).unwrap()
}
pub fn g1(w: [u64; 9]) -> G1Affine {
    if w[0] == 1 {
        G1Affine::identity()
    } else {
        G1Affine::new_unchecked(fq(&w[1..5]), fq(&w[5..9]))
    }
}
pub fn g2(w: [u64; 17]) -> G2Affine {
    if w[0] == 1 {
        G2Affine::identity()
    } else {
        G2Affine::new_unchecked(fq2(&w[1..9]), fq2(&w[9..17]))
    }
}
fn fq(w: &[u64]) -> Fq {
    Fq::from_bigint(ark_ff::BigInt(w.try_into().unwrap())).unwrap()
}
fn fq2(w: &[u64]) -> Fq2 {
    Fq2::new(fq(&w[..4]), fq(&w[4..]))
}
pub fn gt(w: [u64; 48]) -> Fq12 {
    let a = |i| fq2(&w[i..i + 8]);
    Fq12::new(Fq6::new(a(0), a(8), a(16)), Fq6::new(a(24), a(32), a(40)))
}
pub fn gt_words(v: Fq12) -> Vec<u64> {
    [
        v.c0.c0.c0, v.c0.c0.c1, v.c0.c1.c0, v.c0.c1.c1, v.c0.c2.c0, v.c0.c2.c1, v.c1.c0.c0,
        v.c1.c0.c1, v.c1.c1.c0, v.c1.c1.c1, v.c1.c2.c0, v.c1.c2.c1,
    ]
    .iter()
    .flat_map(|v| v.into_bigint().0)
    .collect()
}
pub fn pg1(p: G1Affine) -> Vec<u8> {
    let mut w = vec![u64::from(p.infinity)];
    if p.infinity {
        w.resize(9, 0);
    } else {
        w.extend(p.x.into_bigint().0);
        w.extend(p.y.into_bigint().0);
    }
    rec(4, &le(&w))
}
pub fn pg2(p: G2Affine) -> Vec<u8> {
    let mut w = vec![u64::from(p.infinity)];
    if p.infinity {
        w.resize(17, 0);
    } else {
        for f in [p.x.c0, p.x.c1, p.y.c0, p.y.c1] {
            w.extend(f.into_bigint().0);
        }
    }
    rec(5, &le(&w))
}
pub fn g104(p: ark04_bn254::G1Affine) -> G1Affine {
    use ark04_ff::PrimeField as P04;
    if p.infinity {
        G1Affine::identity()
    } else {
        G1Affine::new_unchecked(fq(&p.x.into_bigint().0), fq(&p.y.into_bigint().0))
    }
}
pub fn g204(p: ark04_bn254::G2Affine) -> G2Affine {
    use ark04_ff::PrimeField as P04;
    let f = |v: ark04_bn254::Fq| fq(&v.into_bigint().0);
    if p.infinity {
        G2Affine::identity()
    } else {
        G2Affine::new_unchecked(
            Fq2::new(f(p.x.c0), f(p.x.c1)),
            Fq2::new(f(p.y.c0), f(p.y.c1)),
        )
    }
}
pub fn srs(s: &snarkpack_native::srs::GenericSRS<ark04_bn254::Bn254>, capacity: usize) -> Vec<u8> {
    rec(
        16,
        &[
            label(b"BN254"),
            rec(15, &le(&crate::BASE_MODULUS)),
            rec(15, &le(&crate::SCALAR_MODULUS)),
            rec(1, &le(&[capacity as u64])),
            seq(&s
                .g_alpha_powers
                .iter()
                .map(|&p| pg1(g104(p)))
                .collect::<Vec<_>>()),
            seq(&s
                .h_alpha_powers
                .iter()
                .map(|&p| pg2(g204(p)))
                .collect::<Vec<_>>()),
            seq(&s
                .g_beta_powers
                .iter()
                .map(|&p| pg1(g104(p)))
                .collect::<Vec<_>>()),
            seq(&s
                .h_beta_powers
                .iter()
                .map(|&p| pg2(g204(p)))
                .collect::<Vec<_>>()),
        ]
        .concat(),
    )
}
pub fn statement(
    v: &VerificationKey,
    s: &snarkpack_native::srs::GenericSRS<ark04_bn254::Bn254>,
    n: usize,
    p: &[u64],
) -> Vec<u8> {
    let capacity = s.g_alpha_powers.len() / 2;
    let l = v.k.len() - 1;
    let mut vk_items = vec![
        rec(1, &le(&[l as u64])),
        pg1(v.alpha),
        pg2(v.beta),
        pg2(v.gamma),
        pg2(v.delta),
    ];
    for &ic in &v.k {
        vk_items.push(pg1(ic));
    }
    let vk = rec(10, &vk_items.concat());
    let trust = rec(
        11,
        &[
            rec(1, &le(&[capacity as u64])),
            rec(1, &le(&[n as u64])),
            rec(7, &hash(b"srs", &[self::srs(s, capacity)], 32)),
            pg1(g104(s.g_alpha_powers[0])),
            pg2(g204(s.h_alpha_powers[0])),
            pg1(g104(s.g_alpha_powers[1])),
            pg1(g104(s.g_beta_powers[1])),
            pg2(g204(s.h_alpha_powers[1])),
            pg2(g204(s.h_beta_powers[1])),
        ]
        .concat(),
    );
    rec(
        12,
        &[
            label(b"BN254"),
            rec(15, &le(&crate::BASE_MODULUS)),
            rec(15, &le(&crate::SCALAR_MODULUS)),
            vk,
            trust,
            seq(&p
                .chunks_exact(4)
                .map(|p| rec(2, &le(p)))
                .collect::<Vec<_>>()),
        ]
        .concat(),
    )
}
pub struct Oracle {
    pub state: Vec<u8>,
    pub pending: Vec<Vec<u8>>,
    pub vectors: Vec<serde_json::Value>,
}
impl Oracle {
    pub fn new(statement: Vec<u8>) -> Self {
        Self {
            state: hash(b"hcom", &[statement], 32),
            pending: vec![],
            vectors: vec![],
        }
    }
    pub fn append(&mut self, l: &[u8], v: Vec<u8>) {
        self.pending.push(seq(&[label(l), v]));
    }
    pub fn challenge(&mut self, l: &[u8]) -> Fr {
        let items = [rec(7, &self.state), seq(&self.pending)];
        let input = preimage(l, &items);
        let b = hash(l, &items, 64);
        let w = reduce(&b);
        let a = fr(w);
        self.vectors.push(serde_json::json!({"label":std::str::from_utf8(l).unwrap(),"preimage":input,"xof":b,"scalar":w,"inverse":a.inverse().unwrap().into_bigint().0,"state_before":self.state,"pending_count":self.pending.len()}));
        self.state = b[..32].to_vec();
        self.pending.clear();
        a
    }
}
pub fn schedule(o: &mut Oracle, p: &Aggregate) -> Vec<Fr> {
    let pair = |a: &[u64], b: &[u64]| seq(&[rec(6, &le(a)), rec(6, &le(b))]);
    o.append(b"AB-commitment", pair(&p.d1.words(), &p.d2.words()));
    o.append(b"C-commitment", pair(&p.t1.words(), &p.t2.words()));
    let rho = o.challenge(b"r-random-fiatshamir");
    o.append(b"inner-product-ab", rec(6, &le(&p.z.words())));
    o.append(b"comm-c", rec(4, &le(&p.q.words())));
    let seed = o.challenge(b"first-challenge");
    let mut previous = seed;
    let mut x = vec![];
    for r in &p.rounds {
        o.append(b"c_inv", rec(2, &le(&previous.into_bigint().0)));
        o.append(b"zab_l", rec(6, &le(&r.zl.words())));
        o.append(b"zab_r", rec(6, &le(&r.zr.words())));
        o.append(b"zc_l", rec(4, &le(&r.ql.words())));
        o.append(b"zc_r", rec(4, &le(&r.qr.words())));
        o.append(b"tab_l", pair(&r.d1l.words(), &r.d2l.words()));
        o.append(b"tab_r", pair(&r.d1r.words(), &r.d2r.words()));
        o.append(b"tuc_l", pair(&r.t1l.words(), &r.t2l.words()));
        o.append(b"tuc_r", pair(&r.t1r.words(), &r.t2r.words()));
        previous = o.challenge(b"challenge_i");
        x.push(previous);
    }
    o.append(
        b"c_inv",
        rec(2, &le(&previous.inverse().unwrap().into_bigint().0)),
    );
    let finals = |o: &mut Oracle| {
        o.append(b"final-a", rec(4, &le(&p.a.words())));
        o.append(b"final-b", rec(5, &le(&p.b.words())));
        o.append(b"final-c", rec(4, &le(&p.c.words())));
    };
    finals(o);
    let link = o.challenge(b"gipa-extra-link");
    o.append(b"kzg-challenge", rec(2, &le(&link.into_bigint().0)));
    o.append(b"vkey0", rec(5, &le(&p.v1.words())));
    o.append(b"vkey1", rec(5, &le(&p.v2.words())));
    o.append(b"wkey0", rec(4, &le(&p.w1.words())));
    o.append(b"wkey1", rec(4, &le(&p.w2.words())));
    finals(o);
    let z = o.challenge(b"z-challenge");
    [vec![rho, seed], x, vec![link, z]].concat()
}
pub fn exact(
    v: &VerificationKey,
    s: &snarkpack_native::srs::GenericSRS<ark04_bn254::Bn254>,
    p: &Aggregate,
    publics: &[u64],
    coins: &[Fr],
) -> serde_json::Value {
    let k = p.rounds.len();
    let rho = coins[0];
    let z = coins[k + 3];
    let xs = &coins[2..2 + k];
    let poly = |inverse: bool, shift: Fr| {
        let mut a = vec![Fr::ONE];
        for (j, x) in xs.iter().enumerate() {
            let m = 1 << (k - 1 - j);
            let q = if inverse { x.inverse().unwrap() } else { *x };
            let mut b = vec![Fr::ZERO; a.len() + m];
            for (i, c) in a.iter().enumerate() {
                b[i] += c;
                b[i + m] += *c * q * shift.pow([m as u64]);
            }
            a = b;
        }
        a
    };
    let fv = poly(false, Fr::ONE);
    let mut fw = vec![Fr::ZERO; p.n];
    fw.extend(poly(true, rho.inverse().unwrap()));
    let eval = |a: &[Fr], t: Fr| a.iter().rev().fold(Fr::ZERO, |a, c| a * t + c);
    let fz = eval(&fv, z);
    let wz = eval(&fw, z);
    let ar = eval(&fv, rho);
    let mut acc = [
        gt(p.z.words()),
        gt(p.d1.words()),
        gt(p.d2.words()),
        gt(p.t1.words()),
        gt(p.t2.words()),
    ];
    let mut q = g1(p.q.words()).into_group();
    let mut gt_folds = vec![acc.iter().copied().map(gt_words).collect::<Vec<_>>()];
    let mut q_folds = vec![pg1(q.into_affine())];
    for (r, x) in p.rounds.iter().zip(xs) {
        let c = x.inverse().unwrap();
        for (a, (l, r)) in acc.iter_mut().zip([
            (r.zl, r.zr),
            (r.d1l, r.d1r),
            (r.d2l, r.d2r),
            (r.t1l, r.t1r),
            (r.t2l, r.t2r),
        ]) {
            *a *= gt(l.words()).pow(c.into_bigint()) * gt(r.words()).pow(x.into_bigint());
        }
        q += g1(r.ql.words()) * c + g1(r.qr.words()) * x;
        gt_folds.push(acc.iter().copied().map(gt_words).collect::<Vec<_>>());
        q_folds.push(pg1(q.into_affine()));
    }
    let l = v.k.len() - 1;
    assert_eq!(publics.len(), 4 * p.n * l);
    let mut sum = Fr::ZERO;
    let mut power = Fr::ONE;
    for _ in 0..p.n {
        sum += power;
        power *= rho;
    }
    let mut us = vec![Fr::ZERO; l];
    for j in 0..l {
        let mut power = Fr::ONE;
        for i in 0..p.n {
            let start = 4 * (i * l + j);
            us[j] += fr(publics[start..start + 4].try_into().unwrap()) * power;
            power *= rho;
        }
    }
    let mut input_point = v.k[0] * sum;
    for (&ic, &u_j) in v.k[1..].iter().zip(&us) {
        input_point += ic * u_j;
    }
    let pairing = |a: G1Affine, b: G2Affine| Bn254::pairing(a, b).0;
    let g = g104(s.g_alpha_powers[0]);
    let h = g204(s.h_alpha_powers[0]);
    let a = g1(p.a.words());
    let b = g2(p.b.words());
    let c = g1(p.c.words());
    let mut residual = vec![
        pairing((v.alpha * sum).into_affine(), v.beta)
            * pairing(input_point.into_affine(), v.gamma)
            * pairing(g1(p.q.words()), v.delta)
            / gt(p.z.words()),
    ];
    for (key, opening, ga) in [
        (p.v1, p.pi_v1, s.g_alpha_powers[1]),
        (p.v2, p.pi_v2, s.g_beta_powers[1]),
    ] {
        residual.push(
            pairing(-g, (g2(key.words()) - h * fz).into_affine())
                * pairing((g104(ga) - g * z).into_affine(), g2(opening.words())),
        );
    }
    for (key, opening, ha) in [
        (p.w1, p.pi_w1, s.h_alpha_powers[1]),
        (p.w2, p.pi_w2, s.h_beta_powers[1]),
    ] {
        residual.push(
            pairing((g1(key.words()) - g * wz).into_affine(), -h)
                * pairing(g1(opening.words()), (g204(ha) - h * z).into_affine()),
        );
    }
    residual.extend([
        pairing(a, b) / acc[0],
        pairing(a, g2(p.v1.words())) * pairing(g1(p.w1.words()), b) / acc[1],
        pairing(a, g2(p.v2.words())) * pairing(g1(p.w2.words()), b) / acc[2],
        pairing(c, g2(p.v1.words())) / acc[3],
        pairing(c, g2(p.v2.words())) / acc[4],
    ]);
    assert_eq!(residual.len(), 10);
    assert!(residual.iter().all(|r| *r == Fq12::ONE));
    assert_eq!(q, c * ar);
    let u_first = us.first().copied().unwrap_or(Fr::ZERO).into_bigint().0;
    let us_words: Vec<_> = us.iter().map(|u| u.into_bigint().0).collect();
    serde_json::json!({"fv":fv.iter().map(|s|s.into_bigint().0).collect::<Vec<_>>(),"fw":fw.iter().map(|s|s.into_bigint().0).collect::<Vec<_>>(),"fv_z":fz.into_bigint().0,"fw_z":wz.into_bigint().0,"a_star":ar.into_bigint().0,"S":sum.into_bigint().0,"U":u_first,"Us":us_words,"residuals":residual.into_iter().map(gt_words).collect::<Vec<_>>(),"g1_equal":true,"gt_folds":gt_folds,"q_folds":q_folds})
}
