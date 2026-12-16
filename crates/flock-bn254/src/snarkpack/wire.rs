//! Canonical little-endian word records for the matching contract.
use ark_bn254::{Config as Bn254Config, Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G2Affine, G2Projective};
use ark_ec::{AffineRepr, bn::BnConfig};
use ark_ff::{AdditiveGroup, CyclotomicMultSubgroup, Field, MontFp, PrimeField};

/// `6 * u + 2 = 29793968203157093288 = 0x1_9d79_7039_be76_3ba8` for BN254.
const SIX_U_PLUS_2: [u64; 2] = [0x9d79_7039_be76_3ba8, 0x1];

/// Non-adjacent form (LSB to MSB) of BN254 seed `u = 4965661367192848881` (63 bits, 24 nonzeros).
const U_NAF: [i8; 63] = [
    1, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, -1, 0, 1, 0, 1, 0, 1, 0, 0, 1,
    0, 0, 0, 1, 0, -1, 0, -1, 0, -1, 0, 1, 0, 1, 0, 0, -1, 0, 1, 0, 1, 0, -1, 0, 0, 1, 0, 1, 0, 0,
    0, 1,
];

/// Primitive cube root of unity in `Fq`: `psi^2(x, y) = (BETA * x, -y)` on `E'(Fq2)`.
const BETA: Fq =
    MontFp!("21888242871839275220042445260109153167277707414472061641714758635765020556616");

/// Applies the untwist-Frobenius-twist endomorphism `psi` to a Jacobian `G2Projective` point.
#[inline]
fn psi_g2_proj(mut p: G2Projective) -> G2Projective {
    p.x.frobenius_map_in_place(1);
    p.x *= Bn254Config::TWIST_MUL_BY_Q_X;
    p.y.frobenius_map_in_place(1);
    p.y *= Bn254Config::TWIST_MUL_BY_Q_Y;
    p.z.frobenius_map_in_place(1);
    p
}

/// Applies `psi^2(X, Y, Z) = (BETA * X, -Y, Z)` to a Jacobian `G2Projective` point.
#[inline]
fn psi2_g2_proj(mut p: G2Projective) -> G2Projective {
    p.x.mul_assign_by_fp(&BETA);
    p.y = -p.y;
    p
}

/// Exact 63-bit Dai et al. BN254 `G2` subgroup check (assuming `p` is on the twist curve):
/// `[u + 1]Q + psi([u]Q) + psi^2([u]Q) == psi^3([2u]Q)`.
#[inline]
fn is_in_g2_subgroup_assuming_on_curve(q: &G2Affine) -> bool {
    if q.infinity {
        return true;
    }
    let neg_q = -*q;
    let mut u_q = q.into_group();
    for &d in U_NAF[..U_NAF.len() - 1].iter().rev() {
        u_q.double_in_place();
        if d > 0 {
            u_q += q;
        } else if d < 0 {
            u_q += &neg_q;
        }
    }
    let p1 = psi_g2_proj(u_q);
    let p2 = psi2_g2_proj(u_q);
    let rhs = psi2_g2_proj(p1).double();
    let mut lhs = u_q;
    lhs += q;
    lhs += p1;
    lhs += p2;
    lhs == rhs
}

/// Exact BN254 prime-order `GT` membership check (`v != 0` and `v^r == 1`).
#[inline]
fn is_in_gt_subgroup(v: &Fq12) -> bool {
    if *v == Fq12::ZERO {
        return false;
    }
    let mut f2 = *v;
    f2.frobenius_map_in_place(2);
    let mut f4 = *v;
    f4.frobenius_map_in_place(4);
    if f4 * *v != f2 {
        return false;
    }
    let mut f1 = *v;
    f1.frobenius_map_in_place(1);
    let mut f3 = *v;
    f3.frobenius_map_in_place(3);
    v.cyclotomic_exp(SIX_U_PLUS_2) * f1 * f3 == f2
}

pub type Error = &'static str;
pub type Result<T> = std::result::Result<T, Error>;

pub fn batch(n: usize) -> Result<usize> {
    if !(2..=65536).contains(&n) || !n.is_power_of_two() {
        return Err("invalid trusted batch");
    }
    Ok(n.ilog2() as usize)
}
pub(crate) fn record(tag: u64, payload: &[u64]) -> Vec<u64> {
    let mut v = vec![tag, payload.len() as u64];
    v.extend_from_slice(payload);
    v
}
pub(crate) fn sequence(items: &[Vec<u64>]) -> Vec<u64> {
    let mut p = vec![items.len() as u64];
    for item in items {
        p.extend(item);
    }
    record(9, &p)
}
pub(crate) fn label(value: &[u8]) -> Vec<u64> {
    assert!(value.is_ascii());
    let mut bytes = value.to_vec();
    bytes.resize(value.len().div_ceil(8) * 8, 0);
    let mut p = vec![value.len() as u64];
    p.extend(words(&bytes).expect("aligned label"));
    record(8, &p)
}
pub fn bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(crate) fn words(bytes: &[u8]) -> Result<Vec<u64>> {
    if bytes.len() % 8 != 0 {
        return Err("unaligned record");
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
pub(crate) struct Reader<'a> {
    rest: &'a [u64],
}
impl<'a> Reader<'a> {
    pub(crate) fn new(rest: &'a [u64]) -> Self {
        Self { rest }
    }
    pub(crate) fn raw(&mut self) -> Result<u64> {
        let (&first, rest) = self.rest.split_first().ok_or("short record")?;
        self.rest = rest;
        Ok(first)
    }
    pub(crate) fn take(&mut self, tag: u64) -> Result<&'a [u64]> {
        if self.raw()? != tag {
            return Err("wrong tag");
        }
        let count = usize::try_from(self.raw()?).map_err(|_| "length overflow")?;
        if count > self.rest.len() {
            return Err("short payload");
        }
        let (p, rest) = self.rest.split_at(count);
        self.rest = rest;
        Ok(p)
    }
    pub(crate) fn scalar_u64(&mut self) -> Result<u64> {
        let p = self.take(1)?;
        if p.len() != 1 {
            return Err("u64 length");
        }
        Ok(p[0])
    }
    pub(crate) fn end(&self) -> Result<()> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err("trailing payload")
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scalar([u64; 4]);
impl Scalar {
    pub fn new(value: [u64; 4]) -> Result<Self> {
        Fr::from_bigint(ark_ff::BigInt(value)).ok_or("noncanonical Fr")?;
        Ok(Self(value))
    }
    pub fn words(self) -> [u64; 4] {
        self.0
    }
    pub fn value(self) -> Fr {
        Fr::from_bigint(ark_ff::BigInt(self.0)).unwrap()
    }
    pub fn from_value(value: Fr) -> Self {
        Self(value.into_bigint().0)
    }
    #[allow(dead_code)]
    pub(crate) fn encode(self) -> Vec<u64> {
        record(2, &self.0)
    }
}
fn fq(a: &[u64]) -> Result<Fq> {
    Fq::from_bigint(ark_ff::BigInt(a.try_into().map_err(|_| "Fq length")?)).ok_or("noncanonical Fq")
}
fn fq2(a: &[u64]) -> Result<Fq2> {
    Ok(Fq2::new(fq(&a[..4])?, fq(&a[4..8])?))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G1([u64; 9]);
impl G1 {
    pub fn new(a: [u64; 9]) -> Result<Self> {
        let zero = a[1..].iter().all(|&w| w == 0);
        if a[0] != u64::from(zero) {
            return Err("G1 infinity flag");
        }
        if !zero {
            let p = G1Affine::new_unchecked(fq(&a[1..5])?, fq(&a[5..9])?);
            if !p.is_on_curve() || !p.is_in_correct_subgroup_assuming_on_curve() {
                return Err("invalid G1");
            }
        }
        Ok(Self(a))
    }
    pub fn words(self) -> [u64; 9] {
        self.0
    }
    pub fn value(self) -> G1Affine {
        if self.0[0] == 1 {
            G1Affine::identity()
        } else {
            G1Affine::new_unchecked(fq(&self.0[1..5]).unwrap(), fq(&self.0[5..9]).unwrap())
        }
    }
    pub fn from_value(p: G1Affine) -> Result<Self> {
        if p.infinity {
            return Self::new([1, 0, 0, 0, 0, 0, 0, 0, 0]);
        }
        let mut a = [0; 9];
        a[1..5].copy_from_slice(&p.x.into_bigint().0);
        a[5..9].copy_from_slice(&p.y.into_bigint().0);
        Self::new(a)
    }
    pub(crate) fn encode(self) -> Vec<u64> {
        record(4, &self.0)
    }
    pub(crate) fn read(r: &mut Reader<'_>) -> Result<Self> {
        Self::new(r.take(4)?.try_into().map_err(|_| "G1 length")?)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G2([u64; 17]);
impl G2 {
    pub fn new(a: [u64; 17]) -> Result<Self> {
        let zero = a[1..].iter().all(|&w| w == 0);
        if a[0] != u64::from(zero) {
            return Err("G2 infinity flag");
        }
        if !zero {
            let p = G2Affine::new_unchecked(fq2(&a[1..9])?, fq2(&a[9..17])?);
            if !p.is_on_curve() || !is_in_g2_subgroup_assuming_on_curve(&p) {
                return Err("invalid G2");
            }
        }
        Ok(Self(a))
    }
    pub fn words(self) -> [u64; 17] {
        self.0
    }
    pub fn value(self) -> G2Affine {
        if self.0[0] == 1 {
            G2Affine::identity()
        } else {
            G2Affine::new_unchecked(fq2(&self.0[1..9]).unwrap(), fq2(&self.0[9..17]).unwrap())
        }
    }
    pub fn from_value(p: G2Affine) -> Result<Self> {
        let mut a = [0; 17];
        if p.infinity {
            a[0] = 1;
        } else {
            for (dst, v) in a[1..]
                .chunks_exact_mut(4)
                .zip([p.x.c0, p.x.c1, p.y.c0, p.y.c1])
            {
                dst.copy_from_slice(&v.into_bigint().0);
            }
        }
        Self::new(a)
    }
    pub(crate) fn encode(self) -> Vec<u64> {
        record(5, &self.0)
    }
    pub(crate) fn read(r: &mut Reader<'_>) -> Result<Self> {
        Self::new(r.take(5)?.try_into().map_err(|_| "G2 length")?)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gt([u64; 48]);
impl Gt {
    pub fn new(a: [u64; 48]) -> Result<Self> {
        for c in a.chunks_exact(4) {
            fq(c)?;
        }
        let out = Self(a);
        let v = out.value();
        if !is_in_gt_subgroup(&v) {
            return Err("not prime-order GT");
        }
        Ok(out)
    }
    /// Internal constructor for prover-generated `Fq12` elements produced by
    /// `final_exponentiation` (already canonical limbs in the prime-order `GT` subgroup).
    #[inline]
    pub(crate) fn new_unchecked_prover(a: [u64; 48]) -> Self {
        Self(a)
    }
    pub fn words(self) -> [u64; 48] {
        self.0
    }
    pub fn value(self) -> Fq12 {
        let f = |i| fq2(&self.0[i..i + 8]).unwrap();
        Fq12::new(Fq6::new(f(0), f(8), f(16)), Fq6::new(f(24), f(32), f(40)))
    }
    pub fn from_value(p: Fq12) -> Result<Self> {
        let mut a = [0; 48];
        for (dst, v) in a.chunks_exact_mut(4).zip([
            p.c0.c0.c0, p.c0.c0.c1, p.c0.c1.c0, p.c0.c1.c1, p.c0.c2.c0, p.c0.c2.c1, p.c1.c0.c0,
            p.c1.c0.c1, p.c1.c1.c0, p.c1.c1.c1, p.c1.c2.c0, p.c1.c2.c1,
        ]) {
            dst.copy_from_slice(&v.into_bigint().0);
        }
        Self::new(a)
    }
    pub(crate) fn encode(self) -> Vec<u64> {
        record(6, &self.0)
    }
    pub(crate) fn read(r: &mut Reader<'_>) -> Result<Self> {
        Self::new(r.take(6)?.try_into().map_err(|_| "GT length")?)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Round {
    pub zl: Gt,
    pub zr: Gt,
    pub ql: G1,
    pub qr: G1,
    pub d1l: Gt,
    pub d2l: Gt,
    pub d1r: Gt,
    pub d2r: Gt,
    pub t1l: Gt,
    pub t2l: Gt,
    pub t1r: Gt,
    pub t2r: Gt,
}
impl Round {
    fn encode(&self) -> Vec<u64> {
        record(
            13,
            &[
                self.zl.encode(),
                self.zr.encode(),
                self.ql.encode(),
                self.qr.encode(),
                self.d1l.encode(),
                self.d2l.encode(),
                self.d1r.encode(),
                self.d2r.encode(),
                self.t1l.encode(),
                self.t2l.encode(),
                self.t1r.encode(),
                self.t2r.encode(),
            ]
            .concat(),
        )
    }
    pub(crate) fn read(r: &mut Reader<'_>) -> Result<Self> {
        let mut p = Reader::new(r.take(13)?);
        let out = Self {
            zl: Gt::read(&mut p)?,
            zr: Gt::read(&mut p)?,
            ql: G1::read(&mut p)?,
            qr: G1::read(&mut p)?,
            d1l: Gt::read(&mut p)?,
            d2l: Gt::read(&mut p)?,
            d1r: Gt::read(&mut p)?,
            d2r: Gt::read(&mut p)?,
            t1l: Gt::read(&mut p)?,
            t2l: Gt::read(&mut p)?,
            t1r: Gt::read(&mut p)?,
            t2r: Gt::read(&mut p)?,
        };
        p.end()?;
        Ok(out)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aggregate {
    pub n: usize,
    pub d1: Gt,
    pub d2: Gt,
    pub t1: Gt,
    pub t2: Gt,
    pub z: Gt,
    pub q: G1,
    pub rounds: Vec<Round>,
    pub a: G1,
    pub b: G2,
    pub c: G1,
    pub v1: G2,
    pub v2: G2,
    pub w1: G1,
    pub w2: G1,
    pub pi_v1: G2,
    pub pi_v2: G2,
    pub pi_w1: G1,
    pub pi_w2: G1,
}
impl Aggregate {
    pub fn encode(&self, expected_n: usize) -> Result<Vec<u8>> {
        let k = batch(expected_n)?;
        if self.n != expected_n || self.rounds.len() != k {
            return Err("aggregate shape");
        }
        let p = [
            record(1, &[self.n as u64]),
            record(1, &[k as u64]),
            self.d1.encode(),
            self.d2.encode(),
            self.t1.encode(),
            self.t2.encode(),
            self.z.encode(),
            self.q.encode(),
            sequence(&self.rounds.iter().map(Round::encode).collect::<Vec<_>>()),
            self.a.encode(),
            self.b.encode(),
            self.c.encode(),
            self.v1.encode(),
            self.v2.encode(),
            self.w1.encode(),
            self.w2.encode(),
            self.pi_v1.encode(),
            self.pi_v2.encode(),
            self.pi_w1.encode(),
            self.pi_w2.encode(),
        ]
        .concat();
        let out = bytes(&record(14, &p));
        if out.len() != 3464 + 4192 * k {
            return Err("aggregate byte size");
        }
        Ok(out)
    }
    pub fn decode(input: &[u8], expected_n: usize) -> Result<Self> {
        let k = batch(expected_n)?;
        if input.len() != 3464 + 4192 * k {
            return Err("aggregate byte size");
        }
        let words = words(input)?;
        let mut root = Reader::new(&words);
        let mut p = Reader::new(root.take(14)?);
        root.end()?;
        if p.scalar_u64()? != expected_n as u64 || p.scalar_u64()? != k as u64 {
            return Err("aggregate count");
        }
        let (d1, d2, t1, t2, z, q) = (
            Gt::read(&mut p)?,
            Gt::read(&mut p)?,
            Gt::read(&mut p)?,
            Gt::read(&mut p)?,
            Gt::read(&mut p)?,
            G1::read(&mut p)?,
        );
        let mut seq = Reader::new(p.take(9)?);
        if seq.raw()? != k as u64 {
            return Err("round count");
        }
        let rounds = (0..k)
            .map(|_| Round::read(&mut seq))
            .collect::<Result<Vec<_>>>()?;
        seq.end()?;
        let out = Self {
            n: expected_n,
            d1,
            d2,
            t1,
            t2,
            z,
            q,
            rounds,
            a: G1::read(&mut p)?,
            b: G2::read(&mut p)?,
            c: G1::read(&mut p)?,
            v1: G2::read(&mut p)?,
            v2: G2::read(&mut p)?,
            w1: G1::read(&mut p)?,
            w2: G1::read(&mut p)?,
            pi_v1: G2::read(&mut p)?,
            pi_v2: G2::read(&mut p)?,
            pi_w1: G1::read(&mut p)?,
            pi_w2: G1::read(&mut p)?,
        };
        p.end()?;
        if out.encode(expected_n)? != input {
            return Err("noncanonical aggregate");
        }
        Ok(out)
    }
}

#[cfg(test)]
mod subgroup_tests {
    use super::{
        BETA, Fq, Fq2, Fq12, Fr, G1Affine, G2Affine, SIX_U_PLUS_2, U_NAF,
        is_in_g2_subgroup_assuming_on_curve, is_in_gt_subgroup,
    };
    use ark_bn254::{Bn254, G1Projective, G2Projective};
    use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
    use ark_ff::{AdditiveGroup, Field, PrimeField};

    fn naive_gt(v: &Fq12) -> bool {
        *v != Fq12::ZERO && v.pow(Fr::MODULUS) == Fq12::ONE
    }

    #[test]
    fn fast_gt_check_matches_exact_r_torsion() {
        assert_eq!(
            (SIX_U_PLUS_2[0] as u128) | ((SIX_U_PLUS_2[1] as u128) << 64),
            6u128 * 4_965_661_367_192_848_881u128 + 2
        );
        for v in [
            Fq12::ZERO,
            Fq12::ONE,
            -Fq12::ONE,
            Fq12::from(2u64),
            Fq12::from(5u64),
        ] {
            assert_eq!(is_in_gt_subgroup(&v), naive_gt(&v));
        }

        let g1 = G1Projective::from(G1Affine::generator());
        let g2 = G2Projective::from(G2Affine::generator());
        let base_gt = Bn254::pairing(g1, g2).0;
        assert!(is_in_gt_subgroup(&base_gt));

        // Deterministic pseudo-random Fq12 elements, cyclotomic elements, and cofactor elements.
        for i in 1u64..=24 {
            let gt = base_gt.pow([i * 17 + 3]);
            assert!(is_in_gt_subgroup(&gt));
            assert!(naive_gt(&gt));

            let mut x = Fq12::from(i * 13 + 7);
            x.c0.c1.c0 = Fq::from(i * 31 + 11);
            x.c1.c0.c1 = Fq::from(i * 47 + 19);
            x.c1.c2.c1 = Fq::from(i * 59 + 23);
            assert_eq!(is_in_gt_subgroup(&x), naive_gt(&x));

            // Element of order dividing q^6 + 1 (not necessarily in G_{Phi_12}).
            let mut x_q6 = x;
            x_q6.frobenius_map_in_place(6);
            let y = x_q6 * x.inverse().unwrap();
            assert_eq!(is_in_gt_subgroup(&y), naive_gt(&y));

            // Element in G_{Phi_12} \ GT (nontrivial cofactor).
            let mut y_q2 = y;
            y_q2.frobenius_map_in_place(2);
            let cyc = y_q2 * y;
            let cof = cyc.pow(Fr::MODULUS);
            assert_ne!(cof, Fq12::ONE);
            assert!(!is_in_gt_subgroup(&cof));
            assert!(!naive_gt(&cof));

            let mixed = gt * cof;
            assert!(!is_in_gt_subgroup(&mixed));
            assert!(!naive_gt(&mixed));
        }
    }

    #[test]
    fn dai_g2_subgroup_check_matches_ark_on_valid_torsion_order10069_and_mixed() {
        // Verify U_NAF reconstructs u exactly and BETA^3 == 1.
        let mut recon = 0i128;
        for (i, &d) in U_NAF.iter().enumerate() {
            recon += (d as i128) << i;
        }
        assert_eq!(recon, 4_965_661_367_192_848_881i128);
        assert_eq!(BETA * BETA * BETA, Fq::ONE);
        assert_ne!(BETA, Fq::ONE);

        // Identity and valid prime-order G2 points.
        assert!(is_in_g2_subgroup_assuming_on_curve(&G2Affine::identity()));
        let g2_gen = G2Affine::generator();
        for k in [1u64, 2, 3, 7, 10069, 4_965_661_367_192_848_881] {
            let p = g2_gen.mul_bigint([k]).into_affine();
            assert!(p.is_on_curve());
            assert!(is_in_g2_subgroup_assuming_on_curve(&p));
            assert!(p.is_in_correct_subgroup_assuming_on_curve());
        }

        // Collect 200 arbitrary on-curve twist points (overwhelmingly off-subgroup).
        let mut twist_points = Vec::new();
        let mut idx = 0u64;
        while twist_points.len() < 200 {
            let x = Fq2::new(Fq::from(idx), Fq::from(idx * 3 + 1));
            if let Some(p) = G2Affine::get_point_from_x_unchecked(x, idx % 2 == 0) {
                assert!(p.is_on_curve());
                assert_eq!(
                    is_in_g2_subgroup_assuming_on_curve(&p),
                    p.is_in_correct_subgroup_assuming_on_curve(),
                    "random twist point mismatch at idx={idx}"
                );
                twist_points.push(p);
            }
            idx += 1;
        }

        // Construct explicit cofactor-torsion ([r]P) and order-10069 twist points.
        // h2 = 0x30644e72e131a029b85045b68181585e06ceecda572a2489345f2299c0f9fa8d, divisible by 10069.
        let h2_div_10069: [u64; 4] = {
            let h2: [u64; 4] = [
                0x345f_2299_c0f9_fa8d,
                0x06ce_ecda_572a_2489,
                0xb850_45b6_8181_585e,
                0x3064_4e72_e131_a029,
            ];
            let mut rem = 0u128;
            let mut q = [0u64; 4];
            for i in (0..4).rev() {
                let cur = (rem << 64) | (h2[i] as u128);
                q[i] = (cur / 10069) as u64;
                rem = cur % 10069;
            }
            assert_eq!(rem, 0);
            q
        };

        let mut tested_order_10069 = false;
        for &p in &twist_points[..32] {
            let torsion = p.mul_bigint(Fr::MODULUS).into_affine();
            if !torsion.infinity {
                assert!(!is_in_g2_subgroup_assuming_on_curve(&torsion));
                assert!(!torsion.is_in_correct_subgroup_assuming_on_curve());

                let mixed = (G2Projective::from(g2_gen) + torsion).into_affine();
                assert!(!is_in_g2_subgroup_assuming_on_curve(&mixed));
                assert!(!mixed.is_in_correct_subgroup_assuming_on_curve());

                let ord10069 = torsion.mul_bigint(h2_div_10069).into_affine();
                if !ord10069.infinity {
                    assert!(ord10069.mul_bigint([10069]).into_affine().infinity);
                    assert!(!is_in_g2_subgroup_assuming_on_curve(&ord10069));
                    assert!(!ord10069.is_in_correct_subgroup_assuming_on_curve());

                    let mixed_10069 = (G2Projective::from(g2_gen) + ord10069).into_affine();
                    assert!(!is_in_g2_subgroup_assuming_on_curve(&mixed_10069));
                    assert!(!mixed_10069.is_in_correct_subgroup_assuming_on_curve());
                    tested_order_10069 = true;
                }
            }
        }
        assert!(tested_order_10069, "failed to construct order-10069 twist point");
    }
}
