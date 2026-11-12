//! Canonical little-endian word records for the matching contract.
use ark_bn254::{Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G2Affine};
use ark_ff::{AdditiveGroup, Field, PrimeField};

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
            if !p.is_on_curve() || !p.is_in_correct_subgroup_assuming_on_curve() {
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
        if v == Fq12::ZERO || v.pow(Fr::MODULUS) != Fq12::ONE {
            return Err("not prime-order GT");
        }
        Ok(out)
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
