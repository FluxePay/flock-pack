//! Bounded integer arithmetic with linear expressions folded into sparse rows.
use ark_bn254::Fq;
use ark_ff::{BigInt, PrimeField};
use flock_core::r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout};
use num_bigint::BigUint;
use std::sync::OnceLock;

pub(crate) type Expr = Vec<usize>;
#[derive(Clone)]
pub(crate) enum Gate {
    Input,
    Product(Expr, Expr),
    Linear(Expr),
    Zero(Expr),
}
pub(crate) struct BooleanBuilder {
    pub gates: Vec<Gate>,
    pub one: usize,
}
impl BooleanBuilder {
    pub fn new(inputs: usize) -> Self {
        Self {
            gates: vec![Gate::Input; inputs + 1],
            one: inputs,
        }
    }
    pub fn one(&self) -> Expr {
        vec![self.one]
    }
    pub fn push(&mut self, g: Gate) -> Expr {
        let i = self.gates.len();
        self.gates.push(g);
        vec![i]
    }
    pub fn xor(&mut self, a: &Expr, b: &Expr) -> Expr {
        let mut v = a.iter().chain(b).copied().collect::<Vec<_>>();
        v.sort_unstable();
        let mut out = Vec::new();
        for x in v {
            if out.last() == Some(&x) {
                out.pop();
            } else {
                out.push(x);
            }
        }
        if out.len() > 64 {
            self.push(Gate::Linear(out))
        } else {
            out
        }
    }
    pub fn and(&mut self, a: &Expr, b: &Expr) -> Expr {
        if a.is_empty() || b.is_empty() {
            vec![]
        } else if a == &self.one() {
            b.clone()
        } else if b == &self.one() || a == b {
            a.clone()
        } else {
            self.push(Gate::Product(a.clone(), b.clone()))
        }
    }
    pub fn zero(&mut self, e: Expr) {
        if !e.is_empty() {
            self.push(Gate::Zero(e));
        }
    }
    fn majority(&mut self, a: &Expr, b: &Expr, c: &Expr) -> Expr {
        if a == b || a == c {
            return a.clone();
        }
        if b == c {
            return b.clone();
        }
        if a.is_empty() {
            return self.and(b, c);
        }
        if b.is_empty() {
            return self.and(a, c);
        }
        if c.is_empty() {
            return self.and(a, b);
        }
        let ac = self.xor(a, c);
        let bc = self.xor(b, c);
        let product = self.and(&ac, &bc);
        self.xor(&product, c)
    }
    pub fn add(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        assert_eq!(a.len(), b.len());
        let mut carry = vec![];
        let mut out = Vec::new();
        for (a, b) in a.iter().zip(b) {
            let ab = self.xor(a, b);
            out.push(self.xor(&ab, &carry));
            carry = self.majority(a, b, &carry);
        }
        self.zero(carry);
        out
    }
    pub fn mul(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        if a.len() == b.len() && a.len() >= 32 {
            let n = a.len();
            let h = n.div_ceil(2);
            let z0 = self.mul(&a[..h], &b[..h]);
            let z2 = self.mul(&a[h..], &b[h..]);
            let widen = |v: &[Expr], len: usize| {
                let mut o = v.to_vec();
                o.resize(len, vec![]);
                o
            };
            let aa = self.add(&widen(&a[..h], h + 1), &widen(&a[h..], h + 1));
            let bb = self.add(&widen(&b[..h], h + 1), &widen(&b[h..], h + 1));
            let zz = self.mul(&aa, &bb);
            let zz = self.sub(&zz, &widen(&z0, zz.len()));
            let cross = self.sub(&zz, &widen(&z2, zz.len()));
            let mut middle = vec![vec![]; h];
            middle.extend(cross);
            middle.resize(2 * n + 2, vec![]);
            let mut high = vec![vec![]; 2 * h];
            high.extend(z2);
            high.resize(2 * n + 2, vec![]);
            let sum = self.add(&widen(&z0, 2 * n + 2), &middle);
            let mut sum = self.add(&sum, &high);
            for x in sum.drain(2 * n..) {
                self.zero(x);
            }
            return sum;
        }
        let mut columns = vec![Vec::new(); a.len() + b.len()];
        for (i, a) in a.iter().enumerate() {
            for (j, b) in b.iter().enumerate() {
                let p = self.and(a, b);
                if !p.is_empty() {
                    columns[i + j].push(p);
                }
            }
        }
        for i in 0..columns.len() {
            while columns[i].len() > 2 {
                let a = columns[i].pop().unwrap();
                let b = columns[i].pop().unwrap();
                let c = columns[i].pop().unwrap();
                let ab = self.xor(&a, &b);
                let sum = self.xor(&ab, &c);
                let carry = self.majority(&a, &b, &c);
                columns[i].push(sum);
                if i + 1 < columns.len() {
                    columns[i + 1].push(carry);
                } else {
                    self.zero(carry);
                }
            }
        }
        let a = columns
            .iter()
            .map(|c| c.first().cloned().unwrap_or_default())
            .collect::<Vec<_>>();
        let b = columns
            .iter()
            .map(|c| c.get(1).cloned().unwrap_or_default())
            .collect::<Vec<_>>();
        self.add(&a, &b)
    }
    fn sub(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        assert_eq!(a.len(), b.len());
        let mut carry = self.one();
        let mut out = Vec::new();
        for (a, b) in a.iter().zip(b) {
            let nb = self.xor(b, &self.one());
            let ab = self.xor(a, &nb);
            out.push(self.xor(&ab, &carry));
            carry = self.majority(a, &nb, &carry);
        }
        let underflow = self.xor(&carry, &self.one());
        self.zero(underflow);
        out
    }
    pub fn canonical(&mut self, a: &[Expr], p: &[u64; 4]) {
        let mut carry = self.one();
        for (i, a) in a.iter().enumerate() {
            let t = self.and(a, &carry);
            carry = if (p[i / 64] >> (i % 64)) & 1 == 1 {
                t
            } else {
                let t2 = self.xor(a, &carry);
                self.xor(&t2, &t)
            };
        }
        self.zero(carry);
    }
    pub fn finish(self) -> BooleanTable {
        let useful = self.gates.len();
        let k = useful.next_power_of_two();
        let mut a = Vec::with_capacity(k);
        let mut b = Vec::with_capacity(k);
        for (i, g) in self.gates.iter().enumerate() {
            let (x, y) = match g {
                Gate::Input => (vec![i], vec![i]),
                Gate::Product(x, y) => (x.clone(), y.clone()),
                Gate::Linear(x) => (x.clone(), vec![self.one]),
                Gate::Zero(x) => (vec![i, self.one], x.clone()),
            };
            a.push(x);
            b.push(y);
        }
        a.resize(k, vec![]);
        b.resize(k, vec![]);
        let r1cs = BlockR1cs {
            m: k.ilog2() as usize,
            k_log: k.ilog2() as usize,
            k_skip: 3,
            useful_bits: useful,
            a_0: SparseBinaryMatrix::new(k, k, a),
            b_0: SparseBinaryMatrix::new(k, k, b),
            c_0: SparseBinaryMatrix::new(k, k, (0..k).map(|i| vec![i]).collect()),
            layout: WitnessLayout::RowMajor,
            const_pin: Some(self.one),
            digest_cache: OnceLock::new(),
            csc_cache: OnceLock::new(),
        };
        BooleanTable {
            gates: self.gates,
            one: self.one,
            r1cs,
        }
    }
}
pub(crate) struct BooleanTable {
    pub gates: Vec<Gate>,
    pub one: usize,
    pub r1cs: BlockR1cs,
}
impl BooleanTable {
    pub fn fill(&self, z: &mut [bool]) {
        z[self.one] = true;
        for (i, g) in self.gates.iter().enumerate() {
            let value = match g {
                Gate::Input => continue,
                Gate::Product(a, b) => Self::eval(a, z) & Self::eval(b, z),
                Gate::Linear(a) => Self::eval(a, z),
                Gate::Zero(_) => false,
            };
            z[i] = value;
        }
    }
    fn eval(a: &[usize], z: &[bool]) -> bool {
        a.iter().fold(false, |v, &i| v ^ z[i])
    }
    pub fn satisfies(&self, z: &[bool]) -> bool {
        z.len() == self.r1cs.k()
            && z[self.one]
            && self
                .r1cs
                .a_0
                .rows
                .iter()
                .zip(self.r1cs.b_0.rows.iter())
                .zip(z)
                .all(|((a, b), &v)| (Self::eval(a, z) & Self::eval(b, z)) == v)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Mul,
    Add,
    Sub,
}
pub struct ArithmeticTable {
    kind: Kind,
    modulus: BigUint,
    pub(crate) table: BooleanTable,
}

/// Low 256 bits of a 256-bit product.
const fn mul_low(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let mut carry = 0u128;
        let mut j = 0;
        while i + j < 4 {
            let t = out[i + j] as u128 + a[i] as u128 * b[j] as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
            j += 1;
        }
        i += 1;
    }
    out
}

const fn wrapping_add(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    let mut i = 0;
    while i < 4 {
        let t = a[i] as u128 + b[i] as u128 + carry;
        out[i] = t as u64;
        carry = t >> 64;
        i += 1;
    }
    out
}

const fn wrapping_sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    let mut i = 0;
    while i < 4 {
        let (t, first) = a[i].overflowing_sub(b[i]);
        let (t, second) = t.overflowing_sub(borrow);
        out[i] = t;
        borrow = (first | second) as u64;
        i += 1;
    }
    out
}

/// p² modulo 2^256 for the base field modulus p.
const P_SQUARED_LOW: [u64; 4] = mul_low(crate::BASE_MODULUS, crate::BASE_MODULUS);
/// p^-1 modulo 2^256: Newton steps from p, which is its own inverse modulo 8,
/// each doubling the correct low bits (3 -> 384).
const P_INVERSE: [u64; 4] = {
    let mut x = crate::BASE_MODULUS;
    let mut i = 0;
    while i < 7 {
        x = mul_low(x, wrapping_sub([2, 0, 0, 0], mul_low(crate::BASE_MODULUS, x)));
        i += 1;
    }
    x
};

/// Fq-only exact joint reduction for (a+bu)(c+du), u²=-1.
/// External 128-bit words: a,b,c,d in 0..16; r0,r1 in 16..24.
/// Internal q0,q1 occupy raw Boolean bits 3072..3328 and 3328..3584.
pub(crate) struct Fp2MulTable {
    pub table: BooleanTable,
}
impl Fp2MulTable {
    pub const OUTPUT_WORD: usize = 16;
    pub const QUOTIENT_BIT: usize = 3072;
    pub const INITIAL_BITS: usize = 3584;
    fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for word in 0..24 {
            for bit in 64..128 { b.gates[word * 128 + bit] = Gate::Linear(vec![]); }
        }
        let value = |word: usize| (0..256)
            .map(|bit| vec![(word + bit / 64) * 128 + bit % 64]).collect::<Vec<_>>();
        let mut v = (0..4).map(|i| value(i * 4)).collect::<Vec<_>>();
        for component in 0..2 {
            v.push((0..256).map(|bit| vec![Self::QUOTIENT_BIT + component * 256 + bit]).collect());
        }
        v.extend((0..2).map(|i| value(Self::OUTPUT_WORD + i * 4)));
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let two_p: [u64; 4] = crate::trace::limbs(&p * 2u32).try_into().unwrap();
        for i in [0, 1, 2, 3, 6, 7] { b.canonical(&v[i], &crate::BASE_MODULUS); }
        for i in [4, 5] { b.canonical(&v[i], &two_p); }
        // Enforce before substituting: p < 2^254 and 2p < 2^255.
        // Keep the full 256-bit vector lengths for balanced multiplication.
        for (i, x) in v.iter_mut().enumerate() {
            let bits = if i == 4 || i == 5 { 255 } else { 254 };
            for bit in &mut x[bits..] { b.zero(bit.clone()); bit.clear(); }
        }
        let constant = |x: &BigUint, n: usize, one: usize| (0..n)
            .map(|i| if x.bit(i as u64) { vec![one] } else { vec![] }).collect::<Vec<_>>();
        let pp = constant(&p, 256, b.one);
        let p2 = constant(&(&p * &p), 512, b.one);
        let mut s = b.add(&v[0], &v[1]);
        let mut t = b.add(&v[2], &v[3]);
        b.zero(s[255].clone()); b.zero(t[255].clone());
        s[255].clear(); t[255].clear();
        // Keep all multiplicands 256 bits to retain balanced Karatsuba.
        let a = b.mul(&v[0], &v[2]);
        let bb = b.mul(&v[1], &v[3]);
        let c = b.mul(&s, &t);
        for x in a[508..].iter().chain(&bb[508..]).chain(&c[510..]) { b.zero(x.clone()); }
        let wide = |x: &[Expr]| { let mut x = x.to_vec(); x.resize(512, vec![]); x };
        let q0p = b.mul(&v[4], &pp);
        let q1p = b.mul(&v[5], &pp);
        let lhs0 = b.add(&a, &p2);
        let rhs0 = b.add(&bb, &q0p);
        let rhs0 = b.add(&rhs0, &wide(&v[6]));
        let rhs1 = b.add(&a, &bb);
        let rhs1 = b.add(&rhs1, &q1p);
        let rhs1 = b.add(&rhs1, &wide(&v[7]));
        // add() constrains every final carry; equality covers all 512 bits.
        for x in lhs0[510..].iter().chain(&rhs0[510..]).chain(&rhs1[510..]) { b.zero(x.clone()); }
        for (x,y) in lhs0.iter().zip(&rhs0).chain(c.iter().zip(&rhs1)) {
            let diff = b.xor(x,y); b.zero(diff);
        }
        b
    }
    pub fn new() -> Self { Self { table: Self::builder().finish() } }
    pub fn geometry() -> usize { Self::builder().gates.len() }
    pub fn evaluate(inputs: &[u64]) -> Vec<u64> {
        Self::advice(inputs).1.to_vec()
    }
    /// Quotients and remainders modulo p of x = p² + ac - bd and y = ad + bc.
    pub fn advice(inputs: &[u64]) -> ([u64; 8], [u64; 8]) {
        assert_eq!(inputs.len(),16);
        // Auxiliary fallback reduces malformed values; raw slots stay untouched.
        let v: [[u64; 4]; 4] = std::array::from_fn(|i| {
            let mut x: [u64; 4] = inputs[4 * i..4 * i + 4].try_into().unwrap();
            while x.iter().rev().cmp(crate::BASE_MODULUS.iter().rev()).is_ge() {
                x = wrapping_sub(x, crate::BASE_MODULUS);
            }
            x
        });
        let f = v.map(|x| Fq::from_bigint(BigInt::new(x)).expect("reduced below p"));
        let r0 = (f[0] * f[2] - f[1] * f[3]).into_bigint().0;
        let r1 = (f[0] * f[3] + f[1] * f[2]).into_bigint().0;
        // x - r0 and y - r1 are multiples of the odd p with quotients below
        // 2p < 2^256, so the low 256 bits and p^-1 mod 2^256 determine them.
        let x = wrapping_sub(wrapping_add(P_SQUARED_LOW, mul_low(v[0], v[2])), mul_low(v[1], v[3]));
        let y = wrapping_add(mul_low(v[0], v[3]), mul_low(v[1], v[2]));
        let q0 = mul_low(wrapping_sub(x, r0), P_INVERSE);
        let q1 = mul_low(wrapping_sub(y, r1), P_INVERSE);
        let join = |a: [u64; 4], b: [u64; 4]| std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] });
        (join(q0, q1), join(r0, r1))
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(outputs.len(),8);
        let (q,r) = Self::advice(inputs);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j,&word) in inputs.iter().chain(&r).enumerate() {
            for bit in 0..64 { z[j*128+bit] = word >> bit & 1 != 0; }
        }
        for (j,&word) in q.iter().enumerate() {
            for bit in 0..64 { z[Self::QUOTIENT_BIT+j*64+bit] = word >> bit & 1 != 0; }
        }
        self.table.fill(&mut z);
        for (j,&word) in outputs.iter().enumerate() {
            for bit in 0..64 { z[(Self::OUTPUT_WORD+j)*128+bit] = word >> bit & 1 != 0; }
        }
        z
    }
}

/// Fq-only exact map (a+bu)(9+u) = (9a-b) + (a+9b)u.
/// External 128-bit words: a,b in 0..8; r0,r1 in 8..16.
/// Internal four-bit q0,q1 occupy raw Boolean bits 2048..2052 and 2052..2056.
pub(crate) struct Fp2NonresidueTable {
    pub table: BooleanTable,
}
impl Fp2NonresidueTable {
    pub const OUTPUT_WORD: usize = 8;
    pub const QUOTIENT_BIT: usize = 2048;
    pub const INITIAL_BITS: usize = 2056;
    // Canonical a,b,r and four-bit q keep both sides below 17p < 2^260.
    const WIDTH: usize = 260;
    fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for word in 0..16 {
            for bit in 64..128 { b.gates[word * 128 + bit] = Gate::Linear(vec![]); }
        }
        let mut v = (0..4).map(|i| (0..256)
            .map(|bit| vec![(i * 4 + bit / 64) * 128 + bit % 64]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for x in &v { b.canonical(x, &crate::BASE_MODULUS); }
        // Enforce before substituting: p < 2^254.
        for x in &mut v {
            for bit in &mut x[254..] { b.zero(bit.clone()); bit.clear(); }
        }
        let wide = |x: &[Expr]| { let mut x = x.to_vec(); x.resize(Self::WIDTH, vec![]); x };
        let nine = |b: &mut BooleanBuilder, x: &[Expr]| {
            let mut eight = vec![vec![]; 3];
            eight.extend_from_slice(x);
            b.add(&wide(&eight), &wide(x))
        };
        let quotient = |component: usize| (0..4)
            .map(|bit| vec![Self::QUOTIENT_BIT + component * 4 + bit]).collect::<Vec<_>>();
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let pp = (0..256).map(|i| if p.bit(i) { b.one() } else { vec![] }).collect::<Vec<_>>();
        // 9a + p = b + q0*p + r0.
        let lhs0 = nine(&mut b, &v[0]);
        let lhs0 = b.add(&lhs0, &wide(&pp));
        let q0p = b.mul(&quotient(0), &pp);
        let rhs0 = b.add(&wide(&v[1]), &q0p);
        let rhs0 = b.add(&rhs0, &wide(&v[2]));
        // a + 9b = q1*p + r1.
        let lhs1 = nine(&mut b, &v[1]);
        let lhs1 = b.add(&wide(&v[0]), &lhs1);
        let q1p = b.mul(&quotient(1), &pp);
        let rhs1 = b.add(&q1p, &wide(&v[3]));
        // add() and mul() constrain every final carry; equality covers all 260 bits.
        for (x, y) in lhs0.iter().zip(&rhs0).chain(lhs1.iter().zip(&rhs1)) {
            let diff = b.xor(x, y);
            b.zero(diff);
        }
        b
    }
    pub fn new() -> Self { Self { table: Self::builder().finish() } }
    pub fn geometry() -> usize { Self::builder().gates.len() }
    fn numerators(inputs: &[u64]) -> (BigUint, BigUint) {
        assert_eq!(inputs.len(), 8);
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        // Auxiliary fallback reduces malformed values; raw slots stay untouched.
        let v = inputs.chunks_exact(4).map(|x| {
            let x = crate::trace::integer(x); if x < p { x } else { x % &p }
        }).collect::<Vec<_>>();
        (&v[0] * 9u32 + &p - &v[1], &v[0] + &v[1] * 9u32)
    }
    pub fn evaluate(inputs: &[u64]) -> Vec<u64> {
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let (x, y) = Self::numerators(inputs);
        [crate::trace::limbs(x % &p), crate::trace::limbs(y % &p)].concat()
    }
    /// Quotients (each at most nine) and canonical remainders of both numerators.
    pub fn advice(inputs: &[u64]) -> ([u64; 2], Vec<u64>) {
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let (x, y) = Self::numerators(inputs);
        let (q0, q1) = (&x / &p, &y / &p);
        let r = [crate::trace::limbs(x - &q0 * &p), crate::trace::limbs(y - &q1 * &p)].concat();
        let small = |q: BigUint| q.to_u64_digits().first().copied().unwrap_or(0);
        ([small(q0), small(q1)], r)
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(outputs.len(), 8);
        let (q, r) = Self::advice(inputs);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &word) in inputs.iter().chain(&r).enumerate() {
            for bit in 0..64 { z[j * 128 + bit] = word >> bit & 1 != 0; }
        }
        for (j, &value) in q.iter().enumerate() {
            for bit in 0..4 { z[Self::QUOTIENT_BIT + j * 4 + bit] = value >> bit & 1 != 0; }
        }
        self.table.fill(&mut z);
        for (j, &word) in outputs.iter().enumerate() {
            for bit in 0..64 { z[(Self::OUTPUT_WORD + j) * 128 + bit] = word >> bit & 1 != 0; }
        }
        z
    }
}

#[cfg(test)]
mod nonresidue_tests {
    use super::*;
    use crate::trace::{integer, limbs};
    fn set(z: &mut [bool], word: usize, x: &BigUint) {
        for bit in 0..256 { z[(word + bit / 64) * 128 + bit % 64] = x.bit(bit as u64); }
    }
    fn set_q(z: &mut [bool], component: usize, q: u64) {
        for bit in 0..4 { z[Fp2NonresidueTable::QUOTIENT_BIT + component * 4 + bit] = q >> bit & 1 != 0; }
    }
    #[test]
    fn fused_nonresidue_exact_kernel() {
        let table = Fp2NonresidueTable::new();
        assert_eq!(table.table.one, Fp2NonresidueTable::INITIAL_BITS);
        let p = integer(&crate::BASE_MODULUS);
        let (zero, one, max) = (BigUint::ZERO, BigUint::from(1u32), &p - 1u32);
        let mut cases = vec![[zero.clone(), zero.clone()], [one.clone(), zero.clone()],
            [zero.clone(), one.clone()], [max.clone(), zero.clone()], [zero.clone(), max.clone()],
            [max.clone(), max.clone()], [one.clone(), max.clone()], [max.clone(), one.clone()]];
        for bit in [64usize, 128, 192, 253] {
            let edge = (&one << bit) - 1u32;
            cases.push([edge.clone(), max.clone()]);
            cases.push([max.clone(), edge % &p]);
        }
        let mut seed = 0x0f1e_2d3c_4b5a_6978u64;
        for _ in 0..16 {
            cases.push(std::array::from_fn(|_| {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed
                });
                integer(&words) % &p
            }));
        }
        let mut quotients = std::collections::BTreeSet::new();
        for [a, b] in &cases {
            let inputs = [limbs(a.clone()), limbs(b.clone())].concat();
            let outputs = Fp2NonresidueTable::evaluate(&inputs);
            let r = [integer(&outputs[..4]), integer(&outputs[4..])];
            assert_eq!(r[0], (a * 9u32 + &p - b) % &p);
            assert_eq!(r[1], (a + b * 9u32) % &p);
            let z = table.witness(&inputs, &outputs);
            assert!(table.table.satisfies(&z), "honest a={a} b={b}");
            let (q, _) = Fp2NonresidueTable::advice(&inputs);
            assert!(q.iter().all(|&q| q <= 9));
            quotients.extend(q);
            for component in 0..2 {
                let word = Fp2NonresidueTable::OUTPUT_WORD + component * 4;
                // Every other four-bit quotient, retained and rehinted.
                for wrong in (0..16).filter(|&x| x != q[component]) {
                    let mut bad = z.clone(); set_q(&mut bad, component, wrong);
                    assert!(!table.table.satisfies(&bad), "late wrong q{component}");
                    table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad), "rehinted wrong q{component}={wrong}");
                }
                for supplied in [(&r[component] + 1u32) % &p, &r[component] ^ &one] {
                    let mut bad = z.clone(); set(&mut bad, word, &supplied);
                    table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad), "rehinted wrong r{component}");
                }
                // Congruent aliases: (q-1, r+p) and (q+1, r-p).
                if q[component] > 0 {
                    let mut bad = z.clone();
                    set_q(&mut bad, component, q[component] - 1);
                    set(&mut bad, word, &(&r[component] + &p));
                    table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad), "q-1/r+p alias {component}");
                }
                let mut bad = z.clone();
                set_q(&mut bad, component, q[component] + 1);
                set(&mut bad, word, &((&one << 256usize) + &r[component] - &p));
                table.table.fill(&mut bad);
                assert!(!table.table.satisfies(&bad), "q+1/wrapped r-p alias {component}");
            }
            for word in [0, 4, 8, 12] {
                for invalid in [p.clone(), &p + 1u32, (&one << 254usize) | &one, (&one << 256usize) - 1u32] {
                    let mut bad = z.clone(); set(&mut bad, word, &invalid); table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad), "noncanonical word={word}");
                }
            }
            // High halves are derived zero gates: a supplied nonzero bit is retained here.
            for word in 0..16 {
                for bit in [64, 127] {
                    let mut bad = z.clone(); bad[word * 128 + bit] = true;
                    assert!(!table.table.satisfies(&bad), "high half {word}");
                }
            }
            for bit in (Fp2NonresidueTable::INITIAL_BITS + 1..table.table.gates.len()).step_by(97) {
                if !matches!(table.table.gates[bit], Gate::Product(_, _) | Gate::Linear(_)) { continue; }
                let mut bad = z.clone(); bad[bit] ^= true;
                // Retain the faulty producer; rehint every downstream gate.
                for i in bit + 1..table.table.gates.len() {
                    bad[i] = match &table.table.gates[i] {
                        Gate::Product(a, b) => BooleanTable::eval(a, &bad) & BooleanTable::eval(b, &bad),
                        Gate::Linear(a) => BooleanTable::eval(a, &bad),
                        Gate::Zero(_) => false, Gate::Input => bad[i],
                    };
                }
                assert!(!table.table.satisfies(&bad), "faulty producer {bit}");
            }
        }
        assert_eq!(quotients.first(), Some(&0));
        assert_eq!(quotients.last(), Some(&9));
        // Raw noncanonical inputs keep their raw bits and are rejected.
        for raw in [p.clone(), &p + 1u32, (&one << 256usize) - 1u32] {
            for inputs in [[limbs(raw.clone()), limbs(one.clone())].concat(),
                [limbs(one.clone()), limbs(raw.clone())].concat()] {
                let out = Fp2NonresidueTable::evaluate(&inputs);
                assert!(!table.table.satisfies(&table.witness(&inputs, &out)));
            }
        }
        // Unused packed lanes: zero inputs/outputs with q0=1 are satisfiable.
        assert_eq!(Fp2NonresidueTable::advice(&[0; 8]).0, [1, 0]);
        assert!(table.table.satisfies(&table.witness(&[0; 8], &[0; 8])));
        let csr = |t: &BooleanTable| [&t.r1cs.a_0, &t.r1cs.b_0, &t.r1cs.c_0].iter()
            .map(|m| m.rows.iter().map(Vec::len).sum::<usize>()).sum::<usize>();
        let add = ArithmeticTable::new(Kind::Add, crate::BASE_MODULUS);
        let sub = ArithmeticTable::new(Kind::Sub, crate::BASE_MODULUS);
        eprintln!("NONRESIDUE_KERNEL cases={} useful={} width={} words={} csr={} ports=16 \
            ten_op_useful={} ten_op_csr={} ten_op_ports=120", cases.len(), table.table.gates.len(),
            table.table.r1cs.k(), table.table.gates.len().div_ceil(128), csr(&table.table),
            9 * (add.useful_bits() + 1024) + sub.useful_bits() + 1024,
            9 * csr(&add.table) + csr(&sub.table));
        assert!(table.table.gates.len() < 8192);
    }
}

#[cfg(test)]
mod fused_tests {
    use super::*;
    use crate::trace::{integer, limbs};
    fn set(z: &mut [bool], word: usize, x: &BigUint) {
        for bit in 0..256 { z[(word+bit/64)*128+bit%64] = x.bit(bit as u64); }
    }
    fn set_q(z: &mut [bool], component: usize, x: &BigUint) {
        for bit in 0..256 { z[Fp2MulTable::QUOTIENT_BIT+component*256+bit] = x.bit(bit as u64); }
    }
    #[test]
    fn fused_fp2_advice_matches_integer_division_without_allocating() {
        use crate::trace::cache_allocation::Counters;
        use std::hint::black_box;
        let p = integer(&crate::BASE_MODULUS);
        let one = BigUint::from(1u32);
        // Frozen integer advice: reduce raw components, then divide both numerators.
        let oracle = |inputs: &[u64]| {
            let v = inputs.chunks_exact(4).map(|x| integer(x) % &p).collect::<Vec<_>>();
            let x = &p * &p + &v[0] * &v[2] - &v[1] * &v[3];
            let y = &v[0] * &v[3] + &v[1] * &v[2];
            ([limbs(&x / &p), limbs(&y / &p)].concat(), [limbs(&x % &p), limbs(&y % &p)].concat())
        };
        let values = [BigUint::ZERO, one.clone(), &p - 1u32, p.clone(), &p + 1u32,
            &p * 2u32 - 1u32, &p * 5u32, (&one << 256usize) - 1u32];
        let mut seed = 0x9b05_688c_2b3e_6c1fu64;
        let mut cases = Vec::new();
        for a in &values { for b in &values { for c in &values { for d in &values {
            cases.push([a.clone(), b.clone(), c.clone(), d.clone()]);
        }}}}
        for _ in 0..256 {
            cases.push(std::array::from_fn(|_| {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed
                });
                integer(&words)
            }));
        }
        let mut allocations = 0;
        for case in &cases {
            let inputs = case.iter().flat_map(|x| limbs(x.clone())).collect::<Vec<_>>();
            Counters::default().begin();
            let (q, r) = black_box(Fp2MulTable::advice(black_box(&inputs)));
            allocations += Counters::end().calls;
            assert_eq!((q.to_vec(), r.to_vec()), oracle(&inputs), "inputs={case:?}");
            assert_eq!(Fp2MulTable::evaluate(&inputs), oracle(&inputs).1);
        }
        println!("FP2_ADVICE cases={} allocations={allocations}", cases.len());
        assert_eq!(allocations, 0, "advice must use fixed-size words");
    }

    #[test]
    fn fused_fp2_exact_kernel() {
        let table = Fp2MulTable::new();
        assert_eq!(table.table.one, Fp2MulTable::INITIAL_BITS);
        for bit in Fp2MulTable::QUOTIENT_BIT..Fp2MulTable::INITIAL_BITS {
            assert!(matches!(table.table.gates[bit], Gate::Input));
        }
        let p = integer(&crate::BASE_MODULUS);
        let zero = BigUint::ZERO; let one = BigUint::from(1u32); let max = &p-1u32;
        let mut cases = vec![[zero.clone(),zero.clone(),zero.clone(),zero.clone()],
            [one.clone(),zero.clone(),one.clone(),zero.clone()],
            [max.clone(),max.clone(),max.clone(),max.clone()],
            [zero.clone(),max.clone(),one.clone(),max.clone()],
            [max.clone(),one.clone(),max.clone(),zero.clone()]];
        for bit in [64usize,128,192] {
            let edge = (&one << bit)-1u32;
            cases.push([edge.clone(),one.clone(),edge, max.clone()]);
        }
        let mut seed = 0x2837_49ab_cd65_0123u64;
        for _ in 0..16 {
            cases.push(std::array::from_fn(|_| {
                let words: [u64;4] = std::array::from_fn(|_| {
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed
                }); integer(&words) % &p
            }));
        }
        for v in &cases {
            let inputs = v.iter().flat_map(|x| limbs(x.clone())).collect::<Vec<_>>();
            let outputs = Fp2MulTable::evaluate(&inputs);
            assert_eq!(integer(&outputs[..4]), (&v[0]*&v[2]+&p*&p-&v[1]*&v[3]) % &p);
            assert_eq!(integer(&outputs[4..]), (&v[0]*&v[3]+&v[1]*&v[2]) % &p);
            let z = table.witness(&inputs,&outputs);
            assert!(table.table.satisfies(&z));
            let (quotients,_) = Fp2MulTable::advice(&inputs);
            for component in 0..2 {
                let q = integer(&quotients[component*4..component*4+4]);
                let r = integer(&outputs[component*4..component*4+4]);
                assert_eq!((0..256).map(|bit| z[Fp2MulTable::QUOTIENT_BIT+component*256+bit])
                    .collect::<Vec<_>>(), (0..256).map(|bit| q.bit(bit)).collect::<Vec<_>>());
                let mut bad=z.clone(); set_q(&mut bad,component,&(&q+1u32));
                assert!(!table.table.satisfies(&bad),"late wrong q{component}");
                table.table.fill(&mut bad);
                assert!(!table.table.satisfies(&bad),"rehinted wrong q{component}");
                let mut bad=z.clone(); set(&mut bad,16+component*4,&(&r^&one));
                assert!(!table.table.satisfies(&bad),"late wrong r{component}");
                table.table.fill(&mut bad);
                assert!(!table.table.satisfies(&bad),"rehinted wrong r{component}");
                if q != BigUint::ZERO {
                    let mut bad=z.clone();
                    set_q(&mut bad,component,&(&q-1u32));
                    set(&mut bad,16+component*4,&(&r+&p));
                    table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad),"coordinated q/r+p alias");
                }
            }
            for word in [0,4,8,12,16,20] {
                for invalid in [p.clone(),&p+1u32,(&one<<256usize)-1u32] {
                    let mut bad = z.clone(); set(&mut bad,word,&invalid); table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad),"noncanonical word={word}");
                }
            }
            for component in 0..2 {
                for invalid in [&p*2u32,&one<<255usize,(&one<<256usize)-1u32] {
                    let mut bad=z.clone(); set_q(&mut bad,component,&invalid); table.table.fill(&mut bad);
                    assert!(!table.table.satisfies(&bad),"quotient bound");
                }
            }
            for bit in (Fp2MulTable::INITIAL_BITS+1..table.table.gates.len()).step_by(7919) {
                if !matches!(table.table.gates[bit],Gate::Product(_,_) | Gate::Linear(_)) { continue; }
                let mut bad=z.clone(); bad[bit]^=true;
                // Retain the faulty producer; rehint every downstream gate.
                for i in bit+1..table.table.gates.len() {
                    bad[i]=match &table.table.gates[i] {
                        Gate::Product(a,b)=>BooleanTable::eval(a,&bad)&BooleanTable::eval(b,&bad),
                        Gate::Linear(a)=>BooleanTable::eval(a,&bad),
                        Gate::Zero(_)=>false, Gate::Input=>bad[i],
                    };
                }
                assert!(!table.table.satisfies(&bad),"faulty producer {bit}");
            }
            for word in 0..24 {
                let mut bad=z.clone(); bad[word*128+64]=true;
                assert!(!table.table.satisfies(&bad),"high half {word}");
            }
        }
        for raw in [p.clone(),&p+1u32,(&one<<256usize)-1u32] {
            let inputs=[limbs(zero.clone()),limbs(raw.clone()),limbs(zero.clone()),limbs(raw)].concat();
            let out=Fp2MulTable::evaluate(&inputs);
            assert!(!table.table.satisfies(&table.witness(&inputs,&out)));
        }
        let csr = |t: &BooleanTable| [&t.r1cs.a_0,&t.r1cs.b_0,&t.r1cs.c_0].iter()
            .map(|m| m.rows.iter().map(Vec::len).sum::<usize>()).sum::<usize>();
        let mul=ArithmeticTable::new(Kind::Mul,crate::BASE_MODULUS);
        let add=ArithmeticTable::new(Kind::Add,crate::BASE_MODULUS);
        let sub=ArithmeticTable::new(Kind::Sub,crate::BASE_MODULUS);
        eprintln!("FUSED_KERNEL cases={} useful={} width={} csr={} ports=24 incumbent_useful={} incumbent_csr={} incumbent_ports=96",cases.len(),table.table.gates.len(),table.table.r1cs.k(),csr(&table.table),3*(mul.useful_bits()+1024)+2*(add.useful_bits()+1024)+3*(sub.useful_bits()+1024),3*csr(&mul.table)+2*csr(&add.table)+3*csr(&sub.table));
        assert!(table.table.r1cs.k() <= 1 << 18, "fused physical width must fit 2^18 columns");
    }
}
impl ArithmeticTable {
    fn builder(kind: Kind, p: [u64; 4]) -> BooleanBuilder {
        assert!(p == crate::BASE_MODULUS || p == crate::SCALAR_MODULUS);
        let mut b = BooleanBuilder::new(1024);
        let value = |start| (start..start + 256).map(|i| vec![i]).collect::<Vec<_>>();
        let a = value(0);
        let c = value(256);
        let q = value(512);
        let r = value(768);
        for v in [&a, &c, &r] {
            b.canonical(v, &p);
        }
        let pp = (0..256)
            .map(|i| {
                if (p[i / 64] >> (i % 64)) & 1 == 1 {
                    b.one()
                } else {
                    vec![]
                }
            })
            .collect::<Vec<_>>();
        let (lhs, rhs) = match kind {
            Kind::Mul => {
                b.canonical(&q, &p);
                let lhs = b.mul(&a, &c);
                let qp = b.mul(&q, &pp);
                let mut rr = r;
                rr.resize(512, vec![]);
                (lhs, b.add(&qp, &rr))
            }
            Kind::Add | Kind::Sub => {
                for bit in &q[1..] {
                    b.zero(bit.clone());
                }
                let qp = pp.iter().map(|v| b.and(v, &q[0])).collect::<Vec<_>>();
                let wide = |mut v: Vec<Expr>| {
                    v.push(vec![]);
                    v
                };
                if kind == Kind::Add {
                    (b.add(&wide(a), &wide(c)), b.add(&wide(r), &wide(qp)))
                } else {
                    (b.add(&wide(a), &wide(qp)), b.add(&wide(c), &wide(r)))
                }
            }
        };
        for (a, c) in lhs.iter().zip(&rhs) {
            let d = b.xor(a, c);
            b.zero(d);
        }
        b
    }
    pub(crate) fn geometry(kind: Kind, p: [u64; 4]) -> usize {
        Self::builder(kind, p).gates.len()
    }
    pub fn new(kind: Kind, p: [u64; 4]) -> Self {
        let b = Self::builder(kind, p);
        Self {
            kind,
            modulus: BigUint::from_bytes_le(
                &p.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>(),
            ),
            table: b.finish(),
        }
    }
    pub(crate) fn advice(&self, a: &BigUint, b: &BigUint) -> (BigUint, BigUint) {
        match self.kind {
            Kind::Mul => {
                let v = a * b;
                let q = &v / &self.modulus;
                let r = v - &q * &self.modulus;
                (q, r)
            }
            Kind::Add => {
                let v = a + b;
                if a < &self.modulus && b < &self.modulus {
                    // Canonical operands give v < 2p, so q is at most one.
                    if v < self.modulus {
                        (BigUint::ZERO, v)
                    } else {
                        (BigUint::from(1u32), v - &self.modulus)
                    }
                } else {
                    let q = &v / &self.modulus;
                    let r = v - &q * &self.modulus;
                    (q, r)
                }
            }
            Kind::Sub => {
                let q = if a < b {
                    BigUint::from(1u32)
                } else {
                    BigUint::from(0u32)
                };
                let r = if a < &self.modulus && b < &self.modulus {
                    if a < b { a + &self.modulus - b } else { a - b }
                } else {
                    (a + &self.modulus - (b % &self.modulus)) % &self.modulus
                };
                (q, r)
            }
        }
    }
    pub fn witness(&self, a: &BigUint, b: &BigUint) -> Vec<bool> {
        assert!(a.bits() <= 256 && b.bits() <= 256);
        let (q, r) = self.advice(a, b);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, v) in [a, b, &q, &r].iter().enumerate() {
            for i in 0..256 {
                z[j * 256 + i] = v.bit(i as u64);
            }
        }
        self.table.fill(&mut z);
        z
    }
    pub fn result(&self, z: &[bool]) -> BigUint {
        let mut bytes = [0u8; 32];
        for i in 0..256 {
            bytes[i / 8] |= (z[768 + i] as u8) << (i % 8);
        }
        BigUint::from_bytes_le(&bytes)
    }
    pub fn satisfies(&self, z: &[bool]) -> bool {
        self.table.satisfies(z)
    }
    pub fn useful_bits(&self) -> usize {
        self.table.gates.len()
    }
    pub fn r1cs(&self) -> &BlockR1cs {
        &self.table.r1cs
    }
}

#[cfg(test)]
mod arithmetic_oracle_tests {
    use super::*;
    use crate::trace::{cache_allocation::Counters, integer};
    use std::hint::black_box;

    // Frozen pre-optimization advice, including raw-input subtraction quotient.
    fn old_advice(kind: Kind, p: &BigUint, a: &BigUint, b: &BigUint) -> (BigUint, BigUint) {
        match kind {
            Kind::Mul => {
                let v = a * b;
                (&v / p, v % p)
            }
            Kind::Add => {
                let v = a + b;
                (&v / p, v % p)
            }
            Kind::Sub => {
                let q = if a < b { BigUint::from(1u32) } else { BigUint::from(0u32) };
                (q, (a + p - (b % p)) % p)
            }
        }
    }

    fn boundaries(p: &BigUint) -> Vec<BigUint> {
        let one = BigUint::from(1u32);
        let mut values = vec![BigUint::ZERO, one.clone(), p - 1u32, p.clone(), p + 1u32,
            (&one << 256usize) - 1u32];
        for bit in [64usize, 128, 192] {
            let carry = &one << bit;
            values.extend([&carry - 1u32, carry]);
        }
        values
    }

    #[test]
    fn advice_matches_old_biguint_on_raw_boundaries() {
        for modulus in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
                let table = ArithmeticTable::new(kind, modulus);
                let values = boundaries(&table.modulus);
                for a in &values {
                    for b in &values {
                        assert_eq!(table.advice(a, b), old_advice(kind, &table.modulus, a, b),
                            "kind={kind:?}, p={}, a={a}, b={b}", table.modulus);
                    }
                }
                if kind == Kind::Mul {
                    let max = integer(&[u64::MAX; 4]);
                    assert!(table.advice(&max, &max).0 >= table.modulus);
                }
                if kind == Kind::Sub {
                    let p = &table.modulus;
                    // Reducing operands first would reverse this raw borrow.
                    assert_eq!(table.advice(&(p + 1u32), &(p - 1u32)),
                        (BigUint::ZERO, BigUint::from(2u32)));
                }
            }
        }
    }

    #[test]
    fn unregistered_modulus_advice_keeps_old_fallback_but_constructor_rejects() {
        for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
            let mut table = ArithmeticTable::new(kind, crate::BASE_MODULUS);
            for unregistered in [[17, 0, 0, 0], [19, 0, 0, 1 << 63]] {
                assert!(std::panic::catch_unwind(|| ArithmeticTable::new(kind, unregistered)).is_err());
                // Test private advice fallback; never authorize this modulus in the circuit.
                table.modulus = integer(&unregistered);
                for a in boundaries(&table.modulus) {
                    for b in boundaries(&table.modulus) {
                        assert_eq!(table.advice(&a, &b), old_advice(kind, &table.modulus, &a, &b));
                    }
                }
            }
        }
    }

    fn measured(f: impl FnOnce() -> (BigUint, BigUint)) -> ((BigUint, BigUint), Counters) {
        Counters::default().begin();
        let result = black_box(f());
        let counts = Counters::end();
        (result, counts)
    }

    #[test]
    fn mul_advice_allocates_less_than_two_division_old_oracle() {
        // Actual production advice and actual BigUint allocations, no timing threshold
        // or replica of a proposed implementation. Current advice matches the oracle's
        // work, so this strict improvement requirement is expected to fail remotely.
        let mut improved = true;
        for modulus in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            let table = ArithmeticTable::new(Kind::Mul, modulus);
            let values = [table.modulus.clone() - 1u32, integer(&[u64::MAX; 4])];
            let mut actual_calls = 0;
            let mut old_calls = 0;
            for a in &values {
                for b in &values {
                    let (old, old_count) = measured(|| old_advice(black_box(Kind::Mul),
                        black_box(&table.modulus), black_box(a), black_box(b)));
                    let (actual, actual_count) = measured(|| black_box(&table).advice(black_box(a), black_box(b)));
                    assert_eq!(actual, old);
                    actual_calls += actual_count.calls;
                    old_calls += old_count.calls;
                }
            }
            assert!(old_calls > 0, "allocator must observe real BigUint work");
            eprintln!("mul advice {modulus:?}: actual={actual_calls} old={old_calls}");
            improved &= actual_calls < old_calls;
        }
        assert!(improved, "duplicate division work remains; see allocation counts");
    }

    #[test]
    fn canonical_add_sub_advice_allocates_less_than_old_biguint() {
        let mut improved = true;
        for modulus in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            for kind in [Kind::Add, Kind::Sub] {
                let table = ArithmeticTable::new(kind, modulus);
                let values = boundaries(&table.modulus).into_iter()
                    .filter(|v| v < &table.modulus).collect::<Vec<_>>();
                let mut actual_calls = 0;
                let mut old_calls = 0;
                for a in &values {
                    for b in &values {
                        let (old, before) = measured(|| old_advice(black_box(kind),
                            black_box(&table.modulus), black_box(a), black_box(b)));
                        let (actual, after) = measured(|| black_box(&table).advice(black_box(a), black_box(b)));
                        assert_eq!(actual, old, "{kind:?} a={a} b={b}");
                        actual_calls += after.calls;
                        old_calls += before.calls;
                    }
                }
                eprintln!("canonical advice {modulus:?} {kind:?}: pairs={} actual={actual_calls} old={old_calls}", values.len() * values.len());
                assert!(old_calls > 0, "must observe actual BigUint allocations");
                improved &= actual_calls < old_calls;
            }
        }
        assert!(improved, "canonical advice work unchanged; see allocation counts");
    }

    #[test]
    fn witness_preserves_raw_inputs_and_rejects_supplied_result_aliases() {
        for modulus in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
                let table = ArithmeticTable::new(kind, modulus);
                let p = &table.modulus;
                let cases = [(p - 1u32, BigUint::from(1u32)),
                    (BigUint::ZERO, BigUint::from(1u32)),
                    (p.clone(), BigUint::from(1u32)),
                    (BigUint::from(1u32), p + 1u32),
                    (integer(&[u64::MAX; 4]), integer(&[u64::MAX; 4]))];
                for (a, b) in cases {
                    let (q, r) = old_advice(kind, p, &a, &b);
                    let z = table.witness(&a, &b);
                    let mut old_z = vec![false; table.table.r1cs.k()];
                    for (port, value) in [&a, &b, &q, &r].into_iter().enumerate() {
                        for bit in 0..256 {
                            assert_eq!(z[port * 256 + bit], value.bit(bit as u64));
                            old_z[port * 256 + bit] = value.bit(bit as u64);
                        }
                    }
                    table.table.fill(&mut old_z);
                    assert_eq!(z, old_z, "complete old-oracle witness, kind={kind:?}");
                    assert_eq!(table.result(&z), r);
                    assert_eq!(table.satisfies(&z), a < *p && b < *p);
                    // A: wrong canonical output. B: congruent noncanonical output.
                    for supplied in [(&r + 1u32) % p, &r + p] {
                        let mut bad = z.clone();
                        for bit in 0..256 { bad[768 + bit] = supplied.bit(bit as u64); }
                        table.table.fill(&mut bad);
                        assert!(!table.satisfies(&bad), "kind={kind:?}, a={a}, b={b}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod attacks {
    use super::*;
    #[test]
    fn recursive_products_match_integer_across_odd_widths() {
        for width in [
            1, 7, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
        ] {
            let mut builder = BooleanBuilder::new(2 * width);
            let a = (0..width).map(|i| vec![i]).collect::<Vec<_>>();
            let b = (width..2 * width).map(|i| vec![i]).collect::<Vec<_>>();
            let product = builder.mul(&a, &b);
            assert_eq!(product.len(), 2 * width);
            let table = builder.finish();
            for pattern in 0..4 {
                let mut z = vec![false; table.r1cs.k()];
                let mut a = BigUint::ZERO;
                let mut b = BigUint::ZERO;
                for i in 0..width {
                    z[i] = match pattern {
                        0 => false,
                        1 => true,
                        2 => i % 3 != 0,
                        _ => i + 1 == width,
                    };
                    z[width + i] = match pattern {
                        0 | 1 => true,
                        2 => i % 5 != 0,
                        _ => i == 0,
                    };
                    a.set_bit(i as u64, z[i]);
                    b.set_bit(i as u64, z[width + i]);
                }
                table.fill(&mut z);
                assert!(table.satisfies(&z), "width={width} pattern={pattern}");
                let mut actual = BigUint::ZERO;
                for (i, expr) in product.iter().enumerate() {
                    actual.set_bit(i as u64, BooleanTable::eval(expr, &z));
                }
                assert_eq!(actual, a * b, "width={width} pattern={pattern}");
            }
        }
    }
    #[test]
    fn majority_with_zero_uses_two_input_terms() {
        let mut builder = BooleanBuilder::new(2);
        let carry = builder.majority(&vec![0], &vec![], &vec![1]);
        let table = builder.finish();
        let terms = table
            .gates
            .iter()
            .map(|g| match g {
                Gate::Product(a, b) => a.len() + b.len(),
                _ => 0,
            })
            .sum::<usize>();
        for bits in 0..4 {
            let mut z = vec![false; table.r1cs.k()];
            z[0] = bits & 1 != 0;
            z[1] = bits & 2 != 0;
            table.fill(&mut z);
            assert_eq!(BooleanTable::eval(&carry, &z), bits == 3);
            assert!(table.satisfies(&z));
        }
        assert_eq!(
            terms, 2,
            "constant carry input must not duplicate dependency terms"
        );
    }
    #[test]
    fn coordinated_quotient_and_result_alias_is_rejected() {
        for p in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            let table = ArithmeticTable::new(Kind::Mul, p);
            let modulus = table.modulus.clone();
            let a = &modulus - 1u32;
            let mut z = table.witness(&a, &a);
            let quotient = &modulus - 3u32;
            let alias = &modulus + 1u32;
            assert_eq!(&a * &a, &quotient * &modulus + &alias);
            for i in 0..256 {
                z[512 + i] = quotient.bit(i as u64);
                z[768 + i] = alias.bit(i as u64);
            }
            table.table.fill(&mut z);
            assert!(!table.satisfies(&z));
        }
    }
}
