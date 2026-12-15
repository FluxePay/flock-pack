//! Bounded integer arithmetic with linear expressions folded into sparse rows.
use ark_bn254::{Fq, Fq2, Fq6Config, FqConfig, Fq12Config, Fr, FrConfig};
use ark_ff::{AdditiveGroup, BigInt, Field, Fp6Config, Fp12Config, MontConfig, PrimeField as _};
#[cfg(test)]
use ark_ff::PrimeField;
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
    /// maj(a, b, c) = ((x⊕z)·(y⊕z)) ⊕ z for every ordering x, y, z of the
    /// operands. The shortest operand is z, so a carry is one product plus a
    /// short term and does not grow along a ripple chain.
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
        let mut operands = [a, b, c];
        operands.sort_by_key(|e| std::cmp::Reverse(e.len()));
        let [x, y, z] = operands;
        let xz = self.xor(x, z);
        let yz = self.xor(y, z);
        let product = self.and(&xz, &yz);
        self.xor(&product, z)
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
    fn add_with_carry(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        assert_eq!(a.len(), b.len());
        let mut carry = vec![];
        let mut out = Vec::with_capacity(a.len() + 1);
        for (a, b) in a.iter().zip(b) {
            let ab = self.xor(a, b);
            out.push(self.xor(&ab, &carry));
            carry = self.majority(a, b, &carry);
        }
        out.push(carry);
        out
    }
    fn add_trunc(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut carry = vec![];
        let mut out = Vec::with_capacity(n);
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            let ab = self.xor(a, b);
            out.push(self.xor(&ab, &carry));
            if i + 1 < n {
                carry = self.majority(a, b, &carry);
            }
        }
        out
    }
    fn materialize(&mut self, vec: Vec<Expr>, thresh: usize) -> Vec<Expr> {
        vec.into_iter()
            .map(|e| if e.len() > thresh { self.push(Gate::Linear(e)) } else { e })
            .collect()
    }
    /// Single-CSA Karatsuba multiplier for CRT residue widths (16..=41 bits).
    fn mul_crt(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        if a.len() == b.len() && a.len() >= 16 {
            let n = a.len();
            let h = n.div_ceil(2);
            let z0 = self.mul_crt(&a[..h], &b[..h]);
            let z0 = self.materialize(z0, 24);
            let z2 = self.mul_crt(&a[h..], &b[h..]);
            let z2 = self.materialize(z2, 24);
            let widen = |v: &[Expr], len: usize| {
                let mut o = v.to_vec();
                o.resize(len, vec![]);
                o
            };
            let aa = self.add_with_carry(&widen(&a[..h], h), &widen(&a[h..], h));
            let bb = self.add_with_carry(&widen(&b[..h], h), &widen(&b[h..], h));
            let zz = self.mul_crt(&aa, &bb);
            let one = self.one();
            let w = 2 * n - h;
            let mut cols = vec![Vec::new(); w];
            for (k, x) in z0.iter().enumerate().skip(h) {
                if !x.is_empty() {
                    cols[k - h].push(x.clone());
                }
            }
            for (k, x) in z2.iter().enumerate() {
                if h + k < w && !x.is_empty() {
                    cols[h + k].push(x.clone());
                }
            }
            for (k, x) in zz.iter().take(w).enumerate() {
                if !x.is_empty() {
                    cols[k].push(x.clone());
                }
            }
            for (k, x) in z0.iter().take(w).enumerate() {
                cols[k].push(self.xor(x, &one));
            }
            for (k, x) in z2.iter().take(w).enumerate() {
                cols[k].push(self.xor(x, &one));
            }
            let mask = (1u128 << w) - 1;
            let const_c = ((1u128 << w)
                - ((1u128 << z0.len().min(w)) - 1)
                - ((1u128 << z2.len().min(w)) - 1))
                & mask;
            for (k, col) in cols.iter_mut().enumerate() {
                if (const_c >> k) & 1 == 1 {
                    col.push(one.clone());
                }
            }
            for i in 0..w {
                while cols[i].len() > 2 {
                    let x = cols[i].pop().unwrap();
                    let y = cols[i].pop().unwrap();
                    let z = cols[i].pop().unwrap();
                    let xy = self.xor(&x, &y);
                    cols[i].push(self.xor(&xy, &z));
                    if i + 1 < w {
                        let carry = self.majority(&x, &y, &z);
                        cols[i + 1].push(carry);
                    }
                }
            }
            let hi_a = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
            let hi_b = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
            let mut out = z0[..h].to_vec();
            out.extend(self.add_trunc(&hi_a, &hi_b));
            return out;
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
                let x = columns[i].pop().unwrap();
                let y = columns[i].pop().unwrap();
                let z = columns[i].pop().unwrap();
                let xy = self.xor(&x, &y);
                columns[i].push(self.xor(&xy, &z));
                let carry = self.majority(&x, &y, &z);
                if i + 1 < columns.len() {
                    columns[i + 1].push(carry);
                } else {
                    self.zero(carry);
                }
            }
        }
        let aa = columns.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
        let bb = columns.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
        self.add(&aa, &bb)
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
    /// Constrains Σ columns[i]·2^i ≡ 0 modulo 2^columns.len(): full adders
    /// reduce every column to two entries, then a ripple sum must be zero.
    /// Carries out of the top column do not affect the residue.
    pub fn zero_sum(&mut self, mut columns: Vec<Vec<Expr>>) {
        let width = columns.len();
        for i in 0..width {
            while columns[i].len() > 2 {
                let a = columns[i].pop().unwrap();
                let b = columns[i].pop().unwrap();
                let c = columns[i].pop().unwrap();
                let ab = self.xor(&a, &b);
                columns[i].push(self.xor(&ab, &c));
                if i + 1 < width {
                    let carry = self.majority(&a, &b, &c);
                    columns[i + 1].push(carry);
                }
            }
        }
        let mut carry = vec![];
        for (i, column) in columns.iter().enumerate() {
            let a = column.first().cloned().unwrap_or_default();
            let b = column.get(1).cloned().unwrap_or_default();
            let ab = self.xor(&a, &b);
            let sum = self.xor(&ab, &carry);
            if i + 1 < width {
                carry = self.majority(&a, &b, &carry);
            }
            self.zero(sum);
        }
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
    modulus_limbs: [u64; 4],
    pub(crate) table: BooleanTable,
}

#[inline]
const fn limbs_lt(a: [u64; 4], b: [u64; 4]) -> bool {
    if a[3] != b[3] {
        return a[3] < b[3];
    }
    if a[2] != b[2] {
        return a[2] < b[2];
    }
    if a[1] != b[1] {
        return a[1] < b[1];
    }
    a[0] < b[0]
}

#[inline]
const fn add_with_carry(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], u64) {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    let mut i = 0;
    while i < 4 {
        let t = a[i] as u128 + b[i] as u128 + carry;
        out[i] = t as u64;
        carry = t >> 64;
        i += 1;
    }
    (out, carry as u64)
}

#[inline]
const fn sub_with_borrow(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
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
    (out, borrow != 0)
}

#[inline]
pub(crate) fn reduce_limbs(mut x: [u64; 4], p: [u64; 4]) -> [u64; 4] {
    while !limbs_lt(x, p) {
        x = wrapping_sub(x, p);
    }
    x
}

const fn inv_mod_2_256(m: [u64; 4]) -> [u64; 4] {
    let mut x = m;
    let mut i = 0;
    while i < 7 {
        x = mul_low(x, wrapping_sub([2, 0, 0, 0], mul_low(m, x)));
        i += 1;
    }
    x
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
/// p^-1 modulo 2^256 for BASE_MODULUS.
const P_INVERSE: [u64; 4] = inv_mod_2_256(crate::BASE_MODULUS);
/// r^-1 modulo 2^256 for SCALAR_MODULUS.
const R_INVERSE: [u64; 4] = inv_mod_2_256(crate::SCALAR_MODULUS);

/// Standard-form `Fq` element from canonical `[u64; 4]` (< p) without Montgomery conversion.
/// Additive ops (`+`, `-`, `double`) preserve standard form; multiplying two standard-form
/// values yields `a*b*R^-1 mod p`, and multiplying by `FQ_R2` yields `a*b mod p` in standard form.
const FQ_R2: Fq = Fq::new_unchecked(FqConfig::R2);
const FR_R2: Fr = Fr::new_unchecked(FrConfig::R2);

#[inline(always)]
pub(crate) fn fq_mul_std(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let fa = Fq::new_unchecked(BigInt::new(a));
    let fb = Fq::new_unchecked(BigInt::new(b));
    ((fa * fb) * FQ_R2).0.0
}

#[inline(always)]
pub(crate) fn fr_mul_std(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let fa = Fr::new_unchecked(BigInt::new(a));
    let fb = Fr::new_unchecked(BigInt::new(b));
    ((fa * fb) * FR_R2).0.0
}

#[inline(always)]
fn div2_std_fq(x: Fq) -> Fq {
    let mut limbs = x.0.0;
    if limbs[0] & 1 == 1 {
        // BASE_MODULUS is odd and < 2^254, so x + p is even and < 2^255 (no carry out).
        limbs = wrapping_add(limbs, crate::BASE_MODULUS);
    }
    limbs[0] = (limbs[0] >> 1) | (limbs[1] << 63);
    limbs[1] = (limbs[1] >> 1) | (limbs[2] << 63);
    limbs[2] = (limbs[2] >> 1) | (limbs[3] << 63);
    limbs[3] >>= 1;
    Fq::new_unchecked(BigInt::new(limbs))
}

/// Signed wNAF representation of a positive integer `p` with window `w >= 2`:
/// returns `(shift, digit)` pairs with odd `digit` in `(-(1<<(w-1))..1<<(w-1))`
/// such that `Σ digit * 2^shift == p`.
fn wnaf_digits(p: &BigUint, w: usize) -> Vec<(usize, i64)> {
    let mut n = p.clone();
    let mut out = Vec::new();
    let half = 1i64 << (w - 1);
    let modulus = 1i64 << w;
    let mask = (modulus - 1) as u64;
    let mut shift = 0usize;
    while n > BigUint::ZERO {
        if n.bit(0) {
            let low = (n.to_u64_digits().first().copied().unwrap_or(0) & mask) as i64;
            let digit = if low >= half { low - modulus } else { low };
            if digit >= 0 {
                n -= digit as u64;
            } else {
                n += (-digit) as u64;
            }
            out.push((shift, digit));
        }
        n >>= 1;
        shift += 1;
    }
    out
}

/// Precompute odd multiples `{1, 3, 5, 7, 9, 11, 13, 15} * q` for `w = 5` wNAF.
#[allow(dead_code)]
fn odd_multiples_5(b: &mut BooleanBuilder, q: &[Expr]) -> [Vec<Expr>; 8] {
    let n = q.len();
    let shl_to = |shift: usize, len: usize| {
        let mut out = vec![vec![]; len];
        for (i, x) in q.iter().enumerate() {
            if i + shift < len && !x.is_empty() {
                out[i + shift] = x.clone();
            }
        }
        out
    };
    let q1 = q.to_vec();
    let q3 = b.add(&shl_to(0, n + 2), &shl_to(1, n + 2));
    let q5 = b.add(&shl_to(0, n + 3), &shl_to(2, n + 3));
    let q7 = b.sub(&shl_to(3, n + 3), &shl_to(0, n + 3));
    let q8 = shl_to(3, n + 4);
    let q9 = b.add(&q8, &shl_to(0, n + 4));
    let q11 = {
        let mut t = q3.clone();
        t.resize(n + 4, vec![]);
        b.add(&q8, &t)
    };
    let q13 = {
        let mut t = q5.clone();
        t.resize(n + 4, vec![]);
        b.add(&q8, &t)
    };
    let q15 = b.sub(&shl_to(4, n + 4), &shl_to(0, n + 4));
    [q1, q3, q5, q7, q9, q11, q13, q15]
}

/// Accumulate `±p * q` into `columns` (modulo `2^width`) using `w = 5` wNAF of `p`,
/// updating `fixed` for subtracted terms.
fn add_const_mul_wnaf(
    b: &mut BooleanBuilder,
    p: &BigUint,
    multiples: &[Vec<Expr>; 8],
    columns: &mut [Vec<Expr>],
    fixed: &mut BigUint,
    negate: bool,
) {
    let width = columns.len();
    let modulus = BigUint::from(1u32) << width;
    let one = b.one();
    for (shift, digit) in wnaf_digits(p, 5) {
        let idx = (digit.unsigned_abs() as usize - 1) / 2;
        let m = &multiples[idx];
        let max_bits = m.len().min(width - shift);
        for x in &m[max_bits..] {
            b.zero(x.clone());
        }
        if (digit > 0) ^ negate {
            for k in 0..max_bits {
                if !m[k].is_empty() {
                    columns[shift + k].push(m[k].clone());
                }
            }
        } else {
            for k in 0..max_bits {
                columns[shift + k].push(b.xor(&m[k], &one));
            }
            let term_max = ((BigUint::from(1u32) << max_bits) - 1u32) << shift;
            *fixed = (&*fixed + &modulus - (&term_max % &modulus)) % &modulus;
        }
    }
}

/// Pairwise-coprime CRT basis: M_0 = 2^80 plus 6 Fermat-type (2^d + 1) and
/// 12 Mersenne-type (2^d - 1) moduli. bit_length(M_0 * ∏ m_l) = 523 > 521 > log2(3p^2).
const CRT_FERMAT_D: [usize; 6] = [16, 24, 28, 30, 32, 33];
const CRT_MERSENNE_D: [usize; 12] = [7, 11, 13, 17, 19, 23, 25, 27, 29, 31, 37, 41];
const CRT_MOD80_BITS: usize = 80;
const CRT_MOD80_MOD: u128 = 1u128 << CRT_MOD80_BITS;

fn low_u128_mod_2_80(v: &BigUint) -> u128 {
    let digits = v.to_u64_digits();
    let d0 = digits.first().copied().unwrap_or(0) as u128;
    let d1 = digits.get(1).copied().unwrap_or(0) as u128;
    (d0 | (d1 << 64)) & (CRT_MOD80_MOD - 1)
}

fn odd_multiples_3(b: &mut BooleanBuilder, q: &[Expr]) -> Vec<Vec<Expr>> {
    let n = q.len();
    let shl_to = |shift: usize, len: usize| {
        let mut out = vec![vec![]; len];
        for (i, x) in q.iter().enumerate() {
            if i + shift < len && !x.is_empty() {
                out[i + shift] = x.clone();
            }
        }
        out
    };
    let q1 = q.to_vec();
    let q3 = b.add(&shl_to(0, n + 2), &shl_to(1, n + 2));
    vec![q1, q3]
}

fn odd_multiples_4(b: &mut BooleanBuilder, q: &[Expr]) -> Vec<Vec<Expr>> {
    let n = q.len();
    let shl_to = |shift: usize, len: usize| {
        let mut out = vec![vec![]; len];
        for (i, x) in q.iter().enumerate() {
            if i + shift < len && !x.is_empty() {
                out[i + shift] = x.clone();
            }
        }
        out
    };
    let q1 = q.to_vec();
    let q3 = b.add(&shl_to(0, n + 2), &shl_to(1, n + 2));
    let q5 = b.add(&shl_to(0, n + 3), &shl_to(2, n + 3));
    let q7 = b.sub(&shl_to(3, n + 3), &shl_to(0, n + 3));
    vec![q1, q3, q5, q7]
}

enum QMulPlan {
    Bits { neg: bool, shifts: Vec<usize> },
    Wnaf { w: usize, neg: bool, digits: Vec<(usize, i64)> },
}

fn best_q_mul_plan(p: &BigUint, m: u64, d: usize) -> QMulPlan {
    let vl = (p % m).to_u64_digits().first().copied().unwrap_or(0);
    assert!(vl > 0 && vl < m);
    let mut best_cost = usize::MAX;
    let mut best = QMulPlan::Bits { neg: false, shifts: vec![] };
    for (neg, v) in [(false, vl), (true, m - vl)] {
        let shifts: Vec<usize> = (0..(64 - v.leading_zeros() as usize))
            .filter(|&k| (v >> k) & 1 == 1)
            .collect();
        let c1 = shifts.len() * d;
        if c1 < best_cost {
            best_cost = c1;
            best = QMulPlan::Bits { neg, shifts };
        }
        let v_big = BigUint::from(v);
        for w in [3usize, 4usize] {
            let digits = wnaf_digits(&v_big, w);
            let pre = if w == 3 { d } else { 3 * d };
            let cw = pre + digits.len() * d;
            if cw < best_cost {
                best_cost = cw;
                best = QMulPlan::Wnaf { w, neg, digits };
            }
        }
    }
    best
}

fn mul_trunc_80(b: &mut BooleanBuilder, x: &[Expr], y: &[Expr]) -> Vec<Expr> {
    let z0 = b.mul_crt(&x[..40], &y[..40]);
    let mut cols = vec![Vec::new(); CRT_MOD80_BITS];
    for (k, x) in z0.iter().take(CRT_MOD80_BITS).enumerate() {
        if !x.is_empty() {
            cols[k].push(x.clone());
        }
    }
    for i in 0..40 {
        for j in 0..(40 - i) {
            let p1 = b.and(&x[i], &y[40 + j]);
            if !p1.is_empty() {
                cols[40 + i + j].push(p1);
            }
            let p2 = b.and(&x[40 + i], &y[j]);
            if !p2.is_empty() {
                cols[40 + i + j].push(p2);
            }
        }
    }
    for i in 0..CRT_MOD80_BITS {
        while cols[i].len() > 2 {
            let u = cols[i].pop().unwrap();
            let v = cols[i].pop().unwrap();
            let w = cols[i].pop().unwrap();
            let uv = b.xor(&u, &v);
            cols[i].push(b.xor(&uv, &w));
            if i + 1 < CRT_MOD80_BITS {
                let carry = b.majority(&u, &v, &w);
                cols[i + 1].push(carry);
            }
        }
    }
    let aa = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
    let bb = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
    b.add_trunc(&aa, &bb)
}

fn push_neg_mul_trunc_80(
    b: &mut BooleanBuilder,
    x: &[Expr],
    y: &[Expr],
    cols: &mut [Vec<Expr>],
    fixed: &mut u128,
) {
    let one = b.one();
    let mask = CRT_MOD80_MOD - 1;
    let z0 = b.mul_crt(&x[..40], &y[..40]);
    for (k, bit) in z0.iter().take(CRT_MOD80_BITS).enumerate() {
        if !bit.is_empty() {
            cols[k].push(b.xor(bit, &one));
            *fixed = (*fixed + CRT_MOD80_MOD - (1u128 << k)) & mask;
        }
    }
    for i in 0..40 {
        for j in 0..(40 - i) {
            let pos = 40 + i + j;
            let p1 = b.and(&x[i], &y[40 + j]);
            if !p1.is_empty() {
                cols[pos].push(b.xor(&p1, &one));
                *fixed = (*fixed + CRT_MOD80_MOD - (1u128 << pos)) & mask;
            }
            let p2 = b.and(&x[40 + i], &y[j]);
            if !p2.is_empty() {
                cols[pos].push(b.xor(&p2, &one));
                *fixed = (*fixed + CRT_MOD80_MOD - (1u128 << pos)) & mask;
            }
        }
    }
}

fn add_const_wnaf_mod_2_80(
    b: &mut BooleanBuilder,
    val: u128,
    multiples: &[Vec<Expr>],
    w: usize,
    cols: &mut [Vec<Expr>],
    fixed: &mut u128,
) {
    let one = b.one();
    let mask = CRT_MOD80_MOD - 1;
    for (shift, digit) in wnaf_digits(&BigUint::from(val), w) {
        if shift >= CRT_MOD80_BITS {
            continue;
        }
        let idx = (digit.unsigned_abs() as usize - 1) / 2;
        let m = &multiples[idx];
        let max_bits = m.len().min(CRT_MOD80_BITS - shift);
        if digit > 0 {
            for k in 0..max_bits {
                if !m[k].is_empty() {
                    cols[shift + k].push(m[k].clone());
                }
            }
        } else {
            for k in 0..max_bits {
                cols[shift + k].push(b.xor(&m[k], &one));
            }
            let term_max = (((1u128 << max_bits) - 1) << shift) & mask;
            *fixed = (*fixed + CRT_MOD80_MOD - term_max) & mask;
        }
    }
}

fn fold_mersenne(b: &mut BooleanBuilder, v: &[Expr], d: usize) -> Vec<Expr> {
    let mut cols = vec![Vec::new(); d];
    for (i, x) in v.iter().enumerate() {
        if !x.is_empty() {
            cols[i % d].push(x.clone());
        }
    }
    loop {
        let mut changed = false;
        for i in 0..d {
            while cols[i].len() > 2 {
                let x = cols[i].pop().unwrap();
                let y = cols[i].pop().unwrap();
                let z = cols[i].pop().unwrap();
                let xy = b.xor(&x, &y);
                cols[i].push(b.xor(&xy, &z));
                let carry = b.majority(&x, &y, &z);
                cols[(i + 1) % d].push(carry);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let aa = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
    let bb = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
    let s = b.add_with_carry(&aa, &bb);
    let mut c = s[d].clone();
    let mut out = Vec::with_capacity(d);
    for (i, si) in s[..d].iter().enumerate() {
        out.push(b.xor(si, &c));
        if i + 1 < d {
            c = b.and(si, &c);
        }
    }
    out
}

fn fold_fermat_nw(b: &mut BooleanBuilder, v: &[Expr], d: usize) -> Vec<Expr> {
    let m = (1u64 << d) + 1;
    let one = b.one();
    let w = d + 5;
    let mut cols = vec![Vec::new(); w];
    let mut fixed = 0u64;
    for (i, x) in v.iter().enumerate() {
        if x.is_empty() {
            continue;
        }
        let k = i / d;
        let r = i % d;
        if k % 2 == 0 {
            cols[r].push(x.clone());
        } else {
            cols[r].push(b.xor(x, &one));
            fixed = (fixed + m - (1u64 << r)) % m;
        }
    }
    for (i, col) in cols.iter_mut().take(d + 1).enumerate() {
        if (fixed >> i) & 1 == 1 {
            col.push(one.clone());
        }
    }
    for i in 0..w {
        while cols[i].len() > 2 {
            let x = cols[i].pop().unwrap();
            let y = cols[i].pop().unwrap();
            let z = cols[i].pop().unwrap();
            let xy = b.xor(&x, &y);
            cols[i].push(b.xor(&xy, &z));
            if i + 1 < w {
                let carry = b.majority(&x, &y, &z);
                cols[i + 1].push(carry);
            }
        }
    }
    let aa = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
    let bb = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
    let s = b.add_trunc(&aa, &bb);
    let mut not_borrow = one.clone();
    let mut diff = Vec::with_capacity(d);
    for i in 0..d {
        let ci = if i < 5 { s[d + i].clone() } else { vec![] };
        let nb = b.xor(&ci, &one);
        let ab = b.xor(&s[i], &nb);
        diff.push(b.xor(&ab, &not_borrow));
        not_borrow = b.majority(&s[i], &nb, &not_borrow);
    }
    let mut c = b.xor(&not_borrow, &one);
    let mut out = Vec::with_capacity(d + 1);
    for di in &diff {
        out.push(b.xor(di, &c));
        c = b.and(di, &c);
    }
    out.push(c);
    out
}

fn fold_fermat_sum(b: &mut BooleanBuilder, sum_bits: &[Expr], d: usize) -> Vec<Expr> {
    let one = b.one();
    let mut not_borrow = one.clone();
    let mut diff = Vec::with_capacity(d);
    for i in 0..d {
        let ci = if i < 2 { sum_bits[d + i].clone() } else { vec![] };
        let nb = b.xor(&ci, &one);
        let ab = b.xor(&sum_bits[i], &nb);
        diff.push(b.xor(&ab, &not_borrow));
        not_borrow = b.majority(&sum_bits[i], &nb, &not_borrow);
    }
    let mut c = b.xor(&not_borrow, &one);
    let mut out = Vec::with_capacity(d + 1);
    for di in &diff {
        out.push(b.xor(di, &c));
        c = b.and(di, &c);
    }
    out.push(c);
    out
}

fn mul_fermat(b: &mut BooleanBuilder, x: &[Expr], y: &[Expr], d: usize) -> (Vec<Expr>, Vec<Expr>, Vec<Expr>, Expr) {
    let prod = b.mul_crt(&x[..d], &y[..d]);
    let xh = &x[d];
    let yh = &y[d];
    let neg_x = if !xh.is_empty() {
        y[..d].iter().map(|bit| b.and(xh, bit)).collect()
    } else {
        vec![]
    };
    let neg_y = if !yh.is_empty() {
        x[..d].iter().map(|bit| b.and(yh, bit)).collect()
    } else {
        vec![]
    };
    let pos0 = if !xh.is_empty() && !yh.is_empty() {
        b.and(xh, yh)
    } else {
        vec![]
    };
    (prod, neg_x, neg_y, pos0)
}

fn push_pos_mersenne(cols: &mut [Vec<Expr>], exprs: &[Expr], d: usize, shift: usize) {
    for (i, x) in exprs.iter().enumerate() {
        if !x.is_empty() {
            cols[(i + shift) % d].push(x.clone());
        }
    }
}

fn push_neg_mersenne(
    b: &mut BooleanBuilder,
    cols: &mut [Vec<Expr>],
    exprs: &[Expr],
    d: usize,
    fixed: &mut u64,
    shift: usize,
) {
    let m = (1u64 << d) - 1;
    let one = b.one();
    for (i, x) in exprs.iter().enumerate() {
        if !x.is_empty() {
            let pos = (i + shift) % d;
            cols[pos].push(b.xor(x, &one));
            *fixed = (*fixed + m - (1u64 << pos)) % m;
        }
    }
}

fn check_mersenne_zero(b: &mut BooleanBuilder, mut cols: Vec<Vec<Expr>>, d: usize, fixed: u64) {
    let one = b.one();
    for (i, col) in cols.iter_mut().enumerate() {
        if (fixed >> i) & 1 == 1 {
            col.push(one.clone());
        }
    }
    loop {
        let mut changed = false;
        for i in 0..d {
            while cols[i].len() > 2 {
                let x = cols[i].pop().unwrap();
                let y = cols[i].pop().unwrap();
                let z = cols[i].pop().unwrap();
                let xy = b.xor(&x, &y);
                cols[i].push(b.xor(&xy, &z));
                let carry = b.majority(&x, &y, &z);
                cols[(i + 1) % d].push(carry);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let aa = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
    let bb = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
    let s = b.add_with_carry(&aa, &bb);
    let mut c = s[d].clone();
    let mut v = Vec::with_capacity(d);
    for (i, si) in s[..d].iter().enumerate() {
        v.push(b.xor(si, &c));
        if i + 1 < d {
            c = b.and(si, &c);
        }
    }
    for vi in &v[1..] {
        let diff = b.xor(vi, &v[0]);
        b.zero(diff);
    }
}

fn push_signed_fermat(
    b: &mut BooleanBuilder,
    cols: &mut [Vec<Expr>],
    exprs: &[Expr],
    d: usize,
    fixed: &mut u64,
    negate: bool,
    shift: usize,
) {
    let m = (1u64 << d) + 1;
    let one = b.one();
    for (i, x) in exprs.iter().enumerate() {
        if x.is_empty() {
            continue;
        }
        let idx = i + shift;
        let k = idx / d;
        let r = idx % d;
        let sign_neg = (k % 2 == 1) ^ negate;
        if !sign_neg {
            cols[r].push(x.clone());
        } else {
            cols[r].push(b.xor(x, &one));
            *fixed = (*fixed + m - (1u64 << r)) % m;
        }
    }
}

fn check_fermat_zero(b: &mut BooleanBuilder, mut cols: Vec<Vec<Expr>>, d: usize, mut fixed: u64) {
    let m = (1u64 << d) + 1;
    let one = b.one();
    loop {
        let mut changed = false;
        for i in 0..d {
            while cols[i].len() > 2 {
                let x = cols[i].pop().unwrap();
                let y = cols[i].pop().unwrap();
                let z = cols[i].pop().unwrap();
                let xy = b.xor(&x, &y);
                cols[i].push(b.xor(&xy, &z));
                let c = b.majority(&x, &y, &z);
                if i + 1 < d {
                    cols[i + 1].push(c);
                } else {
                    cols[0].push(b.xor(&c, &one));
                    fixed = (fixed + m - 1) % m;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let aa = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect::<Vec<_>>();
    let bb = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect::<Vec<_>>();
    let sum_ab = b.add_with_carry(&aa, &bb);
    let mut carry = vec![];
    let mut s = Vec::with_capacity(d + 2);
    for (i, si) in sum_ab.iter().enumerate() {
        if (fixed >> i) & 1 == 1 {
            let ab = b.xor(si, &one);
            s.push(b.xor(&ab, &carry));
            carry = b.majority(si, &one, &carry);
        } else {
            s.push(b.xor(si, &carry));
            carry = b.and(si, &carry);
        }
    }
    s.push(carry);
    let d0 = b.xor(&s[0], &s[d]);
    b.zero(d0);
    let d1 = b.xor(&s[1], &s[d + 1]);
    b.zero(d1);
    for si in &s[2..d] {
        b.zero(si.clone());
    }
}

fn push_q_mul_mersenne(
    b: &mut BooleanBuilder,
    ql: &[Expr],
    plan: &QMulPlan,
    cols: &mut [Vec<Expr>],
    d: usize,
    fixed: &mut u64,
) {
    match plan {
        QMulPlan::Bits { neg, shifts } => {
            for &sh in shifts {
                if !neg {
                    push_pos_mersenne(cols, ql, d, sh);
                } else {
                    push_neg_mersenne(b, cols, ql, d, fixed, sh);
                }
            }
        }
        QMulPlan::Wnaf { w, neg, digits } => {
            let qm = if *w == 3 { odd_multiples_3(b, ql) } else { odd_multiples_4(b, ql) };
            for &(sh, dig) in digits {
                let idx = (dig.unsigned_abs() as usize - 1) / 2;
                let is_neg = (dig < 0) ^ *neg;
                if !is_neg {
                    push_pos_mersenne(cols, &qm[idx], d, sh);
                } else {
                    push_neg_mersenne(b, cols, &qm[idx], d, fixed, sh);
                }
            }
        }
    }
}

fn push_q_mul_fermat(
    b: &mut BooleanBuilder,
    ql: &[Expr],
    plan: &QMulPlan,
    cols: &mut [Vec<Expr>],
    d: usize,
    fixed: &mut u64,
) {
    match plan {
        QMulPlan::Bits { neg, shifts } => {
            for &sh in shifts {
                push_signed_fermat(b, cols, ql, d, fixed, *neg, sh);
            }
        }
        QMulPlan::Wnaf { w, neg, digits } => {
            let qm = if *w == 3 { odd_multiples_3(b, ql) } else { odd_multiples_4(b, ql) };
            for &(sh, dig) in digits {
                let idx = (dig.unsigned_abs() as usize - 1) / 2;
                let is_neg = (dig < 0) ^ *neg;
                push_signed_fermat(b, cols, &qm[idx], d, fixed, is_neg, sh);
            }
        }
    }
}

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
    pub(crate) fn builder() -> BooleanBuilder {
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
        for (i, x) in v.iter_mut().enumerate() {
            let bits = if i == 4 || i == 5 { 255 } else { 254 };
            for bit in &mut x[bits..] { b.zero(bit.clone()); bit.clear(); }
        }
        let (a0, a1, b0, b1) = (&v[0][..254], &v[1][..254], &v[2][..254], &v[3][..254]);
        let (q0, q1) = (&v[4][..255], &v[5][..255]);
        let (r0, r1) = (&v[6][..254], &v[7][..254]);
        let one = b.one();

        // Channel M_0 = 2^80 exact truncated check.
        let a_80 = mul_trunc_80(&mut b, &a0[..80], &b0[..80]);
        let a_80 = b.materialize(a_80, 8);
        let bb_80 = mul_trunc_80(&mut b, &a1[..80], &b1[..80]);
        let bb_80 = b.materialize(bb_80, 8);
        let s_80 = b.add_trunc(&a0[..80], &a1[..80]);
        let t_80 = b.add_trunc(&b0[..80], &b1[..80]);
        let p80 = low_u128_mod_2_80(&p);
        let p2_80 = low_u128_mod_2_80(&(&p * &p));

        let mut cols0_80 = vec![Vec::new(); CRT_MOD80_BITS];
        let mut fixed0_80 = (CRT_MOD80_MOD - p2_80) & (CRT_MOD80_MOD - 1);
        for k in 0..CRT_MOD80_BITS {
            if !bb_80[k].is_empty() { cols0_80[k].push(bb_80[k].clone()); }
            if !r0[k].is_empty() { cols0_80[k].push(r0[k].clone()); }
            if !a_80[k].is_empty() {
                cols0_80[k].push(b.xor(&a_80[k], &one));
                fixed0_80 = (fixed0_80 + CRT_MOD80_MOD - (1u128 << k)) & (CRT_MOD80_MOD - 1);
            }
        }
        let q0_80m = odd_multiples_4(&mut b, &q0[..80]);
        add_const_wnaf_mod_2_80(&mut b, p80, &q0_80m, 4, &mut cols0_80, &mut fixed0_80);
        for (k, col) in cols0_80.iter_mut().enumerate() {
            if (fixed0_80 >> k) & 1 == 1 { col.push(one.clone()); }
        }
        b.zero_sum(cols0_80);

        let mut cols1_80 = vec![Vec::new(); CRT_MOD80_BITS];
        for k in 0..CRT_MOD80_BITS {
            if !a_80[k].is_empty() { cols1_80[k].push(a_80[k].clone()); }
            if !bb_80[k].is_empty() { cols1_80[k].push(bb_80[k].clone()); }
            if !r1[k].is_empty() { cols1_80[k].push(r1[k].clone()); }
        }
        let mut fixed1_80 = 0u128;
        push_neg_mul_trunc_80(&mut b, &s_80, &t_80, &mut cols1_80, &mut fixed1_80);
        let q1_80m = odd_multiples_4(&mut b, &q1[..80]);
        add_const_wnaf_mod_2_80(&mut b, p80, &q1_80m, 4, &mut cols1_80, &mut fixed1_80);
        for (k, col) in cols1_80.iter_mut().enumerate() {
            if (fixed1_80 >> k) & 1 == 1 { col.push(one.clone()); }
        }
        b.zero_sum(cols1_80);

        // Shared pre-fold mod 2^64 - 1 for Fermat d in {16, 32}.
        let a0_64 = fold_mersenne(&mut b, a0, 64);
        let a1_64 = fold_mersenne(&mut b, a1, 64);
        let b0_64 = fold_mersenne(&mut b, b0, 64);
        let b1_64 = fold_mersenne(&mut b, b1, 64);
        let q0_64 = fold_mersenne(&mut b, q0, 64);
        let q1_64 = fold_mersenne(&mut b, q1, 64);

        let p_sq = &p * &p;
        for d in CRT_FERMAT_D {
            let m = (1u64 << d) + 1;
            let p2l = (&p_sq % m).to_u64_digits().first().copied().unwrap_or(0);
            let qplan = best_q_mul_plan(&p, m, d);
            let (sa0, sa1, sb0, sb1, sq0, sq1) = if d == 16 || d == 32 {
                (&a0_64[..], &a1_64[..], &b0_64[..], &b1_64[..], &q0_64[..], &q1_64[..])
            } else {
                (a0, a1, b0, b1, q0, q1)
            };
            let a0l = fold_fermat_nw(&mut b, sa0, d);
            let a0l = b.materialize(a0l, 16);
            let a1l = fold_fermat_nw(&mut b, sa1, d);
            let a1l = b.materialize(a1l, 16);
            let b0l = fold_fermat_nw(&mut b, sb0, d);
            let b0l = b.materialize(b0l, 16);
            let b1l = fold_fermat_nw(&mut b, sb1, d);
            let b1l = b.materialize(b1l, 16);
            let q0l = fold_fermat_nw(&mut b, sq0, d);
            let q0l = b.materialize(q0l, 16);
            let q1l = fold_fermat_nw(&mut b, sq1, d);
            let q1l = b.materialize(q1l, 16);
            let (al, al_nx, al_ny, al_p0) = mul_fermat(&mut b, &a0l, &b0l, d);
            let al = b.materialize(al, 8);
            let (bbl, bbl_nx, bbl_ny, bbl_p0) = mul_fermat(&mut b, &a1l, &b1l, d);
            let bbl = b.materialize(bbl, 8);
            let sl_sum = b.add_with_carry(&a0l, &a1l);
            let sl = fold_fermat_sum(&mut b, &sl_sum, d);
            let tl_sum = b.add_with_carry(&b0l, &b1l);
            let tl = fold_fermat_sum(&mut b, &tl_sum, d);

            let mut c0 = vec![Vec::new(); d];
            let mut f0 = (m - p2l) % m;
            push_signed_fermat(&mut b, &mut c0, &bbl, d, &mut f0, false, 0);
            push_signed_fermat(&mut b, &mut c0, &bbl_nx, d, &mut f0, true, 0);
            push_signed_fermat(&mut b, &mut c0, &bbl_ny, d, &mut f0, true, 0);
            if !bbl_p0.is_empty() { c0[0].push(bbl_p0.clone()); }
            push_signed_fermat(&mut b, &mut c0, r0, d, &mut f0, false, 0);
            push_signed_fermat(&mut b, &mut c0, &al, d, &mut f0, true, 0);
            push_signed_fermat(&mut b, &mut c0, &al_nx, d, &mut f0, false, 0);
            push_signed_fermat(&mut b, &mut c0, &al_ny, d, &mut f0, false, 0);
            if !al_p0.is_empty() {
                c0[0].push(b.xor(&al_p0, &one));
                f0 = (f0 + m - 1) % m;
            }
            push_q_mul_fermat(&mut b, &q0l, &qplan, &mut c0, d, &mut f0);
            check_fermat_zero(&mut b, c0, d, f0);

            let mut c1 = vec![Vec::new(); d];
            let mut f1 = 0u64;
            push_signed_fermat(&mut b, &mut c1, &al, d, &mut f1, false, 0);
            push_signed_fermat(&mut b, &mut c1, &al_nx, d, &mut f1, true, 0);
            push_signed_fermat(&mut b, &mut c1, &al_ny, d, &mut f1, true, 0);
            if !al_p0.is_empty() { c1[0].push(al_p0); }
            push_signed_fermat(&mut b, &mut c1, &bbl, d, &mut f1, false, 0);
            push_signed_fermat(&mut b, &mut c1, &bbl_nx, d, &mut f1, true, 0);
            push_signed_fermat(&mut b, &mut c1, &bbl_ny, d, &mut f1, true, 0);
            if !bbl_p0.is_empty() { c1[0].push(bbl_p0); }
            push_signed_fermat(&mut b, &mut c1, r1, d, &mut f1, false, 0);
            let h = d.div_ceil(2);
            let z0 = b.mul_crt(&sl[..h], &tl[..h]);
            let z2 = b.mul_crt(&sl[h..d], &tl[h..d]);
            let widen = |v: &[Expr], len: usize| {
                let mut o = v.to_vec();
                o.resize(len, vec![]);
                o
            };
            let aa = b.add_with_carry(&widen(&sl[..h], h), &widen(&sl[h..d], h));
            let bb = b.add_with_carry(&widen(&tl[..h], h), &widen(&tl[h..d], h));
            let zz = b.mul_crt(&aa, &bb);
            push_signed_fermat(&mut b, &mut c1, &z0, d, &mut f1, true, 0);
            push_signed_fermat(&mut b, &mut c1, &z2, d, &mut f1, true, 2 * h);
            push_signed_fermat(&mut b, &mut c1, &zz, d, &mut f1, true, h);
            push_signed_fermat(&mut b, &mut c1, &z0, d, &mut f1, false, h);
            push_signed_fermat(&mut b, &mut c1, &z2, d, &mut f1, false, h);
            let sh = &sl[d];
            let th = &tl[d];
            if !sh.is_empty() {
                for (idx, bit) in tl[..d].iter().enumerate() {
                    let prod = b.and(sh, bit);
                    if !prod.is_empty() { c1[idx].push(prod); }
                }
            }
            if !th.is_empty() {
                for (idx, bit) in sl[..d].iter().enumerate() {
                    let prod = b.and(th, bit);
                    if !prod.is_empty() { c1[idx].push(prod); }
                }
            }
            if !sh.is_empty() && !th.is_empty() {
                let p0 = b.and(sh, th);
                if !p0.is_empty() {
                    c1[0].push(b.xor(&p0, &one));
                    f1 = (f1 + m - 1) % m;
                }
            }
            push_q_mul_fermat(&mut b, &q1l, &qplan, &mut c1, d, &mut f1);
            check_fermat_zero(&mut b, c1, d, f1);
        }

        for d in CRT_MERSENNE_D {
            let m = (1u64 << d) - 1;
            let p2l = (&p_sq % m).to_u64_digits().first().copied().unwrap_or(0);
            let qplan = best_q_mul_plan(&p, m, d);
            let a0l = fold_mersenne(&mut b, a0, d);
            let a0l = b.materialize(a0l, 16);
            let a1l = fold_mersenne(&mut b, a1, d);
            let a1l = b.materialize(a1l, 16);
            let b0l = fold_mersenne(&mut b, b0, d);
            let b0l = b.materialize(b0l, 16);
            let b1l = fold_mersenne(&mut b, b1, d);
            let b1l = b.materialize(b1l, 16);
            let q0l = fold_mersenne(&mut b, q0, d);
            let q0l = b.materialize(q0l, 16);
            let q1l = fold_mersenne(&mut b, q1, d);
            let q1l = b.materialize(q1l, 16);
            let al = b.mul_crt(&a0l, &b0l);
            let al = b.materialize(al, 8);
            let bbl = b.mul_crt(&a1l, &b1l);
            let bbl = b.materialize(bbl, 8);
            let sl_sum = b.add_with_carry(&a0l, &a1l);
            let mut c = sl_sum[d].clone();
            let mut sl = Vec::with_capacity(d);
            for (i, si) in sl_sum[..d].iter().enumerate() {
                sl.push(b.xor(si, &c));
                if i + 1 < d { c = b.and(si, &c); }
            }
            let tl_sum = b.add_with_carry(&b0l, &b1l);
            let mut c = tl_sum[d].clone();
            let mut tl = Vec::with_capacity(d);
            for (i, si) in tl_sum[..d].iter().enumerate() {
                tl.push(b.xor(si, &c));
                if i + 1 < d { c = b.and(si, &c); }
            }

            let mut c0 = vec![Vec::new(); d];
            let mut f0 = (m - p2l) % m;
            push_pos_mersenne(&mut c0, &bbl, d, 0);
            push_pos_mersenne(&mut c0, r0, d, 0);
            push_neg_mersenne(&mut b, &mut c0, &al, d, &mut f0, 0);
            push_q_mul_mersenne(&mut b, &q0l, &qplan, &mut c0, d, &mut f0);
            check_mersenne_zero(&mut b, c0, d, f0);

            let mut c1 = vec![Vec::new(); d];
            let mut f1 = 0u64;
            push_pos_mersenne(&mut c1, &al, d, 0);
            push_pos_mersenne(&mut c1, &bbl, d, 0);
            push_pos_mersenne(&mut c1, r1, d, 0);
            if d >= 16 {
                let h = d.div_ceil(2);
                let z0 = b.mul_crt(&sl[..h], &tl[..h]);
                let z2 = b.mul_crt(&sl[h..], &tl[h..]);
                let widen = |v: &[Expr], len: usize| {
                    let mut o = v.to_vec();
                    o.resize(len, vec![]);
                    o
                };
                let aa = b.add_with_carry(&widen(&sl[..h], h), &widen(&sl[h..], h));
                let bb = b.add_with_carry(&widen(&tl[..h], h), &widen(&tl[h..], h));
                let zz = b.mul_crt(&aa, &bb);
                push_neg_mersenne(&mut b, &mut c1, &z0, d, &mut f1, 0);
                push_neg_mersenne(&mut b, &mut c1, &z2, d, &mut f1, 2 * h);
                push_neg_mersenne(&mut b, &mut c1, &zz, d, &mut f1, h);
                push_pos_mersenne(&mut c1, &z0, d, h);
                push_pos_mersenne(&mut c1, &z2, d, h);
            } else {
                for (i, xi) in sl.iter().enumerate() {
                    for (j, yj) in tl.iter().enumerate() {
                        let prod = b.and(xi, yj);
                        if !prod.is_empty() {
                            let pos = (i + j) % d;
                            c1[pos].push(b.xor(&prod, &one));
                            f1 = (f1 + m - (1u64 << pos)) % m;
                        }
                    }
                }
            }
            push_q_mul_mersenne(&mut b, &q1l, &qplan, &mut c1, d, &mut f1);
            check_mersenne_zero(&mut b, c1, d, f1);
        }
        b
    }
    pub fn new() -> Self { Self { table: Self::builder().finish() } }
    pub fn geometry() -> usize { Self::builder().gates.len() }
    pub fn evaluate_fixed(inputs: &[u64; 16]) -> [u64; 8] {
        let f: [Fq; 4] = std::array::from_fn(|i| {
            let x = reduce_limbs(inputs[4 * i..4 * i + 4].try_into().unwrap(), crate::BASE_MODULUS);
            Fq::new_unchecked(BigInt::new(x))
        });
        // Direct standard-form Karatsuba: 5 Montgomery muls instead of 9 (4 from_bigint + 3 mul + 2 into_bigint).
        let ac = f[0] * f[2];
        let bd = f[1] * f[3];
        let r0 = ((ac - bd) * FQ_R2).0.0;
        let r1 = (((f[0] + f[1]) * (f[2] + f[3]) - ac - bd) * FQ_R2).0.0;
        std::array::from_fn(|i| if i < 4 { r0[i] } else { r1[i - 4] })
    }
    pub fn evaluate(inputs: &[u64]) -> Vec<u64> {
        assert_eq!(inputs.len(), 16);
        Self::evaluate_fixed(inputs.try_into().unwrap()).to_vec()
    }
    /// Quotients and remainders modulo p of x = p² + ac - bd and y = ad + bc.
    pub fn advice(inputs: &[u64]) -> ([u64; 8], [u64; 8]) {
        assert_eq!(inputs.len(),16);
        // Auxiliary fallback reduces malformed values; raw slots stay untouched.
        let v: [[u64; 4]; 4] = std::array::from_fn(|i| {
            reduce_limbs(inputs[4 * i..4 * i + 4].try_into().unwrap(), crate::BASE_MODULUS)
        });
        let f = v.map(|x| Fq::new_unchecked(BigInt::new(x)));
        let ac = f[0] * f[2];
        let bd = f[1] * f[3];
        let r0 = ((ac - bd) * FQ_R2).0.0;
        let r1 = (((f[0] + f[1]) * (f[2] + f[3]) - ac - bd) * FQ_R2).0.0;
        // x - r0 and y - r1 are multiples of the odd p with quotients below
        // 2p < 2^256, so the low 256 bits and p^-1 mod 2^256 determine them.
        let x_ac = mul_low(v[0], v[2]);
        let x_bd = mul_low(v[1], v[3]);
        let x = wrapping_sub(wrapping_add(P_SQUARED_LOW, x_ac), x_bd);
        let y = wrapping_sub(
            wrapping_sub(
                mul_low(wrapping_add(v[0], v[1]), wrapping_add(v[2], v[3])),
                x_ac,
            ),
            x_bd,
        );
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
    pub(crate) fn builder() -> BooleanBuilder {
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
    pub fn evaluate_fixed(inputs: &[u64; 8]) -> [u64; 8] {
        let v0 = reduce_limbs(inputs[..4].try_into().unwrap(), crate::BASE_MODULUS);
        let v1 = reduce_limbs(inputs[4..8].try_into().unwrap(), crate::BASE_MODULUS);
        let f0 = Fq::new_unchecked(BigInt::new(v0));
        let f1 = Fq::new_unchecked(BigInt::new(v1));
        let nine_f0 = f0.double().double().double() + f0;
        let nine_f1 = f1.double().double().double() + f1;
        let r0 = (nine_f0 - f1).0.0;
        let r1 = (f0 + nine_f1).0.0;
        std::array::from_fn(|i| if i < 4 { r0[i] } else { r1[i - 4] })
    }
    pub fn evaluate(inputs: &[u64]) -> Vec<u64> {
        Self::advice(inputs).1.to_vec()
    }
    /// Quotients (each at most nine) and canonical remainders of both numerators.
    /// Auxiliary fallback reduces malformed values; raw slots stay untouched.
    pub fn advice(inputs: &[u64]) -> ([u64; 2], [u64; 8]) {
        assert_eq!(inputs.len(), 8);
        let v0 = reduce_limbs(inputs[..4].try_into().unwrap(), crate::BASE_MODULUS);
        let v1 = reduce_limbs(inputs[4..8].try_into().unwrap(), crate::BASE_MODULUS);
        let f0 = Fq::new_unchecked(BigInt::new(v0));
        let f1 = Fq::new_unchecked(BigInt::new(v1));
        let nine_f0 = f0.double().double().double() + f0;
        let nine_f1 = f1.double().double().double() + f1;
        let r0 = (nine_f0 - f1).0.0;
        let r1 = (f0 + nine_f1).0.0;
        // 9·v0 + p - v1 - r0 = q0·p and v0 + 9·v1 - r1 = q1·p with q0, q1 <= 9 < 2^64,
        // so the low 64 bits and p^-1 mod 2^64 determine both quotients exactly.
        let q0 = v0[0]
            .wrapping_mul(9)
            .wrapping_add(crate::BASE_MODULUS[0])
            .wrapping_sub(v1[0])
            .wrapping_sub(r0[0])
            .wrapping_mul(P_INVERSE[0]);
        let q1 = v0[0]
            .wrapping_add(v1[0].wrapping_mul(9))
            .wrapping_sub(r1[0])
            .wrapping_mul(P_INVERSE[0]);
        let r = std::array::from_fn(|i| if i < 4 { r0[i] } else { r1[i - 4] });
        ([q0, q1], r)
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

/// One canonical output r of an exact Fq linear relation over canonical inputs x:
/// divisor·r ≡ Σ coefficient·x (mod p).
pub(crate) struct Combination {
    pub divisor: u64,
    pub terms: &'static [(usize, i64)],
}
impl Combination {
    /// Magnitude sums of the negative and of the positive coefficients.
    fn sums(&self) -> (u64, u64) {
        self.terms.iter().fold((0, 0), |(n, s), &(_, c)| {
            if c < 0 { (n + c.unsigned_abs(), s) } else { (n, s + c as u64) }
        })
    }
    /// K = Σ|negative| + divisor: honest quotients lie in [0, Σpositive + K).
    fn offset(&self) -> u64 {
        self.sums().0 + self.divisor
    }
    pub(crate) fn quotient_bits(&self) -> usize {
        (u64::BITS - (self.sums().1 + self.offset() - 1).leading_zeros()) as usize
    }
}

/// Signed powers of two (exponent, negative) summing to c, non-adjacent form.
fn signed_digits(mut c: u64) -> Vec<(usize, bool)> {
    let mut digits = Vec::new();
    let mut e = 0;
    while c != 0 {
        if c & 1 == 1 {
            let negative = c & 3 == 3;
            digits.push((e, negative));
            c = if negative { c + 1 } else { c - 1 };
        }
        c >>= 1;
        e += 1;
    }
    digits
}

/// Toom-3 evaluations of a0 + a1·v + a2·v² at 1, -1 and u, u² = -1.
/// Inputs a0.c0, a0.c1, a1.c0, a1.c1, a2.c0, a2.c1; A(u) = (a0 - a2) + u·a1.
pub(crate) static FP6_EVALUATION: [Combination; 6] = [
    Combination { divisor: 1, terms: &[(0, 1), (2, 1), (4, 1)] },
    Combination { divisor: 1, terms: &[(1, 1), (3, 1), (5, 1)] },
    Combination { divisor: 1, terms: &[(0, 1), (2, -1), (4, 1)] },
    Combination { divisor: 1, terms: &[(1, 1), (3, -1), (5, 1)] },
    Combination { divisor: 1, terms: &[(0, 1), (3, -1), (4, -1)] },
    Combination { divisor: 1, terms: &[(1, 1), (2, 1), (5, -1)] },
];

/// Fp6 product (v³ = 9+u) from the Fp2 products of the evaluations at
/// 0, 1, -1, u and ∞: inputs P0, P1, P-1, Pu, P∞ (c0, c1 each), outputs r0, r1, r2.
/// With c(x) the degree-4 product, c2 = (P1+P-1)/2 - P0 - P∞, c1 + c3 = (P1-P-1)/2,
/// c1 - c3 = -u(Pu - c0 + c2 - c4), then r0 = c0 + ξc3, r1 = c1 + ξc4, r2 = c2.
pub(crate) static FP6_INTERPOLATION: [Combination; 6] = [
    Combination { divisor: 2, terms: &[(0, 4), (1, 18), (2, 4), (3, -5), (4, -5), (5, -4), (6, -1), (7, -9), (8, 2), (9, 18)] },
    Combination { divisor: 2, terms: &[(0, -18), (1, 4), (2, 5), (3, 4), (4, 4), (5, -5), (6, 9), (7, -1), (8, -18), (9, 2)] },
    Combination { divisor: 4, terms: &[(1, -4), (2, 1), (3, 1), (4, -1), (5, 1), (7, 2), (8, 36), (9, -8)] },
    Combination { divisor: 4, terms: &[(0, 4), (2, -1), (3, 1), (4, -1), (5, -1), (6, -2), (8, 8), (9, 36)] },
    Combination { divisor: 2, terms: &[(0, -2), (2, 1), (4, 1), (8, -2)] },
    Combination { divisor: 2, terms: &[(1, -2), (3, 1), (5, 1), (9, -2)] },
];

/// Granger–Scott pair (a, b) of a cyclotomic square, ξ = 9 + u: a + b and
/// a + ξb. Inputs a.c0, a.c1, b.c0, b.c1.
pub(crate) static CYCLOTOMIC_SUMS: [Combination; 4] = [
    Combination { divisor: 1, terms: &[(0, 1), (2, 1)] },
    Combination { divisor: 1, terms: &[(1, 1), (3, 1)] },
    Combination { divisor: 1, terms: &[(0, 1), (2, 9), (3, -1)] },
    Combination { divisor: 1, terms: &[(1, 1), (2, 1), (3, 9)] },
];

/// Granger–Scott outputs of one pair from w = (a+b)(a+ξb), t = ab and the
/// components x, y the square doubles: 3(w - t - ξt) - 2x = 3(a² + ξb²) - 2x
/// and 3·2t + 2y. Inputs w, t, x, y (c0, c1 each).
pub(crate) static CYCLOTOMIC_OUTPUTS: [Combination; 4] = [
    Combination { divisor: 1, terms: &[(0, 3), (2, -30), (3, 3), (4, -2)] },
    Combination { divisor: 1, terms: &[(1, 3), (2, -3), (3, -30), (5, -2)] },
    Combination { divisor: 1, terms: &[(2, 6), (6, 2)] },
    Combination { divisor: 1, terms: &[(3, 6), (7, 2)] },
];

/// As `CYCLOTOMIC_OUTPUTS` with the second output 3·2ξt + 2y.
pub(crate) static CYCLOTOMIC_OUTPUTS_XI: [Combination; 4] = [
    Combination { divisor: 1, terms: &[(0, 3), (2, -30), (3, 3), (4, -2)] },
    Combination { divisor: 1, terms: &[(1, 3), (2, -3), (3, -30), (5, -2)] },
    Combination { divisor: 1, terms: &[(2, 54), (3, -6), (6, 2)] },
    Combination { divisor: 1, terms: &[(2, 6), (3, 54), (7, 2)] },
];

/// Exact Fq linear map with small divisors, one integer relation per output.
/// External 128-bit words: the inputs, then the outputs, four per element;
/// each output's quotient bits follow in output order. Output j satisfies
/// divisor·r + q·p + N = P + K·p with N, P its negative and positive terms.
/// Both sides stay below 2^width, so equality modulo 2^width is exact.
pub(crate) struct LinearTable {
    pub table: BooleanTable,
    pub inputs: usize,
    pub outputs: &'static [Combination],
}
impl LinearTable {
    pub fn new(inputs: usize, outputs: &'static [Combination]) -> Self {
        Self { table: Self::builder(inputs, outputs).finish(), inputs, outputs }
    }
    pub fn geometry(inputs: usize, outputs: &[Combination]) -> usize {
        Self::builder(inputs, outputs).gates.len()
    }
    pub fn output_word(&self) -> usize {
        4 * self.inputs
    }
    pub fn quotient_bit(&self) -> usize {
        512 * (self.inputs + self.outputs.len())
    }
    pub(crate) fn builder(inputs: usize, outputs: &[Combination]) -> BooleanBuilder {
        let elements = inputs + outputs.len();
        let quotient_bit = 512 * elements;
        let mut b = BooleanBuilder::new(
            quotient_bit + outputs.iter().map(Combination::quotient_bits).sum::<usize>(),
        );
        for word in 0..4 * elements {
            for bit in 64..128 { b.gates[word * 128 + bit] = Gate::Linear(vec![]); }
        }
        let mut v = (0..elements).map(|i| (0..256)
            .map(|bit| vec![(i * 4 + bit / 64) * 128 + bit % 64]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for x in &v { b.canonical(x, &crate::BASE_MODULUS); }
        // Enforce before dropping: p < 2^254.
        for x in &mut v {
            for bit in x.drain(254..) { b.zero(bit); }
        }
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let max = (BigUint::from(1u32) << 254usize) - 1u32;
        let mut q_at = quotient_bit;
        for (j, out) in outputs.iter().enumerate() {
            let bits = out.quotient_bits();
            let q = (q_at..q_at + bits).map(|i| vec![i]).collect::<Vec<_>>();
            q_at += bits;
            // (element, shift, left side); negative coefficients join the remainder.
            let mut terms = signed_digits(out.divisor).into_iter()
                .map(|(e, negative)| (inputs + j, e, !negative)).collect::<Vec<_>>();
            for &(i, c) in out.terms {
                for (e, negative) in signed_digits(c.unsigned_abs()) {
                    terms.push((i, e, (c < 0) != negative));
                }
            }
            let offset = BigUint::from(out.offset()) * &p;
            let side = |left: bool| terms.iter().filter(|t| t.2 == left)
                .map(|t| &max << t.1).sum::<BigUint>();
            let left = side(true) + ((BigUint::from(1u32) << bits) - 1u32) * &p;
            let width = left.bits().max((side(false) + &offset).bits()) as usize;
            let modulus = BigUint::from(1u32) << width;
            // Left minus right modulo 2^width. A right term enters complemented:
            // -x·2^e = (2^254-1-x)·2^e - (2^254-1)·2^e; constants collect in `fixed`.
            let mut fixed = &modulus - &offset;
            let one = b.one();
            let mut columns = vec![Vec::new(); width];
            for &(i, e, left) in &terms {
                for (bit, x) in v[i].iter().enumerate() {
                    if e + bit < width {
                        columns[e + bit].push(if left { x.clone() } else { b.xor(x, &one) });
                    }
                }
                if !left {
                    fixed = (fixed + &modulus - (&max << e)) % &modulus;
                }
            }
            for t in (0..256).filter(|&t| p.bit(t as u64)) {
                for (k, x) in q.iter().enumerate() {
                    if t + k < width { columns[t + k].push(x.clone()); }
                }
            }
            for (t, column) in columns.iter_mut().enumerate() {
                if fixed.bit(t as u64) { column.push(one.clone()); }
            }
            b.zero_sum(columns);
        }
        b
    }
    #[inline]
    fn add_scaled(acc: &mut Fq, x: Fq, c: i64) {
        match c {
            1 => *acc += x,
            -1 => *acc -= x,
            2 => *acc += x.double(),
            -2 => *acc -= x.double(),
            3 => *acc += x.double() + x,
            -3 => *acc -= x.double() + x,
            4 => *acc += x.double().double(),
            -4 => *acc -= x.double().double(),
            5 => *acc += x.double().double() + x,
            -5 => *acc -= x.double().double() + x,
            6 => {
                let t = x.double();
                *acc += t.double() + t;
            }
            -6 => {
                let t = x.double();
                *acc -= t.double() + t;
            }
            8 => *acc += x.double().double().double(),
            -8 => *acc -= x.double().double().double(),
            9 => *acc += x.double().double().double() + x,
            -9 => *acc -= x.double().double().double() + x,
            18 => *acc += (x.double().double().double() + x).double(),
            -18 => *acc -= (x.double().double().double() + x).double(),
            30 => {
                let t2 = x.double();
                let t32 = t2.double().double().double().double();
                *acc += t32 - t2;
            }
            -30 => {
                let t2 = x.double();
                let t32 = t2.double().double().double().double();
                *acc -= t32 - t2;
            }
            36 => *acc += (x.double().double().double() + x).double().double(),
            -36 => *acc -= (x.double().double().double() + x).double().double(),
            54 => {
                let t3 = x.double() + x;
                let t27 = t3.double().double().double() + t3;
                *acc += t27.double();
            }
            -54 => {
                let t3 = x.double() + x;
                let t27 = t3.double().double().double() + t3;
                *acc -= t27.double();
            }
            // Note: `Fq::from(c)` is `c * R mod p`, so `x * Fq::from(c)` preserves standard form.
            _ => *acc += x * Fq::from(c),
        }
    }
    #[inline]
    fn divide_std(sum: Fq, divisor: u64, inverses: &[Fq; 16]) -> [u64; 4] {
        match divisor {
            1 => sum.0.0,
            2 => div2_std_fq(sum).0.0,
            4 => div2_std_fq(div2_std_fq(sum)).0.0,
            // `inverses[d]` is `d^-1 * R mod p`, so `sum * inverses[d]` yields `sum / d` in standard form.
            d => (sum * inverses[d as usize]).0.0,
        }
    }
    /// Writes quotients and canonical remainders into caller-provided slices
    /// without heap allocations. Malformed inputs are reduced for the auxiliary
    /// values only; the relation itself reads the raw words.
    pub fn advice_into(
        inputs: usize,
        outputs: &[Combination],
        words: &[u64],
        q_out: &mut [u64],
        r_out: &mut [u64],
    ) {
        assert_eq!(words.len(), 4 * inputs);
        assert_eq!(q_out.len(), outputs.len());
        assert_eq!(r_out.len(), 4 * outputs.len());
        assert!(inputs <= 16, "stack buffer covers up to 16 field inputs");
        static INVERSES: OnceLock<[Fq; 16]> = OnceLock::new();
        let inverses = INVERSES.get_or_init(|| {
            std::array::from_fn(|d| Fq::from(d as u64).inverse().unwrap_or_default())
        });
        let mut x = [Fq::ZERO; 16];
        for (dst, w) in x[..inputs].iter_mut().zip(words.chunks_exact(4)) {
            let w = reduce_limbs(w.try_into().unwrap(), crate::BASE_MODULUS);
            *dst = Fq::new_unchecked(BigInt::new(w));
        }
        for (j, out) in outputs.iter().enumerate() {
            let mut sum = Fq::ZERO;
            for &(i, c) in out.terms {
                Self::add_scaled(&mut sum, x[i], c);
            }
            let value = Self::divide_std(sum, out.divisor, inverses);
            // q·p = P + K·p - N - divisor·r exactly and q < 2^64, so the low
            // limbs and p^-1 mod 2^64 determine q.
            let mut low = out
                .offset()
                .wrapping_mul(crate::BASE_MODULUS[0])
                .wrapping_sub(out.divisor.wrapping_mul(value[0]));
            for &(i, c) in out.terms {
                low = low.wrapping_add((c as u64).wrapping_mul(words[4 * i]));
            }
            q_out[j] = low.wrapping_mul(P_INVERSE[0]);
            r_out[4 * j..4 * j + 4].copy_from_slice(&value);
        }
    }
    /// Quotients and canonical remainders. Malformed inputs are reduced for the
    /// auxiliary values only; the relation itself reads the raw words.
    pub fn advice(inputs: usize, outputs: &[Combination], words: &[u64]) -> (Vec<u64>, Vec<u64>) {
        let mut q = vec![0u64; outputs.len()];
        let mut r = vec![0u64; 4 * outputs.len()];
        Self::advice_into(inputs, outputs, words, &mut q, &mut r);
        (q, r)
    }
    pub fn evaluate_into(inputs: usize, outputs: &[Combination], words: &[u64], r_out: &mut [u64]) {
        assert_eq!(words.len(), 4 * inputs);
        assert_eq!(r_out.len(), 4 * outputs.len());
        assert!(inputs <= 16, "stack buffer covers up to 16 field inputs");
        static INVERSES: OnceLock<[Fq; 16]> = OnceLock::new();
        let inverses = INVERSES.get_or_init(|| {
            std::array::from_fn(|d| Fq::from(d as u64).inverse().unwrap_or_default())
        });
        let mut x = [Fq::ZERO; 16];
        for (dst, w) in x[..inputs].iter_mut().zip(words.chunks_exact(4)) {
            let w = reduce_limbs(w.try_into().unwrap(), crate::BASE_MODULUS);
            *dst = Fq::new_unchecked(BigInt::new(w));
        }
        for (j, out) in outputs.iter().enumerate() {
            let mut sum = Fq::ZERO;
            for &(i, c) in out.terms {
                Self::add_scaled(&mut sum, x[i], c);
            }
            let value = Self::divide_std(sum, out.divisor, inverses);
            r_out[4 * j..4 * j + 4].copy_from_slice(&value);
        }
    }
    pub fn evaluate(inputs: usize, outputs: &[Combination], words: &[u64]) -> Vec<u64> {
        Self::advice(inputs, outputs, words).1
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(outputs.len(), 4 * self.outputs.len());
        let (q, r) = Self::advice(self.inputs, self.outputs, inputs);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &word) in inputs.iter().chain(&r).enumerate() {
            for bit in 0..64 { z[j * 128 + bit] = word >> bit & 1 != 0; }
        }
        let mut at = self.quotient_bit();
        for (out, &value) in self.outputs.iter().zip(&q) {
            for bit in 0..out.quotient_bits() { z[at + bit] = value >> bit & 1 != 0; }
            at += out.quotient_bits();
        }
        self.table.fill(&mut z);
        for (j, &word) in outputs.iter().enumerate() {
            for bit in 0..64 { z[(self.output_word() + j) * 128 + bit] = word >> bit & 1 != 0; }
        }
        z
    }
}

/// Exact 16-way four-limb (256-bit) word select driven by bit 63 of four selector words.
/// External 128-bit ports: selectors in 0..4, sixteen four-limb candidates in 4..68,
/// four output limbs in 68..72. All 72 ports have zero high halves (bits 64..128).
pub(crate) struct Select16Table {
    pub table: BooleanTable,
}
impl Select16Table {
    pub const INPUT_WORDS: usize = 68;
    pub const OUTPUT_WORDS: usize = 4;
    pub const OUTPUT_WORD: usize = 68;
    pub const PORTS: usize = 72;
    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::PORTS * 128);
        for word in 0..Self::PORTS {
            for bit in 64..128 {
                b.gates[word * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        let one = b.one();
        let s = [0, 1, 2, 3].map(|k| vec![k * 128 + 63]);
        // Two-bit decoders for (s[0], s[1]) and (s[2], s[3]), then 15 one-hot indicators ind[1..16].
        let p3 = b.and(&s[0], &s[1]);
        let p1 = b.xor(&s[0], &p3);
        let p2 = b.xor(&s[1], &p3);
        let p_any = b.xor(&s[0], &p2);
        let p0 = b.xor(&one, &p_any);
        let p = [p0, p1, p2, p3];
        let q3 = b.and(&s[2], &s[3]);
        let q1 = b.xor(&s[2], &q3);
        let q2 = b.xor(&s[3], &q3);
        let q_any = b.xor(&s[2], &q2);
        let q0 = b.xor(&one, &q_any);
        let q = [q0, q1, q2, q3];
        let ind: Vec<Expr> = (1..16).map(|m| b.and(&p[m & 3], &q[m >> 2])).collect();
        for limb in 0..4 {
            for bit in 0..64 {
                let base = vec![(4 + limb) * 128 + bit];
                let mut acc = base.clone();
                for m in 1..16 {
                    let cand = vec![(4 + 4 * m + limb) * 128 + bit];
                    let diff = b.xor(&cand, &base);
                    let term = b.and(&ind[m - 1], &diff);
                    acc = b.xor(&acc, &term);
                }
                let out = vec![(Self::OUTPUT_WORD + limb) * 128 + bit];
                let err = b.xor(&acc, &out);
                b.zero(err);
            }
        }
        b
    }
    pub fn new() -> Self {
        Self { table: Self::builder().finish() }
    }
    pub fn geometry() -> usize {
        Self::builder().gates.len()
    }
    #[cfg(test)]
    pub fn evaluate(inputs: &[u64]) -> Vec<u64> {
        assert_eq!(inputs.len(), Self::INPUT_WORDS);
        let index = (0..4).fold(0usize, |acc, k| acc | (((inputs[k] >> 63) as usize) << k));
        inputs[4 + 4 * index..8 + 4 * index].to_vec()
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(inputs.len(), Self::INPUT_WORDS);
        assert_eq!(outputs.len(), Self::OUTPUT_WORDS);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &word) in inputs.iter().chain(outputs).enumerate() {
            for bit in 0..64 {
                z[j * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

#[cfg(test)]
mod select16_tests {
    use super::*;

    #[test]
    fn select16_exact_relation_and_adversarial_attacks() {
        let table = Select16Table::new();
        assert_eq!(table.table.one, Select16Table::PORTS * 128);
        assert_eq!(table.table.gates.len(), 13_330);
        assert_eq!(table.table.r1cs.k(), 16_384);
        // Every external bit 0..64 has Boolean R1CS row z_i * z_i = z_i; bits 64..128 are pinned to 0.
        for port in 0..Select16Table::PORTS {
            for bit in 0..64 {
                let i = port * 128 + bit;
                assert_eq!(table.table.r1cs.a_0.rows[i], vec![i]);
                assert_eq!(table.table.r1cs.b_0.rows[i], vec![i]);
                assert_eq!(table.table.r1cs.c_0.rows[i], vec![i]);
            }
            for bit in 64..128 {
                let i = port * 128 + bit;
                assert!(table.table.r1cs.a_0.rows[i].is_empty());
                assert_eq!(table.table.r1cs.b_0.rows[i], vec![table.table.one]);
            }
        }
        // Zero dummy lane is satisfiable.
        assert!(table.table.satisfies(&table.witness(&[0; 68], &[0; 4])));

        // Build 16 distinct 4-limb candidates and test all 16 selector combinations
        // with arbitrary low 63 bits in selector words.
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut candidates = [0u64; 64];
        for w in &mut candidates {
            *w = next();
        }
        for idx in 0..16usize {
            let mut inputs = [0u64; 68];
            for k in 0..4 {
                let low = next() & ((1u64 << 63) - 1);
                inputs[k] = low | (((idx as u64 >> k) & 1) << 63);
            }
            inputs[4..].copy_from_slice(&candidates);
            let out = Select16Table::evaluate(&inputs);
            assert_eq!(out, candidates[4 * idx..4 * idx + 4]);
            let z = table.witness(&inputs, &out);
            assert!(table.table.satisfies(&z), "honest idx={idx}");

            // Forged output is preserved unrepaired by witness() and rejected by satisfies().
            for limb in 0..4 {
                for bit in [0usize, 1, 31, 63] {
                    let mut forged_out = out.clone();
                    forged_out[limb] ^= 1u64 << bit;
                    let bad = table.witness(&inputs, &forged_out);
                    assert_eq!(
                        bad[(Select16Table::OUTPUT_WORD + limb) * 128 + bit],
                        !z[(Select16Table::OUTPUT_WORD + limb) * 128 + bit],
                        "forged output bit must be preserved unrepaired"
                    );
                    assert!(!table.table.satisfies(&bad), "idx={idx} limb={limb} bit={bit}");
                }
            }
            // Nonzero high half on any port is rejected.
            if idx == 0 || idx == 15 {
                for port in 0..Select16Table::PORTS {
                    for bit in [64usize, 127] {
                        let mut bad = z.clone();
                        bad[port * 128 + bit] = true;
                        assert!(!table.table.satisfies(&bad), "high half port={port} bit={bit}");
                    }
                }
            }
            // Forged intermediate advice (decoder + mux products) retained while descendants rehinted.
            if idx == 5 || idx == 10 {
                let start = table.table.one + 1;
                let end = table.table.gates.len();
                let mut checked = 0usize;
                for gate in (start..start + 17).chain((start + 17..end).step_by(31)) {
                    if !matches!(table.table.gates[gate], Gate::Product(_, _) | Gate::Linear(_)) {
                        continue;
                    }
                    let mut bad = z.clone();
                    bad[gate] ^= true;
                    for i in gate + 1..end {
                        bad[i] = match &table.table.gates[i] {
                            Gate::Product(a, b) => {
                                BooleanTable::eval(a, &bad) & BooleanTable::eval(b, &bad)
                            }
                            Gate::Linear(a) => BooleanTable::eval(a, &bad),
                            Gate::Zero(_) => false,
                            Gate::Input => bad[i],
                        };
                    }
                    assert!(!table.table.satisfies(&bad), "idx={idx} faulty gate={gate}");
                    checked += 1;
                }
                assert!(checked > 100);
            }
        }
        // Check non-Boolean selector bits are rejected over F128 (x * x != x for x not in {0, 1}).
        for k in 0..4 {
            let bit = k * 128 + 63;
            assert_eq!(table.table.r1cs.a_0.rows[bit], vec![bit]);
            assert_eq!(table.table.r1cs.b_0.rows[bit], vec![bit]);
            assert_eq!(table.table.r1cs.c_0.rows[bit], vec![bit]);
        }
        let nonzeros: usize = [&table.table.r1cs.a_0, &table.table.r1cs.b_0]
            .iter()
            .map(|m| m.rows.iter().map(Vec::len).sum::<usize>())
            .sum();
        println!(
            "SELECT16_KERNEL useful={} width={} cols={} ab_nonzeros={} ports={}",
            table.table.gates.len(),
            table.table.r1cs.k(),
            table.table.gates.len().div_ceil(128),
            nonzeros,
            Select16Table::PORTS
        );
    }
}

#[cfg(test)]
mod linear_tests {
    use super::*;
    use ark_bn254::{Fq12, Fq2, Fq6};

    fn element(seed: &mut u64) -> Fq {
        let bytes = (0..4).flat_map(|_| {
            *seed ^= *seed << 13; *seed ^= *seed >> 7; *seed ^= *seed << 17;
            seed.to_le_bytes()
        }).collect::<Vec<_>>();
        Fq::from_le_bytes_mod_order(&bytes)
    }
    fn words(x: &[Fq]) -> Vec<u64> {
        x.iter().flat_map(|v| v.into_bigint().0).collect()
    }
    fn fq(w: &[u64]) -> Fq {
        Fq::from_bigint(BigInt::new(w.try_into().unwrap())).unwrap()
    }

    #[test]
    fn toom_fp6_product_matches_native_multiplication() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for case in 0..64 {
            let mut fp2 = || Fq2::new(element(&mut seed), element(&mut seed));
            let (a, b) = if case == 0 {
                (Fq6::new(Fq2::from(-1i64), Fq2::from(-1i64), Fq2::from(-1i64)), Fq6::new(fp2(), fp2(), fp2()))
            } else {
                (Fq6::new(fp2(), fp2(), fp2()), Fq6::new(fp2(), fp2(), fp2()))
            };
            let eval = |x: &Fq6| {
                let w = words(&[x.c0.c0, x.c0.c1, x.c1.c0, x.c1.c1, x.c2.c0, x.c2.c1]);
                let out = LinearTable::evaluate(6, &FP6_EVALUATION, &w);
                (0..3).map(|i| Fq2::new(fq(&out[8 * i..8 * i + 4]), fq(&out[8 * i + 4..8 * i + 8])))
                    .collect::<Vec<_>>()
            };
            let (ea, eb) = (eval(&a), eval(&b));
            let u = Fq2::new(Fq::from(0u64), Fq::from(1u64));
            assert_eq!(ea[0], a.c0 + a.c1 + a.c2);
            assert_eq!(ea[1], a.c0 - a.c1 + a.c2);
            assert_eq!(ea[2], a.c0 + a.c1 * u - a.c2);
            let products = [a.c0 * b.c0, ea[0] * eb[0], ea[1] * eb[1], ea[2] * eb[2], a.c2 * b.c2];
            let w = words(&products.iter().flat_map(|x| [x.c0, x.c1]).collect::<Vec<_>>());
            let r = LinearTable::evaluate(10, &FP6_INTERPOLATION, &w);
            let c = a * b;
            assert_eq!(r, words(&[c.c0.c0, c.c0.c1, c.c1.c0, c.c1.c1, c.c2.c0, c.c2.c1]), "case {case}");
        }
    }

    #[test]
    fn cyclotomic_relations_match_native_square() {
        use ark_ff::CyclotomicMultSubgroup;
        let mut seed = 0x6a09_e667_f3bc_c909u64;
        for case in 0..32 {
            let mut fp2 = || Fq2::new(element(&mut seed), element(&mut seed));
            let g = Fq12::new(Fq6::new(fp2(), fp2(), fp2()), Fq6::new(fp2(), fp2(), fp2()));
            // Easy part of the final exponent: g^((q^6 - 1)(q^2 + 1)).
            let mut f = g;
            f.conjugate_in_place();
            f *= g.inverse().unwrap();
            f = f.frobenius_map(2) * f;
            if case == 0 { f = Fq12::ONE; }
            let fq2 = |w: &[u64], i: usize| Fq2::new(fq(&w[8 * i..8 * i + 4]), fq(&w[8 * i + 4..8 * i + 8]));
            let pair = |a: Fq2, b: Fq2, x: Fq2, y: Fq2, outputs: &'static [Combination]| {
                let s = LinearTable::evaluate(4, &CYCLOTOMIC_SUMS, &words(&[a.c0, a.c1, b.c0, b.c1]));
                assert_eq!([fq2(&s, 0), fq2(&s, 1)], [a + b, a + b * Fq2::new(Fq::from(9u64), Fq::ONE)]);
                let (w, t) = (fq2(&s, 0) * fq2(&s, 1), a * b);
                let r = LinearTable::evaluate(8, outputs, &words(&[w.c0, w.c1, t.c0, t.c1, x.c0, x.c1, y.c0, y.c1]));
                (fq2(&r, 0), fq2(&r, 1))
            };
            let (c, d) = (f.c0, f.c1);
            let (c0c0, c1c1) = pair(c.c0, d.c1, c.c0, d.c1, &CYCLOTOMIC_OUTPUTS[..]);
            let (c0c1, c1c2) = pair(d.c0, c.c2, c.c1, d.c2, &CYCLOTOMIC_OUTPUTS[..]);
            let (c0c2, c1c0) = pair(c.c1, d.c2, c.c2, d.c0, &CYCLOTOMIC_OUTPUTS_XI[..]);
            let square = Fq12::new(Fq6::new(c0c0, c0c1, c0c2), Fq6::new(c1c0, c1c1, c1c2));
            assert_eq!(square, f.cyclotomic_square(), "case {case}");
            assert_eq!(square, f.square(), "case {case}");
        }
    }

    /// Recomputes every gate after `from` from the current inputs and earlier gates.
    fn rehint_after(t: &BooleanTable, z: &mut [bool], from: usize) {
        for i in from..t.gates.len() {
            z[i] = match &t.gates[i] {
                Gate::Input => continue,
                Gate::Product(a, b) => BooleanTable::eval(a, z) & BooleanTable::eval(b, z),
                Gate::Linear(a) => BooleanTable::eval(a, z),
                Gate::Zero(_) => false,
            };
        }
    }

    #[test]
    fn linear_relations_reject_forged_rows() {
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let one = BigUint::from(1u32);
        let mut seed = 0x51f1_5eed_c0de_4b1du64;
        for (inputs, outputs) in [
            (6usize, &FP6_EVALUATION[..]),
            (10, &FP6_INTERPOLATION[..]),
            (4, &CYCLOTOMIC_SUMS[..]),
            (8, &CYCLOTOMIC_OUTPUTS[..]),
            (8, &CYCLOTOMIC_OUTPUTS_XI[..]),
        ] {
            let table = LinearTable::new(inputs, outputs);
            let mut cases = vec![vec![Fq::from(0u64); inputs], vec![-Fq::from(1u64); inputs]];
            for pattern in 0..4 {
                cases.push((0..inputs).map(|i| if (i + pattern) % 2 == 0 { -Fq::from(1u64) } else { Fq::from(0u64) }).collect());
            }
            for _ in 0..10 {
                cases.push((0..inputs).map(|_| element(&mut seed)).collect());
            }
            let mut extremes = vec![(u64::MAX, 0u64); outputs.len()];
            for (case, x) in cases.iter().enumerate() {
                let w = words(x);
                let (q, r) = LinearTable::advice(inputs, outputs, &w);
                for (j, o) in outputs.iter().enumerate() {
                    assert!(q[j] < 1 << o.quotient_bits());
                    extremes[j] = (extremes[j].0.min(q[j]), extremes[j].1.max(q[j]));
                }
                let honest = table.witness(&w, &r);
                assert!(table.table.satisfies(&honest), "honest {inputs} {case}");
                // Every other quotient, retained with all later gates rehinted.
                let mut at = table.quotient_bit();
                for (j, o) in outputs.iter().enumerate() {
                    for wrong in (0..1u64 << o.quotient_bits()).filter(|&v| v != q[j]) {
                        let mut z = honest.clone();
                        for bit in 0..o.quotient_bits() { z[at + bit] = wrong >> bit & 1 != 0; }
                        rehint_after(&table.table, &mut z, table.table.one + 1);
                        assert!(!table.table.satisfies(&z), "quotient {j}={wrong}");
                    }
                    at += o.quotient_bits();
                }
                // Wrong, congruent-alias and noncanonical supplied outputs.
                for j in 0..outputs.len() {
                    let value = crate::trace::integer(&r[4 * j..4 * j + 4]);
                    let mut forged = vec![(&value + 1u32) % &p, &value + &p, p.clone(), (&one << 254usize) + 1u32];
                    forged.push((&one << 256usize) - 1u32);
                    for f in forged.into_iter().filter(|f| f.bits() <= 256) {
                        let mut out = r.clone();
                        out[4 * j..4 * j + 4].copy_from_slice(&crate::trace::limbs(f));
                        assert!(!table.table.satisfies(&table.witness(&w, &out)), "output {j}");
                    }
                }
                if case > 2 { continue; }
                // Noncanonical raw inputs with outputs of the reduced value.
                for i in 0..inputs {
                    for raw in [p.clone(), &p + 1u32, (&one << 254usize) + 1u32, (&one << 256usize) - 1u32] {
                        let mut bad = w.clone();
                        bad[4 * i..4 * i + 4].copy_from_slice(&crate::trace::limbs(raw));
                        let out = LinearTable::evaluate(inputs, outputs, &bad);
                        assert!(!table.table.satisfies(&table.witness(&bad, &out)), "raw input {i}");
                    }
                }
                // Nonzero high halves on every external word.
                for word in 0..4 * (inputs + outputs.len()) {
                    let mut z = honest.clone();
                    z[word * 128 + 64] = true;
                    assert!(!table.table.satisfies(&z), "high half {word}");
                }
                // Faulty internal producers, every later gate rehinted.
                for gate in (table.table.one + 1..table.table.gates.len()).step_by(89) {
                    if !matches!(table.table.gates[gate], Gate::Product(_, _) | Gate::Linear(_)) { continue; }
                    let mut z = honest.clone();
                    z[gate] ^= true;
                    rehint_after(&table.table, &mut z, gate + 1);
                    assert!(!table.table.satisfies(&z), "faulty gate {gate}");
                }
            }
            println!("TOOM_KERNEL_ATTACKS inputs={inputs} cases={} quotient_ranges={extremes:?}", cases.len());
        }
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
    fn nonresidue_advice_matches_biguint_without_allocating() {
        use crate::trace::cache_allocation::Counters;
        use std::hint::black_box;
        let p = integer(&crate::BASE_MODULUS);
        let one = BigUint::from(1u32);
        let oracle = |inputs: &[u64]| {
            let v0 = integer(&inputs[..4]) % &p;
            let v1 = integer(&inputs[4..8]) % &p;
            let x = &v0 * 9u32 + &p - &v1;
            let y = &v0 + &v1 * 9u32;
            let q0 = (&x / &p).to_u64_digits().first().copied().unwrap_or(0);
            let q1 = (&y / &p).to_u64_digits().first().copied().unwrap_or(0);
            ([q0, q1], [limbs(x % &p), limbs(y % &p)].concat())
        };
        let values = [
            BigUint::ZERO,
            one.clone(),
            &p - 1u32,
            p.clone(),
            &p + 1u32,
            &p * 2u32 - 1u32,
            &p * 5u32,
            (&one << 256usize) - 1u32,
        ];
        let mut allocations = 0;
        for a in &values {
            for b in &values {
                let inputs: [u64; 8] = [limbs(a.clone()), limbs(b.clone())]
                    .concat()
                    .try_into()
                    .unwrap();
                Counters::default().begin();
                let (q, r) = black_box(Fp2NonresidueTable::advice(black_box(&inputs)));
                allocations += Counters::end().calls;
                assert_eq!((q, r.to_vec()), oracle(&inputs), "a={a} b={b}");
            }
        }
        assert_eq!(allocations, 0, "Fp2NonresidueTable::advice must not allocate");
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
    pub(crate) fn builder(kind: Kind, p: [u64; 4]) -> BooleanBuilder {
        assert!(p == crate::BASE_MODULUS || p == crate::SCALAR_MODULUS);
        let mut b = BooleanBuilder::new(1024);
        let value = |start| (start..start + 256).map(|i| vec![i]).collect::<Vec<_>>();
        let mut a = value(0);
        let mut c = value(256);
        let mut q = value(512);
        let mut r = value(768);
        for v in [&a, &c, &r] {
            b.canonical(v, &p);
        }
        let (lhs, rhs) = match kind {
            Kind::Mul => {
                b.canonical(&q, &p);
                for v in [&mut a, &mut c, &mut q, &mut r] {
                    for bit in &mut v[254..] {
                        b.zero(bit.clone());
                        bit.clear();
                    }
                }
                let (a254, c254, q254, r254) = (&a[..254], &c[..254], &q[..254], &r[..254]);
                let one = b.one();
                let p_int = crate::trace::integer(&p);
                let p80 = low_u128_mod_2_80(&p_int);

                // Channel M_0 = 2^80 exact truncated check: q*p + r - a*c = 0 mod 2^80.
                let mut cols80 = vec![Vec::new(); CRT_MOD80_BITS];
                for k in 0..CRT_MOD80_BITS {
                    if !r254[k].is_empty() {
                        cols80[k].push(r254[k].clone());
                    }
                }
                let mut fixed80 = 0u128;
                push_neg_mul_trunc_80(&mut b, &a254[..80], &c254[..80], &mut cols80, &mut fixed80);
                let q80m = odd_multiples_4(&mut b, &q254[..80]);
                add_const_wnaf_mod_2_80(&mut b, p80, &q80m, 4, &mut cols80, &mut fixed80);
                for (k, col) in cols80.iter_mut().enumerate() {
                    if (fixed80 >> k) & 1 == 1 {
                        col.push(one.clone());
                    }
                }
                b.zero_sum(cols80);

                // Shared pre-fold mod 2^64 - 1 for Fermat d in {16, 32}.
                let a_64 = fold_mersenne(&mut b, a254, 64);
                let c_64 = fold_mersenne(&mut b, c254, 64);
                let q_64 = fold_mersenne(&mut b, q254, 64);

                for d in CRT_FERMAT_D {
                    let m = (1u64 << d) + 1;
                    let qplan = best_q_mul_plan(&p_int, m, d);
                    let (sa, sc, sq) = if d == 16 || d == 32 {
                        (&a_64[..], &c_64[..], &q_64[..])
                    } else {
                        (a254, c254, q254)
                    };
                    let al = fold_fermat_nw(&mut b, sa, d);
                    let al = b.materialize(al, 16);
                    let cl = fold_fermat_nw(&mut b, sc, d);
                    let cl = b.materialize(cl, 16);
                    let ql = fold_fermat_nw(&mut b, sq, d);
                    let ql = b.materialize(ql, 16);
                    let (prod, p_nx, p_ny, p_p0) = mul_fermat(&mut b, &al, &cl, d);
                    let mut cols = vec![Vec::new(); d];
                    let mut fixed = 0u64;
                    push_signed_fermat(&mut b, &mut cols, r254, d, &mut fixed, false, 0);
                    push_signed_fermat(&mut b, &mut cols, &prod, d, &mut fixed, true, 0);
                    push_signed_fermat(&mut b, &mut cols, &p_nx, d, &mut fixed, false, 0);
                    push_signed_fermat(&mut b, &mut cols, &p_ny, d, &mut fixed, false, 0);
                    if !p_p0.is_empty() {
                        cols[0].push(b.xor(&p_p0, &one));
                        fixed = (fixed + m - 1) % m;
                    }
                    push_q_mul_fermat(&mut b, &ql, &qplan, &mut cols, d, &mut fixed);
                    check_fermat_zero(&mut b, cols, d, fixed);
                }

                for d in CRT_MERSENNE_D {
                    let m = (1u64 << d) - 1;
                    let qplan = best_q_mul_plan(&p_int, m, d);
                    let al = fold_mersenne(&mut b, a254, d);
                    let al = b.materialize(al, 16);
                    let cl = fold_mersenne(&mut b, c254, d);
                    let cl = b.materialize(cl, 16);
                    let ql = fold_mersenne(&mut b, q254, d);
                    let ql = b.materialize(ql, 16);
                    let mut cols = vec![Vec::new(); d];
                    let mut fixed = 0u64;
                    push_pos_mersenne(&mut cols, r254, d, 0);
                    if d >= 16 {
                        let prod = b.mul_crt(&al, &cl);
                        push_neg_mersenne(&mut b, &mut cols, &prod, d, &mut fixed, 0);
                    } else {
                        for (i, xi) in al.iter().enumerate() {
                            for (j, yj) in cl.iter().enumerate() {
                                let prod = b.and(xi, yj);
                                if !prod.is_empty() {
                                    let pos = (i + j) % d;
                                    cols[pos].push(b.xor(&prod, &one));
                                    fixed = (fixed + m - (1u64 << pos)) % m;
                                }
                            }
                        }
                    }
                    push_q_mul_mersenne(&mut b, &ql, &qplan, &mut cols, d, &mut fixed);
                    check_mersenne_zero(&mut b, cols, d, fixed);
                }
                return b;
            }
            Kind::Add | Kind::Sub => {
                let pp = (0..256)
                    .map(|i| {
                        if (p[i / 64] >> (i % 64)) & 1 == 1 {
                            b.one()
                        } else {
                            vec![]
                        }
                    })
                    .collect::<Vec<_>>();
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
            modulus_limbs: p,
            table: b.finish(),
        }
    }
    /// Fixed-width zero-allocation quotient (low 256 bits) and canonical
    /// remainder for registered 256-bit moduli (BASE_MODULUS, SCALAR_MODULUS).
    #[cfg(test)]
    pub(crate) fn advice_limbs(&self, a: [u64; 4], b: [u64; 4]) -> ([u64; 4], [u64; 4]) {
        Self::advice_limbs_for(self.kind, self.modulus_limbs, a, b)
    }
    pub(crate) fn advice_limbs_for(
        kind: Kind,
        p: [u64; 4],
        a: [u64; 4],
        b: [u64; 4],
    ) -> ([u64; 4], [u64; 4]) {
        match kind {
            Kind::Mul => {
                let a_red = reduce_limbs(a, p);
                let b_red = reduce_limbs(b, p);
                let (r, p_inv) = if p == crate::BASE_MODULUS {
                    (fq_mul_std(a_red, b_red), P_INVERSE)
                } else {
                    (fr_mul_std(a_red, b_red), R_INVERSE)
                };
                // a·b - r = q·p in Z with p odd, so the low 256 bits of q are
                // determined by (a·b - r) * p^-1 mod 2^256 (exact for canonical
                // operands where q < p < 2^254, and matches the low 4 limbs of
                // the full quotient on raw noncanonical operands).
                let q = mul_low(wrapping_sub(mul_low(a, b), r), p_inv);
                (q, r)
            }
            Kind::Add => {
                if limbs_lt(a, p) && limbs_lt(b, p) {
                    let sum = wrapping_add(a, b);
                    if limbs_lt(sum, p) {
                        ([0; 4], sum)
                    } else {
                        ([1, 0, 0, 0], wrapping_sub(sum, p))
                    }
                } else {
                    let (mut sum, mut carry) = add_with_carry(a, b);
                    let mut q0 = 0u64;
                    while carry != 0 || !limbs_lt(sum, p) {
                        let (next, borrow) = sub_with_borrow(sum, p);
                        sum = next;
                        carry -= u64::from(borrow);
                        q0 += 1;
                    }
                    ([q0, 0, 0, 0], sum)
                }
            }
            Kind::Sub => {
                let q = if limbs_lt(a, b) { [1, 0, 0, 0] } else { [0; 4] };
                let (a_red, b_red) = if limbs_lt(a, p) && limbs_lt(b, p) {
                    (a, b)
                } else {
                    (reduce_limbs(a, p), reduce_limbs(b, p))
                };
                let (diff, borrow) = sub_with_borrow(a_red, b_red);
                let r = if borrow { wrapping_add(diff, p) } else { diff };
                (q, r)
            }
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
    fn advice_limbs_matches_old_biguint_without_allocating() {
        assert_eq!(mul_low(crate::BASE_MODULUS, P_INVERSE), [1, 0, 0, 0]);
        assert_eq!(mul_low(crate::SCALAR_MODULUS, R_INVERSE), [1, 0, 0, 0]);
        let to_limbs4 = |v: &BigUint| -> [u64; 4] {
            let mut out = [0u64; 4];
            for (dst, word) in out.iter_mut().zip(v.iter_u64_digits().take(4)) {
                *dst = word;
            }
            out
        };
        let mut allocations = 0usize;
        for modulus in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
                let table = ArithmeticTable::new(kind, modulus);
                let values = boundaries(&table.modulus);
                for a in &values {
                    let al = to_limbs4(a);
                    for b in &values {
                        let bl = to_limbs4(b);
                        let (oq, or) = old_advice(kind, &table.modulus, a, b);
                        Counters::default().begin();
                        let (q, r) = black_box(black_box(&table).advice_limbs(black_box(al), black_box(bl)));
                        allocations += Counters::end().calls;
                        assert_eq!(q, to_limbs4(&oq), "kind={kind:?} p={modulus:?} a={a} b={b}");
                        assert_eq!(r, to_limbs4(&or), "kind={kind:?} p={modulus:?} a={a} b={b}");
                    }
                }
            }
        }
        assert_eq!(allocations, 0, "ArithmeticTable::advice_limbs must not allocate");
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
    fn carries_keep_short_free_terms() {
        // XOR materialisations (`Linear` with terms; empty ones pin port high halves).
        let count = |gates: &[Gate]| {
            gates.iter().fold([0usize; 3], |mut n, g| {
                match g {
                    Gate::Product(_, _) => n[0] += 1,
                    Gate::Linear(e) if !e.is_empty() => n[1] += 1,
                    Gate::Zero(_) => n[2] += 1,
                    Gate::Linear(_) | Gate::Input => {}
                }
                n
            })
        };
        // A ripple addition costs one product per bit and materialises nothing.
        let mut builder = BooleanBuilder::new(512);
        let a = (0..256).map(|i| vec![i]).collect::<Vec<_>>();
        let b = (256..512).map(|i| vec![i]).collect::<Vec<_>>();
        let sum = builder.add(&a, &b);
        assert!(sum.iter().all(|e| e.len() <= 4));
        assert_eq!(count(&builder.gates), [256, 0, 1]);
        // Long operands: the value is the majority whichever operand is free.
        let mut builder = BooleanBuilder::new(6);
        let carry = builder.majority(&vec![0, 1, 2], &vec![3], &vec![4, 5]);
        let table = builder.finish();
        for bits in 0..64u32 {
            let mut z = vec![false; table.r1cs.k()];
            for (i, v) in z.iter_mut().enumerate().take(6) {
                *v = bits >> i & 1 != 0;
            }
            table.fill(&mut z);
            let (x, y, w) = (z[0] ^ z[1] ^ z[2], z[3], z[4] ^ z[5]);
            assert_eq!(BooleanTable::eval(&carry, &z), (x & y) | (x & w) | (y & w));
            assert!(table.satisfies(&z));
        }
        // Per table: the products and zero checks of the relation, and the
        // XOR materialisations (`Linear`) that remain.
        let p = crate::BASE_MODULUS;
        let r = crate::SCALAR_MODULUS;
        let tables: [(&str, BooleanBuilder, [usize; 4]); 8] = [
            ("fp2_mul", Fp2MulTable::builder(), [151_580, 138_173, 8_774, 1_048]),
            ("base_mul", ArithmeticTable::builder(Kind::Mul, p), [57_686, 52_907, 3_229, 525]),
            ("base_add", ArithmeticTable::builder(Kind::Add, p), [2_817, 1_277, 0, 515]),
            ("base_sub", ArithmeticTable::builder(Kind::Sub, p), [2_817, 1_277, 0, 515]),
            ("scalar_mul", ArithmeticTable::builder(Kind::Mul, r), [57_410, 52_665, 3_194, 526]),
            ("fp2_nonresidue", Fp2NonresidueTable::builder(), [6_036, 3_448, 0, 531]),
            ("fp6_evaluation", LinearTable::builder(6, &FP6_EVALUATION), [18_260, 10_527, 0, 1_576]),
            ("fp6_interpolation", LinearTable::builder(10, &FP6_INTERPOLATION), [33_443, 23_423, 187, 1_608]),
        ];
        for (name, builder, want) in tables {
            let [products, linear, zero] = count(&builder.gates);
            let table = builder.finish();
            let csr = [&table.r1cs.a_0, &table.r1cs.b_0]
                .iter()
                .map(|m| m.rows.iter().map(Vec::len).sum::<usize>())
                .sum::<usize>();
            println!(
                "BUILDER_TABLE {name} useful={} products={products} linear={linear} zero={zero} ab_nonzeros={csr}",
                table.gates.len()
            );
            assert_eq!([table.gates.len(), products, linear, zero], want, "{name}");
        }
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
    #[test]
    fn wnaf_decomposition_and_mul_boundary_soundness() {
        use num_bigint::BigInt;
        for modulus in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            let p = crate::trace::integer(&modulus);
            let digits = wnaf_digits(&p, 5);
            let mut sum = BigInt::from(0);
            let mut prev_shift: Option<usize> = None;
            for &(shift, digit) in &digits {
                assert!(digit.abs() <= 15 && digit % 2 != 0);
                if let Some(prev) = prev_shift {
                    assert!(shift >= prev + 5);
                }
                prev_shift = Some(shift);
                sum += BigInt::from(digit) << shift;
            }
            assert_eq!(sum, BigInt::from(p.clone()));

            let table = ArithmeticTable::new(Kind::Mul, modulus);
            let one = BigUint::from(1u32);
            let max = &p - 1u32;
            for (a, b) in [
                (BigUint::ZERO, BigUint::ZERO),
                (one.clone(), max.clone()),
                (max.clone(), max.clone()),
                ((&one << 253usize) - 1u32, max.clone()),
            ] {
                let z = table.witness(&a, &b);
                assert!(table.satisfies(&z));
                // Faulty internal producer gate (rehinting downstream) must reject.
                for bit in (1025..table.table.gates.len()).step_by(2999) {
                    if !matches!(table.table.gates[bit], Gate::Product(_, _) | Gate::Linear(_)) {
                        continue;
                    }
                    let mut bad = z.clone();
                    bad[bit] ^= true;
                    for i in bit + 1..table.table.gates.len() {
                        bad[i] = match &table.table.gates[i] {
                            Gate::Product(x, y) => {
                                BooleanTable::eval(x, &bad) & BooleanTable::eval(y, &bad)
                            }
                            Gate::Linear(x) => BooleanTable::eval(x, &bad),
                            Gate::Zero(_) => false,
                            Gate::Input => bad[i],
                        };
                    }
                    assert!(!table.satisfies(&bad), "faulty gate {bit}");
                }
            }
        }
    }
    #[test]
    fn crt_basis_coprime_bound_and_channel_soundness() {
        let mut moduli = vec![BigUint::from(1u32) << CRT_MOD80_BITS];
        for &d in &CRT_FERMAT_D {
            moduli.push((BigUint::from(1u32) << d) + 1u32);
        }
        for &d in &CRT_MERSENNE_D {
            moduli.push((BigUint::from(1u32) << d) - 1u32);
        }
        let gcd = |mut a: BigUint, mut b: BigUint| {
            while b != BigUint::ZERO {
                let t = a % &b;
                a = b;
                b = t;
            }
            a
        };
        for i in 0..moduli.len() {
            for j in (i + 1)..moduli.len() {
                assert_eq!(gcd(moduli[i].clone(), moduli[j].clone()), BigUint::from(1u32));
            }
        }
        let crt_prod: BigUint = moduli[1..].iter().product();
        assert_eq!(crt_prod.bits(), 443);
        let full_mod = &moduli[0] * &crt_prod;
        assert_eq!(full_mod.bits(), 523);
        for p_limbs in [crate::BASE_MODULUS, crate::SCALAR_MODULUS] {
            let p = crate::trace::integer(&p_limbs);
            assert!(full_mod > &p * &p * 3u32);
        }

        // Verify mul_crt across CRT widths 16..=41.
        for &w in &[16usize, 17, 24, 28, 30, 31, 32, 33, 37, 40, 41] {
            let mut b = BooleanBuilder::new(2 * w);
            let xa = (0..w).map(|i| vec![i]).collect::<Vec<_>>();
            let xb = (w..2 * w).map(|i| vec![i]).collect::<Vec<_>>();
            let prod = b.mul_crt(&xa, &xb);
            assert_eq!(prod.len(), 2 * w);
            let table = b.finish();
            for pat in 0..4usize {
                let mut z = vec![false; table.r1cs.k()];
                let mut av = BigUint::ZERO;
                let mut bv = BigUint::ZERO;
                for i in 0..w {
                    z[i] = match pat {
                        0 => false,
                        1 => true,
                        2 => i % 2 == 0,
                        _ => i + 1 == w || i == 0,
                    };
                    z[w + i] = match pat {
                        0 | 1 => true,
                        2 => i % 3 != 0,
                        _ => i == w - 1,
                    };
                    av.set_bit(i as u64, z[i]);
                    bv.set_bit(i as u64, z[w + i]);
                }
                table.fill(&mut z);
                assert!(table.satisfies(&z), "mul_crt w={w} pat={pat}");
                let mut got = BigUint::ZERO;
                for (i, expr) in prod.iter().enumerate() {
                    got.set_bit(i as u64, BooleanTable::eval(expr, &z));
                }
                assert_eq!(got, &av * &bv, "mul_crt product w={w} pat={pat}");
            }
        }

        // Verify Mersenne & Fermat congruence checks accept {0, m, 2m} and reject +/-1.
        for &d in &CRT_MERSENNE_D {
            let m = (1u64 << d) - 1;
            let mut b = BooleanBuilder::new(d + 1);
            let x = (0..d + 1).map(|i| vec![i]).collect::<Vec<_>>();
            let mut cols = vec![Vec::new(); d];
            push_pos_mersenne(&mut cols, &x, d, 0);
            check_mersenne_zero(&mut b, cols, d, 0);
            let table = b.finish();
            for val in [0u64, 1, m - 1, m, m + 1, 2 * m] {
                let mut z = vec![false; table.r1cs.k()];
                for bit in 0..(d + 1) {
                    z[bit] = ((val >> bit) & 1) == 1;
                }
                table.fill(&mut z);
                assert_eq!(table.satisfies(&z), val % m == 0, "mersenne d={d} val={val}");
            }
        }
        for &d in &CRT_FERMAT_D {
            let m = (1u64 << d) + 1;
            let mut b = BooleanBuilder::new(d + 2);
            let x = (0..d + 2).map(|i| vec![i]).collect::<Vec<_>>();
            let mut cols = vec![Vec::new(); d];
            let mut fixed = 0u64;
            push_signed_fermat(&mut b, &mut cols, &x, d, &mut fixed, false, 0);
            check_fermat_zero(&mut b, cols, d, fixed);
            let table = b.finish();
            for val in [0u64, 1, m - 1, m, m + 1, 2 * m] {
                let mut z = vec![false; table.r1cs.k()];
                for bit in 0..(d + 2) {
                    z[bit] = ((val >> bit) & 1) == 1;
                }
                table.fill(&mut z);
                assert_eq!(table.satisfies(&z), val % m == 0, "fermat d={d} val={val}");
            }
        }
    }
}

/// Fixed pure-Fq constants occurring in BN254 tower Frobenius maps (even powers p ∈ {2, 4}).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrobFpId {
    Fp6C1_2,
    Fp6C1_4,
}
impl FrobFpId {
    pub const ALL: [Self; 2] = [Self::Fp6C1_2, Self::Fp6C1_4];
    #[inline]
    pub fn constant_fq(self) -> Fq {
        match self {
            Self::Fp6C1_2 => Fq6Config::FROBENIUS_COEFF_FP6_C1[2].c0,
            Self::Fp6C1_4 => Fq6Config::FROBENIUS_COEFF_FP6_C1[4].c0,
        }
    }
    #[inline]
    pub fn constant_limbs(self) -> [u64; 4] {
        self.constant_fq().into_bigint().0
    }
}

/// Fixed Fp2 constants occurring in BN254 tower Frobenius maps (odd power p = 1; p = 3 composes p = 1 and p = 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrobFp2Id {
    Fp6C1_1,
    Fp6C2_1,
    Fp12C1_1,
}
impl FrobFp2Id {
    pub const ALL: [Self; 3] = [Self::Fp6C1_1, Self::Fp6C2_1, Self::Fp12C1_1];
    #[inline]
    pub const fn conjugate_input(self) -> bool {
        matches!(self, Self::Fp6C1_1 | Self::Fp6C2_1)
    }
    #[inline]
    pub fn constant_fq2(self) -> Fq2 {
        match self {
            Self::Fp6C1_1 => Fq6Config::FROBENIUS_COEFF_FP6_C1[1],
            Self::Fp6C2_1 => Fq6Config::FROBENIUS_COEFF_FP6_C2[1],
            Self::Fp12C1_1 => Fq12Config::FROBENIUS_COEFF_FP12_C1[1],
        }
    }
    #[inline]
    pub fn constant_limbs(self) -> ([u64; 4], [u64; 4]) {
        let c = self.constant_fq2();
        (c.c0.into_bigint().0, c.c1.into_bigint().0)
    }
}

/// Fq-only exact multiplication by a fixed BN254 Frobenius Fp constant: x * c = q * p + r.
/// External 128-bit words: x in 0..4, r in 4..8.
/// Internal canonical quotient q (< p) occupies raw Boolean bits 1024..1280.
pub(crate) struct FpMulConstTable {
    pub id: FrobFpId,
    pub table: BooleanTable,
}
impl FpMulConstTable {
    pub const OUTPUT_WORD: usize = 4;
    pub const QUOTIENT_BIT: usize = 1024;
    pub const INITIAL_BITS: usize = 1280;
    pub(crate) fn builder(id: FrobFpId) -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for word in 0..8 {
            for bit in 64..128 {
                b.gates[word * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        let mut x: Vec<Expr> = (0..256)
            .map(|bit| vec![(bit / 64) * 128 + bit % 64])
            .collect();
        let mut q: Vec<Expr> = (0..256).map(|bit| vec![Self::QUOTIENT_BIT + bit]).collect();
        let mut r: Vec<Expr> = (0..256)
            .map(|bit| vec![(Self::OUTPUT_WORD + bit / 64) * 128 + bit % 64])
            .collect();
        for v in [&x, &q, &r] {
            b.canonical(v, &crate::BASE_MODULUS);
        }
        for v in [&mut x, &mut q, &mut r] {
            for bit in &mut v[254..] {
                b.zero(bit.clone());
                bit.clear();
            }
        }
        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let c = crate::trace::integer(&id.constant_limbs());
        // Width 512 keeps every w=5 shift+258 <= 512 without truncation and covers |q*p + r - x*c| < p^2 < 2^508.
        const WIDTH: usize = 512;
        let mut fixed = BigUint::ZERO;
        let mut cols = vec![Vec::new(); WIDTH];
        let q_mults = odd_multiples_5(&mut b, &q[..254]);
        let x_mults = odd_multiples_5(&mut b, &x[..254]);
        add_const_mul_wnaf(&mut b, &p, &q_mults, &mut cols, &mut fixed, false);
        add_const_mul_wnaf(&mut b, &c, &x_mults, &mut cols, &mut fixed, true);
        for (k, rk) in r[..254].iter().enumerate() {
            if !rk.is_empty() {
                cols[k].push(rk.clone());
            }
        }
        let one = b.one();
        for (t, col) in cols.iter_mut().enumerate() {
            if fixed.bit(t as u64) {
                col.push(one.clone());
            }
        }
        b.zero_sum(cols);
        b
    }
    pub fn new(id: FrobFpId) -> Self {
        Self {
            id,
            table: Self::builder(id).finish(),
        }
    }
    pub fn geometry(id: FrobFpId) -> usize {
        Self::builder(id).gates.len()
    }
    #[inline]
    pub fn evaluate_fixed(id: FrobFpId, inputs: &[u64; 4]) -> [u64; 4] {
        let v = reduce_limbs(*inputs, crate::BASE_MODULUS);
        (Fq::new_unchecked(BigInt::new(v)) * id.constant_fq()).0.0
    }
    #[inline]
    pub fn advice(id: FrobFpId, inputs: &[u64]) -> ([u64; 4], [u64; 4]) {
        assert_eq!(inputs.len(), 4);
        let raw: [u64; 4] = inputs.try_into().unwrap();
        let r = Self::evaluate_fixed(id, &raw);
        let c_limbs = id.constant_limbs();
        let q = mul_low(wrapping_sub(mul_low(raw, c_limbs), r), P_INVERSE);
        (q, r)
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(outputs.len(), 4);
        let (q, r) = Self::advice(self.id, inputs);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &word) in inputs.iter().chain(&r).enumerate() {
            for bit in 0..64 {
                z[j * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        for (j, &word) in q.iter().enumerate() {
            for bit in 0..64 {
                z[Self::QUOTIENT_BIT + j * 64 + bit] = (word >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        for (j, &word) in outputs.iter().enumerate() {
            for bit in 0..64 {
                z[(Self::OUTPUT_WORD + j) * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        z
    }
}

/// Fq-only exact BN254 Fp2 Frobenius constant multiplication:
/// `(a - b*u)*(k0 + k1*u)` when `id.conjugate_input()`, else `(a + b*u)*(k0 + k1*u)`.
/// External 128-bit words: a, b in 0..8; r0, r1 in 8..16.
/// Internal q0, q1 (< 2p) occupy raw Boolean bits 2048..2304 and 2304..2560.
pub(crate) struct Fp2FrobeniusTable {
    pub id: FrobFp2Id,
    pub table: BooleanTable,
}
impl Fp2FrobeniusTable {
    pub const OUTPUT_WORD: usize = 8;
    pub const QUOTIENT_BIT: usize = 2048;
    pub const INITIAL_BITS: usize = 2560;
    pub(crate) fn builder(id: FrobFp2Id) -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for word in 0..16 {
            for bit in 64..128 {
                b.gates[word * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        let value = |word: usize| {
            (0..256)
                .map(|bit| vec![(word + bit / 64) * 128 + bit % 64])
                .collect::<Vec<_>>()
        };
        let mut a = value(0);
        let mut bb = value(4);
        let mut q0: Vec<Expr> = (0..256).map(|bit| vec![Self::QUOTIENT_BIT + bit]).collect();
        let mut q1: Vec<Expr> = (0..256)
            .map(|bit| vec![Self::QUOTIENT_BIT + 256 + bit])
            .collect();
        let mut r0 = value(Self::OUTPUT_WORD);
        let mut r1 = value(Self::OUTPUT_WORD + 4);

        let p = crate::trace::integer(&crate::BASE_MODULUS);
        let two_p: [u64; 4] = crate::trace::limbs(&p * 2u32).try_into().unwrap();
        for v in [&a, &bb, &r0, &r1] {
            b.canonical(v, &crate::BASE_MODULUS);
        }
        for v in [&q0, &q1] {
            b.canonical(v, &two_p);
        }
        for v in [&mut a, &mut bb, &mut r0, &mut r1] {
            for bit in &mut v[254..] {
                b.zero(bit.clone());
                bit.clear();
            }
        }
        for v in [&mut q0, &mut q1] {
            for bit in &mut v[255..] {
                b.zero(bit.clone());
                bit.clear();
            }
        }

        let (k0_limbs, k1_limbs) = id.constant_limbs();
        let k0 = crate::trace::integer(&k0_limbs);
        let k1 = crate::trace::integer(&k1_limbs);
        let p_sq = &p * &p;
        let one = b.one();

        // Exact CRT basis: M_0 = 2^64 times paired Mersenne/Fermat moduli (2^d - 1, 2^d + 1)
        // for prime d ∈ {29, 31, 37, 41, 43, 47} (lcm > 2^512 > 32 * 3p^2), fitting <= 65,536 gates.
        let odd_multiples_4 = |b: &mut BooleanBuilder, x: &[Expr]| -> [Vec<Expr>; 4] {
            let width = x.len() + 3;
            let mut x1 = x.to_vec();
            x1.resize(width, vec![]);
            let mut two_x = vec![vec![]];
            two_x.extend_from_slice(&x1[..width - 1]);
            let x3 = b.add(&x1, &two_x);
            let x5 = b.add(&x3, &two_x);
            let x7 = b.add(&x5, &two_x);
            [x1, x3, x5, x7]
        };

        const W0: usize = 64;
        let mod0 = BigUint::from(1u32) << W0;
        let p_mod0 = &p % &mod0;
        let k0_mod0 = &k0 % &mod0;
        let k1_mod0 = &k1 % &mod0;
        let p_sq_mod0 = &p_sq % &mod0;

        let a0_mults = odd_multiples_4(&mut b, &a[..W0]);
        let b0_mults = odd_multiples_4(&mut b, &bb[..W0]);
        let q0_0_mults = odd_multiples_4(&mut b, &q0[..W0]);
        let q1_0_mults = odd_multiples_4(&mut b, &q1[..W0]);

        let add_wnaf4_mod0 = |b: &mut BooleanBuilder,
                              c: &BigUint,
                              mults: &[Vec<Expr>; 4],
                              cols: &mut [Vec<Expr>],
                              fixed: &mut BigUint,
                              negate: bool| {
            let width = cols.len();
            for (shift, digit) in wnaf_digits(c, 4) {
                let idx = (digit.unsigned_abs() as usize - 1) / 2;
                let mv = &mults[idx];
                let pos = (digit > 0) ^ negate;
                if pos {
                    for (k, e) in mv.iter().enumerate() {
                        if shift + k < width && !e.is_empty() {
                            cols[shift + k].push(e.clone());
                        }
                    }
                } else {
                    for k in 0..mv.len().min(width.saturating_sub(shift)) {
                        cols[shift + k].push(b.xor(&mv[k], &one));
                        *fixed += &mod0 - (BigUint::from(1u32) << (shift + k));
                    }
                }
            }
        };

        let (mut fixed0_0, mut fixed1_0) = if id.conjugate_input() {
            (BigUint::ZERO, &mod0 - &p_sq_mod0)
        } else {
            (&mod0 - &p_sq_mod0, BigUint::ZERO)
        };
        let mut cols0_0 = vec![Vec::new(); W0];
        let mut cols1_0 = vec![Vec::new(); W0];
        if id.conjugate_input() {
            add_wnaf4_mod0(&mut b, &k0_mod0, &a0_mults, &mut cols0_0, &mut fixed0_0, true);
            add_wnaf4_mod0(&mut b, &k1_mod0, &b0_mults, &mut cols0_0, &mut fixed0_0, true);
            add_wnaf4_mod0(&mut b, &p_mod0, &q0_0_mults, &mut cols0_0, &mut fixed0_0, false);

            add_wnaf4_mod0(&mut b, &k0_mod0, &b0_mults, &mut cols1_0, &mut fixed1_0, false);
            add_wnaf4_mod0(&mut b, &k1_mod0, &a0_mults, &mut cols1_0, &mut fixed1_0, true);
            add_wnaf4_mod0(&mut b, &p_mod0, &q1_0_mults, &mut cols1_0, &mut fixed1_0, false);
        } else {
            add_wnaf4_mod0(&mut b, &k1_mod0, &b0_mults, &mut cols0_0, &mut fixed0_0, false);
            add_wnaf4_mod0(&mut b, &k0_mod0, &a0_mults, &mut cols0_0, &mut fixed0_0, true);
            add_wnaf4_mod0(&mut b, &p_mod0, &q0_0_mults, &mut cols0_0, &mut fixed0_0, false);

            add_wnaf4_mod0(&mut b, &k1_mod0, &a0_mults, &mut cols1_0, &mut fixed1_0, true);
            add_wnaf4_mod0(&mut b, &k0_mod0, &b0_mults, &mut cols1_0, &mut fixed1_0, true);
            add_wnaf4_mod0(&mut b, &p_mod0, &q1_0_mults, &mut cols1_0, &mut fixed1_0, false);
        }
        for k in 0..W0 {
            if !r0[k].is_empty() {
                cols0_0[k].push(r0[k].clone());
            }
            if !r1[k].is_empty() {
                cols1_0[k].push(r1[k].clone());
            }
            if fixed0_0.bit(k as u64) {
                cols0_0[k].push(one.clone());
            }
            if fixed1_0.bit(k as u64) {
                cols1_0[k].push(one.clone());
            }
        }
        b.zero_sum(cols0_0);
        b.zero_sum(cols1_0);

        // Helper: CSA-reduce `cols[0..width]` to 2 rows and ripple-add (zero carry-out guaranteed).
        let csa_and_add = |b: &mut BooleanBuilder, mut cols: Vec<Vec<Expr>>| -> Vec<Expr> {
            let width = cols.len();
            for i in 0..width {
                while cols[i].len() > 2 {
                    let x = cols[i].pop().unwrap();
                    let y = cols[i].pop().unwrap();
                    let z = cols[i].pop().unwrap();
                    let xy = b.xor(&x, &y);
                    cols[i].push(b.xor(&xy, &z));
                    if i + 1 < width {
                        let carry = b.majority(&x, &y, &z);
                        cols[i + 1].push(carry);
                    }
                }
            }
            let r0_bits: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
            let r1_bits: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
            b.add(&r0_bits, &r1_bits)
        };

        // Helper: compute x mod (2^d - 1) and x mod (2^d + 1) simultaneously via even/odd blocks (E +- O).
        let fold_pair = |b: &mut BooleanBuilder, x: &[Expr], d: usize| -> (Vec<Expr>, Vec<Expr>) {
            let m_plus: u128 = (1u128 << d) + 1;
            let mut ce = vec![Vec::new(); d + 3];
            let mut co = vec![Vec::new(); d + 3];
            for (bit, e) in x.iter().enumerate() {
                if e.is_empty() {
                    continue;
                }
                let blk = bit / d;
                let r = bit % d;
                if blk & 1 == 0 {
                    ce[r].push(e.clone());
                } else {
                    co[r].push(e.clone());
                }
            }
            for cols in [&mut ce, &mut co] {
                for i in 0..d + 3 {
                    while cols[i].len() > 2 {
                        let xx = cols[i].pop().unwrap();
                        let yy = cols[i].pop().unwrap();
                        let zz = cols[i].pop().unwrap();
                        let xy = b.xor(&xx, &yy);
                        cols[i].push(b.xor(&xy, &zz));
                        if i + 1 < d + 3 {
                            let carry = b.majority(&xx, &yy, &zz);
                            cols[i + 1].push(carry);
                        }
                    }
                }
            }
            let mut cm = vec![Vec::new(); d + 3];
            let mut cp = vec![Vec::new(); d + 3];
            for i in 0..d {
                for e in &ce[i] {
                    cm[i].push(e.clone());
                    cp[i].push(e.clone());
                }
                for e in &co[i] {
                    cm[i].push(e.clone());
                    cp[i].push(b.xor(e, &one));
                }
            }
            for r in 0..3 {
                for e in &ce[d + r] {
                    cm[r].push(e.clone());
                    cp[r].push(b.xor(e, &one));
                }
                for e in &co[d + r] {
                    cm[r].push(e.clone());
                    cp[r].push(e.clone());
                }
            }
            let mut const_neg = 0u128;
            for i in 0..d {
                const_neg = (const_neg + (co[i].len() as u128) * (1u128 << i)) % m_plus;
            }
            for r in 0..3 {
                const_neg = (const_neg + (ce[d + r].len() as u128) * (1u128 << r)) % m_plus;
            }
            let c_off = (m_plus - const_neg) % m_plus;
            for t in 0..=d {
                if (c_off >> t) & 1 == 1 {
                    cp[t].push(one.clone());
                }
            }
            let mat = |b: &mut BooleanBuilder, v: Vec<Expr>| -> Vec<Expr> {
                v.into_iter()
                    .map(|e| if e.len() > 4 { b.push(Gate::Linear(e)) } else { e })
                    .collect()
            };
            let raw_minus = csa_and_add(b, cm);
            let xm_minus = mat(b, raw_minus);
            let raw_plus = csa_and_add(b, cp);
            let xm_plus = mat(b, raw_plus);
            (xm_minus, xm_plus)
        };

        // Helper: accumulate `±c_m * x_m` modulo `m = 2^d + s` using `w = 4` wNAF into `cols[0..d]`.
        let add_mod_wnaf4 = |b: &mut BooleanBuilder,
                             c_m: u128,
                             mults: &[Vec<Expr>; 4],
                             d: usize,
                             s: i8,
                             cols: &mut [Vec<Expr>],
                             fixed: &mut u128,
                             negate: bool| {
            let m: u128 = if s < 0 { (1u128 << d) - 1 } else { (1u128 << d) + 1 };
            let c_big = BigUint::from(c_m);
            for (shift, digit) in wnaf_digits(&c_big, 4) {
                let idx = (digit.unsigned_abs() as usize - 1) / 2;
                let mv = &mults[idx];
                let pos_digit = (digit > 0) ^ negate;
                for (k, e) in mv.iter().enumerate() {
                    let j = shift + k;
                    let blk = j / d;
                    let r = j % d;
                    let flip = s > 0 && (blk & 1) == 1;
                    let pos = pos_digit ^ flip;
                    if pos {
                        if !e.is_empty() {
                            cols[r].push(e.clone());
                        }
                    } else {
                        cols[r].push(b.xor(e, &one));
                        *fixed = (*fixed + m - ((1u128 << r) % m)) % m;
                    }
                }
            }
        };

        const CRT_D: [usize; 6] = [29, 31, 37, 41, 43, 47];
        for d in CRT_D {
            let (am_m, am_p) = fold_pair(&mut b, &a[..254], d);
            let (bm_m, bm_p) = fold_pair(&mut b, &bb[..254], d);
            let (q0m_m, q0m_p) = fold_pair(&mut b, &q0[..255], d);
            let (q1m_m, q1m_p) = fold_pair(&mut b, &q1[..255], d);

            for (s, (a_m, b_m, q0_m, q1_m)) in [
                (-1i8, (&am_m, &bm_m, &q0m_m, &q1m_m)),
                (1i8, (&am_p, &bm_p, &q0m_p, &q1m_p)),
            ] {
                let m: u128 = if s < 0 { (1u128 << d) - 1 } else { (1u128 << d) + 1 };
                let m_big = BigUint::from(m);
                let p_m: u128 = (&p % &m_big).try_into().unwrap();
                let k0_m: u128 = (&k0 % &m_big).try_into().unwrap();
                let k1_m: u128 = (&k1 % &m_big).try_into().unwrap();
                let p_sq_m: u128 = (p_m * p_m) % m;

                let am = odd_multiples_4(&mut b, a_m);
                let bm = odd_multiples_4(&mut b, b_m);
                let q0m = odd_multiples_4(&mut b, q0_m);
                let q1m = odd_multiples_4(&mut b, q1_m);

                let mut cols0 = vec![Vec::new(); d];
                let mut cols1 = vec![Vec::new(); d];
                let (mut f0, mut f1) = if id.conjugate_input() {
                    (0u128, (m - p_sq_m) % m)
                } else {
                    ((m - p_sq_m) % m, 0u128)
                };

                if id.conjugate_input() {
                    add_mod_wnaf4(&mut b, k0_m, &am, d, s, &mut cols0, &mut f0, true);
                    add_mod_wnaf4(&mut b, k1_m, &bm, d, s, &mut cols0, &mut f0, true);
                    add_mod_wnaf4(&mut b, p_m, &q0m, d, s, &mut cols0, &mut f0, false);

                    add_mod_wnaf4(&mut b, k0_m, &bm, d, s, &mut cols1, &mut f1, false);
                    add_mod_wnaf4(&mut b, k1_m, &am, d, s, &mut cols1, &mut f1, true);
                    add_mod_wnaf4(&mut b, p_m, &q1m, d, s, &mut cols1, &mut f1, false);
                } else {
                    add_mod_wnaf4(&mut b, k1_m, &bm, d, s, &mut cols0, &mut f0, false);
                    add_mod_wnaf4(&mut b, k0_m, &am, d, s, &mut cols0, &mut f0, true);
                    add_mod_wnaf4(&mut b, p_m, &q0m, d, s, &mut cols0, &mut f0, false);

                    add_mod_wnaf4(&mut b, k1_m, &am, d, s, &mut cols1, &mut f1, true);
                    add_mod_wnaf4(&mut b, k0_m, &bm, d, s, &mut cols1, &mut f1, true);
                    add_mod_wnaf4(&mut b, p_m, &q1m, d, s, &mut cols1, &mut f1, false);
                }

                for (r_bits, cols, f) in [
                    (&r0[..254], &mut cols0, &mut f0),
                    (&r1[..254], &mut cols1, &mut f1),
                ] {
                    let mut c_neg = 0u128;
                    for (bit, e) in r_bits.iter().enumerate() {
                        if e.is_empty() {
                            continue;
                        }
                        let blk = bit / d;
                        let r = bit % d;
                        if s > 0 && (blk & 1) == 1 {
                            cols[r].push(b.xor(e, &one));
                            c_neg = (c_neg + (1u128 << r)) % m;
                        } else {
                            cols[r].push(e.clone());
                        }
                    }
                    if c_neg != 0 {
                        *f = (*f + m - c_neg) % m;
                    }
                    for t in 0..d {
                        if (*f >> t) & 1 == 1 {
                            cols[t].push(one.clone());
                        }
                    }
                }
                for (mut cols, f) in [(cols0, f0), (cols1, f1)] {
                    let extra_d = usize::from((f >> d) & 1 == 1);
                    let max_sum: u128 = cols
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (c.len() as u128) << i)
                        .sum::<u128>()
                        + ((extra_d as u128) << d);
                    let div = max_sum >> d;
                    let guard = ((div + 1).next_power_of_two().trailing_zeros() as usize).max(2);
                    cols.resize(d + guard, Vec::new());
                    if extra_d == 1 {
                        cols[d].push(one.clone());
                    }
                    let s_val = csa_and_add(&mut b, cols);
                    let s_lo = &s_val[..d];
                    let s_hi = &s_val[d..];
                    if s < 0 {
                        let mut a_in = s_lo.to_vec();
                        a_in.resize(d + 1, vec![]);
                        let mut b_in = s_hi.to_vec();
                        b_in.resize(d + 1, vec![]);
                        let val = b.add(&a_in, &b_in);
                        b.zero(val[d].clone());
                        for bit in &val[1..d] {
                            let diff = b.xor(bit, &val[0]);
                            b.zero(diff);
                        }
                    } else {
                        // 0 <= s_lo < 2^d and 0 <= s_hi < 2^guard << 2^d, so s_lo - s_hi ≡ 0 mod (2^d + 1) iff s_lo == s_hi.
                        for i in 0..s_hi.len() {
                            let diff = b.xor(&s_lo[i], &s_hi[i]);
                            b.zero(diff);
                        }
                        for bit in &s_lo[s_hi.len()..] {
                            b.zero(bit.clone());
                        }
                    }
                }
            }
        }
        b
    }
    pub fn new(id: FrobFp2Id) -> Self {
        Self {
            id,
            table: Self::builder(id).finish(),
        }
    }
    pub fn geometry(id: FrobFp2Id) -> usize {
        Self::builder(id).gates.len()
    }
    #[inline]
    pub fn evaluate_fixed(id: FrobFp2Id, inputs: &[u64; 8]) -> [u64; 8] {
        let v0 = reduce_limbs(inputs[..4].try_into().unwrap(), crate::BASE_MODULUS);
        let v1 = reduce_limbs(inputs[4..8].try_into().unwrap(), crate::BASE_MODULUS);
        let f0 = Fq::new_unchecked(BigInt::new(v0));
        let f1 = Fq::new_unchecked(BigInt::new(v1));
        let c = id.constant_fq2();
        let a_k0 = f0 * c.c0;
        let b_k1 = f1 * c.c1;
        let a_k1 = f0 * c.c1;
        let b_k0 = f1 * c.c0;
        let (r0, r1) = if id.conjugate_input() {
            ((a_k0 + b_k1).0.0, (a_k1 - b_k0).0.0)
        } else {
            ((a_k0 - b_k1).0.0, (a_k1 + b_k0).0.0)
        };
        std::array::from_fn(|i| if i < 4 { r0[i] } else { r1[i - 4] })
    }
    #[inline]
    pub fn advice(id: FrobFp2Id, inputs: &[u64]) -> ([u64; 8], [u64; 8]) {
        assert_eq!(inputs.len(), 8);
        let raw_a: [u64; 4] = inputs[..4].try_into().unwrap();
        let raw_b: [u64; 4] = inputs[4..8].try_into().unwrap();
        let r = Self::evaluate_fixed(id, inputs.try_into().unwrap());
        let r0: [u64; 4] = r[..4].try_into().unwrap();
        let r1: [u64; 4] = r[4..8].try_into().unwrap();
        let (k0, k1) = id.constant_limbs();
        let ak0 = mul_low(raw_a, k0);
        let bk1 = mul_low(raw_b, k1);
        let ak1 = mul_low(raw_a, k1);
        let bk0 = mul_low(raw_b, k0);
        let (x0, x1) = if id.conjugate_input() {
            (
                wrapping_add(ak0, bk1),
                wrapping_sub(wrapping_add(P_SQUARED_LOW, ak1), bk0),
            )
        } else {
            (
                wrapping_sub(wrapping_add(P_SQUARED_LOW, ak0), bk1),
                wrapping_add(ak1, bk0),
            )
        };
        let q0 = mul_low(wrapping_sub(x0, r0), P_INVERSE);
        let q1 = mul_low(wrapping_sub(x1, r1), P_INVERSE);
        let q = std::array::from_fn(|i| if i < 4 { q0[i] } else { q1[i - 4] });
        (q, r)
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(outputs.len(), 8);
        let (q, r) = Self::advice(self.id, inputs);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &word) in inputs.iter().chain(&r).enumerate() {
            for bit in 0..64 {
                z[j * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        for (j, &word) in q.iter().enumerate() {
            for bit in 0..64 {
                z[Self::QUOTIENT_BIT + j * 64 + bit] = (word >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        for (j, &word) in outputs.iter().enumerate() {
            for bit in 0..64 {
                z[(Self::OUTPUT_WORD + j) * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        z
    }
}

#[cfg(test)]
mod frobenius_table_tests {
    use super::*;
    use crate::trace::{integer, limbs};

    #[test]
    fn fp_mul_const_tables_exact_and_reject_invalid() {
        let p = integer(&crate::BASE_MODULUS);
        let max = &p - 1u32;
        for id in FrobFpId::ALL {
            let table = FpMulConstTable::new(id);
            assert_eq!(table.table.one, FpMulConstTable::INITIAL_BITS);
            assert!(
                table.table.gates.len() <= 32_768,
                "{id:?} gates={} exceeded 32768",
                table.table.gates.len()
            );
            println!(
                "FP_MUL_CONST_TABLE {id:?} useful={} width={}",
                table.table.gates.len(),
                table.table.r1cs.k()
            );
            let c_int = integer(&id.constant_limbs());
            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (id as u64);
            let mut cases = vec![BigUint::ZERO, BigUint::from(1u32), max.clone()];
            for _ in 0..8 {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                });
                cases.push(integer(&words) % &p);
            }
            for x in &cases {
                let x_limbs: [u64; 4] = limbs(x.clone()).try_into().unwrap();
                let out = FpMulConstTable::evaluate_fixed(id, &x_limbs);
                assert_eq!(integer(&out), (x * &c_int) % &p);
                let z = table.witness(&x_limbs, &out);
                assert!(table.table.satisfies(&z), "honest {id:?}");
                // Forged output and congruent alias rejected.
                for bad_r in [(integer(&out) + 1u32) % &p, integer(&out) + &p] {
                    if bad_r.bits() <= 256 {
                        let bad_limbs = limbs(bad_r);
                        assert!(!table.table.satisfies(&table.witness(&x_limbs, &bad_limbs)));
                    }
                }
                // Noncanonical input rejected.
                let mut bad_in = table.witness(&crate::BASE_MODULUS, &[0; 4]);
                table.table.fill(&mut bad_in);
                assert!(!table.table.satisfies(&bad_in));
                // Nonzero high half rejected.
                let mut hi = z.clone();
                hi[64] = true;
                assert!(!table.table.satisfies(&hi));
            }
        }
    }

    #[test]
    fn fp2_frobenius_tables_exact_and_reject_invalid() {
        let p = integer(&crate::BASE_MODULUS);
        let max = &p - 1u32;
        for id in FrobFp2Id::ALL {
            let table = Fp2FrobeniusTable::new(id);
            assert_eq!(table.table.one, Fp2FrobeniusTable::INITIAL_BITS);
            assert!(
                table.table.gates.len() <= 65_536,
                "{id:?} gates={} exceeded 65536",
                table.table.gates.len()
            );
            println!(
                "FP2_FROBENIUS_TABLE {id:?} useful={} width={}",
                table.table.gates.len(),
                table.table.r1cs.k()
            );
            let c_fq2 = id.constant_fq2();
            let mut seed = 0x517c_c1b7_2722_0a95u64 ^ (id as u64);
            let mut rand_fq = || {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                });
                integer(&words) % &p
            };
            let mut cases = vec![
                [BigUint::ZERO, BigUint::ZERO],
                [BigUint::from(1u32), BigUint::ZERO],
                [BigUint::ZERO, BigUint::from(1u32)],
                [max.clone(), max.clone()],
                [BigUint::from(1u32), max.clone()],
                [max.clone(), BigUint::from(1u32)],
            ];
            for _ in 0..8 {
                cases.push([rand_fq(), rand_fq()]);
            }
            for [a, b] in &cases {
                let ins: [u64; 8] = [limbs(a.clone()), limbs(b.clone())]
                    .concat()
                    .try_into()
                    .unwrap();
                let out = Fp2FrobeniusTable::evaluate_fixed(id, &ins);
                let fa = Fq::from_bigint(BigInt::new(ins[..4].try_into().unwrap())).unwrap();
                let fb = Fq::from_bigint(BigInt::new(ins[4..8].try_into().unwrap())).unwrap();
                let in_fq2 = if id.conjugate_input() {
                    Fq2::new(fa, -fb)
                } else {
                    Fq2::new(fa, fb)
                };
                let expected = in_fq2 * c_fq2;
                assert_eq!(out[..4], expected.c0.into_bigint().0);
                assert_eq!(out[4..8], expected.c1.into_bigint().0);
                let z = table.witness(&ins, &out);
                assert!(table.table.satisfies(&z), "honest {id:?}");
                // Forged output bit & congruent alias rejected.
                for comp in [0usize, 1] {
                    let cur = integer(&out[4 * comp..4 * comp + 4]);
                    for bad_val in [(&cur + 1u32) % &p, &cur + &p] {
                        if bad_val.bits() <= 256 {
                            let mut bad_out = out;
                            bad_out[4 * comp..4 * comp + 4].copy_from_slice(&limbs(bad_val));
                            assert!(!table.table.satisfies(&table.witness(&ins, &bad_out)));
                        }
                    }
                }
                // Noncanonical input rejected.
                let mut bad_ins = ins;
                bad_ins[..4].copy_from_slice(&crate::BASE_MODULUS);
                let bad_out = Fp2FrobeniusTable::evaluate_fixed(id, &bad_ins);
                assert!(!table.table.satisfies(&table.witness(&bad_ins, &bad_out)));
                // Nonzero high half rejected.
                let mut hi = z.clone();
                hi[64] = true;
                assert!(!table.table.satisfies(&hi));
            }
        }
    }
}
