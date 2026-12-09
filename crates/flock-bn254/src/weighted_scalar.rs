//! Exact bounded integer relation t + rho*x = q*r + next, without truncation.
use crate::{
    SCALAR_MODULUS,
    tables::{BooleanBuilder, BooleanTable, Expr, Gate},
    trace::integer,
};
use num_bigint::BigUint;

pub(crate) struct ScalarTable {
    pub table: BooleanTable,
}
fn wide(mut a: Vec<Expr>, shift: usize) -> Vec<Expr> {
    let mut out = vec![vec![]; shift];
    out.append(&mut a);
    out.resize(384, vec![]);
    out
}
fn product(b: &mut BooleanBuilder, bounded: &[Expr], full: &[Expr]) -> Vec<Expr> {
    // Two 128-by-128 integer products plus the separately constrained high bit.
    let low = b.mul(&bounded[..128], &full[..128]);
    let high = b.mul(&bounded[..128], &full[128..]);
    let top = full.iter().map(|v| b.and(&bounded[128], v)).collect();
    let sum = b.add(&wide(low, 0), &wide(high, 128));
    b.add(&sum, &wide(top, 128))
}
fn bounded(b: &mut BooleanBuilder, a: &[Expr], nonzero: bool) {
    for bit in &a[129..] {
        b.zero(bit.clone());
    }
    for bit in &a[..128] {
        let excess = b.and(bit, &a[128]);
        b.zero(excess);
    }
    if nonzero {
        let mut zero = b.one();
        for bit in &a[..129] {
            let neg = b.xor(bit, &b.one());
            zero = b.and(&zero, &neg);
        }
        b.zero(zero);
    }
}
impl ScalarTable {
    pub(crate) fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(2560);
        for word in 0..20 {
            for bit in 64..128 {
                b.gates[word * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        let value = |word: usize| {
            (0..256)
                .map(|bit| vec![(word + bit / 64) * 128 + bit % 64])
                .collect::<Vec<_>>()
        };
        let rho = value(0);
        let x = value(4);
        let t = value(8);
        let q = value(12);
        let next = value(16);
        bounded(&mut b, &rho, true);
        bounded(&mut b, &q, false);
        for a in [&x, &t, &next] {
            b.canonical(a, &SCALAR_MODULUS);
        }
        let r = (0..256)
            .map(|bit| {
                if SCALAR_MODULUS[bit / 64] >> (bit % 64) & 1 == 1 {
                    b.one()
                } else {
                    vec![]
                }
            })
            .collect::<Vec<_>>();
        let lhs = product(&mut b, &rho, &x);
        let lhs = b.add(&lhs, &wide(t, 0));
        let rhs = product(&mut b, &q, &r);
        let rhs = b.add(&rhs, &wide(next, 0));
        // Both bounded sides are <2^382. No 384-bit wrap or unused high bits.
        for bit in lhs[382..].iter().chain(&rhs[382..]) {
            b.zero(bit.clone());
        }
        for (a, c) in lhs.iter().zip(&rhs) {
            let difference = b.xor(a, c);
            b.zero(difference);
        }
        b
    }
    pub fn new() -> Self {
        Self {
            table: Self::builder().finish(),
        }
    }
    pub fn geometry() -> usize {
        Self::builder().gates.len()
    }
    pub fn advice(inputs: &[u64]) -> (BigUint, BigUint) {
        assert_eq!(inputs.len(), 12);
        let value = integer(&inputs[..4]) * integer(&inputs[4..8]) + integer(&inputs[8..12]);
        let r = integer(&SCALAR_MODULUS);
        (&value / &r, value % r)
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        assert_eq!(outputs.len(), 4);
        let (q, r) = Self::advice(inputs);
        let mut q = q.to_u64_digits();
        q.resize(4, 0);
        let mut r = r.to_u64_digits();
        r.resize(4, 0);
        let words = inputs.iter().chain(&q).chain(&r);
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &word) in words.enumerate() {
            for bit in 0..64 {
                z[j * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        for (j, &word) in outputs.iter().enumerate() {
            for bit in 0..64 {
                z[(16 + j) * 128 + bit] = (word >> bit) & 1 != 0;
            }
        }
        z
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn limbs(x: &BigUint) -> Vec<u64> {
        let mut v = x.to_u64_digits();
        v.resize(4, 0);
        v
    }
    fn set(z: &mut [bool], word: usize, x: &BigUint) {
        for bit in 0..256 {
            z[(word + bit / 64) * 128 + bit % 64] = x.bit(bit as u64);
        }
    }
    #[test]
    fn weighted_bounded_scalar_matrices() {
        let table = ScalarTable::new();
        assert!(
            table.table.r1cs.k() <= 65536,
            "bounded scalar table too wide: {}",
            table.table.gates.len()
        );
        let r = integer(&SCALAR_MODULUS);
        let h: BigUint = BigUint::from(1u32) << 128usize;
        let mut cases = vec![
            (BigUint::from(1u32), BigUint::ZERO, BigUint::ZERO),
            (h.clone(), &r - 1u32, &r - 1u32),
            (&h - 1u32, &r - 1u32, BigUint::ZERO),
        ];
        let mut seed = 0x42a1899d951f9e29u64;
        for _ in 0..16 {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let rho = integer(&[next(), next()]) + 1u32;
            let x = integer(&[next(), next(), next(), next()]) % &r;
            let t = integer(&[next(), next(), next(), next()]) % &r;
            cases.push((rho, x, t));
        }
        for (rho, x, t) in cases {
            let inputs = [limbs(&rho), limbs(&x), limbs(&t)].concat();
            let (q, result) = ScalarTable::advice(&inputs);
            assert_eq!(&rho * &x + &t, &q * &r + &result);
            let mut z = table.witness(&inputs, &limbs(&result));
            assert!(table.table.satisfies(&z));
            for bit in (2560..table.table.gates.len()).step_by(997) {
                z[bit] ^= true;
                assert!(!table.table.satisfies(&z));
                z[bit] ^= true;
            }
            for (word, alias) in [
                (0, BigUint::ZERO),
                (0, &h + 1u32),
                (0, &rho + &r),
                (4, &x + &r),
                (8, &t + &r),
                (12, &q + 1u32),
                (12, &h + 1u32),
                (16, &result + &r),
            ] {
                let mut bad = z.clone();
                set(&mut bad, word, &alias);
                table.table.fill(&mut bad);
                assert!(!table.table.satisfies(&bad), "alias word={word}");
            }
            if rho == h && x == &r - 1u32 && t == &r - 1u32 {
                assert_eq!(q, h);
            }
        }
        println!(
            "BOUNDED_SCALAR useful={} k={}",
            table.table.gates.len(),
            table.table.r1cs.k()
        );
    }
}
