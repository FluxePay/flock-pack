//! Complete fixed-key BN254 Groth16 relation and bounded Flock arithmetic tables.
//!
//! [`MulCircuit`] constrains canonical inputs, quotient and result through the
//! integer equation `a*b = quotient*modulus + result`. No host acceptance bit is used.
//! [`groth16`] emits the complete relation; [`backend`] binds its tables and public inputs.

use flock_core::r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout};
use num_bigint::BigUint;
use std::sync::OnceLock;

pub mod backend;
pub mod extension;
pub mod groth16;
pub mod group;
pub mod pairing;
pub mod snarkpack;
pub mod tables;
pub mod trace;
mod transcript;
mod weighted_scalar;
pub use trace::PrimeField;

pub const BASE_MODULUS: [u64; 4] = [
    0x3c208c16d87cfd47,
    0x97816a916871ca8d,
    0xb85045b68181585d,
    0x30644e72e131a029,
];
pub const SCALAR_MODULUS: [u64; 4] = [
    0x43e1f593f0000001,
    0x2833e84879b97091,
    0xb85045b68181585d,
    0x30644e72e131a029,
];
const ONE: usize = 1024;
const ZERO: usize = 1025;

#[derive(Clone)]
enum Op {
    Input,
    Xor(Vec<usize>),
    And(usize, usize),
    AssertZero(Vec<usize>),
}

struct Builder {
    ops: Vec<Op>,
}

impl Builder {
    fn new() -> Self {
        let mut ops = vec![Op::Input; 1026];
        ops[ZERO] = Op::Xor(vec![]);
        Self { ops }
    }
    fn push(&mut self, op: Op) -> usize {
        let i = self.ops.len();
        self.ops.push(op);
        i
    }
    fn xor(&mut self, a: usize, b: usize) -> usize {
        if a == b {
            ZERO
        } else if a == ZERO {
            b
        } else if b == ZERO {
            a
        } else {
            self.push(Op::Xor(vec![a, b]))
        }
    }
    fn and(&mut self, a: usize, b: usize) -> usize {
        if a == ZERO || b == ZERO {
            ZERO
        } else if a == ONE || a == b {
            b
        } else if b == ONE {
            a
        } else {
            self.push(Op::And(a, b))
        }
    }
    fn assert_zero(&mut self, terms: Vec<usize>) {
        self.push(Op::AssertZero(terms));
    }
    fn add(&mut self, a: &[usize], b: &[usize]) -> Vec<usize> {
        assert_eq!(a.len(), b.len());
        let mut carry = ZERO;
        let mut out = Vec::with_capacity(a.len());
        for (&a, &b) in a.iter().zip(b) {
            let ab = self.xor(a, b);
            out.push(self.xor(ab, carry));
            let c1 = self.and(a, b);
            let c2 = self.and(ab, carry);
            carry = self.xor(c1, c2);
        }
        self.assert_zero(vec![carry]);
        out
    }
    fn mul(&mut self, a: &[usize], b: &[usize]) -> Vec<usize> {
        let mut out = vec![ZERO; a.len() + b.len()];
        for (j, &bit) in b.iter().enumerate() {
            let mut row = vec![ZERO; out.len()];
            for (i, &abit) in a.iter().enumerate() {
                row[i + j] = self.and(abit, bit);
            }
            out = self.add(&out, &row);
        }
        out
    }
    fn canonical(&mut self, a: &[usize], modulus: &[usize]) {
        // Carry out of a + ~modulus + 1 is one exactly when a >= modulus.
        let mut carry = ONE;
        for (&a, &p) in a.iter().zip(modulus) {
            let not_p = if p == ONE { ZERO } else { ONE };
            let ab = self.xor(a, not_p);
            let c1 = self.and(a, not_p);
            let c2 = self.and(ab, carry);
            carry = self.xor(c1, c2);
        }
        self.assert_zero(vec![carry]);
    }
}

/// One reusable Boolean table for canonical BN254 modular multiplication.
///
/// Bits 0..256 and 256..512 are operands; 512..768 is the quotient;
/// 768..1024 is the result. The constant-one column is pinned by Flock.
pub struct MulCircuit {
    modulus: BigUint,
    ops: Vec<Op>,
    r1cs: BlockR1cs,
}

impl MulCircuit {
    pub fn new(modulus: [u64; 4]) -> Self {
        assert!(modulus == BASE_MODULUS || modulus == SCALAR_MODULUS);
        let p = (0..256)
            .map(|i| {
                if (modulus[i / 64] >> (i % 64)) & 1 == 1 {
                    ONE
                } else {
                    ZERO
                }
            })
            .collect::<Vec<_>>();
        let mut b = Builder::new();
        let a = (0..256).collect::<Vec<_>>();
        let c = (256..512).collect::<Vec<_>>();
        let quotient = (512..768).collect::<Vec<_>>();
        let result = (768..1024).collect::<Vec<_>>();
        for value in [&a, &c, &quotient, &result] {
            b.canonical(value, &p);
        }
        let lhs = b.mul(&a, &c);
        let qp = b.mul(&quotient, &p);
        let mut padded = result;
        padded.resize(512, ZERO);
        let rhs = b.add(&qp, &padded);
        for (a, bbit) in lhs.into_iter().zip(rhs) {
            b.assert_zero(vec![a, bbit]);
        }
        let useful_bits = b.ops.len();
        let k_log = useful_bits.next_power_of_two().ilog2() as usize;
        let k = 1 << k_log;
        let mut a_rows = Vec::with_capacity(k);
        let mut b_rows = Vec::with_capacity(k);
        for (i, op) in b.ops.iter().enumerate() {
            let (a, b) = match op {
                Op::Input => (vec![i], vec![i]),
                Op::Xor(terms) => (terms.clone(), vec![ONE]),
                Op::And(a, b) => (vec![*a], vec![*b]),
                // z = (z+1)*e has a Boolean solution iff e=0; then z=0.
                Op::AssertZero(terms) => (vec![i, ONE], terms.clone()),
            };
            a_rows.push(a);
            b_rows.push(b);
        }
        a_rows.resize(k, vec![]);
        b_rows.resize(k, vec![]);
        let r1cs = BlockR1cs {
            m: k_log,
            k_log,
            k_skip: 3,
            useful_bits,
            a_0: SparseBinaryMatrix::new(k, k, a_rows),
            b_0: SparseBinaryMatrix::new(k, k, b_rows),
            c_0: SparseBinaryMatrix::new(k, k, (0..k).map(|i| vec![i]).collect()),
            layout: WitnessLayout::RowMajor,
            const_pin: Some(ONE),
            digest_cache: OnceLock::new(),
            csc_cache: OnceLock::new(),
        };
        Self {
            modulus: BigUint::from_bytes_le(
                &modulus
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            ops: b.ops,
            r1cs,
        }
    }

    /// Generates integer-division hints and all gate values, without accepting or rejecting inputs.
    pub fn witness(&self, a: &BigUint, b: &BigUint) -> Vec<bool> {
        assert!(a.bits() <= 256 && b.bits() <= 256);
        let product = a * b;
        let values = [
            a.clone(),
            b.clone(),
            &product / &self.modulus,
            &product % &self.modulus,
        ];
        let mut z = vec![false; self.r1cs.n()];
        for (j, v) in values.iter().enumerate() {
            for i in 0..256 {
                z[j * 256 + i] = v.bit(i as u64);
            }
        }
        z[ONE] = true;
        for (i, op) in self.ops.iter().enumerate().skip(1026) {
            z[i] = match op {
                Op::Input => unreachable!(),
                Op::Xor(terms) => terms.iter().fold(false, |a, &j| a ^ z[j]),
                Op::And(a, b) => z[*a] & z[*b],
                Op::AssertZero(_) => false,
            };
        }
        z
    }

    /// Checks the actual sparse matrix relation and the protocol's constant pin.
    pub fn satisfies(&self, z: &[bool]) -> bool {
        if z.len() != self.r1cs.n() || !z[ONE] {
            return false;
        }
        self.r1cs
            .a_0
            .rows
            .iter()
            .zip(self.r1cs.b_0.rows.iter())
            .zip(z)
            .all(|((a, b), &c)| {
                let x = a.iter().fold(false, |acc, &i| acc ^ z[i]);
                let y = b.iter().fold(false, |acc, &i| acc ^ z[i]);
                (x & y) == c
            })
    }
    pub fn result(&self, z: &[bool]) -> BigUint {
        let mut bytes = [0u8; 32];
        for i in 0..256 {
            bytes[i / 8] |= (z[768 + i] as u8) << (i % 8);
        }
        BigUint::from_bytes_le(&bytes)
    }
    pub fn r1cs(&self) -> &BlockR1cs {
        &self.r1cs
    }
    pub fn useful_bits(&self) -> usize {
        self.ops.len()
    }
    pub fn nonzeros(&self) -> usize {
        [&self.r1cs.a_0, &self.r1cs.b_0, &self.r1cs.c_0]
            .into_iter()
            .map(|m| m.rows.iter().map(Vec::len).sum::<usize>())
            .sum()
    }
}
