//! Pure `TableClass::Boolean` R1CS tables for `LNPS-over-Akita Flock outer aggregation` Stage B:
//! - [`Fp64PseudoMersenneMulTable`]: exact multiplication mod $p = 2^{64} - 59$
//!   with nondeterministic $q \in [0, p)$ and explicit `carry_out_128 == 0` + $c < p$.
//! - [`Fp64ModAddSubTable`]: unified modular add/sub mod $p = 2^{64} - 59$ with $< p$.
//! - [`Fp64SlotDotTable`]: batched Winograd + CRT accumulation over $M = 13$ 62-bit
//!   $W_{i,k}$ words shared across all 4 coordinates of $(\boldsymbol{\zeta}_1, \boldsymbol{\zeta}_2)$
//!   with single mod-$p$ reduction per chunk.
//! - [`KeccakF1600Table`]: 24-round Keccak-$f[1600]$ permutation for `Akita`'s
//!   `Keccak` Spongefish transcript.
//! - [`TernaryFsDeriveTable`]: deterministic 24-step Fisher-Yates + sign-bit check
//!   from 100 `BLAKE3-XOF` bytes to 64 packed 2-bit trits.
//! - [`SlotPack62Table`]: domain/padding/canonical-$h_{\text{lat},i}$ check + LSB-first
//!   62-bit limb packer from `BLAKE3` message words to `Fp64SlotDot` inputs.
//! - [`Word64XorTable`]: 2-lane 64-bit XOR for Keccak Spongefish rate absorption.

use flock_core::{
    r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout},
    schedule::{IoWord, TableType},
};
use flock_field::F128;
use num_bigint::BigUint;
use rayon::prelude::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Locked base prime $p = 2^{64} - 59$.
pub const FP64_MODULUS: u64 = 0xFFFF_FFFF_FFFF_FFC5;
/// $2^{64} - p = 59$.
pub const FP64_OFFSET: u64 = 59;

/// Canonical quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2 - 2)$.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Fp64Ext2 {
    pub c0: u64,
    pub c1: u64,
}

impl Fp64Ext2 {
    pub const ZERO: Self = Self { c0: 0, c1: 0 };
    pub const ONE: Self = Self { c0: 1, c1: 0 };

    #[inline(always)]
    pub const fn new(c0: u64, c1: u64) -> Self {
        Self {
            c0: fp64_canonical(c0),
            c1: fp64_canonical(c1),
        }
    }

    #[inline(always)]
    pub const fn from_base(c0: u64) -> Self {
        Self {
            c0: fp64_canonical(c0),
            c1: 0,
        }
    }

    #[inline(always)]
    pub const fn as_pair(self) -> [u64; 2] {
        [self.c0, self.c1]
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        let [c0, c1] = fp64_ext2_add([self.c0, self.c1], [rhs.c0, rhs.c1]);
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        let [c0, c1] = fp64_ext2_sub([self.c0, self.c1], [rhs.c0, rhs.c1]);
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let [c0, c1] = fp64_ext2_mul([self.c0, self.c1], [rhs.c0, rhs.c1]);
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn mul_base(self, s: u64) -> Self {
        let s = fp64_canonical(s);
        Self {
            c0: fp64_mul(self.c0, s),
            c1: fp64_mul(self.c1, s),
        }
    }
}

// ---------------------------------------------------------------------------
// Native Fp64 / Fp64Ext2 (V^2 - 2) / Keccak-f[1600] helpers
// ---------------------------------------------------------------------------

#[inline(always)]
pub const fn div_rem_fp64(rem: u128) -> (u128, u64) {
    let hi = (rem >> 64) as u64;
    let lo = rem as u64;
    let s = (lo as u128) + (hi as u128) * (FP64_OFFSET as u128);
    let s_hi = (s >> 64) as u64;
    let s_lo = s as u64;
    let r2 = (s_lo as u128) + (s_hi as u128) * (FP64_OFFSET as u128);
    let q_tot = (hi as u128) + (s_hi as u128);
    let p = FP64_MODULUS as u128;
    if r2 >= p {
        (q_tot + 1, (r2 - p) as u64)
    } else {
        (q_tot, r2 as u64)
    }
}

#[inline(always)]
pub const fn fp64_canonical(x: u64) -> u64 {
    if x >= FP64_MODULUS {
        x - FP64_MODULUS
    } else {
        x
    }
}

#[inline(always)]
pub const fn fp64_from_u64(x: u64) -> u64 {
    fp64_canonical(x)
}

#[inline(always)]
pub const fn fp64_add(a: u64, b: u64) -> u64 {
    let sum = (a as u128) + (b as u128);
    let p = FP64_MODULUS as u128;
    if sum >= p {
        (sum - p) as u64
    } else {
        sum as u64
    }
}

#[inline(always)]
pub const fn fp64_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        (FP64_MODULUS - b) + a
    }
}

#[inline(always)]
pub const fn fp64_mul(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = prod as u64 as u128;
    let hi = (prod >> 64) as u64 as u128;
    let s = lo + hi * (FP64_OFFSET as u128);
    let s_lo = s as u64 as u128;
    let s_hi = s >> 64;
    let r = s_lo + s_hi * (FP64_OFFSET as u128);
    let r64 = r as u64;
    if (r >> 64) != 0 || r64 >= FP64_MODULUS {
        r64.wrapping_sub(FP64_MODULUS)
    } else {
        r64
    }
}

#[inline(always)]
pub const fn fp64_ext2_add(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [fp64_add(a[0], b[0]), fp64_add(a[1], b[1])]
}

#[inline(always)]
pub const fn fp64_ext2_sub(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [fp64_sub(a[0], b[0]), fp64_sub(a[1], b[1])]
}

/// Multiplication in $\mathbb{F}_{p^2} = \mathbb{F}_p[V] / (V^2 - 2)$.
#[inline(always)]
pub const fn fp64_ext2_mul(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    let a0b0 = fp64_mul(a[0], b[0]);
    let a1b1 = fp64_mul(a[1], b[1]);
    let two_a1b1 = fp64_add(a1b1, a1b1);
    let c0 = fp64_add(a0b0, two_a1b1);
    let a0b1 = fp64_mul(a[0], b[1]);
    let a1b0 = fp64_mul(a[1], b[0]);
    let c1 = fp64_add(a0b1, a1b0);
    [c0, c1]
}

#[inline]
pub fn keccak_f1600_native(state: &mut [u64; 25]) {
    keccak::f1600(state);
}

// ---------------------------------------------------------------------------
// BooleanBuilder / BooleanTable / GateProgram (matching flock-bn254)
// ---------------------------------------------------------------------------

pub type Expr = Vec<usize>;

#[derive(Clone, Debug)]
pub enum Gate {
    Input,
    Product(Expr, Expr),
    Linear(Expr),
    Zero(Expr),
}

pub struct BooleanBuilder {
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

    #[inline]
    pub fn one(&self) -> Expr {
        vec![self.one]
    }

    #[inline]
    pub fn push(&mut self, g: Gate) -> Expr {
        let i = self.gates.len();
        self.gates.push(g);
        vec![i]
    }

    pub fn xor_no_mat(a: &Expr, b: &Expr) -> Expr {
        let mut v = Vec::with_capacity(a.len() + b.len());
        v.extend_from_slice(a);
        v.extend_from_slice(b);
        v.sort_unstable();
        let mut out = Vec::with_capacity(v.len());
        for x in v {
            if out.last() == Some(&x) {
                out.pop();
            } else {
                out.push(x);
            }
        }
        out
    }

    pub fn xor(&mut self, a: &Expr, b: &Expr) -> Expr {
        let out = Self::xor_no_mat(a, b);
        if out.len() > 127 {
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

    pub fn materialize(&mut self, vec: Vec<Expr>, thresh: usize) -> Vec<Expr> {
        vec.into_iter()
            .map(|e| {
                if e.len() > thresh {
                    self.push(Gate::Linear(e))
                } else {
                    e
                }
            })
            .collect()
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
        let mut operands = [a, b, c];
        operands.sort_by_key(|e| std::cmp::Reverse(e.len()));
        let [x, y, z] = operands;
        let xz = self.xor(x, z);
        let yz = self.xor(y, z);
        let product = self.and(&xz, &yz);
        self.xor(&product, z)
    }

    pub fn add_with_carry(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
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

    pub fn add_trunc(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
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

    pub fn csa_reduce_columns(&mut self, cols: &mut [Vec<Expr>]) {
        let width = cols.len();
        for i in 0..width {
            while cols[i].len() > 2 {
                let x = cols[i].pop().unwrap();
                let y = cols[i].pop().unwrap();
                let z = cols[i].pop().unwrap();
                let xy = self.xor(&x, &y);
                cols[i].push(self.xor(&xy, &z));
                let carry = self.majority(&x, &y, &z);
                if i + 1 < width {
                    cols[i + 1].push(carry);
                } else {
                    self.zero(carry);
                }
            }
        }
    }

    pub fn csa_reduce_columns_trunc(&mut self, cols: &mut [Vec<Expr>]) {
        let width = cols.len();
        for i in 0..width {
            while cols[i].len() > 2 {
                let x = cols[i].pop().unwrap();
                let y = cols[i].pop().unwrap();
                let z = cols[i].pop().unwrap();
                let xy = self.xor(&x, &y);
                cols[i].push(self.xor(&xy, &z));
                if i + 1 < width {
                    let carry = self.majority(&x, &y, &z);
                    cols[i + 1].push(carry);
                }
            }
        }
    }

    /// Constrains unsigned `a < p_64` for 64-bit `a` and `p_64 = FP64_MODULUS`.
    pub fn canonical_fp64(&mut self, a: &[Expr]) {
        assert_eq!(a.len(), 64);
        let mut carry = self.one();
        for (i, bit) in a.iter().enumerate() {
            let t = self.and(bit, &carry);
            carry = if (FP64_MODULUS >> i) & 1 == 1 {
                t
            } else {
                let t2 = self.xor(bit, &carry);
                self.xor(&t2, &t)
            };
        }
        self.zero(carry);
    }

    /// Schoolbook product of `a` (`na` bits) and `b` (`nb` bits), CSA-reduced + added
    /// into exact `na + nb` bits.
    pub fn mul_schoolbook(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        let w = a.len() + b.len();
        let mut cols = vec![Vec::new(); w];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                let p = self.and(ai, bj);
                if !p.is_empty() {
                    cols[i + j].push(p);
                }
            }
        }
        self.csa_reduce_columns(&mut cols);
        let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        let mut sum = self.add_with_carry(&aa, &bb);
        let overflow = sum.pop().unwrap();
        self.zero(overflow);
        sum
    }

    /// Pure-CSA Karatsuba `n x n` (`n` power of 2, `n <= 64`) returning `(cols, offset)` such
    /// that the weighted sum of `cols` equals `a * b + offset` with no intermediate ripple-carry
    /// adders on recursive sub-products.
    pub fn mul_karatsuba_csa(&mut self, a: &[Expr], b: &[Expr]) -> (Vec<Vec<Expr>>, u128) {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        assert!(n.is_power_of_two() && n <= 64);
        if n <= 8 {
            let mut cols = vec![Vec::new(); 2 * n];
            for (i, ai) in a.iter().enumerate() {
                for (j, bj) in b.iter().enumerate() {
                    let p = self.and(ai, bj);
                    if !p.is_empty() {
                        cols[i + j].push(p);
                    }
                }
            }
            return (cols, 0);
        }
        let h = n / 2;
        let (mut c0, off0) = self.mul_karatsuba_csa(&a[..h], &b[..h]);
        self.csa_reduce_columns(&mut c0);
        let (mut c2, off2) = self.mul_karatsuba_csa(&a[h..], &b[h..]);
        self.csa_reduce_columns(&mut c2);
        let aa = self.add_with_carry(&a[..h], &a[h..]);
        let bb = self.add_with_carry(&b[..h], &b[h..]);
        let (cz, off_z) = self.mul_karatsuba_csa(&aa[..h], &bb[..h]);

        let one = self.one();
        let mut cols = vec![Vec::new(); 2 * n + 1];
        let mut raw_c0 = 0u128;
        let mut raw_c2 = 0u128;
        for (k, col) in c0.iter().enumerate() {
            raw_c0 += (col.len() as u128) << k;
            for bit in col {
                if !bit.is_empty() {
                    cols[k].push(bit.clone());
                }
                cols[h + k].push(self.xor(bit, &one));
            }
        }
        for (k, col) in c2.iter().enumerate() {
            raw_c2 += (col.len() as u128) << k;
            for bit in col {
                if !bit.is_empty() {
                    cols[n + k].push(bit.clone());
                }
                cols[h + k].push(self.xor(bit, &one));
            }
        }
        for (k, col) in cz.into_iter().enumerate() {
            for bit in col {
                if !bit.is_empty() {
                    cols[h + k].push(bit);
                }
            }
        }
        let aah = &aa[h];
        let bbh = &bb[h];
        for k in 0..h {
            let p1 = self.and(aah, &bb[k]);
            if !p1.is_empty() {
                cols[n + k].push(p1);
            }
            let p2 = self.and(bbh, &aa[k]);
            if !p2.is_empty() {
                cols[n + k].push(p2);
            }
        }
        let p_top = self.and(aah, bbh);
        if !p_top.is_empty() {
            cols[h + n].push(p_top);
        }
        let total_off = off0
            .checked_add(off2 << n)
            .and_then(|v| v.checked_add(off_z << h))
            .and_then(|v| v.checked_add((raw_c0 - off0) << h))
            .and_then(|v| v.checked_add((raw_c2 - off2) << h))
            .expect("mul_karatsuba_csa offset overflow");
        (cols, total_off)
    }

    /// Equal-power-of-2 Karatsuba multiplier (`n` a power of 2, `n >= 8`) returning `2*n` bits
    /// (or CSA columns when `final_ripple == false` via `mul_karatsuba_cols`).
    pub fn mul_karatsuba_pow2(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Expr> {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        if n <= 8 {
            return self.mul_schoolbook(a, b);
        }
        let mut cols = self.mul_karatsuba_cols(a, b);
        self.csa_reduce_columns(&mut cols);
        let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        let mut sum = self.add_with_carry(&aa, &bb);
        let overflow = sum.pop().unwrap();
        self.zero(overflow);
        // Materialize intermediate Karatsuba outputs (n >= 16, >= 32 output bits) so internal CSA
        // and sub-product registers free immediately, letting Fp64PseudoMersenneMul, Fp64Mul2,
        // and Fp64Ext2Mul run 100% in GPU shared memory (U16Smem, 0 global spill).
        self.materialize(sum, 1)
    }

    /// Karatsuba `n x n` (`n` power of 2) returning `2 * n` CSA columns whose weighted sum equals `a * b`.
    pub fn mul_karatsuba_cols(&mut self, a: &[Expr], b: &[Expr]) -> Vec<Vec<Expr>> {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        assert!(n.is_power_of_two());
        if n <= 8 {
            let mut cols = vec![Vec::new(); 2 * n];
            for (i, ai) in a.iter().enumerate() {
                for (j, bj) in b.iter().enumerate() {
                    let p = self.and(ai, bj);
                    if !p.is_empty() {
                        cols[i + j].push(p);
                    }
                }
            }
            return cols;
        }
        let h = n / 2;
        let z0 = self.mul_karatsuba_pow2(&a[..h], &b[..h]);
        let z2 = self.mul_karatsuba_pow2(&a[h..], &b[h..]);
        let aa = self.add_with_carry(&a[..h], &a[h..]);
        let bb = self.add_with_carry(&b[..h], &b[h..]);
        let zz_lo = self.mul_karatsuba_pow2(&aa[..h], &bb[..h]);

        let one = self.one();
        let mut cols = vec![Vec::new(); 2 * n];
        for (k, bit) in z0.iter().enumerate() {
            if !bit.is_empty() {
                cols[k].push(bit.clone());
            }
        }
        for (k, bit) in z2.iter().enumerate() {
            if !bit.is_empty() {
                cols[n + k].push(bit.clone());
            }
        }
        // Add 2^h * (zz_lo + 2^h*(aa_h*bb_lo + bb_h*aa_lo) + 2^n*(aa_h*bb_h) - z0 - z2)
        // where -x = ~x + 1 (over 2*n - h bits, since 2^{2n} cancels mod 2^{2n} or exact).
        // Actually we use exact signed constant: zz - z0 - z2 >= 0, and
        // ~z0 + 1 + ~z2 + 1 = (2^{n} - 1 - z0) + (2^{n} - 1 - z2) + 2 = 2^{n+1} - z0 - z2.
        // We place ~z0 and ~z2 in cols[h .. h+n], and cancel 2^{h+n+1} by adding (2^{2n} - 2^{h+n+1})?
        // Careful: z0 + 2^h(zz - z0 - z2) + 2^n z2 < 2^{2n}.
        // Since z0, z2 < 2^n and ~z0 = 2^n - 1 - z0, ~z2 = 2^n - 1 - z2:
        // ~z0 + ~z2 + 2 = 2^{n+1} - z0 - z2.
        // So z0 + 2^h(zz + ~z0 + ~z2 + 2) + 2^n z2 = a*b + 2^{h+n+1}!
        // To subtract 2^{h+n+1} cleanly without overflow, note:
        // Instead of ~ over n bits, invert z0, z2 over `n + 1` bits (with bit n = 0 -> ~0 = 1)!
        // Wait: over `w = 2*n - h` bits (`cols[h .. 2*n]`), z0 and z2 are in `[0, 2^n)`.
        // If we complement ALL `w` bits of `z0` and `z2` (top `w - n` zero bits become `1`),
        // then `(~_w z0) + (~_w z2) + 2 = 2^{w+1} - z0 - z2`!
        // And `2^h * 2^{w+1} = 2^{2n+1}`, which overflows bit `2n` cleanly? NO, in cols[0..2n]
        // a carry out of bit `2n-1` would trigger `self.zero(carry)`!
        // Therefore, include the constant `-2^{n+1}` directly in `cols[h..2*n]` via `const_neg`!
        // Even simpler: compute `mid_cols[0..n+2]` for `zz_lo + 2^h*(aa_h*bb_lo + bb_h*aa_lo) + 2^n*(aa_h*bb_h) + ~_n(z0) + ~_n(z2) + 2`
        // Wait: over `n+2` bits (`cols_mid[0..n+2]`), `zz_full` + `(2^n - 1 - z0)` + `(2^n - 1 - z2)` + `2`
        // = `2^{n+1} + (zz_full - z0 - z2)`.
        // Because `0 <= zz_full - z0 - z2 < 2^{n+1}`, bit `n+1` of that `n+2`-bit sum is ALWAYS `1` (the `2^{n+1}` offset!),
        // and bits `0..n+1` ARE `zz_full - z0 - z2`! Dropping bit `n+1` removes `2^{n+1}` with ZERO carry overflow!
        let mut mid_cols = vec![Vec::new(); n + 2];
        for (k, bit) in zz_lo.iter().enumerate() {
            if !bit.is_empty() {
                mid_cols[k].push(bit.clone());
            }
        }
        let aah = &aa[h];
        let bbh = &bb[h];
        for k in 0..h {
            let p1 = self.and(aah, &bb[k]);
            if !p1.is_empty() {
                mid_cols[h + k].push(p1);
            }
            let p2 = self.and(bbh, &aa[k]);
            if !p2.is_empty() {
                mid_cols[h + k].push(p2);
            }
        }
        let p_top = self.and(aah, bbh);
        if !p_top.is_empty() {
            mid_cols[n].push(p_top);
        }
        for k in 0..n {
            mid_cols[k].push(self.xor(&z0[k], &one));
            mid_cols[k].push(self.xor(&z2[k], &one));
        }
        mid_cols[1].push(one); // + 2
        self.csa_reduce_columns(&mut mid_cols);
        let m0: Vec<Expr> = mid_cols
            .iter()
            .map(|c| c.first().cloned().unwrap_or_default())
            .collect();
        let m1: Vec<Expr> = mid_cols
            .iter()
            .map(|c| c.get(1).cloned().unwrap_or_default())
            .collect();
        let mid_sum = self.add_trunc(&m0, &m1);
        // mid_sum[n+1] MUST be 1 (from the 2^{n+1} offset); constrain mid_sum[n+1] ^ 1 == 0
        let check_offset = self.xor(&mid_sum[n + 1], &self.one());
        self.zero(check_offset);
        for (k, bit) in mid_sum[..n + 1].iter().enumerate() {
            if h + k < 2 * n && !bit.is_empty() {
                cols[h + k].push(bit.clone());
            } else {
                self.zero(bit.clone());
            }
        }
        cols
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

pub struct BooleanTable {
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

    #[inline]
    pub fn eval(a: &[usize], z: &[bool]) -> bool {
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

    pub fn to_table_type(&self, io_schema: Vec<IoWord>) -> TableType {
        TableType::from_block_r1cs(&self.r1cs).with_io_schema(io_schema)
    }
}

// ---------------------------------------------------------------------------
// Bit-sliced 256-row SIMD-aligned GateProgram evaluator (CPU + GPU-pack)
// ---------------------------------------------------------------------------

pub const LANES: usize = 4;
pub const ROWS: usize = 64 * LANES;

#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Plane(pub [u64; LANES]);

impl Plane {
    pub const ZERO: Self = Self([0u64; LANES]);
}

impl std::ops::Index<usize> for Plane {
    type Output = u64;
    #[inline(always)]
    fn index(&self, idx: usize) -> &u64 {
        &self.0[idx]
    }
}

impl std::ops::IndexMut<usize> for Plane {
    #[inline(always)]
    fn index_mut(&mut self, idx: usize) -> &mut u64 {
        &mut self.0[idx]
    }
}

#[inline(always)]
fn xor_plane(x: Plane, y: Plane) -> Plane {
    Plane(std::array::from_fn(|t| x.0[t] ^ y.0[t]))
}

#[inline(always)]
fn and_plane(x: Plane, y: Plane) -> Plane {
    Plane(std::array::from_fn(|t| x.0[t] & y.0[t]))
}

pub fn transpose_planes(tiles: &mut [Plane; 64]) {
    for (shift, mask) in [
        (1, 0x5555_5555_5555_5555),
        (2, 0x3333_3333_3333_3333),
        (4, 0x0f0f_0f0f_0f0f_0f0f),
        (8, 0x00ff_00ff_00ff_00ff),
        (16, 0x0000_ffff_0000_ffff),
        (32, 0x0000_0000_ffff_ffff),
    ] {
        for block in tiles.chunks_exact_mut(2 * shift) {
            let (low, high) = block.split_at_mut(shift);
            for (x, y) in low.iter_mut().zip(high) {
                for t in 0..LANES {
                    let d = ((x.0[t] >> shift) ^ y.0[t]) & mask;
                    x.0[t] ^= d << shift;
                    y.0[t] ^= d;
                }
            }
        }
    }
}

pub fn stage_word_into_regs(regs: &mut [Plane], reg_base: usize, row: usize, word: u64) {
    let lane = row / 64;
    let bit = row % 64;
    regs[reg_base + bit][lane] = word;
}

pub fn transpose_reg_word(regs: &mut [Plane], reg_base: usize) {
    let tiles: &mut [Plane; 64] = (&mut regs[reg_base..reg_base + 64]).try_into().unwrap();
    transpose_planes(tiles);
}

#[inline(always)]
pub fn set_reg_bit(regs: &mut [Plane], reg: usize, row: usize, bit: bool) {
    if bit {
        regs[reg][row / 64] |= 1u64 << (row % 64);
    }
}

const RING: usize = 1024;
const RECENT: usize = 4;
const TAG_INPUT: u32 = 0;
const TAG_LINEAR: u32 = 1;
const TAG_PRODUCT: u32 = 2;
const TAG_ZERO: u32 = 3;
pub const NO_REG_WIDE: u32 = 0x3fff_ffff;

#[derive(Clone, Copy)]
enum Step {
    Input,
    Linear,
    Product,
    Zero,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompactGate {
    pub gate_dst: u16,
    pub expr0_dst: u16,
    pub expr1_dst: u16,
    pub tag: u8,
    pub len0: u8,
    pub len1: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WideGate {
    pub tag_and_dst: u32,
    pub expr0_dst: u32,
    pub expr1_dst: u32,
    pub len0: u16,
    pub len1: u16,
}

pub enum ProgramTape {
    Compact {
        gates: Vec<CompactGate>,
        sources: Vec<u16>,
    },
    Wide {
        gates: Vec<WideGate>,
        sources: Vec<u32>,
    },
}

pub struct GateProgram {
    pub tape: ProgramTape,
    pub input_regs: Vec<u32>,
    pub num_input_regs: usize,
    pub num_regs: usize,
}

impl GateProgram {
    pub fn new(gates: &[Gate], planes: usize) -> Self {
        let num_gates = gates.len();
        if num_gates == 0 {
            return Self {
                tape: ProgramTape::Compact {
                    gates: Vec::new(),
                    sources: Vec::new(),
                },
                input_regs: Vec::new(),
                num_input_regs: 0,
                num_regs: 0,
            };
        }

        let mut steps = Vec::with_capacity(num_gates);
        let mut expr_ends = vec![0u32];
        let mut raw_sources: Vec<u32> = Vec::new();
        let mut window = vec![Vec::new(); RING];
        let mut recent = vec![[u32::MAX; RECENT]; planes];
        let mut terms = Vec::new();

        for (i, gate) in gates.iter().enumerate() {
            let step = match gate {
                Gate::Input => Step::Input,
                Gate::Linear(x) => {
                    Self::push_raw(
                        x,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Step::Linear
                }
                Gate::Product(x, y) => {
                    Self::push_raw(
                        x,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Self::push_raw(
                        y,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Step::Product
                }
                Gate::Zero(x) => {
                    Self::push_raw(
                        x,
                        i,
                        num_gates,
                        &mut expr_ends,
                        &mut raw_sources,
                        &mut window,
                        &mut recent,
                        &mut terms,
                    );
                    Step::Zero
                }
            };
            steps.push(step);
        }

        let num_exprs = expr_ends.len() - 1;
        let total_ssa = num_gates + num_exprs;
        let mut last_use = vec![0u32; total_ssa];
        let mut t = 0u32;
        let mut e = 0usize;
        for (i, &step) in steps.iter().enumerate() {
            match step {
                Step::Input => {
                    t += 1;
                    last_use[i] = last_use[i].max(t);
                }
                Step::Linear => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    for &s in &raw_sources[start..end] {
                        last_use[s as usize] = last_use[s as usize].max(t);
                    }
                    e += 1;
                    t += 1;
                }
                Step::Product => {
                    for _ in 0..2 {
                        t += 1;
                        let start = expr_ends[e] as usize;
                        let end = expr_ends[e + 1] as usize;
                        for &s in &raw_sources[start..end] {
                            last_use[s as usize] = last_use[s as usize].max(t);
                        }
                        e += 1;
                    }
                    t += 1;
                }
                Step::Zero => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    for &s in &raw_sources[start..end] {
                        last_use[s as usize] = last_use[s as usize].max(t);
                    }
                    e += 1;
                }
            }
        }
        debug_assert_eq!(e, num_exprs);

        let mut ssa_reg = vec![NO_REG_WIDE; total_ssa];
        let mut input_regs = vec![NO_REG_WIDE; num_gates];
        let mut next_reg = 0u32;
        for (i, &step) in steps.iter().enumerate() {
            if matches!(step, Step::Input) {
                ssa_reg[i] = next_reg;
                input_regs[i] = next_reg;
                next_reg += 1;
            }
        }
        let num_input_regs = next_reg as usize;
        let mut free_regs: std::collections::BinaryHeap<std::cmp::Reverse<u32>> =
            std::collections::BinaryHeap::new();
        let alloc_reg =
            |free: &mut std::collections::BinaryHeap<std::cmp::Reverse<u32>>, next: &mut u32| -> u32 {
                if let Some(std::cmp::Reverse(r)) = free.pop() {
                    r
                } else {
                    let r = *next;
                    *next += 1;
                    r
                }
            };

        let mut wide_gates = Vec::with_capacity(num_gates);
        let mut reg_sources: Vec<u32> = Vec::with_capacity(raw_sources.len());
        let mut max_expr_len = 0usize;
        let mut t = 0u32;
        let mut e = 0usize;
        for (i, &step) in steps.iter().enumerate() {
            match step {
                Step::Input => {
                    t += 1;
                    let r = ssa_reg[i];
                    if last_use[i] == t {
                        ssa_reg[i] = NO_REG_WIDE;
                        free_regs.push(std::cmp::Reverse(r));
                    }
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_INPUT << 30) | r,
                        expr0_dst: NO_REG_WIDE,
                        expr1_dst: NO_REG_WIDE,
                        len0: 0,
                        len1: 0,
                    });
                }
                Step::Linear => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    let len0 = end - start;
                    max_expr_len = max_expr_len.max(len0);
                    for &s in &raw_sources[start..end] {
                        let r = ssa_reg[s as usize];
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(std::cmp::Reverse(r));
                        }
                    }
                    let expr0_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;
                    t += 1;
                    let gate_dst = if last_use[i] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[i] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_LINEAR << 30) | gate_dst,
                        expr0_dst,
                        expr1_dst: NO_REG_WIDE,
                        len0: u16::try_from(len0).expect("expr len fits in u16"),
                        len1: 0,
                    });
                }
                Step::Product => {
                    t += 1;
                    let start0 = expr_ends[e] as usize;
                    let end0 = expr_ends[e + 1] as usize;
                    let len0 = end0 - start0;
                    max_expr_len = max_expr_len.max(len0);
                    for &s in &raw_sources[start0..end0] {
                        let r = ssa_reg[s as usize];
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(std::cmp::Reverse(r));
                        }
                    }
                    let expr0_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;

                    t += 1;
                    let start1 = expr_ends[e] as usize;
                    let end1 = expr_ends[e + 1] as usize;
                    let len1 = end1 - start1;
                    max_expr_len = max_expr_len.max(len1);
                    for &s in &raw_sources[start1..end1] {
                        let r = ssa_reg[s as usize];
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(std::cmp::Reverse(r));
                        }
                    }
                    let expr1_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;

                    t += 1;
                    let gate_dst = if last_use[i] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[i] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_PRODUCT << 30) | gate_dst,
                        expr0_dst,
                        expr1_dst,
                        len0: u16::try_from(len0).expect("expr len fits in u16"),
                        len1: u16::try_from(len1).expect("expr len fits in u16"),
                    });
                }
                Step::Zero => {
                    t += 1;
                    let start = expr_ends[e] as usize;
                    let end = expr_ends[e + 1] as usize;
                    let len0 = end - start;
                    max_expr_len = max_expr_len.max(len0);
                    for &s in &raw_sources[start..end] {
                        let r = ssa_reg[s as usize];
                        reg_sources.push(r);
                        if last_use[s as usize] == t {
                            ssa_reg[s as usize] = NO_REG_WIDE;
                            free_regs.push(std::cmp::Reverse(r));
                        }
                    }
                    let expr0_dst = if last_use[num_gates + e] > t {
                        let r = alloc_reg(&mut free_regs, &mut next_reg);
                        ssa_reg[num_gates + e] = r;
                        r
                    } else {
                        NO_REG_WIDE
                    };
                    e += 1;
                    wide_gates.push(WideGate {
                        tag_and_dst: (TAG_ZERO << 30) | NO_REG_WIDE,
                        expr0_dst,
                        expr1_dst: NO_REG_WIDE,
                        len0: u16::try_from(len0).expect("expr len fits in u16"),
                        len1: 0,
                    });
                }
            }
        }
        let sink_reg = next_reg;
        let num_regs = (next_reg + 1) as usize;
        for g in &mut wide_gates {
            let tag = g.tag_and_dst >> 30;
            let dst = g.tag_and_dst & NO_REG_WIDE;
            let resolved_dst = if dst == NO_REG_WIDE { sink_reg } else { dst };
            g.tag_and_dst = (tag << 30) | resolved_dst;
            if g.expr0_dst == NO_REG_WIDE {
                g.expr0_dst = sink_reg;
            }
            if g.expr1_dst == NO_REG_WIDE {
                g.expr1_dst = sink_reg;
            }
        }
        let tape = if num_regs <= (u16::MAX as usize) && max_expr_len <= (u8::MAX as usize) {
            let compact_gates = wide_gates
                .into_iter()
                .map(|g| {
                    let tag = (g.tag_and_dst >> 30) as u8;
                    let dst = (g.tag_and_dst & NO_REG_WIDE) as u16;
                    CompactGate {
                        gate_dst: dst,
                        expr0_dst: g.expr0_dst as u16,
                        expr1_dst: g.expr1_dst as u16,
                        tag,
                        len0: g.len0 as u8,
                        len1: g.len1 as u8,
                        _pad: 0,
                    }
                })
                .collect();
            let compact_sources = reg_sources.into_iter().map(|s| s as u16).collect();
            ProgramTape::Compact {
                gates: compact_gates,
                sources: compact_sources,
            }
        } else {
            ProgramTape::Wide {
                gates: wide_gates,
                sources: reg_sources,
            }
        };

        Self {
            tape,
            input_regs,
            num_input_regs,
            num_regs,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_raw(
        expr: &[usize],
        gate: usize,
        num_gates: usize,
        expr_ends: &mut Vec<u32>,
        raw_sources: &mut Vec<u32>,
        window: &mut [Vec<u32>],
        recent: &mut [[u32; RECENT]],
        terms: &mut Vec<u32>,
    ) {
        let e_idx = expr_ends.len() - 1;
        let ssa_id = (num_gates + e_idx) as u32;
        if expr.len() <= 2 {
            for &s in expr {
                raw_sources.push(s as u32);
            }
            expr_ends.push(raw_sources.len() as u32);
            return;
        }
        let mut best_ssa = u32::MAX;
        let mut best_cost = expr.len();
        let mut candidates = [u32::MAX; 32];
        let mut num_cands = 0usize;
        for &term in expr {
            for &cand in &recent[term] {
                if cand != u32::MAX
                    && (ssa_id - cand) < RING as u32
                    && !candidates[..num_cands].contains(&cand)
                {
                    if num_cands < candidates.len() {
                        candidates[num_cands] = cand;
                        num_cands += 1;
                    }
                }
            }
        }
        for &cand in &candidates[..num_cands] {
            let base = &window[cand as usize % RING];
            let mut inter = 0usize;
            let mut bi = 0usize;
            for &t in expr {
                let tu = t as u32;
                while bi < base.len() && base[bi] < tu {
                    bi += 1;
                }
                if bi < base.len() && base[bi] == tu {
                    inter += 1;
                    bi += 1;
                }
            }
            let cost = 1 + expr.len() + base.len() - 2 * inter;
            if cost < best_cost {
                best_cost = cost;
                best_ssa = cand;
            }
        }

        if best_ssa != u32::MAX {
            let base = &window[best_ssa as usize % RING];
            terms.clear();
            let mut ei = 0usize;
            let mut bi = 0usize;
            while ei < expr.len() && bi < base.len() {
                let ev = expr[ei] as u32;
                let bv = base[bi];
                if ev < bv {
                    terms.push(ev);
                    ei += 1;
                } else if bv < ev {
                    terms.push(bv);
                    bi += 1;
                } else {
                    ei += 1;
                    bi += 1;
                }
            }
            for &ev in &expr[ei..] {
                terms.push(ev as u32);
            }
            terms.extend_from_slice(&base[bi..]);
            raw_sources.push(best_ssa);
            raw_sources.extend_from_slice(terms);
        } else {
            for &s in expr {
                raw_sources.push(s as u32);
            }
        }
        let e_idx = expr_ends.len() - 1;
        let ssa_id = (num_gates + e_idx) as u32;
        expr_ends.push(raw_sources.len() as u32);
        let slot = ssa_id as usize % RING;
        window[slot].clear();
        window[slot].extend(expr.iter().map(|&t| t as u32));
        for &term in expr {
            let r = &mut recent[term];
            r.copy_within(0..RECENT - 1, 1);
            r[0] = ssa_id;
        }
        let _ = gate;
    }

    #[inline(always)]
    pub fn input_reg(&self, gate: usize) -> usize {
        self.input_regs[gate] as usize
    }

    pub fn run(
        &self,
        range: std::ops::Range<usize>,
        src_cursor: &mut usize,
        mask: Plane,
        full_mask: bool,
        regs: &mut [Plane],
        z: &mut [Plane; 128],
        a: &mut [Plane; 128],
        b: &mut [Plane; 128],
    ) {
        #[inline(always)]
        fn eval_compact(regs: &[Plane], srcs: &[u16]) -> Plane {
            let mut acc = Plane::ZERO;
            for &s in srcs {
                acc = xor_plane(acc, regs[s as usize]);
            }
            acc
        }
        #[inline(always)]
        fn eval_wide(regs: &[Plane], srcs: &[u32]) -> Plane {
            let mut acc = Plane::ZERO;
            for &s in srcs {
                acc = xor_plane(acc, regs[s as usize]);
            }
            acc
        }

        let start = range.start;
        match &self.tape {
            ProgramTape::Compact { gates, sources } => {
                let mut cur = *src_cursor;
                for (local, g) in gates[range].iter().enumerate() {
                    let i = local;
                    match g.tag as u32 {
                        TAG_INPUT => {
                            let v = regs[g.gate_dst as usize];
                            z[i] = v;
                            a[i] = v;
                            b[i] = v;
                        }
                        TAG_LINEAR => {
                            let l0 = g.len0 as usize;
                            let x = eval_compact(regs, &sources[cur..cur + l0]);
                            cur += l0;
                            regs[g.expr0_dst as usize] = x;
                            let zv = if full_mask { x } else { and_plane(x, mask) };
                            regs[g.gate_dst as usize] = zv;
                            z[i] = zv;
                            a[i] = x;
                            b[i] = mask;
                        }
                        TAG_PRODUCT => {
                            let l0 = g.len0 as usize;
                            let l1 = g.len1 as usize;
                            let x = eval_compact(regs, &sources[cur..cur + l0]);
                            cur += l0;
                            regs[g.expr0_dst as usize] = x;
                            let y = eval_compact(regs, &sources[cur..cur + l1]);
                            cur += l1;
                            regs[g.expr1_dst as usize] = y;
                            let zv = and_plane(x, y);
                            regs[g.gate_dst as usize] = zv;
                            z[i] = zv;
                            a[i] = x;
                            b[i] = y;
                        }
                        TAG_ZERO => {
                            let l0 = g.len0 as usize;
                            let x = eval_compact(regs, &sources[cur..cur + l0]);
                            cur += l0;
                            regs[g.expr0_dst as usize] = x;
                            z[i] = Plane::ZERO;
                            a[i] = mask;
                            b[i] = x;
                        }
                        _ => unreachable!(),
                    }
                    let _ = start;
                }
                *src_cursor = cur;
            }
            ProgramTape::Wide { gates, sources } => {
                let mut cur = *src_cursor;
                for (local, g) in gates[range].iter().enumerate() {
                    let tag = g.tag_and_dst >> 30;
                    let gate_dst = (g.tag_and_dst & NO_REG_WIDE) as usize;
                    match tag {
                        TAG_INPUT => {
                            let v = regs[gate_dst];
                            z[local] = v;
                            a[local] = v;
                            b[local] = v;
                        }
                        TAG_LINEAR => {
                            let l0 = g.len0 as usize;
                            let x = eval_wide(regs, &sources[cur..cur + l0]);
                            cur += l0;
                            regs[g.expr0_dst as usize] = x;
                            let zv = if full_mask { x } else { and_plane(x, mask) };
                            regs[gate_dst] = zv;
                            z[local] = zv;
                            a[local] = x;
                            b[local] = mask;
                        }
                        TAG_PRODUCT => {
                            let l0 = g.len0 as usize;
                            let l1 = g.len1 as usize;
                            let x = eval_wide(regs, &sources[cur..cur + l0]);
                            cur += l0;
                            regs[g.expr0_dst as usize] = x;
                            let y = eval_wide(regs, &sources[cur..cur + l1]);
                            cur += l1;
                            regs[g.expr1_dst as usize] = y;
                            let zv = and_plane(x, y);
                            regs[gate_dst] = zv;
                            z[local] = zv;
                            a[local] = x;
                            b[local] = y;
                        }
                        TAG_ZERO => {
                            let l0 = g.len0 as usize;
                            let x = eval_wide(regs, &sources[cur..cur + l0]);
                            cur += l0;
                            regs[g.expr0_dst as usize] = x;
                            z[local] = Plane::ZERO;
                            a[local] = mask;
                            b[local] = x;
                        }
                        _ => unreachable!(),
                    }
                }
                *src_cursor = cur;
            }
        }
    }
}

/// Write `real_used_words * n_t` dense `F128` words in column-major order (`col * n_t + row`)
/// from a `GateProgram` and a per-row register stager.
pub fn fill_z_dense_from_program(
    program: &GateProgram,
    gates_len: usize,
    real_used_words: usize,
    n_t: usize,
    q_slot: &mut [F128],
    stage_row: impl Fn(usize, usize, &mut [Plane]) + Sync,
) {
    if n_t == 0 {
        return;
    }
    assert_eq!(q_slot.len(), real_used_words * n_t);
    let threads = rayon::current_num_threads().max(1);
    let chunk = if threads == 1 {
        n_t
    } else if n_t >= threads * ROWS {
        (n_t / (threads * 4) / ROWS * ROWS).max(ROWS)
    } else {
        n_t.div_ceil(threads).next_multiple_of(8).min(ROWS)
    };
    let mut ranges = Vec::with_capacity(n_t.div_ceil(chunk));
    let mut first = 0;
    while first < n_t {
        let task_live = (n_t - first).min(chunk);
        ranges.push((first, task_live, first + task_live));
        first += task_live;
    }

    let mut cols: Vec<&mut [F128]> = q_slot.chunks_exact_mut(n_t).collect();
    let mut z_parts: Vec<Vec<&mut [F128]>> = (0..ranges.len())
        .map(|_| Vec::with_capacity(real_used_words))
        .collect();
    for col in cols.iter_mut() {
        let mut rest = &mut **col;
        let mut cursor = 0usize;
        for (part, &(r_first, _, r_end)) in z_parts.iter_mut().zip(&ranges) {
            let (_, tail) = rest.split_at_mut(r_first - cursor);
            let (slice, tail) = tail.split_at_mut(r_end - r_first);
            part.push(slice);
            rest = tail;
            cursor = r_end;
        }
    }

    z_parts
        .into_par_iter()
        .zip(ranges.into_par_iter())
        .for_each_init(
            || vec![Plane::ZERO; program.num_regs],
            |regs, (mut z_cols, (first, count, _))| {
                for start in (0..count).step_by(ROWS) {
                    let live = (count - start).min(ROWS);
                    let full_mask = live == ROWS;
                    let mask = Plane(std::array::from_fn(|t| {
                        match live.saturating_sub(64 * t).min(64) {
                            0 => 0,
                            rows => u64::MAX >> (64 - rows),
                        }
                    }));
                    for r in regs.iter_mut() {
                        *r = Plane::ZERO;
                    }
                    stage_row(first + start, live, regs);
                    let mut src_cursor = 0usize;
                    let mut z_word = [Plane::ZERO; 128];
                    let mut a = [Plane::ZERO; 128];
                    let mut b = [Plane::ZERO; 128];
                    for word in 0..real_used_words {
                        let range = (word * 128).min(gates_len)..((word + 1) * 128).min(gates_len);
                        if range.len() < 128 {
                            z_word.fill(Plane::ZERO);
                        }
                        program.run(
                            range,
                            &mut src_cursor,
                            mask,
                            full_mask,
                            regs,
                            &mut z_word,
                            &mut a,
                            &mut b,
                        );
                        let (low_s, high_s) = z_word.split_at_mut(64);
                        let low: &mut [Plane; 64] = low_s.try_into().unwrap();
                        let high: &mut [Plane; 64] = high_s.try_into().unwrap();
                        transpose_planes(low);
                        transpose_planes(high);
                        let dst = &mut z_cols[word][start..start + live];
                        for (row, value) in dst.iter_mut().enumerate() {
                            *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
                        }
                    }
                }
            },
        );
}

#[cfg(feature = "gpu")]
pub fn fill_zab_dense_from_program(
    program: &GateProgram,
    gates_len: usize,
    real_used_words: usize,
    n_t: usize,
    q_slot: &mut [F128],
    a_slot: &mut [F128],
    b_slot: &mut [F128],
    stage_row: impl Fn(usize, usize, &mut [Plane]) + Sync,
) {
    if n_t == 0 {
        return;
    }
    let expect = real_used_words * n_t;
    assert_eq!(q_slot.len(), expect);
    assert_eq!(a_slot.len(), expect);
    assert_eq!(b_slot.len(), expect);
    let threads = rayon::current_num_threads().max(1);
    let chunk = if threads == 1 {
        n_t
    } else if n_t >= threads * ROWS {
        (n_t / (threads * 4) / ROWS * ROWS).max(ROWS)
    } else {
        n_t.div_ceil(threads).next_multiple_of(8).min(ROWS)
    };
    let mut ranges = Vec::with_capacity(n_t.div_ceil(chunk));
    let mut first = 0;
    while first < n_t {
        let task_live = (n_t - first).min(chunk);
        ranges.push((first, task_live, first + task_live));
        first += task_live;
    }

    fn part_cols<'a>(
        buf: &'a mut [F128],
        ranges: &[(usize, usize, usize)],
        real_used_words: usize,
    ) -> Vec<Vec<&'a mut [F128]>> {
        let mut parts: Vec<Vec<&'a mut [F128]>> = (0..ranges.len())
            .map(|_| Vec::with_capacity(real_used_words))
            .collect();
        for mut rest in buf.chunks_exact_mut(ranges.last().map_or(0, |r| r.2)) {
            let mut cursor = 0usize;
            for (part, &(r_first, _, r_end)) in parts.iter_mut().zip(ranges) {
                let (_, tail) = rest.split_at_mut(r_first - cursor);
                let (slice, tail) = tail.split_at_mut(r_end - r_first);
                part.push(slice);
                rest = tail;
                cursor = r_end;
            }
        }
        parts
    }

    let z_parts = part_cols(q_slot, &ranges, real_used_words);
    let a_parts = part_cols(a_slot, &ranges, real_used_words);
    let b_parts = part_cols(b_slot, &ranges, real_used_words);

    z_parts
        .into_par_iter()
        .zip(a_parts.into_par_iter())
        .zip(b_parts.into_par_iter())
        .zip(ranges.into_par_iter())
        .for_each_init(
            || vec![Plane::ZERO; program.num_regs],
            |regs, (((mut z_cols, mut a_cols), mut b_cols), (first, count, _))| {
                for start in (0..count).step_by(ROWS) {
                    let live = (count - start).min(ROWS);
                    let full_mask = live == ROWS;
                    let mask = Plane(std::array::from_fn(|t| {
                        match live.saturating_sub(64 * t).min(64) {
                            0 => 0,
                            rows => u64::MAX >> (64 - rows),
                        }
                    }));
                    for r in regs.iter_mut() {
                        *r = Plane::ZERO;
                    }
                    stage_row(first + start, live, regs);
                    let mut src_cursor = 0usize;
                    let mut z_word = [Plane::ZERO; 128];
                    let mut a_word = [Plane::ZERO; 128];
                    let mut b_word = [Plane::ZERO; 128];
                    for word in 0..real_used_words {
                        let range = (word * 128).min(gates_len)..((word + 1) * 128).min(gates_len);
                        if range.len() < 128 {
                            z_word.fill(Plane::ZERO);
                            a_word.fill(Plane::ZERO);
                            b_word.fill(Plane::ZERO);
                        }
                        program.run(
                            range,
                            &mut src_cursor,
                            mask,
                            full_mask,
                            regs,
                            &mut z_word,
                            &mut a_word,
                            &mut b_word,
                        );
                        for (planes, dst_cols) in [
                            (&mut z_word, &mut z_cols),
                            (&mut a_word, &mut a_cols),
                            (&mut b_word, &mut b_cols),
                        ] {
                            let (low_s, high_s) = planes.split_at_mut(64);
                            let low: &mut [Plane; 64] = low_s.try_into().unwrap();
                            let high: &mut [Plane; 64] = high_s.try_into().unwrap();
                            transpose_planes(low);
                            transpose_planes(high);
                            let dst = &mut dst_cols[word][start..start + live];
                            for (row, value) in dst.iter_mut().enumerate() {
                                *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
                            }
                        }
                    }
                }
            },
        );
}

#[inline]
pub fn stage_const_one(program: &GateProgram, one_gate: usize, live: usize, regs: &mut [Plane]) {
    let one_reg = program.input_regs[one_gate];
    if one_reg != NO_REG_WIDE {
        regs[one_reg as usize] = Plane(std::array::from_fn(|t| {
            match live.saturating_sub(64 * t).min(64) {
                0 => 0,
                rows => u64::MAX >> (64 - rows),
            }
        }));
    }
}

/// Fill `(z, a, b)` in BatchMajor slot layout (`stride = 1 << nu`) for `UnionSlotProverInput::in_place`.
#[allow(clippy::too_many_arguments)]
pub fn fill_zab_slot_from_program(
    program: &GateProgram,
    one_gate: usize,
    gates_len: usize,
    k_words: usize,
    nu: usize,
    n_t: usize,
    dst_z: &mut [F128],
    dst_a: &mut [F128],
    dst_b: &mut [F128],
    stage_row: impl Fn(usize, usize, &mut [Plane]) + Sync,
) {
    let stride = 1usize << nu;
    let real_used_words = gates_len.div_ceil(128);
    for buf in [&mut *dst_z, &mut *dst_a, &mut *dst_b] {
        buf.fill(F128::ZERO);
    }
    if n_t == 0 {
        return;
    }
    let _ = k_words;
    let mut regs = vec![Plane::ZERO; program.num_regs];
    for start in (0..n_t).step_by(ROWS) {
        let live = (n_t - start).min(ROWS);
        let full_mask = live == ROWS;
        let mask = Plane(std::array::from_fn(|t| {
            match live.saturating_sub(64 * t).min(64) {
                0 => 0,
                rows => u64::MAX >> (64 - rows),
            }
        }));
        for r in regs.iter_mut() {
            *r = Plane::ZERO;
        }
        stage_const_one(program, one_gate, live, &mut regs);
        stage_row(start, live, &mut regs);
        let mut src_cursor = 0usize;
        let mut z_word = [Plane::ZERO; 128];
        let mut a_word = [Plane::ZERO; 128];
        let mut b_word = [Plane::ZERO; 128];
        for word in 0..real_used_words {
            let range = (word * 128).min(gates_len)..((word + 1) * 128).min(gates_len);
            if range.len() < 128 {
                z_word.fill(Plane::ZERO);
                a_word.fill(Plane::ZERO);
                b_word.fill(Plane::ZERO);
            }
            program.run(
                range,
                &mut src_cursor,
                mask,
                full_mask,
                &mut regs,
                &mut z_word,
                &mut a_word,
                &mut b_word,
            );
            for (planes, dst) in [
                (&mut z_word, &mut *dst_z),
                (&mut a_word, &mut *dst_a),
                (&mut b_word, &mut *dst_b),
            ] {
                let (low_s, high_s) = planes.split_at_mut(64);
                let low: &mut [Plane; 64] = low_s.try_into().unwrap();
                let high: &mut [Plane; 64] = high_s.try_into().unwrap();
                transpose_planes(low);
                transpose_planes(high);
                let col_off = word * stride + start;
                for row in 0..live {
                    dst[col_off + row] = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
                }
            }
        }
    }
}

/// Stream `(a, b)` tiles directly for `AbTileStream` without allocating `a_packed`/`b_packed`.
/// `first` MUST be a multiple of 64.
#[allow(clippy::too_many_arguments)]
pub fn stream_ab_tiles_from_program<S>(
    program: &GateProgram,
    one_gate: usize,
    gates_len: usize,
    real_used_words: usize,
    first: usize,
    count: usize,
    nu: usize,
    padded_word_start: usize,
    state: &mut S,
    on_tile: &impl Fn(&mut S, usize, usize, usize, &[u8], &[u8]),
    stage_row: impl Fn(usize, usize, &mut [Plane]),
) {
    let mut regs = vec![Plane::ZERO; program.num_regs];
    let mut z_word = [Plane::ZERO; 128];
    let mut a_word = [Plane::ZERO; 128];
    let mut b_word = [Plane::ZERO; 128];
    let mut a_tile = [F128::ZERO; ROWS];
    let mut b_tile = [F128::ZERO; ROWS];

    for start in (0..count).step_by(ROWS) {
        let live = (count - start).min(ROWS);
        let tile_words = live.next_multiple_of(64);
        let full_mask = live == ROWS;
        let mask = Plane(std::array::from_fn(|t| {
            match live.saturating_sub(64 * t).min(64) {
                0 => 0,
                rows => u64::MAX >> (64 - rows),
            }
        }));
        for r in regs.iter_mut() {
            *r = Plane::ZERO;
        }
        stage_const_one(program, one_gate, live, &mut regs);
        stage_row(first + start, live, &mut regs);
        let mut src_cursor = 0usize;
        for word in 0..real_used_words {
            let range = (word * 128).min(gates_len)..((word + 1) * 128).min(gates_len);
            if range.len() < 128 {
                z_word.fill(Plane::ZERO);
                a_word.fill(Plane::ZERO);
                b_word.fill(Plane::ZERO);
            }
            program.run(
                range,
                &mut src_cursor,
                mask,
                full_mask,
                &mut regs,
                &mut z_word,
                &mut a_word,
                &mut b_word,
            );
            for (planes, tile) in [(&mut a_word, &mut a_tile), (&mut b_word, &mut b_tile)] {
                let (low_s, high_s) = planes.split_at_mut(64);
                let low: &mut [Plane; 64] = low_s.try_into().unwrap();
                let high: &mut [Plane; 64] = high_s.try_into().unwrap();
                transpose_planes(low);
                transpose_planes(high);
                for (row, dst) in tile[..live].iter_mut().enumerate() {
                    *dst = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
                }
            }
            if live < tile_words {
                a_tile[live..tile_words].fill(F128::ZERO);
                b_tile[live..tile_words].fill(F128::ZERO);
            }
            let (a_bytes, b_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(a_tile.as_ptr().cast::<u8>(), tile_words * 16),
                    std::slice::from_raw_parts(b_tile.as_ptr().cast::<u8>(), tile_words * 16),
                )
            };
            on_tile(
                state,
                padded_word_start + (word << nu) + first + start,
                live,
                tile_words,
                a_bytes,
                b_bytes,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Fp64PseudoMersenneMulTable
// ---------------------------------------------------------------------------

/// `Fp64PseudoMersenneMul`: exact `a * b mod (2^64 - 59)` via nondeterministic
/// quotient $q \in [0, p)$ and remainder $c \in [0, p)$ satisfying
/// $a \cdot b + 59 q = 2^{64} q + c$, explicitly enforcing `carry_out_128 == 0`
/// on the 128-bit addition and canonical $a, b, q, c < 2^{64} - 59$.
pub struct Fp64PseudoMersenneMulTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64PseudoMersenneMulTable {
    pub const OUTPUT_WORD: usize = 2;
    pub const QUOTIENT_BIT: usize = 384;
    pub const INITIAL_BITS: usize = 448; // 3 * 128 (word 0=a, word 1=b, word 2=c) + 64 (q)

    pub fn io_schema() -> Vec<IoWord> {
        vec![IoWord::input(0), IoWord::input(1), IoWord::output(2)]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for bit in 64..128 {
            b.gates[bit] = Gate::Linear(vec![]);
            b.gates[128 + bit] = Gate::Linear(vec![]);
            b.gates[256 + bit] = Gate::Linear(vec![]);
        }
        let a: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let bb: Vec<Expr> = (0..64).map(|bit| vec![128 + bit]).collect();
        let c: Vec<Expr> = (0..64).map(|bit| vec![256 + bit]).collect();
        let q: Vec<Expr> = (0..64).map(|bit| vec![Self::QUOTIENT_BIT + bit]).collect();

        b.canonical_fp64(&a);
        b.canonical_fp64(&bb);
        b.canonical_fp64(&c);

        // Compute `a * b + off` in pure-CSA form, add `59 * q` (`59 = 1 + 2 + 8 + 16 + 32`)
        // and `K = 2^128 - off` so the 129-bit sum equals `2^128 + a * b + 59 * q`.
        // Since `a, b < p` and `q < 2^64`, `a * b + 59 * q < 2^128`, so bit 128 must be 1,
        // carry out of bit 128 must be 0, and `sum[0..128] == (q << 64) + c` implies
        // `a * b = p * q + c` over Z (and therefore `q < p` automatically).
        let (mut cols, off) = b.mul_karatsuba_csa(&a, &bb);
        assert!(off > 0 && cols.len() == 129);
        let one = b.one();
        let k_const = off.wrapping_neg();
        for bit in 0..128 {
            if (k_const >> bit) & 1 != 0 {
                cols[bit].push(one.clone());
            }
        }
        for shift in [0usize, 1, 3, 4, 5] {
            for (k, qk) in q.iter().enumerate() {
                cols[k + shift].push(qk.clone());
            }
        }
        b.csa_reduce_columns(&mut cols);
        let s0: Vec<Expr> = cols
            .iter()
            .map(|col| col.first().cloned().unwrap_or_default())
            .collect();
        let s1: Vec<Expr> = cols
            .iter()
            .map(|col| col.get(1).cloned().unwrap_or_default())
            .collect();
        let sum = b.add_with_carry(&s0, &s1);
        b.zero(sum[129].clone());
        let chk128 = b.xor(&sum[128], &one);
        b.zero(chk128);
        for i in 0..64 {
            let dc = b.xor(&sum[i], &c[i]);
            b.zero(dc);
            let dq = b.xor(&sum[64 + i], &q[i]);
            b.zero(dq);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    #[inline(always)]
    pub fn advice(a: u64, b: u64) -> (u64, u64) {
        let ac = fp64_canonical(a);
        let bc = fp64_canonical(b);
        let prod = (ac as u128) * (bc as u128);
        let (q, c) = div_rem_fp64(prod);
        (q as u64, c)
    }

    pub fn witness(&self, a: u64, b: u64, c_override: Option<u64>, q_override: Option<u64>) -> Vec<bool> {
        let (q_adv, c_adv) = Self::advice(a, b);
        let c = c_override.unwrap_or(c_adv);
        let q = q_override.unwrap_or(q_adv);
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (a >> bit) & 1 != 0;
            z[128 + bit] = (b >> bit) & 1 != 0;
            z[256 + bit] = (c >> bit) & 1 != 0;
            z[Self::QUOTIENT_BIT + bit] = (q >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        if let Some(c_ov) = c_override {
            for bit in 0..64 {
                z[256 + bit] = (c_ov >> bit) & 1 != 0;
            }
        }
        if let Some(q_ov) = q_override {
            for bit in 0..64 {
                z[Self::QUOTIENT_BIT + bit] = (q_ov >> bit) & 1 != 0;
            }
        }
        z
    }
}

impl Default for Fp64PseudoMersenneMulTable {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 2. Fp64ModAddSubTable
// ---------------------------------------------------------------------------

/// `Fp64ModAddSub`: unified modular addition (`is_sub = 0`) and subtraction
/// (`is_sub = 1`) modulo $p = 2^{64} - 59$, enforcing canonical $a, b, c < p$.
///
/// Layout:
/// - `word 0` (`In`): `a` (low 64 bits, high 64 bits 0)
/// - `word 1` (`In`): `b` (low 64 bits, high 64 bits 0)
/// - `word 2` (`In`): `is_sub` (bit 0 = `is_sub`, bits 1..128 = 0)
/// - `word 3` (`Out`): `c` (low 64 bits, high 64 bits 0)
pub struct Fp64ModAddSubTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64ModAddSubTable {
    pub const OUTPUT_WORD: usize = 3;
    pub const QUOTIENT_BIT: usize = 512;
    pub const INITIAL_BITS: usize = 513; // word 0=a, word 1=b, word 2=is_sub, word 3=c, bit 512=q

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),
            IoWord::input(1),
            IoWord::input(2),
            IoWord::output(3),
        ]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for bit in 64..128 {
            b.gates[bit] = Gate::Linear(vec![]);
            b.gates[128 + bit] = Gate::Linear(vec![]);
            b.gates[384 + bit] = Gate::Linear(vec![]);
        }
        for bit in 1..128 {
            b.gates[256 + bit] = Gate::Linear(vec![]);
        }
        let a: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let bb: Vec<Expr> = (0..64).map(|bit| vec![128 + bit]).collect();
        let is_sub = vec![256usize];
        let c: Vec<Expr> = (0..64).map(|bit| vec![384 + bit]).collect();
        let q = vec![Self::QUOTIENT_BIT];

        b.canonical_fp64(&a);
        b.canonical_fp64(&bb);
        b.canonical_fp64(&c);

        let one = b.one();
        let q_59 = b.xor(&q, &is_sub);
        let q_64 = b.xor(&q_59, &one);

        // Single unified 67-bit CSA equation:
        // a + (b ^ is_sub) + (~c) + 1 + is_sub + 59 * q_59 + (q_64 << 64) == 2^65 + 59 * is_sub
        let mut cols = vec![Vec::new(); 67];
        for i in 0..64 {
            cols[i].push(a[i].clone());
            let b_eff = b.xor(&bb[i], &is_sub);
            if !b_eff.is_empty() {
                cols[i].push(b_eff);
            }
            cols[i].push(b.xor(&c[i], &one));
        }
        cols[0].push(one.clone());
        cols[0].push(is_sub.clone());
        for shift in [0usize, 1, 3, 4, 5] {
            cols[shift].push(q_59.clone());
        }
        cols[64].push(q_64);

        b.csa_reduce_columns(&mut cols);
        let l0: Vec<Expr> = cols.iter().map(|v| v.first().cloned().unwrap_or_default()).collect();
        let l1: Vec<Expr> = cols.iter().map(|v| v.get(1).cloned().unwrap_or_default()).collect();
        let sum = b.add_with_carry(&l0, &l1);
        b.zero(sum[67].clone());
        for i in 0..67 {
            if i == 65 {
                let d = b.xor(&sum[i], &one);
                b.zero(d);
            } else if matches!(i, 0 | 1 | 3 | 4 | 5) {
                let d = b.xor(&sum[i], &is_sub);
                b.zero(d);
            } else {
                b.zero(sum[i].clone());
            }
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    #[inline(always)]
    pub fn advice(a: u64, b: u64, is_sub: bool) -> (u64, u64) {
        let ac = fp64_canonical(a);
        let bc = fp64_canonical(b);
        if is_sub {
            if ac >= bc {
                (0, ac - bc)
            } else {
                (1, (FP64_MODULUS - bc) + ac)
            }
        } else {
            let sum = (ac as u128) + (bc as u128);
            let p = FP64_MODULUS as u128;
            if sum >= p {
                (1, (sum - p) as u64)
            } else {
                (0, sum as u64)
            }
        }
    }

    pub fn witness(&self, a: u64, b: u64, is_sub: bool, c_override: Option<u64>) -> Vec<bool> {
        let (q, _) = Self::advice(a, b, is_sub);
        self.witness_with_q(a, b, is_sub, c_override, q != 0)
    }

    /// Raw witness with explicit (possibly malicious) remainder `c` and quotient bit `q`.
    pub fn witness_with_q(
        &self,
        a: u64,
        b: u64,
        is_sub: bool,
        c_override: Option<u64>,
        q_bit: bool,
    ) -> Vec<bool> {
        let (_, c_adv) = Self::advice(a, b, is_sub);
        let q = u64::from(q_bit);
        let c = c_override.unwrap_or(c_adv);
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (a >> bit) & 1 != 0;
            z[128 + bit] = (b >> bit) & 1 != 0;
            z[384 + bit] = (c >> bit) & 1 != 0;
        }
        z[256] = is_sub;
        z[Self::QUOTIENT_BIT] = q != 0;
        self.table.fill(&mut z);
        if let Some(c_ov) = c_override {
            for bit in 0..64 {
                z[384 + bit] = (c_ov >> bit) & 1 != 0;
            }
        }
        z
    }
}

impl Default for Fp64ModAddSubTable {
    fn default() -> Self {
        Self::new()
    }
}

/// 2-lane packed `Fp64ModAddSub`: runs two independent `(a, b, is_sub) -> c` lanes mod
/// $p = 2^{64} - 59$ in one row (`7` IO words: `a0, b0, a1, b1, flags, c0, c1`), halving
/// row counts so `N = 65,536` stays strictly below `2^20` (`nu = 20`).
pub struct Fp64ModAddSub2Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64ModAddSub2Table {
    pub const QUOTIENT0_BIT: usize = 7 * 128; // 896
    pub const QUOTIENT1_BIT: usize = 7 * 128 + 1; // 897
    pub const INITIAL_BITS: usize = 7 * 128 + 2; // 898

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),  // a0
            IoWord::input(1),  // b0
            IoWord::input(2),  // a1
            IoWord::input(3),  // b1
            IoWord::input(4),  // flags: bit 0 = is_sub0, bit 1 = is_sub1
            IoWord::output(5), // c0
            IoWord::output(6), // c1
        ]
    }

    fn emit_lane(
        b: &mut BooleanBuilder,
        a: &[Expr],
        bb: &[Expr],
        is_sub: &Expr,
        c: &[Expr],
        q: &Expr,
    ) {
        b.canonical_fp64(a);
        b.canonical_fp64(bb);
        b.canonical_fp64(c);
        let one = b.one();
        let q_59 = b.xor(q, is_sub);
        let q_64 = b.xor(&q_59, &one);
        let mut cols = vec![Vec::new(); 67];
        for i in 0..64 {
            cols[i].push(a[i].clone());
            let b_eff = b.xor(&bb[i], is_sub);
            if !b_eff.is_empty() {
                cols[i].push(b_eff);
            }
            cols[i].push(b.xor(&c[i], &one));
        }
        cols[0].push(one.clone());
        cols[0].push(is_sub.clone());
        for shift in [0usize, 1, 3, 4, 5] {
            cols[shift].push(q_59.clone());
        }
        cols[64].push(q_64);
        b.csa_reduce_columns(&mut cols);
        let l0: Vec<Expr> = cols.iter().map(|v| v.first().cloned().unwrap_or_default()).collect();
        let l1: Vec<Expr> = cols.iter().map(|v| v.get(1).cloned().unwrap_or_default()).collect();
        let sum = b.add_with_carry(&l0, &l1);
        b.zero(sum[67].clone());
        for i in 0..67 {
            if i == 65 {
                let d = b.xor(&sum[i], &one);
                b.zero(d);
            } else if matches!(i, 0 | 1 | 3 | 4 | 5) {
                let d = b.xor(&sum[i], is_sub);
                b.zero(d);
            } else {
                b.zero(sum[i].clone());
            }
        }
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for w in [0usize, 1, 2, 3, 5, 6] {
            for bit in 64..128 {
                b.gates[w * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        for bit in 2..128 {
            b.gates[4 * 128 + bit] = Gate::Linear(vec![]);
        }
        let a0: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let b0: Vec<Expr> = (0..64).map(|bit| vec![128 + bit]).collect();
        let a1: Vec<Expr> = (0..64).map(|bit| vec![2 * 128 + bit]).collect();
        let b1: Vec<Expr> = (0..64).map(|bit| vec![3 * 128 + bit]).collect();
        let is_sub0 = vec![4 * 128];
        let is_sub1 = vec![4 * 128 + 1];
        let c0: Vec<Expr> = (0..64).map(|bit| vec![5 * 128 + bit]).collect();
        let c1: Vec<Expr> = (0..64).map(|bit| vec![6 * 128 + bit]).collect();
        let q0 = vec![Self::QUOTIENT0_BIT];
        let q1 = vec![Self::QUOTIENT1_BIT];

        Self::emit_lane(&mut b, &a0, &b0, &is_sub0, &c0, &q0);
        Self::emit_lane(&mut b, &a1, &b1, &is_sub1, &c1, &q1);
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for Fp64ModAddSub2Table {
    fn default() -> Self {
        Self::new()
    }
}

/// 2-lane packed `Fp64PseudoMersenneMul`: runs two independent `a * b mod (2^64 - 59)` lanes in
/// one row (`6` IO words: `a0, b0, a1, b1, c0, c1`), halving row counts so `N = 65,536` stays
/// strictly below `2^20` (`nu = 20`).
pub struct Fp64Mul2Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64Mul2Table {
    pub const QUOTIENT0_BIT: usize = 6 * 128; // 768
    pub const QUOTIENT1_BIT: usize = 6 * 128 + 64; // 832
    pub const INITIAL_BITS: usize = 6 * 128 + 128; // 896

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),  // a0
            IoWord::input(1),  // b0
            IoWord::input(2),  // a1
            IoWord::input(3),  // b1
            IoWord::output(4), // c0
            IoWord::output(5), // c1
        ]
    }

    fn emit_lane(b: &mut BooleanBuilder, a: &[Expr], bb: &[Expr], c: &[Expr], q: &[Expr]) {
        b.canonical_fp64(a);
        b.canonical_fp64(bb);
        b.canonical_fp64(c);
        let (mut cols, off) = b.mul_karatsuba_csa(a, bb);
        assert!(off > 0 && cols.len() == 129);
        let one = b.one();
        let k_const = off.wrapping_neg();
        for bit in 0..128 {
            if (k_const >> bit) & 1 != 0 {
                cols[bit].push(one.clone());
            }
        }
        for shift in [0usize, 1, 3, 4, 5] {
            for (k, qk) in q.iter().enumerate() {
                cols[k + shift].push(qk.clone());
            }
        }
        b.csa_reduce_columns(&mut cols);
        let s0: Vec<Expr> = cols
            .iter()
            .map(|col| col.first().cloned().unwrap_or_default())
            .collect();
        let s1: Vec<Expr> = cols
            .iter()
            .map(|col| col.get(1).cloned().unwrap_or_default())
            .collect();
        let sum = b.add_with_carry(&s0, &s1);
        b.zero(sum[129].clone());
        let chk128 = b.xor(&sum[128], &one);
        b.zero(chk128);
        for i in 0..64 {
            let dc = b.xor(&sum[i], &c[i]);
            b.zero(dc);
            let dq = b.xor(&sum[64 + i], &q[i]);
            b.zero(dq);
        }
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for w in 0..6usize {
            for bit in 64..128 {
                b.gates[w * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        let a0: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let b0: Vec<Expr> = (0..64).map(|bit| vec![128 + bit]).collect();
        let a1: Vec<Expr> = (0..64).map(|bit| vec![2 * 128 + bit]).collect();
        let b1: Vec<Expr> = (0..64).map(|bit| vec![3 * 128 + bit]).collect();
        let c0: Vec<Expr> = (0..64).map(|bit| vec![4 * 128 + bit]).collect();
        let c1: Vec<Expr> = (0..64).map(|bit| vec![5 * 128 + bit]).collect();
        let q0: Vec<Expr> = (0..64).map(|bit| vec![Self::QUOTIENT0_BIT + bit]).collect();
        let q1: Vec<Expr> = (0..64).map(|bit| vec![Self::QUOTIENT1_BIT + bit]).collect();
        Self::emit_lane(&mut b, &a0, &b0, &c0, &q0);
        Self::emit_lane(&mut b, &a1, &b1, &c1, &q1);
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for Fp64Mul2Table {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 3. Fp64SlotDotTable (Winograd + CRT batched 62-bit inner product)
// ---------------------------------------------------------------------------

/// `Fp64SlotDot`: computes 4 parallel `Fp64` inner products over `M = 13` 62-bit
/// $W_{i,k}$ words (5 chunks cover `K_active = 65`) with Winograd pairing and
/// unreduced CRT accumulation across the 13 words, performing a single mod-$p$
/// reduction per chunk per coordinate.
///
/// Exact CRT modulus:
/// $M_{\text{crt}} = 2^{22} \cdot \prod_{d \in \{5,7,11,13,17,19,23\}} (2^d - 1) \cdot (2^{18} + 1) > 2^{134.9} \gg 2^{132.01}$.
///
/// Per-slot Winograd offset $P_{w,b,c} = \sum_{m=0}^{31} w_{b,c,2m} w_{b,c,2m+1} \pmod p$
/// is precomputed once per chunk via [`Fp64SlotDotTable::compute_bias`].
pub struct Fp64SlotDotTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64SlotDotTable {
    pub const M_WORDS: usize = 30;
    pub const PACKED_W_WORDS: usize = 15; // 30 / 2
    pub const WGT_CRT_START: usize = 15; // 4 * 30 = 120 F128 words (127-bit CRT residues)
    pub const WGT_MOD29_START: usize = 135; // 30 F128 words (4 x 19-bit packed)
    pub const ACC_IN_START: usize = 165; // 2 F128 words
    pub const BIAS_CRT_START: usize = 167; // 4 F128 words
    pub const BIAS_MOD29_WORD: usize = 171; // 1 F128 word (4 x 19-bit packed)
    pub const ACC_OUT_START: usize = 172; // 2 F128 words
    pub const TOTAL_IO_WORDS: usize = 174;
    pub const Q_BITS_PER_COORD: usize = 70;
    pub const QUOTIENT_BIT: usize = Self::TOTAL_IO_WORDS * 128; // 22272
    pub const INITIAL_BITS: usize = Self::QUOTIENT_BIT + 4 * Self::Q_BITS_PER_COORD; // 22552

    /// Optimal CRT moduli with `lcm > 2^{134.27}` (`> 2^70 * p`) and `CRT_TOTAL_BITS = 127 <= 128`:
    /// - Pow2: `2^19` (`4 * 19 = 76` bits packed per `F128` word)
    /// - Mersenne `2^d - 1`: `[5, 7, 9, 11, 13, 17]` (`62` bits)
    /// - Fermat `2^df + 1`: `[5, 6, 7, 8, 9, 11, 12]` (`65` bits)
    pub const CRT_POW2_BITS: usize = 19;
    pub const CRT_POW2_PACK_BITS: usize = 4 * Self::CRT_POW2_BITS; // 76
    pub const CRT_MERSENNE_D: [usize; 6] = [5, 7, 9, 11, 13, 17];
    pub const CRT_FERMAT_D: [usize; 7] = [5, 6, 7, 8, 9, 11, 12];
    pub const CRT_TOTAL_BITS: usize = 127;

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::ACC_OUT_START {
            out.push(IoWord::input(c));
        }
        for c in Self::ACC_OUT_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    pub fn crt_modulus() -> BigUint {
        fn big_gcd(mut a: BigUint, mut b: BigUint) -> BigUint {
            while b != BigUint::from(0u32) {
                let r = &a % &b;
                a = b;
                b = r;
            }
            a
        }
        fn big_lcm(a: BigUint, b: BigUint) -> BigUint {
            let g = big_gcd(a.clone(), b.clone());
            (a / g) * b
        }
        let mut m = BigUint::from(1u32) << Self::CRT_POW2_BITS;
        for d in Self::CRT_MERSENNE_D {
            m = big_lcm(m, (BigUint::from(1u32) << d) - 1u32);
        }
        for d in Self::CRT_FERMAT_D {
            m = big_lcm(m, (BigUint::from(1u32) << d) + 1u32);
        }
        m
    }

    pub fn fold_mod_mersenne(b: &mut BooleanBuilder, x: &[Expr], d: usize) -> Vec<Expr> {
        let mut cols = vec![Vec::new(); d];
        for (i, bit) in x.iter().enumerate() {
            if !bit.is_empty() {
                cols[i % d].push(bit.clone());
            }
        }
        loop {
            let mut changed = false;
            for i in 0..d {
                while cols[i].len() > 2 {
                    let u = cols[i].pop().unwrap();
                    let v = cols[i].pop().unwrap();
                    let w = cols[i].pop().unwrap();
                    let uv = b.xor(&u, &v);
                    cols[i].push(b.xor(&uv, &w));
                    let carry = b.majority(&u, &v, &w);
                    cols[(i + 1) % d].push(carry);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        let s = b.add_with_carry(&aa, &bb);
        let mut out = Vec::with_capacity(d);
        let mut carry = s[d].clone();
        for (i, si) in s[..d].iter().enumerate() {
            out.push(b.xor(si, &carry));
            if i + 1 < d {
                carry = b.and(si, &carry);
            }
        }
        b.materialize(out, 48)
    }

    pub fn fold_mod_fermat(b: &mut BooleanBuilder, x: &[Expr], d: usize) -> Vec<Expr> {
        let m = (1u64 << d) + 1;
        let one = b.one();
        let mut cur = x.to_vec();
        while cur.len() > 2 * d {
            let blocks = cur.len().div_ceil(d) as u64;
            let max_val = blocks * ((1u64 << d) - 1) + m;
            let w = (64 - max_val.leading_zeros() as usize).max(d + 2);
            let mut cols = vec![Vec::new(); w];
            let mut fixed = 0u64;
            for (i, bit) in cur.iter().enumerate() {
                if bit.is_empty() {
                    continue;
                }
                let blk = i / d;
                let r = i % d;
                if blk & 1 == 0 {
                    cols[r].push(bit.clone());
                } else {
                    cols[r].push(b.xor(bit, &one));
                    fixed = (fixed + m - ((1u64 << r) % m)) % m;
                }
            }
            for i in 0..w {
                if i < 64 && (fixed >> i) & 1 == 1 {
                    cols[i].push(one.clone());
                }
            }
            b.csa_reduce_columns(&mut cols);
            let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
            let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
            cur = b.add_trunc(&aa, &bb);
        }
        // Now cur.len() <= 2*d: subtract cur[d..2*d] from cur[0..d] mod (2^d + 1)
        let mut not_borrow = one.clone();
        let mut diff = Vec::with_capacity(d);
        for i in 0..d {
            let a_i = if i < cur.len() { cur[i].clone() } else { vec![] };
            let c_i = if d + i < cur.len() { cur[d + i].clone() } else { vec![] };
            let nb = b.xor(&c_i, &one);
            let ab = b.xor(&a_i, &nb);
            diff.push(b.xor(&ab, &not_borrow));
            not_borrow = b.majority(&a_i, &nb, &not_borrow);
        }
        let mut c = b.xor(&not_borrow, &one);
        let mut out = Vec::with_capacity(d + 1);
        for di in &diff {
            out.push(b.xor(di, &c));
            c = b.and(di, &c);
        }
        out.push(c);
        b.materialize(out, 48)
    }

    fn mul_trunc_n(b: &mut BooleanBuilder, x: &[Expr], y: &[Expr], n: usize) -> Vec<Expr> {
        let mut cols = vec![Vec::new(); n];
        for i in 0..n.min(x.len()) {
            for j in 0..(n - i).min(y.len()) {
                let p = b.and(&x[i], &y[j]);
                if !p.is_empty() {
                    cols[i + j].push(p);
                }
            }
        }
        for i in 0..n {
            while cols[i].len() > 2 {
                let u = cols[i].pop().unwrap();
                let v = cols[i].pop().unwrap();
                let w = cols[i].pop().unwrap();
                let uv = b.xor(&u, &v);
                cols[i].push(b.xor(&uv, &w));
                if i + 1 < n {
                    let carry = b.majority(&u, &v, &w);
                    cols[i + 1].push(carry);
                }
            }
        }
        let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        b.add_trunc(&aa, &bb)
    }

    fn add_mod_mersenne(b: &mut BooleanBuilder, x: &[Expr], y: &[Expr], d: usize) -> Vec<Expr> {
        let s = b.add_with_carry(x, y);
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

    fn csa_reduce_mersenne_fifo(b: &mut BooleanBuilder, cols: &mut [Vec<Expr>]) {
        let d = cols.len();
        loop {
            let mut changed = false;
            for i in 0..d {
                let mut head = 0usize;
                while cols[i].len() - head > 2 {
                    let u = std::mem::take(&mut cols[i][head]);
                    let v = std::mem::take(&mut cols[i][head + 1]);
                    let w = std::mem::take(&mut cols[i][head + 2]);
                    head += 3;
                    let uv = b.xor(&u, &v);
                    let mut s = b.xor(&uv, &w);
                    if s.len() > 24 {
                        s = b.push(Gate::Linear(s));
                    }
                    cols[i].push(s);
                    let carry = b.majority(&u, &v, &w);
                    cols[(i + 1) % d].push(carry);
                    changed = true;
                }
                if head > 0 {
                    cols[i].drain(0..head);
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn csa_reduce_fermat_fifo(
        b: &mut BooleanBuilder,
        cols: &mut [Vec<Expr>],
        fixed: &mut u64,
        d: usize,
        one: &Expr,
    ) {
        let m_val = (1u64 << d) + 1;
        loop {
            let mut changed = false;
            for i in 0..d {
                let mut head = 0usize;
                while cols[i].len() - head > 2 {
                    let u = std::mem::take(&mut cols[i][head]);
                    let v = std::mem::take(&mut cols[i][head + 1]);
                    let w = std::mem::take(&mut cols[i][head + 2]);
                    head += 3;
                    let uv = b.xor(&u, &v);
                    let mut s = b.xor(&uv, &w);
                    if s.len() > 24 {
                        s = b.push(Gate::Linear(s));
                    }
                    cols[i].push(s);
                    let carry = b.majority(&u, &v, &w);
                    if i + 1 < d {
                        cols[i + 1].push(carry);
                    } else {
                        // 2^d * carry == -carry = (1 - carry) - 1 mod (2^d + 1)
                        cols[0].push(b.xor(&carry, one));
                        *fixed = (*fixed + m_val - 1) % m_val;
                    }
                    changed = true;
                }
                if head > 0 {
                    cols[i].drain(0..head);
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn mul_mersenne_cyclic_csa2(
        b: &mut BooleanBuilder,
        x: &[Expr],
        y: &[Expr],
        d: usize,
    ) -> (Vec<Expr>, Vec<Expr>) {
        let mut cols = vec![Vec::new(); d];
        for (i, xi) in x.iter().enumerate() {
            for (j, yj) in y.iter().enumerate() {
                let p = b.and(xi, yj);
                if !p.is_empty() {
                    cols[(i + j) % d].push(p);
                }
            }
        }
        Self::csa_reduce_mersenne_fifo(b, &mut cols);
        let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        (aa, bb)
    }

    /// Adds two canonical Fermat residues `x, y in [0, 2^d]` (`d+1` bits each) and folds the
    /// single overflow case `x = y = 2^d` (`sum = 2^{d+1} == 2^d - 1 mod (2^d + 1)`) using pure
    /// XORs (0 extra AND gates!), returning a `d+1`-bit vector `<= 2^{d+1} - 1`.
    fn add_mod_fermat_fold(b: &mut BooleanBuilder, x: &[Expr], y: &[Expr], d: usize) -> Vec<Expr> {
        let s = b.add_with_carry(x, y); // d + 2 bits; s[d+1] == 1 iff x == y == 2^d (so s[0..=d] == 0)
        let ov = &s[d + 1];
        let mut out = Vec::with_capacity(d + 1);
        for i in 0..d {
            out.push(b.xor(&s[i], ov));
        }
        out.push(s[d].clone());
        out
    }

    /// Negacyclic CSA2 multiplication mod `(2^d + 1)` with ZERO ripple adder and ZERO
    /// `fold_mod_fermat`: returns `(aa, bb, fixed)` of length `d` each such that
    /// `sum(aa) + sum(bb) + fixed == x * y (mod 2^d + 1)`.
    fn mul_fermat_csa2(
        b: &mut BooleanBuilder,
        x: &[Expr],
        y: &[Expr],
        d: usize,
    ) -> (Vec<Expr>, Vec<Expr>, u64) {
        let m_val = (1u64 << d) + 1;
        let one = b.one();
        let mut cols = vec![Vec::new(); d];
        let mut fixed = 0u64;
        for (i, xi) in x.iter().enumerate() {
            for (j, yj) in y.iter().enumerate() {
                let p = b.and(xi, yj);
                if p.is_empty() {
                    continue;
                }
                let idx = i + j;
                let blk = idx / d;
                let pos = idx % d;
                if blk & 1 == 0 {
                    cols[pos].push(p);
                } else {
                    cols[pos].push(b.xor(&p, &one));
                    fixed = (fixed + m_val - ((1u64 << pos) % m_val)) % m_val;
                }
            }
        }
        Self::csa_reduce_fermat_fifo(b, &mut cols, &mut fixed, d, &one);
        let aa: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        (aa, bb, fixed)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        // Unused bits on WGT_CRT (CRT_TOTAL_BITS..128) and WGT_MOD29 (CRT_POW2_PACK_BITS..128)
        for w in 0..(4 * Self::M_WORDS) {
            for bit in Self::CRT_TOTAL_BITS..128 {
                b.gates[(Self::WGT_CRT_START + w) * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        for w in 0..Self::M_WORDS {
            for bit in Self::CRT_POW2_PACK_BITS..128 {
                b.gates[(Self::WGT_MOD29_START + w) * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        for r in 0..4 {
            for bit in Self::CRT_TOTAL_BITS..128 {
                b.gates[(Self::BIAS_CRT_START + r) * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        for bit in Self::CRT_POW2_PACK_BITS..128 {
            b.gates[Self::BIAS_MOD29_WORD * 128 + bit] = Gate::Linear(vec![]);
        }

        let mut w_limbs: Vec<Vec<Expr>> = Vec::with_capacity(Self::M_WORDS);
        for k in 0..Self::M_WORDS {
            let word_idx = k / 2;
            let bit_off = (k % 2) * 64;
            w_limbs.push((0..64).map(|bit| vec![word_idx * 128 + bit_off + bit]).collect());
        }

        let wgt_crt_word = |r: usize, k: usize| -> usize {
            Self::WGT_CRT_START + r * Self::M_WORDS + k
        };
        let slice_word = |word: usize, start: usize, len: usize| -> Vec<Expr> {
            (start..start + len).map(|bit| vec![word * 128 + bit]).collect()
        };

        let acc_in: [Vec<Expr>; 4] = [
            (0..64).map(|bit| vec![Self::ACC_IN_START * 128 + bit]).collect(),
            (0..64).map(|bit| vec![Self::ACC_IN_START * 128 + 64 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_IN_START + 1) * 128 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_IN_START + 1) * 128 + 64 + bit]).collect(),
        ];
        let acc_out: [Vec<Expr>; 4] = [
            (0..64).map(|bit| vec![Self::ACC_OUT_START * 128 + bit]).collect(),
            (0..64).map(|bit| vec![Self::ACC_OUT_START * 128 + 64 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_OUT_START + 1) * 128 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_OUT_START + 1) * 128 + 64 + bit]).collect(),
        ];
        for r in 0..4 {
            b.canonical_fp64(&acc_out[r]);
        }

        let quotients: [Vec<Expr>; 4] = std::array::from_fn(|r| {
            (0..Self::Q_BITS_PER_COORD)
                .map(|bit| vec![Self::QUOTIENT_BIT + r * Self::Q_BITS_PER_COORD + bit])
                .collect()
        });

        let one = b.one();

        // Channel 0: mod 2^29 (using pre-packed wgt_mod29 & bias_mod29)
        {
            const D0: usize = Fp64SlotDotTable::CRT_POW2_BITS;
            let p_mod0: u64 = FP64_MODULUS & ((1u64 << D0) - 1);
            let mut cols: [Vec<Vec<Expr>>; 4] = std::array::from_fn(|_| vec![Vec::new(); D0]);
            for r in 0..4 {
                for bit in 0..D0 {
                    cols[r][bit].push(acc_in[r][bit].clone());
                }
            }
            for m in 0..15 {
                let k0 = 2 * m;
                let k1 = 2 * m + 1;
                let w_prod = Self::mul_trunc_n(&mut b, &w_limbs[k0], &w_limbs[k1], D0);
                for r in 0..4 {
                    let wgt_k1 = slice_word(Self::WGT_MOD29_START + k1, r * D0, D0);
                    let wgt_k0 = slice_word(Self::WGT_MOD29_START + k0, r * D0, D0);
                    let s0 = b.add_trunc(&w_limbs[k0][..D0], &wgt_k1);
                    let s1 = b.add_trunc(&w_limbs[k1][..D0], &wgt_k0);
                    for i in 0..D0 {
                        for j in 0..(D0 - i) {
                            let p = b.and(&s0[i], &s1[j]);
                            if !p.is_empty() {
                                cols[r][i + j].push(p);
                            }
                        }
                    }
                    for bit in 0..D0 {
                        if !w_prod[bit].is_empty() {
                            cols[r][bit].push(b.xor(&w_prod[bit], &one));
                        }
                    }
                    cols[r][0].push(one.clone());
                    csa_reduce_columns_trunc_fifo(&mut b, &mut cols[r]);
                }
            }
            // Subtract q_r * p + bias_r + acc_out_r mod 2^D0
            for r in 0..4 {
                let mut fixed = 0u64;
                let mask = (1u64 << D0) - 1;
                let bias_r = slice_word(Self::BIAS_MOD29_WORD, r * D0, D0);
                for bit in 0..D0 {
                    cols[r][bit].push(b.xor(&acc_out[r][bit], &one));
                    fixed = (fixed + (1u64 << D0) - (1u64 << bit)) & mask;
                    cols[r][bit].push(b.xor(&bias_r[bit], &one));
                    fixed = (fixed + (1u64 << D0) - (1u64 << bit)) & mask;
                }
                for s in 0..D0 {
                    if (p_mod0 >> s) & 1 == 1 {
                        for k in 0..(D0 - s) {
                            cols[r][s + k].push(b.xor(&quotients[r][k], &one));
                            fixed = (fixed + (1u64 << D0) - (1u64 << (s + k))) & mask;
                        }
                    }
                }
                for bit in 0..D0 {
                    if (fixed >> bit) & 1 == 1 {
                        cols[r][bit].push(one.clone());
                    }
                }
                csa_reduce_columns_trunc_fifo(&mut b, &mut cols[r]);
                let aa: Vec<Expr> = cols[r].iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
                let bb: Vec<Expr> = cols[r].iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
                let s = b.add_trunc(&aa, &bb);
                for bit in s {
                    b.zero(bit);
                }
            }
        }

        // Mersenne channels: [5, 7, 9, 11, 13, 17]
        let p_big = BigUint::from(FP64_MODULUS);
        let mut bit_off = 0usize;
        for d in Self::CRT_MERSENNE_D {
            let m_val = (1u64 << d) - 1;
            let p_m: u64 = (&p_big % BigUint::from(m_val)).try_into().unwrap();
            let wm: Vec<Vec<Expr>> = w_limbs
                .iter()
                .map(|w| Self::fold_mod_mersenne(&mut b, w, d))
                .collect();
            let wgt_m: [Vec<Vec<Expr>>; 4] = std::array::from_fn(|r| {
                (0..Self::M_WORDS)
                    .map(|k| slice_word(wgt_crt_word(r, k), bit_off, d))
                    .collect()
            });
            let acc_in_m: [Vec<Expr>; 4] =
                std::array::from_fn(|r| Self::fold_mod_mersenne(&mut b, &acc_in[r], d));
            let bias_m: [Vec<Expr>; 4] =
                std::array::from_fn(|r| slice_word(Self::BIAS_CRT_START + r, bit_off, d));
            let acc_out_m: [Vec<Expr>; 4] =
                std::array::from_fn(|r| Self::fold_mod_mersenne(&mut b, &acc_out[r], d));
            let q_m: [Vec<Expr>; 4] =
                std::array::from_fn(|r| Self::fold_mod_mersenne(&mut b, &quotients[r], d));

            let mut cols: [Vec<Vec<Expr>>; 4] = std::array::from_fn(|_| vec![Vec::new(); d]);
            let mut fixed = [0u64; 4];
            for r in 0..4 {
                for bit in 0..d {
                    if !acc_in_m[r][bit].is_empty() {
                        cols[r][bit].push(acc_in_m[r][bit].clone());
                    }
                    if !bias_m[r][bit].is_empty() {
                        cols[r][bit].push(b.xor(&bias_m[r][bit], &one));
                        fixed[r] = (fixed[r] + m_val - (1u64 << bit)) % m_val;
                    }
                    if !acc_out_m[r][bit].is_empty() {
                        cols[r][bit].push(b.xor(&acc_out_m[r][bit], &one));
                        fixed[r] = (fixed[r] + m_val - (1u64 << bit)) % m_val;
                    }
                }
            }
            for m in 0..15 {
                let k0 = 2 * m;
                let k1 = 2 * m + 1;
                let (wp0, wp1) = Self::mul_mersenne_cyclic_csa2(&mut b, &wm[k0], &wm[k1], d);
                for r in 0..4 {
                    let s0 = Self::add_mod_mersenne(&mut b, &wm[k0], &wgt_m[r][k1], d);
                    let s1 = Self::add_mod_mersenne(&mut b, &wm[k1], &wgt_m[r][k0], d);
                    for i in 0..d {
                        for j in 0..d {
                            let p = b.and(&s0[i], &s1[j]);
                            if !p.is_empty() {
                                cols[r][(i + j) % d].push(p);
                            }
                        }
                    }
                    for bit in 0..d {
                        if !wp0[bit].is_empty() {
                            cols[r][bit].push(b.xor(&wp0[bit], &one));
                            fixed[r] = (fixed[r] + m_val - (1u64 << bit)) % m_val;
                        }
                        if !wp1[bit].is_empty() {
                            cols[r][bit].push(b.xor(&wp1[bit], &one));
                            fixed[r] = (fixed[r] + m_val - (1u64 << bit)) % m_val;
                        }
                    }
                    Self::csa_reduce_mersenne_fifo(&mut b, &mut cols[r]);
                }
            }
            for r in 0..4 {
                for s in 0..d {
                    if (p_m >> s) & 1 == 1 {
                        for k in 0..d {
                            let pos = (s + k) % d;
                            if !q_m[r][k].is_empty() {
                                cols[r][pos].push(b.xor(&q_m[r][k], &one));
                                fixed[r] = (fixed[r] + m_val - (1u64 << pos)) % m_val;
                            }
                        }
                    }
                }
                for bit in 0..d {
                    if (fixed[r] >> bit) & 1 == 1 {
                        cols[r][bit].push(one.clone());
                    }
                }
                Self::csa_reduce_mersenne_fifo(&mut b, &mut cols[r]);
                let aa: Vec<Expr> = cols[r].iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
                let bb: Vec<Expr> = cols[r].iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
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
            bit_off += d;
        }

        // Fermat channels: [5, 6, 7, 8, 9, 11, 12]
        for df in Self::CRT_FERMAT_D {
            let m_val = (1u64 << df) + 1;
            let p_m: u64 = (&p_big % BigUint::from(m_val)).try_into().unwrap();
            let wf: Vec<Vec<Expr>> = w_limbs
                .iter()
                .map(|w| Self::fold_mod_fermat(&mut b, w, df))
                .collect();
            let wgt_f: [Vec<Vec<Expr>>; 4] = std::array::from_fn(|r| {
                (0..Self::M_WORDS)
                    .map(|k| slice_word(wgt_crt_word(r, k), bit_off, df + 1))
                    .collect()
            });
            let acc_in_f: [Vec<Expr>; 4] =
                std::array::from_fn(|r| Self::fold_mod_fermat(&mut b, &acc_in[r], df));
            let bias_f: [Vec<Expr>; 4] =
                std::array::from_fn(|r| slice_word(Self::BIAS_CRT_START + r, bit_off, df + 1));
            let acc_out_f: [Vec<Expr>; 4] =
                std::array::from_fn(|r| Self::fold_mod_fermat(&mut b, &acc_out[r], df));
            let q_f: [Vec<Expr>; 4] =
                std::array::from_fn(|r| Self::fold_mod_fermat(&mut b, &quotients[r], df));

            let mut cols: [Vec<Vec<Expr>>; 4] = std::array::from_fn(|_| vec![Vec::new(); df]);
            let mut fixed = [0u64; 4];
            let push_pos_f = |b: &mut BooleanBuilder, cols: &mut [Vec<Expr>], fixed: &mut u64, x: &[Expr]| {
                for (bit, e) in x.iter().enumerate() {
                    if e.is_empty() {
                        continue;
                    }
                    if bit < df {
                        cols[bit].push(e.clone());
                    } else {
                        // 2^df * e == -e = (1 - e) - 1 mod (2^df + 1)
                        cols[0].push(b.xor(e, &one));
                        *fixed = (*fixed + m_val - 1) % m_val;
                    }
                }
            };
            let push_neg_f = |b: &mut BooleanBuilder, cols: &mut [Vec<Expr>], fixed: &mut u64, x: &[Expr]| {
                for (bit, e) in x.iter().enumerate() {
                    if e.is_empty() {
                        continue;
                    }
                    if bit < df {
                        cols[bit].push(b.xor(e, &one));
                        *fixed = (*fixed + m_val - ((1u64 << bit) % m_val)) % m_val;
                    } else {
                        // -(2^df * e) == +e mod (2^df + 1)
                        cols[0].push(e.clone());
                    }
                }
            };
            for r in 0..4 {
                push_pos_f(&mut b, &mut cols[r], &mut fixed[r], &acc_in_f[r]);
                push_neg_f(&mut b, &mut cols[r], &mut fixed[r], &bias_f[r]);
                push_neg_f(&mut b, &mut cols[r], &mut fixed[r], &acc_out_f[r]);
            }
            let push_mul_fermat = |b: &mut BooleanBuilder,
                                   cols: &mut [Vec<Expr>],
                                   fixed: &mut u64,
                                   x: &[Expr],
                                   y: &[Expr]| {
                for (i, xi) in x.iter().enumerate() {
                    for (j, yj) in y.iter().enumerate() {
                        let p = b.and(xi, yj);
                        if p.is_empty() {
                            continue;
                        }
                        let idx = i + j;
                        let blk = idx / df;
                        let pos = idx % df;
                        if blk & 1 == 0 {
                            cols[pos].push(p);
                        } else {
                            cols[pos].push(b.xor(&p, &one));
                            *fixed = (*fixed + m_val - ((1u64 << pos) % m_val)) % m_val;
                        }
                    }
                }
            };
            for m in 0..15 {
                let k0 = 2 * m;
                let k1 = 2 * m + 1;
                let (wp0, wp1, wp_fix) = Self::mul_fermat_csa2(&mut b, &wf[k0], &wf[k1], df);
                let neg_wp_fix = (m_val - (wp_fix % m_val)) % m_val;
                for r in 0..4 {
                    let s0 = Self::add_mod_fermat_fold(&mut b, &wf[k0], &wgt_f[r][k1], df);
                    let s1 = Self::add_mod_fermat_fold(&mut b, &wf[k1], &wgt_f[r][k0], df);
                    push_mul_fermat(&mut b, &mut cols[r], &mut fixed[r], &s0, &s1);
                    push_neg_f(&mut b, &mut cols[r], &mut fixed[r], &wp0);
                    push_neg_f(&mut b, &mut cols[r], &mut fixed[r], &wp1);
                    fixed[r] = (fixed[r] + neg_wp_fix) % m_val;
                    Self::csa_reduce_fermat_fifo(&mut b, &mut cols[r], &mut fixed[r], df, &one);
                }
            }
            for r in 0..4 {
                for s in 0..=df {
                    if (p_m >> s) & 1 == 1 {
                        for k in 0..=df {
                            let idx = s + k;
                            let blk = idx / df;
                            let pos = idx % df;
                            let e = &q_f[r][k];
                            if e.is_empty() {
                                continue;
                            }
                            if blk & 1 == 1 {
                                cols[r][pos].push(e.clone());
                            } else {
                                cols[r][pos].push(b.xor(e, &one));
                                fixed[r] = (fixed[r] + m_val - ((1u64 << pos) % m_val)) % m_val;
                            }
                        }
                    }
                }
                Self::csa_reduce_fermat_fifo(&mut b, &mut cols[r], &mut fixed[r], df, &one);
                // Now cols[r] has <= 2 bits/col over 0..df and fixed[r] < 2^df + 1.
                // Add fixed[r] non-cyclically in a (df + 3)-bit CSA so no further wrap occurs.
                let mut wide_cols = std::mem::take(&mut cols[r]);
                wide_cols.resize(df + 3, Vec::new());
                for bit in 0..=df {
                    if (fixed[r] >> bit) & 1 == 1 {
                        wide_cols[bit].push(one.clone());
                    }
                }
                csa_reduce_columns_fifo(&mut b, &mut wide_cols);
                let aa: Vec<Expr> = wide_cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
                let bb: Vec<Expr> = wide_cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
                let s = b.add_trunc(&aa, &bb);
                let rem = Self::fold_mod_fermat(&mut b, &s, df);
                for bit in rem {
                    b.zero(bit);
                }
            }
            bit_off += df + 1;
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn compute_bias(
        w1: &[[u64; 2]; Self::M_WORDS],
        w2: &[[u64; 2]; Self::M_WORDS],
    ) -> [u64; 4] {
        let mut out = [0u64; 4];
        let ws: [[u64; Self::M_WORDS]; 4] = [
            std::array::from_fn(|k| w1[k][0]),
            std::array::from_fn(|k| w1[k][1]),
            std::array::from_fn(|k| w2[k][0]),
            std::array::from_fn(|k| w2[k][1]),
        ];
        for r in 0..4 {
            let mut acc = 0u64;
            for m in 0..15 {
                acc = fp64_add(acc, fp64_mul(ws[r][2 * m], ws[r][2 * m + 1]));
            }
            out[r] = acc;
        }
        out
    }

    #[inline(always)]
    pub fn pack_4x29(v: [u64; 4]) -> u128 {
        let d = Self::CRT_POW2_BITS;
        let m = (1u128 << d) - 1;
        ((v[0] as u128) & m)
            | (((v[1] as u128) & m) << d)
            | (((v[2] as u128) & m) << (2 * d))
            | (((v[3] as u128) & m) << (3 * d))
    }

    pub fn advice(
        w: &[u64; Self::M_WORDS],
        w1: &[[u64; 2]; Self::M_WORDS],
        w2: &[[u64; 2]; Self::M_WORDS],
        acc_in: &[[u64; 2]; 2],
    ) -> ([u64; 4], [u64; 4], [[u64; 2]; 2]) {
        let bias = Self::compute_bias(w1, w2);
        Self::advice_with_bias(w, w1, w2, &bias, acc_in)
    }

    pub fn advice_with_bias(
        w: &[u64; Self::M_WORDS],
        w1: &[[u64; 2]; Self::M_WORDS],
        w2: &[[u64; 2]; Self::M_WORDS],
        bias: &[u64; 4],
        acc_in: &[[u64; 2]; 2],
    ) -> ([u64; 4], [u64; 4], [[u64; 2]; 2]) {
        let ws: [[u64; Self::M_WORDS]; 4] = [
            std::array::from_fn(|k| w1[k][0]),
            std::array::from_fn(|k| w1[k][1]),
            std::array::from_fn(|k| w2[k][0]),
            std::array::from_fn(|k| w2[k][1]),
        ];
        let acc_in_flat = [acc_in[0][0], acc_in[0][1], acc_in[1][0], acc_in[1][1]];
        let mut q_lo = [0u64; 4];
        let mut q_hi = [0u64; 4];
        let mut acc_out = [0u64; 4];
        for r in 0..4 {
            let mut lo = acc_in_flat[r] as u128;
            let mut hi = 0u64;
            let mut add_prod = |u: u64, v: u64| {
                let prod = (u as u128) * (v as u128);
                let (s, ov) = lo.overflowing_add(prod);
                lo = s;
                if ov {
                    hi += 1;
                }
            };
            for m in 0..15 {
                let k0 = 2 * m;
                let k1 = 2 * m + 1;
                add_prod(w[k0], ws[r][k0]);
                add_prod(w[k1], ws[r][k1]);
                add_prod(ws[r][k0], ws[r][k1]);
            }
            let (s, bor) = lo.overflowing_sub(bias[r] as u128);
            lo = s;
            if bor {
                hi -= 1;
            }
            let mut q_top = hi as u128;
            let (r1, ov1) = lo.overflowing_add(((hi as u128) * (FP64_OFFSET as u128)) << 64);
            let mut rem = r1;
            if ov1 {
                q_top += 1;
                rem += (FP64_OFFSET as u128) << 64;
            }
            let (q_rem, r_rem) = div_rem_fp64(rem);
            let q = (q_top << 64) + q_rem;
            q_lo[r] = q as u64;
            q_hi[r] = (q >> 64) as u64;
            acc_out[r] = r_rem;
        }
        (q_lo, q_hi, [[acc_out[0], acc_out[1]], [acc_out[2], acc_out[3]]])
    }

    pub fn witness(
        &self,
        wcrt: &WeightCrtTable,
        w: &[u64; Self::M_WORDS],
        w1: &[[u64; 2]; Self::M_WORDS],
        w2: &[[u64; 2]; Self::M_WORDS],
        acc_in: &[[u64; 2]; 2],
        acc_out_override: Option<[[u64; 2]; 2]>,
    ) -> Vec<bool> {
        let bias = Self::compute_bias(w1, w2);
        let (q_lo, q_hi, acc_adv) = Self::advice(w, w1, w2, acc_in);
        let acc_out = acc_out_override.unwrap_or(acc_adv);
        let mut z = vec![false; self.table.r1cs.k()];
        for k in 0..Self::M_WORDS {
            let word_idx = k / 2;
            let bit_off = (k % 2) * 64;
            for bit in 0..64 {
                z[word_idx * 128 + bit_off + bit] = (w[k] >> bit) & 1 != 0;
            }
            let coords = [w1[k][0], w1[k][1], w2[k][0], w2[k][1]];
            for (r, &val) in coords.iter().enumerate() {
                let crt = wcrt.eval_crt_109(val);
                let w_idx = Self::WGT_CRT_START + r * Self::M_WORDS + k;
                for bit in 0..Self::CRT_TOTAL_BITS {
                    z[w_idx * 128 + bit] = (crt >> bit) & 1 != 0;
                }
            }
            let p29 = Self::pack_4x29(coords);
            for bit in 0..Self::CRT_POW2_PACK_BITS {
                z[(Self::WGT_MOD29_START + k) * 128 + bit] = (p29 >> bit) & 1 != 0;
            }
        }
        for idx in 0..2 {
            let bi = (Self::ACC_IN_START + idx) * 128;
            let bo = (Self::ACC_OUT_START + idx) * 128;
            for bit in 0..64 {
                z[bi + bit] = (acc_in[idx][0] >> bit) & 1 != 0;
                z[bi + 64 + bit] = (acc_in[idx][1] >> bit) & 1 != 0;
                z[bo + bit] = (acc_out[idx][0] >> bit) & 1 != 0;
                z[bo + 64 + bit] = (acc_out[idx][1] >> bit) & 1 != 0;
            }
        }
        for r in 0..4 {
            let crt = wcrt.eval_crt_109(bias[r]);
            for bit in 0..Self::CRT_TOTAL_BITS {
                z[(Self::BIAS_CRT_START + r) * 128 + bit] = (crt >> bit) & 1 != 0;
            }
        }
        let b29 = Self::pack_4x29(bias);
        for bit in 0..Self::CRT_POW2_PACK_BITS {
            z[Self::BIAS_MOD29_WORD * 128 + bit] = (b29 >> bit) & 1 != 0;
        }
        for r in 0..4 {
            let q = (q_lo[r] as u128) | ((q_hi[r] as u128) << 64);
            for bit in 0..Self::Q_BITS_PER_COORD {
                z[Self::QUOTIENT_BIT + r * Self::Q_BITS_PER_COORD + bit] = (q >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        if let Some(ov) = acc_out_override {
            for idx in 0..2 {
                let bo = (Self::ACC_OUT_START + idx) * 128;
                for bit in 0..64 {
                    z[bo + bit] = (ov[idx][0] >> bit) & 1 != 0;
                    z[bo + 64 + bit] = (ov[idx][1] >> bit) & 1 != 0;
                }
            }
        }
        z
    }
}

/// Pre-folds one canonical 64-bit `Fp64` weight into its 109-bit CRT residues
/// across `CRT_MERSENNE_D [3,5,7,11,13,17,19]` (75b) + `CRT_FERMAT_D [2,4,8,16]` (34b).
pub struct WeightCrtTable {
    pub table: BooleanTable,
    pub program: GateProgram,
    pub out_word: usize,
}

impl WeightCrtTable {
    pub fn io_schema(&self) -> Vec<IoWord> {
        vec![IoWord::input(0), IoWord::output(self.out_word)]
    }

    pub fn builder() -> (BooleanBuilder, usize) {
        let mut b = BooleanBuilder::new(128);
        for bit in 64..128 {
            b.gates[bit] = Gate::Linear(vec![]);
        }
        let x: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        b.canonical_fp64(&x);
        let mut crt_bits = Vec::with_capacity(Fp64SlotDotTable::CRT_TOTAL_BITS);
        for d in Fp64SlotDotTable::CRT_MERSENNE_D {
            crt_bits.extend(Fp64SlotDotTable::fold_mod_mersenne(&mut b, &x, d));
        }
        for df in Fp64SlotDotTable::CRT_FERMAT_D {
            crt_bits.extend(Fp64SlotDotTable::fold_mod_fermat(&mut b, &x, df));
        }
        assert_eq!(crt_bits.len(), Fp64SlotDotTable::CRT_TOTAL_BITS);
        while b.gates.len() % 128 != 0 {
            b.push(Gate::Linear(vec![]));
        }
        let out_word = b.gates.len() / 128;
        for expr in crt_bits {
            b.push(Gate::Linear(expr));
        }
        for _ in Fp64SlotDotTable::CRT_TOTAL_BITS..128 {
            b.push(Gate::Linear(vec![]));
        }
        (b, out_word)
    }

    pub fn new() -> Self {
        let (builder, out_word) = Self::builder();
        let table = builder.finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self {
            table,
            program,
            out_word,
        }
    }

    #[inline(always)]
    pub fn eval_crt_109(&self, x: u64) -> u128 {
        debug_assert!(x < FP64_MODULUS, "WeightCrtTable requires canonical x < p");
        #[inline(always)]
        fn mod_m<const D: u32>(x: u64) -> u128 {
            if x == 0 {
                return 0;
            }
            let m = (1u64 << D) - 1;
            let r = x % m;
            u128::from(if r == 0 { m } else { r })
        }
        #[inline(always)]
        fn mod_f<const DF: u32>(x: u64) -> u128 {
            u128::from(x % ((1u64 << DF) + 1))
        }
        // Exact bit offsets matching CRT_MERSENNE_D = [5, 7, 9, 11, 13, 17] (62b)
        // and CRT_FERMAT_D = [5, 6, 7, 8, 9, 11, 12] (65b), total = 127b.
        mod_m::<5>(x)
            | (mod_m::<7>(x) << 5)
            | (mod_m::<9>(x) << 12)
            | (mod_m::<11>(x) << 21)
            | (mod_m::<13>(x) << 32)
            | (mod_m::<17>(x) << 45)
            | (mod_f::<5>(x) << 62)
            | (mod_f::<6>(x) << 68)
            | (mod_f::<7>(x) << 75)
            | (mod_f::<8>(x) << 83)
            | (mod_f::<9>(x) << 92)
            | (mod_f::<11>(x) << 102)
            | (mod_f::<12>(x) << 114)
    }

    pub fn eval_crt_109_table_ref(&self, x: u64) -> u128 {
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (x >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        let base = self.out_word * 128;
        let mut out = 0u128;
        for bit in 0..Fp64SlotDotTable::CRT_TOTAL_BITS {
            if z[base + bit] {
                out |= 1u128 << bit;
            }
        }
        out
    }
}

impl Default for WeightCrtTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Packs low 29 bits of 4 `Fp64` inputs (`IoWord 0..4`) into 116-bit `IoWord::output(4)`.
pub struct Pack4x29Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Pack4x29Table {
    pub const INITIAL_BITS: usize = 5 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),
            IoWord::input(1),
            IoWord::input(2),
            IoWord::input(3),
            IoWord::output(4),
        ]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let d = Fp64SlotDotTable::CRT_POW2_BITS;
        for r in 0..4 {
            for bit in 0..d {
                b.gates[4 * 128 + r * d + bit] = Gate::Linear(vec![r * 128 + bit]);
            }
        }
        for bit in Fp64SlotDotTable::CRT_POW2_PACK_BITS..128 {
            b.gates[4 * 128 + bit] = Gate::Linear(vec![]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for Pack4x29Table {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluates the 5 short partial words `[W[0] (10b), W[22] (42b), W[56] (2b), W[59] (4b), W[64] (8b)]`
/// packed contiguously into 66 bits of `word 0`, against full 64-bit `(w1, w2)` weights via exact
/// 108-bit CSA arithmetic + `59*q == (q<<64) + acc_out`.
pub struct Fp64TailDotTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64TailDotTable {
    pub const TAIL_INDICES: [usize; 5] = [0, 22, 56, 59, 64];
    pub const TAIL_BITS: [usize; 5] = [10, 42, 2, 4, 8];
    pub const TAIL_OFFS: [usize; 5] = [0, 10, 52, 54, 58];
    pub const W1_START: usize = 1;
    pub const W2_START: usize = 6;
    pub const ACC_IN_START: usize = 11;
    pub const ACC_OUT_START: usize = 13;
    pub const TOTAL_IO_WORDS: usize = 15;
    pub const Q_BITS_PER_COORD: usize = 44;
    pub const QUOTIENT_BIT: usize = Self::TOTAL_IO_WORDS * 128; // 1920
    pub const INITIAL_BITS: usize = Self::QUOTIENT_BIT + 4 * Self::Q_BITS_PER_COORD; // 2096

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::ACC_OUT_START {
            out.push(IoWord::input(c));
        }
        for c in Self::ACC_OUT_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    pub fn pack_tail_words(w_vals: [u64; 5]) -> u128 {
        let mut out = 0u128;
        for i in 0..5 {
            let mask = (1u128 << Self::TAIL_BITS[i]) - 1;
            out |= ((w_vals[i] as u128) & mask) << Self::TAIL_OFFS[i];
        }
        out
    }

    fn mul_var_bits(b: &mut BooleanBuilder, a: &[Expr], bb: &[Expr]) -> Vec<Vec<Expr>> {
        if a.len() >= 32 && bb.len() >= 32 {
            // Split `a` (`42`b) as `a_lo (32b) + 2^32 * a_hi (10b)` and `bb` (`64`b) as `b_lo (32b) + 2^32 * b_hi (32b)`:
            // a * bb = (a_lo * b) [32x64 Karatsuba? Even cleaner: 2 Karatsubas 32x32 + 10x64!]
            let mut cols = vec![Vec::new(); a.len() + bb.len()];
            let p_lo = b.mul_karatsuba_cols(&a[..32], &bb[..32]);
            let p_hi = b.mul_karatsuba_cols(&a[..32], &bb[32..64]);
            for (k, col) in p_lo.into_iter().enumerate() {
                cols[k].extend(col);
            }
            for (k, col) in p_hi.into_iter().enumerate() {
                cols[32 + k].extend(col);
            }
            for i in 32..a.len() {
                for j in 0..bb.len() {
                    let p = b.and(&a[i], &bb[j]);
                    if !p.is_empty() {
                        cols[i + j].push(p);
                    }
                }
            }
            cols
        } else {
            let mut cols = vec![Vec::new(); a.len() + bb.len()];
            for (i, ai) in a.iter().enumerate() {
                for (j, bj) in bb.iter().enumerate() {
                    let p = b.and(ai, bj);
                    if !p.is_empty() {
                        cols[i + j].push(p);
                    }
                }
            }
            cols
        }
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for bit in 66..128 {
            b.gates[bit] = Gate::Linear(vec![]);
        }
        let w_slices: [Vec<Expr>; 5] = std::array::from_fn(|t| {
            (0..Self::TAIL_BITS[t])
                .map(|bit| vec![Self::TAIL_OFFS[t] + bit])
                .collect()
        });
        let mut weights: [Vec<Vec<Expr>>; 4] = std::array::from_fn(|_| Vec::with_capacity(5));
        for t in 0..5 {
            let b1 = (Self::W1_START + t) * 128;
            let b2 = (Self::W2_START + t) * 128;
            weights[0].push((0..64).map(|bit| vec![b1 + bit]).collect());
            weights[1].push((0..64).map(|bit| vec![b1 + 64 + bit]).collect());
            weights[2].push((0..64).map(|bit| vec![b2 + bit]).collect());
            weights[3].push((0..64).map(|bit| vec![b2 + 64 + bit]).collect());
        }
        let acc_in: [Vec<Expr>; 4] = [
            (0..64).map(|bit| vec![Self::ACC_IN_START * 128 + bit]).collect(),
            (0..64).map(|bit| vec![Self::ACC_IN_START * 128 + 64 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_IN_START + 1) * 128 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_IN_START + 1) * 128 + 64 + bit]).collect(),
        ];
        let acc_out: [Vec<Expr>; 4] = [
            (0..64).map(|bit| vec![Self::ACC_OUT_START * 128 + bit]).collect(),
            (0..64).map(|bit| vec![Self::ACC_OUT_START * 128 + 64 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_OUT_START + 1) * 128 + bit]).collect(),
            (0..64).map(|bit| vec![(Self::ACC_OUT_START + 1) * 128 + 64 + bit]).collect(),
        ];
        for r in 0..4 {
            b.canonical_fp64(&acc_out[r]);
        }
        let quotients: [Vec<Expr>; 4] = std::array::from_fn(|r| {
            (0..Self::Q_BITS_PER_COORD)
                .map(|bit| vec![Self::QUOTIENT_BIT + r * Self::Q_BITS_PER_COORD + bit])
                .collect()
        });

        // Equation per coord r: acc_in + sum_t w_t * wgt_{r,t} + 59 * q_r == (q_r << 64) + acc_out_r
        // Max value < 2^107 -> 109 bits with carry_out_108 == 0!
        for r in 0..4 {
            let mut cols = vec![Vec::new(); 109];
            for i in 0..64 {
                cols[i].push(acc_in[r][i].clone());
            }
            for t in 0..5 {
                let pcols = Self::mul_var_bits(&mut b, &w_slices[t], &weights[r][t]);
                for (k, col) in pcols.into_iter().enumerate() {
                    cols[k].extend(col);
                }
            }
            for shift in [0usize, 1, 3, 4, 5] {
                for (k, qk) in quotients[r].iter().enumerate() {
                    cols[k + shift].push(qk.clone());
                }
            }
            b.csa_reduce_columns(&mut cols);
            let s0: Vec<Expr> = cols[..108].iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
            let s1: Vec<Expr> = cols[..108].iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
            let sum = b.add_with_carry(&s0, &s1);
            b.zero(sum[108].clone());
            for term in &cols[108] {
                b.zero(term.clone());
            }
            for i in 0..64 {
                let d = b.xor(&sum[i], &acc_out[r][i]);
                b.zero(d);
            }
            for i in 0..Self::Q_BITS_PER_COORD {
                let d = b.xor(&sum[64 + i], &quotients[r][i]);
                b.zero(d);
            }
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn advice(
        w_vals: [u64; 5],
        w1: &[[u64; 2]; 5],
        w2: &[[u64; 2]; 5],
        acc_in: &[[u64; 2]; 2],
    ) -> ([u64; 4], [[u64; 2]; 2]) {
        let p = FP64_MODULUS as u128;
        let ws: [[u64; 5]; 4] = [
            std::array::from_fn(|k| w1[k][0]),
            std::array::from_fn(|k| w1[k][1]),
            std::array::from_fn(|k| w2[k][0]),
            std::array::from_fn(|k| w2[k][1]),
        ];
        let acc_in_flat = [acc_in[0][0], acc_in[0][1], acc_in[1][0], acc_in[1][1]];
        let mut q = [0u64; 4];
        let mut acc_out = [0u64; 4];
        for r in 0..4 {
            let mut sum = acc_in_flat[r] as u128;
            for t in 0..5 {
                sum += (w_vals[t] as u128) * (ws[r][t] as u128);
            }
            q[r] = (sum / p) as u64;
            acc_out[r] = (sum % p) as u64;
        }
        (q, [[acc_out[0], acc_out[1]], [acc_out[2], acc_out[3]]])
    }

    pub fn witness(
        &self,
        w_vals: [u64; 5],
        w1: &[[u64; 2]; 5],
        w2: &[[u64; 2]; 5],
        acc_in: &[[u64; 2]; 2],
        bad_q_mask: Option<u64>,
    ) -> Vec<bool> {
        let (mut q, acc_out) = Self::advice(w_vals, w1, w2, acc_in);
        if let Some(m) = bad_q_mask {
            q[0] ^= m;
        }
        let mut z = vec![false; self.table.r1cs.k()];
        let w_packed = Self::pack_tail_words(w_vals);
        for bit in 0..128 {
            z[bit] = (w_packed >> bit) & 1 != 0;
        }
        for t in 0..5 {
            let b1 = (Self::W1_START + t) * 128;
            let b2 = (Self::W2_START + t) * 128;
            for bit in 0..64 {
                z[b1 + bit] = (w1[t][0] >> bit) & 1 != 0;
                z[b1 + 64 + bit] = (w1[t][1] >> bit) & 1 != 0;
                z[b2 + bit] = (w2[t][0] >> bit) & 1 != 0;
                z[b2 + 64 + bit] = (w2[t][1] >> bit) & 1 != 0;
            }
        }
        for coord in 0..2 {
            let b_in = (Self::ACC_IN_START + coord) * 128;
            let b_out = (Self::ACC_OUT_START + coord) * 128;
            for bit in 0..64 {
                z[b_in + bit] = (acc_in[coord][0] >> bit) & 1 != 0;
                z[b_in + 64 + bit] = (acc_in[coord][1] >> bit) & 1 != 0;
                z[b_out + bit] = (acc_out[coord][0] >> bit) & 1 != 0;
                z[b_out + 64 + bit] = (acc_out[coord][1] >> bit) & 1 != 0;
            }
        }
        for r in 0..4 {
            for bit in 0..Self::Q_BITS_PER_COORD {
                z[Self::QUOTIENT_BIT + r * Self::Q_BITS_PER_COORD + bit] =
                    (q[r] >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Fp64TailDotTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluates `out = a + r * (b - a)` in $\mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2 - 2)$
/// via 3-mul Karatsuba in one compact `TableClass::Boolean` row (`4` IO words: `a, b, r, out`).
pub struct Fp64Ext2FoldTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64Ext2FoldTable {
    pub const D0_BIT: usize = 512;
    pub const D1_BIT: usize = 576;
    pub const QD0_BIT: usize = 640;
    pub const QD1_BIT: usize = 641;
    pub const Q0_BIT: usize = 642; // 66 bits (< 3p)
    pub const Q1_BIT: usize = 708; // 65 bits (< 2p)
    pub const INITIAL_BITS: usize = 773;

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),
            IoWord::input(1),
            IoWord::input(2),
            IoWord::output(3),
        ]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();
        let a0: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let a1: Vec<Expr> = (0..64).map(|bit| vec![64 + bit]).collect();
        let b0: Vec<Expr> = (0..64).map(|bit| vec![128 + bit]).collect();
        let b1: Vec<Expr> = (0..64).map(|bit| vec![192 + bit]).collect();
        let r0: Vec<Expr> = (0..64).map(|bit| vec![256 + bit]).collect();
        let r1: Vec<Expr> = (0..64).map(|bit| vec![320 + bit]).collect();
        let c0: Vec<Expr> = (0..64).map(|bit| vec![384 + bit]).collect();
        let c1: Vec<Expr> = (0..64).map(|bit| vec![448 + bit]).collect();

        let d0: Vec<Expr> = (0..64).map(|bit| vec![Self::D0_BIT + bit]).collect();
        let d1: Vec<Expr> = (0..64).map(|bit| vec![Self::D1_BIT + bit]).collect();
        let qd0 = vec![Self::QD0_BIT];
        let qd1 = vec![Self::QD1_BIT];
        let q0: Vec<Expr> = (0..66).map(|bit| vec![Self::Q0_BIT + bit]).collect();
        let q1: Vec<Expr> = (0..65).map(|bit| vec![Self::Q1_BIT + bit]).collect();

        for v in [&a0, &a1, &b0, &b1, &r0, &r1, &c0, &c1, &d0, &d1] {
            b.canonical_fp64(v);
        }

        // 1. Subtraction mod p: a_j + d_j + 59 * qd_j == b_j + (qd_j << 64)
        for (aj, bj, dj, qdj) in [(&a0, &b0, &d0, &qd0), (&a1, &b1, &d1, &qd1)] {
            let mut cols = vec![Vec::new(); 65];
            for i in 0..64 {
                cols[i].push(aj[i].clone());
                cols[i].push(dj[i].clone());
            }
            for shift in [0usize, 1, 3, 4, 5] {
                cols[shift].push(qdj.clone());
            }
            b.csa_reduce_columns(&mut cols);
            let s0: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
            let s1: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
            let sum = b.add_with_carry(&s0, &s1);
            b.zero(sum[65].clone());
            for i in 0..64 {
                let d = b.xor(&sum[i], &bj[i]);
                b.zero(d);
            }
            let dq = b.xor(&sum[64], qdj);
            b.zero(dq);
        }

        // 2. 3-mul Karatsuba in F_{p^2}:
        // p0 = r0 * d0, p1 = r1 * d1, p2 = (r0 + r1) * (d0 + d1)
        let p0 = b.mul_karatsuba_pow2(&r0, &d0);
        let p1 = b.mul_karatsuba_pow2(&r1, &d1);
        let sr = b.add_with_carry(&r0, &r1); // 65 bits
        let sd = b.add_with_carry(&d0, &d1); // 65 bits
        let mut p2_cols = b.mul_karatsuba_cols(&sr[..64], &sd[..64]); // 128 cols
        p2_cols.resize(130, Vec::new());
        for k in 0..64 {
            let t1 = b.and(&sr[64], &sd[k]);
            if !t1.is_empty() {
                p2_cols[64 + k].push(t1);
            }
            let t2 = b.and(&sd[64], &sr[k]);
            if !t2.is_empty() {
                p2_cols[64 + k].push(t2);
            }
        }
        let t3 = b.and(&sr[64], &sd[64]);
        if !t3.is_empty() {
            p2_cols[128].push(t3);
        }

        // 3. c0: a0 + p0 + 2*p1 + 59*q0 == (q0 << 64) + c0 (130 bits, carry == 0)
        let mut cols0 = vec![Vec::new(); 130];
        for i in 0..64 {
            cols0[i].push(a0[i].clone());
        }
        for i in 0..128 {
            cols0[i].push(p0[i].clone());
            cols0[i + 1].push(p1[i].clone());
        }
        for shift in [0usize, 1, 3, 4, 5] {
            for (k, qk) in q0.iter().enumerate() {
                cols0[k + shift].push(qk.clone());
            }
        }
        b.csa_reduce_columns(&mut cols0);
        let s00: Vec<Expr> = cols0.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let s01: Vec<Expr> = cols0.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        let sum0 = b.add_with_carry(&s00, &s01);
        b.zero(sum0[130].clone());
        for i in 0..64 {
            let d = b.xor(&sum0[i], &c0[i]);
            b.zero(d);
        }
        for i in 0..66 {
            let d = b.xor(&sum0[64 + i], &q0[i]);
            b.zero(d);
        }

        // 4. c1: a1 + p2 + (~p0) + (~p1) + 2 + 59*q1 == 2*2^128 + (q1 << 64) + c1
        let mut cols1 = vec![Vec::new(); 131];
        for i in 0..64 {
            cols1[i].push(a1[i].clone());
        }
        for (k, col) in p2_cols.into_iter().enumerate() {
            cols1[k].extend(col);
        }
        for i in 0..128 {
            cols1[i].push(b.xor(&p0[i], &one));
            cols1[i].push(b.xor(&p1[i], &one));
        }
        cols1[1].push(one.clone()); // + 2
        for shift in [0usize, 1, 3, 4, 5] {
            for (k, qk) in q1.iter().enumerate() {
                cols1[k + shift].push(qk.clone());
            }
        }
        b.csa_reduce_columns(&mut cols1);
        let s10: Vec<Expr> = cols1.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
        let s11: Vec<Expr> = cols1.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
        let sum1 = b.add_with_carry(&s10, &s11);
        b.zero(sum1[130].clone());
        b.zero(sum1[131].clone());
        let chk129 = b.xor(&sum1[129], &one);
        b.zero(chk129);
        let chk128 = b.xor(&sum1[128], &q1[64]);
        b.zero(chk128);
        for i in 0..64 {
            let d = b.xor(&sum1[i], &c1[i]);
            b.zero(d);
            let dq = b.xor(&sum1[64 + i], &q1[i]);
            b.zero(dq);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn advice(a: [u64; 2], b: [u64; 2], r: [u64; 2]) -> ([u64; 2], [bool; 2], u128, u128, [u64; 2]) {
        let p = FP64_MODULUS as u128;
        let sub_mod = |x: u64, y: u64| -> (u64, bool) {
            if x >= y {
                (x - y, false)
            } else {
                (((x as u128 + p) - (y as u128)) as u64, true)
            }
        };
        let div_rem_p = |terms: &[(u128, u64)]| -> (u128, u64) {
            let mut lo = 0u128;
            let mut hi = 0u64;
            for &(val, mult) in terms {
                for _ in 0..mult {
                    let (s, ov) = lo.overflowing_add(val);
                    lo = s;
                    if ov {
                        hi += 1;
                    }
                }
            }
            let mut q_top = hi as u128;
            let (r1, ov1) = lo.overflowing_add(((hi as u128) * (FP64_OFFSET as u128)) << 64);
            let mut rem = r1;
            if ov1 {
                q_top += 1;
                rem += (FP64_OFFSET as u128) << 64;
            }
            let (q_rem, r_rem) = div_rem_fp64(rem);
            let q = (q_top << 64) + q_rem;
            (q, r_rem)
        };
        let (d0, qd0) = sub_mod(b[0], a[0]);
        let (d1, qd1) = sub_mod(b[1], a[1]);
        let (q0, c0) = div_rem_p(&[
            (a[0] as u128, 1),
            ((r[0] as u128) * (d0 as u128), 1),
            ((r[1] as u128) * (d1 as u128), 2),
        ]);
        let (q1, c1) = div_rem_p(&[
            (a[1] as u128, 1),
            ((r[0] as u128) * (d1 as u128), 1),
            ((r[1] as u128) * (d0 as u128), 1),
        ]);
        ([d0, d1], [qd0, qd1], q0, q1, [c0, c1])
    }

    pub fn witness(
        &self,
        a: [u64; 2],
        b: [u64; 2],
        r: [u64; 2],
        c_override: Option<[u64; 2]>,
    ) -> Vec<bool> {
        let (d, qd, q0, q1, c_calc) = Self::advice(a, b, r);
        let c = c_override.unwrap_or(c_calc);
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (a[0] >> bit) & 1 != 0;
            z[64 + bit] = (a[1] >> bit) & 1 != 0;
            z[128 + bit] = (b[0] >> bit) & 1 != 0;
            z[192 + bit] = (b[1] >> bit) & 1 != 0;
            z[256 + bit] = (r[0] >> bit) & 1 != 0;
            z[320 + bit] = (r[1] >> bit) & 1 != 0;
            z[384 + bit] = (c[0] >> bit) & 1 != 0;
            z[448 + bit] = (c[1] >> bit) & 1 != 0;
            z[Self::D0_BIT + bit] = (d[0] >> bit) & 1 != 0;
            z[Self::D1_BIT + bit] = (d[1] >> bit) & 1 != 0;
        }
        z[Self::QD0_BIT] = qd[0];
        z[Self::QD1_BIT] = qd[1];
        for bit in 0..66 {
            z[Self::Q0_BIT + bit] = (q0 >> bit) & 1 != 0;
        }
        for bit in 0..65 {
            z[Self::Q1_BIT + bit] = (q1 >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Fp64Ext2FoldTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluates `(c0, c1) = (a0, a1) * (b0, b1)` in $\mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2 - 2)$
/// via 3-mul Karatsuba in one `TableClass::Boolean` row (`6` IO words: `a0, a1, b0, b1, c0, c1`).
pub struct Fp64Ext2MulTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64Ext2MulTable {
    pub const OUTPUT_WORD: usize = 4;
    pub const Q0_BIT: usize = 768; // 66 bits (< 3p)
    pub const Q1_BIT: usize = 834; // 65 bits (< 2p)
    pub const INITIAL_BITS: usize = 899;

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),
            IoWord::input(1),
            IoWord::input(2),
            IoWord::input(3),
            IoWord::output(4),
            IoWord::output(5),
        ]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();
        for w in 0..6usize {
            for bit in 64..128 {
                b.gates[w * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        let a0: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let a1: Vec<Expr> = (0..64).map(|bit| vec![128 + bit]).collect();
        let b0: Vec<Expr> = (0..64).map(|bit| vec![256 + bit]).collect();
        let b1: Vec<Expr> = (0..64).map(|bit| vec![384 + bit]).collect();
        let c0: Vec<Expr> = (0..64).map(|bit| vec![512 + bit]).collect();
        let c1: Vec<Expr> = (0..64).map(|bit| vec![640 + bit]).collect();
        let q0: Vec<Expr> = (0..66).map(|bit| vec![Self::Q0_BIT + bit]).collect();
        let q1: Vec<Expr> = (0..65).map(|bit| vec![Self::Q1_BIT + bit]).collect();

        for v in [&a0, &a1, &b0, &b1, &c0, &c1] {
            b.canonical_fp64(v);
        }

        // 3-mul pure-CSA Karatsuba: p0 = a0*b0, p1 = a1*b1 in 2-row CSA form.
        // Cancel offsets once in each final mod-p reduction (`c0` against 2^130, `c1` against 2^131).
        let (mut p0_cols, off0) = b.mul_karatsuba_csa(&a0, &b0);
        b.csa_reduce_columns(&mut p0_cols);
        let (mut p1_cols, off1) = b.mul_karatsuba_csa(&a1, &b1);
        b.csa_reduce_columns(&mut p1_cols);

        // c0: S(p0_cols) + 2*S(p1_cols) + 59*q0 + (2^130 - (off0 + 2*off1))
        //   == 2^130 + (a0*b0 + 2*a1*b1 + 59*q0) == 2^130 + (q0 << 64) + c0
        // Since a0,a1,b0,b1 < p and q0 < 2^66, a0*b0 + 2*a1*b1 + 59*q0 < 2^130.
        let off_c0 = off0
            .checked_add(off1.checked_mul(2).expect("off1*2 overflow"))
            .expect("off_c0 overflow");
        assert!(off_c0 > 0);
        let mut cols0 = vec![Vec::new(); 131];
        for (k, col) in p0_cols.iter().enumerate() {
            for bit in col {
                if !bit.is_empty() {
                    cols0[k].push(bit.clone());
                }
            }
        }
        for (k, col) in p1_cols.iter().enumerate() {
            for bit in col {
                if !bit.is_empty() {
                    cols0[k + 1].push(bit.clone());
                }
            }
        }
        // K0 = 2^130 - off_c0 = 3 * 2^128 + (2^128 - off_c0)
        let k0_lo = off_c0.wrapping_neg();
        for bit in 0..128 {
            if (k0_lo >> bit) & 1 != 0 {
                cols0[bit].push(one.clone());
            }
        }
        cols0[128].push(one.clone());
        cols0[129].push(one.clone());
        for shift in [0usize, 1, 3, 4, 5] {
            for (k, qk) in q0.iter().enumerate() {
                cols0[k + shift].push(qk.clone());
            }
        }
        b.csa_reduce_columns(&mut cols0);
        let s00: Vec<Expr> = cols0
            .iter()
            .map(|c| c.first().cloned().unwrap_or_default())
            .collect();
        let s01: Vec<Expr> = cols0
            .iter()
            .map(|c| c.get(1).cloned().unwrap_or_default())
            .collect();
        let sum0 = b.add_with_carry(&s00, &s01);
        b.zero(sum0[131].clone());
        let chk0_130 = b.xor(&sum0[130], &one);
        b.zero(chk0_130);
        for i in 0..64 {
            let d = b.xor(&sum0[i], &c0[i]);
            b.zero(d);
        }
        for i in 0..66 {
            let d = b.xor(&sum0[64 + i], &q0[i]);
            b.zero(d);
        }

        // p2 = (a0+a1)*(b0+b1) in pure-CSA form
        let sa = b.add_with_carry(&a0, &a1);
        let sb = b.add_with_carry(&b0, &b1);
        let (mut p2_cols, off2) = b.mul_karatsuba_csa(&sa[..64], &sb[..64]);
        p2_cols.resize(131, Vec::new());
        for k in 0..64 {
            let t1 = b.and(&sa[64], &sb[k]);
            if !t1.is_empty() {
                p2_cols[64 + k].push(t1);
            }
            let t2 = b.and(&sb[64], &sa[k]);
            if !t2.is_empty() {
                p2_cols[64 + k].push(t2);
            }
        }
        let t3 = b.and(&sa[64], &sb[64]);
        if !t3.is_empty() {
            p2_cols[128].push(t3);
        }

        // c1: S(p2_cols) + S(~p0_cols) + S(~p1_cols) + 59*q1 + (2^131 - OFF1)
        //   == 2^131 + (a0*b1 + a1*b0 + 59*q1) == 2^131 + (q1 << 64) + c1
        // where OFF1 = off2 + (raw_len(p0_cols) - off0) + (raw_len(p1_cols) - off1) < 2^131,
        // and a0*b1 + a1*b0 + 59*q1 < 2^129 for all a0,a1,b0,b1 < p and q1 < 2^65.
        let add_u192 = |x: (u64, u128), y: (u64, u128)| -> (u64, u128) {
            let (lo, carry) = x.1.overflowing_add(y.1);
            (x.0 + y.0 + (carry as u64), lo)
        };
        let sub_u192 = |x: (u64, u128), y: (u64, u128)| -> (u64, u128) {
            let (lo, borrow) = x.1.overflowing_sub(y.1);
            (x.0 - y.0 - (borrow as u64), lo)
        };
        let cols_weight = |cols: &[Vec<Expr>]| -> (u64, u128) {
            let mut acc = (0u64, 0u128);
            for (k, col) in cols.iter().enumerate() {
                let len = col.len() as u128;
                if len == 0 {
                    continue;
                }
                if k < 128 {
                    let lo = len << k;
                    let hi = if k == 0 { 0u64 } else { (len >> (128 - k)) as u64 };
                    acc = add_u192(acc, (hi, lo));
                } else {
                    acc = add_u192(acc, ((len as u64) << (k - 128), 0));
                }
            }
            acc
        };
        let off_c1 = add_u192(
            (0, off2),
            add_u192(
                sub_u192(cols_weight(&p0_cols), (0, off0)),
                sub_u192(cols_weight(&p1_cols), (0, off1)),
            ),
        );
        assert!(off_c1.0 < 8, "Fp64Ext2Mul c1 offset exceeds 2^131");
        let k1 = sub_u192((8, 0), off_c1);

        let mut cols1 = vec![Vec::new(); 132];
        for (k, col) in p2_cols.into_iter().enumerate() {
            cols1[k].extend(col);
        }
        for (k, col) in p0_cols.iter().enumerate() {
            for bit in col {
                cols1[k].push(b.xor(bit, &one));
            }
        }
        for (k, col) in p1_cols.iter().enumerate() {
            for bit in col {
                cols1[k].push(b.xor(bit, &one));
            }
        }
        for bit in 0..128 {
            if (k1.1 >> bit) & 1 != 0 {
                cols1[bit].push(one.clone());
            }
        }
        for bit in 0..3 {
            if (k1.0 >> bit) & 1 != 0 {
                cols1[128 + bit].push(one.clone());
            }
        }
        for shift in [0usize, 1, 3, 4, 5] {
            for (k, qk) in q1.iter().enumerate() {
                cols1[k + shift].push(qk.clone());
            }
        }
        b.csa_reduce_columns(&mut cols1);
        let s10: Vec<Expr> = cols1
            .iter()
            .map(|c| c.first().cloned().unwrap_or_default())
            .collect();
        let s11: Vec<Expr> = cols1
            .iter()
            .map(|c| c.get(1).cloned().unwrap_or_default())
            .collect();
        let sum1 = b.add_with_carry(&s10, &s11);
        b.zero(sum1[132].clone());
        let chk1_131 = b.xor(&sum1[131], &one);
        b.zero(chk1_131);
        b.zero(sum1[130].clone());
        b.zero(sum1[129].clone());
        let chk128 = b.xor(&sum1[128], &q1[64]);
        b.zero(chk128);
        for i in 0..64 {
            let d = b.xor(&sum1[i], &c1[i]);
            b.zero(d);
            let dq = b.xor(&sum1[64 + i], &q1[i]);
            b.zero(dq);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    #[inline(always)]
    pub fn advice(a0: u64, a1: u64, b0: u64, b1: u64) -> (u128, u128, u64, u64) {
        let a0c = fp64_canonical(a0) as u128;
        let a1c = fp64_canonical(a1) as u128;
        let b0c = fp64_canonical(b0) as u128;
        let b1c = fp64_canonical(b1) as u128;
        let div_rem = |t0: u128, t1: u128, t2: u128| -> (u128, u64) {
            let mut lo = t0;
            let mut hi = 0u64;
            for t in [t1, t2] {
                if t != 0 {
                    let (s, ov) = lo.overflowing_add(t);
                    lo = s;
                    if ov {
                        hi += 1;
                    }
                }
            }
            let mut q_top = hi as u128;
            let (r1, ov1) = lo.overflowing_add(((hi as u128) * (FP64_OFFSET as u128)) << 64);
            let mut rem = r1;
            if ov1 {
                q_top += 1;
                rem += (FP64_OFFSET as u128) << 64;
            }
            let (q_rem, r_rem) = div_rem_fp64(rem);
            ((q_top << 64) + q_rem, r_rem)
        };
        let (q0, c0) = div_rem(a0c * b0c, a1c * b1c, a1c * b1c);
        let (q1, c1) = div_rem(a0c * b1c, a1c * b0c, 0);
        (q0, q1, c0, c1)
    }

    pub fn witness(&self, a0: u64, a1: u64, b0: u64, b1: u64) -> Vec<bool> {
        let (q0, q1, c0, c1) = Self::advice(a0, a1, b0, b1);
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (a0 >> bit) & 1 != 0;
            z[128 + bit] = (a1 >> bit) & 1 != 0;
            z[256 + bit] = (b0 >> bit) & 1 != 0;
            z[384 + bit] = (b1 >> bit) & 1 != 0;
            z[512 + bit] = (c0 >> bit) & 1 != 0;
            z[640 + bit] = (c1 >> bit) & 1 != 0;
        }
        for bit in 0..66 {
            z[Self::Q0_BIT + bit] = (q0 >> bit) & 1 != 0;
        }
        for bit in 0..65 {
            z[Self::Q1_BIT + bit] = (q1 >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Fp64Ext2MulTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for Fp64SlotDotTable {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 4. KeccakF1600Table (24-round Keccak-f[1600])
// ---------------------------------------------------------------------------

const KECCAKF_RNDC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const KECCAKF_ROTC: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAKF_PILN: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

pub struct KeccakF1600Table {
    pub table: BooleanTable,
    pub program: GateProgram,
    pub out_word_start: usize,
}

impl KeccakF1600Table {
    pub const IN_WORDS: usize = 13; // 25 u64 lanes (word 12 hi 64 bits = 0)
    pub const OUT_WORDS: usize = 13;
    pub const INITIAL_BITS: usize = Self::IN_WORDS * 128; // 1664
    /// Deterministic 128-bit-aligned geometry matched bit-for-bit by `cuda-ghash/keccak_witness.cuh`:
    /// - Words `0..13`: 25 input `u64` lanes (+ 64 zero `Linear` bits in word 12 hi)
    /// - Word `13`: `const_pin` (`one`) at bit 0 + 127 zero `Linear` bits
    /// - 24 rounds × 15 words (`5` `bc` `Linear` u64s + `25` `chi` `Product` u64s) = 360 words
    /// - 3 state flushes after rounds `5, 11, 17` × 13 words (`25` `st` `Linear` u64s + 64 zero bits) = 39 words
    /// - Output words `413..426` (`13` words: `25` `st` `Linear` u64s + 64 zero bits)
    pub const GPU_OUT_WORD_START: usize = 413;
    pub const GPU_USEFUL_WORDS: usize = 426;
    pub const GPU_USEFUL_BITS: usize = Self::GPU_USEFUL_WORDS * 128; // 54,528 (k_log = 16)
    pub const GPU_K_LOG: usize = 16;

    pub fn io_schema(&self) -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::IN_WORDS + Self::OUT_WORDS);
        for c in 0..Self::IN_WORDS {
            out.push(IoWord::input(c));
        }
        for c in 0..Self::OUT_WORDS {
            out.push(IoWord::output(self.out_word_start + c));
        }
        out
    }

    pub fn builder() -> (BooleanBuilder, usize) {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        // High 64 bits of word 12 (input) are zero.
        for bit in 64..128 {
            b.gates[12 * 128 + bit] = Gate::Linear(vec![]);
        }

        // Pad word 13 (which holds `b.one` at bit 0) to exact 128-bit alignment so every
        // round's 64-bit lanes land on exact 64-bit F128 half-word boundaries.
        let one = b.one();
        for _ in 0..127 {
            b.push(Gate::Linear(vec![]));
        }
        debug_assert_eq!(b.gates.len(), 14 * 128);

        let mut st: [[Expr; 64]; 25] = std::array::from_fn(|lane| {
            let word = lane / 2;
            let off = (lane % 2) * 64;
            std::array::from_fn(|bit| vec![word * 128 + off + bit])
        });

        for (round, &rc) in KECCAKF_RNDC.iter().enumerate() {
            // Theta: deterministically materialize all 5 column-parity lanes `bc[0..5]` (320 Linear gates).
            let mut bc: [[Expr; 64]; 5] = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
            for i in 0..5 {
                for bit in 0..64 {
                    let t0 = BooleanBuilder::xor_no_mat(&st[i][bit], &st[i + 5][bit]);
                    let t1 = BooleanBuilder::xor_no_mat(&st[i + 10][bit], &st[i + 15][bit]);
                    let t2 = BooleanBuilder::xor_no_mat(&t0, &t1);
                    let x = BooleanBuilder::xor_no_mat(&t2, &st[i + 20][bit]);
                    bc[i][bit] = b.push(Gate::Linear(x));
                }
            }
            for i in 0..5 {
                let prev = &bc[(i + 4) % 5];
                let next = &bc[(i + 1) % 5];
                let d: [Expr; 64] = std::array::from_fn(|bit| {
                    let rot = &next[(bit + 63) % 64];
                    BooleanBuilder::xor_no_mat(&prev[bit], rot)
                });
                for j in (0..25).step_by(5) {
                    for bit in 0..64 {
                        st[j + i][bit] = BooleanBuilder::xor_no_mat(&st[j + i][bit], &d[bit]);
                    }
                }
            }

            // Rho + Pi (pure bit permutation, 0 gates)
            let mut t = st[1].clone();
            for step in 0..24 {
                let j = KECCAKF_PILN[step];
                let rot = KECCAKF_ROTC[step] as usize;
                let next = st[j].clone();
                st[j] = std::array::from_fn(|bit| t[(bit + 64 - rot) % 64].clone());
                t = next;
            }

            // Chi: deterministically emit 25 * 64 = 1,600 Product gates (`(~r1) & r2`).
            for j in (0..25).step_by(5) {
                let row: [[Expr; 64]; 5] = std::array::from_fn(|i| st[j + i].clone());
                for i in 0..5 {
                    let r1 = &row[(i + 1) % 5];
                    let r2 = &row[(i + 2) % 5];
                    for bit in 0..64 {
                        let not_r1 = BooleanBuilder::xor_no_mat(&r1[bit], &one);
                        let prod = b.push(Gate::Product(not_r1, r2[bit].clone()));
                        st[j + i][bit] = BooleanBuilder::xor_no_mat(&row[i][bit], &prod);
                    }
                }
            }

            // Iota (0 gates)
            for bit in 0..64 {
                if (rc >> bit) & 1 == 1 {
                    st[0][bit] = BooleanBuilder::xor_no_mat(&st[0][bit], &one);
                }
            }

            // Periodic deterministic state flush every 6 rounds (rounds 5, 11, 17):
            // keeps max expression length <= 85 (well below CompactGate 255 limit) and slashes A_0/B_0 nnz 3.6x.
            if round == 5 || round == 11 || round == 17 {
                for lane in 0..25 {
                    for bit in 0..64 {
                        let expr = std::mem::take(&mut st[lane][bit]);
                        st[lane][bit] = b.push(Gate::Linear(expr));
                    }
                }
                for _ in 0..64 {
                    b.push(Gate::Linear(vec![]));
                }
            }
        }

        // Exact 128-bit alignment verified by construction (no variable padding).
        debug_assert_eq!(b.gates.len(), Self::GPU_OUT_WORD_START * 128);
        let out_word_start = b.gates.len() / 128;
        for lane in 0..25 {
            for bit in 0..64 {
                b.push(Gate::Linear(std::mem::take(&mut st[lane][bit])));
            }
        }
        for _ in 0..64 {
            b.push(Gate::Linear(vec![]));
        }
        debug_assert_eq!(b.gates.len(), Self::GPU_USEFUL_BITS);
        (b, out_word_start)
    }

    pub fn new() -> Self {
        let (builder, out_word_start) = Self::builder();
        let table = builder.finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self {
            table,
            program,
            out_word_start,
        }
    }

    pub fn witness(&self, input: &[u64; 25], output_override: Option<&[u64; 25]>) -> Vec<bool> {
        let mut z = vec![false; self.table.r1cs.k()];
        for lane in 0..25 {
            let w_in = lane / 2;
            let off = (lane % 2) * 64;
            for bit in 0..64 {
                z[w_in * 128 + off + bit] = (input[lane] >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        if let Some(ov) = output_override {
            for lane in 0..25 {
                let w_out = self.out_word_start + lane / 2;
                let off = (lane % 2) * 64;
                for bit in 0..64 {
                    z[w_out * 128 + off + bit] = (ov[lane] >> bit) & 1 != 0;
                }
            }
        }
        z
    }
}

impl Default for KeccakF1600Table {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 5. TernaryFsDeriveTable
// ---------------------------------------------------------------------------

/// Verifies deterministic 24-step Fisher-Yates + sign-bit mapping from 100
/// `BLAKE3-XOF` bytes (`13` `u64`s -> `7` `F128` input words) to `3` packed
/// 62-bit `c_i` trit words (words `57..60` of slot $W$).
pub struct TernaryFsDeriveTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl TernaryFsDeriveTable {
    pub const IN_WORDS: usize = 7; // 13 u64s (25 u32s: r[0..24] + sign_bits)
    pub const OUT_WORD_START: usize = 7; // 2 F128 words: (c0, c1) and (c2, 0)
    pub const TOTAL_IO_WORDS: usize = 9;
    pub const INITIAL_BITS: usize = Self::TOTAL_IO_WORDS * 128; // 1152

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::IN_WORDS {
            out.push(IoWord::input(c));
        }
        for c in Self::OUT_WORD_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    fn eq_6bit(b: &mut BooleanBuilder, a: &[Expr; 6], bb: &[Expr; 6]) -> Expr {
        let one = b.one();
        let mut acc = one.clone();
        for i in 0..6 {
            let diff = b.xor(&a[i], &bb[i]);
            let eq_i = b.xor(&diff, &one);
            acc = b.and(&acc, &eq_i);
        }
        acc
    }

    fn const_6bit(b: &BooleanBuilder, val: usize) -> [Expr; 6] {
        let one = b.one();
        std::array::from_fn(|i| if (val >> i) & 1 == 1 { one.clone() } else { vec![] })
    }

    fn mul_u32_const_shr32(b: &mut BooleanBuilder, r: &[Expr], c: u64) -> [Expr; 6] {
        // Compute ((r as u64) * c) >> 32, which fits in 6 bits since c <= 64.
        let mut cols = vec![Vec::new(); 38];
        for s in 0..7 {
            if (c >> s) & 1 == 1 {
                for (i, ri) in r.iter().enumerate() {
                    if !ri.is_empty() {
                        cols[i + s].push(ri.clone());
                    }
                }
            }
        }
        b.csa_reduce_columns(&mut cols);
        let aa: Vec<Expr> = cols.iter().map(|v| v.first().cloned().unwrap_or_default()).collect();
        let bb: Vec<Expr> = cols.iter().map(|v| v.get(1).cloned().unwrap_or_default()).collect();
        let prod = b.add_trunc(&aa, &bb);
        std::array::from_fn(|i| prod[32 + i].clone())
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        // Note: word 6 bits 32..128 carry the remaining 12 bytes of BLAKE3 XOF block 1 OUT_HI0
        // and are left unconstrained as Gate::Input so Blake3 OUT_HI0 wires directly here.
        // Output words 7 (c0[0..62], c1[0..62]) and 8 (c2[0..4], rest 0)
        for bit in 62..64 {
            b.gates[7 * 128 + bit] = Gate::Linear(vec![]);
            b.gates[7 * 128 + 64 + bit] = Gate::Linear(vec![]);
        }
        for bit in 4..128 {
            b.gates[8 * 128 + bit] = Gate::Linear(vec![]);
        }

        // Read 24 u32s r_0..r_23 and sign_bits[0..24]
        let r_words: Vec<Vec<Expr>> = (0..24)
            .map(|step| {
                let bit_base = step * 32;
                let w = bit_base / 128;
                let off = bit_base % 128;
                (0..32).map(|k| vec![w * 128 + off + k]).collect()
            })
            .collect();
        let sign_bits: [Expr; 24] = std::array::from_fn(|k| vec![6 * 128 + k]);

        // Compute j[step] = step + ((r_step * (64 - step)) >> 32)
        let j_vals: [[Expr; 6]; 24] = std::array::from_fn(|step| {
            let off = Self::mul_u32_const_shr32(&mut b, &r_words[step], (64 - step) as u64);
            let c_step = Self::const_6bit(&b, step);
            let sum = b.add_trunc(&off, &c_step);
            std::array::from_fn(|i| sum[i].clone())
        });

        // Trace pos[step] backwards from p = step at t = step down to t = 0
        let mut pos_vals: [[Expr; 6]; 24] = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        for step in 0..24 {
            let mut p = j_vals[step].clone();
            for t in (0..step).rev() {
                let c_t = Self::const_6bit(&b, t);
                let eq_jt = Self::eq_6bit(&mut b, &p, &j_vals[t]);
                let eq_t = Self::eq_6bit(&mut b, &p, &c_t);
                p = std::array::from_fn(|bit| {
                    let jt_xor_p = b.xor(&j_vals[t][bit], &p[bit]);
                    let t_xor_p = b.xor(&c_t[bit], &p[bit]);
                    let a1 = b.and(&eq_jt, &t_xor_p);
                    let a2 = b.and(&eq_t, &jt_xor_p);
                    let a12 = b.xor(&a1, &a2);
                    b.xor(&p[bit], &a12)
                });
            }
            pos_vals[step] = p;
        }

        // Decode pos[step] into 64-bit 1-hot + sign -> 64 2-bit trits
        let one = b.one();
        let mut trit_b0 = vec![Vec::new(); 64];
        let mut trit_b1 = vec![Vec::new(); 64];
        for step in 0..24 {
            let p = &pos_vals[step];
            let lo_bits = [&p[0], &p[1], &p[2]];
            let hi_bits = [&p[3], &p[4], &p[5]];
            let decode3 = |b: &mut BooleanBuilder, bits: [&Expr; 3]| -> [Expr; 8] {
                let nb0 = b.xor(bits[0], &one);
                let nb1 = b.xor(bits[1], &one);
                let nb2 = b.xor(bits[2], &one);
                let p00 = b.and(&nb0, &nb1);
                let p01 = b.and(bits[0], &nb1);
                let p10 = b.and(&nb0, bits[1]);
                let p11 = b.and(bits[0], bits[1]);
                [
                    b.and(&p00, &nb2),
                    b.and(&p01, &nb2),
                    b.and(&p10, &nb2),
                    b.and(&p11, &nb2),
                    b.and(&p00, bits[2]),
                    b.and(&p01, bits[2]),
                    b.and(&p10, bits[2]),
                    b.and(&p11, bits[2]),
                ]
            };
            let hi = decode3(&mut b, hi_bits);
            let lo = decode3(&mut b, lo_bits);
            let sb = &sign_bits[step];
            let lo_neg: [Expr; 8] = std::array::from_fn(|l| b.and(&lo[l], sb));
            let lo_pos: [Expr; 8] = std::array::from_fn(|l| b.xor(&lo[l], &lo_neg[l]));
            for h in 0..8 {
                for l in 0..8 {
                    let k = h * 8 + l;
                    let bp = b.and(&hi[h], &lo_pos[l]);
                    let bn = b.and(&hi[h], &lo_neg[l]);
                    trit_b0[k] = b.xor(&trit_b0[k], &bp);
                    trit_b1[k] = b.xor(&trit_b1[k], &bn);
                }
            }
        }

        // Check packed output bits (64 * 2 = 128 bits across c0 (62), c1 (62), c2 (4))
        for k in 0..64 {
            let bit_idx = k * 2;
            let (w, off) = if bit_idx < 62 {
                (7, bit_idx)
            } else if bit_idx < 124 {
                (7, 64 + (bit_idx - 62))
            } else {
                (8, bit_idx - 124)
            };
            let out0 = vec![w * 128 + off];
            let out1 = vec![w * 128 + off + 1];
            let d0 = b.xor(&trit_b0[k], &out0);
            let d1 = b.xor(&trit_b1[k], &out1);
            b.zero(d0);
            b.zero(d1);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn derive_native(xof_bytes: &[u8; 100]) -> [i8; 64] {
        let mut indices = [0u8; 64];
        for i in 0..64 {
            indices[i] = i as u8;
        }
        for step in 0..24 {
            let r = u32::from_le_bytes(xof_bytes[step * 4..(step + 1) * 4].try_into().unwrap());
            let rem = (64 - step) as u64;
            let offset = (((r as u64) * rem) >> 32) as usize;
            indices.swap(step, step + offset);
        }
        let sign_bits = u32::from_le_bytes(xof_bytes[96..100].try_into().unwrap());
        let mut trits = [0i8; 64];
        for step in 0..24 {
            let neg = (sign_bits >> step) & 1 == 1;
            trits[indices[step] as usize] = if neg { -1 } else { 1 };
        }
        trits
    }

    pub fn pack_trits_62(trits: &[i8; 64]) -> [u64; 3] {
        let mut words = [0u64; 3];
        for (k, &t) in trits.iter().enumerate() {
            let code: u64 = match t {
                0 => 0,
                1 => 1,
                -1 => 2,
                _ => panic!("invalid trit"),
            };
            let bit_pos = k * 2;
            let w_idx = bit_pos / 62;
            let shift = bit_pos % 62;
            words[w_idx] |= code << shift;
        }
        words
    }

    pub fn witness(&self, xof_bytes: &[u8; 100], trits_override: Option<[u64; 3]>) -> Vec<bool> {
        let trits = Self::derive_native(xof_bytes);
        let packed = trits_override.unwrap_or_else(|| Self::pack_trits_62(&trits));
        let mut z = vec![false; self.table.r1cs.k()];
        for i in 0..25 {
            let u = u32::from_le_bytes(xof_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            let base = i * 32;
            for bit in 0..32 {
                z[base + bit] = (u >> bit) & 1 != 0;
            }
        }
        for bit in 0..62 {
            z[7 * 128 + bit] = (packed[0] >> bit) & 1 != 0;
            z[7 * 128 + 64 + bit] = (packed[1] >> bit) & 1 != 0;
        }
        for bit in 0..4 {
            z[8 * 128 + bit] = (packed[2] >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        if let Some(ov) = trits_override {
            for bit in 0..62 {
                z[7 * 128 + bit] = (ov[0] >> bit) & 1 != 0;
                z[7 * 128 + 64 + bit] = (ov[1] >> bit) & 1 != 0;
            }
            for bit in 0..4 {
                z[8 * 128 + bit] = (ov[2] >> bit) & 1 != 0;
            }
        }
        z
    }
}

impl Default for TernaryFsDeriveTable {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 6. SlotPack62Table: Checks FS domain tag, canonical h_lat,i, header, and
//    packs W_{i,0..65} into 33 F128 words matching Fp64SlotDot's W_packed input.
// ---------------------------------------------------------------------------

pub const DOMAIN_FS_BYTES: &[u8; 14] = b"FLOCK-LNPS-FS\0";

pub struct SlotPack62Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl SlotPack62Table {
    /// 28 F128 words of FS message (`"FLUXE-PQ-FS-V1" || pub_i || h_lat_i || 10B zero pad`),
    /// + 1 F128 word `(header_62, 0)` + 2 F128 words `(c0,c1), (c2,0)` + 2 F128 words `z_digest`
    /// = 33 input `IoWord`s + 33 output `IoWord`s (`W_packed[0..33]`).
    pub const MSG_WORDS: usize = 28;
    pub const HEADER_WORD: usize = 28;
    pub const CHAL_WORD_START: usize = 29;
    pub const ZDIGEST_WORD_START: usize = 31;
    pub const OUT_WORD_START: usize = 33;
    pub const OUT_WORDS: usize = 31; // 2 * 15 (60 full words) + 1 tail word (5 partial words)
    pub const TOTAL_IO_WORDS: usize = 64;
    pub const INITIAL_BITS: usize = Self::TOTAL_IO_WORDS * 128;

    /// Indices of the 60 full 62-bit words (grouped into 4 chunks of 15 words each).
    pub const FULL_WORD_INDICES: [usize; 60] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
        47, 48, 49, 50, 51, 52, 53, 54, 55, 57, 58, 60, 61, 62, 63,
    ];

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::OUT_WORD_START {
            out.push(IoWord::input(c));
        }
        for c in Self::OUT_WORD_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        // Header high bits (10..128) = 0, Chal word 30 top bits (4..128) = 0,
        // and unused bits of W_packed outputs = 0.
        for bit in 10..128 {
            b.gates[Self::HEADER_WORD * 128 + bit] = Gate::Linear(vec![]);
        }
        // header bit 0 (`slot_valid`) == 1 and bits 2..10 (`version`) == 1
        let one = b.one();
        let valid_err = b.xor(&vec![Self::HEADER_WORD * 128], &one);
        b.zero(valid_err);
        let ver0_err = b.xor(&vec![Self::HEADER_WORD * 128 + 2], &one);
        b.zero(ver0_err);
        for bit in 3..10 {
            b.zero(vec![Self::HEADER_WORD * 128 + bit]);
        }

        // Check DOMAIN_FS_BYTES (first 14 bytes of msg) and trailing 10 zero bytes (bytes 438..448)
        let msg_bit = |byte_idx: usize, bit_in_byte: usize| -> usize {
            let word = byte_idx / 16;
            let bit = (byte_idx % 16) * 8 + bit_in_byte;
            word * 128 + bit
        };
        for (byte_idx, &expected) in DOMAIN_FS_BYTES.iter().enumerate() {
            for bit in 0..8 {
                let bval = vec![msg_bit(byte_idx, bit)];
                if (expected >> bit) & 1 == 1 {
                    let diff = b.xor(&bval, &one);
                    b.zero(diff);
                } else {
                    b.zero(bval);
                }
            }
        }
        for byte_idx in 438..448 {
            for bit in 0..8 {
                b.zero(vec![msg_bit(byte_idx, bit)]);
            }
        }

        // Canonical check on all 32 Fp64 coefficients of h_lat_i (bytes 182..438)
        for coeff in 0..32 {
            let base_byte = 182 + coeff * 8;
            let coeff_bits: Vec<Expr> = (0..64)
                .map(|bit| vec![msg_bit(base_byte + bit / 8, bit % 8)])
                .collect();
            b.canonical_fp64(&coeff_bits);
        }

        // Extract raw source gate indices for every W[0..65] word, then pack:
        // - 60 full 62-bit words into 4 chunks of 8 F128 words (OUT_WORD_START + 0..32)
        // - 5 partial words (0:10b, 22:42b, 56:2b, 59:4b, 64:8b) into OUT_WORD_START + 32 (66 bits)
        let mut w_bit_srcs: Vec<Vec<Option<usize>>> = vec![Vec::new(); 65];
        // W[0]: header (only bits 0..10 are active; bits 10..62 are constrained 0 above)
        w_bit_srcs[0] = (0..10).map(|k| Some(Self::HEADER_WORD * 128 + k)).collect();
        // W[1..23]: pub_i (168 B = 1344 bits at bytes 14..182)
        for w_off in 0..22 {
            let mut bits = Vec::with_capacity(62);
            for k in 0..62 {
                let bit_idx = w_off * 62 + k;
                if bit_idx < 168 * 8 {
                    bits.push(Some(msg_bit(14 + bit_idx / 8, bit_idx % 8)));
                }
            }
            w_bit_srcs[1 + w_off] = bits;
        }
        // W[23..57]: h_lat_i (256 B = 2048 bits at bytes 182..438)
        for w_off in 0..34 {
            let mut bits = Vec::with_capacity(62);
            for k in 0..62 {
                let bit_idx = w_off * 62 + k;
                if bit_idx < 256 * 8 {
                    bits.push(Some(msg_bit(182 + bit_idx / 8, bit_idx % 8)));
                }
            }
            w_bit_srcs[23 + w_off] = bits;
        }
        // W[57..60]: c_i
        w_bit_srcs[57] = (0..62).map(|k| Some(Self::CHAL_WORD_START * 128 + k)).collect();
        w_bit_srcs[58] = (0..62).map(|k| Some(Self::CHAL_WORD_START * 128 + 64 + k)).collect();
        w_bit_srcs[59] = (0..4).map(|k| Some((Self::CHAL_WORD_START + 1) * 128 + k)).collect();
        // W[60..65]: z_digest_i
        for w_off in 0..5 {
            let mut bits = Vec::with_capacity(62);
            for k in 0..62 {
                let bit_idx = w_off * 62 + k;
                if bit_idx < 256 {
                    let word = Self::ZDIGEST_WORD_START + bit_idx / 128;
                    let off = bit_idx % 128;
                    bits.push(Some(word * 128 + off));
                }
            }
            w_bit_srcs[60 + w_off] = bits;
        }

        // Pack 60 full words into 2 chunks of 15 F128 words
        for (pos_full, &w_idx) in Self::FULL_WORD_INDICES.iter().enumerate() {
            let chunk = pos_full / 30;
            let in_chunk = pos_full % 30;
            let out_word = Self::OUT_WORD_START + chunk * 15 + in_chunk / 2;
            let out_off = (in_chunk % 2) * 64;
            let bits = &w_bit_srcs[w_idx];
            assert_eq!(bits.len(), 62);
            for pos in 0..62 {
                let gate_idx = out_word * 128 + out_off + pos;
                b.gates[gate_idx] = match bits[pos] {
                    Some(src) => Gate::Linear(vec![src]),
                    None => Gate::Linear(vec![]),
                };
            }
            b.gates[out_word * 128 + out_off + 62] = Gate::Linear(vec![]);
            b.gates[out_word * 128 + out_off + 63] = Gate::Linear(vec![]);
        }

        // Pack 5 tail words into OUT_WORD_START + 30 (bits 0..66)
        let tail_word = Self::OUT_WORD_START + 30;
        for (t, &w_idx) in Fp64TailDotTable::TAIL_INDICES.iter().enumerate() {
            let nbits = Fp64TailDotTable::TAIL_BITS[t];
            let off = Fp64TailDotTable::TAIL_OFFS[t];
            assert_eq!(w_bit_srcs[w_idx].len(), nbits);
            for pos in 0..nbits {
                b.gates[tail_word * 128 + off + pos] = match w_bit_srcs[w_idx][pos] {
                    Some(src) => Gate::Linear(vec![src]),
                    None => Gate::Linear(vec![]),
                };
            }
        }
        for bit in 66..128 {
            b.gates[tail_word * 128 + bit] = Gate::Linear(vec![]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for SlotPack62Table {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 7. Word64XorTable (for Keccak Spongefish rate absorption)
// ---------------------------------------------------------------------------

pub struct Word64XorTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Word64XorTable {
    pub const INITIAL_BITS: usize = 3 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![IoWord::input(0), IoWord::input(1), IoWord::output(2)]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for bit in 0..128 {
            b.gates[256 + bit] = Gate::Linear(vec![bit, 128 + bit]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for Word64XorTable {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 8. PairPack64Table / PairUnpack64Table: Pack `(a, 0), (b, 0) <-> (a, b)`
// ---------------------------------------------------------------------------

/// Packs two low-64-bit `IoWord`s `(a, 0)` and `(b, 0)` into `(a, b)` (`385` bits, `4` words/row).
pub struct PairPack64Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl PairPack64Table {
    pub const INITIAL_BITS: usize = 3 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![IoWord::input(0), IoWord::input(1), IoWord::output(2)]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for bit in 64..128 {
            b.gates[bit] = Gate::Linear(vec![]);
            b.gates[128 + bit] = Gate::Linear(vec![]);
        }
        for bit in 0..64 {
            b.gates[256 + bit] = Gate::Linear(vec![bit]);
            b.gates[320 + bit] = Gate::Linear(vec![128 + bit]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for PairPack64Table {
    fn default() -> Self {
        Self::new()
    }
}

/// Unpacks `(a, b)` into two low-64-bit `IoWord`s `(a, 0)` and `(b, 0)` (`385` bits, `4` words/row).
pub struct PairUnpack64Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl PairUnpack64Table {
    pub const INITIAL_BITS: usize = 3 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![IoWord::input(0), IoWord::output(1), IoWord::output(2)]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for bit in 0..64 {
            b.gates[128 + bit] = Gate::Linear(vec![bit]);
            b.gates[256 + bit] = Gate::Linear(vec![64 + bit]);
        }
        for bit in 64..128 {
            b.gates[128 + bit] = Gate::Linear(vec![]);
            b.gates[256 + bit] = Gate::Linear(vec![]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }
}

impl Default for PairUnpack64Table {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 9. Word64CheckTable: Bitmask zero, canonical `< p`, `val <= mask`, and mod-p reduction
// ---------------------------------------------------------------------------

/// `Word64CheckTable`:
/// - `Word 0` (`input(0)`): `(val: u64, mask: u64)`
/// - `Word 1` (`input(1)`): `flags: u64` (`bit 0 = (val & mask) == 0`, `bit 1 = val < p`, `bit 2 = val <= mask`)
/// - `Word 2` (`output(2)`): `(canon_val: u64, is_canon: u64)` where `canon_val = val % p`, `is_canon = (val < p) as u64`.
pub struct Word64CheckTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Word64CheckTable {
    pub const INITIAL_BITS: usize = 3 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![IoWord::input(0), IoWord::input(1), IoWord::output(2)]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();
        for bit in 64..128 {
            b.gates[128 + bit] = Gate::Linear(vec![]);
        }
        let val: Vec<Expr> = (0..64).map(|bit| vec![bit]).collect();
        let mask: Vec<Expr> = (0..64).map(|bit| vec![64 + bit]).collect();
        let f_mask_zero = vec![128];
        let f_lt_p = vec![129];
        let f_le_mask = vec![130];

        // 1. flag 0: (val & mask) == 0
        for i in 0..64 {
            let p = b.and(&val[i], &mask[i]);
            let fz = b.and(&f_mask_zero, &p);
            b.zero(fz);
        }

        // 2. val + 59 -> carry_59 == 1 iff val >= p; add_59[0..64] = val - p
        let mut carry_59 = vec![];
        let mut add_59 = Vec::with_capacity(64);
        for (i, vi) in val.iter().enumerate() {
            let ci = if (FP64_OFFSET >> i) & 1 == 1 {
                one.clone()
            } else {
                vec![]
            };
            let vc = b.xor(vi, &ci);
            add_59.push(b.xor(&vc, &carry_59));
            carry_59 = b.majority(vi, &ci, &carry_59);
        }
        let non_p = b.and(&f_lt_p, &carry_59);
        b.zero(non_p);
        let is_canon = b.xor(&carry_59, &one);

        // 3. flag 2: val <= mask <=> mask + !val + 1 carries out
        let mut carry_le = one.clone();
        for i in 0..64 {
            let nvi = b.xor(&val[i], &one);
            carry_le = b.majority(&mask[i], &nvi, &carry_le);
        }
        let not_le = b.xor(&carry_le, &one);
        let bad_le = b.and(&f_le_mask, &not_le);
        b.zero(bad_le);

        // 4. outputs: canon_val (bits 256..320) and is_canon (bit 320, bits 321..384 = 0)
        for i in 0..64 {
            let diff = b.xor(&val[i], &add_59[i]);
            let sel = b.and(&carry_59, &diff);
            let out_bit = b.xor(&val[i], &sel);
            let w_out = vec![256 + i];
            let chk = b.xor(&out_bit, &w_out);
            b.zero(chk);
        }
        let w_is_canon = vec![320];
        let chk_canon = b.xor(&is_canon, &w_is_canon);
        b.zero(chk_canon);
        for bit in 321..384 {
            b.gates[bit] = Gate::Linear(vec![]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    #[inline(always)]
    pub fn advice(val: u64) -> (u64, u64) {
        let is_canon = u64::from(val < FP64_MODULUS);
        let canon = if val >= FP64_MODULUS {
            val - FP64_MODULUS
        } else {
            val
        };
        (canon, is_canon)
    }

    pub fn witness(&self, val: u64, mask: u64, flags: u64) -> Vec<bool> {
        let (canon, is_canon) = Self::advice(val);
        let mut z = vec![false; self.table.r1cs.k()];
        for b in 0..64 {
            z[b] = (val >> b) & 1 != 0;
            z[64 + b] = (mask >> b) & 1 != 0;
            z[128 + b] = (flags >> b) & 1 != 0;
            z[256 + b] = (canon >> b) & 1 != 0;
            z[320 + b] = (is_canon >> b) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Word64CheckTable {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 10. GolombStepTable: Golomb-Rice (rice_low_bits=8, zigzag_w=16) step + L2
// ---------------------------------------------------------------------------

/// Decodes one Golomb-Rice step (either full `q < 48` + `0` + `8` remainder bits,
/// or a `48`-bit unary continuation chunk) with `rice_low_bits = 8, zigzag_w = 16`,
/// outputting canonical `z_fp64`, accumulated `L2` norm squared, and updated state.
pub struct GolombStepTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl GolombStepTable {
    pub const K_CONT: usize = 48;
    pub const INITIAL_BITS: usize = 5 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),
            IoWord::input(1),
            IoWord::output(2),
            IoWord::output(3),
            IoWord::output(4),
        ]
    }

    #[inline(always)]
    pub fn pack_chain_out(
        bit_pos_out: u8,
        q_acc_out: u8,
        is_active: bool,
        word_adv: bool,
        is_cont_out: bool,
    ) -> (u64, u64) {
        let next_st_in = Self::pack_state_in(bit_pos_out, q_acc_out, is_active);
        let flags = u64::from(word_adv) | (u64::from(is_cont_out) << 1);
        (next_st_in, flags)
    }

    #[inline(always)]
    pub fn pack_state_in(bit_pos: u8, q_acc: u8, is_active: bool) -> u64 {
        (bit_pos as u64 & 63) | ((q_acc as u64) << 6) | (u64::from(is_active) << 14)
    }

    #[inline(always)]
    pub fn pack_state_out(
        bit_pos_out: u8,
        q_acc_out: u8,
        is_cont_out: bool,
        emit_z: bool,
        word_adv: bool,
        step_bits: u8,
    ) -> u64 {
        (bit_pos_out as u64 & 63)
            | ((q_acc_out as u64) << 6)
            | (u64::from(is_cont_out) << 15)
            | (u64::from(emit_z) << 16)
            | (u64::from(word_adv) << 17)
            | (((step_bits as u64) & 63) << 24)
    }

    #[inline(always)]
    pub fn advice(
        w0: u64,
        w1: u64,
        bit_pos: u8,
        q_acc: u8,
        is_active: bool,
        acc_l2_in: u64,
    ) -> (u64, u64, u64) {
        if !is_active {
            let st_out = Self::pack_state_out(bit_pos, q_acc, false, false, false, 0);
            return (0, acc_l2_in, st_out);
        }
        let bp = (bit_pos & 63) as u32;
        let win = (((w0 as u128) | ((w1 as u128) << 64)) >> bp) as u64;
        let q_local = win.trailing_ones().min(Self::K_CONT as u32);
        if q_local == Self::K_CONT as u32 {
            let consumed = Self::K_CONT as u32;
            let next_full = bp + consumed;
            let st_out = Self::pack_state_out(
                (next_full & 63) as u8,
                q_acc.wrapping_add(Self::K_CONT as u8),
                true,
                false,
                next_full >= 64,
                consumed as u8,
            );
            (0, acc_l2_in, st_out)
        } else {
            let rem_8 = (win >> (q_local + 1)) & 0xff;
            let consumed = q_local + 9;
            let q_total = (q_acc as u64) + (q_local as u64);
            let u = (q_total << 8) | rem_8;
            let is_neg = (u & 1) != 0;
            let abs_z = (u >> 1) + u64::from(is_neg);
            let z_fp64 = if is_neg {
                FP64_MODULUS - abs_z
            } else {
                abs_z
            };
            let acc_l2_out = acc_l2_in + abs_z * abs_z;
            let next_full = bp + consumed;
            let st_out = Self::pack_state_out(
                (next_full & 63) as u8,
                0,
                false,
                true,
                next_full >= 64,
                consumed as u8,
            );
            (z_fp64, acc_l2_out, st_out)
        }
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();
        // Unused bits on state_in (Word 1 bits 15..64) and state_out high
        for bit in 15..64 {
            b.gates[128 + bit] = Gate::Linear(vec![]);
        }

        let bit_pos: Vec<Expr> = (0..6).map(|bit| vec![128 + bit]).collect();
        let q_acc: Vec<Expr> = (0..8).map(|bit| vec![128 + 6 + bit]).collect();
        let is_active = vec![128 + 14];
        let acc_l2_in: Vec<Expr> = (0..64).map(|bit| vec![128 + 64 + bit]).collect();

        // 1. Barrel-shift 128-bit (w0, w1) right by bit_pos (0..63) -> 57-bit window
        let mut shift_vec: Vec<Expr> = (0..128).map(|bit| vec![bit]).collect();
        for stage in 0..6usize {
            let s_bit = &bit_pos[stage];
            let step = 1usize << stage;
            let out_len = (128usize - step).max(57);
            let mut next = Vec::with_capacity(out_len);
            for i in 0..out_len {
                let a = &shift_vec[i];
                let bb = if i + step < shift_vec.len() {
                    &shift_vec[i + step]
                } else {
                    &vec![]
                };
                let diff = b.xor(a, bb);
                let sel = b.and(s_bit, &diff);
                next.push(b.xor(a, &sel));
            }
            shift_vec = b.materialize(next, 16);
        }
        let win = &shift_vec[..57];

        // 2. Prefix ones up to K_CONT = 48
        let mut pref_ones = Vec::with_capacity(Self::K_CONT + 1);
        pref_ones.push(one.clone());
        for k in 0..Self::K_CONT {
            pref_ones.push(b.and(&pref_ones[k], &win[k]));
        }
        let all_48_ones = pref_ones[Self::K_CONT].clone();
        let is_cont_out = b.and(&is_active, &all_48_ones);
        let not_48 = b.xor(&all_48_ones, &one);
        let emit_z = b.and(&is_active, &not_48);

        // One-hot stop index `stop_oh[k] = pref_ones[k] & !win[k]` for k in 0..48
        let mut stop_oh = Vec::with_capacity(Self::K_CONT);
        let mut q_local = vec![Vec::new(); 6];
        let mut rem_cols = vec![Vec::new(); 8];
        for k in 0..Self::K_CONT {
            let nw = b.xor(&win[k], &one);
            let oh = b.and(&pref_ones[k], &nw);
            for bit in 0..6 {
                if (k >> bit) & 1 == 1 {
                    q_local[bit].push(oh.clone());
                }
            }
            for r in 0..8 {
                let bit = b.and(&oh, &win[k + 1 + r]);
                if !bit.is_empty() {
                    rem_cols[r].push(bit);
                }
            }
            stop_oh.push(oh);
        }
        let q_local_bits: Vec<Expr> = q_local
            .into_iter()
            .map(|c| {
                let mut acc = vec![];
                for e in c {
                    acc = b.xor(&acc, &e);
                }
                b.materialize(vec![acc], 16).pop().unwrap()
            })
            .collect();
        let rem_bits: Vec<Expr> = rem_cols
            .into_iter()
            .map(|c| {
                let mut acc = vec![];
                for e in c {
                    acc = b.xor(&acc, &e);
                }
                b.materialize(vec![acc], 16).pop().unwrap()
            })
            .collect();

        // 3. consumed = is_active ? (is_cont_out ? 48 : q_local + 9) : 0
        let nine = [
            one.clone(),
            vec![],
            vec![],
            one.clone(),
            vec![],
            vec![],
        ];
        let mut q_plus_9 = b.add_with_carry(&q_local_bits, &nine); // 7 bits, <= 56
        b.zero(q_plus_9.pop().unwrap());
        let mut step_bits = Vec::with_capacity(6);
        for i in 0..6 {
            let c48 = if (Self::K_CONT >> i) & 1 == 1 {
                one.clone()
            } else {
                vec![]
            };
            let diff = b.xor(&q_plus_9[i], &c48);
            let sel = b.and(&all_48_ones, &diff);
            let raw = b.xor(&q_plus_9[i], &sel);
            step_bits.push(b.and(&is_active, &raw));
        }

        // next_pos_full = bit_pos + step_bits (7 bits)
        let next_pos_full = b.add_with_carry(&bit_pos, &step_bits);
        let bit_pos_out = &next_pos_full[..6];
        let word_adv = next_pos_full[6].clone();

        // 4. q_total = q_acc + q_local (8 bits; disallow overflow out of 8 bits)
        let q_local_8 = [
            q_local_bits[0].clone(),
            q_local_bits[1].clone(),
            q_local_bits[2].clone(),
            q_local_bits[3].clone(),
            q_local_bits[4].clone(),
            q_local_bits[5].clone(),
            vec![],
            vec![],
        ];
        let mut q_sum = b.add_with_carry(&q_acc, &q_local_8);
        let q_ov_finish = q_sum.pop().unwrap();
        let bad_qf = b.and(&emit_z, &q_ov_finish);
        b.zero(bad_qf);

        let c48_8: Vec<Expr> = (0..8)
            .map(|i| {
                if (Self::K_CONT >> i) & 1 == 1 {
                    one.clone()
                } else {
                    vec![]
                }
            })
            .collect();
        let mut q_cont_sum = b.add_with_carry(&q_acc, &c48_8);
        let q_ov_cont = q_cont_sum.pop().unwrap();
        let bad_qc = b.and(&is_cont_out, &q_ov_cont);
        b.zero(bad_qc);

        // q_acc_out = is_active ? (is_cont_out ? q_cont_sum : 0) : q_acc
        let not_active = b.xor(&is_active, &one);
        let q_acc_out: Vec<Expr> = (0..8)
            .map(|i| {
                let p_cont = b.and(&is_cont_out, &q_cont_sum[i]);
                let p_idle = b.and(&not_active, &q_acc[i]);
                b.xor(&p_cont, &p_idle)
            })
            .collect();

        // 5. Zigzag u = (q_sum << 8) | rem_bits (16 bits)
        let mut u = Vec::with_capacity(16);
        u.extend(rem_bits);
        u.extend(q_sum);
        let is_neg = b.and(&emit_z, &u[0]);
        let u_masked: Vec<Expr> = u.iter().map(|bit| b.and(&emit_z, bit)).collect();
        let u_half: Vec<Expr> = (0..16)
            .map(|i| {
                if i < 15 {
                    u_masked[i + 1].clone()
                } else {
                    vec![]
                }
            })
            .collect();
        let is_neg_16: Vec<Expr> = (0..16)
            .map(|i| if i == 0 { is_neg.clone() } else { vec![] })
            .collect();
        let mut abs_z = b.add_with_carry(&u_half, &is_neg_16);
        b.zero(abs_z.pop().unwrap()); // max abs_z = 32768 fits in 16 bits

        // z_fp64: if is_neg { 0xFFFF_FFFF_FFFF_0000 | (0xFFC5 - abs_z) } else { abs_z }
        // Compute borrowless diff = 0xFFC5 - abs_z = (0xFFC5 + !abs_z + 1) mod 2^16
        let const_ffc5: Vec<Expr> = (0..16)
            .map(|i| {
                if (0xFFC5u64 >> i) & 1 == 1 {
                    one.clone()
                } else {
                    vec![]
                }
            })
            .collect();
        let not_abs_z: Vec<Expr> = abs_z.iter().map(|bit| b.xor(bit, &one)).collect();
        let mut neg_lo = Vec::with_capacity(16);
        let mut carry_sub = one.clone();
        for i in 0..16 {
            let ab = b.xor(&const_ffc5[i], &not_abs_z[i]);
            neg_lo.push(b.xor(&ab, &carry_sub));
            carry_sub = b.majority(&const_ffc5[i], &not_abs_z[i], &carry_sub);
        }
        for i in 0..16 {
            let diff = b.xor(&abs_z[i], &neg_lo[i]);
            let sel = b.and(&is_neg, &diff);
            let bit = b.xor(&abs_z[i], &sel);
            let w_out = vec![256 + i];
            let chk = b.xor(&bit, &w_out);
            b.zero(chk);
        }
        for i in 16..64 {
            let w_out = vec![256 + i];
            let chk = b.xor(&is_neg, &w_out);
            b.zero(chk);
        }

        // 6. acc_l2_out = acc_l2_in + abs_z^2 (16x16 Karatsuba -> 32b + 64b add)
        let z_sq = b.mul_karatsuba_pow2(&abs_z, &abs_z); // 32 bits
        let mut z_sq_64 = vec![vec![]; 64];
        for i in 0..32 {
            z_sq_64[i] = z_sq[i].clone();
        }
        let mut acc_sum = b.add_with_carry(&acc_l2_in, &z_sq_64);
        b.zero(acc_sum.pop().unwrap());
        for i in 0..64 {
            let w_out = vec![256 + 64 + i];
            let chk = b.xor(&acc_sum[i], &w_out);
            b.zero(chk);
        }

        // 7. Word 3 outputs
        for i in 0..6 {
            let w_out = vec![384 + i];
            let chk = b.xor(&bit_pos_out[i], &w_out);
            b.zero(chk);
        }
        for i in 0..8 {
            let w_out = vec![384 + 6 + i];
            let chk = b.xor(&q_acc_out[i], &w_out);
            b.zero(chk);
        }
        b.gates[384 + 14] = Gate::Linear(vec![]);
        {
            let w15 = vec![384 + 15];
            let c15 = b.xor(&is_cont_out, &w15);
            b.zero(c15);
            let w16 = vec![384 + 16];
            let c16 = b.xor(&emit_z, &w16);
            b.zero(c16);
            let w17 = vec![384 + 17];
            let c17 = b.xor(&word_adv, &w17);
            b.zero(c17);
        }
        for bit in 18..24 {
            b.gates[384 + bit] = Gate::Linear(vec![]);
        }
        for i in 0..6 {
            let w_out = vec![384 + 24 + i];
            let chk = b.xor(&step_bits[i], &w_out);
            b.zero(chk);
        }
        for bit in 30..128 {
            b.gates[384 + bit] = Gate::Linear(vec![]);
        }

        // 8. Word 4 outputs: lo = next_state_in (matches Word 1 lo format),
        //    hi = word_adv | (is_cont_out << 1)
        for i in 0..6 {
            let w_out = vec![512 + i];
            let chk = b.xor(&bit_pos_out[i], &w_out);
            b.zero(chk);
        }
        for i in 0..8 {
            let w_out = vec![512 + 6 + i];
            let chk = b.xor(&q_acc_out[i], &w_out);
            b.zero(chk);
        }
        {
            let w14 = vec![512 + 14];
            let c14 = b.xor(&is_active, &w14);
            b.zero(c14);
        }
        for bit in 15..64 {
            b.gates[512 + bit] = Gate::Linear(vec![]);
        }
        {
            let wa = vec![512 + 64];
            let ca = b.xor(&word_adv, &wa);
            b.zero(ca);
            let wc = vec![512 + 65];
            let cc = b.xor(&is_cont_out, &wc);
            b.zero(cc);
        }
        for bit in 66..128 {
            b.gates[512 + bit] = Gate::Linear(vec![]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(
        &self,
        w0: u64,
        w1: u64,
        bit_pos: u8,
        q_acc: u8,
        is_active: bool,
        acc_l2_in: u64,
    ) -> Vec<bool> {
        let st_in = Self::pack_state_in(bit_pos, q_acc, is_active);
        let (z_fp64, acc_l2_out, st_out) =
            Self::advice(w0, w1, bit_pos, q_acc, is_active, acc_l2_in);
        let bit_pos_out = (st_out & 63) as u8;
        let q_acc_out = ((st_out >> 6) & 0xff) as u8;
        let is_cont_out = ((st_out >> 15) & 1) != 0;
        let word_adv = ((st_out >> 17) & 1) != 0;
        let (next_st_in, chain_flags) =
            Self::pack_chain_out(bit_pos_out, q_acc_out, is_active, word_adv, is_cont_out);
        let mut z = vec![false; self.table.r1cs.k()];
        for b in 0..64 {
            z[b] = (w0 >> b) & 1 != 0;
            z[64 + b] = (w1 >> b) & 1 != 0;
            z[128 + b] = (st_in >> b) & 1 != 0;
            z[192 + b] = (acc_l2_in >> b) & 1 != 0;
            z[256 + b] = (z_fp64 >> b) & 1 != 0;
            z[320 + b] = (acc_l2_out >> b) & 1 != 0;
            z[384 + b] = (st_out >> b) & 1 != 0;
            z[512 + b] = (next_st_in >> b) & 1 != 0;
            z[576 + b] = (chain_flags >> b) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for GolombStepTable {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 11. Select256Table: full 256-bit (2x F128) conditional mux (cond ? a : b)
//     Works on arbitrary 128-bit values (raw BLAKE3 CVs, u64 pairs, etc.).
// ============================================================================

pub struct Select256Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Select256Table {
    pub const INITIAL_BITS: usize = 7 * 128;

    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::input(0),  // cond (bit 0 in {0, 1}; bits 1..128 constrained to 0)
            IoWord::input(1),  // a0
            IoWord::input(2),  // a1
            IoWord::input(3),  // b0
            IoWord::input(4),  // b1
            IoWord::output(5), // out0 = cond ? a0 : b0
            IoWord::output(6), // out1 = cond ? a1 : b1
        ]
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let cond = vec![0usize];
        for bit in 1..128 {
            b.gates[bit] = Gate::Linear(vec![]);
        }
        for word in 0..2usize {
            let a_base = (1 + word) * 128;
            let b_base = (3 + word) * 128;
            let o_base = (5 + word) * 128;
            for bit in 0..128 {
                let av = vec![a_base + bit];
                let bv = vec![b_base + bit];
                let diff = b.xor(&av, &bv);
                let sel = b.and(&cond, &diff);
                let out_expr = b.xor(&bv, &sel);
                let ow = vec![o_base + bit];
                let chk = b.xor(&out_expr, &ow);
                b.zero(chk);
            }
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(&self, cond: bool, a0: u128, a1: u128, b0: u128, b1: u128) -> Vec<bool> {
        let out0 = if cond { a0 } else { b0 };
        let out1 = if cond { a1 } else { b1 };
        let mut z = vec![false; self.table.r1cs.k()];
        z[0] = cond;
        for bit in 0..128 {
            z[128 + bit] = (a0 >> bit) & 1 != 0;
            z[256 + bit] = (a1 >> bit) & 1 != 0;
            z[384 + bit] = (b0 >> bit) & 1 != 0;
            z[512 + bit] = (b1 >> bit) & 1 != 0;
            z[640 + bit] = (out0 >> bit) & 1 != 0;
            z[768 + bit] = (out1 >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Select256Table {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 12. SparseToDense64Table: maps up to 48 sparse (pos in 0..256, sign, pm2)
//     entries into 64 canonical Fp64 dense coefficients for one 64-coord block.
// ============================================================================

pub struct SparseToDense64Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl SparseToDense64Table {
    pub const MAX_W: usize = 48;
    pub const NUM_IN_WORDS: usize = 6;
    pub const OUT_WORD_START: usize = 6;
    /// 4 packed ternary selector words (`64` bytes, 1 byte per coeff `j in 0..64`):
    /// bit 0 = `pm1_pos`, bit 1 = `pm1_neg`, bit 2 = `pm2_pos`, bit 3 = `pm2_neg`, bits 4..7 = `0`.
    /// Directly compatible with `FastBoolTernary64Table` (channel 0 = `±1`, channel 1 = `±2`)
    /// and 2-challenge packing via `F128TowerMul(sel_B, X^4, sel_A)`.
    pub const SEL_WORD_START: usize = 6 + 64;
    pub const NUM_IO_WORDS: usize = 6 + 64 + 4;
    pub const INITIAL_BITS: usize = Self::NUM_IO_WORDS * 128;

    pub fn io_schema() -> Vec<IoWord> {
        let mut v = Vec::with_capacity(Self::NUM_IO_WORDS);
        for i in 0..Self::NUM_IN_WORDS {
            v.push(IoWord::input(i));
        }
        for i in 0..64 {
            v.push(IoWord::output(Self::OUT_WORD_START + i));
        }
        for i in 0..4 {
            v.push(IoWord::output(Self::SEL_WORD_START + i));
        }
        v
    }

    /// Pack 48 byte positions (each < 256) into 8 `u64`s (6 bytes = 48 bits per `u64`).
    pub fn pack_positions(positions: &[u8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        for (t, &p) in positions.iter().take(Self::MAX_W).enumerate() {
            out[t / 6] |= u64::from(p) << (8 * (t % 6));
        }
        out
    }

    pub fn advice(
        pos_u64: [u64; 8],
        signs: u64,
        active_mask: u64,
        pm2_mask: u64,
        block_idx: u8,
    ) -> [u64; 64] {
        Self::advice_with_sel(pos_u64, signs, active_mask, pm2_mask, block_idx).0
    }

    pub fn advice_with_sel(
        pos_u64: [u64; 8],
        signs: u64,
        active_mask: u64,
        pm2_mask: u64,
        block_idx: u8,
    ) -> ([u64; 64], [F128; 4]) {
        let mut hit_pm1 = [false; 64];
        let mut hit_pm2 = [false; 64];
        let mut hit_neg = [false; 64];
        for t in 0..Self::MAX_W {
            if ((active_mask >> t) & 1) == 0 {
                continue;
            }
            let pos = ((pos_u64[t / 6] >> (8 * (t % 6))) & 0xff) as usize;
            if (pos >> 6) != (block_idx as usize) {
                continue;
            }
            let j = pos & 63;
            let is_pm2 = ((pm2_mask >> t) & 1) != 0;
            let is_neg = ((signs >> t) & 1) != 0;
            if is_pm2 {
                hit_pm2[j] ^= true;
            } else {
                hit_pm1[j] ^= true;
            }
            if is_neg {
                hit_neg[j] ^= true;
            }
        }
        let mut out = [0u64; 64];
        let mut sel_u128 = [0u128; 4];
        for j in 0..64 {
            let pm1_neg = hit_pm1[j] && hit_neg[j];
            let pm2_neg = hit_pm2[j] && hit_neg[j];
            let pm1_pos = hit_pm1[j] ^ pm1_neg;
            let pm2_pos = hit_pm2[j] ^ pm2_neg;
            let nib = (pm1_pos as u128)
                | ((pm1_neg as u128) << 1)
                | ((pm2_pos as u128) << 2)
                | ((pm2_neg as u128) << 3);
            sel_u128[j / 16] |= nib << (8 * (j % 16));
            out[j] = match (hit_pm1[j], hit_pm2[j], hit_neg[j]) {
                (false, false, false) => 0,
                (true, false, false) => 1,
                (false, true, false) => 2,
                (true, false, true) => FP64_MODULUS - 1,
                (false, true, true) => FP64_MODULUS - 2,
                _ => {
                    // Boolean formula evaluation for general (pm1, pm2, neg):
                    let b0 = pm1_pos ^ pm2_neg;
                    let b1 = hit_pm2[j];
                    let b2 = pm1_neg;
                    let mut v = if hit_neg[j] { !0x3Fu64 } else { 0u64 };
                    if b0 { v |= 1; }
                    if b1 { v |= 2; }
                    if b2 { v |= 4; }
                    v
                }
            };
        }
        let sel = std::array::from_fn(|w| F128::new(sel_u128[w] as u64, (sel_u128[w] >> 64) as u64));
        (out, sel)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();

        // Unused top 16 bits in each 64-bit half of Words 0..3
        for w in 0..4usize {
            for half in 0..2usize {
                let base = w * 128 + half * 64;
                for bit in 48..64 {
                    b.gates[base + bit] = Gate::Linear(vec![]);
                }
            }
        }
        // Word 4: lo = signs (48b), hi = active_mask (48b)
        for bit in 48..64 {
            b.gates[4 * 128 + bit] = Gate::Linear(vec![]);
            b.gates[4 * 128 + 64 + bit] = Gate::Linear(vec![]);
        }
        // Word 5: lo = pm2_mask (48b), hi = block_idx (2b)
        for bit in 48..64 {
            b.gates[5 * 128 + bit] = Gate::Linear(vec![]);
        }
        for bit in 2..64 {
            b.gates[5 * 128 + 64 + bit] = Gate::Linear(vec![]);
        }
        let blk0 = vec![5 * 128 + 64];
        let blk1 = vec![5 * 128 + 65];

        // Precompute per-term 8-way one-hot decoders (768 wires total) so we can reduce
        // each output coordinate `j in 0..64` sequentially without keeping all 48*64*3 = 9,216
        // product wires live simultaneously (shrinks peak live regs 13,378 -> ~5,500, 0 extra gates).
        let mut lo_oh_all: Vec<[Expr; 8]> = Vec::with_capacity(Self::MAX_W);
        let mut hi_oh_all: Vec<[Expr; 8]> = Vec::with_capacity(Self::MAX_W);

        for t in 0..Self::MAX_W {
            let chunk = t / 6;
            let sub = t % 6;
            let p_base = (chunk / 2) * 128 + (chunk % 2) * 64 + sub * 8;
            let p: [Expr; 8] = std::array::from_fn(|bit| vec![p_base + bit]);
            let act_t = vec![4 * 128 + 64 + t];

            // in_block_t = act_t & (p[6] == blk0) & (p[7] == blk1)
            let d6 = b.xor(&p[6], &blk0);
            let eq6 = b.xor(&d6, &one);
            let d7 = b.xor(&p[7], &blk1);
            let eq7 = b.xor(&d7, &one);
            let eq67 = b.and(&eq6, &eq7);
            let in_blk = b.and(&act_t, &eq67);

            // Decode p[0..3] -> lo_oh[0..8]
            let np0 = b.xor(&p[0], &one);
            let np1 = b.xor(&p[1], &one);
            let np2 = b.xor(&p[2], &one);
            let lo00 = b.and(&np0, &np1);
            let lo10 = b.and(&p[0], &np1);
            let lo01 = b.and(&np0, &p[1]);
            let lo11 = b.and(&p[0], &p[1]);
            lo_oh_all.push([
                b.and(&lo00, &np2),
                b.and(&lo10, &np2),
                b.and(&lo01, &np2),
                b.and(&lo11, &np2),
                b.and(&lo00, &p[2]),
                b.and(&lo10, &p[2]),
                b.and(&lo01, &p[2]),
                b.and(&lo11, &p[2]),
            ]);

            // Decode p[3..6] gated by in_blk -> hi_oh[0..8]
            let np3 = b.xor(&p[3], &one);
            let np4 = b.xor(&p[4], &one);
            let np5 = b.xor(&p[5], &one);
            let hi00 = b.and(&np3, &np4);
            let hi10 = b.and(&p[3], &np4);
            let hi01 = b.and(&np3, &p[4]);
            let hi11 = b.and(&p[3], &p[4]);
            let hi_g0 = b.and(&in_blk, &np5);
            let hi_g1 = b.and(&in_blk, &p[5]);
            hi_oh_all.push([
                b.and(&hi00, &hi_g0),
                b.and(&hi10, &hi_g0),
                b.and(&hi01, &hi_g0),
                b.and(&hi11, &hi_g0),
                b.and(&hi00, &hi_g1),
                b.and(&hi10, &hi_g1),
                b.and(&hi01, &hi_g1),
                b.and(&hi11, &hi_g1),
            ]);
        }

        for j in 0..64usize {
            let hi = j >> 3;
            let lo = j & 7;
            let mut acc_pm1 = vec![];
            let mut acc_pm2 = vec![];
            let mut acc_neg = vec![];
            for t in 0..Self::MAX_W {
                let sign_t = vec![4 * 128 + t];
                let pm2_t = vec![5 * 128 + t];
                let oh = b.and(&hi_oh_all[t][hi], &lo_oh_all[t][lo]);
                let m2 = b.and(&oh, &pm2_t);
                let m1 = b.xor(&oh, &m2);
                let ng = b.and(&oh, &sign_t);
                acc_pm1 = b.xor(&acc_pm1, &m1);
                acc_pm2 = b.xor(&acc_pm2, &m2);
                acc_neg = b.xor(&acc_neg, &ng);
            }
            let pm1 = b.materialize(vec![acc_pm1], 16).pop().unwrap();
            let pm2 = b.materialize(vec![acc_pm2], 16).pop().unwrap();
            let neg = b.materialize(vec![acc_neg], 16).pop().unwrap();
            let pm1_neg = b.and(&pm1, &neg);
            let pm2_neg = b.and(&pm2, &neg);
            let pm1_pos = b.xor(&pm1, &pm1_neg);
            let pm2_pos = b.xor(&pm2, &pm2_neg);
            let bit0 = b.xor(&pm1_pos, &pm2_neg);
            let bit1 = pm2;
            let bit2 = &pm1_neg;

            let out_base = (Self::OUT_WORD_START + j) * 128;
            let c0 = b.xor(&bit0, &vec![out_base]);
            b.zero(c0);
            let c1 = b.xor(&bit1, &vec![out_base + 1]);
            b.zero(c1);
            let c2 = b.xor(bit2, &vec![out_base + 2]);
            b.zero(c2);
            for bit in 3..6 {
                b.gates[out_base + bit] = Gate::Linear(vec![]);
            }
            for bit in 6..64 {
                let c = b.xor(&neg, &vec![out_base + bit]);
                b.zero(c);
            }
            for bit in 64..128 {
                b.gates[out_base + bit] = Gate::Linear(vec![]);
            }

            // Packed ternary selector byte `j` (`[pm1_pos, pm1_neg, pm2_pos, pm2_neg, 0, 0, 0, 0]`)
            let sel_base = (Self::SEL_WORD_START + j / 16) * 128 + (j % 16) * 8;
            let s0 = b.xor(&pm1_pos, &vec![sel_base]);
            b.zero(s0);
            let s1 = b.xor(&pm1_neg, &vec![sel_base + 1]);
            b.zero(s1);
            let s2 = b.xor(&pm2_pos, &vec![sel_base + 2]);
            b.zero(s2);
            let s3 = b.xor(&pm2_neg, &vec![sel_base + 3]);
            b.zero(s3);
            for bit in 4..8 {
                b.gates[sel_base + bit] = Gate::Linear(vec![]);
            }
        }

        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(
        &self,
        pos_u64: [u64; 8],
        signs: u64,
        active_mask: u64,
        pm2_mask: u64,
        block_idx: u8,
    ) -> Vec<bool> {
        let (dense, sel) = Self::advice_with_sel(pos_u64, signs, active_mask, pm2_mask, block_idx);
        let mut z = vec![false; self.table.r1cs.k()];
        for chunk in 0..8usize {
            let base = (chunk / 2) * 128 + (chunk % 2) * 64;
            for bit in 0..48 {
                z[base + bit] = (pos_u64[chunk] >> bit) & 1 != 0;
            }
        }
        for bit in 0..48 {
            z[4 * 128 + bit] = (signs >> bit) & 1 != 0;
            z[4 * 128 + 64 + bit] = (active_mask >> bit) & 1 != 0;
            z[5 * 128 + bit] = (pm2_mask >> bit) & 1 != 0;
        }
        z[5 * 128 + 64] = (block_idx & 1) != 0;
        z[5 * 128 + 65] = ((block_idx >> 1) & 1) != 0;
        for j in 0..64 {
            let base = (Self::OUT_WORD_START + j) * 128;
            for bit in 0..64 {
                z[base + bit] = (dense[j] >> bit) & 1 != 0;
            }
        }
        for w in 0..4 {
            let base = (Self::SEL_WORD_START + w) * 128;
            for bit in 0..64 {
                z[base + bit] = (sel[w].lo >> bit) & 1 != 0;
                z[base + 64 + bit] = (sel[w].hi >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for SparseToDense64Table {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 13. F128TowerMulTable: General GF(2^128) FMA `out = a * b + c`
//     Field: GF(2^128) = F_2[x] / (x^128 + x^7 + x^2 + x + 1) (matching both
//     `flock_field::F128` and `fluxe-keccak-gkr::F`; lo = x^0..63, hi = x^64..127).
//     Uses 7-level recursive Karatsuba over F_2[x] (3^7 = 2,187 AND gates) +
//     linear reduction mod (x^128 + x^7 + x^2 + x + 1).
//     Reusable for Keccak-GKR, 3-chunk lift parity folding, and future Ligerito IVC.
// ============================================================================

pub struct F128TowerMulTable {
    pub table: BooleanTable,
    pub program: GateProgram,
    pub out_word: usize,
}

impl F128TowerMulTable {
    pub const INITIAL_BITS: usize = 3 * 128;

    pub fn io_schema(&self) -> Vec<IoWord> {
        vec![
            IoWord::input(0),            // a in GF(2^128)
            IoWord::input(1),            // b in GF(2^128)
            IoWord::input(2),            // c in GF(2^128) (0 for pure mul)
            IoWord::output(self.out_word), // out = a * b + c in GF(2^128)
        ]
    }

    #[inline(always)]
    pub fn eval_native(a: F128, b: F128, c: F128) -> F128 {
        a * b + c
    }

    fn xor_poly_into(b: &mut BooleanBuilder, dst: &mut [Expr], src: &[Expr], mat_thresh: usize) {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            if !s.is_empty() {
                let mut v = b.xor(d, s);
                if v.len() > mat_thresh {
                    v = b.push(Gate::Linear(v));
                }
                *d = v;
            }
        }
    }

    /// Recursive Karatsuba carry-less polynomial product over F_2[x].
    /// For `n = 128`, emits exactly `3^7 = 2,187` `Gate::Product` gates.
    fn karatsuba_gf2(b: &mut BooleanBuilder, x: &[Expr], y: &[Expr]) -> Vec<Expr> {
        let n = x.len();
        debug_assert_eq!(n, y.len());
        debug_assert!(n.is_power_of_two());
        if n == 1 {
            return vec![b.and(&x[0], &y[0])];
        }
        let h = n / 2;
        let x_lo = &x[..h];
        let x_hi = &x[h..];
        let y_lo = &y[..h];
        let y_hi = &y[h..];

        // Keep input XOR sums bounded so max_expr_len stays well below u8::MAX (ProgramTape::Compact).
        let x_sum: Vec<Expr> = (0..h)
            .map(|i| {
                let s = b.xor(&x_lo[i], &x_hi[i]);
                if s.len() > 24 {
                    b.push(Gate::Linear(s))
                } else {
                    s
                }
            })
            .collect();
        let y_sum: Vec<Expr> = (0..h)
            .map(|i| {
                let s = b.xor(&y_lo[i], &y_hi[i]);
                if s.len() > 24 {
                    b.push(Gate::Linear(s))
                } else {
                    s
                }
            })
            .collect();

        let p0 = Self::karatsuba_gf2(b, x_lo, y_lo);
        let p2 = Self::karatsuba_gf2(b, x_hi, y_hi);
        let pm = Self::karatsuba_gf2(b, &x_sum, &y_sum);

        let mut out = vec![Vec::new(); 2 * n - 1];
        for (i, e) in p0.iter().enumerate() {
            out[i] = e.clone();
        }
        Self::xor_poly_into(b, &mut out[n..], &p2, 48);
        // mid = pm ^ p0 ^ p2 placed at offset h
        for i in 0..pm.len() {
            let t0 = b.xor(&pm[i], &p0[i]);
            let t1 = b.xor(&t0, &p2[i]);
            let mut cur = b.xor(&out[h + i], &t1);
            if cur.len() > 48 {
                cur = b.push(Gate::Linear(cur));
            }
            out[h + i] = cur;
        }
        out
    }

    pub fn builder() -> (BooleanBuilder, usize) {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let a: Vec<Expr> = (0..128).map(|bit| vec![bit]).collect();
        let bb: Vec<Expr> = (0..128).map(|bit| vec![128 + bit]).collect();
        let c: Vec<Expr> = (0..128).map(|bit| vec![256 + bit]).collect();

        let mut prod = Self::karatsuba_gf2(&mut b, &a, &bb);
        debug_assert_eq!(prod.len(), 255);

        // Reduce degree 254..128 modulo x^128 + x^7 + x^2 + x + 1 in one descending pass.
        for term in (128..255).rev() {
            let hi = std::mem::take(&mut prod[term]);
            if hi.is_empty() {
                continue;
            }
            for tap in [0usize, 1, 2, 7] {
                let target = term - 128 + tap;
                let mut v = b.xor(&prod[target], &hi);
                if v.len() > 64 {
                    v = b.push(Gate::Linear(v));
                }
                prod[target] = v;
            }
        }

        let mut out_exprs = Vec::with_capacity(128);
        for bit in 0..128 {
            let mut v = b.xor(&prod[bit], &c[bit]);
            if v.len() > 120 {
                v = b.push(Gate::Linear(v));
            }
            out_exprs.push(v);
        }

        while b.gates.len() % 128 != 0 {
            b.push(Gate::Linear(vec![]));
        }
        let out_word = b.gates.len() / 128;
        for expr in out_exprs {
            b.push(Gate::Linear(expr));
        }
        (b, out_word)
    }

    pub fn new() -> Self {
        let (builder, out_word) = Self::builder();
        let table = builder.finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self {
            table,
            program,
            out_word,
        }
    }

    pub fn witness(&self, a: F128, b: F128, c: F128) -> Vec<bool> {
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (a.lo >> bit) & 1 != 0;
            z[64 + bit] = (a.hi >> bit) & 1 != 0;
            z[128 + bit] = (b.lo >> bit) & 1 != 0;
            z[192 + bit] = (b.hi >> bit) & 1 != 0;
            z[256 + bit] = (c.lo >> bit) & 1 != 0;
            z[320 + bit] = (c.hi >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for F128TowerMulTable {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 14. F128LiftEvalTable: Packed-wire 3-chunk binary-to-prime polynomial lift
//     Computes `out = sum_{b=0}^{127} bit_b(e) * xi^b (mod p)` in F_{p^2}
//     directly on a single packed F128 wire `e` (canonical polynomial basis X^b)
//     without ever unpacking bits into separate F128 wires.
// ============================================================================

pub struct F128LiftEvalTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl F128LiftEvalTable {
    pub const XI_POW_START: usize = 1;
    pub const OUT_WORD: usize = 129;
    pub const NUM_IO_WORDS: usize = 130;
    pub const Q_BITS_PER_COORD: usize = 7; // sum of 128 canonical Fp64s < 128*p => q in [0, 127]
    pub const QUOTIENT_BIT: usize = Self::NUM_IO_WORDS * 128;
    pub const INITIAL_BITS: usize = Self::QUOTIENT_BIT + 2 * Self::Q_BITS_PER_COORD;

    pub fn io_schema() -> Vec<IoWord> {
        let mut v = Vec::with_capacity(Self::NUM_IO_WORDS);
        v.push(IoWord::input(0)); // packed F128 wire e = sum_{b=0..127} e_b X^b
        for b in 0..128 {
            v.push(IoWord::input(Self::XI_POW_START + b)); // xi^b in F_{p^2} packed as F128(c0, c1)
        }
        v.push(IoWord::output(Self::OUT_WORD)); // sum_{b=0..127} e_b * xi^b mod p as F128(c0, c1)
        v
    }

    /// Computes exact `(q0, q1, out_c0, out_c1)` for `sum_{b=0}^{127} bit_b(e) * xi_pows[b]`.
    pub fn advice(e: F128, xi_pows: &[[u64; 2]; 128]) -> ([u8; 2], [u64; 2]) {
        let e_u128 = (e.lo as u128) | ((e.hi as u128) << 64);
        let mut s0 = 0u128;
        let mut s1 = 0u128;
        for b in 0..128 {
            if (e_u128 >> b) & 1 != 0 {
                debug_assert!(xi_pows[b][0] < FP64_MODULUS);
                debug_assert!(xi_pows[b][1] < FP64_MODULUS);
                s0 += xi_pows[b][0] as u128;
                s1 += xi_pows[b][1] as u128;
            }
        }
        let (q0_u, r0) = div_rem_fp64(s0);
        let (q1_u, r1) = div_rem_fp64(s1);
        let q0 = q0_u as u8;
        let q1 = q1_u as u8;
        debug_assert!(q0 < 128 && q1 < 128);
        ([q0, q1], [r0, r1])
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let e_bits: Vec<Expr> = (0..128).map(|bit| vec![bit]).collect();

        for coord in 0..2usize {
            let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); 71];
            let q_base = Self::QUOTIENT_BIT + coord * Self::Q_BITS_PER_COORD;
            let q_bits: Vec<Expr> = (0..Self::Q_BITS_PER_COORD)
                .map(|k| vec![q_base + k])
                .collect();

            // Add 59 * q into cols (59 = 2^0 + 2^1 + 2^3 + 2^4 + 2^5).
            for shift in [0usize, 1, 3, 4, 5] {
                for (k, qb) in q_bits.iter().enumerate() {
                    cols[k + shift].push(qb.clone());
                }
            }

            // Accumulate masked xi_pows[bit][coord] in chunks of 8 to keep peak live regs low.
            for (idx, eb) in e_bits.iter().enumerate() {
                let xi_base = (Self::XI_POW_START + idx) * 128 + coord * 64;
                for bit in 0..64 {
                    let xib = vec![xi_base + bit];
                    let m = b.and(eb, &xib);
                    cols[bit].push(m);
                }
                if (idx + 1) % 8 == 0 {
                    b.csa_reduce_columns(&mut cols);
                }
            }
            b.csa_reduce_columns(&mut cols);

            let aa: Vec<Expr> = cols
                .iter()
                .map(|c| c.first().cloned().unwrap_or_default())
                .collect();
            let bb: Vec<Expr> = cols
                .iter()
                .map(|c| c.get(1).cloned().unwrap_or_default())
                .collect();
            let mut sum = b.add_with_carry(&aa, &bb);
            let overflow = sum.pop().unwrap();
            b.zero(overflow);

            // Enforce sum[0..64] == out[coord][0..64] and sum[64..71] == q[0..7].
            let out_base = Self::OUT_WORD * 128 + coord * 64;
            let out_bits: Vec<Expr> = (0..64).map(|bit| vec![out_base + bit]).collect();
            for bit in 0..64 {
                let diff = b.xor(&sum[bit], &out_bits[bit]);
                b.zero(diff);
            }
            for k in 0..Self::Q_BITS_PER_COORD {
                let diff = b.xor(&sum[64 + k], &q_bits[k]);
                b.zero(diff);
            }
            // Enforce canonical out[coord] < FP64_MODULUS.
            b.canonical_fp64(&out_bits);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(&self, e: F128, xi_pows: &[[u64; 2]; 128]) -> Vec<bool> {
        let (q, out) = Self::advice(e, xi_pows);
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..64 {
            z[bit] = (e.lo >> bit) & 1 != 0;
            z[64 + bit] = (e.hi >> bit) & 1 != 0;
        }
        for idx in 0..128 {
            let base = (Self::XI_POW_START + idx) * 128;
            for bit in 0..64 {
                z[base + bit] = (xi_pows[idx][0] >> bit) & 1 != 0;
                z[base + 64 + bit] = (xi_pows[idx][1] >> bit) & 1 != 0;
            }
        }
        let out_base = Self::OUT_WORD * 128;
        for bit in 0..64 {
            z[out_base + bit] = (out[0] >> bit) & 1 != 0;
            z[out_base + 64 + bit] = (out[1] >> bit) & 1 != 0;
        }
        for coord in 0..2 {
            let q_base = Self::QUOTIENT_BIT + coord * Self::Q_BITS_PER_COORD;
            for k in 0..Self::Q_BITS_PER_COORD {
                z[q_base + k] = (q[coord] >> k) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for F128LiftEvalTable {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 15. LiftCoeffCheck32Table: Canonical `< p` range check on 32 integer lift
//     coefficients `c'_j` + exact LSB parity bit packing into `lsb32` (F128).
//     12 rows check all 382 lift coefficients; 11 `F128TowerMul` Horner steps
//     in X^32 recover `(C' mod 2) mod (x^128 + x^7 + x^2 + x + 1) == v_h`.
// ============================================================================

pub struct LiftCoeffCheck32Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl LiftCoeffCheck32Table {
    pub const NUM_COEFFS: usize = 32;
    pub const OUT_WORD: usize = 32;
    pub const INITIAL_BITS: usize = (Self::NUM_COEFFS + 1) * 128;

    pub fn io_schema() -> Vec<IoWord> {
        let mut v = Vec::with_capacity(Self::NUM_COEFFS + 1);
        for j in 0..Self::NUM_COEFFS {
            v.push(IoWord::input(j));
        }
        v.push(IoWord::output(Self::OUT_WORD));
        v
    }

    #[inline(always)]
    pub fn pack_lsbs(coeffs: &[u64; Self::NUM_COEFFS]) -> F128 {
        let mut lo = 0u64;
        for (j, &c) in coeffs.iter().enumerate() {
            lo |= (c & 1) << j;
        }
        F128::new(lo, 0)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        for j in 0..Self::NUM_COEFFS {
            let base = j * 128;
            // High 64 bits of each F128(c_j, 0) wire must be zero.
            for bit in 64..128 {
                b.gates[base + bit] = Gate::Linear(vec![]);
            }
            let c_bits: Vec<Expr> = (0..64).map(|bit| vec![base + bit]).collect();
            // Enforce strict canonical range check c_j < FP64_MODULUS.
            b.canonical_fp64(&c_bits);
            // Output bit j = c_j & 1.
            b.gates[Self::OUT_WORD * 128 + j] = Gate::Linear(vec![base]);
        }
        for bit in Self::NUM_COEFFS..128 {
            b.gates[Self::OUT_WORD * 128 + bit] = Gate::Linear(vec![]);
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(&self, coeffs: &[u64; Self::NUM_COEFFS]) -> Vec<bool> {
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &c) in coeffs.iter().enumerate() {
            let base = j * 128;
            for bit in 0..64 {
                z[base + bit] = (c >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for LiftCoeffCheck32Table {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 16. FastBoolTernary64Table: 64-address x 4-channel signed ternary dot product
//     mod p = 2^64 - 59 directly on 4 F128 selector words (one 64-byte BLAKE3
//     XOF output block of `akita-bit-test` `Sampler::Blake3`).
//
//     Byte j in 0..64 holds 4 two-bit pairs (p_c, n_c) for channel c in 0..4,
//     encoding s_{c,j} = p_c - n_c in {-1, 0, +1}.
//     Computes for each channel c in 0..4:
//       acc_out[c] = (acc_in[c] + sum_{j=0}^{63} s_{c,j} * w[j]) mod p
//     with strict canonical `< p` range checks on all 4 outputs.
//     Compiles strictly to `ProgramTape::Compact` (CPU + Blackwell CUDA GPU).
// ============================================================================

pub struct FastBoolTernary64Table {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl FastBoolTernary64Table {
    pub const SEL_START: usize = 0; // 4 F128 words (64 selector bytes)
    pub const WEIGHTS_START: usize = 4; // 32 F128 words (64 u64 weights packed 2 per F128)
    pub const ACC_IN_START: usize = 36; // 2 F128 words (4 u64 accumulators packed 2 per F128)
    pub const ACC_OUT_START: usize = 38; // 2 F128 words (4 u64 canonical outputs packed 2 per F128)
    pub const NUM_IO_WORDS: usize = 40;
    pub const Q_BIAS: i128 = 65; // signed quotient q in [-65, +65] => q_u = q + 65 in [0, 130]
    pub const Q_BITS_PER_CHAN: usize = 8;
    pub const QUOTIENT_BIT: usize = Self::NUM_IO_WORDS * 128; // 5120
    pub const INITIAL_BITS: usize = Self::QUOTIENT_BIT + 4 * Self::Q_BITS_PER_CHAN; // 5152

    pub fn io_schema() -> Vec<IoWord> {
        let mut v = Vec::with_capacity(Self::NUM_IO_WORDS);
        for w in 0..Self::ACC_OUT_START {
            v.push(IoWord::input(w));
        }
        v.push(IoWord::output(Self::ACC_OUT_START));
        v.push(IoWord::output(Self::ACC_OUT_START + 1));
        v
    }

    #[inline]
    pub fn unpack_sel_bytes(sel: &[F128; 4]) -> [u8; 64] {
        let mut bytes = [0u8; 64];
        for (i, w) in sel.iter().enumerate() {
            bytes[i * 16..i * 16 + 8].copy_from_slice(&w.lo.to_le_bytes());
            bytes[i * 16 + 8..i * 16 + 16].copy_from_slice(&w.hi.to_le_bytes());
        }
        bytes
    }

    /// Computes exact `(q_u[0..4], acc_out[0..4])` for all 4 channels.
    #[inline]
    pub fn advice(sel: &[F128; 4], weights: &[u64; 64], acc_in: &[u64; 4]) -> ([u8; 4], [u64; 4]) {
        let bytes = Self::unpack_sel_bytes(sel);
        const BIAS_P: u128 = (FastBoolTernary64Table::Q_BIAS as u128) * (FP64_MODULUS as u128);
        let mut pos = [0u128; 4];
        let mut neg = [0u128; 4];
        for j in 0..64usize {
            let b = bytes[j];
            if b == 0 {
                continue;
            }
            let w = weights[j];
            let p0 = u64::from(b & 1);
            let n0 = u64::from((b >> 1) & 1);
            let p1 = u64::from((b >> 2) & 1);
            let n1 = u64::from((b >> 3) & 1);
            let p2 = u64::from((b >> 4) & 1);
            let n2 = u64::from((b >> 5) & 1);
            let p3 = u64::from((b >> 6) & 1);
            let n3 = u64::from((b >> 7) & 1);
            pos[0] += u128::from(w & 0u64.wrapping_sub(p0));
            neg[0] += u128::from(w & 0u64.wrapping_sub(n0));
            pos[1] += u128::from(w & 0u64.wrapping_sub(p1));
            neg[1] += u128::from(w & 0u64.wrapping_sub(n1));
            pos[2] += u128::from(w & 0u64.wrapping_sub(p2));
            neg[2] += u128::from(w & 0u64.wrapping_sub(n2));
            pos[3] += u128::from(w & 0u64.wrapping_sub(p3));
            neg[3] += u128::from(w & 0u64.wrapping_sub(n3));
        }
        let mut q_u = [0u8; 4];
        let mut out = [0u64; 4];
        for c in 0..4usize {
            let shifted = (acc_in[c] as u128) + BIAS_P + pos[c] - neg[c];
            let (q, r) = div_rem_fp64(shifted);
            debug_assert!(q <= (2 * Self::Q_BIAS) as u128);
            q_u[c] = q as u8;
            out[c] = r;
        }
        (q_u, out)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();
        // Exact unsigned RHS target = 255 * 2^64 + 65 * 59 = (0xFF << 64) | 3835
        let rhs_lo: u64 = (Self::Q_BIAS as u64) * 59; // 3835
        let rhs_hi: u64 = 255; // bits 64..72 all 1, bit 72 = 0

        for c in 0..4usize {
            let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); 73];

            let acc_in_base = (Self::ACC_IN_START + c / 2) * 128 + (c % 2) * 64;
            let acc_out_base = (Self::ACC_OUT_START + c / 2) * 128 + (c % 2) * 64;
            let q_base = Self::QUOTIENT_BIT + c * Self::Q_BITS_PER_CHAN;

            let acc_out_bits: Vec<Expr> = (0..64).map(|bit| vec![acc_out_base + bit]).collect();
            b.canonical_fp64(&acc_out_bits);

            // acc_in + (~acc_out) + 1
            for bit in 0..64 {
                cols[bit].push(vec![acc_in_base + bit]);
                cols[bit].push(b.xor(&acc_out_bits[bit], &one));
            }
            cols[0].push(one.clone());

            // 59 * q_u + 2^64 * (~q_u)  (where ~q_u = 255 - q_u)
            let q_bits: Vec<Expr> = (0..Self::Q_BITS_PER_CHAN)
                .map(|k| vec![q_base + k])
                .collect();
            for shift in [0usize, 1, 3, 4, 5] {
                for (k, qb) in q_bits.iter().enumerate() {
                    cols[k + shift].push(qb.clone());
                }
            }
            for (k, qb) in q_bits.iter().enumerate() {
                cols[64 + k].push(b.xor(qb, &one));
            }

            // 64 signed ternary terms:
            //   en_j = p_j ^ n_j;  neg_j = en_j & n_j
            //   term_j[bit] = (w_j[bit] & en_j) ^ neg_j
            //   cols[0] += neg_j;  cols[64] += !neg_j
            for j in 0..64usize {
                let byte_bit = (Self::SEL_START + j / 16) * 128 + (j % 16) * 8;
                let p_bit = vec![byte_bit + 2 * c];
                let n_bit = vec![byte_bit + 2 * c + 1];
                let en = b.xor(&p_bit, &n_bit);
                let neg = b.and(&en, &n_bit);
                let not_neg = b.xor(&neg, &one);

                cols[0].push(neg.clone());
                cols[64].push(not_neg);

                let w_base = (Self::WEIGHTS_START + j / 2) * 128 + (j % 2) * 64;
                for bit in 0..64 {
                    let wb = vec![w_base + bit];
                    let masked = b.and(&wb, &en);
                    let t = b.xor(&masked, &neg);
                    cols[bit].push(t);
                }
                if (j + 1) % 4 == 0 {
                    csa_reduce_columns_fifo(&mut b, &mut cols);
                }
            }
            csa_reduce_columns_fifo(&mut b, &mut cols);

            let aa: Vec<Expr> = cols
                .iter()
                .map(|col| col.first().cloned().unwrap_or_default())
                .collect();
            let bb: Vec<Expr> = cols
                .iter()
                .map(|col| col.get(1).cloned().unwrap_or_default())
                .collect();
            let sum = b.add_with_carry(&aa, &bb);
            b.zero(sum[73].clone());
            for bit in 0..73usize {
                let target_bit = if bit < 64 {
                    ((rhs_lo >> bit) & 1) != 0
                } else {
                    ((rhs_hi >> (bit - 64)) & 1) != 0
                };
                if target_bit {
                    let diff = b.xor(&sum[bit], &one);
                    b.zero(diff);
                } else {
                    b.zero(sum[bit].clone());
                }
            }
        }
        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(&self, sel: &[F128; 4], weights: &[u64; 64], acc_in: &[u64; 4]) -> Vec<bool> {
        let (q_u, out) = Self::advice(sel, weights, acc_in);
        let mut z = vec![false; self.table.r1cs.k()];
        for (i, w) in sel.iter().enumerate() {
            let base = (Self::SEL_START + i) * 128;
            for bit in 0..64 {
                z[base + bit] = (w.lo >> bit) & 1 != 0;
                z[base + 64 + bit] = (w.hi >> bit) & 1 != 0;
            }
        }
        for j in 0..64usize {
            let base = (Self::WEIGHTS_START + j / 2) * 128 + (j % 2) * 64;
            for bit in 0..64 {
                z[base + bit] = (weights[j] >> bit) & 1 != 0;
            }
        }
        for c in 0..4usize {
            let in_base = (Self::ACC_IN_START + c / 2) * 128 + (c % 2) * 64;
            let out_base = (Self::ACC_OUT_START + c / 2) * 128 + (c % 2) * 64;
            let q_base = Self::QUOTIENT_BIT + c * Self::Q_BITS_PER_CHAN;
            for bit in 0..64 {
                z[in_base + bit] = (acc_in[c] >> bit) & 1 != 0;
                z[out_base + bit] = (out[c] >> bit) & 1 != 0;
            }
            for k in 0..Self::Q_BITS_PER_CHAN {
                z[q_base + k] = (q_u[c] >> k) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for FastBoolTernary64Table {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 17. FactLookup256Table: 256-entry constant ROM `x -> (x! mod p, ((x-1)!)^{-1} mod p)`
// ============================================================================
//
// Input:  IoWord::input(0) = x (canonical `< 256`; bits 8..128 constrained to 0).
// Output: IoWord::output(out_word)     = x! mod (2^64 - 59)  (lo64, hi64 = 0)
//         IoWord::output(out_word + 1) = if x == 0 { 0 } else { ((x-1)!)^{-1} mod (2^64 - 59) }
//
// Enables O(1) binomial evaluation `C(p, k) = fact(p) * inv_fact_shifted(p - (k-1)) * inv(k!)`
// for any strictly increasing sequence `p_0 < p_1 < ...` (`p_i >= i`), cutting Akita Stage-1
// colex decoding from O(a^2) to O(a) (~72M fewer dense words at N=65,536).
pub struct FactLookup256Table {
    pub table: BooleanTable,
    pub program: GateProgram,
    pub out_word: usize,
}

impl FactLookup256Table {
    pub const INITIAL_BITS: usize = 128;

    pub fn fact_tables() -> ([u64; 256], [u64; 256]) {
        let mut fact = [0u64; 256];
        let mut inv_shifted = [0u64; 256];
        fact[0] = 1;
        for i in 1..256 {
            fact[i] = fp64_mul(fact[i - 1], i as u64);
        }
        // Modular inverse via Fermat's little theorem: a^{p-2} mod p.
        let fp64_inv = |mut base: u64| -> u64 {
            let mut exp = FP64_MODULUS - 2;
            let mut acc = 1u64;
            while exp > 0 {
                if exp & 1 == 1 {
                    acc = fp64_mul(acc, base);
                }
                base = fp64_mul(base, base);
                exp >>= 1;
            }
            acc
        };
        inv_shifted[0] = 0; // x == 0 => p_i == i => C(p_i, i+1) == 0
        for x in 1..256 {
            inv_shifted[x] = fp64_inv(fact[x - 1]);
        }
        (fact, inv_shifted)
    }

    pub fn eval(x: u8) -> (u64, u64) {
        static TABLES: std::sync::OnceLock<([u64; 256], [u64; 256])> = std::sync::OnceLock::new();
        let (f, inv) = TABLES.get_or_init(Self::fact_tables);
        (f[x as usize], inv[x as usize])
    }

    pub fn io_schema(&self) -> Vec<IoWord> {
        vec![
            IoWord::input(0),
            IoWord::output(self.out_word),
            IoWord::output(self.out_word + 1),
        ]
    }

    pub fn builder() -> (BooleanBuilder, usize) {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        // Constrain input x < 256 (bits 8..128 must be 0).
        for bit in 8..128 {
            b.gates[bit] = Gate::Linear(vec![]);
        }
        let one = b.one();

        let decode2 = |b: &mut BooleanBuilder, a: usize, c: usize| -> [Expr; 4] {
            let ea = vec![a];
            let ec = vec![c];
            let p11 = b.and(&ea, &ec);
            let p01 = b.xor(&ea, &p11);
            let p10 = b.xor(&ec, &p11);
            let t0 = b.xor(&ea, &ec);
            let t1 = b.xor(&t0, &p11);
            let p00 = b.xor(&one, &t1);
            [p00, p01, p10, p11]
        };
        let decode4 = |b: &mut BooleanBuilder, base: usize| -> [Expr; 16] {
            let p = decode2(b, base, base + 1);
            let q = decode2(b, base + 2, base + 3);
            std::array::from_fn(|idx| b.and(&p[idx & 3], &q[idx >> 2]))
        };

        let lo16 = decode4(&mut b, 0);
        let hi16 = decode4(&mut b, 4);
        let mut oh_idx = [0usize; 256];
        for h in 0..16 {
            for l in 0..16 {
                let g = b.and(&hi16[h], &lo16[l]);
                debug_assert_eq!(g.len(), 1);
                oh_idx[h * 16 + l] = g[0];
            }
        }

        while b.gates.len() % 128 != 0 {
            b.push(Gate::Linear(vec![]));
        }
        let out_word = b.gates.len() / 128;

        let (fact_tbl, inv_tbl) = Self::fact_tables();
        for tbl in [&fact_tbl, &inv_tbl] {
            for bit in 0..64 {
                let terms: Vec<usize> = (0..256)
                    .filter(|&v| ((tbl[v] >> bit) & 1) != 0)
                    .map(|v| oh_idx[v])
                    .collect();
                b.push(Gate::Linear(terms));
            }
            for _ in 64..128 {
                b.push(Gate::Linear(vec![]));
            }
        }
        (b, out_word)
    }

    pub fn new() -> Self {
        let (builder, out_word) = Self::builder();
        let table = builder.finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self {
            table,
            program,
            out_word,
        }
    }

    pub fn witness(&self, x: u8) -> Vec<bool> {
        let mut z = vec![false; self.table.r1cs.k()];
        for bit in 0..8 {
            z[bit] = ((x >> bit) & 1) != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for FactLookup256Table {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 19. Small Prime-Power CRT Fused (c0, c1) SlotDot Pipeline:
//     - `Fp64SmallCrtChunkTable`: converts 32 canonical Fp64 weights -> 32 odd CRT words +
//       4 mod-2^16 words + Winograd self-bias (bx_odd, bx_pow2).
//     - `Fp64Ext2SlotDotTable`: fused (c0, c1) x 4 public columns x M=32 (256 MACs/row)
//       accumulating directly in CRT form across up to 8 chunks (L_flush = 256).
//     - `Fp64CrtReduceTable`: reduces 8 CRT accumulators + 8 canonical Fp64 prev accumulators
//       into 8 canonical Fp64 next accumulators (mod p) with exact integer soundness M_crt > 2^136.
// ---------------------------------------------------------------------------

pub const SMALL_CRT_POW2_BITS: usize = 16;
pub const SMALL_CRT_NUM_ODD: usize = 22;
pub const SMALL_CRT_M: usize = 32;
pub const SMALL_CRT_L_FLUSH: usize = 256; // 8 chunks of 32
pub const SMALL_CRT_CHUNKS_PER_FLUSH: usize = SMALL_CRT_L_FLUSH / SMALL_CRT_M; // 8
pub const SMALL_CRT_Q_BITS: usize = 72; // max LHS = (p-1) + 256*(p-1)^2 < 256*p^2 < 2^72 * p < 2^136 < M_crt
pub const SMALL_CRT_TOTAL_ODD_BITS: usize = 127;

/// 22 pairwise-coprime odd prime powers (`sum_bits = 127 <= 128`) whose product with `2^16`
/// exceeds `2^{136.028} > 2^{136} > (p - 1) + 256*(p - 1)^2` and `(2^72 - 1)*p + (p - 1)`.
pub const SMALL_CRT_ODD_MODS: [u16; SMALL_CRT_NUM_ODD] = [
    7, 11, 13, 19, 23, 25, 27, 29, 31, 41, 43, 47, 53, 59, 61, 97, 101, 107, 109, 113, 127, 197,
];
pub const SMALL_CRT_ODD_BITS: [usize; SMALL_CRT_NUM_ODD] = [
    3, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8,
];
pub const SMALL_CRT_ODD_OFFS: [usize; SMALL_CRT_NUM_ODD] = [
    0, 3, 7, 11, 16, 21, 26, 31, 36, 41, 47, 53, 59, 65, 71, 77, 84, 91, 98, 105, 112, 119,
];

macro_rules! for_each_small_crt_odd_mod {
    ($cb:ident) => {
        $cb!(0, 7, 3, 0);
        $cb!(1, 11, 4, 3);
        $cb!(2, 13, 4, 7);
        $cb!(3, 19, 5, 11);
        $cb!(4, 23, 5, 16);
        $cb!(5, 25, 5, 21);
        $cb!(6, 27, 5, 26);
        $cb!(7, 29, 5, 31);
        $cb!(8, 31, 5, 36);
        $cb!(9, 41, 6, 41);
        $cb!(10, 43, 6, 47);
        $cb!(11, 47, 6, 53);
        $cb!(12, 53, 6, 59);
        $cb!(13, 59, 6, 65);
        $cb!(14, 61, 6, 71);
        $cb!(15, 97, 7, 77);
        $cb!(16, 101, 7, 84);
        $cb!(17, 107, 7, 91);
        $cb!(18, 109, 7, 98);
        $cb!(19, 113, 7, 105);
        $cb!(20, 127, 7, 112);
        $cb!(21, 197, 8, 119);
    };
}

#[inline(always)]
pub fn small_crt_pack_odd_u64(x: u64) -> u128 {
    let mut packed = 0u128;
    macro_rules! step {
        ($idx:expr, $m:expr, $bits:expr, $off:expr) => {{
            const M: u64 = $m;
            packed |= ((x % M) as u128) << $off;
        }};
    }
    for_each_small_crt_odd_mod!(step);
    packed
}

/// Fast zero-division packing of `(hi64 * 2^128 + lo128) mod m_i` across all 22 odd prime-power moduli.
#[inline(always)]
pub fn small_crt_pack_odd_u192(hi: u64, lo: u128) -> u128 {
    let mid = (lo >> 64) as u64;
    let bot = lo as u64;
    let mut packed = 0u128;
    macro_rules! step {
        ($idx:expr, $m:expr, $bits:expr, $off:expr) => {{
            const M: u64 = $m;
            const P64: u64 = ((1u128 << 64) % (M as u128)) as u64;
            const P128: u64 = (((P64 as u128) * (P64 as u128)) % (M as u128)) as u64;
            let r = ((hi % M) * P128 + (mid % M) * P64 + (bot % M)) % M;
            packed |= (r as u128) << $off;
        }};
    }
    for_each_small_crt_odd_mod!(step);
    packed
}

#[inline(always)]
pub fn small_crt_pack_odd_residues(res: &[u16; SMALL_CRT_NUM_ODD]) -> u128 {
    let mut packed = 0u128;
    for i in 0..SMALL_CRT_NUM_ODD {
        packed |= (res[i] as u128) << SMALL_CRT_ODD_OFFS[i];
    }
    packed
}

#[inline(always)]
pub fn small_crt_unpack_odd(packed: u128) -> [u16; SMALL_CRT_NUM_ODD] {
    let mut out = [0u16; SMALL_CRT_NUM_ODD];
    for i in 0..SMALL_CRT_NUM_ODD {
        let mask = (1u128 << SMALL_CRT_ODD_BITS[i]) - 1;
        out[i] = ((packed >> SMALL_CRT_ODD_OFFS[i]) & mask) as u16;
    }
    out
}

#[inline(always)]
pub fn small_crt_pack_8x16(v: [u16; 8]) -> u128 {
    let mut out = 0u128;
    for (i, &x) in v.iter().enumerate() {
        out |= (x as u128) << (i * 16);
    }
    out
}

#[inline(always)]
pub fn small_crt_unpack_8x16(w: u128) -> [u16; 8] {
    std::array::from_fn(|i| ((w >> (i * 16)) & 0xFFFF) as u16)
}

#[inline]
pub fn small_crt_chunk_bias_from_packed(
    packed_odd: &[u128; SMALL_CRT_M],
    vals: &[u64; SMALL_CRT_M],
) -> (u128, u16) {
    let mut packed = 0u128;
    macro_rules! step {
        ($idx:expr, $m:expr, $bits:expr, $off:expr) => {{
            const M: u32 = $m;
            const OFF: usize = $off;
            const MASK: u128 = (1u128 << $bits) - 1;
            let mut acc = 0u32;
            for k in 0..(SMALL_CRT_M / 2) {
                let a = ((packed_odd[2 * k] >> OFF) & MASK) as u32;
                let b = ((packed_odd[2 * k + 1] >> OFF) & MASK) as u32;
                acc += a * b;
            }
            packed |= ((acc % M) as u128) << OFF;
        }};
    }
    for_each_small_crt_odd_mod!(step);
    let mut bx_pow2 = 0u16;
    for k in 0..(SMALL_CRT_M / 2) {
        bx_pow2 = bx_pow2.wrapping_add((vals[2 * k] as u16).wrapping_mul(vals[2 * k + 1] as u16));
    }
    (packed, bx_pow2)
}

#[inline]
pub fn small_crt_chunk_bias(vals: &[u64; SMALL_CRT_M]) -> (u128, u16) {
    let packed_odd: [u128; SMALL_CRT_M] = std::array::from_fn(|j| small_crt_pack_odd_u64(vals[j]));
    small_crt_chunk_bias_from_packed(&packed_odd, vals)
}

/// Exact unsigned division of 192-bit `hi64 * 2^128 + lo128` by `FP64_MODULUS = 2^64 - 59`.
/// Returns `(q: u128, rem: u64)` where `q * p + rem == hi64 * 2^128 + lo128` and `rem < p`.
#[inline(always)]
pub fn div_rem_fp64_u192(hi64: u64, lo128: u128) -> (u128, u64) {
    let mid = (lo128 >> 64) as u64;
    let lo = lo128 as u64;
    let top = ((hi64 as u128) << 64) | (mid as u128);
    let (q_top, r_top) = div_rem_fp64(top);
    let bot = ((r_top as u128) << 64) | (lo as u128);
    let (q_bot, rem) = div_rem_fp64(bot);
    ((q_top << 64) | q_bot, rem)
}

/// Accumulate `acc_u192 += a * b` where `acc_u192 = (hi64, lo128)`.
#[inline(always)]
pub fn add_u192(acc: &mut (u64, u128), addend: u128) {
    let (new_lo, carry) = acc.1.overflowing_add(addend);
    acc.1 = new_lo;
    acc.0 = acc.0.wrapping_add(u64::from(carry));
}

fn csa_reduce_columns_fifo(b: &mut BooleanBuilder, cols: &mut [Vec<Expr>]) {
    let width = cols.len();
    for i in 0..width {
        let mut head = 0usize;
        while cols[i].len() - head > 2 {
            let x = std::mem::take(&mut cols[i][head]);
            let y = std::mem::take(&mut cols[i][head + 1]);
            let z = std::mem::take(&mut cols[i][head + 2]);
            head += 3;
            let xy = b.xor(&x, &y);
            let mut s = b.xor(&xy, &z);
            if s.len() > 24 {
                s = b.push(Gate::Linear(s));
            }
            cols[i].push(s);
            let carry = b.majority(&x, &y, &z);
            if i + 1 < width {
                cols[i + 1].push(carry);
            } else {
                b.zero(carry);
            }
        }
        if head > 0 {
            cols[i].drain(0..head);
        }
    }
}

fn csa_reduce_columns_trunc_fifo(b: &mut BooleanBuilder, cols: &mut [Vec<Expr>]) {
    let width = cols.len();
    for i in 0..width {
        let mut head = 0usize;
        while cols[i].len() - head > 2 {
            let x = std::mem::take(&mut cols[i][head]);
            let y = std::mem::take(&mut cols[i][head + 1]);
            let z = std::mem::take(&mut cols[i][head + 2]);
            head += 3;
            let xy = b.xor(&x, &y);
            let mut s = b.xor(&xy, &z);
            if s.len() > 24 {
                s = b.push(Gate::Linear(s));
            }
            cols[i].push(s);
            if i + 1 < width {
                let carry = b.majority(&x, &y, &z);
                cols[i + 1].push(carry);
            }
        }
        if head > 0 {
            cols[i].drain(0..head);
        }
    }
}

/// Constrains unsigned integer sum of `cols` (width `w <= 64`) to equal `target` with zero overflow.
fn constrain_csa_eq_const(b: &mut BooleanBuilder, cols: &mut [Vec<Expr>], target: u64) {
    let w = cols.len();
    debug_assert!(w <= 64);
    csa_reduce_columns_fifo(b, cols);
    let s0: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
    let s1: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
    let sum = b.add_with_carry(&s0, &s1);
    b.zero(sum[w].clone());
    let one = b.one();
    for bit in 0..w {
        if (target >> bit) & 1 == 1 {
            let d = b.xor(&sum[bit], &one);
            b.zero(d);
        } else {
            b.zero(sum[bit].clone());
        }
    }
}

/// Constrains unsigned `cols` sum mod `2^w` to equal `0` (used for `mod 2^16`).
fn constrain_csa_trunc_zero(b: &mut BooleanBuilder, cols: &mut [Vec<Expr>]) {
    csa_reduce_columns_trunc_fifo(b, cols);
    let s0: Vec<Expr> = cols.iter().map(|c| c.first().cloned().unwrap_or_default()).collect();
    let s1: Vec<Expr> = cols.iter().map(|c| c.get(1).cloned().unwrap_or_default()).collect();
    let sum = b.add_trunc(&s0, &s1);
    for bit in sum {
        b.zero(bit);
    }
}

/// Pushes `(1 - bit)` at every position `pos` where `q * m` has a bit, returning `sum 2^pos = (2^q.len() - 1) * m`.
fn push_negated_mul_const(
    b: &mut BooleanBuilder,
    cols: &mut [Vec<Expr>],
    q: &[Expr],
    m: u64,
    one: &Expr,
) -> u64 {
    let mut c_rhs = 0u64;
    for s in 0..16usize {
        if (m >> s) & 1 == 1 {
            for (j, qj) in q.iter().enumerate() {
                cols[s + j].push(b.xor(qj, one));
                c_rhs += 1u64 << (s + j);
            }
        }
    }
    c_rhs
}

/// Pushes `(1 - bits[j])` at position `j`, returning `2^bits.len() - 1`.
fn push_negated_bits(
    b: &mut BooleanBuilder,
    cols: &mut [Vec<Expr>],
    bits: &[Expr],
    one: &Expr,
) -> u64 {
    for (j, bj) in bits.iter().enumerate() {
        cols[j].push(b.xor(bj, one));
    }
    (1u64 << bits.len()) - 1
}

const fn make_mod_byte_lut<const M: u32, const BYTES: usize>(
    init_w: u32,
    negate: bool,
) -> [[u16; 256]; BYTES] {
    let mut lut = [[0u16; 256]; BYTES];
    let mut w = init_w;
    let mut b = 0usize;
    while b < BYTES {
        let mut weights = [0u16; 8];
        let mut k = 0usize;
        while k < 8 {
            let contrib = if negate {
                if w == 0 { 0 } else { M - w }
            } else {
                w
            };
            weights[k] = contrib as u16;
            let w2 = w << 1;
            w = if w2 >= M { w2 - M } else { w2 };
            k += 1;
        }
        let mut v = 0usize;
        while v < 256 {
            let mut sum = 0u16;
            let mut bit = 0usize;
            while bit < 8 {
                if ((v >> bit) & 1) != 0 {
                    sum += weights[bit];
                }
                bit += 1;
            }
            lut[b][v] = sum;
            v += 1;
        }
        b += 1;
    }
    lut
}

#[inline(always)]
fn eval_u64_byte_lut(x: u64, lut: &[[u16; 256]; 8]) -> u32 {
    let b = x.to_le_bytes();
    u32::from(lut[0][b[0] as usize])
        + u32::from(lut[1][b[1] as usize])
        + u32::from(lut[2][b[2] as usize])
        + u32::from(lut[3][b[3] as usize])
        + u32::from(lut[4][b[4] as usize])
        + u32::from(lut[5][b[5] as usize])
        + u32::from(lut[6][b[6] as usize])
        + u32::from(lut[7][b[7] as usize])
}

#[inline(always)]
fn eval_u72_byte_lut(q: u128, lut: &[[u16; 256]; 9]) -> u32 {
    let b = q.to_le_bytes();
    u32::from(lut[0][b[0] as usize])
        + u32::from(lut[1][b[1] as usize])
        + u32::from(lut[2][b[2] as usize])
        + u32::from(lut[3][b[3] as usize])
        + u32::from(lut[4][b[4] as usize])
        + u32::from(lut[5][b[5] as usize])
        + u32::from(lut[6][b[6] as usize])
        + u32::from(lut[7][b[7] as usize])
        + u32::from(lut[8][b[8] as usize])
}

/// Table 1: `Fp64SmallCrtChunkTable` — converts 32 canonical `Fp64` values `x[0..32]`
/// into 32 packed odd CRT residue words + 4 packed `mod 2^16` words + Winograd self-biases `(bx_odd, bx_pow2)`.
pub struct Fp64SmallCrtChunkTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64SmallCrtChunkTable {
    pub const X_START: usize = 0; // 32 F128 inputs (lo 64 bits = x[j])
    pub const X_CRT_ODD_START: usize = 32; // 32 F128 outputs (127-bit odd CRT residues)
    pub const X_MOD16_START: usize = 64; // 4 F128 outputs (8 x 16-bit packed, Gate::Linear copy of x[j][0..16])
    pub const BX_ODD_WORD: usize = 68; // 1 F128 output (127-bit odd Winograd self-bias)
    pub const BX_POW2_WORD: usize = 69; // 1 F128 output (lo 16 bits = mod 2^16 Winograd self-bias)
    pub const TOTAL_IO_WORDS: usize = 70;

    pub const QX_BITS: usize = 6; // S_{j,i} <= 64*(m_i - 1) => q_x < 64
    pub const QX_BIT_START: usize = Self::TOTAL_IO_WORDS * 128; // 8,960
    pub const QBX_BIT_START: usize = Self::QX_BIT_START + SMALL_CRT_M * SMALL_CRT_NUM_ODD * Self::QX_BITS; // 13,184
    pub const QBX_TOTAL_BITS: usize = SMALL_CRT_TOTAL_ODD_BITS + SMALL_CRT_NUM_ODD * 4; // 127 + 88 = 215
    pub const INITIAL_BITS: usize = Self::QBX_BIT_START + Self::QBX_TOTAL_BITS; // 13,399

    pub fn qbx_bit_offset(mod_idx: usize) -> usize {
        let mut off = Self::QBX_BIT_START;
        for i in 0..mod_idx {
            off += SMALL_CRT_ODD_BITS[i] + 4;
        }
        off
    }

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::X_CRT_ODD_START {
            out.push(IoWord::input(c));
        }
        for c in Self::X_CRT_ODD_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    /// Fast output-only evaluation `(x_crt_odd[32], x_mod16[4], bx_odd, bx_pow2)` without
    /// computing quotient witnesses `(qx, qbx)` — ~30x faster for trace construction.
    #[inline]
    pub fn eval_outputs(x: &[u64; SMALL_CRT_M]) -> ([u128; SMALL_CRT_M], [u128; 4], u128, u16) {
        let x_crt_odd: [u128; SMALL_CRT_M] = std::array::from_fn(|j| small_crt_pack_odd_u64(x[j]));
        let x_mod16: [u128; 4] = std::array::from_fn(|g| {
            let vals: [u16; 8] = std::array::from_fn(|k| x[g * 8 + k] as u16);
            small_crt_pack_8x16(vals)
        });
        let (bx_odd, bx_pow2) = small_crt_chunk_bias_from_packed(&x_crt_odd, x);
        (x_crt_odd, x_mod16, bx_odd, bx_pow2)
    }

    /// Computes exact `(x_crt_odd[32], x_mod16[4], bx_odd, bx_pow2, qx[32][22], qbx[22])`.
    pub fn advice(
        x: &[u64; SMALL_CRT_M],
    ) -> (
        [u128; SMALL_CRT_M],
        [u128; 4],
        u128,
        u16,
        [[u8; SMALL_CRT_NUM_ODD]; SMALL_CRT_M],
        [u16; SMALL_CRT_NUM_ODD],
    ) {
        let mut x_crt_odd = [0u128; SMALL_CRT_M];
        let mut qx = [[0u8; SMALL_CRT_NUM_ODD]; SMALL_CRT_M];
        let mut bx_odd = 0u128;
        let mut qbx = [0u16; SMALL_CRT_NUM_ODD];

        // Modulus-outer loop keeps each 4 KiB byte-LUT 100% L1-resident and replaces
        // 64 unpredictable bit-branches per (x[j], mod) with 8 branchless LUT additions.
        macro_rules! step_mod {
            ($idx:expr, $m:expr, $bits:expr, $off:expr) => {{
                const M: u32 = $m;
                const LUT: [[u16; 256]; 8] = make_mod_byte_lut::<M, 8>(1, false);
                let mut res = [0u32; SMALL_CRT_M];
                for j in 0..SMALL_CRT_M {
                    let s = eval_u64_byte_lut(x[j], &LUT);
                    let q = s / M;
                    let r = s - q * M;
                    debug_assert!(q < 64);
                    qx[j][$idx] = q as u8;
                    res[j] = r;
                    x_crt_odd[j] |= (r as u128) << $off;
                }
                let mut sb = 0u32;
                for k in 0..(SMALL_CRT_M / 2) {
                    sb += res[2 * k] * res[2 * k + 1];
                }
                let qb = sb / M;
                let rb = sb - qb * M;
                debug_assert!(qb < (1u32 << ($bits + 4)));
                qbx[$idx] = qb as u16;
                bx_odd |= (rb as u128) << $off;
            }};
        }
        for_each_small_crt_odd_mod!(step_mod);

        let mut x_mod16 = [0u128; 4];
        for g in 0..4 {
            let vals: [u16; 8] = std::array::from_fn(|k| x[g * 8 + k] as u16);
            x_mod16[g] = small_crt_pack_8x16(vals);
        }
        let mut bx_pow2 = 0u16;
        for k in 0..(SMALL_CRT_M / 2) {
            bx_pow2 = bx_pow2.wrapping_add((x[2 * k] as u16).wrapping_mul(x[2 * k + 1] as u16));
        }
        (x_crt_odd, x_mod16, bx_odd, bx_pow2, qx, qbx)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();

        // Zero unused upper bits of inputs/outputs, and wire x_mod16 directly via Gate::Linear.
        for j in 0..SMALL_CRT_M {
            for bit in 64..128 {
                b.gates[(Self::X_START + j) * 128 + bit] = Gate::Linear(vec![]);
            }
            b.gates[(Self::X_CRT_ODD_START + j) * 128 + 127] = Gate::Linear(vec![]);
        }
        for g in 0..4usize {
            let w_base = (Self::X_MOD16_START + g) * 128;
            for k in 0..8usize {
                let x_base = (Self::X_START + g * 8 + k) * 128;
                for bit in 0..16usize {
                    b.gates[w_base + k * 16 + bit] = Gate::Linear(vec![x_base + bit]);
                }
            }
        }
        b.gates[Self::BX_ODD_WORD * 128 + 127] = Gate::Linear(vec![]);
        for bit in 16..128 {
            b.gates[Self::BX_POW2_WORD * 128 + bit] = Gate::Linear(vec![]);
        }

        // 1. For each x[j]: canonical_fp64 + 22 odd CRT residue checks.
        for j in 0..SMALL_CRT_M {
            let x_base = (Self::X_START + j) * 128;
            let x_bits: Vec<Expr> = (0..64).map(|bit| vec![x_base + bit]).collect();
            b.canonical_fp64(&x_bits);

            let crt_base = (Self::X_CRT_ODD_START + j) * 128;
            for i in 0..SMALL_CRT_NUM_ODD {
                let m = SMALL_CRT_ODD_MODS[i] as u64;
                let nb = SMALL_CRT_ODD_BITS[i];
                let off = SMALL_CRT_ODD_OFFS[i];
                let w = nb + 8;
                let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); w];

                let mut pow2 = 1u64 % m;
                for t in 0..64usize {
                    for bit in 0..nb {
                        if (pow2 >> bit) & 1 == 1 {
                            cols[bit].push(x_bits[t].clone());
                        }
                    }
                    pow2 = (pow2 * 2) % m;
                }

                let r_bits: Vec<Expr> = (0..nb).map(|bit| vec![crt_base + off + bit]).collect();
                let q_base = Self::QX_BIT_START + (j * SMALL_CRT_NUM_ODD + i) * Self::QX_BITS;
                let q_bits: Vec<Expr> = (0..Self::QX_BITS).map(|bit| vec![q_base + bit]).collect();

                let mut c_rhs = push_negated_bits(&mut b, &mut cols, &r_bits, &one);
                c_rhs += push_negated_mul_const(&mut b, &mut cols, &q_bits, m, &one);
                constrain_csa_eq_const(&mut b, &mut cols, c_rhs);
            }
        }

        // 2. Odd Winograd self-bias bx_odd: sum_{k=0..16} r[2k]*r[2k+1] == q_bx * m + bx_odd[i]
        for i in 0..SMALL_CRT_NUM_ODD {
            let m = SMALL_CRT_ODD_MODS[i] as u64;
            let nb = SMALL_CRT_ODD_BITS[i];
            let off = SMALL_CRT_ODD_OFFS[i];
            let w = 2 * nb + 6;
            let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); w];

            for k in 0..(SMALL_CRT_M / 2) {
                let base0 = (Self::X_CRT_ODD_START + 2 * k) * 128 + off;
                let base1 = (Self::X_CRT_ODD_START + 2 * k + 1) * 128 + off;
                for a_bit in 0..nb {
                    let ea = vec![base0 + a_bit];
                    for b_bit in 0..nb {
                        let eb = vec![base1 + b_bit];
                        let p = b.and(&ea, &eb);
                        if !p.is_empty() {
                            cols[a_bit + b_bit].push(p);
                        }
                    }
                }
            }

            let bx_bits: Vec<Expr> = (0..nb)
                .map(|bit| vec![Self::BX_ODD_WORD * 128 + off + bit])
                .collect();
            let q_base = Self::qbx_bit_offset(i);
            let q_bits: Vec<Expr> = (0..(nb + 4)).map(|bit| vec![q_base + bit]).collect();

            let mut c_rhs = push_negated_bits(&mut b, &mut cols, &bx_bits, &one);
            c_rhs += push_negated_mul_const(&mut b, &mut cols, &q_bits, m, &one);
            constrain_csa_eq_const(&mut b, &mut cols, c_rhs);
        }

        // 3. Mod-2^16 Winograd self-bias bx_pow2:
        //    sum_{k=0..16} x[2k][0..16] * x[2k+1][0..16] + (~_16 bx_pow2) + 1 == 0 (mod 2^16)
        {
            let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); SMALL_CRT_POW2_BITS];
            for k in 0..(SMALL_CRT_M / 2) {
                let base0 = (Self::X_START + 2 * k) * 128;
                let base1 = (Self::X_START + 2 * k + 1) * 128;
                for a_bit in 0..SMALL_CRT_POW2_BITS {
                    let ea = vec![base0 + a_bit];
                    for b_bit in 0..(SMALL_CRT_POW2_BITS - a_bit) {
                        let eb = vec![base1 + b_bit];
                        let p = b.and(&ea, &eb);
                        if !p.is_empty() {
                            cols[a_bit + b_bit].push(p);
                        }
                    }
                }
            }
            for bit in 0..SMALL_CRT_POW2_BITS {
                let bx_b = vec![Self::BX_POW2_WORD * 128 + bit];
                cols[bit].push(b.xor(&bx_b, &one));
            }
            cols[0].push(one);
            constrain_csa_trunc_zero(&mut b, &mut cols);
        }

        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(&self, x: &[u64; SMALL_CRT_M]) -> Vec<bool> {
        let (x_crt_odd, _x_mod16, bx_odd, bx_pow2, qx, qbx) = Self::advice(x);
        let mut z = vec![false; self.table.r1cs.k()];
        for j in 0..SMALL_CRT_M {
            for bit in 0..64 {
                z[(Self::X_START + j) * 128 + bit] = (x[j] >> bit) & 1 != 0;
            }
            for bit in 0..SMALL_CRT_TOTAL_ODD_BITS {
                z[(Self::X_CRT_ODD_START + j) * 128 + bit] = (x_crt_odd[j] >> bit) & 1 != 0;
            }
            for i in 0..SMALL_CRT_NUM_ODD {
                let q_base = Self::QX_BIT_START + (j * SMALL_CRT_NUM_ODD + i) * Self::QX_BITS;
                for bit in 0..Self::QX_BITS {
                    z[q_base + bit] = (qx[j][i] >> bit) & 1 != 0;
                }
            }
        }
        for bit in 0..SMALL_CRT_TOTAL_ODD_BITS {
            z[Self::BX_ODD_WORD * 128 + bit] = (bx_odd >> bit) & 1 != 0;
        }
        for bit in 0..SMALL_CRT_POW2_BITS {
            z[Self::BX_POW2_WORD * 128 + bit] = (bx_pow2 >> bit) & 1 != 0;
        }
        for i in 0..SMALL_CRT_NUM_ODD {
            let q_base = Self::qbx_bit_offset(i);
            for bit in 0..(SMALL_CRT_ODD_BITS[i] + 4) {
                z[q_base + bit] = (qbx[i] >> bit) & 1 != 0;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Fp64SmallCrtChunkTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Table 2: `Fp64Ext2SlotDotTable` — fused `(c0, c1)` × `4` public columns × `M = 32`
/// (`256` MACs per row) accumulating directly in small prime-power CRT form across chunks!
pub struct Fp64Ext2SlotDotTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64Ext2SlotDotTable {
    pub const X0_CRT_ODD_START: usize = 0; // 32 words (c0 odd CRT)
    pub const X1_CRT_ODD_START: usize = 32; // 32 words (c1 odd CRT)
    pub const X0_MOD16_START: usize = 64; // 4 words (c0 mod 2^16, 8x16 packed)
    pub const X1_MOD16_START: usize = 68; // 4 words (c1 mod 2^16, 8x16 packed)
    pub const BX_ODD_START: usize = 72; // 2 words (c0, c1 odd self-bias)
    pub const BX_POW2_START: usize = 74; // 2 words (c0, c1 lo-16 self-bias)
    pub const W_CRT_ODD_START: usize = 76; // 4 * 32 = 128 public words (shared across c0, c1!)
    pub const W_MOD16_START: usize = 204; // 4 * 4 = 16 public words (shared across c0, c1!)
    pub const BW_ODD_START: usize = 220; // 4 public words (shared across c0, c1!)
    pub const BW_POW2_WORD: usize = 224; // 1 public word (4 x 16-bit packed, lo 64 bits)
    pub const ACC_IN_ODD_START: usize = 225; // 8 words (lane = r*2 + c)
    pub const ACC_IN_POW2_WORD: usize = 233; // 1 word (8 x 16-bit packed, lane = r*2 + c)
    pub const ACC_OUT_ODD_START: usize = 234; // 8 output words
    pub const ACC_OUT_POW2_WORD: usize = 242; // 1 output word (8 x 16-bit packed)
    pub const TOTAL_IO_WORDS: usize = 243;

    pub const Q_BITS_PER_LANE: usize = SMALL_CRT_TOTAL_ODD_BITS + SMALL_CRT_NUM_ODD * 6; // 127 + 132 = 259
    pub const ADVICE_BIT: usize = Self::TOTAL_IO_WORDS * 128; // 31,104
    pub const INITIAL_BITS: usize = Self::ADVICE_BIT + 8 * Self::Q_BITS_PER_LANE; // 33,176

    #[inline(always)]
    pub fn q_bit_offset(lane: usize, mod_idx: usize) -> usize {
        let mut off = Self::ADVICE_BIT + lane * Self::Q_BITS_PER_LANE;
        for i in 0..mod_idx {
            off += SMALL_CRT_ODD_BITS[i] + 6;
        }
        off
    }

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::ACC_OUT_ODD_START {
            out.push(IoWord::input(c));
        }
        for c in Self::ACC_OUT_ODD_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    /// Computes exact `(acc_out_odd[8], acc_out_pow2, q_dot[8][22])` from packed CRT inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn advice(
        x_crt_odd: &[[u128; SMALL_CRT_M]; 2],
        x_mod16: &[[u128; 4]; 2],
        bx_odd: &[u128; 2],
        bx_pow2: &[u16; 2],
        w_crt_odd: &[[u128; SMALL_CRT_M]; 4],
        w_mod16: &[[u128; 4]; 4],
        bw_odd: &[u128; 4],
        bw_pow2: u64,
        acc_in_odd: &[u128; 8],
        acc_in_pow2: u128,
    ) -> ([u128; 8], u128, [[u16; SMALL_CRT_NUM_ODD]; 8]) {
        let mut acc_out_odd = [0u128; 8];
        let mut acc_out_pow2_lanes = [0u16; 8];
        let mut q_dot = [[0u16; SMALL_CRT_NUM_ODD]; 8];

        let acc_in_p2 = small_crt_unpack_8x16(acc_in_pow2);

        // Unpack x and w mod 2^16 once.
        let mut x16 = [[0u16; SMALL_CRT_M]; 2];
        for c in 0..2 {
            for g in 0..4 {
                let u = small_crt_unpack_8x16(x_mod16[c][g]);
                x16[c][g * 8..(g + 1) * 8].copy_from_slice(&u);
            }
        }
        let mut w16 = [[0u16; SMALL_CRT_M]; 4];
        for r in 0..4 {
            for g in 0..4 {
                let u = small_crt_unpack_8x16(w_mod16[r][g]);
                w16[r][g * 8..(g + 1) * 8].copy_from_slice(&u);
            }
        }

        #[inline(always)]
        fn extract_u128_bits<const OFF: usize, const BITS: usize>(v: u128) -> u32 {
            let mask = (1u64 << BITS) - 1;
            if OFF + BITS <= 64 {
                (((v as u64) >> OFF) & mask) as u32
            } else if OFF >= 64 {
                ((((v >> 64) as u64) >> (OFF - 64)) & mask) as u32
            } else {
                (((v >> OFF) as u64) & mask) as u32
            }
        }

        // Invert loop order (modulus outer) so `x_crt_odd` is unpacked once (not 4x) and
        // `w_crt_odd` is unpacked once (not 2x), using single-register 64-bit shifts.
        macro_rules! step_mod {
            ($idx:expr, $m:expr, $bits:expr, $off:expr) => {{
                const M: u32 = $m;
                const OFF: usize = $off;
                const BITS: usize = $bits;
                let mut x_m = [[0u32; SMALL_CRT_M]; 2];
                for c in 0..2usize {
                    for j in 0..SMALL_CRT_M {
                        x_m[c][j] = extract_u128_bits::<OFF, BITS>(x_crt_odd[c][j]);
                    }
                }
                let bx_m = [
                    extract_u128_bits::<OFF, BITS>(bx_odd[0]),
                    extract_u128_bits::<OFF, BITS>(bx_odd[1]),
                ];
                for r in 0..4usize {
                    let mut w_m = [0u32; SMALL_CRT_M];
                    for j in 0..SMALL_CRT_M {
                        w_m[j] = extract_u128_bits::<OFF, BITS>(w_crt_odd[r][j]);
                    }
                    let bw_i = extract_u128_bits::<OFF, BITS>(bw_odd[r]);
                    for c in 0..2usize {
                        let lane = r * 2 + c;
                        let acc_in_i = extract_u128_bits::<OFF, BITS>(acc_in_odd[lane]);
                        let bx_i = bx_m[c];
                        let mut sum_pairs = 0u32;
                        for k in 0..(SMALL_CRT_M / 2) {
                            let w0 = w_m[2 * k];
                            let w1 = w_m[2 * k + 1];
                            let x0 = x_m[c][2 * k];
                            let x1 = x_m[c][2 * k + 1];
                            sum_pairs += (w0 + x1) * (w1 + x0);
                        }
                        let lhs = 2 * M + acc_in_i + sum_pairs;
                        let num = lhs + 2 * M - bw_i - bx_i;
                        let q_num = num / M;
                        let out_i = num - q_num * M;
                        let q = q_num - 2;
                        debug_assert_eq!(lhs, q * M + out_i + bw_i + bx_i);
                        debug_assert!(q < (1u32 << (BITS + 6)));
                        acc_out_odd[lane] |= (out_i as u128) << OFF;
                        q_dot[lane][$idx] = q as u16;
                    }
                }
            }};
        }
        for_each_small_crt_odd_mod!(step_mod);

        for r in 0..4usize {
            let bw_p2 = ((bw_pow2 >> (r * 16)) & 0xFFFF) as u16;
            for c in 0..2usize {
                let lane = r * 2 + c;
                let mut sum16 = acc_in_p2[lane];
                for k in 0..(SMALL_CRT_M / 2) {
                    let a = w16[r][2 * k].wrapping_add(x16[c][2 * k + 1]);
                    let bb = w16[r][2 * k + 1].wrapping_add(x16[c][2 * k]);
                    sum16 = sum16.wrapping_add(a.wrapping_mul(bb));
                }
                acc_out_pow2_lanes[lane] = sum16.wrapping_sub(bw_p2).wrapping_sub(bx_pow2[c]);
            }
        }

        (acc_out_odd, small_crt_pack_8x16(acc_out_pow2_lanes), q_dot)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();

        // Zero unused bit 127 on all 127-bit odd CRT words + unused bits on pow2 bias words.
        for w in Self::X0_CRT_ODD_START..Self::X0_MOD16_START {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }
        for w in Self::BX_ODD_START..Self::BX_POW2_START {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }
        for w in Self::BX_POW2_START..Self::W_CRT_ODD_START {
            for bit in 16..128 {
                b.gates[w * 128 + bit] = Gate::Linear(vec![]);
            }
        }
        for w in Self::W_CRT_ODD_START..Self::W_MOD16_START {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }
        for w in Self::BW_ODD_START..Self::BW_POW2_WORD {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }
        for bit in 64..128 {
            b.gates[Self::BW_POW2_WORD * 128 + bit] = Gate::Linear(vec![]);
        }
        for w in Self::ACC_IN_ODD_START..Self::ACC_IN_POW2_WORD {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }
        for w in Self::ACC_OUT_ODD_START..Self::ACC_OUT_POW2_WORD {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }

        // 1. Odd prime-power moduli (outer loop by modulus so per-modulus inputs have tiny live working set!).
        for i in 0..SMALL_CRT_NUM_ODD {
            let m = SMALL_CRT_ODD_MODS[i] as u64;
            let nb = SMALL_CRT_ODD_BITS[i];
            let off = SMALL_CRT_ODD_OFFS[i];
            let w_bits = 2 * nb + 8;

            for r in 0..4usize {
                let w_row_base = Self::W_CRT_ODD_START + r * SMALL_CRT_M;
                let bw_base = (Self::BW_ODD_START + r) * 128 + off;
                let bw_bits: Vec<Expr> = (0..nb).map(|bit| vec![bw_base + bit]).collect();

                for c in 0..2usize {
                    let lane = r * 2 + c;
                    let x_row_base = if c == 0 {
                        Self::X0_CRT_ODD_START
                    } else {
                        Self::X1_CRT_ODD_START
                    };
                    let bx_base = (Self::BX_ODD_START + c) * 128 + off;
                    let bx_bits: Vec<Expr> = (0..nb).map(|bit| vec![bx_base + bit]).collect();
                    let acc_in_base = (Self::ACC_IN_ODD_START + lane) * 128 + off;
                    let acc_out_base = (Self::ACC_OUT_ODD_START + lane) * 128 + off;
                    let acc_out_bits: Vec<Expr> =
                        (0..nb).map(|bit| vec![acc_out_base + bit]).collect();
                    let q_base = Self::q_bit_offset(lane, i);
                    let q_bits: Vec<Expr> =
                        (0..(nb + 6)).map(|bit| vec![q_base + bit]).collect();

                    let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); w_bits];

                    // Add constant 2*m + acc_in[lane]
                    let two_m = 2 * m;
                    for bit in 0..w_bits {
                        if bit < 64 && (two_m >> bit) & 1 == 1 {
                            cols[bit].push(one.clone());
                        }
                    }
                    for bit in 0..nb {
                        cols[bit].push(vec![acc_in_base + bit]);
                    }

                    // 16 Winograd pairs: (w[2k] + x[2k+1]) * (w[2k+1] + x[2k])
                    for k in 0..(SMALL_CRT_M / 2) {
                        let w0_base = (w_row_base + 2 * k) * 128 + off;
                        let w1_base = (w_row_base + 2 * k + 1) * 128 + off;
                        let x0_base = (x_row_base + 2 * k) * 128 + off;
                        let x1_base = (x_row_base + 2 * k + 1) * 128 + off;

                        let w0: Vec<Expr> = (0..nb).map(|bit| vec![w0_base + bit]).collect();
                        let w1: Vec<Expr> = (0..nb).map(|bit| vec![w1_base + bit]).collect();
                        let x0: Vec<Expr> = (0..nb).map(|bit| vec![x0_base + bit]).collect();
                        let x1: Vec<Expr> = (0..nb).map(|bit| vec![x1_base + bit]).collect();

                        let s1 = b.add_with_carry(&w0, &x1); // nb + 1 bits
                        let s2 = b.add_with_carry(&w1, &x0); // nb + 1 bits
                        for a_bit in 0..=nb {
                            for b_bit in 0..=nb {
                                let p = b.and(&s1[a_bit], &s2[b_bit]);
                                if !p.is_empty() {
                                    cols[a_bit + b_bit].push(p);
                                }
                            }
                        }
                        if (k + 1) % 2 == 0 {
                            csa_reduce_columns_fifo(&mut b, &mut cols);
                        }
                    }

                    // Complement RHS: acc_out + bw + bx + q * m
                    let mut c_rhs = push_negated_bits(&mut b, &mut cols, &acc_out_bits, &one);
                    c_rhs += push_negated_bits(&mut b, &mut cols, &bw_bits, &one);
                    c_rhs += push_negated_bits(&mut b, &mut cols, &bx_bits, &one);
                    c_rhs += push_negated_mul_const(&mut b, &mut cols, &q_bits, m, &one);

                    constrain_csa_eq_const(&mut b, &mut cols, c_rhs);
                }
            }
        }

        // 2. Mod-2^16 Winograd dot check for all 8 lanes (r in 0..4, c in 0..2).
        for r in 0..4usize {
            let bw_base = Self::BW_POW2_WORD * 128 + r * 16;
            for c in 0..2usize {
                let lane = r * 2 + c;
                let x_mod_word = if c == 0 {
                    Self::X0_MOD16_START
                } else {
                    Self::X1_MOD16_START
                };
                let w_mod_word = Self::W_MOD16_START + r * 4;
                let bx_base = (Self::BX_POW2_START + c) * 128;
                let acc_in_base = Self::ACC_IN_POW2_WORD * 128 + lane * 16;
                let acc_out_base = Self::ACC_OUT_POW2_WORD * 128 + lane * 16;

                let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); SMALL_CRT_POW2_BITS];
                for bit in 0..SMALL_CRT_POW2_BITS {
                    cols[bit].push(vec![acc_in_base + bit]);
                    let ao = vec![acc_out_base + bit];
                    let bw = vec![bw_base + bit];
                    let bx = vec![bx_base + bit];
                    cols[bit].push(b.xor(&ao, &one));
                    cols[bit].push(b.xor(&bw, &one));
                    cols[bit].push(b.xor(&bx, &one));
                }
                // +3 to cancel three 1's-complement -1 offsets mod 2^16
                cols[0].push(one.clone());
                cols[1].push(one.clone());

                for k in 0..(SMALL_CRT_M / 2) {
                    let g = (2 * k) / 8;
                    let off0 = ((2 * k) % 8) * 16;
                    let off1 = ((2 * k + 1) % 8) * 16;
                    let w0: Vec<Expr> = (0..16).map(|bit| vec![(w_mod_word + g) * 128 + off0 + bit]).collect();
                    let w1: Vec<Expr> = (0..16).map(|bit| vec![(w_mod_word + g) * 128 + off1 + bit]).collect();
                    let x0: Vec<Expr> = (0..16).map(|bit| vec![(x_mod_word + g) * 128 + off0 + bit]).collect();
                    let x1: Vec<Expr> = (0..16).map(|bit| vec![(x_mod_word + g) * 128 + off1 + bit]).collect();

                    let s1 = b.add_trunc(&w0, &x1);
                    let s2 = b.add_trunc(&w1, &x0);
                    for a_bit in 0..16usize {
                        for b_bit in 0..(16 - a_bit) {
                            let p = b.and(&s1[a_bit], &s2[b_bit]);
                            if !p.is_empty() {
                                cols[a_bit + b_bit].push(p);
                            }
                        }
                    }
                    if (k + 1) % 4 == 0 {
                        csa_reduce_columns_trunc_fifo(&mut b, &mut cols);
                    }
                }
                constrain_csa_trunc_zero(&mut b, &mut cols);
            }
        }

        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn witness(
        &self,
        x_crt_odd: &[[u128; SMALL_CRT_M]; 2],
        x_mod16: &[[u128; 4]; 2],
        bx_odd: &[u128; 2],
        bx_pow2: &[u16; 2],
        w_crt_odd: &[[u128; SMALL_CRT_M]; 4],
        w_mod16: &[[u128; 4]; 4],
        bw_odd: &[u128; 4],
        bw_pow2: u64,
        acc_in_odd: &[u128; 8],
        acc_in_pow2: u128,
    ) -> Vec<bool> {
        let (acc_out_odd, acc_out_pow2, q_dot) = Self::advice(
            x_crt_odd, x_mod16, bx_odd, bx_pow2, w_crt_odd, w_mod16, bw_odd, bw_pow2, acc_in_odd,
            acc_in_pow2,
        );
        let mut z = vec![false; self.table.r1cs.k()];
        let set_u128 = |z: &mut [bool], word: usize, nbits: usize, val: u128| {
            for bit in 0..nbits {
                z[word * 128 + bit] = (val >> bit) & 1 != 0;
            }
        };
        for j in 0..SMALL_CRT_M {
            set_u128(&mut z, Self::X0_CRT_ODD_START + j, SMALL_CRT_TOTAL_ODD_BITS, x_crt_odd[0][j]);
            set_u128(&mut z, Self::X1_CRT_ODD_START + j, SMALL_CRT_TOTAL_ODD_BITS, x_crt_odd[1][j]);
        }
        for g in 0..4 {
            set_u128(&mut z, Self::X0_MOD16_START + g, 128, x_mod16[0][g]);
            set_u128(&mut z, Self::X1_MOD16_START + g, 128, x_mod16[1][g]);
        }
        for c in 0..2 {
            set_u128(&mut z, Self::BX_ODD_START + c, SMALL_CRT_TOTAL_ODD_BITS, bx_odd[c]);
            set_u128(&mut z, Self::BX_POW2_START + c, 16, bx_pow2[c] as u128);
        }
        for r in 0..4 {
            for j in 0..SMALL_CRT_M {
                set_u128(
                    &mut z,
                    Self::W_CRT_ODD_START + r * SMALL_CRT_M + j,
                    SMALL_CRT_TOTAL_ODD_BITS,
                    w_crt_odd[r][j],
                );
            }
            for g in 0..4 {
                set_u128(&mut z, Self::W_MOD16_START + r * 4 + g, 128, w_mod16[r][g]);
            }
            set_u128(&mut z, Self::BW_ODD_START + r, SMALL_CRT_TOTAL_ODD_BITS, bw_odd[r]);
        }
        set_u128(&mut z, Self::BW_POW2_WORD, 64, bw_pow2 as u128);
        for lane in 0..8 {
            set_u128(&mut z, Self::ACC_IN_ODD_START + lane, SMALL_CRT_TOTAL_ODD_BITS, acc_in_odd[lane]);
            set_u128(&mut z, Self::ACC_OUT_ODD_START + lane, SMALL_CRT_TOTAL_ODD_BITS, acc_out_odd[lane]);
            for i in 0..SMALL_CRT_NUM_ODD {
                let q_base = Self::q_bit_offset(lane, i);
                for bit in 0..(SMALL_CRT_ODD_BITS[i] + 6) {
                    z[q_base + bit] = (q_dot[lane][i] >> bit) & 1 != 0;
                }
            }
        }
        set_u128(&mut z, Self::ACC_IN_POW2_WORD, 128, acc_in_pow2);
        set_u128(&mut z, Self::ACC_OUT_POW2_WORD, 128, acc_out_pow2);
        self.table.fill(&mut z);
        z
    }
}

impl Default for Fp64Ext2SlotDotTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Table 3: `Fp64CrtReduceTable` — reduces 8 CRT block-sums (`<= 256` MACs each) +
/// 8 canonical `Fp64` previous accumulators into 8 canonical `Fp64` next accumulators mod `p`.
pub struct Fp64CrtReduceTable {
    pub table: BooleanTable,
    pub program: GateProgram,
}

impl Fp64CrtReduceTable {
    pub const ACC_PREV_START: usize = 0; // 4 words (8 canonical Fp64 packed 2 per F128)
    pub const DOT_CRT_ODD_START: usize = 4; // 8 words (127-bit odd CRT block sums)
    pub const DOT_CRT_POW2_WORD: usize = 12; // 1 word (8 x 16-bit packed)
    pub const ACC_NEXT_START: usize = 13; // 4 output words (8 canonical Fp64 packed 2 per F128)
    pub const TOTAL_IO_WORDS: usize = 17;

    pub const Q_RED_BITS: usize = 8; // max S < 202 * m => q_red < 256
    pub const ADVICE_BITS_PER_LANE: usize = SMALL_CRT_Q_BITS + SMALL_CRT_NUM_ODD * Self::Q_RED_BITS; // 72 + 176 = 248
    pub const ADVICE_BIT: usize = Self::TOTAL_IO_WORDS * 128; // 2,176
    pub const INITIAL_BITS: usize = Self::ADVICE_BIT + 8 * Self::ADVICE_BITS_PER_LANE; // 4,160

    #[inline(always)]
    pub fn q_bit_offset(lane: usize) -> usize {
        Self::ADVICE_BIT + lane * Self::ADVICE_BITS_PER_LANE
    }

    #[inline(always)]
    pub fn q_red_bit_offset(lane: usize, mod_idx: usize) -> usize {
        Self::q_bit_offset(lane) + SMALL_CRT_Q_BITS + mod_idx * Self::Q_RED_BITS
    }

    pub fn io_schema() -> Vec<IoWord> {
        let mut out = Vec::with_capacity(Self::TOTAL_IO_WORDS);
        for c in 0..Self::ACC_NEXT_START {
            out.push(IoWord::input(c));
        }
        for c in Self::ACC_NEXT_START..Self::TOTAL_IO_WORDS {
            out.push(IoWord::output(c));
        }
        out
    }

    /// Computes exact `(acc_next[8], q[8], q_red[8][22])` from `(acc_prev[8], dot_u192[8], dot_crt_odd[8])`.
    pub fn advice(
        acc_prev: &[u64; 8],
        dot_u192: &[(u64, u128); 8],
        dot_crt_odd: &[u128; 8],
    ) -> ([u64; 8], [u128; 8], [[u8; SMALL_CRT_NUM_ODD]; 8]) {
        let mut acc_next = [0u64; 8];
        let mut q_arr = [0u128; 8];
        let mut q_red = [[0u8; SMALL_CRT_NUM_ODD]; 8];

        for lane in 0..8usize {
            let mut total = dot_u192[lane];
            add_u192(&mut total, acc_prev[lane] as u128);
            let (q, rem) = div_rem_fp64_u192(total.0, total.1);
            debug_assert!(q < (1u128 << SMALL_CRT_Q_BITS));
            acc_next[lane] = rem;
            q_arr[lane] = q;
        }

        // Modulus-outer branchless 8-bit LUT evaluation across all 8 lanes (L1-resident).
        macro_rules! step_red {
            ($idx:expr, $m:expr, $bits:expr, $off:expr) => {{
                const M: u32 = $m;
                const OFF: usize = $off;
                const MASK: u128 = (1u128 << $bits) - 1;
                const AP_LUT: [[u16; 256]; 8] = make_mod_byte_lut::<M, 8>(1, false);
                const RM_LUT: [[u16; 256]; 8] = make_mod_byte_lut::<M, 8>(1, true);
                const QP_LUT: [[u16; 256]; 9] =
                    make_mod_byte_lut::<M, 9>((FP64_MODULUS % (M as u64)) as u32, true);
                for lane in 0..8usize {
                    let dot_i = ((dot_crt_odd[lane] >> OFF) & MASK) as u32;
                    let s = dot_i
                        + eval_u64_byte_lut(acc_prev[lane], &AP_LUT)
                        + eval_u64_byte_lut(acc_next[lane], &RM_LUT)
                        + eval_u72_byte_lut(q_arr[lane], &QP_LUT);
                    let qr = s / M;
                    debug_assert_eq!(s - qr * M, 0);
                    debug_assert!(qr < 256);
                    q_red[lane][$idx] = qr as u8;
                }
            }};
        }
        for_each_small_crt_odd_mod!(step_red);
        (acc_next, q_arr, q_red)
    }

    pub fn builder() -> BooleanBuilder {
        let mut b = BooleanBuilder::new(Self::INITIAL_BITS);
        let one = b.one();

        for w in Self::DOT_CRT_ODD_START..Self::DOT_CRT_POW2_WORD {
            b.gates[w * 128 + 127] = Gate::Linear(vec![]);
        }

        for lane in 0..8usize {
            let prev_base = (Self::ACC_PREV_START + lane / 2) * 128 + (lane % 2) * 64;
            let next_base = (Self::ACC_NEXT_START + lane / 2) * 128 + (lane % 2) * 64;
            let acc_prev: Vec<Expr> = (0..64).map(|bit| vec![prev_base + bit]).collect();
            let acc_next: Vec<Expr> = (0..64).map(|bit| vec![next_base + bit]).collect();
            let q_base = Self::q_bit_offset(lane);
            let q_bits: Vec<Expr> = (0..SMALL_CRT_Q_BITS).map(|bit| vec![q_base + bit]).collect();

            b.canonical_fp64(&acc_prev);
            b.canonical_fp64(&acc_next);

            // 1. 22 odd moduli checks
            let dot_base = (Self::DOT_CRT_ODD_START + lane) * 128;
            for i in 0..SMALL_CRT_NUM_ODD {
                let m = SMALL_CRT_ODD_MODS[i] as u64;
                let nb = SMALL_CRT_ODD_BITS[i];
                let off = SMALL_CRT_ODD_OFFS[i];
                let w = nb + 9;
                let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); w];

                for bit in 0..nb {
                    cols[bit].push(vec![dot_base + off + bit]);
                }
                let mut pow2 = 1u64 % m;
                for t in 0..64usize {
                    let neg_pow2 = (m - pow2) % m;
                    for bit in 0..nb {
                        if (pow2 >> bit) & 1 == 1 {
                            cols[bit].push(acc_prev[t].clone());
                        }
                        if (neg_pow2 >> bit) & 1 == 1 {
                            cols[bit].push(acc_next[t].clone());
                        }
                    }
                    pow2 = (pow2 * 2) % m;
                }
                let mut qp = FP64_MODULUS % m;
                for t in 0..SMALL_CRT_Q_BITS {
                    let neg_qp = (m - qp) % m;
                    for bit in 0..nb {
                        if (neg_qp >> bit) & 1 == 1 {
                            cols[bit].push(q_bits[t].clone());
                        }
                    }
                    qp = (qp * 2) % m;
                }
                let qr_base = Self::q_red_bit_offset(lane, i);
                let qr_bits: Vec<Expr> = (0..Self::Q_RED_BITS).map(|bit| vec![qr_base + bit]).collect();
                let c_rhs = push_negated_mul_const(&mut b, &mut cols, &qr_bits, m, &one);
                constrain_csa_eq_const(&mut b, &mut cols, c_rhs);
            }

            // 2. Mod-2^16 check: acc_prev[0..16] + dot_pow2 + 59*q[0..16] + (~_16 acc_next[0..16]) + 1 == 0 (mod 2^16)
            {
                let mut cols: Vec<Vec<Expr>> = vec![Vec::new(); SMALL_CRT_POW2_BITS];
                let p2_base = Self::DOT_CRT_POW2_WORD * 128 + lane * 16;
                for bit in 0..SMALL_CRT_POW2_BITS {
                    cols[bit].push(acc_prev[bit].clone());
                    cols[bit].push(vec![p2_base + bit]);
                    cols[bit].push(b.xor(&acc_next[bit], &one));
                }
                cols[0].push(one.clone());
                for shift in [0usize, 1, 3, 4, 5] {
                    for k in 0..(SMALL_CRT_POW2_BITS - shift) {
                        cols[k + shift].push(q_bits[k].clone());
                    }
                }
                constrain_csa_trunc_zero(&mut b, &mut cols);
            }
        }

        b
    }

    pub fn new() -> Self {
        let table = Self::builder().finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        Self { table, program }
    }

    pub fn witness(
        &self,
        acc_prev: &[u64; 8],
        dot_u192: &[(u64, u128); 8],
        dot_crt_odd: &[u128; 8],
        dot_crt_pow2: u128,
    ) -> Vec<bool> {
        let (acc_next, q_arr, q_red) = Self::advice(acc_prev, dot_u192, dot_crt_odd);
        let mut z = vec![false; self.table.r1cs.k()];
        for lane in 0..8usize {
            let prev_base = (Self::ACC_PREV_START + lane / 2) * 128 + (lane % 2) * 64;
            let next_base = (Self::ACC_NEXT_START + lane / 2) * 128 + (lane % 2) * 64;
            for bit in 0..64 {
                z[prev_base + bit] = (acc_prev[lane] >> bit) & 1 != 0;
                z[next_base + bit] = (acc_next[lane] >> bit) & 1 != 0;
            }
            for bit in 0..SMALL_CRT_TOTAL_ODD_BITS {
                z[(Self::DOT_CRT_ODD_START + lane) * 128 + bit] =
                    (dot_crt_odd[lane] >> bit) & 1 != 0;
            }
            let q_base = Self::q_bit_offset(lane);
            for bit in 0..SMALL_CRT_Q_BITS {
                z[q_base + bit] = (q_arr[lane] >> bit) & 1 != 0;
            }
            for i in 0..SMALL_CRT_NUM_ODD {
                let qr_base = Self::q_red_bit_offset(lane, i);
                for bit in 0..Self::Q_RED_BITS {
                    z[qr_base + bit] = (q_red[lane][i] >> bit) & 1 != 0;
                }
            }
        }
        for bit in 0..128 {
            z[Self::DOT_CRT_POW2_WORD * 128 + bit] = (dot_crt_pow2 >> bit) & 1 != 0;
        }
        self.table.fill(&mut z);
        z
    }
}

impl Default for Fp64CrtReduceTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f128_tower_mul_algebra_and_compact_tape() {
        let tbl = F128TowerMulTable::new();
        assert!(
            matches!(tbl.program.tape, ProgramTape::Compact { .. }),
            "F128TowerMulTable MUST compile to ProgramTape::Compact (num_regs={})",
            tbl.program.num_regs
        );
        eprintln!(
            "F128TowerMulTable: gates={} k_log={} used_cols={} out_word={} num_regs={} input_regs={}",
            tbl.table.gates.len(),
            tbl.table.r1cs.k_log,
            tbl.table.gates.len().div_ceil(128),
            tbl.out_word,
            tbl.program.num_regs,
            tbl.program.num_input_regs,
        );

        let edge_cases = [
            (F128::ZERO, F128::ZERO, F128::ZERO),
            (F128::ONE, F128::ONE, F128::ZERO),
            (F128::ONE, F128::generator(), F128::ONE),
            (F128::new(0, 1u64 << 63), F128::generator(), F128::ZERO), // x^127 * x = x^7 + x^2 + x + 1
            (F128::new(u64::MAX, u64::MAX), F128::new(u64::MAX, u64::MAX), F128::new(0x1234, 0x5678)),
        ];
        let mut rng = 0xfeed_beef_cafe_1234u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut cases: Vec<(F128, F128, F128)> = edge_cases.to_vec();
        for _ in 0..64 {
            let a = F128::new(next_u64(), next_u64());
            let b = F128::new(next_u64(), next_u64());
            let c = F128::new(next_u64(), next_u64());
            cases.push((a, b, c));
        }

        // 1. Check BooleanTable witness & algebraic correctness + tampered output rejection.
        for &(a, b, c) in &cases {
            let mut w = tbl.witness(a, b, c);
            assert!(tbl.table.satisfies(&w), "F128TowerMul failed for a={a:?} b={b:?} c={c:?}");
            let base = tbl.out_word * 128;
            let mut lo = 0u64;
            let mut hi = 0u64;
            for bit in 0..64 {
                if w[base + bit] {
                    lo |= 1u64 << bit;
                }
                if w[base + 64 + bit] {
                    hi |= 1u64 << bit;
                }
            }
            let got = F128::new(lo, hi);
            let exp = a * b + c;
            assert_eq!(got, exp, "algebraic mismatch");
            // Flip an output bit and confirm R1CS rejects!
            w[base] ^= true;
            assert!(!tbl.table.satisfies(&w), "tampered F128TowerMul output accepted!");
        }

        // 2. Check GateProgram bit-sliced evaluation matches BooleanTable::witness bit-for-bit.
        let n_t = cases.len();
        let gates_len = tbl.table.gates.len();
        let used_cols = gates_len.div_ceil(128);
        let mut q = vec![F128::ZERO; used_cols * n_t];
        fill_z_dense_from_program(
            &tbl.program,
            gates_len,
            used_cols,
            n_t,
            &mut q,
            |start, live, regs| {
                stage_const_one(&tbl.program, tbl.table.one, live, regs);
                for r in 0..live {
                    let (a, b, c) = cases[start + r];
                    let lane = r / 64;
                    let bp = r % 64;
                    for (word_idx, val) in [(0, a), (1, b), (2, c)] {
                        for bit in 0..64 {
                            if (val.lo >> bit) & 1 != 0 {
                                let reg = tbl.program.input_regs[word_idx * 128 + bit];
                                if reg != NO_REG_WIDE {
                                    regs[reg as usize][lane] |= 1u64 << bp;
                                }
                            }
                            if (val.hi >> bit) & 1 != 0 {
                                let reg = tbl.program.input_regs[word_idx * 128 + 64 + bit];
                                if reg != NO_REG_WIDE {
                                    regs[reg as usize][lane] |= 1u64 << bp;
                                }
                            }
                        }
                    }
                }
            },
        );
        for (i, &(a, b, c)) in cases.iter().enumerate() {
            assert_eq!(q[tbl.out_word * n_t + i], a * b + c, "GateProgram mismatch at row {i}");
        }
    }

    #[test]
    fn test_f128_lift_eval_and_coeff_check32_compact_tape() {
        let lift = F128LiftEvalTable::new();
        assert!(
            matches!(lift.program.tape, ProgramTape::Compact { .. }),
            "F128LiftEvalTable MUST compile to ProgramTape::Compact (num_regs={})",
            lift.program.num_regs
        );
        eprintln!(
            "F128LiftEvalTable: gates={} k_log={} used_cols={} num_regs={} input_regs={}",
            lift.table.gates.len(),
            lift.table.r1cs.k_log,
            lift.table.gates.len().div_ceil(128),
            lift.program.num_regs,
            lift.program.num_input_regs,
        );

        let chk = LiftCoeffCheck32Table::new();
        assert!(
            matches!(chk.program.tape, ProgramTape::Compact { .. }),
            "LiftCoeffCheck32Table MUST compile to ProgramTape::Compact (num_regs={})",
            chk.program.num_regs
        );
        eprintln!(
            "LiftCoeffCheck32Table: gates={} k_log={} used_cols={} num_regs={} input_regs={}",
            chk.table.gates.len(),
            chk.table.r1cs.k_log,
            chk.table.gates.len().div_ceil(128),
            chk.program.num_regs,
            chk.program.num_input_regs,
        );

        // Build xi^0..xi^127 in F_{p^2}
        let xi = [0x1234_5678_9abc_def0u64 % FP64_MODULUS, 0xfedc_ba98_7654_3210u64 % FP64_MODULUS];
        let mut xi_pows = [[0u64; 2]; 128];
        xi_pows[0] = [1, 0];
        for k in 1..128 {
            xi_pows[k] = fp64_ext2_mul(xi_pows[k - 1], xi);
        }

        // Test F128LiftEvalTable on 0, 1, all-ones (max quotient = 127!), and random F128s
        for e in [
            F128::ZERO,
            F128::ONE,
            F128::new(u64::MAX, u64::MAX),
            F128::new(0xdead_beef_cafe_babe, 0x0123_4567_89ab_cdef),
        ] {
            let mut w = lift.witness(e, &xi_pows);
            assert!(lift.table.satisfies(&w), "F128LiftEval failed for e={e:?}");
            // Verify against independent native sum
            let e_u128 = (e.lo as u128) | ((e.hi as u128) << 64);
            let mut exp = [0u64; 2];
            for b in 0..128 {
                if (e_u128 >> b) & 1 != 0 {
                    exp = fp64_ext2_add(exp, xi_pows[b]);
                }
            }
            let out_base = F128LiftEvalTable::OUT_WORD * 128;
            let mut got = [0u64; 2];
            for bit in 0..64 {
                if w[out_base + bit] { got[0] |= 1u64 << bit; }
                if w[out_base + 64 + bit] { got[1] |= 1u64 << bit; }
            }
            assert_eq!(got, exp, "F128LiftEval value mismatch for e={e:?}");
            // Tamper output -> must reject
            w[out_base] ^= true;
            assert!(!lift.table.satisfies(&w), "tampered F128LiftEval output accepted!");
        }

        // Test LiftCoeffCheck32Table canonical pass + non-canonical rejection
        let mut coeffs = [0u64; 32];
        for j in 0..32 {
            coeffs[j] = if j == 0 {
                FP64_MODULUS - 1
            } else {
                (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) % FP64_MODULUS
            };
        }
        let w = chk.witness(&coeffs);
        assert!(chk.table.satisfies(&w), "canonical LiftCoeffCheck32 failed");
        let mut got_lo = 0u64;
        for j in 0..32 {
            if w[LiftCoeffCheck32Table::OUT_WORD * 128 + j] {
                got_lo |= 1u64 << j;
            }
        }
        assert_eq!(F128::new(got_lo, 0), LiftCoeffCheck32Table::pack_lsbs(&coeffs));

        // Non-canonical coeff == FP64_MODULUS MUST be rejected!
        let mut bad = coeffs;
        bad[17] = FP64_MODULUS;
        let w_bad = chk.witness(&bad);
        assert!(!chk.table.satisfies(&w_bad), "non-canonical c_j == p accepted!");

        // End-to-end 382-coeff parity check using LiftCoeffCheck32 + F128TowerMul Horner in X^32!
        let mut c382 = [0u64; 382];
        let mut state = 0x1357_9bdf_2468_ace0u64;
        for v in &mut c382 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = state % FP64_MODULUS;
        }
        let mut chunks = [F128::ZERO; 12];
        for k in 0..12 {
            let mut blk = [0u64; 32];
            for r in 0..32 {
                let idx = k * 32 + r;
                if idx < 382 {
                    blk[r] = c382[idx];
                }
            }
            assert!(chk.table.satisfies(&chk.witness(&blk)));
            chunks[k] = LiftCoeffCheck32Table::pack_lsbs(&blk);
        }
        let x32 = F128::new(1u64 << 32, 0);
        let mut acc = chunks[11];
        for k in (0..11).rev() {
            acc = F128TowerMulTable::eval_native(acc, x32, chunks[k]);
        }
        // Independent parity_image reference
        let mut words = [0u64; 6];
        for (term, &coeff) in c382.iter().enumerate() {
            words[term / 64] |= (coeff & 1) << (term % 64);
        }
        for term in (128..382).rev() {
            if (words[term / 64] >> (term % 64)) & 1 == 1 {
                words[term / 64] ^= 1 << (term % 64);
                for tap in [0, 1, 2, 7] {
                    let target = term - 128 + tap;
                    words[target / 64] ^= 1 << (target % 64);
                }
            }
        }
        assert_eq!(acc, F128::new(words[0], words[1]), "382-coeff parity Horner mismatch!");
    }

    #[test]
    fn test_fast_bool_ternary64_algebra_and_compact_tape() {
        let tbl = FastBoolTernary64Table::new();
        assert!(
            matches!(tbl.program.tape, ProgramTape::Compact { .. }),
            "FastBoolTernary64Table MUST compile to ProgramTape::Compact (num_regs={})",
            tbl.program.num_regs
        );
        eprintln!(
            "FastBoolTernary64Table: gates={} k_log={} used_cols={} num_regs={} input_regs={}",
            tbl.table.gates.len(),
            tbl.table.r1cs.k_log,
            tbl.table.gates.len().div_ceil(128),
            tbl.program.num_regs,
            tbl.program.num_input_regs,
        );

        let mut rng = 0xfeed_face_cafe_babeu64;
        let mut next_u64 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        // Extremal cases: all +1 (max positive q=+65), all -1 (min negative q=-65), all 0, and random!
        let max_w = [FP64_MODULUS - 1; 64];
        let rand_w: [u64; 64] = std::array::from_fn(|_| next_u64() % FP64_MODULUS);
        let cases: Vec<([F128; 4], [u64; 64], [u64; 4])> = vec![
            // All +1 (0x55 = 0b01_01_01_01 per byte) with max weights and max acc_in
            ([F128::new(0x5555_5555_5555_5555, 0x5555_5555_5555_5555); 4], max_w, [FP64_MODULUS - 1; 4]),
            // All -1 (0xAA = 0b10_10_10_10 per byte) with max weights and 0 acc_in
            ([F128::new(0xAAAA_AAAA_AAAA_AAAA, 0xAAAA_AAAA_AAAA_AAAA); 4], max_w, [0; 4]),
            // All 11 pairs (0xFF -> coeff 1 - 1 = 0!)
            ([F128::new(u64::MAX, u64::MAX); 4], max_w, [12345, 0, FP64_MODULUS - 1, 7]),
            // Random
            (
                std::array::from_fn(|_| F128::new(next_u64(), next_u64())),
                rand_w,
                std::array::from_fn(|_| next_u64() % FP64_MODULUS),
            ),
        ];

        for (idx, (sel, weights, acc_in)) in cases.iter().enumerate() {
            let mut z = tbl.witness(sel, weights, acc_in);
            assert!(tbl.table.satisfies(&z), "FastBoolTernary64 failed on case {idx}");
            let (_, exp_out) = FastBoolTernary64Table::advice(sel, weights, acc_in);
            // Independent mod-p verification
            let bytes = FastBoolTernary64Table::unpack_sel_bytes(sel);
            for c in 0..4 {
                let mut acc = acc_in[c];
                for j in 0..64 {
                    let pair = (bytes[j] >> (2 * c)) & 3;
                    match (pair & 1, (pair >> 1) & 1) {
                        (1, 0) => acc = fp64_add(acc, weights[j]),
                        (0, 1) => acc = fp64_sub(acc, weights[j]),
                        _ => {}
                    }
                }
                assert_eq!(exp_out[c], acc, "channel {c} case {idx} mismatch");
            }
            // Tamper output bit -> MUST fail!
            let out_bit = FastBoolTernary64Table::ACC_OUT_START * 128;
            z[out_bit] ^= true;
            assert!(!tbl.table.satisfies(&z), "tampered FastBoolTernary64 accepted!");
        }
    }

    #[test]
    fn test_eval_crt_109_matches_table() {
        let t = WeightCrtTable::new();
        let mut inputs = vec![
            0u64,
            1,
            2,
            3,
            58,
            59,
            (1u64 << 21) - 1,
            (1u64 << 21),
            ((1u64 << 21) - 1) * 2,
            (1u64 << 24) + 1,
            ((1u64 << 24) + 1) * 7,
            (1u64 << 31) - 1,
            ((1u64 << 31) - 1) * 11,
            (1u64 << 32) + 1,
            ((1u64 << 32) + 1) * 13,
            FP64_MODULUS - 1,
            FP64_MODULUS - 2,
        ];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..1000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            inputs.push(rng % FP64_MODULUS);
        }
        for x in inputs {
            let fast = t.eval_crt_109(x);
            let exact = t.eval_crt_109_table_ref(x);
            assert_eq!(fast, exact, "mismatch for x={x}");
        }
    }

    #[test]
    fn test_select256_and_sparse_to_dense64_tables() {
        let sel = Select256Table::new();
        for cond in [false, true] {
            let w = sel.witness(
                cond,
                0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128,
                0xffff_ffff_ffff_ffff_0000_0000_0000_0001u128,
                0x1111_2222_3333_4444_5555_6666_7777_8888u128,
                0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000u128,
            );
            assert!(sel.table.satisfies(&w), "Select256 failed cond={cond}");
        }
        let s2d = SparseToDense64Table::new();
        assert!(
            matches!(s2d.program.tape, ProgramTape::Compact { .. }),
            "SparseToDense64Table MUST stay ProgramTape::Compact (num_regs={})",
            s2d.program.num_regs
        );
        let positions: Vec<u8> = vec![0, 5, 63, 64, 127, 130, 255, 7, 12, 65, 200];
        let pos_u64 = SparseToDense64Table::pack_positions(&positions);
        let active_mask = (1u64 << positions.len()) - 1;
        let pm2_mask = ((1u64 << positions.len()) - 1) ^ ((1u64 << 7) - 1);
        let signs = 0b101_0101_0101u64;
        for blk in 0..4u8 {
            let w = s2d.witness(pos_u64, signs, active_mask, pm2_mask, blk);
            assert!(s2d.table.satisfies(&w), "SparseToDense64 failed blk={blk}");
            let (out, sel) = SparseToDense64Table::advice_with_sel(pos_u64, signs, active_mask, pm2_mask, blk);
            let sel_bytes = FastBoolTernary64Table::unpack_sel_bytes(&sel);
            for j in 0..64 {
                assert_eq!(sel_bytes[j] & 0xF0, 0, "upper nibble must be zero");
                let c0 = match sel_bytes[j] & 3 {
                    1 => 1i64,
                    2 => -1i64,
                    _ => 0i64,
                };
                let c1 = match (sel_bytes[j] >> 2) & 3 {
                    1 => 2i64,
                    2 => -2i64,
                    _ => 0i64,
                };
                let val = c0 + c1;
                let exp_fp = if val >= 0 { val as u64 } else { FP64_MODULUS - ((-val) as u64) };
                assert_eq!(out[j], exp_fp, "sel mismatch at blk={blk} j={j}");
            }
            for (t, &p) in positions.iter().enumerate() {
                if p >> 6 == blk {
                    let is_pm2 = ((pm2_mask >> t) & 1) != 0;
                    let is_neg = ((signs >> t) & 1) != 0;
                    let exp = match (is_pm2, is_neg) {
                        (false, false) => 1,
                        (true, false) => 2,
                        (false, true) => FP64_MODULUS - 1,
                        (true, true) => FP64_MODULUS - 2,
                    };
                    assert_eq!(out[(p & 63) as usize], exp);
                }
            }
        }
        eprintln!(
            "Select256 gates={} | SparseToDense64 gates={}",
            sel.table.gates.len(),
            s2d.table.gates.len()
        );
    }

    #[test]
    fn test_fact_lookup256_all_values_and_compact_tape() {
        let tbl = FactLookup256Table::new();
        assert!(
            matches!(tbl.program.tape, ProgramTape::Compact { .. }),
            "FactLookup256Table MUST compile to ProgramTape::Compact (num_regs={})",
            tbl.program.num_regs
        );
        let (fact, inv_sh) = FactLookup256Table::fact_tables();
        for x in 0..=255u8 {
            let mut z = tbl.witness(x);
            assert!(tbl.table.satisfies(&z), "FactLookup256 failed x={x}");
            let mut got_f = 0u64;
            let mut got_i = 0u64;
            for bit in 0..64 {
                if z[tbl.out_word * 128 + bit] {
                    got_f |= 1u64 << bit;
                }
                if z[(tbl.out_word + 1) * 128 + bit] {
                    got_i |= 1u64 << bit;
                }
            }
            assert_eq!(got_f, fact[x as usize]);
            assert_eq!(got_i, inv_sh[x as usize]);
            if x >= 1 {
                assert_eq!(fp64_mul(fact[x as usize - 1], got_i), 1);
            } else {
                assert_eq!(got_i, 0);
            }
            // Tampering output must fail
            z[tbl.out_word * 128] ^= true;
            assert!(!tbl.table.satisfies(&z));
        }
        eprintln!(
            "FactLookup256Table: gates={} used_words={} out_word={} num_regs={}",
            tbl.table.gates.len(),
            tbl.table.gates.len().div_ceil(128),
            tbl.out_word,
            tbl.program.num_regs,
        );
    }

    #[test]
    fn test_keccak_f1600_gpu_witness_bit_exact() {
        let tbl = KeccakF1600Table::new();
        assert_eq!(tbl.table.r1cs.k_log, KeccakF1600Table::GPU_K_LOG);
        assert_eq!(tbl.table.r1cs.useful_bits, KeccakF1600Table::GPU_USEFUL_BITS);
        assert_eq!(tbl.out_word_start, KeccakF1600Table::GPU_OUT_WORD_START);
        assert_eq!(tbl.table.gates.len(), KeccakF1600Table::GPU_USEFUL_BITS);
        assert!(
            matches!(tbl.program.tape, ProgramTape::Compact { .. }),
            "KeccakF1600Table should also compile cleanly to ProgramTape::Compact"
        );

        // Exact Rust mirror of `cuda-ghash/keccak_witness.cuh::kec_pack_row_dense`
        let gpu_oracle = |input: &[u64; 25]| -> (Vec<(u64, u64)>, Vec<(u64, u64)>, Vec<(u64, u64)>) {
            let mut q = Vec::with_capacity(KeccakF1600Table::GPU_USEFUL_WORDS);
            let mut a = Vec::with_capacity(KeccakF1600Table::GPU_USEFUL_WORDS);
            let mut b = Vec::with_capacity(KeccakF1600Table::GPU_USEFUL_WORDS);
            let mut push = |zlo: u64, zhi: u64, alo: u64, ahi: u64, blo: u64, bhi: u64| {
                q.push((zlo, zhi));
                a.push((alo, ahi));
                b.push((blo, bhi));
            };

            let mut st = *input;
            for w in 0..12 {
                let (lo, hi) = (st[2 * w], st[2 * w + 1]);
                push(lo, hi, lo, hi, lo, hi);
            }
            push(st[24], 0, st[24], 0, st[24], !0u64);
            push(1, 0, 1, 0, !0u64, !0u64);

            for (r, &rc) in KECCAKF_RNDC.iter().enumerate() {
                let mut bc = [0u64; 5];
                for i in 0..5 {
                    bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
                }
                push(bc[0], bc[1], bc[0], bc[1], !0u64, !0u64);
                push(bc[2], bc[3], bc[2], bc[3], !0u64, !0u64);

                for i in 0..5 {
                    let d = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
                    for j in (0..25).step_by(5) {
                        st[j + i] ^= d;
                    }
                }
                let mut t = st[1];
                for step in 0..24 {
                    let j = KECCAKF_PILN[step];
                    let next = st[j];
                    st[j] = t.rotate_left(KECCAKF_ROTC[step]);
                    t = next;
                }

                let mut pend = Some((bc[4], bc[4], !0u64));
                for j in (0..25).step_by(5) {
                    let row_v = [st[j], st[j + 1], st[j + 2], st[j + 3], st[j + 4]];
                    for i in 0..5 {
                        let not_r1 = !row_v[(i + 1) % 5];
                        let rv2 = row_v[(i + 2) % 5];
                        let prod = not_r1 & rv2;
                        st[j + i] = row_v[i] ^ prod;
                        if let Some((pz, pa, pb)) = pend.take() {
                            push(pz, prod, pa, not_r1, pb, rv2);
                        } else {
                            pend = Some((prod, not_r1, rv2));
                        }
                    }
                }
                assert!(pend.is_none());
                st[0] ^= rc;

                if r == 5 || r == 11 || r == 17 {
                    for w in 0..12 {
                        let (lo, hi) = (st[2 * w], st[2 * w + 1]);
                        push(lo, hi, lo, hi, !0u64, !0u64);
                    }
                    push(st[24], 0, st[24], 0, !0u64, !0u64);
                }
            }
            for w in 0..12 {
                let (lo, hi) = (st[2 * w], st[2 * w + 1]);
                push(lo, hi, lo, hi, !0u64, !0u64);
            }
            push(st[24], 0, st[24], 0, !0u64, !0u64);
            assert_eq!(q.len(), KeccakF1600Table::GPU_USEFUL_WORDS);
            (q, a, b)
        };

        let mut seed = 0xC0FFEE_12345678u64;
        let mut next_u64 = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };

        for case in 0..8 {
            let input: [u64; 25] = if case == 0 {
                [0u64; 25]
            } else {
                std::array::from_fn(|_| next_u64())
            };
            let z_bits = tbl.witness(&input, None);
            assert!(tbl.table.satisfies(&z_bits), "KeccakF1600 R1CS unsatisfied case={case}");

            let mut native = input;
            keccak_f1600_native(&mut native);

            let (gq, ga, gb) = gpu_oracle(&input);
            for w in 0..KeccakF1600Table::GPU_USEFUL_WORDS {
                let (mut zlo, mut zhi, mut alo, mut ahi, mut blo, mut bhi) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
                for bit in 0..128 {
                    let g = w * 128 + bit;
                    let zv = z_bits[g];
                    let av = BooleanTable::eval(&tbl.table.r1cs.a_0.rows[g], &z_bits);
                    let bv = BooleanTable::eval(&tbl.table.r1cs.b_0.rows[g], &z_bits);
                    if bit < 64 {
                        if zv { zlo |= 1u64 << bit; }
                        if av { alo |= 1u64 << bit; }
                        if bv { blo |= 1u64 << bit; }
                    } else {
                        let s = bit - 64;
                        if zv { zhi |= 1u64 << s; }
                        if av { ahi |= 1u64 << s; }
                        if bv { bhi |= 1u64 << s; }
                    }
                }
                assert_eq!((zlo, zhi), gq[w], "KeccakF1600Gpu Q mismatch case={case} word={w}");
                assert_eq!((alo, ahi), ga[w], "KeccakF1600Gpu A mismatch case={case} word={w}");
                assert_eq!((blo, bhi), gb[w], "KeccakF1600Gpu B mismatch case={case} word={w}");
            }
            // Verify outputs match native keccak::f1600
            for lane in 0..25 {
                let w = KeccakF1600Table::GPU_OUT_WORD_START + lane / 2;
                let got = if lane % 2 == 0 { gq[w].0 } else { gq[w].1 };
                assert_eq!(got, native[lane], "KeccakF1600 output lane {lane} mismatch");
            }
        }
    }

    #[test]
    fn test_fused_ext2_slot_dot_small_crt_tables_soundness_and_compact_tape() {
        let crt_tbl = Fp64SmallCrtChunkTable::new();
        let dot_tbl = Fp64Ext2SlotDotTable::new();
        let red_tbl = Fp64CrtReduceTable::new();

        for (name, tbl, prog) in [
            ("Fp64SmallCrtChunk", &crt_tbl.table, &crt_tbl.program),
            ("Fp64Ext2SlotDot", &dot_tbl.table, &dot_tbl.program),
            ("Fp64CrtReduce", &red_tbl.table, &red_tbl.program),
        ] {
            let (compact, srcs) = match &prog.tape {
                ProgramTape::Compact { sources, .. } => (true, sources.len()),
                ProgramTape::Wide { sources, .. } => (false, sources.len()),
            };
            eprintln!(
                "{name:18}: k_log={:2} gates={:6} words={:4} regs={:5} in_regs={:5} srcs={:7} compact={compact}",
                tbl.r1cs.k_log,
                tbl.gates.len(),
                tbl.gates.len().div_ceil(128),
                prog.num_regs,
                prog.num_input_regs,
                srcs,
            );
            assert!(compact, "{name} MUST compile to ProgramTape::Compact!");
            assert!(tbl.r1cs.k_log <= 19, "{name} k_log={} exceeds 19!", tbl.r1cs.k_log);
        }

        // End-to-end 256-element (8-chunk) fused (c0, c1) x 4-col test:
        // Case 0: worst-case maximal boundary (`w = p - 1`, `x = p - 1`, `acc_prev = p - 1`)!
        // Case 1: deterministic random inputs.
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        let mut next_fp64 = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (z ^ (z >> 31)) % FP64_MODULUS
        };

        for case in 0..2usize {
            let mut acc_fp64 = [0u64; 8];
            let mut acc_ref = [0u64; 8];
            for lane in 0..8 {
                acc_fp64[lane] = if case == 0 { FP64_MODULUS - 1 } else { next_fp64() };
                acc_ref[lane] = acc_fp64[lane];
            }

            let mut acc_crt_odd = [0u128; 8];
            let mut acc_crt_pow2 = 0u128;
            let mut dot_u192 = [(0u64, 0u128); 8];

            for chunk in 0..SMALL_CRT_CHUNKS_PER_FLUSH {
                let mut x_vals = [[0u64; SMALL_CRT_M]; 2];
                let mut w_vals = [[0u64; SMALL_CRT_M]; 4];
                for j in 0..SMALL_CRT_M {
                    for c in 0..2 {
                        x_vals[c][j] = if case == 0 { FP64_MODULUS - 1 } else { next_fp64() };
                    }
                    for r in 0..4 {
                        w_vals[r][j] = if case == 0 { FP64_MODULUS - 1 } else { next_fp64() };
                    }
                }

                // 1. Run Fp64SmallCrtChunk for c0 and c1
                let (x0_odd, x0_m16, bx0_odd, bx0_p2, _, _) = Fp64SmallCrtChunkTable::advice(&x_vals[0]);
                let (x1_odd, x1_m16, bx1_odd, bx1_p2, _, _) = Fp64SmallCrtChunkTable::advice(&x_vals[1]);
                if chunk == 0 {
                    let mut z_crt = crt_tbl.witness(&x_vals[0]);
                    assert!(crt_tbl.table.satisfies(&z_crt), "SmallCrtChunk failed case={case}");
                    // Tamper output residue bit -> must reject!
                    z_crt[Fp64SmallCrtChunkTable::X_CRT_ODD_START * 128] ^= true;
                    assert!(!crt_tbl.table.satisfies(&z_crt));
                }

                // 2. Precompute public w_crt_odd, w_mod16, bw_odd, bw_pow2
                let mut w_crt_odd = [[0u128; SMALL_CRT_M]; 4];
                let mut w_mod16 = [[0u128; 4]; 4];
                let mut bw_odd = [0u128; 4];
                let mut bw_pow2 = 0u64;
                for r in 0..4 {
                    for j in 0..SMALL_CRT_M {
                        w_crt_odd[r][j] = small_crt_pack_odd_u64(w_vals[r][j]);
                    }
                    for g in 0..4 {
                        let vals: [u16; 8] = std::array::from_fn(|k| w_vals[r][g * 8 + k] as u16);
                        w_mod16[r][g] = small_crt_pack_8x16(vals);
                    }
                    let (bo, bp2) = small_crt_chunk_bias(&w_vals[r]);
                    bw_odd[r] = bo;
                    bw_pow2 |= (bp2 as u64) << (r * 16);
                }

                // 3. Run Fp64Ext2SlotDot
                let x_crt_odd = [x0_odd, x1_odd];
                let x_mod16 = [x0_m16, x1_m16];
                let bx_odd = [bx0_odd, bx1_odd];
                let bx_pow2 = [bx0_p2, bx1_p2];
                let (next_odd, next_pow2, _) = Fp64Ext2SlotDotTable::advice(
                    &x_crt_odd, &x_mod16, &bx_odd, &bx_pow2, &w_crt_odd, &w_mod16, &bw_odd,
                    bw_pow2, &acc_crt_odd, acc_crt_pow2,
                );
                if chunk == 0 || chunk == SMALL_CRT_CHUNKS_PER_FLUSH - 1 {
                    let mut z_dot = dot_tbl.witness(
                        &x_crt_odd, &x_mod16, &bx_odd, &bx_pow2, &w_crt_odd, &w_mod16, &bw_odd,
                        bw_pow2, &acc_crt_odd, acc_crt_pow2,
                    );
                    assert!(dot_tbl.table.satisfies(&z_dot), "Ext2SlotDot failed case={case} chunk={chunk}");
                    // Tamper output -> must reject!
                    z_dot[Fp64Ext2SlotDotTable::ACC_OUT_ODD_START * 128] ^= true;
                    assert!(!dot_tbl.table.satisfies(&z_dot));
                }
                acc_crt_odd = next_odd;
                acc_crt_pow2 = next_pow2;

                for r in 0..4 {
                    for c in 0..2 {
                        let lane = r * 2 + c;
                        for j in 0..SMALL_CRT_M {
                            add_u192(&mut dot_u192[lane], (w_vals[r][j] as u128) * (x_vals[c][j] as u128));
                            acc_ref[lane] = fp64_add(acc_ref[lane], fp64_mul(w_vals[r][j], x_vals[c][j]));
                        }
                    }
                }
            }

            // 4. Reduce all 8 lanes after 256 MACs with Fp64CrtReduceTable
            let (acc_next, _, _) = Fp64CrtReduceTable::advice(&acc_fp64, &dot_u192, &acc_crt_odd);
            assert_eq!(acc_next, acc_ref, "Fp64CrtReduce mismatch case={case}");
            let mut z_red = red_tbl.witness(&acc_fp64, &dot_u192, &acc_crt_odd, acc_crt_pow2);
            assert!(red_tbl.table.satisfies(&z_red), "CrtReduce R1CS failed case={case}");
            // Tamper acc_next bit -> must reject!
            z_red[Fp64CrtReduceTable::ACC_NEXT_START * 128] ^= true;
            assert!(!red_tbl.table.satisfies(&z_red));
        }
    }

    #[test]
    fn test_pure_csa_karatsuba_fp64_mul_tables_soundness_and_layout() {
        let mul1 = Fp64PseudoMersenneMulTable::new();
        let mul2 = Fp64Mul2Table::new();
        let ext2 = Fp64Ext2MulTable::new();
        let slot = Fp64SlotDotTable::new();
        let ext2_slot = Fp64Ext2SlotDotTable::new();

        for (name, tbl, prog) in [
            ("Fp64PseudoMersenneMul", &mul1.table, &mul1.program),
            ("Fp64Mul2", &mul2.table, &mul2.program),
            ("Fp64Ext2Mul", &ext2.table, &ext2.program),
            ("Fp64SlotDot", &slot.table, &slot.program),
            ("Fp64Ext2SlotDot", &ext2_slot.table, &ext2_slot.program),
        ] {
            let (compact, srcs) = match &prog.tape {
                ProgramTape::Compact { sources, .. } => (true, sources.len()),
                ProgramTape::Wide { sources, .. } => (false, sources.len()),
            };
            eprintln!(
                "[LAYOUT] {name:22}: k_log={:2} gates={:6} used_cols={:4} regs={:5} in_regs={:5} in_u32s={:4} one_gate={:6} one_reg={:5} srcs={:7} compact={compact}",
                tbl.r1cs.k_log,
                tbl.gates.len(),
                tbl.gates.len().div_ceil(128),
                prog.num_regs,
                prog.num_input_regs,
                prog.num_input_regs.div_ceil(32),
                tbl.one,
                prog.input_regs[tbl.one],
                srcs,
            );
            assert!(compact, "{name} must compile to Compact tape");
        }

        // Verify exact input_regs ranges for the 3 Fp64 mul tables.
        let check_contig = |name: &str, prog: &GateProgram, base: usize, len: usize, reg0: u32| {
            for i in 0..len {
                assert_eq!(
                    prog.input_regs[base + i],
                    reg0 + i as u32,
                    "{name}: non-contiguous input_reg at gate {}",
                    base + i
                );
            }
        };
        check_contig("Fp64Mul.a", &mul1.program, 0, 64, 0);
        check_contig("Fp64Mul.b", &mul1.program, 128, 64, 64);
        check_contig("Fp64Mul.c", &mul1.program, 256, 64, 128);
        check_contig("Fp64Mul.q", &mul1.program, Fp64PseudoMersenneMulTable::QUOTIENT_BIT, 64, 192);
        assert_eq!(mul1.program.input_regs[mul1.table.one], 256);
        assert_eq!(mul1.program.num_input_regs, 257);

        check_contig("Fp64Mul2.a0", &mul2.program, 0, 64, 0);
        check_contig("Fp64Mul2.b0", &mul2.program, 128, 64, 64);
        check_contig("Fp64Mul2.a1", &mul2.program, 256, 64, 128);
        check_contig("Fp64Mul2.b1", &mul2.program, 384, 64, 192);
        check_contig("Fp64Mul2.c0", &mul2.program, 512, 64, 256);
        check_contig("Fp64Mul2.c1", &mul2.program, 640, 64, 320);
        check_contig("Fp64Mul2.q0", &mul2.program, Fp64Mul2Table::QUOTIENT0_BIT, 64, 384);
        check_contig("Fp64Mul2.q1", &mul2.program, Fp64Mul2Table::QUOTIENT1_BIT, 64, 448);
        assert_eq!(mul2.program.input_regs[mul2.table.one], 512);
        assert_eq!(mul2.program.num_input_regs, 513);

        check_contig("Fp64Ext2Mul.a0", &ext2.program, 0, 64, 0);
        check_contig("Fp64Ext2Mul.a1", &ext2.program, 128, 64, 64);
        check_contig("Fp64Ext2Mul.b0", &ext2.program, 256, 64, 128);
        check_contig("Fp64Ext2Mul.b1", &ext2.program, 384, 64, 192);
        check_contig("Fp64Ext2Mul.c0", &ext2.program, 512, 64, 256);
        check_contig("Fp64Ext2Mul.c1", &ext2.program, 640, 64, 320);
        check_contig("Fp64Ext2Mul.q0", &ext2.program, Fp64Ext2MulTable::Q0_BIT, 66, 384);
        check_contig("Fp64Ext2Mul.q1", &ext2.program, Fp64Ext2MulTable::Q1_BIT, 65, 450);
        assert_eq!(ext2.program.input_regs[ext2.table.one], 515);
        assert_eq!(ext2.program.num_input_regs, 516);

        let edge = [
            0u64,
            1,
            2,
            58,
            59,
            60,
            (1u64 << 32) - 1,
            1u64 << 32,
            (1u64 << 63) - 1,
            1u64 << 63,
            FP64_MODULUS - 2,
            FP64_MODULUS - 1,
        ];
        let mut seed = 0xDEAD_BEEF_CAFE_0123u64;
        let mut next_fp64 = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (z ^ (z >> 31)) % FP64_MODULUS
        };

        // 1. Fp64PseudoMersenneMul completeness + tamper checks
        for &a in &edge {
            for &b in &edge {
                let z = mul1.witness(a, b, None, None);
                assert!(mul1.table.satisfies(&z), "Fp64Mul failed for a={a} b={b}");
            }
        }
        for _ in 0..32 {
            let a = next_fp64();
            let b = next_fp64();
            let (q, c) = Fp64PseudoMersenneMulTable::advice(a, b);
            assert!(mul1.table.satisfies(&mul1.witness(a, b, None, None)));
            assert!(!mul1.table.satisfies(&mul1.witness(a, b, Some(c ^ 1), None)));
            assert!(!mul1.table.satisfies(&mul1.witness(a, b, None, Some(q ^ 1))));
            assert!(!mul1.table.satisfies(&mul1.witness(a, b, None, Some(FP64_MODULUS))));
            assert!(!mul1.table.satisfies(&mul1.witness(a, b, None, Some(u64::MAX))));
        }
        assert!(!mul1.table.satisfies(&mul1.witness(FP64_MODULUS, 1, Some(0), Some(1))));
        assert!(!mul1.table.satisfies(&mul1.witness(1, FP64_MODULUS, Some(0), Some(1))));
        assert!(!mul1.table.satisfies(&mul1.witness(FP64_MODULUS - 1, FP64_MODULUS - 1, Some(FP64_MODULUS), None)));

        // 2. Fp64Mul2 completeness + tamper checks
        let fill_mul2 = |a0: u64, b0: u64, a1: u64, b1: u64, q0_ov: Option<u64>, c1_ov: Option<u64>| -> Vec<bool> {
            let (q0_adv, c0) = Fp64PseudoMersenneMulTable::advice(a0, b0);
            let (q1, c1_adv) = Fp64PseudoMersenneMulTable::advice(a1, b1);
            let q0 = q0_ov.unwrap_or(q0_adv);
            let c1 = c1_ov.unwrap_or(c1_adv);
            let mut z = vec![false; mul2.table.r1cs.k()];
            for bit in 0..64 {
                z[bit] = (a0 >> bit) & 1 != 0;
                z[128 + bit] = (b0 >> bit) & 1 != 0;
                z[256 + bit] = (a1 >> bit) & 1 != 0;
                z[384 + bit] = (b1 >> bit) & 1 != 0;
                z[512 + bit] = (c0 >> bit) & 1 != 0;
                z[640 + bit] = (c1 >> bit) & 1 != 0;
                z[Fp64Mul2Table::QUOTIENT0_BIT + bit] = (q0 >> bit) & 1 != 0;
                z[Fp64Mul2Table::QUOTIENT1_BIT + bit] = (q1 >> bit) & 1 != 0;
            }
            mul2.table.fill(&mut z);
            z
        };
        for &x in &edge {
            assert!(mul2.table.satisfies(&fill_mul2(x, FP64_MODULUS - 1, FP64_MODULUS - 1, x, None, None)));
        }
        assert!(!mul2.table.satisfies(&fill_mul2(FP64_MODULUS - 1, FP64_MODULUS - 1, 3, 5, Some(u64::MAX), None)));
        assert!(!mul2.table.satisfies(&fill_mul2(3, 5, 7, 11, None, Some(78))));

        // 3. Fp64Ext2Mul completeness + tamper checks
        for &a0 in &[0u64, 1, (1u64 << 63) - 1, FP64_MODULUS - 2, FP64_MODULUS - 1] {
            for &a1 in &[0u64, 1, FP64_MODULUS - 1] {
                for &b0 in &[0u64, 1, FP64_MODULUS - 1] {
                    for &b1 in &[0u64, 1, FP64_MODULUS - 1] {
                        let z = ext2.witness(a0, a1, b0, b1);
                        assert!(
                            ext2.table.satisfies(&z),
                            "Fp64Ext2Mul failed for ({a0},{a1})*({b0},{b1})"
                        );
                    }
                }
            }
        }
        for _ in 0..32 {
            let (a0, a1, b0, b1) = (next_fp64(), next_fp64(), next_fp64(), next_fp64());
            let mut z = ext2.witness(a0, a1, b0, b1);
            assert!(ext2.table.satisfies(&z));
            for flip_bit in [
                512,
                640,
                Fp64Ext2MulTable::Q0_BIT,
                Fp64Ext2MulTable::Q0_BIT + 65,
                Fp64Ext2MulTable::Q1_BIT,
                Fp64Ext2MulTable::Q1_BIT + 64,
            ] {
                z[flip_bit] ^= true;
                assert!(!ext2.table.satisfies(&z), "Fp64Ext2Mul accepted tamper at bit {flip_bit}");
                z[flip_bit] ^= true;
            }
        }
    }

    #[test]
    fn test_all_pq_tables_compile_to_compact_gpu_tape() {
        let tables = crate::circuit::PqTables::new();
        for kind in crate::circuit::TableKind::ALL {
            if kind == crate::circuit::TableKind::Blake3 {
                continue;
            }
            let (prog, _, gates_len) = crate::backend::program_for_kind(&tables, kind);
            assert!(
                matches!(prog.tape, ProgramTape::Compact { .. })
                    && gates_len > 0
                    && prog.num_regs > 0
                    && prog.num_input_regs > 0,
                "Table {:?} MUST compile to ProgramTape::Compact for zero-fallback GPU packing (num_regs={}, input_regs={}, gates={})",
                kind,
                prog.num_regs,
                prog.num_input_regs,
                gates_len,
            );
        }
    }
}
