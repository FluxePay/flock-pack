use ark_bn254::{Config as Bn254Config, Fq, Fq12, Fq2, Fq6, FqConfig};
use ark_ec::bn::BnConfig;
use ark_ff::{BigInt, Field, MontConfig, Zero};
use std::marker::PhantomData;

/// BN254 base field modulus `q` in little-endian 64-bit limbs.
pub(crate) const Q: [u64; 4] = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// `-q^{-1} mod 2^64` for Montgomery reduction.
pub(crate) const INV: u64 = 0x87d2_0782_e486_6389;

const _: () = {
    assert!(Q[0] == FqConfig::MODULUS.0[0]);
    assert!(Q[1] == FqConfig::MODULUS.0[1]);
    assert!(Q[2] == FqConfig::MODULUS.0[2]);
    assert!(Q[3] == FqConfig::MODULUS.0[3]);
    assert!(INV == FqConfig::INV);
};

#[inline(always)]
pub(crate) fn fq_from_limbs(limbs: [u64; 4]) -> Fq {
    ark_ff::Fp(BigInt(limbs), PhantomData)
}

#[inline(always)]
pub(crate) fn fq_limbs(a: Fq) -> [u64; 4] {
    (a.0).0
}

// ============================================================================
// Portable limb kernels (always compiled for fallback and differential testing)
// ============================================================================

#[allow(dead_code)]
pub(crate) mod portable {
    use super::{INV, Q};

    #[inline(always)]
    pub(crate) fn cond_sub_4(a: [u64; 4], m: [u64; 4]) -> [u64; 4] {
        let mut d = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (t, b1) = a[i].overflowing_sub(m[i]);
            let (r, b2) = t.overflowing_sub(borrow);
            d[i] = r;
            borrow = (b1 as u64) + (b2 as u64);
        }
        let mask = 0u64.wrapping_sub(borrow);
        [
            (d[0] & !mask) | (a[0] & mask),
            (d[1] & !mask) | (a[1] & mask),
            (d[2] & !mask) | (a[2] & mask),
            (d[3] & !mask) | (a[3] & mask),
        ]
    }

    #[inline(always)]
    pub(crate) fn fq_add_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let s = (a[i] as u128) + (b[i] as u128) + carry;
            out[i] = s as u64;
            carry = s >> 64;
        }
        cond_sub_4(out, Q)
    }

    #[inline(always)]
    pub(crate) fn fq_double_limbs(a: [u64; 4]) -> [u64; 4] {
        fq_add_limbs(a, a)
    }

    #[inline(always)]
    pub(crate) fn fq_sub_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let mut d = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (t, b1) = a[i].overflowing_sub(b[i]);
            let (r, b2) = t.overflowing_sub(borrow);
            d[i] = r;
            borrow = (b1 as u64) + (b2 as u64);
        }
        let mask = 0u64.wrapping_sub(borrow);
        let mut carry = 0u128;
        for i in 0..4 {
            let s = (d[i] as u128) + ((Q[i] & mask) as u128) + carry;
            d[i] = s as u64;
            carry = s >> 64;
        }
        d
    }

    #[inline(always)]
    pub(crate) fn fq_neg_limbs(a: [u64; 4]) -> [u64; 4] {
        let nz = a[0] | a[1] | a[2] | a[3];
        if nz == 0 {
            [0; 4]
        } else {
            let mut d = [0u64; 4];
            let mut borrow = 0u64;
            for i in 0..4 {
                let (t, b1) = Q[i].overflowing_sub(a[i]);
                let (r, b2) = t.overflowing_sub(borrow);
                d[i] = r;
                borrow = (b1 as u64) + (b2 as u64);
            }
            d
        }
    }

    #[inline(always)]
    pub(crate) fn fq_mul_limbs(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut r = [0u64; 4];
        for i in 0..4 {
            let bi = b[i] as u128;
            let mut c1 = 0u128;
            for j in 0..4 {
                let acc = (r[j] as u128) + (a[j] as u128) * bi + c1;
                r[j] = acc as u64;
                c1 = acc >> 64;
            }
            let k = r[0].wrapping_mul(INV) as u128;
            let mut c2 = ((r[0] as u128) + k * (Q[0] as u128)) >> 64;
            for j in 1..4 {
                let acc = (r[j] as u128) + k * (Q[j] as u128) + c2;
                r[j - 1] = acc as u64;
                c2 = acc >> 64;
            }
            r[3] = (c1 as u64) + (c2 as u64);
        }
        cond_sub_4(r, Q)
    }

    #[inline(always)]
    pub(crate) fn dot2_cios(a: &[[u64; 4]; 2], b: &[[u64; 4]; 2]) -> [u64; 4] {
        let mut r = [0u64; 4];
        for i in 0..4 {
            let mut c1 = 0u64;
            for t in 0..2 {
                let bi = b[t][i] as u128;
                let mut carry = 0u128;
                for j in 0..4 {
                    let acc = (r[j] as u128) + (a[t][j] as u128) * bi + carry;
                    r[j] = acc as u64;
                    carry = acc >> 64;
                }
                c1 += carry as u64;
            }
            let k = r[0].wrapping_mul(INV) as u128;
            let mut c2 = ((r[0] as u128) + k * (Q[0] as u128)) >> 64;
            for j in 1..4 {
                let acc = (r[j] as u128) + k * (Q[j] as u128) + c2;
                r[j - 1] = acc as u64;
                c2 = acc >> 64;
            }
            r[3] = c1 + (c2 as u64);
        }
        cond_sub_4(r, Q)
    }

    #[inline(always)]
    pub(crate) fn dot4_cios(
        a01: &[[u64; 4]; 2],
        a23: &[[u64; 4]; 2],
        b: &[[u64; 4]; 4],
    ) -> [u64; 4] {
        let a = [&a01[0], &a01[1], &a23[0], &a23[1]];
        let mut r = [0u64; 4];
        for i in 0..4 {
            let mut c1 = 0u64;
            for t in 0..4 {
                let bi = b[t][i] as u128;
                let mut carry = 0u128;
                for j in 0..4 {
                    let acc = (r[j] as u128) + (a[t][j] as u128) * bi + carry;
                    r[j] = acc as u64;
                    carry = acc >> 64;
                }
                c1 += carry as u64;
            }
            let k = r[0].wrapping_mul(INV) as u128;
            let mut c2 = ((r[0] as u128) + k * (Q[0] as u128)) >> 64;
            for j in 1..4 {
                let acc = (r[j] as u128) + k * (Q[j] as u128) + c2;
                r[j - 1] = acc as u64;
                c2 = acc >> 64;
            }
            r[3] = c1 + (c2 as u64);
        }
        cond_sub_4(r, Q)
    }
}

// ============================================================================
// x86_64 BMI2+ADX branchless inline assembly kernels (all register-resident)
// ============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2", target_feature = "adx"))]
mod x86_64_asm {
    use super::Q;
    use core::arch::asm;

    #[inline(always)]
    pub(crate) fn fq_add_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let mut s0 = a[0];
        let mut s1 = a[1];
        let mut s2 = a[2];
        let mut s3 = a[3];
        // SAFETY: Reads `b` and `Q` (4 u64s each); branchless add mod Q in registers.
        unsafe {
            asm!(
                "add {s0}, [{b}]",
                "adc {s1}, [{b} + 8]",
                "adc {s2}, [{b} + 16]",
                "adc {s3}, [{b} + 24]",
                "mov {d0}, {s0}",
                "mov {d1}, {s1}",
                "mov {d2}, {s2}",
                "mov {d3}, {s3}",
                "sub {d0}, [{q}]",
                "sbb {d1}, [{q} + 8]",
                "sbb {d2}, [{q} + 16]",
                "sbb {d3}, [{q} + 24]",
                "cmovnc {s0}, {d0}",
                "cmovnc {s1}, {d1}",
                "cmovnc {s2}, {d2}",
                "cmovnc {s3}, {d3}",
                b = in(reg) b.as_ptr(),
                q = in(reg) Q.as_ptr(),
                s0 = inout(reg) s0,
                s1 = inout(reg) s1,
                s2 = inout(reg) s2,
                s3 = inout(reg) s3,
                d0 = out(reg) _,
                d1 = out(reg) _,
                d2 = out(reg) _,
                d3 = out(reg) _,
                options(pure, readonly, nostack),
            );
        }
        [s0, s1, s2, s3]
    }

    #[inline(always)]
    pub(crate) fn fq_double_limbs(a: [u64; 4]) -> [u64; 4] {
        let mut s0 = a[0];
        let mut s1 = a[1];
        let mut s2 = a[2];
        let mut s3 = a[3];
        // SAFETY: Reads `Q` (4 u64s); branchless double mod Q in registers.
        unsafe {
            asm!(
                "add {s0}, {s0}",
                "adc {s1}, {s1}",
                "adc {s2}, {s2}",
                "adc {s3}, {s3}",
                "mov {d0}, {s0}",
                "mov {d1}, {s1}",
                "mov {d2}, {s2}",
                "mov {d3}, {s3}",
                "sub {d0}, [{q}]",
                "sbb {d1}, [{q} + 8]",
                "sbb {d2}, [{q} + 16]",
                "sbb {d3}, [{q} + 24]",
                "cmovnc {s0}, {d0}",
                "cmovnc {s1}, {d1}",
                "cmovnc {s2}, {d2}",
                "cmovnc {s3}, {d3}",
                q = in(reg) Q.as_ptr(),
                s0 = inout(reg) s0,
                s1 = inout(reg) s1,
                s2 = inout(reg) s2,
                s3 = inout(reg) s3,
                d0 = out(reg) _,
                d1 = out(reg) _,
                d2 = out(reg) _,
                d3 = out(reg) _,
                options(pure, readonly, nostack),
            );
        }
        [s0, s1, s2, s3]
    }

    #[inline(always)]
    pub(crate) fn fq_sub_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let mut a0 = a[0];
        let mut a1 = a[1];
        let mut a2 = a[2];
        let mut a3 = a[3];
        // SAFETY: Reads `b` and `Q` (4 u64s each); branchless sub mod Q in registers.
        unsafe {
            asm!(
                "sub {a0}, [{b}]",
                "sbb {a1}, [{b} + 8]",
                "sbb {a2}, [{b} + 16]",
                "sbb {a3}, [{b} + 24]",
                "sbb {mask}, {mask}",
                "mov {t0}, [{q}]",
                "mov {t1}, [{q} + 8]",
                "mov {t2}, [{q} + 16]",
                "mov {t3}, [{q} + 24]",
                "and {t0}, {mask}",
                "and {t1}, {mask}",
                "and {t2}, {mask}",
                "and {t3}, {mask}",
                "add {a0}, {t0}",
                "adc {a1}, {t1}",
                "adc {a2}, {t2}",
                "adc {a3}, {t3}",
                b = in(reg) b.as_ptr(),
                q = in(reg) Q.as_ptr(),
                a0 = inout(reg) a0,
                a1 = inout(reg) a1,
                a2 = inout(reg) a2,
                a3 = inout(reg) a3,
                mask = out(reg) _,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                t3 = out(reg) _,
                options(pure, readonly, nostack),
            );
        }
        [a0, a1, a2, a3]
    }

    #[inline(always)]
    pub(crate) fn fq_neg_limbs(a: [u64; 4]) -> [u64; 4] {
        let mut d0: u64;
        let mut d1: u64;
        let mut d2: u64;
        let mut d3: u64;
        // SAFETY: Reads `a` and `Q` (4 u64s each); branchless negation mod Q.
        unsafe {
            asm!(
                "mov {d0}, [{q}]",
                "mov {d1}, [{q} + 8]",
                "mov {d2}, [{q} + 16]",
                "mov {d3}, [{q} + 24]",
                "sub {d0}, [{a}]",
                "sbb {d1}, [{a} + 8]",
                "sbb {d2}, [{a} + 16]",
                "sbb {d3}, [{a} + 24]",
                "mov {nz}, [{a}]",
                "or {nz}, [{a} + 8]",
                "or {nz}, [{a} + 16]",
                "or {nz}, [{a} + 24]",
                "xor {z:e}, {z:e}",
                "test {nz}, {nz}",
                "cmovz {d0}, {z}",
                "cmovz {d1}, {z}",
                "cmovz {d2}, {z}",
                "cmovz {d3}, {z}",
                a = in(reg) a.as_ptr(),
                q = in(reg) Q.as_ptr(),
                d0 = out(reg) d0,
                d1 = out(reg) d1,
                d2 = out(reg) d2,
                d3 = out(reg) d3,
                nz = out(reg) _,
                z = out(reg) _,
                options(pure, readonly, nostack),
            );
        }
        [d0, d1, d2, d3]
    }

    /// Branchless no-carry CIOS Montgomery multiplication for canonical `a, b < Q`.
    #[inline(always)]
    pub(crate) fn fq_mul_limbs(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut r0: u64;
        let mut r1: u64;
        let mut r2: u64;
        let mut r3: u64;
        // SAFETY: Reads `a`, `b`, `Q` (4 u64s each); computes CIOS Montgomery mul mod Q.
        unsafe {
            asm!(
                // Iter 0: r = a * b[0], then reduce -> (r1, r2, r3, c1)
                "mov rdx, [{b}]",
                "mulx {r1}, {r0}, [{a}]",
                "mulx {r2}, {lo}, [{a} + 8]",
                "add {r1}, {lo}",
                "mulx {r3}, {lo}, [{a} + 16]",
                "adc {r2}, {lo}",
                "mulx {c1}, {lo}, [{a} + 24]",
                "adc {r3}, {lo}",
                "adc {c1}, 0",

                "mov rdx, {r0}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                // Iter 1: active (r1, r2, r3, c1), top r0 -> (r2, r3, c1, r0)
                "xor {r0:e}, {r0:e}",
                "mov rdx, [{b} + 8]",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, {r1}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                // Iter 2: active (r2, r3, c1, r0), top r1 -> (r3, c1, r0, r1)
                "xor {r1:e}, {r1:e}",
                "mov rdx, [{b} + 16]",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, {r2}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                // Iter 3: active (r3, c1, r0, r1), top r2 -> (c1, r0, r1, r2)
                "xor {r2:e}, {r2:e}",
                "mov rdx, [{b} + 24]",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, {r3}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                // Branchless conditional subtraction of Q on (c1, r0, r1, r2)
                "mov {lo}, {c1}",
                "mov {hi}, {r0}",
                "mov {r3}, {r1}",
                "mov rdx, {r2}",
                "sub {lo}, [{q}]",
                "sbb {hi}, [{q} + 8]",
                "sbb {r3}, [{q} + 16]",
                "sbb rdx, [{q} + 24]",
                "cmovnc {c1}, {lo}",
                "cmovnc {r0}, {hi}",
                "cmovnc {r1}, {r3}",
                "cmovnc {r2}, rdx",

                "mov {r3}, {r2}",
                "mov {r2}, {r1}",
                "mov {r1}, {r0}",
                "mov {r0}, {c1}",

                a = in(reg) a.as_ptr(),
                b = in(reg) b.as_ptr(),
                q = in(reg) Q.as_ptr(),
                r0 = out(reg) r0,
                r1 = out(reg) r1,
                r2 = out(reg) r2,
                r3 = out(reg) r3,
                c1 = out(reg) _,
                hi = out(reg) _,
                lo = out(reg) _,
                out("rdx") _,
                options(pure, readonly, nostack),
            );
        }
        [r0, r1, r2, r3]
    }

    /// Interleaved no-carry CIOS 2-term Montgomery dot product:
    /// `(a[0]*b[0] + a[1]*b[1]) * R^{-1} mod Q` in 48 `mulx` + 4 `imul` and 0 stack buffers.
    /// Safe for all canonical inputs `< Q` since `3*Q < 2^256` and output `< 1.38*Q < 2*Q`.
    #[inline(always)]
    pub(crate) fn dot2_cios(a: &[[u64; 4]; 2], b: &[[u64; 4]; 2]) -> [u64; 4] {
        let mut r0: u64;
        let mut r1: u64;
        let mut r2: u64;
        let mut r3: u64;
        // SAFETY: Reads `a` (8 u64s), `b` (8 u64s), and `Q` (4 u64s); all arithmetic in registers.
        unsafe {
            asm!(
                // Iter 0: init with a[0]*b[0][0], add a[1]*b[1][0], reduce -> (r1, r2, r3, c1)
                "mov rdx, [{b}]",
                "mulx {r1}, {r0}, [{a}]",
                "mulx {r2}, {lo}, [{a} + 8]",
                "add {r1}, {lo}",
                "mulx {r3}, {lo}, [{a} + 16]",
                "adc {r2}, {lo}",
                "mulx {c1}, {lo}, [{a} + 24]",
                "adc {r3}, {lo}",
                "adc {c1}, 0",

                "mov rdx, [{b} + 32]",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{a} + 32]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 40]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a} + 48]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 56]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                "mov rdx, {r0}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                // Iter 1: active (r1, r2, r3, c1), top r0 -> (r2, r3, c1, r0)
                "xor {r0:e}, {r0:e}",
                "mov rdx, [{b} + 8]",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, [{b} + 40]",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{a} + 32]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a} + 40]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 48]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 56]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, {r1}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                // Iter 2: active (r2, r3, c1, r0), top r1 -> (r3, c1, r0, r1)
                "xor {r1:e}, {r1:e}",
                "mov rdx, [{b} + 16]",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, [{b} + 48]",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{a} + 32]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a} + 40]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 48]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a} + 56]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, {r2}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                // Iter 3: active (r3, c1, r0, r1), top r2 -> (c1, r0, r1, r2)
                "xor {r2:e}, {r2:e}",
                "mov rdx, [{b} + 24]",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, [{b} + 56]",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{a} + 32]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 40]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a} + 48]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a} + 56]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, {r3}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                // Branchless conditional subtraction of Q on (c1, r0, r1, r2)
                "mov {lo}, {c1}",
                "mov {hi}, {r0}",
                "mov {r3}, {r1}",
                "mov rdx, {r2}",
                "sub {lo}, [{q}]",
                "sbb {hi}, [{q} + 8]",
                "sbb {r3}, [{q} + 16]",
                "sbb rdx, [{q} + 24]",
                "cmovnc {c1}, {lo}",
                "cmovnc {r0}, {hi}",
                "cmovnc {r1}, {r3}",
                "cmovnc {r2}, rdx",

                "mov {r3}, {r2}",
                "mov {r2}, {r1}",
                "mov {r1}, {r0}",
                "mov {r0}, {c1}",

                a = in(reg) a.as_ptr(),
                b = in(reg) b.as_ptr(),
                q = in(reg) Q.as_ptr(),
                r0 = out(reg) r0,
                r1 = out(reg) r1,
                r2 = out(reg) r2,
                r3 = out(reg) r3,
                c1 = out(reg) _,
                hi = out(reg) _,
                lo = out(reg) _,
                out("rdx") _,
                options(pure, readonly, nostack),
            );
        }
        [r0, r1, r2, r3]
    }

    /// Interleaved no-carry CIOS 4-term Montgomery dot product:
    /// `(a01[0]*b[0] + a01[1]*b[1] + a23[0]*b[2] + a23[1]*b[3]) * R^{-1} mod Q`
    /// in 80 `mulx` + 4 `imul` and 0 stack buffers.
    /// Safe for all canonical inputs `< Q` since `5*Q < 0.946 * 2^256` and output `< 1.76*Q < 2*Q`.
    #[inline(always)]
    pub(crate) fn dot4_cios(
        a01: &[[u64; 4]; 2],
        a23: &[[u64; 4]; 2],
        b: &[[u64; 4]; 4],
    ) -> [u64; 4] {
        let mut r0: u64;
        let mut r1: u64;
        let mut r2: u64;
        let mut r3: u64;
        // SAFETY: Reads `a01` (8 u64s), `a23` (8 u64s), `b` (16 u64s), and `Q` (4 u64s).
        unsafe {
            asm!(
                // ==================== Iter 0: active (r0, r1, r2, r3), top c1 ====================
                "mov rdx, [{b}]",
                "mulx {r1}, {r0}, [{a01}]",
                "mulx {r2}, {lo}, [{a01} + 8]",
                "add {r1}, {lo}",
                "mulx {r3}, {lo}, [{a01} + 16]",
                "adc {r2}, {lo}",
                "mulx {c1}, {lo}, [{a01} + 24]",
                "adc {r3}, {lo}",
                "adc {c1}, 0",

                "mov rdx, [{b} + 32]",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{a01} + 32]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 40]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 48]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 56]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                "mov rdx, [{b} + 64]",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{a23}]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 8]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 16]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 24]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                "mov rdx, [{b} + 96]",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{a23} + 32]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 40]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 48]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 56]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                "mov rdx, {r0}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r0}, {r0}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r3}, {lo}",
                "mov {lo}, 0",
                "adox {c1}, {hi}",
                "adcx {c1}, {lo}",

                // ==================== Iter 1: active (r1, r2, r3, c1), top r0 ====================
                "xor {r0:e}, {r0:e}",
                "mov rdx, [{b} + 8]",
                "mulx {hi}, {lo}, [{a01}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, [{b} + 40]",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{a01} + 32]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 40]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 48]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 56]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, [{b} + 72]",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{a23}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, [{b} + 104]",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{a23} + 32]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 40]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 48]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 56]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                "mov rdx, {r1}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r1}, {r1}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r1}, {lo}",
                "adox {r2}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {c1}, {lo}",
                "mov {lo}, 0",
                "adox {r0}, {hi}",
                "adcx {r0}, {lo}",

                // ==================== Iter 2: active (r2, r3, c1, r0), top r1 ====================
                "xor {r1:e}, {r1:e}",
                "mov rdx, [{b} + 16]",
                "mulx {hi}, {lo}, [{a01}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, [{b} + 48]",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{a01} + 32]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 40]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 48]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 56]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, [{b} + 80]",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{a23}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, [{b} + 112]",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{a23} + 32]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 40]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 48]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 56]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                "mov rdx, {r2}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r2}, {r2}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r2}, {lo}",
                "adox {r3}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r0}, {lo}",
                "mov {lo}, 0",
                "adox {r1}, {hi}",
                "adcx {r1}, {lo}",

                // ==================== Iter 3: active (r3, c1, r0, r1), top r2 ====================
                "xor {r2:e}, {r2:e}",
                "mov rdx, [{b} + 24]",
                "mulx {hi}, {lo}, [{a01}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, [{b} + 56]",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{a01} + 32]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 40]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 48]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a01} + 56]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, [{b} + 88]",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{a23}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, [{b} + 120]",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{a23} + 32]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 40]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 48]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{a23} + 56]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                "mov rdx, {r3}",
                "movabs {lo}, 0x87d20782e4866389",
                "imul rdx, {lo}",
                "test {r3}, {r3}",
                "mulx {hi}, {lo}, [{q}]",
                "adcx {r3}, {lo}",
                "adox {c1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 8]",
                "adcx {c1}, {lo}",
                "adox {r0}, {hi}",
                "mulx {hi}, {lo}, [{q} + 16]",
                "adcx {r0}, {lo}",
                "adox {r1}, {hi}",
                "mulx {hi}, {lo}, [{q} + 24]",
                "adcx {r1}, {lo}",
                "mov {lo}, 0",
                "adox {r2}, {hi}",
                "adcx {r2}, {lo}",

                // Branchless conditional subtraction of Q on (c1, r0, r1, r2)
                "mov {lo}, {c1}",
                "mov {hi}, {r0}",
                "mov {r3}, {r1}",
                "mov rdx, {r2}",
                "sub {lo}, [{q}]",
                "sbb {hi}, [{q} + 8]",
                "sbb {r3}, [{q} + 16]",
                "sbb rdx, [{q} + 24]",
                "cmovnc {c1}, {lo}",
                "cmovnc {r0}, {hi}",
                "cmovnc {r1}, {r3}",
                "cmovnc {r2}, rdx",

                "mov {r3}, {r2}",
                "mov {r2}, {r1}",
                "mov {r1}, {r0}",
                "mov {r0}, {c1}",

                a01 = in(reg) a01.as_ptr(),
                a23 = in(reg) a23.as_ptr(),
                b = in(reg) b.as_ptr(),
                q = in(reg) Q.as_ptr(),
                r0 = out(reg) r0,
                r1 = out(reg) r1,
                r2 = out(reg) r2,
                r3 = out(reg) r3,
                c1 = out(reg) _,
                hi = out(reg) _,
                lo = out(reg) _,
                out("rdx") _,
                options(pure, readonly, nostack),
            );
        }
        [r0, r1, r2, r3]
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2", target_feature = "adx"))]
use x86_64_asm as imp;

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2", target_feature = "adx")))]
use portable as imp;

// ============================================================================
// High-level branchless Fq, Fq2, Fq6, Fq12 arithmetic using interleaved CIOS
// ============================================================================

#[inline(always)]
pub(crate) fn fq_add(a: Fq, b: Fq) -> Fq {
    fq_from_limbs(imp::fq_add_limbs(fq_limbs(a), fq_limbs(b)))
}

#[inline(always)]
pub(crate) fn fq_sub(a: Fq, b: Fq) -> Fq {
    fq_from_limbs(imp::fq_sub_limbs(fq_limbs(a), fq_limbs(b)))
}

#[inline(always)]
pub(crate) fn fq_double(a: Fq) -> Fq {
    fq_from_limbs(imp::fq_double_limbs(fq_limbs(a)))
}

#[inline(always)]
pub(crate) fn fq_neg(a: Fq) -> Fq {
    fq_from_limbs(imp::fq_neg_limbs(fq_limbs(a)))
}

#[inline(always)]
pub(crate) fn fq_mul(a: Fq, b: Fq) -> Fq {
    let al = fq_limbs(a);
    let bl = fq_limbs(b);
    fq_from_limbs(imp::fq_mul_limbs(&al, &bl))
}

#[inline(always)]
pub(crate) fn fq_square(a: Fq) -> Fq {
    // Dispatches to `ark-ff/asm` dedicated 22-mulx squaring on x86_64 BMI2+ADX.
    a.square()
}

#[inline(always)]
pub(crate) fn fq2_add(a: Fq2, b: Fq2) -> Fq2 {
    Fq2::new(fq_add(a.c0, b.c0), fq_add(a.c1, b.c1))
}

#[inline(always)]
pub(crate) fn fq2_sub(a: Fq2, b: Fq2) -> Fq2 {
    Fq2::new(fq_sub(a.c0, b.c0), fq_sub(a.c1, b.c1))
}

#[inline(always)]
pub(crate) fn fq2_double(a: Fq2) -> Fq2 {
    Fq2::new(fq_double(a.c0), fq_double(a.c1))
}

#[inline(always)]
pub(crate) fn fq2_neg(a: Fq2) -> Fq2 {
    Fq2::new(fq_neg(a.c0), fq_neg(a.c1))
}

#[inline(always)]
pub(crate) fn fq2_mul_by_fp(a: Fq2, b: Fq) -> Fq2 {
    Fq2::new(fq_mul(a.c0, b), fq_mul(a.c1, b))
}

/// Multiplies `a` in `Fq2` by `Fq6` nonresidue `xi = 9 + u`:
/// `(c0 + u*c1) * (9 + u) = (9*c0 - c1) + u*(9*c1 + c0)`.
#[inline(always)]
pub(crate) fn fq2_mul_by_xi(a: Fq2) -> Fq2 {
    let c0_8 = fq_double(fq_double(fq_double(a.c0)));
    let c1_8 = fq_double(fq_double(fq_double(a.c1)));
    let c0_9 = fq_add(c0_8, a.c0);
    let c1_9 = fq_add(c1_8, a.c1);
    Fq2::new(fq_sub(c0_9, a.c1), fq_add(c1_9, a.c0))
}

/// Interleaved CIOS `Fq2` multiplication: 2 `dot2_cios` calls (96 `mulx` + 8 `imul`),
/// zero intermediate reductions and zero branches.
#[inline(always)]
pub(crate) fn fq2_mul(a: Fq2, b: Fq2) -> Fq2 {
    let a_pair = [fq_limbs(a.c0), fq_limbs(a.c1)];
    let b0 = fq_limbs(b.c0);
    let b1 = fq_limbs(b.c1);
    let b_re = [b0, imp::fq_neg_limbs(b1)];
    let b_im = [b1, b0];
    Fq2::new(
        fq_from_limbs(imp::dot2_cios(&a_pair, &b_re)),
        fq_from_limbs(imp::dot2_cios(&a_pair, &b_im)),
    )
}

/// Branchless `Fq2` squaring: `(a0 + a1)(a0 - a1)` and `(2*a0) * a1`,
/// 2 CIOS `Fq` muls (64 `mulx` + 8 `imul`), zero branches.
#[inline(always)]
pub(crate) fn fq2_square(a: Fq2) -> Fq2 {
    let s = fq_add(a.c0, a.c1);
    let d = fq_sub(a.c0, a.c1);
    let c0 = fq_mul(s, d);
    let c1 = fq_mul(fq_double(a.c0), a.c1);
    Fq2::new(c0, c1)
}

#[inline(always)]
pub(crate) fn fq6_add(a: &Fq6, b: &Fq6) -> Fq6 {
    Fq6::new(
        fq2_add(a.c0, b.c0),
        fq2_add(a.c1, b.c1),
        fq2_add(a.c2, b.c2),
    )
}

#[inline(always)]
pub(crate) fn fq6_sub(a: &Fq6, b: &Fq6) -> Fq6 {
    Fq6::new(
        fq2_sub(a.c0, b.c0),
        fq2_sub(a.c1, b.c1),
        fq2_sub(a.c2, b.c2),
    )
}

#[inline(always)]
pub(crate) fn fq6_double(a: &Fq6) -> Fq6 {
    Fq6::new(fq2_double(a.c0), fq2_double(a.c1), fq2_double(a.c2))
}

#[inline(always)]
pub(crate) fn fq6_mul_by_v(a: &Fq6) -> Fq6 {
    Fq6::new(fq2_mul_by_xi(a.c2), a.c0, a.c1)
}

/// Karatsuba `Fq6` multiplication using 6 `dot2_cios`-based `fq2_mul` calls (12 reductions total)
/// and branchless `Fq2` additions/subtractions.
#[inline(always)]
pub(crate) fn fq6_mul(a: &Fq6, b: &Fq6) -> Fq6 {
    let v0 = fq2_mul(a.c0, b.c0);
    let v1 = fq2_mul(a.c1, b.c1);
    let v2 = fq2_mul(a.c2, b.c2);

    let s12 = fq2_sub(fq2_sub(fq2_mul(fq2_add(a.c1, a.c2), fq2_add(b.c1, b.c2)), v1), v2);
    let c0 = fq2_add(v0, fq2_mul_by_xi(s12));

    let s01 = fq2_sub(fq2_sub(fq2_mul(fq2_add(a.c0, a.c1), fq2_add(b.c0, b.c1)), v0), v1);
    let c1 = fq2_add(s01, fq2_mul_by_xi(v2));

    let c2 = fq2_add(
        fq2_sub(fq2_sub(fq2_mul(fq2_add(a.c0, a.c2), fq2_add(b.c0, b.c2)), v0), v2),
        v1,
    );
    Fq6::new(c0, c1, c2)
}

/// Karatsuba `Fq12` multiplication using 3 `fq6_mul` calls.
#[inline(always)]
pub(crate) fn fq12_mul(a: &Fq12, b: &Fq12) -> Fq12 {
    let v0 = fq6_mul(&a.c0, &b.c0);
    let v1 = fq6_mul(&a.c1, &b.c1);
    let c1 = fq6_sub(&fq6_sub(&fq6_mul(&fq6_add(&a.c0, &a.c1), &fq6_add(&b.c0, &b.c1)), &v0), &v1);
    let c0 = fq6_add(&v0, &fq6_mul_by_v(&v1));
    Fq12::new(c0, c1)
}

/// Complex `Fq12` squaring using 2 `fq6_mul` calls.
#[inline(always)]
pub(crate) fn fq12_square_in_place(f: &mut Fq12) {
    let ab = fq6_mul(&f.c0, &f.c1);
    let c0_plus_c1 = fq6_add(&f.c0, &f.c1);
    let c0_plus_c1v = fq6_add(&f.c0, &fq6_mul_by_v(&f.c1));
    let prod = fq6_mul(&c0_plus_c1, &c0_plus_c1v);
    f.c0 = fq6_sub(&fq6_sub(&prod, &ab), &fq6_mul_by_v(&ab));
    f.c1 = fq6_double(&ab);
}

/// Multiply `f` by the normalized sparse line `1 + (c3 + c4*v)*w` using 12 register-resident
/// 4-term interleaved CIOS dot products (`dot4_cios`), performing 12 Montgomery reductions total
/// with no 512-bit temporaries or data-dependent branches.
#[inline(always)]
pub(crate) fn mul_by_034_unit(f: &mut Fq12, c3: Fq2, c4: Fq2) {
    let c3_xi = fq2_mul_by_xi(c3);
    let c4_xi = fq2_mul_by_xi(c4);

    let u0 = fq_limbs(c3.c0);
    let u1 = fq_limbs(c3.c1);
    let un1 = imp::fq_neg_limbs(u1);
    let v0 = fq_limbs(c4.c0);
    let v1 = fq_limbs(c4.c1);
    let vn1 = imp::fq_neg_limbs(v1);
    let w0 = fq_limbs(c4_xi.c0);
    let w1 = fq_limbs(c4_xi.c1);
    let wn1 = imp::fq_neg_limbs(w1);
    let z0 = fq_limbs(c3_xi.c0);
    let z1 = fq_limbs(c3_xi.c1);
    let zn1 = imp::fq_neg_limbs(z1);

    // Coefficient quads for `x * (c3 + c4*v)` and `x * (c3*v + c4*v^2)`:
    //   t0 = x0*c3 + x2*(c4*xi)  -> quad_03_4xi
    //   t1 = x0*c4 + x1*c3       -> quad_4_3
    //   t2 = x1*c4 + x2*c3       -> quad_4_3
    //   (t1*v).c0 = x1*(c4*xi) + x2*(c3*xi) -> quad_4xi_3xi
    let quad_3_4xi_re = [u0, un1, w0, wn1];
    let quad_3_4xi_im = [u1, u0, w1, w0];
    let quad_4_3_re = [v0, vn1, u0, un1];
    let quad_4_3_im = [v1, v0, u1, u0];
    let quad_4xi_3xi_re = [w0, wn1, z0, zn1];
    let quad_4xi_3xi_im = [w1, w0, z1, z0];

    let a0 = [fq_limbs(f.c0.c0.c0), fq_limbs(f.c0.c0.c1)];
    let a1 = [fq_limbs(f.c0.c1.c0), fq_limbs(f.c0.c1.c1)];
    let a2 = [fq_limbs(f.c0.c2.c0), fq_limbs(f.c0.c2.c1)];

    let b0 = [fq_limbs(f.c1.c0.c0), fq_limbs(f.c1.c0.c1)];
    let b1 = [fq_limbs(f.c1.c1.c0), fq_limbs(f.c1.c1.c1)];
    let b2 = [fq_limbs(f.c1.c2.c0), fq_limbs(f.c1.c2.c1)];

    // t0 = f.c0 * (c3 + c4*v)
    let t0_c0 = Fq2::new(
        fq_from_limbs(imp::dot4_cios(&a0, &a2, &quad_3_4xi_re)),
        fq_from_limbs(imp::dot4_cios(&a0, &a2, &quad_3_4xi_im)),
    );
    let t0_c1 = Fq2::new(
        fq_from_limbs(imp::dot4_cios(&a0, &a1, &quad_4_3_re)),
        fq_from_limbs(imp::dot4_cios(&a0, &a1, &quad_4_3_im)),
    );
    let t0_c2 = Fq2::new(
        fq_from_limbs(imp::dot4_cios(&a1, &a2, &quad_4_3_re)),
        fq_from_limbs(imp::dot4_cios(&a1, &a2, &quad_4_3_im)),
    );

    // t1_v = f.c1 * (c3 + c4*v) * v
    let t1v_c0 = Fq2::new(
        fq_from_limbs(imp::dot4_cios(&b1, &b2, &quad_4xi_3xi_re)),
        fq_from_limbs(imp::dot4_cios(&b1, &b2, &quad_4xi_3xi_im)),
    );
    let t1v_c1 = Fq2::new(
        fq_from_limbs(imp::dot4_cios(&b0, &b2, &quad_3_4xi_re)),
        fq_from_limbs(imp::dot4_cios(&b0, &b2, &quad_3_4xi_im)),
    );
    let t1v_c2 = Fq2::new(
        fq_from_limbs(imp::dot4_cios(&b0, &b1, &quad_4_3_re)),
        fq_from_limbs(imp::dot4_cios(&b0, &b1, &quad_4_3_im)),
    );

    f.c0 = Fq6::new(
        fq2_add(f.c0.c0, t1v_c0),
        fq2_add(f.c0.c1, t1v_c1),
        fq2_add(f.c0.c2, t1v_c2),
    );
    f.c1 = Fq6::new(
        fq2_add(f.c1.c0, t0_c0),
        fq2_add(f.c1.c1, t0_c1),
        fq2_add(f.c1.c2, t0_c2),
    );
}

/// Granger-Scott cyclotomic squaring in `G_{Phi_6(q^2)}` using branchless `fq2_mul`.
#[inline(always)]
pub(crate) fn fq12_cyclotomic_square_in_place(f: &mut Fq12) {
    #[inline(always)]
    fn fp4_square(a: Fq2, b: Fq2) -> (Fq2, Fq2) {
        let ab = fq2_mul(a, b);
        let prod = fq2_mul(fq2_add(a, b), fq2_add(a, fq2_mul_by_xi(b)));
        let c0 = fq2_sub(fq2_sub(prod, ab), fq2_mul_by_xi(ab));
        let c1 = fq2_double(ab);
        (c0, c1)
    }

    let (t0, t1) = fp4_square(f.c0.c0, f.c1.c1);
    let (t2, t3) = fp4_square(f.c1.c0, f.c0.c2);
    let (t4, t5) = fp4_square(f.c0.c1, f.c1.c2);

    f.c0.c0 = fq2_add(fq2_double(fq2_sub(t0, f.c0.c0)), t0);
    f.c1.c1 = fq2_add(fq2_double(fq2_add(t1, f.c1.c1)), t1);
    let xi_t5 = fq2_mul_by_xi(t5);
    f.c1.c0 = fq2_add(fq2_double(fq2_add(f.c1.c0, xi_t5)), xi_t5);
    f.c0.c2 = fq2_add(fq2_double(fq2_sub(t4, f.c0.c2)), t4);
    f.c0.c1 = fq2_add(fq2_double(fq2_sub(t2, f.c0.c1)), t2);
    f.c1.c2 = fq2_add(fq2_double(fq2_add(f.c1.c2, t3)), t3);
}

#[inline(always)]
pub(crate) fn fq2_inverse(a: Fq2) -> Option<Fq2> {
    if a.is_zero() {
        return None;
    }
    let norm = fq_add(fq_square(a.c0), fq_square(a.c1));
    let inv = norm.inverse()?;
    Some(Fq2::new(fq_mul(a.c0, inv), fq_mul(fq_neg(a.c1), inv)))
}

#[inline(always)]
fn fq6_inverse(a: &Fq6) -> Option<Fq6> {
    if a.is_zero() {
        return None;
    }
    let t0 = fq2_sub(fq2_square(a.c0), fq2_mul_by_xi(fq2_mul(a.c1, a.c2)));
    let t1 = fq2_sub(fq2_mul_by_xi(fq2_square(a.c2)), fq2_mul(a.c0, a.c1));
    let t2 = fq2_sub(fq2_square(a.c1), fq2_mul(a.c0, a.c2));

    let norm = fq2_add(
        fq2_mul(a.c0, t0),
        fq2_mul_by_xi(fq2_add(fq2_mul(a.c2, t1), fq2_mul(a.c1, t2))),
    );
    let norm_inv = fq2_inverse(norm)?;
    Some(Fq6::new(
        fq2_mul(t0, norm_inv),
        fq2_mul(t1, norm_inv),
        fq2_mul(t2, norm_inv),
    ))
}

#[inline(always)]
fn fq6_square(a: &Fq6) -> Fq6 {
    let s0 = fq2_square(a.c0);
    let ab = fq2_mul(a.c0, a.c1);
    let s1 = fq2_double(ab);
    let s2 = fq2_square(fq2_add(fq2_sub(a.c0, a.c1), a.c2));
    let bc = fq2_mul(a.c1, a.c2);
    let s3 = fq2_double(bc);
    let s4 = fq2_square(a.c2);

    let c0 = fq2_add(s0, fq2_mul_by_xi(s3));
    let c1 = fq2_add(s1, fq2_mul_by_xi(s4));
    let c2 = fq2_sub(fq2_sub(fq2_add(fq2_add(s1, s2), s3), s0), s4);
    Fq6::new(c0, c1, c2)
}

#[inline]
pub(crate) fn fq12_inverse(f: &Fq12) -> Option<Fq12> {
    if f.is_zero() {
        return None;
    }
    let v0 = fq6_square(&f.c0);
    let v1 = fq6_square(&f.c1);
    let denom = fq6_sub(&v0, &fq6_mul_by_v(&v1));
    let inv = fq6_inverse(&denom)?;
    let c0 = fq6_mul(&f.c0, &inv);
    let c1 = fq6_mul(&f.c1, &inv);
    Some(Fq12::new(
        c0,
        Fq6::new(fq2_neg(c1.c0), fq2_neg(c1.c1), fq2_neg(c1.c2)),
    ))
}

#[inline(always)]
fn fq12_conjugate(f: &Fq12) -> Fq12 {
    Fq12::new(
        f.c0,
        Fq6::new(fq2_neg(f.c1.c0), fq2_neg(f.c1.c1), fq2_neg(f.c1.c2)),
    )
}

/// NAF of BN254 curve parameter `X = 4965661367192848881` (LSB to MSB, 24 nonzeros).
const X_NAF: [i8; 63] = [
    1, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, -1, 0, 1, 0, 1, 0, 1, 0, 0, 1,
    0, 0, 0, 1, 0, -1, 0, -1, 0, -1, 0, 1, 0, 1, 0, 0, -1, 0, 1, 0, 1, 0, -1, 0, 0, 1, 0, 1, 0, 0,
    0, 1,
];

#[inline]
fn exp_by_neg_x(f: &Fq12) -> Fq12 {
    let f_inv = fq12_conjugate(f);
    let mut res = *f;
    for &bit in X_NAF[..X_NAF.len() - 1].iter().rev() {
        fq12_cyclotomic_square_in_place(&mut res);
        if bit > 0 {
            res = fq12_mul(&res, f);
        } else if bit < 0 {
            res = fq12_mul(&res, &f_inv);
        }
    }
    if !Bn254Config::X_IS_NEGATIVE {
        res = fq12_conjugate(&res);
    }
    res
}

/// Fast BN254 final exponentiation matching `ark_bn254::Bn254::final_exponentiation`
/// bit-for-bit, using interleaved CIOS `Fq2`/`Fq6`/`Fq12` ops and NAF exponentiation by `X`.
pub(crate) fn final_exponentiation_bn254(f: Fq12) -> Option<Fq12> {
    if f.is_zero() {
        return None;
    }
    let f1 = fq12_conjugate(&f);
    let f2 = fq12_inverse(&f)?;
    let mut r = fq12_mul(&f1, &f2);
    let f2 = r;
    r.frobenius_map_in_place(2);
    r = fq12_mul(&r, &f2);

    let y0 = exp_by_neg_x(&r);
    let mut y1 = y0;
    fq12_cyclotomic_square_in_place(&mut y1);
    let mut y2 = y1;
    fq12_cyclotomic_square_in_place(&mut y2);
    let y3 = fq12_mul(&y2, &y1);
    let y4 = exp_by_neg_x(&y3);
    let mut y5 = y4;
    fq12_cyclotomic_square_in_place(&mut y5);
    let y6 = exp_by_neg_x(&y5);
    let y3_inv = fq12_conjugate(&y3);
    let y6_inv = fq12_conjugate(&y6);
    let y7 = fq12_mul(&y6_inv, &y4);
    let mut y8 = fq12_mul(&y7, &y3_inv);
    let y9 = fq12_mul(&y8, &y1);
    let y10 = fq12_mul(&y8, &y4);
    let y11 = fq12_mul(&y10, &r);
    let mut y12 = y9;
    y12.frobenius_map_in_place(1);
    let y13 = fq12_mul(&y12, &y11);
    y8.frobenius_map_in_place(2);
    let y14 = fq12_mul(&y8, &y13);
    let r_inv = fq12_conjugate(&r);
    let mut y15 = fq12_mul(&r_inv, &y9);
    y15.frobenius_map_in_place(3);
    Some(fq12_mul(&y15, &y14))
}

/// Fast cyclotomic exponentiation by `6u + 2` for BN254 `GT` membership checks.
#[inline]
pub(crate) fn cyclotomic_exp_six_u_plus_2(v: &Fq12) -> Fq12 {
    const NAF: [i8; 65] = [
        0, 0, 0, 1, 0, 1, 0, -1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, -1, 0, 0, 0, 1, 0, -1, 0, 0, 0,
        0, -1, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0, 1, 0, -1, 0, 0, 0, -1, 0,
        -1, 0, 0, 0, 1, 0, 1, 1,
    ];
    let v_inv = fq12_conjugate(v);
    let mut res = *v;
    for &bit in NAF[..NAF.len() - 1].iter().rev() {
        fq12_cyclotomic_square_in_place(&mut res);
        if bit > 0 {
            res = fq12_mul(&res, v);
        } else if bit < 0 {
            res = fq12_mul(&res, &v_inv);
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Bn254;
    use ark_ec::pairing::{MillerLoopOutput, Pairing};
    use ark_ff::{CyclotomicMultSubgroup, One};
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    #[test]
    fn fq_and_dot_cios_kernels_match_ark_on_edge_and_random_inputs() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xF0_0001);
        let q_minus_1 = fq_from_limbs([Q[0] - 1, Q[1], Q[2], Q[3]]);
        let max_lo = fq_from_limbs([u64::MAX, u64::MAX, u64::MAX, Q[3] - 1]);
        let mut vals = vec![
            Fq::zero(),
            Fq::one(),
            -Fq::one(),
            Fq::from(2u64),
            -Fq::from(2u64),
            q_minus_1,
            max_lo,
            fq_from_limbs([0, 0, 0, 1]),
            fq_from_limbs([Q[0] - 1, Q[1], Q[2], Q[3] - 1]),
        ];
        for _ in 0..128 {
            vals.push(Fq::rand(&mut rng));
        }

        for &a in &vals {
            let al = fq_limbs(a);
            assert_eq!(fq_double(a), a.double());
            assert_eq!(fq_from_limbs(portable::fq_double_limbs(al)), a.double());
            assert_eq!(fq_neg(a), -a);
            assert_eq!(fq_from_limbs(portable::fq_neg_limbs(al)), -a);
            assert_eq!(fq_square(a), a.square());
            for &b in vals.iter().take(24) {
                let bl = fq_limbs(b);
                assert_eq!(fq_add(a, b), a + b);
                assert_eq!(fq_from_limbs(portable::fq_add_limbs(al, bl)), a + b);
                assert_eq!(fq_sub(a, b), a - b);
                assert_eq!(fq_from_limbs(portable::fq_sub_limbs(al, bl)), a - b);
                assert_eq!(fq_mul(a, b), a * b);
                assert_eq!(fq_from_limbs(portable::fq_mul_limbs(&al, &bl)), a * b);
            }
        }

        // Test dot2_cios and dot4_cios on worst-case (q-1, max_lo) and random inputs.
        for i in 0..128 {
            let a0 = if i < vals.len() { vals[i] } else { Fq::rand(&mut rng) };
            let a1 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };
            let a2 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };
            let a3 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };
            let b0 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };
            let b1 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };
            let b2 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };
            let b3 = if i < 2 { vals[5 + i] } else { Fq::rand(&mut rng) };

            let a01 = [fq_limbs(a0), fq_limbs(a1)];
            let a23 = [fq_limbs(a2), fq_limbs(a3)];
            let b01 = [fq_limbs(b0), fq_limbs(b1)];
            let b4 = [fq_limbs(b0), fq_limbs(b1), fq_limbs(b2), fq_limbs(b3)];

            let exp2 = a0 * b0 + a1 * b1;
            assert_eq!(fq_from_limbs(imp::dot2_cios(&a01, &b01)), exp2);
            assert_eq!(fq_from_limbs(portable::dot2_cios(&a01, &b01)), exp2);

            let exp4 = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
            assert_eq!(fq_from_limbs(imp::dot4_cios(&a01, &a23, &b4)), exp4);
            assert_eq!(fq_from_limbs(portable::dot4_cios(&a01, &a23, &b4)), exp4);
        }
    }

    #[test]
    fn tower_ops_and_final_exp_match_ark() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xF0_0002);
        let q_minus_1 = fq_from_limbs([Q[0] - 1, Q[1], Q[2], Q[3]]);
        let edge_fq2 = [
            Fq2::zero(),
            Fq2::one(),
            -Fq2::one(),
            Fq2::new(q_minus_1, q_minus_1),
            Fq2::new(q_minus_1, Fq::zero()),
            Fq2::new(Fq::zero(), q_minus_1),
        ];

        for i in 0..64 {
            let a = if i < edge_fq2.len() {
                edge_fq2[i]
            } else {
                Fq2::rand(&mut rng)
            };
            let b = if i < edge_fq2.len() {
                edge_fq2[(i + 1) % edge_fq2.len()]
            } else {
                Fq2::rand(&mut rng)
            };
            assert_eq!(fq2_mul(a, b), a * b);
            assert_eq!(fq2_square(a), a.square());
            assert_eq!(fq2_inverse(a), a.inverse());
            let mut ref_xi = a;
            <ark_bn254::Fq6Config as ark_ff::fields::fp6_3over2::Fp6Config>::mul_fp2_by_nonresidue_in_place(&mut ref_xi);
            assert_eq!(fq2_mul_by_xi(a), ref_xi);
        }

        for i in 0..32 {
            let a6 = if i == 0 {
                Fq6::new(edge_fq2[3], edge_fq2[3], edge_fq2[3])
            } else {
                Fq6::rand(&mut rng)
            };
            let b6 = if i == 0 {
                Fq6::new(edge_fq2[3], edge_fq2[3], edge_fq2[3])
            } else {
                Fq6::rand(&mut rng)
            };
            assert_eq!(fq6_mul(&a6, &b6), a6 * b6);

            let a12 = Fq12::rand(&mut rng);
            let b12 = Fq12::rand(&mut rng);
            assert_eq!(fq12_mul(&a12, &b12), a12 * b12);
            let mut sq = a12;
            fq12_square_in_place(&mut sq);
            assert_eq!(sq, a12.square());
            assert_eq!(fq12_inverse(&a12), a12.inverse());

            let a3 = Fq2::rand(&mut rng);
            let a4 = Fq2::rand(&mut rng);
            let l1 = Fq12::new(Fq6::one(), Fq6::new(a3, a4, Fq2::zero()));
            let mut f_unit = a12;
            mul_by_034_unit(&mut f_unit, a3, a4);
            assert_eq!(f_unit, a12 * l1);

            let expected_fe = Bn254::final_exponentiation(MillerLoopOutput(a12)).map(|o| o.0);
            let actual_fe = final_exponentiation_bn254(a12);
            assert_eq!(actual_fe, expected_fe);

            let cyc = actual_fe.unwrap();
            let mut cyc_sq = cyc;
            fq12_cyclotomic_square_in_place(&mut cyc_sq);
            assert_eq!(cyc_sq, cyc.cyclotomic_square());
        }
        assert_eq!(final_exponentiation_bn254(Fq12::zero()), None);
        assert_eq!(
            final_exponentiation_bn254(Fq12::one()),
            Some(Fq12::one())
        );
    }

    #[test]
    #[ignore]
    fn bench_field_ops() {
        use ark_bn254::{Fq12Config, Fq6Config};
        use ark_ff::fields::{fp12_2over3over2::Fp12Config, fp6_3over2::Fp6Config};
        use std::hint::black_box;
        use std::time::Instant;

        fn orig_fq2_mul(a: Fq2, b: Fq2) -> Fq2 {
            let v0 = a.c0 * b.c0;
            let v1 = a.c1 * b.c1;
            let c1 = (a.c0 + a.c1) * (b.c0 + b.c1) - v0 - v1;
            Fq2::new(v0 - v1, c1)
        }
        fn orig_fp6_mul_by_01(x: &Fq6, c0: &Fq2, c1: &Fq2, c01: &Fq2) -> Fq6 {
            let a_a = orig_fq2_mul(x.c0, *c0);
            let b_b = orig_fq2_mul(x.c1, *c1);
            let mut t1 = orig_fq2_mul(*c1, x.c1 + x.c2) - b_b;
            Fq6Config::mul_fp2_by_nonresidue_in_place(&mut t1);
            t1 += a_a;
            let t3 = orig_fq2_mul(*c0, x.c0 + x.c2) - a_a + b_b;
            let t2 = orig_fq2_mul(*c01, x.c0 + x.c1) - a_a - b_b;
            Fq6::new(t1, t2, t3)
        }
        fn orig_mul_by_034_unit(f: &mut Fq12, c3: &Fq2, c4: &Fq2) {
            let c34 = *c3 + c4;
            let t0 = orig_fp6_mul_by_01(&f.c0, c3, c4, &c34);
            let mut t1 = orig_fp6_mul_by_01(&f.c1, c3, c4, &c34);
            f.c1 += &t0;
            Fq12Config::mul_fp6_by_nonresidue_in_place(&mut t1);
            f.c0 += &t1;
        }

        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xBEEF);
        let n = 100_000usize;
        let a2 = Fq2::rand(&mut rng);
        let b2 = Fq2::rand(&mut rng);
        let a12 = Fq12::rand(&mut rng);
        let c3a = Fq2::rand(&mut rng);
        let c4a = Fq2::rand(&mut rng);
        let c3b = Fq2::rand(&mut rng);
        let c4b = Fq2::rand(&mut rng);

        let a01 = [fq_limbs(a2.c0), fq_limbs(a2.c1)];
        let a23 = [fq_limbs(b2.c0), fq_limbs(b2.c1)];
        let b4 = [fq_limbs(c3a.c0), fq_limbs(c3a.c1), fq_limbs(c4a.c0), fq_limbs(c4a.c1)];
        let b2_arr = [fq_limbs(b2.c0), fq_limbs(b2.c1)];

        let t = Instant::now();
        let mut r = a01[0];
        for _ in 0..n {
            let pair = [r, a01[1]];
            r = imp::dot2_cios(black_box(&pair), black_box(&b2_arr));
        }
        let d_dot2 = t.elapsed().as_nanos() as f64 / n as f64;
        black_box(r);

        let t = Instant::now();
        let mut r = a01[0];
        for _ in 0..n {
            let pair = [r, a01[1]];
            r = imp::dot4_cios(black_box(&pair), black_box(&a23), black_box(&b4));
        }
        let d_dot4 = t.elapsed().as_nanos() as f64 / n as f64;
        black_box(r);

        let t = Instant::now();
        let mut x = a2;
        for _ in 0..n {
            x = orig_fq2_mul(black_box(x), black_box(b2));
        }
        let d_orig_fq2 = t.elapsed().as_nanos() as f64 / n as f64;
        black_box(x);

        let t = Instant::now();
        let mut x = a2;
        for _ in 0..n {
            x = fq2_mul(black_box(x), black_box(b2));
        }
        let d_new_fq2 = t.elapsed().as_nanos() as f64 / n as f64;
        black_box(x);

        let t = Instant::now();
        let mut f = a12;
        for _ in 0..n {
            orig_mul_by_034_unit(&mut f, black_box(&c3a), black_box(&c4a));
            orig_mul_by_034_unit(&mut f, black_box(&c3b), black_box(&c4b));
        }
        let d_orig_2line = t.elapsed().as_nanos() as f64 / n as f64;
        black_box(f);

        let t = Instant::now();
        let mut f = a12;
        for _ in 0..n {
            mul_by_034_unit(&mut f, black_box(c3a), black_box(c4a));
            mul_by_034_unit(&mut f, black_box(c3b), black_box(c4b));
        }
        let d_new_2line = t.elapsed().as_nanos() as f64 / n as f64;
        black_box(f);

        let m_fe = 500usize;
        let t = Instant::now();
        let mut out = a12;
        for _ in 0..m_fe {
            out = Bn254::final_exponentiation(MillerLoopOutput(black_box(out))).unwrap().0;
        }
        let d_orig_fe = t.elapsed().as_nanos() as f64 / (m_fe as f64 * 1000.0);
        black_box(out);

        let t = Instant::now();
        let mut out = a12;
        for _ in 0..m_fe {
            out = final_exponentiation_bn254(black_box(out)).unwrap();
        }
        let d_new_fe = t.elapsed().as_nanos() as f64 / (m_fe as f64 * 1000.0);
        black_box(out);

        eprintln!("DOT dot2_cios={d_dot2:.1}ns dot4_cios={d_dot4:.1}ns");
        eprintln!("OP fq2_mul: orig={d_orig_fq2:.1} ns  new={d_new_fq2:.1} ns");
        eprintln!("OP 2x_line: orig={d_orig_2line:.1} ns  dot4_unit={d_new_2line:.1} ns");
        eprintln!("OP final_exp: orig={d_orig_fe:.1} us  new={d_new_fe:.1} us");
    }
}
