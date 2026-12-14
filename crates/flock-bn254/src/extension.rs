//! Constrained BN254 extension tower: u²=-1, v³=9+u, w²=v.
use crate::tables::{FrobFp2Id, FrobFpId};
use crate::trace::{BigUint, select};
use crate::trace::{CircuitBuilder, OpKind, Wire, WitnessFiller};
use crate::{BASE_MODULUS, PrimeField};
use ark_bn254::{Fq, Fq2, Fq6, Fq6Config, Fq12, Fq12Config};
use ark_ff::{AdditiveGroup, Field, Fp6Config, Fp12Config, PrimeField as NativePrime};

pub struct Context<'a> {
    pub b: &'a CircuitBuilder,
    pub f: PrimeField,
}
impl<'a> Context<'a> {
    pub fn new(b: &'a CircuitBuilder) -> Self {
        Self {
            b,
            f: PrimeField::new(b, BASE_MODULUS),
        }
    }
}

/// Each constructor and operation preserves canonical base-field components.
pub trait Element: Clone {
    type Native: Field;
    fn input(c: &Context<'_>) -> Self;
    fn witness(c: &Context<'_>) -> Self;
    fn constant(c: &Context<'_>, x: Self::Native) -> Self;
    fn populate(&self, w: &mut WitnessFiller, x: Self::Native);
    fn read(&self, w: &WitnessFiller) -> Self::Native;
    fn wires(&self) -> Vec<Wire>;
    fn add(&self, c: &Context<'_>, rhs: &Self) -> Self;
    fn sub(&self, c: &Context<'_>, rhs: &Self) -> Self;
    fn mul(&self, c: &Context<'_>, rhs: &Self) -> Self;
    fn inverse(&self, c: &Context<'_>) -> Self;
    fn select(c: &Context<'_>, bit: Wire, yes: &Self, no: &Self) -> Self;
    fn select16(c: &Context<'_>, selectors: [Wire; 4], entries: &[Self; 16]) -> Self;
    fn square(&self, c: &Context<'_>) -> Self {
        self.mul(c, self)
    }
    fn neg(&self, c: &Context<'_>) -> Self {
        Self::zero(c).sub(c, self)
    }
    fn double(&self, c: &Context<'_>) -> Self {
        self.add(c, self)
    }
    fn triple(&self, c: &Context<'_>) -> Self {
        self.double(c).add(c, self)
    }
    fn zero(c: &Context<'_>) -> Self {
        Self::constant(c, Self::Native::ZERO)
    }
    fn one(c: &Context<'_>) -> Self {
        Self::constant(c, Self::Native::ONE)
    }
    fn equal(&self, c: &Context<'_>, rhs: &Self) -> Wire {
        let diff = self
            .wires()
            .into_iter()
            .zip(rhs.wires())
            .map(|(a, b)| c.b.bxor(a, b))
            .reduce(|a, b| c.b.bor(a, b))
            .unwrap();
        c.b.icmp_eq(diff, c.b.add_constant(0))
    }
    fn is_zero(&self, c: &Context<'_>) -> Wire {
        self.equal(c, &Self::zero(c))
    }
    fn assert_equal(&self, c: &Context<'_>, rhs: &Self) {
        for (a, b) in self.wires().into_iter().zip(rhs.wires()) {
            c.b.assert_eq("extension equality", a, b);
        }
    }
}

#[derive(Clone)]
pub struct Fp(pub BigUint);
impl Element for Fp {
    type Native = Fq;
    fn input(c: &Context<'_>) -> Self {
        let v = BigUint::new_inout(c.b, 4);
        c.f.assert_canonical(c.b, &v);
        Self(v)
    }
    fn witness(c: &Context<'_>) -> Self {
        let v = BigUint::new_witness(c.b, 4);
        c.f.assert_canonical(c.b, &v);
        Self(v)
    }
    fn constant(c: &Context<'_>, x: Fq) -> Self {
        Self(BigUint {
            limbs: x
                .into_bigint()
                .0
                .iter()
                .map(|&v| c.b.add_constant_64(v))
                .collect(),
        })
    }
    fn populate(&self, w: &mut WitnessFiller, x: Fq) {
        self.0.populate_limbs(w, &x.into_bigint().0);
    }
    fn read(&self, w: &WitnessFiller) -> Fq {
        Fq::from_bigint(ark_ff::BigInt(
            self.0
                .limbs
                .iter()
                .map(|&v| w[v])
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
        ))
        .unwrap()
    }
    fn wires(&self) -> Vec<Wire> {
        self.0.limbs.clone()
    }
    fn add(&self, c: &Context<'_>, r: &Self) -> Self {
        Self(c.f.add(c.b, &self.0, &r.0))
    }
    fn sub(&self, c: &Context<'_>, r: &Self) -> Self {
        Self(c.f.sub(c.b, &self.0, &r.0))
    }
    fn mul(&self, c: &Context<'_>, r: &Self) -> Self {
        Self(c.f.mul(c.b, &self.0, &r.0))
    }
    fn inverse(&self, c: &Context<'_>) -> Self {
        Self(c.f.inverse(c.b, &self.0))
    }
    fn select(c: &Context<'_>, bit: Wire, y: &Self, n: &Self) -> Self {
        Self(select(c.b, bit, &y.0, &n.0))
    }
    fn select16(c: &Context<'_>, selectors: [Wire; 4], entries: &[Self; 16]) -> Self {
        let limbs = std::array::from_fn(|i| &entries[i].0);
        Self(c.b.select16(selectors, &limbs))
    }
}
impl Fp {
    pub(crate) fn mul_frob_const(&self, c: &Context<'_>, id: FrobFpId) -> Self {
        Self(c.b.fp_mul_const(id, &self.0))
    }
}

macro_rules! tower {
    ($name:ident,$native:ty,$base:ty,$($field:ident),+ $(; $($method:item)*)?) => {
        #[derive(Clone)] pub struct $name { $(pub $field:$base),+ }
        impl Element for $name {
            type Native=$native;
            fn input(c:&Context<'_>)->Self { Self { $($field:<$base>::input(c)),+ } }
            fn witness(c:&Context<'_>)->Self { Self { $($field:<$base>::witness(c)),+ } }
            fn constant(c:&Context<'_>,x:Self::Native)->Self { Self { $($field:<$base>::constant(c,x.$field)),+ } }
            fn populate(&self,w:&mut WitnessFiller,x:Self::Native) { $(self.$field.populate(w,x.$field);)+ }
            fn read(&self,w:&WitnessFiller)->Self::Native { <$native>::new($(self.$field.read(w)),+) }
            fn wires(&self)->Vec<Wire> { let mut v=Vec::new(); $(v.extend(self.$field.wires());)+ v }
            fn add(&self,c:&Context<'_>,r:&Self)->Self { Self { $($field:self.$field.add(c,&r.$field)),+ } }
            fn sub(&self,c:&Context<'_>,r:&Self)->Self { Self { $($field:self.$field.sub(c,&r.$field)),+ } }
            fn mul(&self,c:&Context<'_>,r:&Self)->Self { self.product(c,r) }
            fn inverse(&self,c:&Context<'_>)->Self { self.inv(c) }
            fn select(c:&Context<'_>,bit:Wire,y:&Self,n:&Self)->Self { Self { $($field:<$base>::select(c,bit,&y.$field,&n.$field)),+ } }
            fn select16(c:&Context<'_>,selectors:[Wire;4],entries:&[Self;16])->Self { Self { $($field:<$base>::select16(c,selectors,&std::array::from_fn(|i| entries[i].$field.clone()))),+ } }
            $($($method)*)?
        }
    }
}
tower!(Fp2, Fq2, Fp, c0, c1;
    fn square(&self, c: &Context<'_>) -> Self {
        // u² = -1: (a + bu)² = (a+b)(a-b) + 2ab u.
        Self {
            c0: self.c0.add(c, &self.c1).mul(c, &self.c0.sub(c, &self.c1)),
            c1: self.c0.mul(c, &self.c1).double(c),
        }
    }
);
tower!(Fp6, Fq6, Fp2, c0, c1, c2);
tower!(Fp12, Fq12, Fp6, c0, c1;
    fn square(&self, c: &Context<'_>) -> Self {
        // (a + bw)^2 = (a+b)(a+vb) - ab - vab + 2ab w, where w^2 = v.
        let ab = self.c0.mul(c, &self.c1);
        Self {
            c0: self.c0.add(c, &self.c1)
                .mul(c, &self.c0.add(c, &self.c1.nonresidue(c)))
                .sub(c, &ab)
                .sub(c, &ab.nonresidue(c)),
            c1: ab.double(c),
        }
    }
);

impl Fp2 {
    fn product(&self, c: &Context<'_>, r: &Self) -> Self {
        let (a,b) = c.b.fp2_mul([&self.c0.0, &self.c1.0, &r.c0.0, &r.c1.0]);
        Self { c0: Fp(a), c1: Fp(b) }
    }
    fn inv(&self, c: &Context<'_>) -> Self {
        let t = self.c0.square(c).add(c, &self.c1.square(c)).inverse(c);
        Self {
            c0: self.c0.mul(c, &t),
            c1: self.c1.neg(c).mul(c, &t),
        }
    }
    pub fn conjugate(&self, c: &Context<'_>) -> Self {
        Self {
            c0: self.c0.clone(),
            c1: self.c1.neg(c),
        }
    }
    pub fn frobenius(&self, c: &Context<'_>, p: usize) -> Self {
        if p % 2 == 0 {
            self.clone()
        } else {
            self.conjugate(c)
        }
    }
    pub fn scale(&self, c: &Context<'_>, r: &Fp) -> Self {
        Self {
            c0: self.c0.mul(c, r),
            c1: self.c1.mul(c, r),
        }
    }
    /// (a + bu)(9 + u) = (9a - b) + (a + 9b)u as one exact two-output relation.
    pub fn nonresidue(&self, c: &Context<'_>) -> Self {
        let (c0, c1) = c.b.fp2_nonresidue([&self.c0.0, &self.c1.0]);
        Self { c0: Fp(c0), c1: Fp(c1) }
    }
    pub(crate) fn scale_frob_const(&self, c: &Context<'_>, id: FrobFpId) -> Self {
        Self {
            c0: self.c0.mul_frob_const(c, id),
            c1: self.c1.mul_frob_const(c, id),
        }
    }
    pub(crate) fn frobenius_mul(&self, c: &Context<'_>, id: FrobFp2Id) -> Self {
        let (c0, c1) = c.b.fp2_frobenius(id, [&self.c0.0, &self.c1.0]);
        Self { c0: Fp(c0), c1: Fp(c1) }
    }
}
impl Fp6 {
    /// Toom-3 values at 1, -1 and u (u² = -1) as one exact relation.
    fn evaluations(&self, c: &Context<'_>) -> [Fp2; 3] {
        let v = c.b.linear(
            OpKind::Fp6Evaluate,
            &[
                &self.c0.c0.0,
                &self.c0.c1.0,
                &self.c1.c0.0,
                &self.c1.c1.0,
                &self.c2.c0.0,
                &self.c2.c1.0,
            ],
        );
        std::array::from_fn(|i| Fp2 {
            c0: Fp(v[2 * i].clone()),
            c1: Fp(v[2 * i + 1].clone()),
        })
    }
    /// Product from its Fp2 products at 0, 1, -1, u and ∞ as one exact relation.
    fn interpolate(c: &Context<'_>, products: [&Fp2; 5]) -> Self {
        let inputs = products
            .iter()
            .flat_map(|p| [&p.c0.0, &p.c1.0])
            .collect::<Vec<_>>();
        let v = c.b.linear(OpKind::Fp6Interpolate, &inputs);
        let fp2 = |i: usize| Fp2 {
            c0: Fp(v[2 * i].clone()),
            c1: Fp(v[2 * i + 1].clone()),
        };
        Self {
            c0: fp2(0),
            c1: fp2(1),
            c2: fp2(2),
        }
    }
    /// Toom-3 at 0, 1, -1, u, ∞: five Fp2 products.
    fn product(&self, c: &Context<'_>, r: &Self) -> Self {
        let (a, b) = (self.evaluations(c), r.evaluations(c));
        Self::interpolate(
            c,
            [
                &self.c0.mul(c, &r.c0),
                &a[0].mul(c, &b[0]),
                &a[1].mul(c, &b[1]),
                &a[2].mul(c, &b[2]),
                &self.c2.mul(c, &r.c2),
            ],
        )
    }
    fn inv(&self, c: &Context<'_>) -> Self {
        let a = self
            .c0
            .square(c)
            .sub(c, &self.c1.mul(c, &self.c2).nonresidue(c));
        let b = self
            .c2
            .square(c)
            .nonresidue(c)
            .sub(c, &self.c0.mul(c, &self.c1));
        let d = self.c1.square(c).sub(c, &self.c0.mul(c, &self.c2));
        let t = self
            .c0
            .mul(c, &a)
            .add(
                c,
                &self.c2.mul(c, &b).add(c, &self.c1.mul(c, &d)).nonresidue(c),
            )
            .inverse(c);
        Self {
            c0: a.mul(c, &t),
            c1: b.mul(c, &t),
            c2: d.mul(c, &t),
        }
    }
    pub fn nonresidue(&self, c: &Context<'_>) -> Self {
        Self {
            c0: self.c2.nonresidue(c),
            c1: self.c0.clone(),
            c2: self.c1.clone(),
        }
    }
    pub fn scale(&self, c: &Context<'_>, r: &Fp2) -> Self {
        Self {
            c0: self.c0.mul(c, r),
            c1: self.c1.mul(c, r),
            c2: self.c2.mul(c, r),
        }
    }
    pub fn frobenius(&self, c: &Context<'_>, p: usize) -> Self {
        match p % 6 {
            0 => self.clone(),
            1 => Self {
                c0: self.c0.frobenius(c, 1),
                c1: self.c1.frobenius_mul(c, FrobFp2Id::Fp6C1_1),
                c2: self.c2.frobenius_mul(c, FrobFp2Id::Fp6C2_1),
            },
            2 => Self {
                c0: self.c0.clone(),
                c1: self.c1.scale_frob_const(c, FrobFpId::Fp6C1_2),
                c2: self.c2.scale_frob_const(c, FrobFpId::Fp6C1_4),
            },
            3 => Self {
                c0: self.c0.frobenius(c, 3),
                c1: self.c1.frobenius_mul(c, FrobFp2Id::Fp6C1_3),
                c2: self.c2.frobenius_mul(c, FrobFp2Id::Fp6C2_3),
            },
            4 => Self {
                c0: self.c0.clone(),
                c1: self.c1.scale_frob_const(c, FrobFpId::Fp6C1_4),
                c2: self.c2.scale_frob_const(c, FrobFpId::Fp6C1_2),
            },
            _ => Self {
                c0: self.c0.frobenius(c, 5),
                c1: self.c1.frobenius(c, 5).mul(
                    c,
                    &Fp2::constant(c, Fq6Config::FROBENIUS_COEFF_FP6_C1[5]),
                ),
                c2: self.c2.frobenius(c, 5).mul(
                    c,
                    &Fp2::constant(c, Fq6Config::FROBENIUS_COEFF_FP6_C2[5]),
                ),
            },
        }
    }
    /// Product with x + y·v: Toom-3 with a zero top coefficient, P∞ = 0.
    pub fn mul_01(&self, c: &Context<'_>, x: &Fp2, y: &Fp2) -> Self {
        let zero = Fp2::zero(c);
        let a = self.evaluations(c);
        let b = Self {
            c0: x.clone(),
            c1: y.clone(),
            c2: zero.clone(),
        }
        .evaluations(c);
        Self::interpolate(
            c,
            [
                &self.c0.mul(c, x),
                &a[0].mul(c, &b[0]),
                &a[1].mul(c, &b[1]),
                &a[2].mul(c, &b[2]),
                &zero,
            ],
        )
    }
}
impl Fp12 {
    fn product(&self, c: &Context<'_>, r: &Self) -> Self {
        let a = self.c0.mul(c, &r.c0);
        let b = self.c1.mul(c, &r.c1);
        Self {
            c0: a.add(c, &b.nonresidue(c)),
            c1: self
                .c0
                .add(c, &self.c1)
                .mul(c, &r.c0.add(c, &r.c1))
                .sub(c, &a)
                .sub(c, &b),
        }
    }
    fn inv(&self, c: &Context<'_>) -> Self {
        let t = self
            .c0
            .square(c)
            .sub(c, &self.c1.square(c).nonresidue(c))
            .inverse(c);
        Self {
            c0: self.c0.mul(c, &t),
            c1: self.c1.neg(c).mul(c, &t),
        }
    }
    pub fn conjugate(&self, c: &Context<'_>) -> Self {
        Self {
            c0: self.c0.clone(),
            c1: self.c1.neg(c),
        }
    }
    pub fn frobenius(&self, c: &Context<'_>, p: usize) -> Self {
        let p12 = p % 12;
        let res = match p12 % 6 {
            0 => self.clone(),
            1 => Self {
                c0: self.c0.frobenius(c, 1),
                c1: {
                    let f = self.c1.frobenius(c, 1);
                    Fp6 {
                        c0: f.c0.frobenius_mul(c, FrobFp2Id::Fp12C1_1),
                        c1: f.c1.frobenius_mul(c, FrobFp2Id::Fp12C1_1),
                        c2: f.c2.frobenius_mul(c, FrobFp2Id::Fp12C1_1),
                    }
                },
            },
            2 => Self {
                c0: self.c0.frobenius(c, 2),
                c1: Fp6 {
                    // Fp12 C1[2] = -Fp6 C1[4]; Fp6 C1[2] * Fp12 C1[2] = -1; Fp6 C2[2] * Fp12 C1[2] = -Fp6 C1[2].
                    c0: self.c1.c0.scale_frob_const(c, FrobFpId::Fp6C1_4).neg(c),
                    c1: self.c1.c1.neg(c),
                    c2: self.c1.c2.scale_frob_const(c, FrobFpId::Fp6C1_2).neg(c),
                },
            },
            3 => Self {
                c0: self.c0.frobenius(c, 3),
                c1: {
                    let f = self.c1.frobenius(c, 3);
                    Fp6 {
                        c0: f.c0.frobenius_mul(c, FrobFp2Id::Fp12C1_3),
                        c1: f.c1.frobenius_mul(c, FrobFp2Id::Fp12C1_3),
                        c2: f.c2.frobenius_mul(c, FrobFp2Id::Fp12C1_3),
                    }
                },
            },
            4 => Self {
                c0: self.c0.frobenius(c, 4),
                c1: Fp6 {
                    // Fp12 C1[4] = Fp6 C1[2]; Fp6 C1[4] * Fp12 C1[4] = 1; Fp6 C2[4] * Fp12 C1[4] = Fp6 C1[4].
                    c0: self.c1.c0.scale_frob_const(c, FrobFpId::Fp6C1_2),
                    c1: self.c1.c1.clone(),
                    c2: self.c1.c2.scale_frob_const(c, FrobFpId::Fp6C1_4),
                },
            },
            _ => Self {
                c0: self.c0.frobenius(c, 5),
                c1: self.c1.frobenius(c, 5).scale(
                    c,
                    &Fp2::constant(c, Fq12Config::FROBENIUS_COEFF_FP12_C1[5]),
                ),
            },
        };
        if p12 >= 6 { res.conjugate(c) } else { res }
    }
    pub fn mul_034(&self, c: &Context<'_>, x: &Fp2, y: &Fp2, z: &Fp2) -> Self {
        let a = self.c0.scale(c, x);
        let b = self.c1.mul_01(c, y, z);
        Self {
            c0: b.nonresidue(c).add(c, &a),
            c1: self
                .c0
                .add(c, &self.c1)
                .mul_01(c, &x.add(c, y), z)
                .sub(c, &a)
                .sub(c, &b),
        }
    }
}

#[cfg(test)]
mod frobenius_tests {
    use super::*;
    use crate::trace::{OpKind, WordKind};

    fn dense_fq6() -> Fq6 {
        let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
        Fq6::new(q(2u64, 3), q(5, 7), q(11, 13))
    }

    fn dense_fq12() -> Fq12 {
        let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
        Fq12::new(
            Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
            Fq6::new(q(17, 19), q(23, 29), q(31, 37)),
        )
    }

    #[test]
    fn fp6_and_fp12_all_frobenius_powers_match_ark_and_reject_forgeries() {
        // Test every Fp6::frobenius(p) for p in 0..=7.
        let b6 = CircuitBuilder::new();
        let c6 = Context::new(&b6);
        let x6 = Fp6::input(&c6);
        let maps6: Vec<(usize, Fp6)> = (0..=7).map(|p| (p, x6.frobenius(&c6, p))).collect();
        let trace6 = b6.build();
        assert_eq!(
            trace6
                .ops
                .iter()
                .filter(|o| o.kind == OpKind::Fp2Mul)
                .count(),
            2,
            "only p=5 fallback should emit Fp2Mul in Fp6::frobenius"
        );
        let val6 = dense_fq6();
        let mut w6 = trace6.new_witness_filler();
        x6.populate(&mut w6, val6);
        trace6.populate_wire_witness(&mut w6);
        assert!(trace6.satisfies(&w6));
        for (p, out) in &maps6 {
            assert_eq!(out.read(&w6), val6.frobenius_map(*p), "Fp6 frobenius p={p}");
        }
        // Forged output wires for p in 1..=5 must be rejected.
        for (p, out) in &maps6[1..=5] {
            for &wire in &[out.c1.c0.wires()[0], out.c2.c1.wires()[0]] {
                let mut bad = w6.clone();
                bad[wire] ^= 1;
                assert!(!trace6.satisfies(&bad), "Fp6 p={p} forged output accepted");
            }
        }
        // Noncanonical input limb must be rejected.
        let mut noncanon6 = trace6.new_witness_filler();
        x6.populate(&mut noncanon6, val6);
        noncanon6[x6.c1.c0.0.limbs[0]] = BASE_MODULUS[0];
        noncanon6[x6.c1.c0.0.limbs[1]] = BASE_MODULUS[1];
        noncanon6[x6.c1.c0.0.limbs[2]] = BASE_MODULUS[2];
        noncanon6[x6.c1.c0.0.limbs[3]] = BASE_MODULUS[3];
        trace6.populate_wire_witness(&mut noncanon6);
        assert!(!trace6.satisfies(&noncanon6));

        // Test every Fp12::frobenius(p) for p in 0..=13.
        let b12 = CircuitBuilder::new();
        let c12 = Context::new(&b12);
        let x12 = Fp12::input(&c12);
        let maps12: Vec<(usize, Fp12)> = (0..=13).map(|p| (p, x12.frobenius(&c12, p))).collect();
        // Also verify constant-folded Fp6 and Fp12 Frobenius match ark_bn254 with zero extra non-constant ops.
        let const6: Vec<(usize, Fp6)> = (0..=7)
            .map(|p| (p, Fp6::constant(&c12, val6).frobenius(&c12, p)))
            .collect();
        let val12 = dense_fq12();
        let const12: Vec<(usize, Fp12)> = (0..=13)
            .map(|p| (p, Fp12::constant(&c12, val12).frobenius(&c12, p)))
            .collect();
        let trace12 = b12.build();
        assert_eq!(
            trace12
                .ops
                .iter()
                .filter(|o| o.kind == OpKind::Fp2Mul)
                .count(),
            7,
            "only p=5 (shared by p=11) fallback should emit Fp2Mul in Fp12::frobenius"
        );
        let mut w12 = trace12.new_witness_filler();
        x12.populate(&mut w12, val12);
        trace12.populate_wire_witness(&mut w12);
        assert!(trace12.satisfies(&w12));
        for (p, out) in &maps12 {
            assert_eq!(out.read(&w12), val12.frobenius_map(*p), "Fp12 frobenius p={p}");
        }
        for (p, out) in &const6 {
            assert_eq!(out.read(&w12), val6.frobenius_map(*p), "const Fp6 p={p}");
        }
        for (p, out) in &const12 {
            assert_eq!(out.read(&w12), val12.frobenius_map(*p), "const Fp12 p={p}");
        }
        // Forged output wires for p in 1..=11 (excluding trivial p=6 neg) and p=6 must be rejected.
        for (p, out) in &maps12[1..=11] {
            for &wire in &[out.c0.c1.c0.wires()[0], out.c1.c0.c0.wires()[0], out.c1.c2.c1.wires()[0]] {
                let mut bad = w12.clone();
                bad[wire] ^= 1;
                assert!(!trace12.satisfies(&bad), "Fp12 p={p} forged output accepted");
            }
        }
        // Raw noncanonical wire passed directly into FpMulConst and Fp2Frobenius must be rejected without RangeQ.
        for even in [false, true] {
            let b = CircuitBuilder::new();
            let c = Context::new(&b);
            let raw = Fp12 {
                c0: Fp6 {
                    c0: Fp2::constant(&c, Fq2::ONE),
                    c1: Fp2 {
                        c0: Fp(BigUint::new_witness(&b, 4)),
                        c1: Fp::constant(&c, Fq::ONE),
                    },
                    c2: Fp2::constant(&c, Fq2::ONE),
                },
                c1: Fp6::constant(&c, Fq6::ONE),
            };
            let _ = raw.frobenius(&c, if even { 2 } else { 1 });
            let t = b.build();
            assert_eq!(
                t.ops.iter().filter(|o| o.kind == OpKind::Word(WordKind::RangeQ)).count(),
                0
            );
            let mut w = t.new_witness_filler();
            raw.c0.c1.c0.0.populate_limbs(&mut w, &BASE_MODULUS);
            t.populate_wire_witness(&mut w);
            assert!(!t.satisfies(&w), "table itself must reject noncanonical input even={even}");
        }
    }
}
