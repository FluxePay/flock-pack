//! Complete affine group arithmetic, including the canonical (0,0) infinity encoding.
use crate::trace::BigUint;
use crate::trace::{Wire, WitnessFiller};
use crate::{
    PrimeField, SCALAR_MODULUS,
    extension::{Context, Element, Fp, Fp2},
};
use ark_bn254::{Config, Fq, G1Affine, g2};
use ark_ec::{AffineRepr, CurveGroup, bn::BnConfig, short_weierstrass::SWCurveConfig};
use ark_ff::AdditiveGroup;

#[derive(Clone)]
pub struct Point<E: Element> {
    pub x: E,
    pub y: E,
}
impl<E: Element> Point<E> {
    pub fn input(c: &Context<'_>) -> Self {
        Self {
            x: E::input(c),
            y: E::input(c),
        }
    }
    pub fn constant(c: &Context<'_>, x: E::Native, y: E::Native) -> Self {
        Self {
            x: E::constant(c, x),
            y: E::constant(c, y),
        }
    }
    pub fn infinity(c: &Context<'_>) -> Self {
        Self {
            x: E::zero(c),
            y: E::zero(c),
        }
    }
    pub fn is_infinity(&self, c: &Context<'_>) -> Wire {
        c.b.band(self.x.is_zero(c), self.y.is_zero(c))
    }
    pub fn wires(&self) -> Vec<Wire> {
        self.x.wires().into_iter().chain(self.y.wires()).collect()
    }
    pub fn populate(&self, w: &mut WitnessFiller, x: E::Native, y: E::Native) {
        self.x.populate(w, x);
        self.y.populate(w, y);
    }
    pub fn read(&self, w: &WitnessFiller) -> (E::Native, E::Native) {
        (self.x.read(w), self.y.read(w))
    }
    pub fn select(c: &Context<'_>, bit: Wire, t: &Self, f: &Self) -> Self {
        Self {
            x: E::select(c, bit, &t.x, &f.x),
            y: E::select(c, bit, &t.y, &f.y),
        }
    }
    pub fn neg(&self, c: &Context<'_>) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.neg(c),
        }
    }
    pub fn assert_curve(&self, c: &Context<'_>, coefficient: E::Native) {
        let rhs = self
            .x
            .square(c)
            .mul(c, &self.x)
            .add(c, &E::constant(c, coefficient));
        let yy = self.y.square(c);
        let finite = c.b.bnot(self.is_infinity(c));
        for (a, b) in yy.wires().into_iter().zip(rhs.wires()) {
            c.b.assert_eq_cond("curve equation", a, b, finite);
        }
    }
    /// Safe denominator selection makes tangent, vertical, and infinity cases total.
    pub fn add(&self, c: &Context<'_>, q: &Self) -> Self {
        let same_x = self.x.equal(c, &q.x);
        let same_y = self.y.equal(c, &q.y);
        let numerator = E::select(c, same_x, &self.x.square(c).triple(c), &q.y.sub(c, &self.y));
        let denominator = E::select(c, same_x, &self.y.double(c), &q.x.sub(c, &self.x));
        let vertical =
            c.b.band(same_x, c.b.bor(c.b.bnot(same_y), self.y.is_zero(c)));
        let safe = E::select(c, denominator.is_zero(c), &E::one(c), &denominator);
        let slope = numerator.mul(c, &safe.inverse(c));
        let x = slope.square(c).sub(c, &self.x).sub(c, &q.x);
        let y = slope.mul(c, &self.x.sub(c, &x)).sub(c, &self.y);
        let out = Self::select(c, vertical, &Self::infinity(c), &Self { x, y });
        let out = Self::select(c, self.is_infinity(c), q, &out);
        Self::select(c, q.is_infinity(c), self, &out)
    }
    pub fn mul_constant(&self, c: &Context<'_>, scalar: &[u64]) -> Self {
        let mut out = Self::infinity(c);
        for i in (0..scalar.len() * 64).rev() {
            out = out.add(c, &out);
            if (scalar[i / 64] >> (i % 64)) & 1 == 1 {
                out = out.add(c, self);
            }
        }
        out
    }
    pub fn mul_scalar(&self, c: &Context<'_>, scalar: &BigUint) -> Self {
        PrimeField::new(c.b, SCALAR_MODULUS).assert_canonical(c.b, scalar);
        self.mul_bits(c, scalar, 254)
    }
    /// Only transcript::coefficient results reach this path: exact u128 + 1.
    pub(crate) fn mul_coefficient(&self, c: &Context<'_>, scalar: &BigUint) -> Self {
        self.mul_bits(c, scalar, 129)
    }
    fn mul_bits(&self, c: &Context<'_>, scalar: &BigUint, bits: usize) -> Self {
        let mut out = Self::infinity(c);
        for i in (0..bits).rev() {
            out = out.add(c, &out);
            let sum = out.add(c, self);
            out = Self::select(
                c,
                c.b.shl(scalar.limbs[i / 64], (63 - i % 64) as u32),
                &sum,
                &out,
            );
        }
        out
    }
}
impl Point<Fp> {
    pub fn from_native(c: &Context<'_>, p: G1Affine) -> Self {
        if p.infinity {
            Self::infinity(c)
        } else {
            Self::constant(c, p.x, p.y)
        }
    }
    /// Fixed bases are constants; every scalar bit remains a circuit wire.
    pub fn fixed_msm(c: &Context<'_>, scalar: &BigUint, k0: G1Affine, k1: G1Affine) -> Self {
        PrimeField::new(c.b, SCALAR_MODULUS).assert_canonical(c.b, scalar);
        let mut acc = Self::from_native(c, k0);
        let mut base = k1.into_group();
        for start in (0..254).step_by(4) {
            let width = (254 - start).min(4);
            let mut multiple = ark_bn254::G1Projective::ZERO;
            let mut points = (0..1usize << width)
                .map(|_| {
                    let point = Self::from_native(c, multiple.into_affine());
                    multiple += base;
                    point
                })
                .collect::<Vec<_>>();
            for offset in 0..width {
                let bit = start + offset;
                let selector = c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32);
                points = points
                    .chunks_exact(2)
                    .map(|pair| Self::select(c, selector, &pair[1], &pair[0]))
                    .collect();
                base.double_in_place();
            }
            acc = acc.add(c, &points[0]);
        }
        acc
    }
    pub fn assert_g1(&self, c: &Context<'_>) {
        self.assert_curve(c, Fq::from(3u64));
    }
}
impl Point<Fp2> {
    /// Validated fixed G2 bases; all 254 scalar bits are constrained circuit wires.
    pub fn fixed_msm_g2(
        c: &Context<'_>,
        scalar: &BigUint,
        k0: ark_bn254::G2Affine,
        k1: ark_bn254::G2Affine,
    ) -> Self {
        assert_eq!(scalar.limbs.len(), 4);
        for p in [k0, k1] {
            assert!(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve());
        }
        PrimeField::new(c.b, SCALAR_MODULUS).assert_canonical(c.b, scalar);
        let mut acc = Self::from_native(c, k0);
        let mut base = k1.into_group();
        for start in (0..254).step_by(4) {
            let width = (254 - start).min(4);
            let mut multiple = ark_bn254::G2Projective::ZERO;
            let mut points = (0..1usize << width)
                .map(|_| {
                    let point = Self::from_native(c, multiple.into_affine());
                    multiple += base;
                    point
                })
                .collect::<Vec<_>>();
            for offset in 0..width {
                let bit = start + offset;
                let selector = c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32);
                points = points
                    .chunks_exact(2)
                    .map(|pair| Self::select(c, selector, &pair[1], &pair[0]))
                    .collect();
                base.double_in_place();
            }
            acc = acc.add(c, &points[0]);
        }
        acc
    }
    pub fn psi(&self, c: &Context<'_>) -> Self {
        Self {
            x: self
                .x
                .conjugate(c)
                .mul(c, &Fp2::constant(c, Config::TWIST_MUL_BY_Q_X)),
            y: self
                .y
                .conjugate(c)
                .mul(c, &Fp2::constant(c, Config::TWIST_MUL_BY_Q_Y)),
        }
    }
    /// BN254 subgroup criterion [6 X²]Q = psi(Q), including infinity.
    pub fn assert_g2(&self, c: &Context<'_>) {
        self.assert_curve(c, g2::Config::COEFF_B);
        let a = self.mul_constant(c, &[17887900258952609094, 8020209761171036667]);
        let b = self.psi(c);
        a.x.assert_equal(c, &b.x);
        a.y.assert_equal(c, &b.y);
    }
    pub fn from_native(c: &Context<'_>, p: ark_bn254::G2Affine) -> Self {
        if p.infinity {
            Self::infinity(c)
        } else {
            Self::constant(c, p.x, p.y)
        }
    }
}
